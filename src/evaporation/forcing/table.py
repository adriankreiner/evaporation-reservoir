"""The forcing table of a reservoir, forcing.csv: what the models read, one row per month of the period and of
the warm-up before it, with the columns of every source whose downloads are on disk. The record of a run,
run.yaml, says where the columns that it read come from.

A source is a file of this folder with the list of its COLUMNS and two functions, `download` and `monthly`. A
new source is a new file, one line in SOURCES in place of the source that gives these columns now, and for its
settings, if it has any, a block of its name in defaults_evaporation.yaml and settings.py. A run can read a
table of the user in the same form instead (own_table).
"""

from pathlib import Path
from typing import NamedTuple

import pandas as pd

from common.files import record_error, shown, write_csv
from common.reservoirs import reservoir_keys
from evaporation.forcing import era5, landsat, wapor
from evaporation.models.model_list import MODELS
from evaporation.settings import Run, Settings, data_file

SOURCES = {"wapor_ret": wapor, "era5": era5, "landsat": landsat}


class Forcing(NamedTuple):
    """The forcing of a reservoir as its runs read it."""

    table: pd.DataFrame  # the columns of the sources, one row per month simulated
    origin: dict[str, dict[str, object]]  # where the columns of each source come from
    problems: dict[str, Exception]  # the error of a source that has none


def columns_read(run: Run) -> list[str]:
    """The columns that a run reads: those of its model and, for the fetch of LEM and LTEM, the axis of the
    wind."""
    model = MODELS[run.model]
    return model.forcing + (["wind_axis_deg"] if model.heat_storage else [])


def sources_needed(*runs: Run) -> list[str]:
    """The sources that these runs read: those that give any of their columns; none for a run with a table of
    the user."""
    columns = {column for run in runs if not run.forcing for column in columns_read(run)}
    return [name for name, source in SOURCES.items() if columns & set(source.COLUMNS)]


def download(settings: Settings, needed: dict[int, list[str]]) -> None:
    """Fetch what is missing on disk (network), from the sources that each reservoir needs (their names by its
    id). A source that fails does not stop the others."""
    for name, source in SOURCES.items():
        reservoir_ids = [reservoir_id for reservoir_id, names in needed.items() if name in names]
        if reservoir_ids:
            try:
                source.download(settings, reservoir_ids)
            except Exception as error:
                failure = f"[download] {name}: FAILED: {error}"
                print(failure)
                record_error(data_file(settings, "errors"), failure)


def write_table(settings: Settings, reservoir_id: int) -> Forcing:
    """The forcing of a reservoir from the downloads on disk, written as its forcing table. A source that
    fails, or has no downloads, does not stop the runs that do without it."""
    parts, origin, problems = [pd.DataFrame(index=settings.simulated_months)], {}, {}
    for name, source in SOURCES.items():
        try:
            columns, about = source.monthly(settings, reservoir_id)
        except Exception as error:
            problems[name] = error
        else:
            parts.append(columns)
            origin[name] = {"columns": list(columns), **about}
    table = pd.concat(parts, axis=1)
    keys = pd.DataFrame(reservoir_keys(reservoir_id), index=table.index)
    keys["month"] = table.index.strftime("%Y-%m")
    try:
        write_csv(keys.join(table), data_file(settings, "forcing", reservoir_id))
    except OSError as error:  # a full disk must not stop the other reservoirs
        problems = dict.fromkeys(SOURCES, OSError(f"the forcing table is not written: {error}"))
    return Forcing(table, origin, problems)


def run_forcing(forcing: Forcing, run: Run, reservoir_id: int) -> tuple[pd.DataFrame, dict[str, object]]:
    """The columns that a run reads (columns_read) for every month simulated, and where they come from. Stops
    where one of their sources has failed."""
    if run.forcing:
        own = own_table(run.forcing, columns_read(run), reservoir_id)
        return own.reindex(forcing.table.index), {shown(run.forcing): {}}
    names = sources_needed(run)
    lacking = {name: forcing.problems[name] for name in names if name in forcing.problems}
    if lacking:
        reasons = "; ".join(f"{name}: {error}" for name, error in lacking.items())
        raise ValueError(reasons) from next(iter(lacking.values()))  # the error file shows the first
    return forcing.table[columns_read(run)], {name: forcing.origin[name] for name in names}


def own_table(path: Path, columns: list[str], reservoir_id: int) -> pd.DataFrame:
    """The `columns` of a reservoir by month from a table of the user, the forcing or the depth of a run. It
    has the form of forcing.csv: one row per reservoir (`id`) and month (`month`, YYYY-MM)."""
    try:
        table = pd.read_csv(path)
    except pd.errors.ParserError:  # as Excel writes a table where the comma is the decimal sign
        raise ValueError(f"{shown(path)} needs commas between columns, points in numbers") from None
    absent = [name for name in ["id", "month", *columns] if name not in table]
    if absent:
        raise ValueError(f"{shown(path)} has no column {', '.join(absent)}")
    table = table[table["id"] == reservoir_id].astype(dict.fromkeys(columns, float))
    if table.empty:
        raise ValueError(f"{shown(path)} has no row with the id {reservoir_id}")
    months = pd.to_datetime(table["month"], format="%Y-%m", errors="coerce")
    if months.isna().any() or months.duplicated().any():
        raise ValueError(f"{shown(path)}: the column month needs every month once, written 2018-01")
    return table.set_index(months)[columns]
