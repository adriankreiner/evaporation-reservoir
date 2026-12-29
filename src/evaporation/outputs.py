"""The files that a call writes. Those of a run at a reservoir, in the folder <output>/gdw1642/ltem/:

    inputs.csv       what the model read: the water body, the fetch and the forcing of every month
    results.csv      the evaporation: its rate evap_mm_day, its depth in the month evap_mm and its volume
                     evap_mcm (million m³)
    diagnostics.csv  the energy terms (W/m²) and the water temperatures (°C) behind it; not for the
                     benchmark, which gives the rate only
    run.yaml         the run: its settings, where every input comes from, and the code

The tables have one row per month of the period and start with label, id, run_id, time_start and time_end. A
run that fails at a reservoir has no table there, and its run.yaml says why (`failed`). A run has one set of
settings at all its reservoirs (check_same_settings), so that their volumes can be summed.

And the reservoir passport and the evaporation of all reservoirs together, made anew from these files, in
<combined>/:

    reservoir_monthly.csv   one row per reservoir and month: label, id, name, month (YYYY-MM); the water body:
                            water_area_km2, dry, water_level_m (m above sea level), depth_m (the mean depth),
                            active_storage_mcm (million m³); and for each run evap_mm_day_<run> (mm/day) and
                            evap_mcm_<run> (million m³ in the month), blank where there is no such run
    runs.csv                one row per reservoir and run: its model, depth and forcing, the number of months,
                            the reason of a failure, the time and the code

There the water body is that of the reservoir passport, its depth too: that of a run stands in runs.csv.
"""

from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from common.config import study, study_path
from common.files import file_md5, locked, read_csv, shown, utc_now, write_csv, write_yaml
from common.passport import passport_file
from common.reservoirs import ID_COLUMNS, Reservoir, reservoir_keys, reservoir_table
from evaporation.forcing.table import sources_needed
from evaporation.models.model_list import MODELS
from evaporation.settings import FILES, Run, Settings, all_runs, data_file

TABLES = ("inputs", "results", "diagnostics")
MOST_NAMED = 5  # settings in one message
WATER_BODY = ["area_km2", "dry", "water_level_m", "depth_m", "active_storage_mcm"]  # columns of inputs.csv
EVAPORATION = ["evap_mm_day", "evap_mcm"]
MONTH_KEYS = [*ID_COLUMNS, "month"]
type RunTables = tuple[str, pd.DataFrame, pd.DataFrame]  # run, water body and rates of its months


@dataclass(frozen=True)
class Outcome:
    """What a run gives at a reservoir, one row per month of the period."""

    months: pd.DataFrame  # what the model read: the water body and the forcing
    result: pd.DataFrame  # of the model
    forcing: dict[str, object]  # where the forcing comes from (forcing/table.py)
    simulated_from: str  # the first month simulated, YYYY-MM: that of the warm-up, or of the period


# The tables of a run ----------------------------------------------------------------------------------------


def run_tables(run: Run, reservoir_id: int, outcome: Outcome) -> dict[str, pd.DataFrame]:
    """The tables of a run at a reservoir by their name (TABLES). Stops at a month whose rate is no number."""
    months, result = outcome.months, outcome.result
    rate = result["evap_mm_day"]
    broken = months.index[~np.isfinite(rate)]
    if len(broken):
        raise ValueError(f"no evaporation rate in {len(broken)} month(s), the first {broken[0]:%Y-%m}")
    keys = pd.DataFrame({**reservoir_keys(reservoir_id), "run_id": run.run_id}, index=months.index)
    keys["time_start"] = months.index.strftime("%Y-%m-%d")
    keys["time_end"] = (months.index + pd.offsets.MonthEnd(0)).strftime("%Y-%m-%d")
    days = months.index.days_in_month
    results = keys.assign(
        days=days,
        water_area_km2=months["area_km2"],
        area_observed=months["area_observed"],
        dry=months["dry"],
        evap_mm_day=rate,
        evap_mm=rate * days,
        evap_mcm=rate * days * months["area_km2"] / 1000.0,  # 1 mm on 1 km² is 0.001 million m³
        active_storage_mcm=months["active_storage_mcm"],
    )
    tables = {"inputs": keys.join(months), "results": results}
    behind = result.drop(columns="evap_mm_day")
    return tables if behind.empty else tables | {"diagnostics": keys.join(behind)}


# The record of a run, run.yaml ------------------------------------------------------------------------------


def run_settings(settings: Settings, run: Run) -> dict[str, object]:
    """Every setting that a run reads, the same at all its reservoirs: its line in `runs`, the period, the
    water body, the parameters of its model and the sources of its forcing."""
    model, values = MODELS[run.model], asdict(settings)
    return {
        "model": run.model,
        "depth": path_and_md5(run.depth) if isinstance(run.depth, Path) else run.depth_used,
        "forcing": path_and_md5(run.forcing) if run.forcing else None,
        "period": values["period"],
        "warm_up_months": settings.warm_up_months if model.heat_storage else 0,
        "water": values["water"] if model.heat_storage else {},
        "parameters": {name: values["parameters"][name] for name in model.parameters},
        **{name: values[name] for name in sources_needed(run) if name in values},  # ERA5 has no settings
    }


def path_and_md5(path: Path) -> dict[str, str]:
    """A table of the user as the record of a run names it."""
    return {"path": shown(path), "md5": file_md5(path)}


def write_run(
    settings: Settings, run: Run, reservoir: Reservoir, outcome: Outcome, code: dict[str, object]
) -> pd.DataFrame:
    """Write the files of a run that is done at a reservoir; its results."""
    reservoir_id, passport = reservoir.reservoir_id, ["time_series_monthly", "hypsometry"]
    passport += ["swop", "reservoir_area"] if MODELS[run.model].heat_storage else []
    paths = [passport_file(reservoir_id, name) for name in passport]
    of_polygon = {
        "name": reservoir.name,
        "area_km2": reservoir.area_km2,
        "latitude": round(float(reservoir.geometry.centroid.y), 6),
        "elevation_m": reservoir.elevation_m,
        "dam_height_m": reservoir.dam_height_m,
    }
    about = {
        "reservoir": reservoir_keys(reservoir_id) | of_polygon,
        "simulated_from": outcome.simulated_from,
        "forcing": outcome.forcing,
        "md5_of_passport": {path.name: file_md5(path) for path in paths if path.exists()},
    }
    tables = run_tables(run, reservoir_id, outcome)
    write_files(settings, run, reservoir_id, about | {"code": code}, tables)
    return tables["results"]


def write_failure(
    settings: Settings, run: Run, reservoir_id: int, reason: str, code: dict[str, object]
) -> None:
    """Write the record of a run that failed at a reservoir. Its earlier tables go: nothing may take them for
    those of this run."""
    write_files(settings, run, reservoir_id, {"failed": reason, "code": code}, {})


def write_files(
    settings: Settings, run: Run, reservoir_id: int, about: dict[str, object], tables: dict[str, pd.DataFrame]
) -> None:
    """The tables of a run, then its record with what `about` says. The record of an earlier call goes first:
    tables without one are those of a call that was interrupted, and nobody reads them."""
    record = {
        "run_id": run.run_id,
        "reservoir": reservoir_keys(reservoir_id),
        **about,
        "study": shown(study_path().resolve()),
        "settings": run_settings(settings, run),
        "written": utc_now(),
    }
    record_path = data_file(settings, "run_record", reservoir_id, run=run.run_id)
    record_path.unlink(missing_ok=True)
    for name in TABLES:
        path = data_file(settings, name, reservoir_id, run=run.run_id)
        if name in tables:
            write_csv(tables[name], path)
        else:
            path.unlink(missing_ok=True)
    write_yaml(record, record_path)


# The records on disk ----------------------------------------------------------------------------------------


def record_paths(settings: Settings, run_id: str = "*") -> list[Path]:
    """run.yaml of every reservoir on disk, of one run or of all."""
    reservoir = f"{study().reservoirs.label}[0-9]*"
    pattern = FILES["run_record"].format(output="", reservoir=reservoir, run=run_id)
    return sorted(settings.output.glob(pattern.lstrip("/")))


def read_record(path: Path) -> dict:
    """The content of a run.yaml. Stops at a file that is none."""
    loader = getattr(yaml, "CSafeLoader", yaml.SafeLoader)  # a study holds hundreds of these files
    try:
        record = yaml.load(path.read_text(encoding="utf-8"), Loader=loader)
    except (yaml.YAMLError, UnicodeDecodeError):
        record = None
    needed = {"run_id", "reservoir", "settings", "written", "code"}
    if not isinstance(record, dict) or not needed <= set(record):
        raise ValueError(f"{shown(path)} is not the record of a run: run its reservoir again, or remove it")
    return record


def check_same_settings(settings: Settings, run: Run, reservoir_ids: list[int]) -> None:
    """Stop where the run stands with other settings at a reservoir that is not among `reservoir_ids`, those
    that run now."""
    now = flat(run_settings(settings, run))
    again = {data_file(settings, "run_record", key, run=run.run_id) for key in reservoir_ids}
    for path in record_paths(settings, run.run_id):
        if path in again:
            continue
        record = read_record(path)
        before = flat(record["settings"])
        changed = [name for name in sorted(before | now) if before.get(name) != now.get(name)]
        if changed and "failed" not in record:
            named = [
                f"{name} was {before.get(name, 'absent')}, is {now.get(name, 'absent')}"
                for name in changed[:MOST_NAMED]
            ]
            raise ValueError(
                f"{run.run_id} stands with other settings in {shown(path.parent)}: {'; '.join(named)}. Run "
                "all reservoirs again, remove this folder, or give the line in `runs` another name"
            )


def flat(block: dict[str, object], where: str = "") -> dict[str, object]:
    """The values of nested blocks by their place: {"water > min_depth_m": 0.6}."""
    values: dict[str, object] = {}
    for key, value in block.items():
        values |= flat(value, f"{where}{key} > ") if isinstance(value, dict) else {f"{where}{key}": value}
    return values


# All reservoirs together ------------------------------------------------------------------------------------


def write_combined(settings: Settings) -> None:
    """Write both tables from the runs on disk; nothing where there is none."""
    monthly_path, runs_path = data_file(settings, "reservoir_monthly"), data_file(settings, "runs")
    with locked(runs_path):  # of two commands side by side the last one reads the files of both
        rows, tables = read_runs(settings)
        if not rows:
            return
        runs = pd.DataFrame(rows).sort_values([*ID_COLUMNS, "run_id"])
        write_csv(runs, runs_path)
        if tables:
            write_csv(side_by_side(settings, tables), monthly_path)
        else:
            monthly_path.unlink(missing_ok=True)
    n_reservoirs = runs["id"].nunique()
    print(f"[combined] {shown(monthly_path.parent)}/: {len(runs)} run(s) at {n_reservoirs} reservoir(s)")


def read_runs(settings: Settings) -> tuple[list[dict[str, object]], list[RunTables]]:
    """The rows of runs.csv, and the tables of every run that is done, the last written first. Left out, with
    a printed line: a folder whose files cannot be read, the copy of a run, and the tables of a run whose
    reservoirs have different settings, as an interrupted call leaves them, since nobody may sum them."""
    rows, tables, settings_of = [], [], {}
    for path in record_paths(settings):
        try:
            record = read_record(path)
            own = data_file(settings, "run_record", record["reservoir"]["id"], run=record["run_id"])
            if not (own.exists() and own.samefile(path)):
                raise ValueError(f"it is a copy of the run {record['run_id']} in {shown(own.parent)}")
            if "failed" in record:
                rows.append(runs_row(record, 0))
                continue
            inputs, results = (read_csv(path.with_name(f"{name}.csv")) for name in ("inputs", "results"))
            evaporation = results.set_index(month_index(results))[EVAPORATION]
            table = (record["written"], (record["run_id"], water_columns(inputs), evaporation))
            rows.append(runs_row(record, len(results)))  # stops at a damaged record before its months count
            tables.append(table)
            settings_of.setdefault(record["run_id"], []).append(record["settings"])
        except (OSError, ValueError, KeyError, TypeError) as error:
            print(f"[combined] {shown(path.parent)} left out: {error}")
    mixed = [run_id for run_id, found in settings_of.items() if any(each != found[0] for each in found)]
    for run_id in mixed:
        print(f"[combined] {run_id} left out: its reservoirs have different settings, run them all again")
    tables.sort(key=lambda item: item[0], reverse=True)
    return rows, [entry for _, entry in tables if entry[0] not in mixed]


def runs_row(record: dict, n_months: int) -> dict[str, object]:
    """The row of runs.csv from the content of a run.yaml and the number of months of its results."""
    code, depth = record["code"], record["settings"]["depth"]
    return {
        "label": record["reservoir"]["label"],
        "id": record["reservoir"]["id"],
        "run_id": record["run_id"],
        "model": record["settings"]["model"],
        "depth": depth["path"] if isinstance(depth, dict) else depth,  # of a table of the user, its path
        "forcing": ", ".join(record.get("forcing", ())),
        "months": n_months,
        "failed": record.get("failed", ""),
        "written": record["written"],
        "version": code["version"],
        "commit": code["commit"],
        "dirty": code["dirty"],
        "code_sha256": code["sha256"],
    }


def month_index(table: pd.DataFrame) -> pd.MultiIndex:
    """The reservoir and the month (YYYY-MM) of each row of a table of a run."""
    return pd.MultiIndex.from_arrays(
        [table["label"], table["id"], table["time_start"].str[:7]], names=MONTH_KEYS
    )


def water_columns(inputs: pd.DataFrame) -> pd.DataFrame:
    """The water body of each month (WATER_BODY) from inputs.csv of a run, without the depth where it is not
    that of the reservoir passport."""
    body = inputs[WATER_BODY].set_axis(month_index(inputs))
    body.loc[(inputs["depth_source"] != "reservoir passport").to_numpy(), "depth_m"] = float("nan")
    return body.rename(columns={"area_km2": "water_area_km2"})


def side_by_side(settings: Settings, tables: list[RunTables]) -> pd.DataFrame:
    """The table reservoir_monthly.csv. A month takes its water body from the run written last; the reservoirs
    whose runs differ in area or storage are printed: their reservoir passport was made anew between two
    runs."""
    by_month = pd.concat([body for _, body, _ in tables]).groupby(level=MONTH_KEYS)
    differs = (by_month[["water_area_km2", "active_storage_mcm"]].nunique(dropna=False) > 1).any(axis=1)
    if differs.any():
        ids = sorted({f"{label}{number}" for label, number, _ in differs.index[differs]})
        print(f"[combined] the runs rest on different reservoir passports, run them again: {', '.join(ids)}")
    combined = by_month.first()  # of each column the first value that is not blank
    on_disk = {run_id for run_id, _, _ in tables}
    in_study = [run_id for run_id in all_runs(settings) if run_id in on_disk]
    for run_id in [*in_study, *sorted(on_disk - set(in_study))]:
        rates = pd.concat([rates for name, _, rates in tables if name == run_id])
        combined = combined.join(rates.add_suffix(f"_{run_id}"))
    combined = combined.sort_index().reset_index()
    combined.insert(2, "name", combined["id"].map(reservoir_table()["name"]))
    return combined
