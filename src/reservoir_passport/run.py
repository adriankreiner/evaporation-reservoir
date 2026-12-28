"""The reservoir passport: water area, bathymetry, water level and active storage from satellite data.

    reservoir-passport --list                   the reservoirs of the polygon file: id, area and name
    reservoir-passport                          all steps at every reservoir of the study file
    reservoir-passport 1642                     the same at the reservoirs given by their id
    reservoir-passport --offline                from the files on disk, without a download
    reservoir-passport --step swop              only this step, not the ones after it; --step can be repeated
    reservoir-passport --status                 only the table of all reservoirs, passport_status.csv

Name the study file with --config <file>, or once with `export RESERVOIR_STUDY=<file>`.

The steps: swop (water in every Sentinel-2 scene), icesat2 (elevations of ICESat-2), bathymetry, time_series
(area, level and storage of every scene), postprocessing (per day, dekad and month), icesat2_check (the levels
against ICESat-2). The first two download what is missing. A step that fails ends its reservoir, the others go
on; the exit code is then 1, and errors.log in the output folder holds the full error. A bathymetry that is
rejected is a result, no failure.
"""

import argparse
import sys
from collections.abc import Callable
from functools import partial
from pathlib import Path

import pandas as pd

from common import gee
from common.cli import command_parser, run_command
from common.config import use_study
from common.files import locked, read_csv, record_error, shown, write_csv
from common.passport import monthly_table, passport_file, swop_period
from common.rasters import read_band
from common.reservoirs import (
    ID_COLUMNS,
    Reservoir,
    chosen_reservoirs,
    load_reservoir,
    polygon_file,
    reservoir_keys,
    reservoir_label,
    reservoir_table,
)
from reservoir_passport import (
    step1_swop,
    step2_icesat2,
    step3_bathymetry,
    step4_time_series,
    step5_postprocessing,
    step6_icesat2_check,
)
from reservoir_passport.curve_fit import ACCEPTED
from reservoir_passport.record import STEPS
from reservoir_passport.settings import Settings, load_settings
from reservoir_passport.step3_bathymetry import EDGE_SHARE

Step = Callable[[Reservoir, Settings], str]  # returns what the printed line says
# the columns with their type; whole numbers can be missing
STATUS_COLUMNS = {
    "label": str,
    "id": int,
    "name": str,
    "swop_period": str,
    "bathymetry": str,  # accepted, rejected or missing
    "bathymetry_reason": str,  # the rule that a rejected fit breaks
    "fit_r2": float,  # R² of the curve on the single ICESat-2 dates
    "scenes_passed": "Int64",  # clear scenes
    "last_scene": str,
    "extent_at_edge": str,  # yes where the buffer may be too small
    "icesat2_dates": "Int64",
    "area_flagged": "Int64",  # scenes that fail qc_area
    "months_thin": "Int64",  # months with a scene, but fewer than THIN
    "level_rmse_m": float,  # error of the levels against ICESat-2
    "level_noise_m": float,  # median scatter of the elevations along a shoreline
    "months_above_hypsometry": "Int64",  # months with a larger water area than the DEM has
}
THIN = 3  # with fewer scenes the median of a month cannot leave out a bad one


def make_passport(
    reservoir_ids: int | list[int],
    study_file: str | Path | None = None,
    step: str | list[str] | None = None,
    offline: bool = False,
) -> pd.DataFrame | None:
    """Make the reservoir passport of one reservoir or several: all six steps, or only `step`.

    Returns the monthly table: water area (km²), water level (m above sea level) and active storage (million
    m³), indexed by the month. The step `postprocessing` makes it, so a call without this step returns None.
    A step that fails ends its reservoir and the others go on; at the end an error names every failure and
    the file that holds them in full."""
    use_study(study_file)
    reservoir_ids = list(chosen_reservoirs(reservoir_ids).index)
    # of all of them first: a mistake stops the call here, not after an hour of downloads
    settings = {reservoir_id: load_settings(reservoir_id) for reservoir_id in reservoir_ids}
    steps = chosen_steps(step, offline)
    if not offline:
        check_logins(steps, reservoir_ids)
    failures = [run_reservoir(key, settings[key], steps) for key in reservoir_ids]
    print(f"[status] {write_status(reservoir_ids)}")
    if any(failures):
        errors = shown(passport_file(reservoir_ids[0], "errors"))  # one file for all reservoirs
        raise RuntimeError("\n".join([*filter(None, failures), f"[errors] each error in full: {errors}"]))
    if "postprocessing" not in steps:
        return None
    return pd.concat([monthly_table(reservoir_id) for reservoir_id in reservoir_ids])


def main(argv: list[str]) -> int:
    """What the command line asks for; an error ends the command with its message and the exit code 1."""
    arguments = command_line(argv)
    try:
        use_study(arguments.config)
        if arguments.list:
            print_reservoirs()
        elif arguments.status:
            print(f"[status] {write_status(list(chosen_reservoirs(arguments.ids).index))}")
        else:
            make_passport(arguments.ids, arguments.config, arguments.step, arguments.offline)
    except (ValueError, OSError, RuntimeError) as error:
        raise SystemExit(str(error)) from None
    return 0


def command_line(argv: list[str]) -> argparse.Namespace:
    """The arguments of a call."""
    parser = command_parser(__doc__)
    parser.add_argument(
        "--step", action="append", choices=STEPS, help="only this step, not the ones after it"
    )
    parser.add_argument("--status", action="store_true", help="only the table passport_status.csv")
    parser.add_argument("--list", action="store_true", help="the reservoirs of the polygon file")
    return parser.parse_intermixed_args(argv)


def chosen_steps(names: str | list[str] | None, offline: bool) -> dict[str, Step]:
    """The steps of a call in their order: those named, or all of them. Stops at a name that is no step."""
    names = [names] if isinstance(names, str) else names or STEPS
    unknown = [name for name in names if name not in STEPS]
    if unknown:
        raise ValueError(f"no step {', '.join(unknown)}: the steps are {', '.join(STEPS)}")
    steps = {
        "swop": partial(step1_swop.process_reservoir, offline=offline),
        "icesat2": partial(step2_icesat2.process_reservoir, offline=offline),
        "bathymetry": step3_bathymetry.process_reservoir,
        "time_series": step4_time_series.process_reservoir,
        "postprocessing": step5_postprocessing.process_reservoir,
        "icesat2_check": step6_icesat2_check.process_reservoir,
    }
    return {name: steps[name] for name in STEPS if name in names}


def check_logins(steps: dict[str, Step], reservoir_ids: list[int]) -> None:
    """Stop at a login that is missing or refused before the first download, not after an hour of them."""
    if "swop" in steps:
        gee.connect()
    if "icesat2" in steps and not all(
        step2_icesat2.has_points(reservoir_id) for reservoir_id in reservoir_ids
    ):
        step2_icesat2.login()


def run_reservoir(reservoir_id: int, settings: Settings, steps: dict[str, Step]) -> str:
    """The steps at a reservoir; the line of the one that failed, "" where all went well. The first that fails
    ends it: the next ones would go on with what an earlier call left."""
    for name, step in steps.items():
        try:
            reservoir = load_reservoir(reservoir_id)
            print(f"[{name}] {reservoir.printed}: {step(reservoir, settings)}")
        except Exception as error:
            reason = str(error) or type(error).__name__
            failure = f"[{name}] {reservoir_label(reservoir_id)}: FAILED: {reason}"
            print(failure)
            record_error(passport_file(reservoir_id, "errors"), failure)
            return failure
    return ""


def print_reservoirs() -> None:
    """Every reservoir of the polygon file in the order of the ids."""
    table = reservoir_table()
    print(f"{'id':>10} {'area_km2':>10}  name")
    for reservoir_id, row in table.iterrows():
        print(f"{reservoir_id:>10} {row['area_km2']:>10.2f}  {row['name']}")
    print(f"[list] {shown(polygon_file())}: {len(table)} reservoir(s)")


# The table of all reservoirs, passport_status.csv -----------------------------------------------------------


def write_status(reservoir_ids: list[int]) -> str:
    """Write the rows of these reservoirs in place of their earlier ones and keep the others; what the printed
    line says."""
    path = passport_file(reservoir_ids[0], "status")  # one table for all reservoirs
    rows = pd.DataFrame(
        [status_row(reservoir_id) for reservoir_id in reservoir_ids], columns=list(STATUS_COLUMNS)
    )
    with locked(path):
        if path.exists():
            table = read_csv(path)
            again = table.set_index(ID_COLUMNS).index.isin(rows.set_index(ID_COLUMNS).index)
            rows = pd.concat([table[~again].reindex(columns=list(STATUS_COLUMNS)), rows], ignore_index=True)
        counts = [name for name, kind in STATUS_COLUMNS.items() if kind == "Int64"]
        rows[counts] = rows[counts].astype("Int64")
        write_csv(rows.sort_values(ID_COLUMNS), path)
    return f"{shown(path)}: {len(rows)} reservoir(s)"


def status_row(reservoir_id: int) -> dict[str, object]:
    """The row of a reservoir; what its reservoir passport does not have stays empty."""
    row = reservoir_keys(reservoir_id) | {"bathymetry": "missing"}
    if passport_file(reservoir_id, "swop").exists():
        row["swop_period"] = "{start}/{end}".format(**vars(swop_period(reservoir_id)))
    row |= fit_status(reservoir_id) | scene_status(reservoir_id) | series_status(reservoir_id)
    check = table_of(reservoir_id, "icesat2_metrics")
    if check is not None:
        row["level_rmse_m"] = round(float(check["rmse_m"].iloc[0]), 3)
    return row


def table_of(reservoir_id: int, name: str) -> pd.DataFrame | None:
    """A table of the reservoir passport, None where it is not there."""
    path = passport_file(reservoir_id, name)
    return read_csv(path) if path.exists() else None


def fit_status(reservoir_id: int) -> dict[str, object]:
    """The outcome of the bathymetry."""
    table, area_file = table_of(reservoir_id, "dem_fit"), passport_file(reservoir_id, "reservoir_area")
    if table is None:
        return {}
    fit = table.iloc[0]
    accepted = fit["status"] == ACCEPTED
    status = {
        "name": fit["dam_name"],
        "bathymetry": "accepted" if accepted else "rejected",
        "bathymetry_reason": "" if accepted else fit["status"],
        "fit_r2": fit.get("rsq_all"),
        "icesat2_dates": fit.get("n_dates"),
    }
    if area_file.exists():
        extent_px = (read_band(area_file, "extent")[0] == 1).sum()
        status["extent_at_edge"] = "yes" if fit["extent_edge_px"] > EDGE_SHARE * extent_px else "no"
    return status


def scene_status(reservoir_id: int) -> dict[str, object]:
    """The clear scenes."""
    scenes = table_of(reservoir_id, "scenes")
    if scenes is None:
        return {}
    clear = scenes.loc[scenes["qc_pass"], "date"]
    return {"scenes_passed": len(clear), "last_scene": clear.max() if len(clear) else ""}


def series_status(reservoir_id: int) -> dict[str, object]:
    """The quality of the time series."""
    scenes, monthly = (table_of(reservoir_id, f"time_series_{name}") for name in ("scenes", "monthly"))
    if scenes is None or monthly is None:
        return {}
    status = {
        "area_flagged": (~scenes["qc_area"]).sum(),
        "months_thin": (monthly["n_scenes"] < THIN).sum(),
    }
    if scenes["qc_level"].any():
        status["level_noise_m"] = round(float(scenes.loc[scenes["qc_level"], "dh_std"].median()), 2)
    hypsometry = table_of(reservoir_id, "hypsometry")
    if hypsometry is not None:
        above = monthly["water_area_km2"] > hypsometry["area_km2"].max()
        status["months_above_hypsometry"] = above.sum()
    return status


def command() -> int:
    """The command reservoir-passport (pyproject.toml)."""
    return run_command(main)


if __name__ == "__main__":
    sys.exit(command())
