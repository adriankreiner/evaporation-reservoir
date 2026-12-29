"""The monthly evaporation of reservoirs, by the runs of the study file.

    reservoir-evaporation               every run of the study file at each of its reservoirs
    reservoir-evaporation 1642          the same at the reservoirs given by their id
    reservoir-evaporation --run ltem    one run of the study file; --run as often as needed
    reservoir-evaporation --offline     from the files on disk, without a download

Name the study file with --config <file>, or once with `export RESERVOIR_STUDY=<file>`. A reservoir needs its
reservoir passport first (reservoir-passport <id>).

A call downloads what is missing, writes the forcing table of each reservoir and the files of each run, and
then the tables of all reservoirs together. A reservoir that fails does not stop the others; the exit code is
then 1, and errors.log in the output folder holds the full error.
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from common.cli import command_parser, run_command
from common.config import use_study
from common.files import locked, record_error, shown
from common.passport import passport_file
from common.reservoirs import Reservoir, chosen_reservoirs, load_reservoir, reservoir_label
from common.versions import code_version
from evaporation import outputs
from evaporation.forcing import table
from evaporation.models.inputs import Water, check_values
from evaporation.models.model_list import MODELS
from evaporation.settings import Run, Settings, all_runs, data_file, load_settings
from evaporation.water_body import has_bathymetry, monthly_fetch, water_body, with_elevation

PACKAGES = ("evaporation", "common")  # the code of a run


def calculate_evaporation(
    reservoir_ids: int | list[int],
    study_file: str | Path | None = None,
    run: str | list[str] | None = None,
    offline: bool = False,
) -> pd.DataFrame:
    """Calculate the monthly evaporation of one reservoir or several: every run of the study file, or only
    `run`.

    Returns the monthly results of each run, one below the other and indexed by the month: the rate
    `evap_mm_day` (mm/day), the volume `evap_mcm` (million m³) and the other columns of results.csv. A run
    that fails does not stop the others; at the end an error names every failure and the file that holds
    them in full."""
    use_study(study_file)
    settings, reservoirs = load_settings(), chosen_reservoirs(reservoir_ids)
    chosen = chosen_runs(settings, run)
    for each in chosen:
        outputs.check_same_settings(settings, each, list(reservoirs.index))
    planned, missing = planned_runs(settings, chosen, reservoirs["area_km2"])
    if not offline:
        table.download(settings, {key: table.sources_needed(*runs) for key, runs in planned.items()})
    tables, failures, code = [], [], code_version(PACKAGES)
    for reservoir_id, runs in planned.items():
        with locked(data_file(settings, "forcing", reservoir_id)):  # another call at this reservoir waits
            done, failed = run_reservoir(settings, runs, reservoir_id, code)
        tables += done
        failures += failed
    outputs.write_combined(settings)
    if failures:
        failures.append(f"[errors] each error in full: {shown(data_file(settings, 'errors'))}")
    if missing or failures:
        raise RuntimeError("\n".join(missing + failures))
    return pd.concat(tables)


def main(argv: list[str]) -> int:
    """What the command line asks for; an error ends the command with its message and the exit code 1."""
    arguments = command_line(argv)
    try:
        calculate_evaporation(arguments.ids, arguments.config, arguments.run, arguments.offline)
    except (ValueError, OSError, RuntimeError) as error:
        raise SystemExit(str(error)) from None
    return 0


def command_line(argv: list[str]) -> argparse.Namespace:
    """The arguments of a call."""
    parser = command_parser(__doc__)
    parser.add_argument("--run", action="append", metavar="NAME", help="only this run of the study file")
    return parser.parse_intermixed_args(argv)


def chosen_runs(settings: Settings, run_ids: str | list[str] | None) -> list[Run]:
    """The runs of a call: those named, or every run of the study file. Stops at a name that the study file
    does not have, and at a table of the user in the folder that a call writes."""
    runs = all_runs(settings)
    run_ids = [run_ids] if isinstance(run_ids, str) else list(dict.fromkeys(run_ids or runs))
    unknown = [run_id for run_id in run_ids if run_id not in runs]
    if unknown:
        raise ValueError(f"no run {', '.join(unknown)} in the study file, which has {', '.join(runs)}")
    chosen = [runs[run_id] for run_id in run_ids]
    for run in chosen:
        if run.forcing and run.forcing.is_relative_to(settings.root):
            raise ValueError(f"{shown(run.forcing)}: a table of your own lies outside {shown(settings.root)}")
    return chosen


def planned_runs(
    settings: Settings, runs: list[Run], areas_km2: pd.Series
) -> tuple[dict[int, list[Run]], list[str]]:
    """The runs of every reservoir with a reservoir passport, by its id, without those that leave it out, and
    the printed line of every reservoir without one; the ids are the index of `areas_km2`. Stops where no run
    is left."""
    planned, missing, left = {}, [], []
    for reservoir_id, area_km2 in areas_km2.items():
        label = reservoir_label(reservoir_id)
        if not passport_file(reservoir_id, "time_series_monthly").exists():
            step = f"missing, run reservoir-passport {reservoir_id}"
            missing.append(f"[reservoir passport] {label}: FAILED: {step}")
            continue
        planned[reservoir_id] = []
        for run in runs:
            reason = left_out(settings, run, reservoir_id, area_km2)
            # a run that stands from an earlier call goes on and fails, so that no old results stay
            if reason and not data_file(settings, "results", reservoir_id, run=run.run_id).exists():
                left.append(f"[{run.run_id}] {label}: left out, {reason}")
            else:
                planned[reservoir_id].append(run)
    if not any(planned.values()):
        raise ValueError("\n".join(missing + left))
    for line in missing + left:
        print(line)
    return planned, missing


def left_out(settings: Settings, run: Run, reservoir_id: int, area_km2: float) -> str:
    """Why a run leaves a reservoir out, "" where it does not: the water has no depth, neither from the run
    nor from the bathymetry of the reservoir passport."""
    needs_bathymetry = run.depth is None and MODELS[run.model].heat_storage
    if needs_bathymetry and not has_bathymetry(settings, reservoir_id, area_km2):
        least = f"{settings.water.min_area_km2:g} km² (water > min_area_km2)"
        lacks = "the reservoir passport has no bathymetry or lacks the steps after it"
        return f"no depth: {lacks}, or its area is not above {least}; set a `depth` in `runs`"
    return ""


# The runs ---------------------------------------------------------------------------------------------------


def run_reservoir(
    settings: Settings, runs: list[Run], reservoir_id: int, code: dict[str, object]
) -> tuple[list[pd.DataFrame], list[str]]:
    """The forcing table of a reservoir, then each of its runs with its files, which record the `code`; the
    results of the runs that are done and the printed lines of those that failed."""
    forcing, tables, failures = table.write_table(settings, reservoir_id), [], []
    for run in runs:
        label = f"[{run.run_id}] {reservoir_label(reservoir_id)}"
        try:
            reservoir = with_elevation(load_reservoir(reservoir_id))
            if reason := left_out(settings, run, reservoir_id, reservoir.area_km2):
                raise ValueError(reason)
            outcome = simulate(settings, run, reservoir, forcing)
            results = outputs.write_run(settings, run, reservoir, outcome, code)
            print(f"[{run.run_id}] {reservoir.printed}: {summary(run, results, outcome)}")
            tables.append(results)
        except Exception as error:
            reason = str(error) or type(error).__name__
            failures.append(f"{label}: FAILED: {reason}")
            print(failures[-1])
            record_error(data_file(settings, "errors"), failures[-1])
            try:
                outputs.write_failure(settings, run, reservoir_id, reason, code)
            except (OSError, ValueError) as error:  # a full disk must not stop the other reservoirs
                print(f"{label}: no record of the failure: {error}")
    return tables, failures


def simulate(settings: Settings, run: Run, reservoir: Reservoir, forcing: table.Forcing) -> outputs.Outcome:
    """A run at a reservoir: what its model reads, put together month by month, and what the model gives. LEM
    and LTEM simulate the months of the warm-up too, which are left out of the outcome."""
    model, period = MODELS[run.model], settings.period.months()
    depth = run.depth
    if isinstance(depth, Path):  # a table of the user
        depth = table.own_table(depth, ["depth_m"], reservoir.reservoir_id)["depth_m"]
    months = water_body(settings, reservoir, depth)
    simulated = settings.simulated_months if model.heat_storage else period
    months = months.loc[months.index.isin(simulated)]
    absent = period.difference(months.index)
    if len(absent):
        raise ValueError(
            f"the reservoir passport has no water area in {len(absent)} month(s) of the period, the first "
            f"{absent[0]:%Y-%m}: extend its period `time_series`, or shorten `period`"
        )
    without = months.index[~months["dry"] & ~(months["depth_m"] > 0)]
    if isinstance(run.depth, Path) and len(without):
        raise ValueError(
            f"{shown(run.depth)} has no depth_m above 0 in {len(without)} month(s) with water, the first "
            f"{without[0]:%Y-%m}: the run reads {months.index[0]:%Y-%m} to {months.index[-1]:%Y-%m}"
        )
    read, origin = table.run_forcing(forcing, run, reservoir.reservoir_id)
    if model.heat_storage:
        check_values(read["wind_axis_deg"].reindex(months.index), months["area_km2"] > 0)
        months["fetch_m"] = monthly_fetch(reservoir.reservoir_id, months["area_km2"], read["wind_axis_deg"])
    months = months.join(read)
    result = model.function(months[read.columns], model_water(reservoir, months), settings.parameters)
    reported = months.index.isin(period)
    return outputs.Outcome(months[reported], result[reported], origin, f"{months.index[0]:%Y-%m}")


def model_water(reservoir: Reservoir, months: pd.DataFrame) -> Water:
    """The water body as the models take it. The benchmark reads the area alone and runs without an elevation
    too."""
    if "fetch_m" not in months:
        return Water(np.nan, np.nan, months["area_km2"])
    if reservoir.elevation_m is None:
        raise ValueError(
            "no elevation of the water surface, on which the air pressure depends: run reservoir-passport "
            f"{reservoir.reservoir_id} for its terrain model, or set the elevation in m above sea level "
            f"(per_reservoir > {reservoir.reservoir_id} > elevation_m)"
        )
    latitude = float(reservoir.geometry.centroid.y)
    return Water(latitude, reservoir.elevation_m, months["area_km2"], months["depth_m"], months["fetch_m"])


def summary(run: Run, results: pd.DataFrame, outcome: outputs.Outcome) -> str:
    """The line printed for a run that is done: its volume per year where the period has whole years, else the
    volume of the period; and the depth that it used."""
    n_months, volume = len(results), f"{results['evap_mcm'].sum():,.3f} million m³"
    if n_months % 12 == 0:
        volume = f"{results['evap_mcm'].mean() * 12:,.3f} million m³ per year"
    months = f"{n_months} months ({int(results['dry'].sum())} dry)"
    text = f"{months}, {results['evap_mm_day'].mean():.2f} mm/day, {volume}"
    if run.depth_used:
        text += f", depth: {run.depth_used}"
    if "wst_target_c" in outcome.months:
        text += f", {outcome.months['wst_target_c'].isna().sum()} month(s) without a satellite temperature"
    return text


def command() -> int:
    """The command reservoir-evaporation (pyproject.toml)."""
    return run_command(main)


if __name__ == "__main__":
    sys.exit(command())
