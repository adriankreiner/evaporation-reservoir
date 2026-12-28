"""Step 5: the time series per day, per dekad (10 days) and per month, from the table of the scenes of step
4, and their figure. Nothing is downloaded. A reservoir without a DEM has its water area in all three; the
columns for level and storage are empty."""

import numpy as np
import pandas as pd

from common.passport import passport_file, require, write_table
from common.reservoirs import ID_COLUMNS, Reservoir
from reservoir_passport import figures, record
from reservoir_passport.settings import Settings

AREA, LEVEL, STORAGE = "water_area_km2", "water_level_m", "active_storage_mcm"
FLAG = {AREA: "qc_area", LEVEL: "qc_level", STORAGE: "qc_level"}  # what a scene has to pass to count
DECIMALS = {AREA: 4, LEVEL: 3, STORAGE: 3}  # of the values per day


def process_reservoir(reservoir: Reservoir, settings: Settings) -> str:
    """The three tables and the figure; what the printed line says. This step has no settings."""
    reservoir_id = reservoir.reservoir_id
    scenes = pd.read_csv(require(reservoir_id, "time_series_scenes")).drop(columns=ID_COLUMNS)
    monthly = median_table(scenes, "month")
    write_table(daily_table(scenes), reservoir_id, "time_series_daily")
    write_table(median_table(scenes, "dekad"), reservoir_id, "time_series_dekadal")
    write_table(monthly, reservoir_id, "time_series_monthly")
    figures.plot_series(reservoir, scenes, monthly, passport_file(reservoir_id, "time_series_figure"))
    record.write_step(reservoir_id, "postprocessing")
    return f"{len(monthly)} months from {scenes['date'].iloc[0][:7]} to {scenes['date'].iloc[-1][:7]}"


def median_table(scenes: pd.DataFrame, step: str) -> pd.DataFrame:
    """The median water area, level and storage per month or dekad.

    The area rests on the scenes that pass `qc_area`, level and storage on those that pass `qc_level`. Each
    has its own number of scenes: a scene with a scattered shoreline still has a good area.
    """
    scenes = scenes.assign(step=step_of(scenes["date"], step))
    of_area, of_level = (scenes[scenes[flag]].groupby("step") for flag in ("qc_area", "qc_level"))
    area = of_area.agg(n_scenes=("date", "size"), **{AREA: (AREA, "median")})
    level = of_level.agg(
        n_scenes_level=("date", "size"), **{LEVEL: (LEVEL, "median"), STORAGE: (STORAGE, "median")}
    )
    table = area.join(level, how="outer").sort_index()
    counts = ["n_scenes", "n_scenes_level"]
    table[counts] = table[counts].fillna(0).astype(int)
    return table.rename_axis(step).reset_index()


def step_of(dates: pd.Series, step: str) -> pd.Series:
    """The month (2026-06) or the dekad (2026-06-D1: the days 1 to 10, 11 to 20, and 21 to the end of the
    month, as in the FAO-56 tables) of each date."""
    month = dates.str.slice(0, 7)
    if step == "month":
        return month
    dekad = ((dates.str.slice(8, 10).astype(int) - 1) // 10).clip(upper=2) + 1
    return month + "-D" + dekad.astype(str)


def daily_table(scenes: pd.DataFrame) -> pd.DataFrame:
    """One row per day from the first to the last scene: a straight line between the scenes that count,
    nothing before the first and after the last of them.

    Sentinel-2 passes about every five days, so most days are interpolated. `days_to_scene` (area) and
    `days_to_scene_level` (level and storage) give the distance to the nearest scene, so that whoever uses
    the table can cut a long cloudy gap.
    """
    scene_days = pd.to_datetime(scenes["date"]).to_numpy("datetime64[D]").astype(int)
    days = np.arange(scene_days.min(), scene_days.max() + 1)
    daily = pd.DataFrame({"date": days.astype("datetime64[D]").astype(str)})
    for quantity, flag in FLAG.items():
        known = (scenes[flag] & scenes[quantity].notna()).to_numpy()
        values = np.full(len(days), np.nan)
        if known.any():
            on_scenes = scenes.loc[known, quantity]
            values = np.interp(days, scene_days[known], on_scenes, left=np.nan, right=np.nan)
        daily[quantity] = values.round(DECIMALS[quantity])
    for name, flag in (("days_to_scene", "qc_area"), ("days_to_scene_level", "qc_level")):
        daily[name] = days_to_nearest(days, scene_days[scenes[flag].to_numpy()])
    return daily[["date", AREA, "days_to_scene", LEVEL, STORAGE, "days_to_scene_level"]]


def days_to_nearest(days: np.ndarray, scene_days: np.ndarray) -> pd.array:
    """The days from each day to the nearest of `scene_days` (sorted); empty without a scene."""
    if len(scene_days) == 0:
        return pd.array([pd.NA] * len(days), dtype="Int64")
    after = np.searchsorted(scene_days, days).clip(max=len(scene_days) - 1)
    before = (after - 1).clip(min=0)
    distance = np.minimum(np.abs(days - scene_days[before]), np.abs(scene_days[after] - days))
    return pd.array(distance, dtype="Int64")
