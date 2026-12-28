"""Step 6: the water levels of step 4 against the lake levels that ICESat-2 measured (step 3).

This is no independent validation: the DEM is built from heights of ICESat-2, and its lake levels set the
range of elevations of the curve. It checks the way from a shoreline to a level. Nothing is downloaded.
"""

import numpy as np
import pandas as pd
from scipy.stats import pearsonr, spearmanr

from common.passport import passport_file, require, write_table
from common.reservoirs import Reservoir
from reservoir_passport import record
from reservoir_passport.settings import Settings

MAX_DAY_GAP = 3  # between a pass of ICESat-2 and the scene that it is compared with
PAIR_COLUMNS = [
    "date_icesat2",
    "lake_level",  # ICESat-2, m above sea level
    "n_points",
    "product",
    "date_s2",
    "water_level_m",  # Sentinel-2
    "level_hyps",
    "day_gap",
    "diff",  # Sentinel-2 less ICESat-2
]


def process_reservoir(reservoir: Reservoir, settings: Settings) -> str:
    """The pairs of levels and their agreement; what the printed line says. This step has no settings."""
    text = compare_levels(reservoir.reservoir_id)
    record.write_step(reservoir.reservoir_id, "icesat2_check")
    return text


def compare_levels(reservoir_id: int) -> str:
    """Write the pairs and their agreement, or remove those of an earlier DEM where there is nothing to
    compare; what the printed line says."""
    series = pd.read_csv(require(reservoir_id, "time_series_scenes"), parse_dates=["date"])
    lake = pd.read_csv(require(reservoir_id, "lake_level"), parse_dates=["date"])
    scenes = series.loc[series["qc_level"], ["date", "water_level_m", "level_hyps"]]
    if scenes.empty or lake.empty:
        for name in ("icesat2_pairs", "icesat2_metrics"):
            passport_file(reservoir_id, name).unlink(missing_ok=True)
        return f"nothing to compare: no {'water level' if scenes.empty else 'lake level of ICESat-2'}"
    pairs = match_pairs(scenes, lake)
    agreement = metrics(pairs)
    write_table(pairs[PAIR_COLUMNS], reservoir_id, "icesat2_pairs")
    row = {**agreement, "n_icesat2": len(lake), "n_s2": len(scenes)}
    write_table(pd.DataFrame([row]), reservoir_id, "icesat2_metrics")
    if pairs.empty:
        return f"nothing to compare: no scene within {MAX_DAY_GAP} days of the {len(lake)} lake levels"
    bias, rmse = agreement["bias_m"], agreement["rmse_m"]
    return f"level error {rmse:.2f} m (root mean square), bias {bias:+.2f} m, {len(pairs)} pairs"


def match_pairs(scenes: pd.DataFrame, lake: pd.DataFrame) -> pd.DataFrame:
    """The nearest scene within MAX_DAY_GAP days of every lake level that has one."""
    pairs = pd.merge_asof(
        lake.rename(columns={"date": "date_icesat2"}).sort_values("date_icesat2"),
        scenes.rename(columns={"date": "date_s2"}).sort_values("date_s2"),
        left_on="date_icesat2",
        right_on="date_s2",
        direction="nearest",
        tolerance=pd.Timedelta(days=MAX_DAY_GAP),
    ).dropna(subset=["date_s2"])
    pairs["day_gap"] = (pairs["date_s2"] - pairs["date_icesat2"]).dt.days
    pairs["diff"] = pairs["water_level_m"] - pairs["lake_level"]
    return pairs.reset_index(drop=True)


def metrics(pairs: pd.DataFrame) -> dict[str, float]:
    """How well the levels agree: bias, root mean square error with and without it, median difference (all
    in m), correlation, and the range of the levels over that of ICESat-2."""
    names = (
        "bias_m",
        "rmse_m",
        "rmse_unbiased_m",
        "median_abs_diff_m",
        "pearson_r",
        "spearman_r",
        "range_ratio",
    )
    result = {"n_pairs": len(pairs)} | dict.fromkeys(names, np.nan)
    difference = pairs["diff"].to_numpy(float)
    if len(pairs):
        result["bias_m"] = float(difference.mean())
        result["rmse_m"] = float(np.sqrt(np.mean(difference**2)))
        result["rmse_unbiased_m"] = float(difference.std(ddof=0))
        result["median_abs_diff_m"] = float(np.median(np.abs(difference)))
    if len(pairs) > 2:
        lake, level = pairs["lake_level"], pairs["water_level_m"]
        result["pearson_r"] = float(pearsonr(lake, level).statistic)
        result["spearman_r"] = float(spearmanr(lake, level).statistic)
        if np.ptp(lake) > 0:
            result["range_ratio"] = float(np.ptp(level) / np.ptp(lake))
    return result
