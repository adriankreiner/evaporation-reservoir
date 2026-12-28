"""Step 4: the water area, the water level and the active storage of every clear Sentinel-2 scene.

1. One scene: the water inside the extent of the reservoir, the false water in a ring outside it, and the
   water level, the median elevation of the DEM along the shoreline.
2. The quality flags: `qc_area` for the water area, `qc_level` for level and storage.
3. The hypsometry of the DEM (area and volume below every level) and from it the active storage of each
   scene.

It reads the masks of step 1 and the area and the DEM of step 3. Without a DEM the columns for level and
storage stay empty. Nothing is downloaded.
"""

import math
from pathlib import Path

import numpy as np
import pandas as pd
import rasterio
from scipy.ndimage import distance_transform_edt

from common.passport import passport_file, require, swop_period, write_table
from common.rasters import read_band
from common.reservoirs import Reservoir
from reservoir_passport import record
from reservoir_passport.grid import pixel_area_km2
from reservoir_passport.settings import Settings, TimeSeriesSettings

SCENE_COLUMNS = [
    "date",
    "water_area_km2",  # the water inside the extent of the reservoir
    "ring_water_km2",  # the water in the ring outside it: false water
    "water_level_m",  # the median elevation of the DEM along the shoreline
    "dh_std",  # the scatter of these elevations, m
    "n_shore_px",  # how many there are
    "level_hyps",  # the level at which the hypsometry has the water area, to compare
    "active_storage_mcm",
    "qc_area",
    "qc_shoreline",  # enough elevations, the first part of qc_level
    "qc_level",
]
RING_M = 50  # width of the ring outside the extent, where water was hardly ever seen
# a dip of the area ends with a scene back at this share of the area before it within this many days; the
# clear scenes around a dip can be 50 days apart
AREA_RECOVERY, AREA_RECOVERY_DAYS = 0.7, 60
AREA_FLOOR = 0.02  # share of the extent; with less water a few pixels decide, and no area is flagged
HYPSOMETRY_STEP_M = 0.1
NO_LEVEL = {"water_level_m": np.nan, "dh_std": np.nan, "n_shore_px": 0}


def process_reservoir(reservoir: Reservoir, settings: Settings) -> str:
    """The table of the scenes, and with a DEM the hypsometry; what the printed line says."""
    reservoir_id, rules, period = reservoir.reservoir_id, settings.time_series, settings.periods.time_series
    extent, profile = read_band(require(reservoir_id, "reservoir_area"), "extent")
    extent, grid, pixel_km2 = extent == 1, profile["transform"], pixel_area_km2(profile)
    dem_file = passport_file(reservoir_id, "dem")
    dem = read_band(dem_file, "dem_extended")[0] if dem_file.exists() else None

    # every scene is read, also those outside the time series: the limit of the shoreline scatter comes from
    # the scenes of the SWOP period, and a dip is seen against the scenes around it
    ring = ~extent & (distance_transform_edt(~extent) <= RING_M / grid.a)
    table = scene_series(clear_masks(reservoir_id), dem, extent, ring, pixel_km2)
    of_swop = swop_period(reservoir_id).contains(table["date"])
    table = flag_levels(table, of_swop, rules.dh_std_sigma, rules.min_shore_px)
    table["qc_area"] = flag_area(table, float(extent.sum()) * pixel_km2, rules)
    if dem is None:
        table = table.assign(level_hyps=np.nan, active_storage_mcm=np.nan)
    else:
        hypsometry = hypsometric_table(dem, abs(grid.a * grid.e))
        write_table(hypsometry, reservoir_id, "hypsometry")
        table = add_storage(table, hypsometry)

    table = table.loc[period.contains(table["date"]), SCENE_COLUMNS]
    if table.empty:
        raise ValueError(f"no clear scene from {period.start} to {period.end}")
    write_table(table.reset_index(drop=True), reservoir_id, "time_series_scenes")
    record.write_step(reservoir_id, "time_series", rules, period=vars(period))
    return report(table, dem is not None)


def clear_masks(reservoir_id: int) -> list[Path]:
    """The mask of every clear scene of the scene table, in the order of the dates."""
    scenes, folder = pd.read_csv(require(reservoir_id, "scenes")), passport_file(reservoir_id, "masks")
    masks = [folder / f"{day}.tif" for day in scenes.loc[scenes["qc_pass"], "date"]]
    missing = [mask.name for mask in masks if not mask.exists()]
    if missing or not masks:
        what = (
            f"{len(missing)} scene mask(s) missing, the first {missing[0]}" if missing else "no clear scene"
        )
        raise FileNotFoundError(f"{what}: run reservoir-passport {reservoir_id}")
    return masks


# 1 One scene ------------------------------------------------------------------------------------------------


def scene_series(
    masks: list[Path], dem: np.ndarray | None, extent: np.ndarray, ring: np.ndarray, pixel_km2: float
) -> pd.DataFrame:
    """One row per scene: the water inside the extent and in the ring outside it, and with a DEM the level.

    Water outside the extent (fields, other water bodies, terrain shadow) is not water of the reservoir; the
    water area of step 1 counts it.
    """
    rows = []
    for path in masks:
        with rasterio.open(path) as dataset:
            mask = dataset.read()
        water = mask[0] == 1
        inside, outside = (round(float((water & where).sum()) * pixel_km2, 4) for where in (extent, ring))
        level = NO_LEVEL if dem is None else scene_level(mask, dem)
        rows.append({"date": path.stem, "water_area_km2": inside, "ring_water_km2": outside, **level})
    return pd.DataFrame(rows)


def scene_level(mask: np.ndarray, dem: np.ndarray) -> dict[str, float]:
    """The water level of a scene in m above sea level: the median elevation of the DEM along its shoreline.

    The shoreline is one pixel wide on both sides of the edge of the water. A pixel counts where all its
    neighbours are clear, where it is no vegetated edge, and where the DEM has an elevation.
    """
    water, clear, vegetated_edge = mask == 1  # the three bands, sentinel2.MASK_BANDS
    shoreline = grown(water) & grown(~water) & ~grown(~clear) & ~vegetated_edge
    elevation = dem[shoreline & np.isfinite(dem)]
    if len(elevation) == 0:
        return NO_LEVEL
    level, scatter = float(np.median(elevation)), float(np.std(elevation))
    return {"water_level_m": level, "dh_std": scatter, "n_shore_px": len(elevation)}


def grown(mask: np.ndarray) -> np.ndarray:
    """The pixels of `mask` with their eight neighbours. Shifted copies are ten times as fast as the filters
    of scipy, and a reservoir passport has hundreds of scenes."""
    rows = mask.copy()
    rows[1:] |= mask[:-1]
    rows[:-1] |= mask[1:]
    result = rows.copy()
    result[:, 1:] |= rows[:, :-1]
    result[:, :-1] |= rows[:, 1:]
    return result


# 2 The quality flags ----------------------------------------------------------------------------------------


def flag_levels(table: pd.DataFrame, reference: pd.Series, sigma: float, min_shore_px: int) -> pd.DataFrame:
    """With `qc_shoreline`, enough elevations along the shoreline, and `qc_level`, these with a scatter
    below the mean + `sigma` x standard deviation of the `reference` scenes, those of the SWOP period: a
    longer time series then changes no flag of the past."""
    enough = table["n_shore_px"] >= min_shore_px
    scatter = table.loc[enough & reference, "dh_std"]
    limit = scatter.mean() + sigma * scatter.std(ddof=1) if len(scatter) > 1 else np.inf
    return table.assign(qc_shoreline=enough, qc_level=enough & (table["dh_std"] < limit))


def flag_area(table: pd.DataFrame, extent_km2: float, rules: TimeSeriesSettings) -> pd.Series:
    """`qc_area`: False for the scenes, in the order of their dates, whose water area cannot be right.

    A dip: one or two scenes below `area_dip` of the scene before them, followed by one that is back at
    AREA_RECOVERY of it within AREA_RECOVERY_DAYS. A reservoir does not lose 90 % of its water and have it
    back within two months; dust or haze over the water does that to a scene. False water: more than
    `ring_water_max` of the water of the scene lies in the ring outside the extent (terrain shadow, haze).
    """
    floor = AREA_FLOOR * extent_km2
    area = table["water_area_km2"].to_numpy(float)
    days = pd.to_datetime(table["date"]).to_numpy("datetime64[D]")
    dip = np.zeros(len(table), bool)
    for index in range(1, len(area)):
        before = area[index - 1]
        if before < floor or area[index] >= rules.area_dip * before:
            continue
        for after in range(index + 1, min(index + 3, len(area))):
            stays_low = (area[index:after] < rules.area_dip * before).all()
            in_time = (days[after] - days[index - 1]).astype(int) <= AREA_RECOVERY_DAYS
            if stays_low and in_time and area[after] >= AREA_RECOVERY * before:
                dip[index:after] = True
                break
    ring = table["ring_water_km2"].to_numpy(float)
    false_water = (area + ring >= floor) & (ring > rules.ring_water_max * (area + ring))
    return pd.Series(~(dip | false_water), index=table.index)


# 3 The storage ----------------------------------------------------------------------------------------------


def hypsometric_table(dem: np.ndarray, pixel_m2: float) -> pd.DataFrame:
    """The area in km² and the volume in million m³ of the DEM below every level."""
    elevation = np.sort(dem[np.isfinite(dem)].astype(np.float64))
    cumulative = np.concatenate([[0.0], np.cumsum(elevation)])
    lowest, highest = math.floor(elevation.min()), math.ceil(elevation.max())
    levels = np.round(np.arange(lowest, highest + HYPSOMETRY_STEP_M, HYPSOMETRY_STEP_M), 3)
    below = np.searchsorted(elevation, levels, side="right")
    area_km2 = below * pixel_m2 / 1e6
    volume_mcm = (levels * below - cumulative[below]) * pixel_m2 / 1e6
    return pd.DataFrame({"level_m": levels, "area_km2": area_km2, "volume_mcm": volume_mcm})


def add_storage(table: pd.DataFrame, hypsometry: pd.DataFrame) -> pd.DataFrame:
    """With the active storage of each scene at its water level, empty beyond the hypsometry, and the level at
    which the hypsometry has its water area."""
    levels, areas, volumes = (hypsometry[name].to_numpy() for name in ("level_m", "area_km2", "volume_mcm"))
    known = table["water_level_m"].between(levels.min(), levels.max())
    storage = np.where(known, np.interp(table["water_level_m"], levels, volumes), np.nan)
    level_of_area = np.interp(table["water_area_km2"], areas, levels)
    return table.assign(level_hyps=level_of_area, active_storage_mcm=storage)


def report(table: pd.DataFrame, has_dem: bool) -> str:
    """What the printed line says."""
    area, levels = table.loc[table["qc_area"], "water_area_km2"], table[table["qc_level"]]
    text = f"{len(table)} clear scenes, {len(table) - len(area)} with a flagged water area"
    if len(area):
        text += f"; water area {area.min():.2f} to {area.max():.2f} km²"
    if len(levels):
        level, storage = levels["water_level_m"], levels["active_storage_mcm"]
        text += f"; level {level.min():.1f} to {level.max():.1f} m at {len(levels)} scenes"
        text += f", active storage up to {storage.max():,.0f} million m³"
    elif has_dem:
        text += "; no scene with a water level that counts"
    return text if has_dem else f"{text}; no level and storage without a bathymetry"
