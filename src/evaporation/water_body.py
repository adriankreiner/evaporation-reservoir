"""The water body of a reservoir in every month, from its reservoir passport (src/reservoir_passport/): water
area, level, mean depth and fetch.

The reservoir passport gives the water area of every month and the hypsometry, water area and volume against
the level, from the lowest level it observed upward. Below that level the hypsometry goes on to the bed
(with_bed), so that every month has a level and a mean depth that agree with its water area. A run can take
a depth of its own in place of this one: one for all months, or one for each.

The fetch is the length of open water along the wind, for the wind function of the models: the water area of
the month over the width of the water across the wind, the distance between the two lines along the wind that
touch the outline of the water (Zhao and Gao 2019, Fig. 2; Zhao et al. 2022). The water of a month is the
pixels that it covers first as it rises, by the surface water occurrence probability (SWOP) of the reservoir
passport, up to the water area of the month (ours: the papers take one outline for all months).
"""

from dataclasses import dataclass, replace

import numpy as np
import pandas as pd
from pyproj import Transformer
from rasterio.transform import Affine

from common.passport import monthly_table, passport_file, require
from common.rasters import read_band
from common.reservoirs import CRS, Reservoir
from evaporation.models.inputs import Monthly
from evaporation.models.penman_equation import MAX_FETCH_M
from evaporation.settings import Settings

TREND_M = 10.0  # the lowest part of the hypsometry, whose trend goes on to the bed
MIN_BED_M = 1.0  # least depth of the bed below the lowest level for this trend


def water_body(settings: Settings, reservoir: Reservoir, depth: Monthly | None = None) -> pd.DataFrame:
    """The water body in every month of the reservoir passport, one row per month:

    area_km2            water area; a month without scenes is interpolated in time
    area_observed       the month has scenes
    dry                 the month has no water, an area of 0
    level_m             the level at which the hypsometry has this area, m above sea level
    above_hypsometry    the area is beyond the largest one of the hypsometry: `level_m` and depth are bounds
    depth_m             mean depth: that of the run (`depth`), else the volume over the area
    depth_source        run, reservoir passport, or blank without a depth
    water_level_m       the level that the reservoir passport measured along the shoreline, m above sea level
    active_storage_mcm  water above the lowest level observed, million m³

    A dry month has no `level_m` and no depth. With the depth of the run no month has a `level_m`, which
    belongs to the depth of the reservoir passport. A month whose scenes gave no level has no `water_level_m`
    and no storage. A reservoir without bathymetry has only the depth of the run."""
    monthly = monthly_table(reservoir.reservoir_id)
    table = water_area(monthly["water_area_km2"])
    wet = table["area_km2"] > 0
    table = table.assign(dry=~wet, level_m=np.nan, above_hypsometry=False, depth_m=np.nan, depth_source="")
    measured = ["water_level_m", "active_storage_mcm"]
    table[measured] = np.nan
    if has_bathymetry(settings, reservoir.reservoir_id, reservoir.area_km2):
        basin, area = reservoir_basin(reservoir), table["area_km2"][wet].to_numpy()
        level, passport_depth = level_and_depth(basin, area, settings.water.min_depth_m)
        table.loc[wet, "level_m"], table.loc[wet, "depth_m"] = level, passport_depth
        table.loc[wet, "above_hypsometry"] = area > basin.area_km2.max()
        table.loc[wet, "depth_source"] = "reservoir passport"
        table[measured] = monthly[measured].reindex(table.index)
    if depth is not None:
        table.loc[wet, "depth_m"], table.loc[wet, "depth_source"] = depth, "run"  # a series goes by its month
        table.loc[wet, "level_m"], table.loc[wet, "above_hypsometry"] = np.nan, False
    return table


# The tables of the reservoir passport -----------------------------------------------------------------------


def has_bathymetry(settings: Settings, reservoir_id: int, area_km2: float) -> bool:
    """Whether the bathymetry of the reservoir passport counts: the polygon has more than `min_area_km2`, and
    the reservoir passport has a hypsometry, which it writes for an accepted fit only."""
    return area_km2 > settings.water.min_area_km2 and passport_file(reservoir_id, "hypsometry").exists()


def with_elevation(reservoir: Reservoir) -> Reservoir:
    """The reservoir with an elevation of its water surface: where neither the study nor the polygon file has
    one, the median of the terrain model of the reservoir passport over the extent of the water. Without
    this file it stays without."""
    terrain_file = passport_file(reservoir.reservoir_id, "terrain")
    if reservoir.elevation_m is not None or not terrain_file.exists():
        return reservoir
    terrain, _ = read_band(terrain_file, "terrain")
    extent, _ = read_band(require(reservoir.reservoir_id, "reservoir_area"), "extent")
    surface = np.nan_to_num(terrain[extent > 0])  # the terrain model has no value over the open sea
    return replace(reservoir, elevation_m=round(float(np.median(surface)), 1))


def water_area(observed_km2: pd.Series) -> pd.DataFrame:
    """The water area of every month from the first to the last one observed: `area_km2`, with the months
    between two observed ones interpolated in time, and `area_observed`."""
    observed = observed_km2.dropna().sort_index()
    if observed.empty:
        raise ValueError("the reservoir passport has no month with a water area")
    months = pd.date_range(observed.index[0], observed.index[-1], freq="MS", name="month")
    area = observed.reindex(months).interpolate(method="time")
    return pd.DataFrame({"area_km2": area, "area_observed": months.isin(observed.index)})


# Level and depth --------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class Basin:
    """The hypsometry of a reservoir from its bed upward: water area and volume against the level."""

    level_m: np.ndarray
    area_km2: np.ndarray
    volume_mcm: np.ndarray  # million m³ above the bed


def level_and_depth(basin: Basin, area_km2: np.ndarray, min_depth_m: float) -> tuple[np.ndarray, np.ndarray]:
    """The level (m) at which the basin has each water area, and the mean depth of this water: its volume over
    its area. Both are at least `min_depth_m` above the bed; beyond the largest area, level and volume are
    those of the lowest level that has it."""
    areas, first = np.unique(basin.area_km2, return_index=True)
    level = np.interp(area_km2, areas, basin.level_m[first])
    volume = np.interp(level, basin.level_m, basin.volume_mcm)
    return np.maximum(level, basin.level_m[0] + min_depth_m), np.maximum(volume / area_km2, min_depth_m)


def reservoir_basin(reservoir: Reservoir) -> Basin:
    """The basin of a reservoir: the hypsometry of its reservoir passport, continued to the bed (with_bed)."""
    table = pd.read_csv(passport_file(reservoir.reservoir_id, "hypsometry"))
    table = table[table["area_km2"] > 0]
    level, area, volume = (table[name].to_numpy(float) for name in ("level_m", "area_km2", "volume_mcm"))
    observed = Basin(level, area, volume - volume[0])
    if reservoir.elevation_m is None or reservoir.dam_height_m is None:
        return observed
    # the surface lies at or below the crest of the dam, so the bed lies above this elevation
    return with_bed(observed, reservoir.elevation_m - reservoir.dam_height_m)


def with_bed(observed: Basin, floor_m: float) -> Basin:
    """The basin continued below its lowest level (ours: the reservoir passport never sees this water): the
    power law area ~ (level − bed)^exponent that fits its lowest TREND_M best, with the bed between `floor_m`
    and MIN_BED_M below the lowest level. Where the floor lies higher than that, nothing bounds a trend, and
    the bed is the lowest level."""
    level, area = observed.level_m, observed.area_km2
    low = level <= level[0] + TREND_M
    fits = []  # misfit, bed and exponent
    for bed in np.arange(floor_m, level[0] - MIN_BED_M, 0.5):
        height, log_area = np.log(level[low] - bed), np.log(area[low])
        exponent, intercept = np.polyfit(height, log_area, 1)
        misfit = np.sum((log_area - (exponent * height + intercept)) ** 2)
        fits.append((float(misfit), float(bed), float(exponent)))
    if not fits:
        return observed
    _misfit, bed, exponent = min(fits)
    below = np.arange(bed, level[0], 0.1)
    share = (below - bed) / (level[0] - bed)
    volume_below = area[0] * (level[0] - bed) / (exponent + 1.0)
    return Basin(
        np.concatenate([below, level]),
        np.concatenate([area[0] * share**exponent, area]),
        np.concatenate([volume_below * share ** (exponent + 1.0), volume_below + observed.volume_mcm]),
    )


# The fetch --------------------------------------------------------------------------------------------------


def monthly_fetch(reservoir_id: int, area_km2: pd.Series, axis_deg: pd.Series) -> pd.Series:
    """The fetch of every month in m, at most 10 km, from the water area and the axis of the wind in degrees
    clockwise from north; none (NaN) in a month without water."""
    swop, grid = read_band(require(reservoir_id, "swop"), "swop")
    extent, extent_grid = read_band(require(reservoir_id, "reservoir_area"), "extent")
    if extent_grid["transform"] != grid["transform"]:
        raise ValueError("the SWOP map and the extent of the reservoir passport are on two grids")
    swop = np.where(extent > 0, swop, np.nan)
    area_km2 = area_km2.where(area_km2 > 0)
    width_m = water_widths(swop, grid["transform"], grid["crs"].to_wkt(), area_km2.dropna(), axis_deg)
    return np.minimum(area_km2 * 1e6 / width_m.reindex(area_km2.index), MAX_FETCH_M)


def water_widths(
    swop: np.ndarray, grid: Affine, crs: str, area_km2: pd.Series, axis_deg: pd.Series
) -> pd.Series:
    """The width in m of the water of every month across the axis of its wind. The water is the pixels of the
    highest SWOP that hold the water area: those of one value come together, since nothing gives an order
    within them, and an area larger than all pixels takes them all."""
    rows, cols = np.nonzero(np.isfinite(swop))
    falling, pixel_km2 = np.sort(swop[rows, cols])[::-1], abs(grid.a * grid.e) / 1e6
    n_pixels = np.ceil(area_km2 / pixel_km2).clip(upper=len(falling)).astype(int)
    centre = grid @ (cols.mean() + 0.5, rows.mean() + 0.5)
    lon, lat = Transformer.from_crs(crs, CRS, always_xy=True).transform(*centre)
    # metres east and north of the centre: this azimuthal equidistant projection keeps the distances from it
    local = Transformer.from_crs(crs, f"+proj=aeqd +lat_0={lat} +lon_0={lon} +units=m", always_xy=True)
    widths = {}
    for month, number in n_pixels.items():
        east, north = local.transform(*(grid @ row_ends(swop >= falling[number - 1])))
        axis = np.radians(axis_deg[month])
        across = east * np.cos(axis) - north * np.sin(axis)
        widths[month] = across.max() - across.min()
    return pd.Series(widths, dtype=float)


def row_ends(water: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Columns and rows of the corners of the first and the last pixel with water in each row of the grid. The
    other pixels lie between them, so these corners give the width of the water across any axis."""
    rows = np.flatnonzero(water.any(axis=1))
    first, last = water[rows].argmax(axis=1), water.shape[1] - water[rows, ::-1].argmax(axis=1)
    return np.concatenate([first, first, last, last]), np.concatenate([rows, rows + 1, rows, rows + 1])
