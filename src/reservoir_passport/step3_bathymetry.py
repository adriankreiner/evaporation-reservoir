"""Step 3: which pixels belong to the reservoir, and its bathymetry.

The more often a pixel is flooded, the lower it lies. ICESat-2 measured the elevation of some of the pixels;
a falling curve through them, elevation = f(SWOP), gives that of all the others: the DEM (digital elevation
model) of the reservoir bed. The curve and the rules that it has to pass are in curve_fit.py. The area of the
reservoir has three parts:

- pool: the largest patch of nearly permanent water, where ICESat-2 reads the lake level.
- core: the regularly flooded part, where the SWOP tells the elevation: the area of the curve and of the
  DEM.
- extent: every patch that was water a few times and touches the core or the polygon, the largest extent in
  the SWOP period: water outside it does not count as water of the reservoir in step 4.

The step reads the files of steps 1 and 2. A curve that breaks a rule is a result and no failure: the table of
the fit names the rule, and the reservoir passport goes on with the water area, without level and storage. A
table of ICESat-2 points has the pixel of each point (`row`, `col`), its `date` and its elevation `ht_ortho`
in m above sea level.
"""

from dataclasses import dataclass

import geopandas as gpd
import numpy as np
import pandas as pd
from pyproj import Transformer
from rasterio import features
from rasterio.transform import rowcol
from scipy import ndimage
from shapely.geometry import shape
from shapely.ops import unary_union

from common.files import written_whole
from common.passport import passport_file, require, swop_period, write_table
from common.rasters import read_band, write_geotiff
from common.reservoirs import CRS, Reservoir
from reservoir_passport import figures, record
from reservoir_passport.curve_fit import Fit, dem_of, fit_reservoir
from reservoir_passport.settings import BathymetrySettings, Settings
from reservoir_passport.step1_swop import occurrence
from reservoir_passport.step2_icesat2 import geoid_height

HIGH_SUN_MONTHS = range(3, 11)  # March to October, north of the equator
# share of the extent along the edge of the processed area, above which the buffer may be too small
EDGE_SHARE = 0.01
HEIGHTS = ("h_ellipsoid", "ht_ortho", "ht_water_surf")  # the columns of the two tables with heights in m
SWOP_MIN, SWOP_MAX = 0.025, 0.99  # beyond them the SWOP of a pixel tells no elevation
# water that touches at a corner is one body: a diagonal shoreline must not split an arm of the reservoir
NEIGHBOURS = np.ones((3, 3), dtype=bool)
EDGE_WIDTH_PX = 3  # of the ring along the edge of the processed area
# the SWOP of the pool, lowered until this many dates have a lake level, each from this many points
POOL_SWOP = (0.95, 0.8, 0.5)
MIN_LEVEL_DATES, MIN_LEVEL_POINTS = 5, 5
MIN_HIGH_SUN_SWOP = 0.02  # of the core in the months with a high sun: terrain shadow is water in winter only
GROW_M = 50  # the core takes in the rarely flooded pixels this near to it
MIN_WATER_OBS = 3  # how often a pixel of the extent was water
# the rim, the rarely flooded pixels of the core: its top lies this far above the bulk of its ground heights
RIM_SWOP_MAX, MIN_RIM_POINTS, RIM_MARGIN_M = 0.10, 20, 2
LEVEL_MARGIN_M = 5  # of the drawdown zone below and above the lake levels


@dataclass(frozen=True)
class Maps:
    """The rasters that tell the reservoir from its surroundings, all on the grid of the SWOP map."""

    swop: np.ndarray  # NaN outside the processed area
    n_clear_obs: np.ndarray  # clear observations per pixel
    high_sun: np.ndarray  # the SWOP over the months with a high sun alone
    polygon: np.ndarray  # True inside the polygon of the reservoir
    terrain: np.ndarray  # m above sea level, NaN over the open sea


@dataclass(frozen=True)
class ReservoirArea:
    pool: np.ndarray
    core: np.ndarray
    extent: np.ndarray
    levels: pd.DataFrame  # date, lake_level in m above sea level, n_points, product
    edge_px: int  # pixels of the extent along the edge of the processed area


def process_reservoir(reservoir: Reservoir, settings: Settings) -> str:
    """Area, lake levels, fit and DEM of a reservoir; what the printed line says."""
    reservoir_id, rules = reservoir.reservoir_id, settings.bathymetry
    maps, profile = reservoir_maps(reservoir)
    ground, water = (read_points(reservoir_id, name, profile) for name in ("icesat2_atl08", "icesat2_atl13"))
    # without their offset to ATL13, centimetres, far below the margins of the area
    ground["ht_ortho"] = ground["h_ellipsoid"] - geoid_height(reservoir_id, ground)
    area = delineate(maps, water, ground, profile["transform"].a, rules)
    if not (area.extent & maps.polygon).any():
        raise ValueError("no water at the polygon: no pixel was water in three clear scenes")
    pixel_km2 = abs(profile["transform"].a * profile["transform"].e) / 1e6
    write_area(reservoir_id, area, profile, pixel_km2)

    swop = maps.swop
    if rules.reservoir_area.fit_on_core:  # other water of the processed area is not this reservoir
        swop = np.where(area.core, swop, np.nan).astype(np.float32)
    points, offset = fit_points(reservoir_id, ground, water, swop)
    low, high = window_of(rules, *elevation_window(area.levels, top_of_rim(area, ground, maps.swop)))
    excluded = [str(day) for day in rules.elevation_window.exclude_dates]
    kept = points[points["ht_ortho"].between(low, high) & ~points["date"].isin(excluded)]
    fit = fit_reservoir(kept.reset_index(drop=True), rules)
    if kept.empty and len(points):
        fit = Fit("No ICESat-2 point within the elevation window")

    facts = {
        "delta_ortho": round(offset, 3),
        "elevation_bound_low": round(low, 2),
        "elevation_bound_high": round(high, 2),
        "pool_km2": round(float(area.pool.sum()) * pixel_km2, 2),
        "extent_edge_px": area.edge_px,
    }
    write_fit(reservoir, fit, kept, facts)
    write_dem(reservoir_id, swop, profile, fit, rules.outside_swop)
    record.write_step(reservoir_id, "bathymetry", rules, period=vars(swop_period(reservoir_id)))
    text = report(fit, kept, float(area.core.sum()) * pixel_km2)
    if area.edge_px > EDGE_SHARE * area.extent.sum():
        text += "; the water reaches the edge of the processed area, a wider buffer_m may be needed"
    return text


def reservoir_maps(reservoir: Reservoir) -> tuple[Maps, dict]:
    """The rasters that tell the reservoir from its surroundings, and the rasterio profile of their grid."""
    reservoir_id = reservoir.reservoir_id
    swop, profile = read_band(require(reservoir_id, "swop"), "swop")
    n_clear_obs, _ = read_band(require(reservoir_id, "swop"), "n_clear_obs")
    terrain, _ = read_band(require(reservoir_id, "terrain"), "terrain")
    months = high_sun_months(reservoir.geometry.centroid.y)
    high_sun, _ = occurrence(require(reservoir_id, "water_frequency"), swop_period(reservoir_id), months)
    outline = gpd.GeoSeries([reservoir.geometry], crs=CRS).to_crs(profile["crs"])
    polygon = features.geometry_mask(outline, swop.shape, profile["transform"], invert=True)
    return Maps(swop, n_clear_obs, high_sun, polygon, terrain), profile


def high_sun_months(latitude: float) -> list[int]:
    """HIGH_SUN_MONTHS, south of the equator half a year later."""
    return [month if latitude >= 0 else (month + 5) % 12 + 1 for month in HIGH_SUN_MONTHS]


# The pixels of the reservoir --------------------------------------------------------------------------------


def delineate(
    maps: Maps, water: pd.DataFrame, ground: pd.DataFrame, pixel_m: float, settings: BathymetrySettings
) -> ReservoirArea:
    """Pool, lake levels, core and extent of a reservoir from its maps and its points of ICESat-2."""
    processed, swop = np.isfinite(maps.swop), np.nan_to_num(maps.swop)
    wet = processed & (swop >= settings.outside_swop)
    pool, levels = pool_and_levels(swop, main_patch(wet, maps.polygon), water, ground)
    reference = reference_level(maps.terrain, pool, levels)
    low = maps.terrain <= reference + settings.reservoir_area.flood_margin_m  # False over the open sea
    floodable = processed & (low | np.isnan(maps.terrain[pool]).all())  # no rule without a terrain model
    in_high_sun = np.nan_to_num(maps.high_sun) >= MIN_HIGH_SUN_SWOP
    regular = main_patch(wet & floodable & in_high_sun, maps.polygon)
    near = ndimage.distance_transform_edt(~regular) <= GROW_M / pixel_m if regular.any() else regular
    core = regular | (processed & ~wet & near)
    # the frequency of a month is stored in whole percent, so that three observations can read 2.97
    n_water = swop * np.nan_to_num(maps.n_clear_obs)
    ever = floodable & (n_water >= MIN_WATER_OBS - 0.25)
    extent = patches_touching(ever, regular | maps.polygon) | core
    inner = ndimage.binary_erosion(processed, structure=NEIGHBOURS, iterations=EDGE_WIDTH_PX)
    return ReservoirArea(pool, core, extent, levels, int((extent & ~inner).sum()))


def main_patch(mask: np.ndarray, reference: np.ndarray | None = None) -> np.ndarray:
    """The connected patch of `mask` with the most pixels inside `reference`; the largest patch without a
    reference, or where none touches it."""
    labels, count = ndimage.label(mask, structure=NEIGHBOURS)
    if count == 0:
        return np.zeros(mask.shape, dtype=bool)
    sizes = np.zeros(count + 1, dtype=np.int64)
    if reference is not None:
        sizes = np.bincount(labels[reference & mask], minlength=count + 1)
    if sizes.max() == 0:
        sizes = np.bincount(labels.ravel(), minlength=count + 1)
        sizes[0] = 0
    return labels == int(sizes.argmax())


def patches_touching(mask: np.ndarray, seed: np.ndarray) -> np.ndarray:
    """Every connected patch of `mask` that holds a pixel of `seed`."""
    labels, count = ndimage.label(mask, structure=NEIGHBOURS)
    keep = np.zeros(count + 1, dtype=bool)
    keep[np.unique(labels[seed & mask])] = True
    return keep[labels]


def pool_and_levels(
    swop: np.ndarray, body: np.ndarray, water: pd.DataFrame, ground: pd.DataFrame
) -> tuple[np.ndarray, pd.DataFrame]:
    """The pool within the main body of water, and the lake levels read over it.

    The pool always lies at lake level, which an inflowing river or a pond upstream does not. A reservoir that
    is rarely full has a small pool, so the SWOP is lowered until enough dates result.
    """
    for pool_swop in POOL_SWOP:
        pool = main_patch(body & (swop >= pool_swop))
        levels = lake_levels(water, ground, pool)
        if len(levels) >= MIN_LEVEL_DATES:
            break
    return pool, levels


def lake_levels(water: pd.DataFrame, ground: pd.DataFrame, pool: np.ndarray) -> pd.DataFrame:
    """The lake level of each ICESat-2 date, the median elevation of its points over the pool: from ATL13, and
    from ATL08 on the dates that ATL13 does not cover, since over water it gives the water surface too."""
    of_product = []
    for product, points in (("ATL13", water), ("ATL08", ground)):
        heights = points[at_points(pool, points)].groupby("date")["ht_ortho"]
        levels = pd.DataFrame({"lake_level": heights.median(), "n_points": heights.size()})
        of_product.append(levels[levels["n_points"] >= MIN_LEVEL_POINTS].assign(product=product))
    from_water, from_ground = of_product
    levels = pd.concat([from_water, from_ground[~from_ground.index.isin(from_water.index)]])
    return levels.sort_index().rename_axis("date").reset_index()


def reference_level(terrain: np.ndarray, pool: np.ndarray, levels: pd.DataFrame) -> float:
    """The level that the terrain is compared with, in m above sea level: the higher of the lake surface in
    the terrain model and the highest lake level. So a reservoir that stood low when the terrain was
    surveyed, or that ICESat-2 never saw full, keeps its upper part. NaN without either."""
    references = [float(levels["lake_level"].max())] if len(levels) else []
    if np.isfinite(terrain[pool]).any():
        references.append(float(np.nanmedian(terrain[pool])))
    return max(references, default=np.nan)


# The elevations of the drawdown zone ------------------------------------------------------------------------


def top_of_rim(area: ReservoirArea, ground: pd.DataFrame, swop: np.ndarray) -> float:
    """The top of the rarely flooded rim of the core in m above sea level: the upper quartile of its ground
    heights plus 1.5 interquartile ranges and a margin. NaN with too few points."""
    of_points = at_points(swop, ground)
    on_rim = at_points(area.core, ground) & (of_points > SWOP_MIN) & (of_points <= RIM_SWOP_MAX)
    heights = ground["ht_ortho"].to_numpy()[on_rim]
    if len(heights) < MIN_RIM_POINTS:
        return np.nan
    lower, upper = np.quantile(heights, [0.25, 0.75])
    return float(upper + 1.5 * (upper - lower) + RIM_MARGIN_M)


def elevation_window(levels: pd.DataFrame, rim_top: float) -> tuple[float, float]:
    """The lowest and the highest elevation of the drawdown zone in m above sea level: the 5 % and the 95 %
    quantile of the lake levels with a margin, the upper one raised to the top of the rim. Infinite without
    lake levels.

    ICESat-2 passes on few dates and rarely at the highest water: its lake levels alone would cut the rarely
    flooded ground, whose heights it measured."""
    if levels.empty:
        return -np.inf, np.inf
    low, high = levels["lake_level"].quantile([0.05, 0.95])
    return float(low) - LEVEL_MARGIN_M, float(np.nanmax([high + LEVEL_MARGIN_M, rim_top]))


def window_of(rules: BathymetrySettings, low: float, high: float) -> tuple[float, float]:
    """The plausible elevations: what the study sets for the reservoir, else those of its drawdown zone."""
    own = rules.elevation_window
    return (low if own.min_elev is None else own.min_elev), (high if own.max_elev is None else own.max_elev)


# The points of ICESat-2 -------------------------------------------------------------------------------------


def read_points(reservoir_id: int, name: str, profile: dict) -> pd.DataFrame:
    """The points of the table `name` (icesat2_atl08 or icesat2_atl13) from the SWOP period, each once, with
    their pixel (`row`, `col`) on the grid of the rasterio profile; those off the grid are left out.

    The SWOP tells how low a pixel lay in its period, and sediment changes the bed: heights of other years do
    not belong to the map."""
    table = pd.read_csv(require(reservoir_id, name))
    heights = [column for column in HEIGHTS if column in table]
    table = table.astype(dict.fromkeys(heights, float))  # an empty table is read as text
    table = table[swop_period(reservoir_id).contains(table["date"])].drop_duplicates()
    to_grid = Transformer.from_crs(CRS, profile["crs"], always_xy=True)
    x, y = to_grid.transform(table["lon"].to_numpy(float), table["lat"].to_numpy(float))
    row, col = (np.asarray(index, int) for index in rowcol(profile["transform"], x, y))
    on_grid = (row >= 0) & (row < profile["height"]) & (col >= 0) & (col < profile["width"])
    return table.assign(row=row, col=col)[on_grid].reset_index(drop=True)


def at_points(raster: np.ndarray, points: pd.DataFrame) -> np.ndarray:
    """The value of a raster at the pixel of every point."""
    return raster[points["row"], points["col"]]


def fit_points(
    reservoir_id: int, ground: pd.DataFrame, water: pd.DataFrame, swop: np.ndarray
) -> tuple[pd.DataFrame, float]:
    """The points of the fit, those of the ground (ATL08) before those of the water (ATL13): SWOP, elevation
    in m above sea level, date and product. `swop` is NaN where the curve is not fitted.

    ATL13 comes with heights above sea level, ATL08 only with those above the ellipsoid. The second value is
    the mean difference in m between the heights of ATL13 and those that the geoid gives for them; it is
    added to the ground, so that the two products fit together.
    """
    low, high = max(SWOP_MIN, np.nanmin(swop, initial=1)), min(SWOP_MAX, np.nanmax(swop, initial=0))
    ground, water = (points.assign(swop=at_points(swop, points)) for points in (ground, water))
    ground, water = (points[(points["swop"] > low) & (points["swop"] < high)] for points in (ground, water))
    offset = 0.0
    if len(water):
        by_geoid = water["ht_water_surf"] - geoid_height(reservoir_id, water)
        offset = float(np.nanmean(water["ht_ortho"] - by_geoid))
    ground = ground.assign(ht_ortho=ground["h_ellipsoid"] - geoid_height(reservoir_id, ground) + offset)
    tables = [ground.assign(product="ATL08"), water.assign(product="ATL13")]
    points = pd.concat(
        [table[["swop", "ht_ortho", "date", "product"]] for table in tables], ignore_index=True
    )
    return points.dropna(subset=["ht_ortho"]), offset


# The files --------------------------------------------------------------------------------------------------


def write_area(reservoir_id: int, area: ReservoirArea, profile: dict, pixel_km2: float) -> None:
    """Core and extent as the bands of a raster and as the layers of a GeoPackage, and the lake levels."""
    masks = {"core": area.core, "extent": area.extent}
    bands = {name: mask.astype(np.uint8) for name, mask in masks.items()}
    write_geotiff(passport_file(reservoir_id, "reservoir_area"), bands, profile["transform"], profile["crs"])
    with written_whole(passport_file(reservoir_id, "reservoir_outline"), keep_suffix=True) as part:
        for name, mask in masks.items():
            if not mask.any():
                continue
            pixels = features.shapes(bands[name], mask=mask, transform=profile["transform"])
            outline = unary_union([shape(geometry) for geometry, _value in pixels])
            table = {"part": [name], "area_km2": [round(float(mask.sum()) * pixel_km2, 2)]}
            frame = gpd.GeoDataFrame(table, geometry=[outline], crs=profile["crs"]).to_crs(CRS)
            frame.to_file(part, layer=name, driver="GPKG")
    write_table(area.levels.assign(lake_level=area.levels["lake_level"].round(3)), reservoir_id, "lake_level")


def write_fit(reservoir: Reservoir, fit: Fit, points: pd.DataFrame, facts: dict) -> None:
    """The table of the fit, one row; what each ICESat-2 date gave; and the figure, none without a point."""
    row = {"dam_name": reservoir.name, "status": fit.status, **facts, **fit.quality}
    row["n_dates"] = points["date"].nunique()
    write_table(pd.DataFrame([row]), reservoir.reservoir_id, "dem_fit")
    write_table(fit.dates, reservoir.reservoir_id, "dem_dates")
    figure = passport_file(reservoir.reservoir_id, "dem_fit_figure")
    figure.unlink(missing_ok=True)  # that of an earlier call
    if len(points):
        figures.plot_fit(reservoir, fit, points, figure)


def write_dem(reservoir_id: int, swop: np.ndarray, profile: dict, fit: Fit, outside_swop: float) -> None:
    """The DEM of an accepted fit. That of an earlier call goes, and with it its hypsometry, which step 4
    makes anew: a file that stays would count as the sign of an accepted fit."""
    for name in ("dem", "hypsometry"):
        passport_file(reservoir_id, name).unlink(missing_ok=True)
    if fit.accepted:
        bands = dem_of(swop, fit, outside_swop)
        write_geotiff(passport_file(reservoir_id, "dem"), bands, profile["transform"], profile["crs"], np.nan)


def report(fit: Fit, points: pd.DataFrame, core_km2: float) -> str:
    """What the printed line says of the fit."""
    text = f"no bathymetry: {fit.status.rstrip('.')}"
    if fit.accepted:
        low, high = fit.quality["min_elev_perc_fit"], fit.quality["max_elev_perc_fit"]
        text = f"bathymetry of {core_km2:.2f} km² from {low} to {high} m, R² {fit.quality['rsq_all']:.2f}"
    return f"{text}; {len(points):,} ICESat-2 points on {points['date'].nunique()} dates"
