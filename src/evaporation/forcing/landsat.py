"""The water surface temperature (WST) of a reservoir from Landsat 8 and 9 (Collection 2 Level 2), the
satellite input of LTEM.

    download   the statistics of the water of every scene, computed on Google Earth Engine: one table per
               reservoir, one row per scene
    monthly    one observation per overpass with its checks, their daily series (wst_fusion.py), and of every
               month the mean and the value of the last day

The band scales are those of the Earth Engine catalogue. The core of the water, its statistics, the choice of
the scene of an overpass and the checks are ours.
"""

from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
from datetime import date, timedelta

import ee
import geopandas as gpd
import numpy as np
import pandas as pd
import shapely
from shapely.geometry import mapping
from shapely.geometry.base import BaseGeometry

from common import gee
from common.files import write_csv
from common.reservoirs import CRS, Reservoir, load_reservoir, reservoir_keys, reservoir_label
from evaporation.forcing import downloads
from evaporation.forcing.wst_fusion import daily_series
from evaporation.models.penman_equation import KELVIN
from evaporation.settings import ObservationSettings, SceneSettings, Settings, data_file

COLUMNS = ["wst_c", "wst_target_c"]
COLLECTIONS = ["LANDSAT/LC08/C02/T1_L2", "LANDSAT/LC09/C02/T1_L2"]  # on Google Earth Engine
# the band of the surface temperature, and the scales of the Earth Engine catalogue: stored value x scale +
# offset is the surface temperature (ST) in K or the surface reflectance (SR)
ST_BAND = "ST_B10"
ST_SCALE, ST_OFFSET = 0.00341802, 149.0
SR_SCALE, SR_OFFSET = 0.0000275, -0.2
# the properties of a scene (scene_statistics), each with its column of the scene table
SCENE_COLUMNS = {
    "time": "time",
    "product_id": "product_id",
    "spacecraft": "spacecraft",
    "wrs_row": "wrs_row",
    "cloud_cover": "cloud_cover",
    "st_c_p10": "st_p10_c",
    "st_c_p50": "st_median_c",
    "st_c_p90": "st_p90_c",
    "st_c_mean": "st_mean_c",
    "st_c_stdDev": "st_sd_c",
    "st_c_count": "n_pixels",
    "st_qa_k_p50": "st_qa_k",
    "emissivity_p50": "emissivity",
    "cloud_distance_km_p50": "cloud_distance_km",
    "water_m2": "water_m2",
    "clear_m2": "clear_m2",
    "area": "region_m2",
}
SPREAD_DIVISOR = 2.563  # p90 - p10 of a normal distribution, in standard deviations
MAX_RAW = 200_000  # raw values up to this count keep the percentiles exact: a water core of 180 km² at 30 m
SIMPLIFY_M = 30.0  # of the region: a Landsat pixel
STATISTICS_SCALE_M, AREA_SCALE_M = 30, 90
COMPLETE_AFTER = timedelta(days=30)  # until then scenes of the last days can still be added
REQUESTS_AT_ONCE = 8
VERSION = "product_id of each scene"  # a column of the scene table


# The download -----------------------------------------------------------------------------------------------


def download(settings: Settings, reservoir_ids: list[int]) -> None:
    """The scene table of every reservoir that has none for the window of the series. One without a polygon
    does not stop the others."""
    known, window, requests, missing = downloads.records(settings), settings.landsat.window, {}, {}
    for reservoir_id in reservoir_ids:
        name = reservoir_label(reservoir_id)
        try:
            reservoir = load_reservoir(reservoir_id)
        except (OSError, ValueError) as error:
            print(f"[download] landsat {name}: FAILED: {error}")
            continue
        requests[name] = scenes_request(settings, reservoir)
        path = data_file(settings, "landsat_scenes", reservoir_id)
        if not downloads.is_current(settings, known, path, requests[name]):
            missing[name] = reservoir
    if not missing:
        return
    if date.today() < window.end + COMPLETE_AFTER:
        raise ValueError(
            f"landsat > window ends on {window.end}: give a day at least {COMPLETE_AFTER.days} days ago, so "
            "that no scene is missing"
        )
    gee.connect()

    def fetch(name: str) -> str:
        reservoir = missing[name]
        scenes = reservoir_scenes(settings, reservoir)
        path = data_file(settings, "landsat_scenes", reservoir.reservoir_id)
        downloads.store(settings, {path: scenes.to_csv(index=False).encode()}, requests[name], VERSION)
        return f"{len(scenes)} scenes"

    downloads.fetch_each(settings, "landsat", missing, fetch)


def scenes_request(settings: Settings, reservoir: Reservoir) -> downloads.Request:
    """What the scene table of a reservoir holds: the scenes of the window over its polygon, by the settings
    of a scene and the collections, band and scales at the top of this file."""
    window, polygon = settings.landsat.window, shapely.to_wkt(reservoir.geometry, rounding_precision=6)
    # part of the download record: if one of them changes, the scenes are downloaded again
    fixed = {"collections": COLLECTIONS, "st_band": ST_BAND, "st_scale": ST_SCALE, "st_offset": ST_OFFSET}
    fixed |= {"sr_scale": SR_SCALE, "sr_offset": SR_OFFSET}
    shaped_by = (asdict(settings.landsat.scenes) | fixed, polygon)
    return downloads.Request(" and ".join(COLLECTIONS), window.start, window.end, shaped_by)


def reservoir_scenes(settings: Settings, reservoir: Reservoir) -> pd.DataFrame:
    """The statistics of every scene of the window over a reservoir, in time order (network: one request per
    year)."""
    scenes, window = settings.landsat.scenes, settings.landsat.window
    region = region_polygon(reservoir.geometry, scenes.region_buffer_m, reservoir.utm_crs)

    def of_year(year: int) -> pd.DataFrame:
        first, last = max(window.start, date(year, 1, 1)), min(window.end, date(year, 12, 31))
        label = f"landsat {reservoir_label(reservoir.reservoir_id)} {year}"
        return scene_table(gee.get_info(scene_request(scenes, region, first, last), label)["features"])

    with ThreadPoolExecutor(REQUESTS_AT_ONCE) as pool:
        tables = list(pool.map(of_year, range(window.start.year, window.end.year + 1)))
    table = pd.concat(tables, ignore_index=True)
    keys = pd.DataFrame(reservoir_keys(reservoir.reservoir_id), index=table.index)
    return pd.concat([keys, table], axis=1)


def region_polygon(polygon: BaseGeometry, buffer_m: float, utm_crs: str) -> BaseGeometry:
    """The region of a reservoir: its polygon (EPSG:4326) widened by `buffer_m` in its UTM zone `utm_crs`
    (Universal Transverse Mercator) and simplified to SIMPLIFY_M, in EPSG:4326."""
    metres = gpd.GeoSeries([polygon], crs=CRS).to_crs(utm_crs)
    return metres.buffer(buffer_m).simplify(SIMPLIFY_M).to_crs(CRS).iloc[0]


def scene_statistics(image: ee.Image, scenes: SceneSettings, area: ee.Geometry) -> ee.Feature:
    """The statistics of the water core of one scene over `area`, as a feature with the properties
    SCENE_COLUMNS. A pixel is water where it is clear (the bits qa_pixel_bits of QA_PIXEL 0), has a
    temperature and an MNDWI (modified normalised difference water index, (green - SWIR1) / (green + SWIR1))
    of the scene itself above mndwi_threshold, so that the mask follows the lake; the core is the water at
    least core_m inside any edge, a cloud or a masked pixel being one. Over the core at 30 m in the
    projection of the temperature band: the percentiles 10, 50 and 90 (exact up to MAX_RAW pixels), the mean,
    the standard deviation and the count of the surface temperature in °C, the medians of ST_QA (K), ST_EMIS
    and ST_CDIST (km); the water, clear and region areas in m² at 90 m (ours)."""
    cloud_bits = sum(1 << bit for bit in scenes.qa_pixel_bits)
    reducer = (
        ee.Reducer.percentile([10, 50, 90], maxRaw=MAX_RAW)
        .combine(ee.Reducer.mean(), sharedInputs=True)
        .combine(ee.Reducer.stdDev(), sharedInputs=True)
        .combine(ee.Reducer.count(), sharedInputs=True)
    )
    clear = image.select("QA_PIXEL").bitwiseAnd(cloud_bits).eq(0)
    green, swir = (image.select(band).multiply(SR_SCALE).add(SR_OFFSET) for band in ("SR_B3", "SR_B6"))
    raw = image.select(ST_BAND)
    mndwi = green.subtract(swir).divide(green.add(swir))
    water = mndwi.gt(scenes.mndwi_threshold).And(clear).And(raw.gt(0)).unmask(0)
    core = water.focalMin(scenes.core_m, "circle", "meters")
    layers = ee.Image.cat(
        raw.multiply(ST_SCALE).add(ST_OFFSET - KELVIN).rename("st_c"),
        image.select("ST_QA").multiply(0.01).rename("st_qa_k"),
        image.select("ST_EMIS").multiply(0.0001).rename("emissivity"),
        image.select("ST_CDIST").multiply(0.01).rename("cloud_distance_km"),
    ).updateMask(core)
    projection = raw.projection()
    core_statistics = layers.reduceRegion(
        reducer, area, crs=projection, scale=STATISTICS_SCALE_M, maxPixels=1e9
    )
    pixel_area = ee.Image.pixelArea()
    areas = ee.Image.cat(
        water.multiply(pixel_area).rename("water_m2"),
        clear.multiply(pixel_area).rename("clear_m2"),
        pixel_area,
    )
    area_sums = areas.reduceRegion(ee.Reducer.sum(), area, crs=projection, scale=AREA_SCALE_M, maxPixels=1e9)
    metadata = {
        "time": image.get("system:time_start"),
        "product_id": image.get("LANDSAT_PRODUCT_ID"),
        "spacecraft": image.get("SPACECRAFT_ID"),
        "wrs_row": image.get("WRS_ROW"),
        "cloud_cover": image.get("CLOUD_COVER"),
    }
    return ee.Feature(None, core_statistics.combine(area_sums).combine(metadata))


def scene_request(
    scenes: SceneSettings, region: BaseGeometry, start: date, end: date
) -> ee.FeatureCollection:
    """The statistics of the water core of every Landsat scene over `region` from `start` to `end` (both
    included) with a scene cloud cover below max_cloud_cover, the collections merged: one feature per scene
    (scene_statistics). An Earth Engine object, sent by get_info."""
    area = ee.Geometry(mapping(region), CRS, False)
    images = ee.ImageCollection(COLLECTIONS[0])
    for collection in COLLECTIONS[1:]:
        images = images.merge(ee.ImageCollection(collection))
    images = (
        images.filterBounds(area)
        .filterDate(*gee.ee_date_range(start, end))
        .filter(ee.Filter.lt("CLOUD_COVER", scenes.max_cloud_cover))
    )
    return ee.FeatureCollection(images.map(lambda image: scene_statistics(image, scenes, area)))


def scene_table(features: list[dict]) -> pd.DataFrame:
    """The features of scene_request as rows of the scene table, the stamp from milliseconds to a time (UTC),
    in time order; a value the statistics lack (a scene without core pixels) is NaN."""
    properties = [feature["properties"] for feature in features]
    table = pd.DataFrame(properties, columns=list(SCENE_COLUMNS))
    table = table.rename(columns=SCENE_COLUMNS)
    table["time"] = pd.to_datetime(table["time"], unit="ms")
    return table.sort_values("time", ignore_index=True)


# The months of a reservoir ----------------------------------------------------------------------------------


def monthly(settings: Settings, reservoir_id: int) -> tuple[pd.DataFrame, dict[str, object]]:
    """The water surface temperature of every month simulated at a reservoir (COLUMNS) in °C, and where it
    comes from. Its observations and their daily series are written beside the scene table."""
    reservoir, path = load_reservoir(reservoir_id), data_file(settings, "landsat_scenes", reservoir_id)
    source = downloads.source_of(settings, {path: scenes_request(settings, reservoir)})
    table = pd.read_csv(path)
    table["time"] = pd.to_datetime(table["time"], format="ISO8601")
    seen = observations(table, settings.landsat.observations)
    daily, used, series = daily_series(seen, settings.landsat.window, settings.landsat.fusion)
    for name, rows in (("landsat_observations", seen.assign(used=used)), ("landsat_daily", daily)):
        keys = pd.DataFrame(reservoir_keys(reservoir_id), index=rows.index)
        write_csv(pd.concat([keys, rows], axis=1), data_file(settings, name, reservoir_id))
    return month_temperatures(daily, settings.simulated_months), source | {"series": series}


def month_temperatures(daily: pd.DataFrame, months: pd.DatetimeIndex) -> pd.DataFrame:
    """From the daily series: `wst_c`, the mean of the month, and `wst_target_c`, the value of its last day,
    where LTEM ends the month. Both are blank in a month outside the series, which has whole months: LTEM then
    runs without a satellite temperature.

    Between two scenes the series is its seasonal curve plus an anomaly that runs in a straight line from one
    to the other: the interpolation of Zhao et al. (2020)."""
    wst = daily.set_index(pd.DatetimeIndex(daily["date"]))["wst_c"].astype(float)
    means = wst.groupby(wst.index.to_period("M")).mean()
    last_days = months + pd.offsets.MonthEnd(0)
    return pd.DataFrame(
        {
            "wst_c": means.reindex(months.to_period("M")).to_numpy(),
            "wst_target_c": wst.reindex(last_days).to_numpy(),
        },
        index=months,
    )


def observations(scenes: pd.DataFrame, rule: ObservationSettings) -> pd.DataFrame:
    """One observation per overpass (UTC day) from the scenes of a reservoir, in time order (ours).

    Of the scenes of a day it is the one with the most core pixels, then the largest distance to cloud, then
    the earliest, chosen before any check: the clear share counts the part of the region outside the scene.

    wst_c      median of the core, °C
    spread_c   (p90 - p10) / 2.563, the robust standard deviation of a normal distribution
    sigma_c    sqrt(max(spread_c, sigma_floor_c)² + retrieval_sd_c²)
    qc_pass    at least min_pixels pixels, a spread of at most max_spread_c, a clear share of the region of at
               least min_clear_share and the emissivity of water, at least min_emissivity; a missing value
               fails"""
    scenes = scenes.assign(date=scenes["time"].dt.normalize())
    best = scenes.sort_values(
        ["n_pixels", "cloud_distance_km", "time"], ascending=[False, False, True], kind="stable"
    ).drop_duplicates("date")
    best = best.sort_values("time")
    spread = (best["st_p90_c"] - best["st_p10_c"]) / SPREAD_DIVISOR
    table = pd.DataFrame(
        {
            "time_utc": best["time"],
            "date": best["date"],
            "spacecraft": best["spacecraft"],
            "wst_c": best["st_median_c"],
            "spread_c": spread,
            "n_pixels": best["n_pixels"].fillna(0).astype(int),
            "sigma_c": np.sqrt(np.maximum(spread, rule.sigma_floor_c) ** 2 + rule.retrieval_sd_c**2),
            "st_qa_k": best["st_qa_k"],
            "emissivity": best["emissivity"],
            "water_km2": best["water_m2"] / 1e6,
            "clear_share": best["clear_m2"] / best["region_m2"],
        }
    )
    table["qc_pass"] = (
        (table["n_pixels"] >= rule.min_pixels)
        & (table["spread_c"] <= rule.max_spread_c)
        & (table["clear_share"] >= rule.min_clear_share)
        & (table["emissivity"] >= rule.min_emissivity)
    )
    return table.reset_index(drop=True)
