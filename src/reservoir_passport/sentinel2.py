"""The water of the Sentinel-2 scenes, classified on Google Earth Engine: the table of the scenes of a
period, and the mask of one scene. Earth Engine computes only; nothing is stored there.

A pixel is water where its MNDWI (modified normalised difference water index; Xu 2006) is above a threshold,
which is found for every scene by Otsu's method on the pixels along the water edges (Donchyts et al. 2016).
Clouds are masked with Cloud Score+ (Pasquarella et al. 2023).
"""

from dataclasses import replace
from datetime import date, timedelta

import ee
import numpy as np
import pandas as pd
import rasterio
from shapely.geometry import mapping
from shapely.geometry.base import BaseGeometry

from common import gee
from reservoir_passport.grid import PIXEL_M, ProcessedArea, RasterGrid, without_islands

COLLECTION = "COPERNICUS/S2_HARMONIZED"  # Level-1C, top of atmosphere; Level-2A starts only in 2017
CLOUD_SCORE_COLLECTION, CLOUD_SCORE_BAND = "GOOGLE/CLOUD_SCORE_PLUS/V1/S2_HARMONIZED", "cs_cdf"
# the threshold of a scene: MNDWI is capped above, and edges below OTSU_MIN_VALUE are left out
MNDWI_CAP, OTSU_MIN_VALUE = 0.3, -0.3
CANNY_THRESHOLD, CANNY_SIGMA = 0.7, 0.7
OTSU_SCALE_M = 30  # of the edges and their histogram
HISTOGRAM_BUCKETS = 255
MIN_EDGE_PIXELS, FALLBACK_THRESHOLD = 200, 0.0  # with fewer edge pixels the threshold is that of Xu (2006)
VEGETATION_NDVI = 0.5  # a shoreline next to a higher NDVI (vegetation index) is a vegetated edge
OUTSIDE = 255  # of a mask, where it has no value
MAX_PIXELS = 1e9  # of a sum over the processed area; the largest reservoir so far has below 1e8
# Earth Engine sends at most 48 MB per request; a mask arrives as three bands of 16 bits, 6 bytes per pixel
MAX_REQUEST_PIXELS = 7_000_000
# the table of the scenes, one row per date; areas in m²
COLUMNS = ["date", "time_start", "image_ids", "aoi_area_m2", "observed_area_m2", "clear_area_m2"]
COLUMNS += ["water_area_m2", "otsu_threshold", "threshold_source"]
MASK_BANDS = ("water", "clear", "veg_edge")


def classification(cloud_score_threshold: float) -> dict[str, object]:
    """Every value that shapes a mask. A reservoir passport keeps those it was built with."""
    return {
        "s2_collection": COLLECTION,
        "cloud_score_collection": CLOUD_SCORE_COLLECTION,
        "cloud_score_band": CLOUD_SCORE_BAND,
        "cloud_score_threshold": cloud_score_threshold,
        "mndwi_cap": MNDWI_CAP,
        "otsu_min_value": OTSU_MIN_VALUE,
        "canny_threshold": CANNY_THRESHOLD,
        "canny_sigma": CANNY_SIGMA,
        "otsu_scale_m": OTSU_SCALE_M,
        "area_scale_m": PIXEL_M,
        "min_edge_pixels": MIN_EDGE_PIXELS,
        "fallback_mndwi_threshold": FALLBACK_THRESHOLD,
        "th_veg": VEGETATION_NDVI,
    }


# The two requests -------------------------------------------------------------------------------------------


def scene_table(area: ProcessedArea, start: date, end: date, cloud_score_threshold: float) -> pd.DataFrame:
    """One row per date with a scene from `start` to `end` (COLUMNS). A period that Earth Engine cannot
    compute in its time is split in two."""
    region = processed_region(area.shape, area.buffer_m)
    images, n_dropped = sentinel2_images(region, start, end)
    rows = daily_mosaics(images).map(
        lambda mosaic: scene_row(mosaic, region, cloud_score_threshold, area.grid.crs)
    )
    table, label = ee.FeatureCollection(rows).set("n_dropped", n_dropped), f"scenes {start} to {end}"
    try:
        answer = gee.request(table.getInfo, label, give_up=timed_out)
    except gee.EarthEngineError as error:
        if not timed_out(error) or start == end:
            raise
        middle = start + (end - start) // 2
        print(f"  [{label}] too much for one request; split at {middle}")
        halves = ((start, middle), (middle + timedelta(days=1), end))
        parts = [scene_table(area, *half, cloud_score_threshold) for half in halves]
        return pd.concat(parts, ignore_index=True)
    if n_missing := answer["properties"]["n_dropped"]:
        print(f"  [{label}] {n_missing} image(s) without Cloud Score+ left out")
    return pd.DataFrame([row["properties"] for row in answer["features"]], columns=COLUMNS)


def scene_mask(area: ProcessedArea, day: str, threshold: float, cloud_score_threshold: float) -> np.ndarray:
    """The scene of `day` (YYYY-MM-DD) on the grid of the area, classified with the MNDWI `threshold`: the
    bands MASK_BANDS, 1 where true."""
    region, acquired = processed_region(area.shape, area.buffer_m), date.fromisoformat(day)
    images, _n_dropped = sentinel2_images(region, acquired, acquired)
    mosaic = ee.Image(daily_mosaics(images).first())
    image = mask_image(mosaic, ee.Number(threshold), cloud_score_threshold, region)
    return gee.request(lambda: download_pixels(image, area.grid), f"mask {day}")


def timed_out(error: BaseException) -> bool:
    return "computation timed out" in str(error).lower()


def download_pixels(image: ee.Image, grid: RasterGrid) -> np.ndarray:
    """The bands of `image` on the grid. A grid of more than MAX_REQUEST_PIXELS comes in blocks of rows."""
    rows_per_block = max(1, MAX_REQUEST_PIXELS // grid.width)
    blocks = []
    for first_row in range(0, grid.height, rows_per_block):
        n_rows = min(rows_per_block, grid.height - first_row)
        block = replace(grid, y_max=grid.y_max - first_row * PIXEL_M, height=n_rows)
        request = {"expression": image, "fileFormat": "GEO_TIFF", "grid": pixel_grid(block)}
        with rasterio.MemoryFile(ee.data.computePixels(request)) as memory, memory.open() as dataset:
            pixels = dataset.read()
        if pixels.shape[1:] != block.shape:
            raise ValueError(f"the download has the shape {pixels.shape[1:]}, expected {block.shape}")
        blocks.append(pixels)
    return np.concatenate(blocks, axis=1)


def pixel_grid(grid: RasterGrid) -> dict[str, object]:
    """The grid as Earth Engine takes it, so that every download has the same pixels."""
    transform = {
        "scaleX": PIXEL_M,
        "shearX": 0.0,
        "translateX": grid.x_min,
        "shearY": 0.0,
        "scaleY": -PIXEL_M,
        "translateY": grid.y_max,
    }
    size = {"width": grid.width, "height": grid.height}
    return {"crsCode": grid.crs, "affineTransform": transform, "dimensions": size}


# The scenes -------------------------------------------------------------------------------------------------


def processed_region(polygon: BaseGeometry, buffer_m: int) -> ee.Geometry:
    """The polygon without its islands, widened by `buffer_m`."""
    shell = mapping(without_islands(polygon))
    return ee.Geometry(shell, "EPSG:4326", geodesic=False).buffer(buffer_m, 1)


def sentinel2_images(region: ee.Geometry, start: date, end: date) -> tuple[ee.ImageCollection, ee.Number]:
    """The images over the region with their Cloud Score+ band, and the number of images that have none:
    linkCollection leaves them out without a word."""
    images, cloud_scores = (
        ee.ImageCollection(name).filterBounds(region).filterDate(*gee.ee_date_range(start, end))
        for name in (COLLECTION, CLOUD_SCORE_COLLECTION)
    )
    linked = images.linkCollection(cloud_scores, [CLOUD_SCORE_BAND])
    return linked, images.size().subtract(linked.size())


def daily_mosaics(images: ee.ImageCollection) -> ee.ImageCollection:
    """One mosaic per date: a reservoir can lie on several tiles of one overpass."""
    dated = images.map(
        lambda image: image.set("date", ee.Date(image.get("system:time_start")).format("YYYY-MM-dd"))
    )
    grouped = ee.Join.saveAll(matchesKey="tiles", ordering="system:time_start").apply(
        dated.distinct("date"), dated, ee.Filter.equals(leftField="date", rightField="date")
    )

    def mosaic(group: ee.Feature) -> ee.Image:
        tiles = ee.ImageCollection.fromImages(group.get("tiles"))
        first = ee.Image(tiles.first())
        return tiles.mosaic().set(
            {
                "date": group.get("date"),
                "system:time_start": first.get("system:time_start"),
                "image_ids": tiles.aggregate_array("system:index").join(";"),
            }
        )

    return ee.ImageCollection(grouped.map(mosaic))


def scene_row(mosaic: ee.Image, region: ee.Geometry, cloud_score_threshold: float, crs: str) -> ee.Feature:
    """The row of a date (COLUMNS)."""
    clear = clear_mask(mosaic, cloud_score_threshold)
    otsu = edge_guided_otsu(mndwi(mosaic).updateMask(clear), region, crs)
    threshold = ee.Number(otsu.get("threshold"))
    water = water_image(mosaic, threshold, cloud_score_threshold)
    layers = ee.Image.cat([ee.Image.constant(1).rename("aoi"), observed_mask(mosaic), water])
    areas = layers.multiply(ee.Image.pixelArea()).reduceRegion(
        reducer=ee.Reducer.sum(), geometry=region, scale=PIXEL_M, crs=crs, maxPixels=MAX_PIXELS
    )
    return ee.Feature(
        None,
        {
            "date": mosaic.get("date"),
            "time_start": ee.Date(mosaic.get("system:time_start")).format("YYYY-MM-dd'T'HH:mm:ss'Z'"),
            "image_ids": mosaic.get("image_ids"),
            "aoi_area_m2": areas.get("aoi"),
            "observed_area_m2": areas.get("observed"),
            "clear_area_m2": areas.get("clear"),
            "water_area_m2": areas.get("water"),
            "otsu_threshold": threshold,
            "threshold_source": otsu.get("source"),
        },
    )


# The masks --------------------------------------------------------------------------------------------------


def observed_mask(image: ee.Image) -> ee.Image:
    """1 where the image has data, else 0: Level-1C has gaps as masked pixels or as a reflectance of 0."""
    return image.select("B3").unmask(0).gt(0).rename("observed")


def clear_mask(image: ee.Image, cloud_score_threshold: float) -> ee.Image:
    """1 where the image has data and Cloud Score+ is at least the threshold, else 0."""
    clear = image.select(CLOUD_SCORE_BAND).gte(cloud_score_threshold).unmask(0)
    return clear.And(observed_mask(image)).rename("clear")


def mndwi(image: ee.Image) -> ee.Image:
    """(green - shortwave infrared) / (green + shortwave infrared) (Xu 2006)."""
    return image.normalizedDifference(["B3", "B11"]).rename("mndwi")


def ndvi(image: ee.Image) -> ee.Image:
    """Normalised difference vegetation index: (near infrared - red) / (near infrared + red)."""
    return image.normalizedDifference(["B8", "B4"]).rename("ndvi")


def water_image(mosaic: ee.Image, threshold: ee.Number, cloud_score_threshold: float) -> ee.Image:
    """The bands `water`, a clear pixel with an MNDWI above the threshold, and `clear`."""
    clear = clear_mask(mosaic, cloud_score_threshold)
    water = mndwi(mosaic).gt(threshold).updateMask(clear).unmask(0).rename("water")
    return ee.Image.cat([water, clear])


def mask_image(
    mosaic: ee.Image, threshold: ee.Number, cloud_score_threshold: float, region: ee.Geometry
) -> ee.Image:
    """The bands MASK_BANDS inside the region. `veg_edge` is the shoreline next to vegetation, where step 4
    reads no water level."""
    masks = water_image(mosaic, threshold, cloud_score_threshold)
    neighbours = {"radius": PIXEL_M, "kernelType": "square", "units": "meters"}
    water, vegetated = masks.select("water"), ndvi(mosaic).unmask(0).gt(VEGETATION_NDVI)
    # one pixel on both sides of the edge of the water
    shoreline = water.focal_max(**neighbours).subtract(water.focal_min(**neighbours))
    veg_edge = shoreline.And(vegetated.focal_max(**neighbours)).rename("veg_edge")
    return ee.Image.cat([masks, veg_edge]).toUint8().clip(region).unmask(OUTSIDE)


# The threshold of a scene -----------------------------------------------------------------------------------


def edge_guided_otsu(mndwi_image: ee.Image, region: ee.Geometry, crs: str) -> ee.Dictionary:
    """The MNDWI threshold of a scene from the histogram along its Canny edges (Donchyts et al. 2016):
    `threshold`, and `source`, which is "otsu" or "fallback".

    Along the shoreline water and land have about the same number of pixels, also where the reservoir is a
    small part of the region. The fallback is taken with too few edge pixels and for an implausible value.
    """
    capped = mndwi_image.min(MNDWI_CAP)
    # the mask is eroded, so that the border of a cloud is no shoreline
    valid = capped.mask().focal_min(radius=3 * OTSU_SCALE_M, kernelType="circle", units="meters")
    edges = ee.Algorithms.CannyEdgeDetector(image=capped, threshold=CANNY_THRESHOLD, sigma=CANNY_SIGMA)
    edges = edges.multiply(valid).updateMask(capped.gt(OTSU_MIN_VALUE))
    edge_zone = edges.focal_max(radius=OTSU_SCALE_M, kernelType="square", units="meters")
    reducer = ee.Reducer.histogram(HISTOGRAM_BUCKETS)
    raw_histogram = (
        capped.updateMask(edge_zone)
        .reduceRegion(reducer=reducer, geometry=region, scale=OTSU_SCALE_M, crs=crs, maxPixels=MAX_PIXELS)
        .get("mndwi")
    )
    # null where no pixel is left, which ee.Algorithms.If takes for false
    histogram = ee.Dictionary(ee.Algorithms.If(raw_histogram, raw_histogram, ee.Dictionary({})))
    has_histogram = ee.Number(ee.Algorithms.If(histogram.contains("bucketMeans"), 1, 0))
    counts = ee.Array(histogram.get("histogram", [0]))
    n_edge_pixels = ee.Number(
        ee.Algorithms.If(has_histogram, counts.reduce(ee.Reducer.sum(), [0]).get([0]), 0)
    )
    otsu = ee.Number(ee.Algorithms.If(has_histogram, otsu_threshold(histogram), FALLBACK_THRESHOLD))
    trusted = (
        has_histogram.And(n_edge_pixels.gte(MIN_EDGE_PIXELS))
        .And(otsu.gte(OTSU_MIN_VALUE))
        .And(otsu.lte(MNDWI_CAP))
    )
    return ee.Dictionary(
        {
            "threshold": ee.Number(ee.Algorithms.If(trusted, otsu, FALLBACK_THRESHOLD)),
            "source": ee.String(ee.Algorithms.If(trusted, "otsu", "fallback")),
        }
    )


def otsu_threshold(histogram: ee.Dictionary) -> ee.Number:
    """The value that separates a histogram (`histogram`, `bucketMeans`) into the two classes with the largest
    variance between them (Otsu 1979)."""
    counts = ee.Array(histogram.get("histogram"))
    means = ee.Array(histogram.get("bucketMeans"))
    size = means.length().get([0])
    total = counts.reduce(ee.Reducer.sum(), [0]).get([0])
    weighted_sum = means.multiply(counts).reduce(ee.Reducer.sum(), [0]).get([0])
    mean = weighted_sum.divide(total)

    def between_class_variance(split: ee.Number) -> ee.Number:
        lower_counts = counts.slice(0, 0, split)
        lower_count = lower_counts.reduce(ee.Reducer.sum(), [0]).get([0])
        lower_sum = means.slice(0, 0, split).multiply(lower_counts).reduce(ee.Reducer.sum(), [0]).get([0])
        lower_mean = lower_sum.divide(lower_count.max(1e-9))
        upper_count = total.subtract(lower_count)
        upper_mean = weighted_sum.subtract(lower_sum).divide(upper_count.max(1e-9))
        return lower_count.multiply(lower_mean.subtract(mean).pow(2)).add(
            upper_count.multiply(upper_mean.subtract(mean).pow(2))
        )

    variances = ee.List.sequence(1, size).map(between_class_variance)
    return ee.Number(means.sort(ee.Array(variances)).get([-1]))
