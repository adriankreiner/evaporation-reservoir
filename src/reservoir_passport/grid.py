"""The area that is processed for a reservoir, its polygon with a strip around it, and the raster grid over
it: every raster of a reservoir passport lies on this grid."""

import math
from dataclasses import dataclass

import geopandas as gpd
from pyproj import Proj, Transformer
from rasterio.transform import Affine
from shapely.geometry import MultiPolygon, Polygon
from shapely.geometry.base import BaseGeometry
from shapely.ops import unary_union

from common.reservoirs import CRS

PIXEL_M = 10  # that of the Sentinel-2 bands green, red and near infrared
AREA_FACTOR = 4  # processed area over the area of the polygon (Yao et al. 2024)


@dataclass(frozen=True)
class RasterGrid:
    """A grid in the UTM zone of the reservoir."""

    crs: str
    x_min: float
    y_max: float
    width: int
    height: int

    @property
    def transform(self) -> Affine:
        return Affine(PIXEL_M, 0.0, self.x_min, 0.0, -PIXEL_M, self.y_max)

    @property
    def shape(self) -> tuple[int, int]:
        return self.height, self.width


@dataclass(frozen=True)
class ProcessedArea:
    """The area that step 1 classifies."""

    shape: BaseGeometry  # the polygon, EPSG:4326
    buffer_m: int  # width of the strip around it
    grid: RasterGrid  # covers both


def raster_grid(shape: BaseGeometry, buffer_m: int, crs: str) -> RasterGrid:
    """The grid over the buffered shape in the UTM zone `crs`: whole pixels and one more on each side."""
    outline = gpd.GeoSeries([shape], crs=CRS).to_crs(crs).buffer(buffer_m)
    x_min, y_min, x_max, y_max = outline.total_bounds
    x_left = math.floor(x_min / PIXEL_M) * PIXEL_M - PIXEL_M
    y_top = math.ceil(y_max / PIXEL_M) * PIXEL_M + PIXEL_M
    width = math.ceil((x_max - x_left) / PIXEL_M) + 1
    height = math.ceil((y_top - y_min) / PIXEL_M) + 1
    return RasterGrid(crs, float(x_left), float(y_top), width, height)


def without_islands(shape: BaseGeometry) -> MultiPolygon:
    """The shape with its islands filled: they flood at high water."""
    parts = shape.geoms if shape.geom_type == "MultiPolygon" else [shape]
    return MultiPolygon([Polygon(part.exterior) for part in parts])


def size_buffer(shape: BaseGeometry, crs: str, low: float, high: float) -> int:
    """The buffer in whole metres, from `low` to `high`, that makes the processed area AREA_FACTOR times the
    area of the shape."""
    shell = unary_union(without_islands(gpd.GeoSeries([shape], crs=CRS).to_crs(crs).iloc[0]))
    target = AREA_FACTOR * shell.area
    if shell.buffer(low).area >= target:
        return round(low)
    if shell.buffer(high).area <= target:
        return round(high)
    while high - low > 1:
        middle = (low + high) / 2
        low, high = (middle, high) if shell.buffer(middle).area < target else (low, middle)
    return round(high)


def pixel_area_km2(profile: dict) -> float:
    """The true area of a pixel at the centre of a raster with this rasterio profile. A UTM grid stretches
    areas by up to 0.1 %."""
    centre = profile["transform"] @ (profile["width"] / 2, profile["height"] / 2)
    lon, lat = Transformer.from_crs(profile["crs"], CRS, always_xy=True).transform(*centre)
    areal_scale = Proj(profile["crs"].to_wkt()).get_factors(lon, lat).areal_scale
    return abs(profile["transform"].a * profile["transform"].e) / areal_scale / 1e6
