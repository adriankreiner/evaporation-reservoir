"""Weights of the ERA5 and WaPOR grid cells that overlap a reservoir. The weight of a grid cell is the share
of the reservoir extent that lies in it. The extent is the largest water area found by the reservoir
passport."""

import math

import geopandas as gpd
import numpy as np
import pandas as pd
import pyogrio
from rasterio.transform import Affine
from rasterio.windows import Window, bounds
from shapely.geometry import box
from shapely.geometry.base import BaseGeometry

from common.passport import require
from common.reservoirs import CRS, EQUAL_AREA


def reservoir_extent(reservoir_id: int) -> BaseGeometry:
    """The extent of a reservoir from its reservoir passport, in EPSG:4326."""
    outline = pyogrio.read_dataframe(require(reservoir_id, "reservoir_outline"), layer="extent")
    return outline.to_crs(CRS).geometry.union_all()


def grid_cell_weights(extent: BaseGeometry, grid: Affine) -> pd.DataFrame:
    """The cells of a grid in which the extent has an area, north to south and west to east: the centre `lon`
    and `lat` (degrees) and the `weight` (the weights of a reservoir sum to 1)."""
    left, bottom, right, top = extent.bounds
    first_col, first_row = (math.floor(value) for value in ~grid @ (left, top))
    last_col, last_row = (math.floor(value) for value in ~grid @ (right, bottom))
    window = grid @ Affine.translation(first_col, first_row)
    areas = cell_areas_km2(extent, window, (last_row - first_row + 1, last_col - first_col + 1))
    rows, cols = np.nonzero(areas > 0)
    lon, lat = window @ (cols + 0.5, rows + 0.5)
    return pd.DataFrame({"lon": lon, "lat": lat, "weight": areas[rows, cols] / areas.sum()})


def cell_areas_km2(polygon: BaseGeometry, grid: Affine, shape: tuple[int, int]) -> np.ndarray:
    """The area of the polygon (EPSG:4326) in every cell of a grid of `shape` (rows, columns), in km²."""
    rows, cols = shape
    cells = [box(*bounds(Window(col, row, 1, 1), grid)) for row in range(rows) for col in range(cols)]
    cells = gpd.GeoSeries(cells, crs=CRS).to_crs(EQUAL_AREA)
    polygon = gpd.GeoSeries([polygon], crs=CRS).to_crs(EQUAL_AREA).iloc[0]
    return (cells.intersection(polygon).area / 1e6).to_numpy().reshape(rows, cols)
