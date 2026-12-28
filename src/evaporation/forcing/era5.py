"""The weather from ERA5, the reanalysis of ECMWF (European Centre for Medium-Range Weather Forecasts).

    download   the hours of every cell from Google Earth Engine, as delivered: one file per cell and year,
               which all reservoirs in the cell share
    monthly    the means of every month at a reservoir

Every quantity is formed from the hourly values and then averaged: the mean of the wind speed is not the
speed of the mean wind. A flux is the mean of the hour that ends at its time stamp, every other band the
value at its stamp (ECMWF, ERA5 data documentation). Times are UTC (Coordinated Universal Time).
"""

from concurrent.futures import ThreadPoolExecutor
from datetime import date
from pathlib import Path

import ee
import numpy as np
import pandas as pd
from numpy.typing import ArrayLike
from rasterio.transform import Affine

from common import gee
from common.files import record_error
from common.reservoirs import CRS, reservoir_label
from evaporation.forcing import albedo, downloads
from evaporation.forcing.grid_weights import grid_cell_weights, reservoir_extent
from evaporation.models.penman_equation import KELVIN, saturation_vapour_pressure
from evaporation.settings import Settings, data_file

COLUMNS = ["sw_down_wm2", "albedo", "air_temp_c", "vapour_pressure_kpa", "wind_2m_ms", "wind_axis_deg"]
COLLECTION = "ECMWF/ERA5/HOURLY"  # on Google Earth Engine
# the grid and the bands are part of the download record: if one changes, the hours are downloaded again
GRID = [0.25, 0, -180.125, 0, -0.25, 90.125]  # degrees: cell width, 0, west edge, 0, -height, north edge
BANDS = {
    "air_temperature": "temperature_2m",  # K
    "dew_point": "dewpoint_temperature_2m",  # K
    "wind_u": "u_component_of_wind_10m",  # m/s, eastward
    "wind_v": "v_component_of_wind_10m",  # m/s, northward
    # W/m², the mean of the hour before the stamp
    "shortwave_down": "mean_surface_downward_short_wave_radiation_flux",
    "shortwave_direct": "mean_surface_direct_short_wave_radiation_flux",
}
WIND_HEIGHT_M = 10  # of the two bands of the wind
# one request gives at most 1,048,576 values: the 745 hours and 6 bands of a month at 100 cells are 447,000
CELLS_PER_REQUEST = 100
REQUESTS_AT_ONCE = 8
FINAL_AFTER_MONTHS = 3  # until then ECMWF can still replace a value (ERA5T, ERA5 data documentation)

type Cell = tuple[float, float]  # longitude and latitude of the centre


# The download -----------------------------------------------------------------------------------------------


def download(settings: Settings, reservoir_ids: list[int]) -> None:
    """The hours of every cell of the reservoirs that are not on disk, over the months simulated."""
    cells = all_cells(settings, reservoir_ids)
    known, missing = downloads.records(settings), {}
    for year in sorted(set(settings.simulated_months.year)):
        request = year_request(settings, year)
        missing[year] = [
            cell
            for cell in cells
            if not downloads.is_current(settings, known, hours_file(settings, cell, year), request)
        ]
    missing = {year: lacking for year, lacking in missing.items() if lacking}
    if not missing:
        return
    last = settings.simulated_months[-1] + pd.offsets.MonthEnd(0)
    if pd.Timestamp.today() < last + pd.DateOffset(months=FINAL_AFTER_MONTHS):
        raise ValueError(
            f"the period ends on {last:%Y-%m-%d}: end it at least {FINAL_AFTER_MONTHS} months ago, when the "
            "values of ERA5 are final"
        )
    gee.connect()
    version = gee.updated(COLLECTION)

    def fetch(year: int) -> str:
        request = year_request(settings, year)
        hours = year_hours(missing[year], request)
        contents = {hours_file(settings, cell, year): table for cell, table in hours.items()}
        downloads.store(settings, contents, request, version)
        return f"{len(contents)} cell(s) to {request.last}"

    downloads.fetch_each(settings, "era5", missing, fetch)


def all_cells(settings: Settings, reservoir_ids: list[int]) -> list[Cell]:
    """The cells of all these reservoirs, each once. One whose outline is missing or damaged does not stop the
    others."""
    cells = set()
    for reservoir_id in reservoir_ids:
        try:
            cells |= set(reservoir_cells(reservoir_id).index)
        except Exception as error:  # a damaged file raises an error of its reader
            failure = f"[download] era5 {reservoir_label(reservoir_id)}: FAILED: {error}"
            print(failure)
            record_error(data_file(settings, "errors"), failure)
    return sorted(cells)


def reservoir_cells(reservoir_id: int) -> pd.Series:
    """The weight of every cell of a reservoir, indexed by the longitude and latitude of its centre."""
    cells = grid_cell_weights(reservoir_extent(reservoir_id), Affine(*GRID))
    return cells.set_index(["lon", "lat"])["weight"]


def hours_file(settings: Settings, cell: Cell, year: int) -> Path:
    return data_file(settings, "era5", cell=f"{cell[0]:g}_{cell[1]:g}", year=year)


def year_request(settings: Settings, year: int) -> downloads.Request:
    """What the file of a year holds: the days from 1 January to the last day simulated in it."""
    months = settings.simulated_months
    last = months[months.year == year][-1] + pd.offsets.MonthEnd(0)
    return downloads.Request(COLLECTION, date(year, 1, 1), last.date(), (GRID, list(BANDS.values())))


def year_hours(cells: list[Cell], request: downloads.Request) -> dict[Cell, bytes]:
    """The file of every cell for one year (network): `time` and the bands as delivered, for every hour of its
    days and the stamp that ends the last hour."""
    months = pd.date_range(request.first, request.last, freq="MS")
    groups = [cells[first : first + CELLS_PER_REQUEST] for first in range(0, len(cells), CELLS_PER_REQUEST)]
    with ThreadPoolExecutor(REQUESTS_AT_ONCE) as pool:
        parts = pool.map(
            lambda part: month_hours(*part), [(month, group) for month in months for group in groups]
        )
        hours = pd.concat(parts).drop_duplicates(["lon", "lat", "time"]).sort_values("time")
    stamps = pd.date_range(request.first, pd.Timestamp(request.last) + pd.Timedelta(days=1), freq="h")
    files = {}
    for cell, table in hours.groupby(["lon", "lat"]):
        if len(table) != len(stamps) or not (table["time"].to_numpy() == stamps.to_numpy()).all():
            raise ValueError(f"{len(table)} of the {len(stamps)} hours at the cell {cell}")
        text = table.drop(columns=["lon", "lat"]).to_csv(
            index=False,
            float_format="%.9g",  # exact for the values of ERA5, which have 32 bits
            date_format="%Y-%m-%d %H:%M",
        )
        files[cell] = text.encode()
    return files


def month_hours(month: pd.Timestamp, cells: list[Cell]) -> pd.DataFrame:
    """The hours of a month at `cells` (network), with the stamp that ends its last hour: time, lon, lat and
    the bands."""
    return region_table(gee.get_info(month_request(month, cells), f"era5 {month:%Y-%m}"))


def month_request(month: pd.Timestamp, cells: list[Cell]) -> ee.List:
    """The values of the bands at the cell centres in every image of a month."""
    end = month + pd.offsets.MonthBegin(1) + pd.Timedelta(seconds=1)  # the end of filterDate is left out
    images = ee.ImageCollection(COLLECTION).filterDate(month.isoformat(), end.isoformat())
    points = ee.Geometry.MultiPoint([list(cell) for cell in cells])
    return images.select(list(BANDS.values())).getRegion(points, crs=CRS, crsTransform=GRID)


def region_table(region: list[list]) -> pd.DataFrame:
    """The answer of getRegion (a header, then a row per image and point) with the time as a time and the
    exact centre of the cell of each point."""
    table, grid = pd.DataFrame(region[1:], columns=region[0]).drop(columns="id"), Affine(*GRID)
    col, row = ~grid @ (table.pop("longitude").to_numpy(float), table.pop("latitude").to_numpy(float))
    lon, lat = grid @ (np.floor(col) + 0.5, np.floor(row) + 0.5)
    time = pd.to_datetime(table.pop("time"), unit="ms")
    return pd.concat([pd.DataFrame({"time": time, "lon": lon, "lat": lat}), table.astype(float)], axis=1)


# The months of a reservoir ----------------------------------------------------------------------------------


def monthly(settings: Settings, reservoir_id: int) -> tuple[pd.DataFrame, dict[str, object]]:
    """The weather of every month simulated at a reservoir (COLUMNS), the mean of its cells by their weights,
    and where it comes from."""
    months, cells = settings.simulated_months, reservoir_cells(reservoir_id)
    requests = {year: year_request(settings, year) for year in sorted(set(months.year))}
    asked = {hours_file(settings, cell, year): requests[year] for cell in cells.index for year in requests}
    source = downloads.source_of(settings, asked)
    mean, filled = 0.0, 0
    for cell, weight in cells.items():
        hours, n_filled = without_gaps(joined([hours_file(settings, cell, year) for year in requests]))
        mean, filled = mean + weight * cell_months(hours, cell, months), max(filled, n_filled)
    table = pd.DataFrame(
        {
            "sw_down_wm2": mean["sw_down"],
            "albedo": (mean["sw_reflected"] / mean["sw_down"]).fillna(albedo.DIFFUSE_ALBEDO),  # polar night
            "air_temp_c": mean["air_temp"],
            "vapour_pressure_kpa": mean["vapour_pressure"],
            "wind_2m_ms": mean["wind_2m"],
            "wind_axis_deg": wind_axis(mean["east_north"], mean["north_minus_east"]),
        }
    )
    weights = [{"lon": lon, "lat": lat, "weight": round(value, 6)} for (lon, lat), value in cells.items()]
    return table, source | {"hours_filled": filled, "cells": weights}


def joined(files: list[Path]) -> pd.DataFrame:
    """The hours of a cell from the files of its years, indexed by the time stamp."""
    tables = [pd.read_csv(file) for file in files]
    hours = pd.concat(tables).drop_duplicates("time")  # a year ends with the first stamp of the next one
    return hours.set_index(pd.DatetimeIndex(hours.pop("time")))


def without_gaps(hours: pd.DataFrame) -> tuple[pd.DataFrame, int]:
    """The hours with every missing value taken from the same hour of the day before, and how many hours
    lacked one (ours: the fluxes on Earth Engine have no value from 00 to 06 h of 2022-05-01, 2022-08-01 and
    2024-02-01)."""
    return hours.fillna(hours.shift(24)), int(hours.isna().any(axis=1).sum())


def cell_months(hours: pd.DataFrame, cell: Cell, months: pd.DatetimeIndex) -> pd.DataFrame:
    """The mean of every quantity over the hours of each month at one cell; stops at an hour without value."""
    longest = months.days_in_month.to_numpy() * 24
    east, north = hours[BANDS["wind_u"]], hours[BANDS["wind_v"]]
    values = pd.DataFrame(
        {
            "air_temp": hours[BANDS["air_temperature"]] - KELVIN,
            "vapour_pressure": saturation_vapour_pressure(hours[BANDS["dew_point"]] - KELVIN),
            "wind_2m": wind_at_2m(np.hypot(east, north), WIND_HEIGHT_M),
            "east_north": east * north,
            "north_minus_east": north**2 - east**2,
        }
    )
    means = []
    for table in (values, shortwave(hours, cell)):
        by_month = table.groupby(table.index.to_period("M"))
        counts = by_month.count().reindex(months.to_period("M"), fill_value=0)
        short = counts.min(axis=1).to_numpy() < longest
        if short.any():
            raise ValueError(f"ERA5 lacks hours at the cell {cell} in {months[short][0]:%Y-%m}")
        means.append(by_month.mean().reindex(months.to_period("M")).set_axis(months))
    return pd.concat(means, axis=1)


def shortwave(hours: pd.DataFrame, cell: Cell) -> pd.DataFrame:
    """The shortwave radiation that comes down and that the water reflects in every hour, W/m², indexed by the
    middle of the hour, where the sun stands for its reflection (albedo.py)."""
    middle = hours.index - pd.Timedelta(minutes=30)
    down = hours[BANDS["shortwave_down"]].clip(lower=0.0).to_numpy()
    direct = hours[BANDS["shortwave_direct"]].to_numpy()
    reflected = albedo.reflected_shortwave(down, direct, albedo.cos_zenith(middle, *cell))
    return pd.DataFrame({"sw_down": down, "sw_reflected": reflected}, index=middle)


def wind_at_2m(wind_ms: ArrayLike, height_m: float) -> np.ndarray:
    """Wind speed at 2 m from that at another height, by the logarithmic profile over short grass (FAO-56,
    Allen et al. 1998, Eq. 47), as the wind function of the models expects it."""
    return np.asarray(wind_ms) * 4.87 / np.log(67.8 * height_m - 5.42)


def wind_axis(east_north: ArrayLike, north_minus_east: ArrayLike) -> np.ndarray:
    """The axis of the winds of a month in degrees clockwise from north, 0 to 180: the main axis of the hourly
    wind vectors, ½ atan2(2 mean(u v), mean(v²) − mean(u²)), from `east_north`, the mean of u v, and
    `north_minus_east`, the mean of v² − u², with the wind u to the east and v to the north.

    A wind and its opposite have one axis, so winds up and down a valley give the valley, where their mean
    vector would cancel (ours: Zhao and Gao 2019 take the dominant direction without defining it)."""
    double_angle = np.arctan2(2.0 * np.asarray(east_north), np.asarray(north_minus_east))
    return np.degrees(0.5 * double_angle) % 180.0
