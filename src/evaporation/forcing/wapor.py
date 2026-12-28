"""The reference evapotranspiration (RET) of WaPOR v3, the water productivity data of FAO (Food and
Agriculture Organization of the United Nations), which the benchmark RET × Kc reads.

    download   the total of every month from a public bucket, without a login: one file per month with the
               whole world, as published, which all reservoirs share
    monthly    the mean over the extent of a reservoir
"""

from email.utils import parsedate_to_datetime
from pathlib import Path

import numpy as np
import pandas as pd
import rasterio

from common import network
from common.files import as_utc
from evaporation.forcing import downloads
from evaporation.forcing.grid_weights import grid_cell_weights, reservoir_extent
from evaporation.settings import Settings, data_file

COLUMNS = ["et0_mm_day"]
DATASET = "L1-RET-M"
# the file of a month (YYYY-MM), part of the download record: if it changes, the months are downloaded again
FILE_URL = (
    "https://storage.googleapis.com/fao-gismgr-wapor-3-data/DATA/WAPOR-3/MAPSET/{dataset}/"
    "WAPOR-3.{dataset}.{month}.tif"
)
SCALE = 0.1  # mm in the month per stored unit
REQUESTS_AT_ONCE = 8


# The download -----------------------------------------------------------------------------------------------


def download(settings: Settings, reservoir_ids: list[int]) -> None:
    """The file of every month of the period that is not on disk, the same for all reservoirs."""
    known = downloads.records(settings)
    requests_of = {f"{month:%Y-%m}": month_request(month) for month in settings.period.months()}
    missing = [
        month
        for month, request in requests_of.items()
        if not downloads.is_current(settings, known, month_file(settings, month), request)
    ]

    def fetch(month: str) -> str:
        content, version = published_month(month)
        downloads.store(settings, {month_file(settings, month): content}, requests_of[month], version)
        return f"{len(content) / 1e6:.1f} MB"

    downloads.fetch_each(settings, "wapor_ret", missing, fetch, REQUESTS_AT_ONCE)


def month_file(settings: Settings, month: str) -> Path:
    return data_file(settings, "wapor_ret", month=month)


def month_request(month: pd.Timestamp) -> downloads.Request:
    """What the file of a month holds: the total of its days."""
    last_day = month + pd.offsets.MonthEnd(0)
    return downloads.Request(DATASET, month.date(), last_day.date(), (FILE_URL,))


def published_month(month: str) -> tuple[bytes, str]:
    """The file of a month (YYYY-MM) and the time it was published, the version of its source (network)."""
    answer = network.get(FILE_URL.format(dataset=DATASET, month=month), f"wapor_ret {month}")
    return answer.content, as_utc(parsedate_to_datetime(answer.headers["Last-Modified"]))


# The months of a reservoir ----------------------------------------------------------------------------------


def monthly(settings: Settings, reservoir_id: int) -> tuple[pd.DataFrame, dict[str, object]]:
    """The RET of every month of the period at a reservoir in mm/day (COLUMNS), none in the warm-up months,
    which the benchmark does not need, and where it comes from."""
    months, least = settings.period.months(), settings.wapor_ret.min_valid_fraction
    asked = {month_file(settings, f"{month:%Y-%m}"): month_request(month) for month in months}
    source = downloads.source_of(settings, asked)
    extent, cells, totals = reservoir_extent(reservoir_id), None, []
    for path in asked:
        with rasterio.open(path) as raster:
            if cells is None:  # the months have one grid
                cells = grid_cell_weights(extent, raster.transform)
            stored = np.array([value[0] for value in raster.sample(cells[["lon", "lat"]].to_numpy())], float)
            stored[stored == raster.nodata] = np.nan
        totals.append(extent_mean(stored * SCALE, cells["weight"].to_numpy(), least))
    rate = pd.Series(totals, months) / months.days_in_month
    weights = cells.round({"weight": 6}).to_dict("records")
    return rate.reindex(settings.simulated_months).to_frame(*COLUMNS), source | {"cells": weights}


def extent_mean(values: np.ndarray, weights: np.ndarray, min_valid_fraction: float) -> float:
    """The mean of the cells by their weights. A cell without a value (NaN) is left out; the mean is NaN where
    the others hold less than `min_valid_fraction` of the extent."""
    valid = np.isfinite(values)
    if weights[valid].sum() < min_valid_fraction * weights.sum():
        return np.nan
    return float(np.average(values[valid], weights=weights[valid]))
