"""Step 1: the Sentinel-2 scenes of a reservoir, the water mask of every clear one, and from these masks the
monthly water frequency and the map of the surface water occurrence probability (SWOP): how often each pixel
was water in the SWOP period.

Only what is missing is downloaded: a month without a table in cache/scenes/, a clear scene without a mask
in masks/. The rest is made anew from these files in every call. A reservoir passport keeps the outline,
the buffer and the classification it was built with, because its masks belong to them.

The file water_frequency_<label><id>.nc has the water frequency of every month and the area that the
reservoir passport was built for. The SWOP is counted from it: over the SWOP period for the map, and over its
months with a high sun for the area of the reservoir in step 3.
"""

import hashlib
import json
from collections.abc import Callable, Collection
from concurrent.futures import ThreadPoolExecutor
from datetime import date, timedelta
from pathlib import Path

import netCDF4
import numpy as np
import pandas as pd
import rasterio
from pyproj import CRS
from shapely import wkb
from shapely.geometry.base import BaseGeometry

from common import gee
from common.config import Period
from common.files import shown, write_csv, written_whole
from common.passport import passport_file, write_table
from common.rasters import write_geotiff
from common.reservoirs import Reservoir, reservoir_label
from reservoir_passport import figures, record, sentinel2
from reservoir_passport.grid import PIXEL_M, ProcessedArea, RasterGrid, raster_grid, size_buffer
from reservoir_passport.settings import Settings, SwopSettings

DOWNLOADS_AT_ONCE = 6
FINAL_AFTER = timedelta(days=7)  # until then images of the last days can still arrive on Earth Engine
TIME_UNITS, CALENDAR = "days since 1970-01-01", "standard"
SHAPE = "aoi_shape_wkb"  # the variable with the polygon of the processed area (well-known binary, EPSG:4326)
NODATA = 255  # the frequency of a pixel that no scene of the month saw clear
EVERY_MONTH = range(1, 13)


def process_reservoir(reservoir: Reservoir, settings: Settings, offline: bool) -> str:
    """Scene table, masks, water frequency and SWOP map of a reservoir; what the printed line says. The
    scenes of both periods are fetched, but the water frequency and the map rest on the SWOP period alone,
    so that a longer time series leaves the bathymetry as it is."""
    reservoir_id, periods, rules = reservoir.reservoir_id, settings.periods, settings.swop
    swop_period = after_dam(reservoir.dam_year, periods.swop)
    area = processed_area(reservoir, rules)
    classification = sentinel2.classification(rules.cloud_score_threshold)
    check_origin(reservoir_id, area, classification)

    scenes = scene_table(reservoir_id, area, periods.both, rules, offline)
    write_table(scenes, reservoir_id, "scenes")
    masks = scene_masks(reservoir_id, area, scenes, rules.cloud_score_threshold, offline)
    of_period = {day: path for day, path in masks.items() if periods.swop.contains(day)}
    frequency = passport_file(reservoir_id, "water_frequency")
    write_water_frequency(frequency, area, periods.swop, of_period, f"{reservoir.title}: water frequency")
    write_swop(reservoir_id, area, swop_period)

    figures.plot_scenes(reservoir, scenes, passport_file(reservoir_id, "scenes_figure"))
    figures.plot_swop(
        reservoir, passport_file(reservoir_id, "swop"), passport_file(reservoir_id, "swop_figure")
    )
    record.write_step(
        reservoir_id,
        "swop",
        rules,
        period=vars(periods.both),
        swop_period=vars(swop_period),
        buffer_m=area.buffer_m,
        classification=classification,
    )
    text = f"{len(masks)} of {len(scenes)} scenes are clear, map of {swop_period.start} to {swop_period.end}"
    if date.today() <= periods.both.end + FINAL_AFTER:
        text += f"; the last scenes are not final before {periods.both.end + FINAL_AFTER}, run again then"
    return text


def after_dam(dam_year: int | None, period: Period) -> Period:
    """The period of the SWOP map: `period`, from 1 January after the year of the dam on, since a basin that
    was not filled yet would count as a dry reservoir."""
    if dam_year is None:
        return period
    first = max(period.start, date(dam_year + 1, 1, 1))
    if first > period.end:
        raise ValueError(f"the dam was finished in {dam_year}: no SWOP period before {period.end}")
    return Period(first, period.end)


# The processed area -----------------------------------------------------------------------------------------


def processed_area(reservoir: Reservoir, rules: SwopSettings) -> ProcessedArea:
    """The area to classify: that of the reservoir passport where it exists; for a new one the polygon with
    the buffer that is set, or with one scaled to its size."""
    built = passport_file(reservoir.reservoir_id, "water_frequency")
    if built.exists():
        shape, buffer_m = stored_area(built)
        if shape.disjoint(reservoir.geometry):
            raise ValueError(
                f"{shown(built.parent)} holds another reservoir: give this polygon file a `label` of its own"
            )
        if rules.buffer_m not in (None, buffer_m) or not shape.equals(reservoir.geometry):
            print(
                f"[swop] {reservoir.printed}: keeps the outline and the buffer of {buffer_m} m it was built "
                f"with; to take those of the study file, delete the folder {shown(built.parent)}"
            )
    else:
        shape, limits = reservoir.geometry, (rules.buffer_min_m, rules.buffer_max_m)
        buffer_m = rules.buffer_m
        if buffer_m is None:
            buffer_m = size_buffer(shape, reservoir.utm_crs, *limits)
    return ProcessedArea(shape, buffer_m, raster_grid(shape, buffer_m, reservoir.utm_crs))


def check_origin(reservoir_id: int, area: ProcessedArea, classification: dict[str, object]) -> None:
    """Stop where the scenes on disk were classified in another way or for another area: a reservoir
    passport would mix the two. The first call writes cache/classification.json; what an older one does not
    name is not compared."""
    path = passport_file(reservoir_id, "cache") / "classification.json"
    now = classification | {"buffer_m": area.buffer_m, "outline_md5": hashlib.md5(area.shape.wkb).hexdigest()}
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(now, indent=2) + "\n", encoding="utf-8")
        return
    before = json.loads(path.read_text(encoding="utf-8"))
    changed = [
        f"{key} was {before[key]}, is {now[key]}" for key in now if before.get(key, now[key]) != now[key]
    ]
    if changed:
        folders = " and ".join(shown(passport_file(reservoir_id, name)) for name in ("cache", "masks"))
        raise ValueError(
            f"{reservoir_label(reservoir_id)} was built with other values ({'; '.join(changed)}): set them "
            f"again, or delete {folders} to classify every scene anew"
        )


# The scenes and their masks ---------------------------------------------------------------------------------


def scene_table(
    reservoir_id: int, area: ProcessedArea, period: Period, rules: SwopSettings, offline: bool
) -> pd.DataFrame:
    """One row per date with a scene in `period`: which part of the processed area was observed and clear,
    all water in it, the threshold, and whether the scene is used (`qc_pass`). A month comes from
    cache/scenes/ where it is there. A month that is not final yet is kept under a name of its own, which
    only --offline reads."""
    folder = passport_file(reservoir_id, "cache") / "scenes"
    months = list(period.months().strftime("%Y-%m"))
    final, recent = ({month: folder / f"{month}{end}.csv" for month in months} for end in ("", "_not_final"))

    def is_there(month: str) -> bool:
        return final[month].exists() or (offline and recent[month].exists())

    def fetch(month: str) -> None:
        first = pd.Timestamp(month)
        last = (first + pd.offsets.MonthEnd(0)).date()
        table = sentinel2.scene_table(area, first.date(), last, rules.cloud_score_threshold)
        write_csv(table, final[month] if date.today() > last + FINAL_AFTER else recent[month])

    fetch_missing("scene table", [month for month in months if not is_there(month)], fetch, offline)
    tables = [pd.read_csv(final[month] if final[month].exists() else recent[month]) for month in months]
    raw = pd.concat([table for table in tables if len(table)] or tables, ignore_index=True)
    raw = raw[period.contains(raw["date"])]
    if raw.empty:
        raise ValueError(f"no Sentinel-2 scene from {period.start} to {period.end}")
    raw = raw.sort_values("date").reset_index(drop=True)
    valid_fraction = (raw["clear_area_m2"] / raw["aoi_area_m2"]).round(4)
    return pd.DataFrame(
        {
            "date": raw["date"],
            "time_start": raw["time_start"],
            "image_ids": raw["image_ids"],
            "observed_fraction": (raw["observed_area_m2"] / raw["aoi_area_m2"]).round(4),
            "valid_fraction": valid_fraction,
            "aoi_water_km2": (raw["water_area_m2"] / 1e6).round(4),
            "otsu_threshold": raw["otsu_threshold"].round(4),
            "threshold_source": raw["threshold_source"],
            "qc_pass": valid_fraction >= rules.min_valid_fraction,
        }
    )


def scene_masks(
    reservoir_id: int, area: ProcessedArea, scenes: pd.DataFrame, cloud_score_threshold: float, offline: bool
) -> dict[str, Path]:
    """The mask of every clear scene by its date: a GeoTIFF with the bands sentinel2.MASK_BANDS."""
    clear, folder = scenes[scenes["qc_pass"]], passport_file(reservoir_id, "masks")
    thresholds = dict(zip(clear["date"], clear["otsu_threshold"], strict=True))
    masks = {day: folder / f"{day}.tif" for day in thresholds}
    missing = [day for day, threshold in thresholds.items() if not is_mask(masks[day], threshold)]

    def fetch(day: str) -> None:
        bands = sentinel2.scene_mask(area, day, thresholds[day], cloud_score_threshold)
        named = dict(zip(sentinel2.MASK_BANDS, bands, strict=True))
        tags = {"otsu_threshold": f"{thresholds[day]:.4f}", "date": day}
        write_geotiff(masks[day], named, area.grid.transform, area.grid.crs, sentinel2.OUTSIDE, tags)

    fetch_missing("scene mask", missing, fetch, offline)
    return masks


def is_mask(path: Path, threshold: float) -> bool:
    """Whether the mask is on disk and was classified with the threshold that the scene table holds now."""
    if not path.exists():
        return False
    with rasterio.open(path) as mask:
        return mask.tags().get("otsu_threshold") == f"{threshold:.4f}"


def fetch_missing(what: str, missing: list[str], fetch: Callable[[str], None], offline: bool) -> None:
    """Fetch each of the `missing`, DOWNLOADS_AT_ONCE side by side. `fetch` saves what it downloads, so that
    an interrupted call goes on where it stopped; an error stops the rest."""
    if not missing:
        return
    if offline:
        raise FileNotFoundError(
            f"{len(missing)} {what}(s) not on disk, the first {missing[0]}: run without --offline"
        )
    gee.connect()
    with ThreadPoolExecutor(DOWNLOADS_AT_ONCE) as pool:
        downloads = [pool.submit(fetch, name) for name in missing]
        try:
            for number, (name, download) in enumerate(zip(missing, downloads, strict=True), start=1):
                download.result()
                print(f"  [{what} {name}] {number} of {len(missing)}")
        except BaseException:
            pool.shutdown(cancel_futures=True)
            raise


# The water frequency of every month and the SWOP ------------------------------------------------------------


def month_frequency(masks: list[Path], shape: tuple[int, int]) -> tuple[np.ndarray, np.ndarray]:
    """The scenes of a month: for each pixel the share of its clear observations that were water, in whole
    percent (NODATA without one), and the number of clear observations."""
    n_water, n_clear = np.zeros(shape, np.uint16), np.zeros(shape, np.uint16)
    for path in masks:
        with rasterio.open(path) as mask:
            if mask.shape != shape:
                raise ValueError(f"{shown(path)} is not on the grid of the reservoir passport")
            n_water += mask.read(1) == 1
            n_clear += mask.read(2) == 1
    percent = np.floor(100.0 * n_water / np.maximum(n_clear, 1) + 0.5)  # halves are rounded up
    percent[n_clear == 0] = NODATA
    return percent.astype(np.uint8), n_clear.astype(np.uint8)


def write_water_frequency(
    path: Path, area: ProcessedArea, period: Period, masks: dict[str, Path], title: str
) -> None:
    """The file with the water frequency of every month of `period` from the scene masks, by their date
    (YYYY-MM-DD). Its attributes follow the CF conventions, which QGIS and xarray read."""
    months, grid = period.months(), area.grid
    with written_whole(path) as part, netcdf_file(part, "w") as dataset:
        write_axes(dataset, months, grid)
        layout = {"zlib": True, "complevel": 4, "chunksizes": (1, *grid.shape), "fill_value": NODATA}
        frequency, n_clear = (
            dataset.createVariable(name, "u1", ("time", "y", "x"), **layout)
            for name in ("water_frequency", "n_clear_obs")
        )
        for variable in (frequency, n_clear):
            variable.set_auto_maskandscale(False)  # the percent are written as they are, not scaled again
            variable.grid_mapping = variable.coordinates = "spatial_ref"
        frequency.scale_factor, frequency.units = 0.01, "1"
        frequency.long_name = "share of the clear Sentinel-2 observations that were water"
        n_clear.long_name = "number of clear Sentinel-2 observations"
        for index, month in enumerate(months.strftime("%Y-%m")):
            of_month = [mask for day, mask in sorted(masks.items()) if day.startswith(month)]
            frequency[index], n_clear[index] = month_frequency(of_month, grid.shape)
        shape = np.frombuffer(area.shape.wkb, dtype=np.uint8)
        dataset.createDimension("aoi_shape_byte", len(shape))
        dataset.createVariable(SHAPE, "u1", ("aoi_shape_byte",))[:] = shape
        dataset.setncatts({"title": title, "buffer_m": area.buffer_m})


def netcdf_file(path: Path, mode: str = "r") -> netCDF4.Dataset:
    """The NetCDF file at `path`, open to read or to write. The path starts from the project folder: on
    Windows netCDF4 before 1.7.7 fails at a folder with an accent in its name, as that of a user can have."""
    return netCDF4.Dataset(shown(path), mode)


def write_axes(dataset: netCDF4.Dataset, months: pd.DatetimeIndex, grid: RasterGrid) -> None:
    """The months, the centres of the pixels and the coordinate system."""
    for name, size in (("time", None), ("y", grid.height), ("x", grid.width)):
        dataset.createDimension(name, size)
        dataset.createVariable(name, "f8", (name,))
    dataset["time"].units, dataset["time"].calendar = TIME_UNITS, CALENDAR
    dataset["time"][:] = netCDF4.date2num(months.to_pydatetime(), TIME_UNITS, CALENDAR)
    for name in ("y", "x"):
        dataset[name].units, dataset[name].standard_name = "m", f"projection_{name}_coordinate"
    dataset["y"][:] = grid.y_max - (np.arange(grid.height) + 0.5) * PIXEL_M
    dataset["x"][:] = grid.x_min + (np.arange(grid.width) + 0.5) * PIXEL_M
    crs = dataset.createVariable("spatial_ref", "i4")
    crs.crs_wkt = crs.spatial_ref = CRS.from_user_input(grid.crs).to_wkt()
    crs.GeoTransform = " ".join(str(value) for value in grid.transform.to_gdal())


def stored_area(path: Path) -> tuple[BaseGeometry, int]:
    """The polygon and the buffer in m that the reservoir passport was built with."""
    with netcdf_file(path) as dataset:
        shape = dataset[SHAPE]
        shape.set_auto_maskandscale(False)  # a byte of 255 is data here, no gap
        return wkb.loads(shape[:].tobytes()), round(float(dataset.buffer_m))


def occurrence(
    path: Path, period: Period, months: Collection[int] = EVERY_MONTH
) -> tuple[np.ndarray, np.ndarray]:
    """The SWOP of every pixel over the calendar `months` of the period: its water observations over its
    clear ones, NaN without one; and the number of clear ones. Read month by month, so that the whole file is
    never in memory."""
    wanted = {(month.year, month.month) for month in period.months() if month.month in months}
    with netcdf_file(path) as dataset:
        frequency, n_clear = dataset["water_frequency"], dataset["n_clear_obs"]
        frequency.set_auto_maskandscale(False)
        n_clear.set_auto_maskandscale(False)
        first_days = netCDF4.num2date(dataset["time"][:], TIME_UNITS, CALENDAR)
        chosen = [index for index, day in enumerate(first_days) if (day.year, day.month) in wanted]
        if not chosen:
            what = f"no month of {sorted(months)} from {period.start} to {period.end}"
            raise ValueError(f"{what} in {shown(path)}")
        n_water, total = (np.zeros(frequency.shape[1:], np.float32) for _ in range(2))
        for index in chosen:
            counts = n_clear[index].astype(np.float32)  # 0 where the frequency is NODATA
            n_water += frequency[index].astype(np.float32) / 100 * counts
            total += counts
    return np.where(total > 0, n_water / np.maximum(total, 1), np.nan).astype(np.float32), total


def write_swop(reservoir_id: int, area: ProcessedArea, period: Period) -> None:
    """The SWOP map over the months of `period`, with the number of clear observations as its second band."""
    swop, n_clear = occurrence(passport_file(reservoir_id, "water_frequency"), period)
    path, tags = passport_file(reservoir_id, "swop"), {"period": f"{period.start}/{period.end}"}
    bands = {"swop": swop, "n_clear_obs": n_clear}
    write_geotiff(path, bands, area.grid.transform, area.grid.crs, np.nan, tags)
