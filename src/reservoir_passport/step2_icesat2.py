"""Step 2: the heights that the laser altimeter of ICESat-2 measured over the processed area in the period
of the SWOP map, as one table of points for each of its two products: ATL08, the ground every 20 m along a
track, and ATL13, the surface of inland water.

NASA Harmony cuts the granules, the files of single passes, to the box of the area. A granule on disk, or
one that holds nothing inside the box, is not ordered again. This needs a free login,
https://urs.earthdata.nasa.gov.

The step also fetches the two public files that step 3 reads, both without a login: the geoid, which turns the
heights of ICESat-2 into heights above sea level, and a terrain model, which tells the ground that is too high
to be flooded.
"""

import logging
import math
import os
import re
import time
from collections.abc import Callable
from datetime import date, timedelta
from functools import cache
from pathlib import Path

import earthaccess
import h5py
import numpy as np
import pandas as pd
import rasterio
from dotenv import load_dotenv
from earthaccess.exceptions import LoginAttemptFailure
from harmony import BBox, Client, Collection, Request
from rasterio.enums import Resampling
from rasterio.errors import RasterioIOError
from rasterio.transform import array_bounds
from rasterio.vrt import WarpedVRT
from rasterio.warp import transform_bounds
from rasterio.windows import from_bounds
from scipy.interpolate import RegularGridInterpolator

from common import network
from common.config import Period
from common.files import resolve, shown, written_whole
from common.network import with_retry
from common.passport import passport_file, require, swop_period, write_table
from common.rasters import write_geotiff
from common.reservoirs import CRS, Reservoir
from reservoir_passport import record
from reservoir_passport.settings import Settings

TABLES = {"ATL08": "icesat2_atl08", "ATL13": "icesat2_atl13"}  # the products and their tables of points
VERSION = "007"  # fixed: another version of the products gives other heights
BEAMS = ("gt1l", "gt1r", "gt2l", "gt2r", "gt3l", "gt3r")
# ATL08_20181014000347_02350101_007_01: product, time of the pass, track, version and revision
GRANULE = re.compile(r"(ATL\d{2})_(\d{14})_(\d{8})_(\d{3})_(\d{2})")
# the columns that come from each beam of a granule, place and height first. ATL08: the ground, in m above the
# ellipsoid. ATL13: the water surface in m above sea level (ht_ortho) and above the ellipsoid (ht_water_surf)
DATASETS = {
    "ATL08": {
        "lon": "land_segments/longitude_20m",
        "lat": "land_segments/latitude_20m",
        "h_ellipsoid": "land_segments/terrain/h_te_best_fit_20m",
    },
    "ATL13": {
        "lon": "sseg_mean_lon",
        "lat": "sseg_mean_lat",
        "ht_ortho": "ht_ortho",
        "ht_water_surf": "ht_water_surf",
    },
}
# NASA names 30 to 45 days from a pass to its publication, but those of 2026 took up to four months
FINAL_AFTER = timedelta(days=150)
EMPTY_LIST = "empty_granules.txt"  # beside the granules: those that hold nothing inside the box
GRANULES_PER_ORDER = 50
RETRY_WAIT_S = 30
# to connect, and without a byte received; without a limit of its own harmony-py waits for ever
DOWNLOAD_TIMEOUT_S = (30, 300)
# EGM2008, the height of the geoid above the ellipsoid on a grid of 2.5 arc-minutes (Pavlis et al. 2012; NGA,
# public domain): one file of 81 MB for all reservoirs
GEOID_URL = "https://cdn.proj.org/us_nga_egm08_25.tif"
# Copernicus DEM GLO-30, one file per degree
TERRAIN_URL = (
    "https://copernicus-dem-30m.s3.amazonaws.com/Copernicus_DSM_COG_10_{tile}_DEM/"
    "Copernicus_DSM_COG_10_{tile}_DEM.tif"
)
# GDAL reads the parts it needs over the network: no listing of the folder; a failed address is asked again
GDAL_OPTIONS = {
    "GDAL_DISABLE_READDIR_ON_OPEN": "EMPTY_DIR",
    "CPL_VSIL_CURL_ALLOWED_EXTENSIONS": ".tif",
    "CPL_VSIL_CURL_NON_CACHED": "/vsicurl/https://copernicus-dem-30m",
    "GDAL_HTTP_TIMEOUT": "60",
}
GEOID_MARGIN_DEG = 0.25  # of the geoid grid around the points
GRID = ("crs", "transform", "width", "height")  # the grid of a raster in its rasterio profile
Box = tuple[float, float, float, float]  # west, south, east, north in degrees


def process_reservoir(reservoir: Reservoir, settings: Settings, offline: bool) -> str:
    """The two tables of points, the terrain model and the geoid; what the printed line says. Tables on disk
    are kept where they hold every pass of the SWOP period."""
    reservoir_id = reservoir.reservoir_id
    fetch_public_files(reservoir_id, offline)
    period = swop_period(reservoir_id)
    if has_points(reservoir_id, offline):
        held = record.entries(reservoir_id).get("icesat2", {}).get("period")
        if held is None or (held["start"] <= period.start and period.end <= held["end"]):
            names = " and ".join(passport_file(reservoir_id, name).name for name in TABLES.values())
            days = f", fetched for {held['start']} to {held['end']}" if held else ""
            return f"the points on disk are kept{days}; delete {names} to fetch them anew"
    if offline:
        raise FileNotFoundError(
            f"no ICESat-2 points for {period.start} to {period.end} on disk: run without --offline"
        )
    login()
    box, folder = area_box(reservoir_id), passport_file(reservoir_id, "icesat2_raw")
    for product in TABLES:
        fetch_granules(product, folder / product, box, period)
    text = ", ".join(write_points(reservoir_id, product, folder / product, box) for product in TABLES)
    record.write_step(reservoir_id, "icesat2", products=list(TABLES), version=VERSION, period=vars(period))
    if date.today() < period.end + FINAL_AFTER:
        text += f"; the last passes may be out only by {period.end + FINAL_AFTER}, run again then"
    return text


def has_points(reservoir_id: int, offline: bool = False) -> bool:
    """Whether both tables of points are on disk, and were fetched when all passes of their period were out. A
    call without downloads takes them earlier too. Their granules may have been deleted."""
    entry = record.entries(reservoir_id).get("icesat2")
    final = offline or entry is None or entry["written"] >= str(entry["period"]["end"] + FINAL_AFTER)
    return final and all(passport_file(reservoir_id, name).exists() for name in TABLES.values())


def area_box(reservoir_id: int) -> Box:
    """The box of the SWOP map, so that every point can have a pixel."""
    with rasterio.open(require(reservoir_id, "swop")) as dataset:
        west, south, east, north = transform_bounds(dataset.crs, CRS, *dataset.bounds)
    return round(west, 5), round(south, 5), round(east, 5), round(north, 5)


@cache
def login() -> tuple[str, str]:
    """The NASA Earthdata login of .env, checked once per command and never printed."""
    load_dotenv(resolve(".env"), override=True)  # a corrected .env counts without restarting the notebook
    user, password = os.environ.get("EARTHDATA_USERNAME"), os.environ.get("EARTHDATA_PASSWORD")
    if not user or not password:
        raise ValueError(
            "EARTHDATA_USERNAME and EARTHDATA_PASSWORD are not set: copy .env.example to .env and fill it in"
        )
    logging.getLogger("earthaccess").setLevel(logging.CRITICAL)  # it logs a refused login with a traceback
    try:
        with_retry(
            lambda: earthaccess.login(strategy="environment"),
            "Earthdata login",
            give_up=lambda error: isinstance(error, LoginAttemptFailure),
        )
    except LoginAttemptFailure as error:  # also of a server that is down, so its answer is printed too
        raise ValueError(
            "NASA Earthdata refused the login: check EARTHDATA_USERNAME and EARTHDATA_PASSWORD in .env "
            f"({' '.join(str(error).split())[:200]})"
        ) from None
    return user, password


# The download -----------------------------------------------------------------------------------------------


def fetch_granules(product: str, folder: Path, box: Box, period: Period) -> None:
    """Every granule of a product over the box in the period into `folder`, but those that are there."""
    label = f"{product} v{VERSION}"
    collection, granules = available_granules(product, box, period)
    missing = not_held(granules, folder)
    print(f"  [{label}] {len(granules)} granules, {len(missing)} to fetch")
    if not missing:
        return
    folder.mkdir(parents=True, exist_ok=True)

    def attempt() -> bool:  # one that fails keeps the files it received, and the next orders the others
        return order(collection, box, list(not_held(granules, folder).values()), folder)

    complete, without_file = asked(attempt, product), not_held(granules, folder)
    if without_file and not complete:  # they are not empty, and the next call orders them again
        raise RuntimeError(
            f"NASA Harmony did not deliver {len(without_file)} granules of {product}: run again. If they "
            f"never come, add their names to {shown(folder / EMPTY_LIST)}: {' '.join(without_file)}"
        )
    if without_file:  # Harmony drops a granule that holds nothing inside the box without a word
        with open(folder / EMPTY_LIST, "a", encoding="utf-8") as lines:
            # a name that was added by hand can lack its line end
            lines.write("\n" + "\n".join(without_file) + "\n")
    print(f"  [{label}] {len(missing) - len(without_file)} received, {len(without_file)} empty")


def not_held(granules: dict[str, str], folder: Path) -> dict[str, str]:
    """Those of the `granules`, ids by their name, that are neither in `folder` nor known to be empty."""
    listing = folder / EMPTY_LIST
    held = {granule_name(path.name) for path in folder.glob("*.h5")}
    held |= set(listing.read_text(encoding="utf-8").split()) if listing.exists() else set()
    return {name: granule_id for name, granule_id in granules.items() if name not in held}


def available_granules(product: str, box: Box, period: Period) -> tuple[str, dict[str, str]]:
    """The id of the collection in the catalogue of NASA, and the id of each of its granules over the box in
    the period, by the name of the granule."""
    wanted = {"short_name": product, "version": VERSION, "cloud_hosted": True}
    collections = asked(lambda: earthaccess.search_datasets(**wanted), product)
    if not collections:
        raise RuntimeError(f"no version {VERSION} of {product} in the catalogue of NASA")
    collection, days = collections[0]["meta"]["concept-id"], (str(period.start), str(period.end))
    wanted, found = {"concept_id": collection, "bounding_box": box, "temporal": days}, {}
    for result in asked(lambda: earthaccess.search_data(**wanted), product):
        name = granule_name(f"{result['meta'].get('native-id', '')} {result['umm'].get('GranuleUR', '')}")
        if name:
            found[name] = result["meta"]["concept-id"]
    return collection, dict(sorted(found.items()))


def asked[Value](action: Callable[[], Value], label: str) -> Value:
    """The value of a request to NASA. It can fail in many ways, so every error is tried again."""
    return with_retry(action, label, wait_s=RETRY_WAIT_S)


def order(collection: str, box: Box, granule_ids: list[str], folder: Path) -> bool:
    """Order the granules, cut to the box, into `folder`; whether every order ended without an error: only
    then is a granule that did not come empty."""
    os.environ["VERBOSE"] = "FALSE"  # harmony-py prints the path of every file otherwise
    client, complete = Client(auth=login(), download_timeout=DOWNLOAD_TIMEOUT_S), True
    for first in range(0, len(granule_ids), GRANULES_PER_ORDER):
        batch = granule_ids[first : first + GRANULES_PER_ORDER]
        request = Request(
            collection=Collection(id=collection), spatial=BBox(*box), granule_id=batch, skip_preview=True
        )
        job = client.submit(request)
        print(f"  [Harmony {job}] {len(batch)} granules ordered")
        complete = finished(client, job) and complete
        for file in client.download_all(job, directory=str(folder), overwrite=False):
            file.result()  # each is written whole; an error of its download is raised here
    return complete


def finished(client: Client, job: str) -> bool:
    """Wait for the end of a Harmony job; whether it ended without an error."""
    started = time.monotonic()
    while True:
        status = client.status(job)
        state = status["status"]
        if state in ("failed", "canceled"):
            raise RuntimeError(f"Harmony job {job} {state}: {status.get('message')}")
        if state in ("successful", "complete", "complete_with_errors"):
            return state != "complete_with_errors"
        minutes = (time.monotonic() - started) / 60
        print(f"  [Harmony {job}] {state}, {status.get('progress', 0)} % after {minutes:.0f} min")
        time.sleep(30)


def granule_name(text: str) -> str | None:
    """The name of a granule within a file name or a line of the catalogue."""
    found = GRANULE.search(text)
    return found.group(0) if found else None


# The tables of points ---------------------------------------------------------------------------------------


def write_points(reservoir_id: int, product: str, folder: Path, box: Box) -> str:
    """The table of the points of a product inside the box, from every granule on disk; how many there are."""
    granules = [path for path in sorted(folder.glob("*.h5")) if granule_name(path.name)]
    beams = [points for path in granules for points in read_beams(path, product)]
    empty = pd.DataFrame(columns=[*DATASETS[product], "date", "beam", "granule"])
    table = pd.concat(beams, ignore_index=True) if beams else empty
    west, south, east, north = box
    table = table[table["lon"].between(west, east) & table["lat"].between(south, north)]
    table = table.drop_duplicates().sort_values(["date", "beam"]).reset_index(drop=True)
    write_table(table, reservoir_id, TABLES[product])
    return f"{len(table):,} {product} points on {table['date'].nunique()} dates"


def read_beams(path: Path, product: str) -> list[pd.DataFrame]:
    """The points of a granule that have a place and a height, one table for each beam."""
    datasets, name, beams = DATASETS[product], granule_name(path.name), []
    passed, place_and_height = name.split("_")[1], list(datasets)[:3]
    day = f"{passed[:4]}-{passed[4:6]}-{passed[6:8]}"
    with h5py.File(path, "r") as file:
        for beam in BEAMS:
            if any(f"{beam}/{dataset}" not in file for dataset in datasets.values()):
                continue
            columns = {column: values(file[f"{beam}/{dataset}"]) for column, dataset in datasets.items()}
            points = pd.DataFrame(columns).dropna(subset=place_and_height)
            beams.append(points.assign(date=day, beam=beam, granule=name))
    return beams


def values(dataset: h5py.Dataset) -> np.ndarray:
    """The values of a dataset in one row, NaN where it holds its fill value, the largest number of its
    type (3.4e38 or 1.8e308)."""
    row = dataset[()].astype(np.float64).reshape(-1)
    return np.where(np.abs(row) > 1e30, np.nan, row)


# The terrain model and the geoid ----------------------------------------------------------------------------


def fetch_public_files(reservoir_id: int, offline: bool) -> None:
    """Fetch the geoid and the terrain model of a reservoir where they are not on disk."""
    geoid = passport_file(reservoir_id, "geoid")
    terrain, grid_of_map = passport_file(reservoir_id, "terrain"), swop_grid(reservoir_id)
    missing = [] if geoid.exists() else [geoid]
    missing += [] if is_on_grid(terrain, grid_of_map) else [terrain]
    if missing and offline:
        names = " and ".join(shown(path) for path in missing)
        raise FileNotFoundError(f"{names} not on disk: run reservoir-passport {reservoir_id} --step icesat2")
    if geoid in missing:
        print("  [geoid] 81 MB, once for all reservoirs")
        content = network.get(GEOID_URL, "geoid").content
        with written_whole(geoid) as part:
            part.write_bytes(content)
    if terrain in missing:
        write_terrain(terrain, grid_of_map)


def swop_grid(reservoir_id: int) -> dict:
    """The rasterio profile of the SWOP map."""
    with rasterio.open(require(reservoir_id, "swop")) as dataset:
        return dataset.profile


def is_on_grid(path: Path, profile: dict) -> bool:
    """Whether the terrain file is on disk and on this grid."""
    if not path.exists():
        return False
    with rasterio.open(path) as dataset:
        return all(dataset.profile[key] == profile[key] for key in GRID)


def write_terrain(path: Path, profile: dict) -> None:
    """The terrain model on the grid of the profile, in m above sea level (network)."""
    grid, shape = profile["transform"], (profile["height"], profile["width"])
    west, south, east, north = transform_bounds(profile["crs"], CRS, *array_bounds(*shape, grid))
    tiles = [
        f"{'N' if lat >= 0 else 'S'}{abs(lat):02d}_00_{'E' if lon >= 0 else 'W'}{abs(lon):03d}_00"
        for lat in range(math.floor(south), math.floor(north) + 1)
        for lon in range(math.floor(west), math.floor(east) + 1)
    ]
    urls = [TERRAIN_URL.format(tile=tile) for tile in tiles]
    terrain = with_retry(lambda: warped(urls, profile), "terrain", (RasterioIOError,))
    # decimetres, finer than the model is accurate
    bands = {"terrain": np.round(terrain, 1)}
    write_geotiff(path, bands, grid, profile["crs"], np.nan)


def warped(urls: list[str], profile: dict) -> np.ndarray:
    """Public rasters on the grid of the profile (bilinear), NaN where none has a value. A tile that the
    server does not have is open sea."""
    grid = {key: profile[key] for key in GRID}
    result = np.full((profile["height"], profile["width"]), np.nan, dtype=np.float32)
    with rasterio.Env(**GDAL_OPTIONS):
        for url in urls:
            try:
                with (
                    rasterio.open(url) as source,
                    WarpedVRT(
                        source, **grid, resampling=Resampling.bilinear, nodata=np.nan, dtype="float32"
                    ) as tile,
                ):
                    values = tile.read(1)
            except RasterioIOError as error:
                if "404" in str(error):
                    continue
                raise
            result = np.where(np.isfinite(values), values, result)
    return result


def geoid_height(reservoir_id: int, points: pd.DataFrame) -> np.ndarray:
    """The height of the geoid above the ellipsoid at the points (`lon`, `lat`), in m, bilinear."""
    if points.empty:
        return np.array([])
    lon, lat, margin = points["lon"].to_numpy(), points["lat"].to_numpy(), GEOID_MARGIN_DEG
    with rasterio.open(require(reservoir_id, "geoid")) as dataset:
        box = lon.min() - margin, lat.min() - margin, lon.max() + margin, lat.max() + margin
        window = from_bounds(*box, dataset.transform).round_offsets().round_lengths()
        heights, grid = dataset.read(1, window=window).astype(float), dataset.window_transform(window)
    columns = grid.c + (np.arange(heights.shape[1]) + 0.5) * grid.a
    rows = grid.f + (np.arange(heights.shape[0]) + 0.5) * grid.e
    return RegularGridInterpolator((rows[::-1], columns), heights[::-1])(np.column_stack([lat, lon]))
