"""The files of a reservoir passport: the first module writes them, the second reads some of them. Their
names are the block `files` of defaults_reservoir_passport.yaml, which also sets the two folders, `output`
for the results and `root` for the working files; a study can set other folders."""

from datetime import date
from pathlib import Path

import pandas as pd
import rasterio

from common.config import Period, load_yaml, study
from common.files import read_csv, resolve, shown, write_csv
from common.reservoirs import reservoir_keys, reservoir_label

DEFAULTS_PATH = Path(__file__).parents[1] / "reservoir_passport" / "defaults_reservoir_passport.yaml"
DEFAULTS: dict[str, object] = load_yaml(DEFAULTS_PATH)


def passport_file(reservoir_id: int, name: str) -> Path:
    """A file or folder of a reservoir passport by its name in `files`: passport_file(1642, "swop")."""
    folders = {key: study().reservoir_passport.get(key, DEFAULTS[key]) for key in ("root", "output")}
    return resolve(DEFAULTS["files"][name].format(**folders, reservoir=reservoir_label(reservoir_id)))


def require(reservoir_id: int, name: str) -> Path:
    """A file of a reservoir passport that has to be there (passport_file)."""
    path = passport_file(reservoir_id, name)
    if not path.exists():
        raise FileNotFoundError(f"{shown(path)} missing: run reservoir-passport {reservoir_id}")
    return path


def swop_period(reservoir_id: int) -> Period:
    """The period that the SWOP map of a reservoir rests on, from the map itself."""
    with rasterio.open(require(reservoir_id, "swop")) as dataset:
        start, end = dataset.tags()["period"].split("/")
    return Period(date.fromisoformat(start), date.fromisoformat(end))


def monthly_table(reservoir_id: int) -> pd.DataFrame:
    """The monthly table of a reservoir passport, indexed by the first day of the month: `water_area_km2` and,
    with an accepted bathymetry, `water_level_m` and `active_storage_mcm`."""
    table = read_csv(require(reservoir_id, "time_series_monthly"))
    return table.set_index(pd.to_datetime(table.pop("month"), format="%Y-%m"))


def write_table(table: pd.DataFrame, reservoir_id: int, name: str) -> None:
    """`table` as the CSV file `name` of a reservoir passport, with the columns `label` and `id` in front, so
    that the tables of several reservoirs, or of two polygon files, can be put together."""
    keys = pd.DataFrame(reservoir_keys(reservoir_id), index=table.index)
    write_csv(pd.concat([keys, table], axis=1), passport_file(reservoir_id, name))
