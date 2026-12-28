"""The study file in use, and how every setting is read and checked.

A command names the study file with `--config <file>`, or the environment variable RESERVOIR_STUDY does; none
is built in. It has the polygon file with its reservoirs, what the study sets for single reservoirs, and what
it sets for each module in place of the defaults beside the code (`merged`).

A block of a YAML file becomes an object of a frozen dataclass (`build`): one field per key, with the name of
the key. An unknown or a missing key stops with its name and the place of its block, and so does a value of
another type than that of its field. Values are taken as written, apart from three kinds of field: a dataclass
field is built from its block, a date field from YYYY-MM-DD (a time of day stops), and a path field starts
from the project folder. The type of a number says which numbers it takes (NUMBERS): `min_depth_m: Positive`
stops at "0,6", at an empty key and at 0.
"""

import math
import os
from collections.abc import Callable
from dataclasses import dataclass, is_dataclass
from datetime import date, datetime
from functools import cache
from pathlib import Path
from types import NoneType
from typing import NewType, get_args, get_origin, get_type_hints

import pandas as pd
import yaml

from common.files import resolve

STUDY_VARIABLE = "RESERVOIR_STUDY"  # names the study file for the whole process
BLOCKS = ("reservoirs", "per_reservoir", "reservoir_passport", "evaporation")
# what a study can set for one reservoir: the buffer around its polygon, the elevations of its drawdown zone,
# other values for the block `bathymetry` of the reservoir passport, and the elevation of its water surface
RESERVOIR_KEYS = ("buffer_m", "elevation_window", "bathymetry", "elevation_m")
OPTIONAL_COLUMNS = ("area_field", "dam_year_field", "dam_height_field", "elevation_field")
Positive = NewType("Positive", float)
NotNegative = NewType("NotNegative", float)
Share = NewType("Share", float)
Count = NewType("Count", int)
# what a number of the settings has to be, by the type of its field
NUMBERS: dict[object, tuple[str, Callable[[float], bool]]] = {
    float: ("a number", math.isfinite),
    Positive: ("a number above 0", lambda value: 0 < value < math.inf),
    NotNegative: ("a number of 0 or more", lambda value: 0 <= value < math.inf),
    Share: ("a number above 0 and up to 1", lambda value: 0 < value <= 1),
    int: ("a whole number", math.isfinite),
    Count: ("a whole number of 0 or more", lambda value: value >= 0),
}


@dataclass(frozen=True)
class Period:
    """First and last day of a period."""

    start: date
    end: date

    def __post_init__(self) -> None:
        if self.start > self.end:
            raise ValueError(f"the period starts ({self.start}) after it ends ({self.end})")

    def months(self, before: int = 0) -> pd.DatetimeIndex:
        """The first day of every month with a day of the period, and of the `before` months ahead of it."""
        first = pd.Timestamp(self.start).replace(day=1) - pd.DateOffset(months=before)
        return pd.date_range(first, self.end, freq="MS", name="month")

    def contains(self, days: str | pd.Series) -> bool | pd.Series:
        """Whether a day (YYYY-MM-DD) lies in the period; of a column of days, which of them do."""
        return (str(self.start) <= days) & (days <= str(self.end))


@dataclass(frozen=True)
class Polygons:
    """Block `reservoirs`: the one polygon file of the reservoirs, and its columns."""

    file: str
    id_field: str
    label: str
    ids: list[int]
    # a study leaves these out, or sets them to null, where its file has no such layer or column
    layer: str | None
    name_fields: list[str] | None
    area_field: str | None
    dam_year_field: str | None
    dam_height_field: str | None
    elevation_field: str | None


@dataclass(frozen=True)
class Study:
    """A study file; the blocks of the two modules as they are written."""

    path: Path
    reservoirs: Polygons
    per_reservoir: dict[int, dict]
    reservoir_passport: dict
    evaporation: dict


# The study file ---------------------------------------------------------------------------------------------


def study_path() -> Path:
    """The study file in use, as the environment variable names it; stops where none is named or there."""
    chosen = os.environ.get(STUDY_VARIABLE)
    if not chosen:
        raise ValueError(
            f"no study file named: give it with --config <file>, or once with export {STUDY_VARIABLE}=<file>"
        )
    if not Path(chosen).is_file():
        raise FileNotFoundError(f"no study file {chosen}, looked for from {Path.cwd()}")
    return Path(chosen)


def use_study(path: str | Path | None) -> None:
    """Make `path` the study in use, or keep the one the environment variable names. The file is read anew."""
    if path:
        os.environ[STUDY_VARIABLE] = str(path)
    study.cache_clear()


@cache
def study() -> Study:
    """The study in use, read at the first call."""
    return read_study(study_path())


def read_study(path: Path) -> Study:
    """The study file at `path`. A block written without a key is empty, as is one that is not there."""
    blocks = load_yaml(path)
    if not isinstance(blocks, dict):
        raise ValueError(f"{path.name}: expected the blocks {list(BLOCKS)}, found {blocks!r}")
    unknown = sorted(set(blocks) - set(BLOCKS), key=str)
    if unknown:
        raise ValueError(f"{path.name}: unknown block(s) {unknown}, expected {list(BLOCKS)}")
    blocks = dict.fromkeys(BLOCKS) | blocks
    for name, block in blocks.items():
        if not isinstance(block, dict | None):
            raise ValueError(f"{path.name} > {name}: expected a block, found {block!r}")
    if not blocks["reservoirs"]:
        raise ValueError(f"{path.name}: no block `reservoirs`, which names the polygon file")
    per_reservoir, passport, evaporation = (blocks[name] or {} for name in BLOCKS[1:])
    check_per_reservoir(per_reservoir, f"{path.name} > per_reservoir")
    reservoirs = dict.fromkeys(("layer", "name_fields", *OPTIONAL_COLUMNS)) | blocks["reservoirs"]
    polygons = build(Polygons, reservoirs, f"{path.name} > reservoirs")
    return Study(path, polygons, per_reservoir, passport, evaporation)


def check_per_reservoir(per_reservoir: dict, where: str) -> None:
    """Stop unless every entry of the block `per_reservoir` is a reservoir id (a whole number) with a block
    of keys of RESERVOIR_KEYS, and its elevation a number; `where` names the block in the message."""
    for reservoir_id, entry in per_reservoir.items():
        if isinstance(reservoir_id, bool) or not isinstance(reservoir_id, int):
            raise ValueError(f"{where}: {reservoir_id!r} is not a reservoir id (a whole number)")
        expected = f"expected a block with keys of {list(RESERVOIR_KEYS)}"
        if not isinstance(entry, dict):
            raise ValueError(f"{where} > {reservoir_id}: {expected}, found {entry!r}")
        unknown = sorted(set(entry) - set(RESERVOIR_KEYS), key=str)
        if unknown:
            raise ValueError(f"{where} > {reservoir_id}: unknown key(s) {unknown}, {expected}")
        if "elevation_m" in entry:
            check_number(entry["elevation_m"], float, f"{where} > {reservoir_id} > elevation_m")


# A block of a YAML file as an object ------------------------------------------------------------------------


def build[Block](kind: type[Block], block: object, where: str) -> Block:
    """The block `where` of the settings as an object of `kind`; its keys must be exactly the fields."""
    fields = get_type_hints(kind)
    if not isinstance(block, dict):
        raise ValueError(f"{where}: expected a block with the keys {sorted(fields)}, found {block!r}")
    unknown, missing = sorted(set(block) - set(fields), key=str), sorted(set(fields) - set(block))
    if unknown or missing:
        raise ValueError(f"{where}: unknown key(s) {unknown}, missing key(s) {missing}")
    values = {name: field_value(hint, block[name], f"{where} > {name}") for name, hint in fields.items()}
    try:
        return kind(**values)
    except ValueError as error:  # a block that checks itself (a period that ends before it starts)
        raise ValueError(f"{where}: {error}") from None


def field_value(hint: object, value: object, where: str) -> object:
    """The value of a key as the type of its field asks for; null only where the type allows it."""
    if NoneType in get_args(hint):  # float | None
        if value is None:
            return None
        hint = next(kind for kind in get_args(hint) if kind is not NoneType)
    if is_dataclass(hint):
        return build(hint, value, where)
    if get_origin(hint) is list:
        if not isinstance(value, list):
            raise ValueError(f"{where}: expected a list, found {value!r}")
        (kind,) = get_args(hint)
        return [field_value(kind, item, where) for item in value]
    if hint is date:
        return as_date(value, where)
    if hint in NUMBERS:
        check_number(value, hint, where)
    if hint is bool and not isinstance(value, bool):
        raise ValueError(f"{where}: {value!r} is not true or false")
    # null or a number would fail far from here without the key; "" would be the project folder
    if hint in (str, Path) and not (isinstance(value, str) and value.strip()):
        raise ValueError(f"{where}: expected a {'path' if hint is Path else 'text'}, found {value!r}")
    return resolve(value) if hint is Path else value


def merged(defaults: dict, study: dict) -> dict:
    """`defaults` with the values of `study` in their place: a block (a dict in both) is merged key by key,
    and one that the study leaves empty changes nothing; any other value of the study, a list too, replaces
    that of the defaults whole. A key the defaults do not have is added: `build` stops on it where the class
    of its block does not know it."""
    result = dict(defaults)
    for key, value in study.items():
        block = result.get(key)
        if isinstance(block, dict) and isinstance(value, dict | None):
            result[key] = merged(block, value or {})
        else:
            result[key] = value
    return result


def check_number(value: object, kind: object, where: str) -> None:
    """Stop unless `value` is a number of the kind (NUMBERS); `where` names its place in the message."""
    words, allowed = NUMBERS[kind]
    number = isinstance(value, int if kind in (int, Count) else int | float) and not isinstance(value, bool)
    if not number or not allowed(value):
        raise ValueError(f"{where}: {value!r} is not {words}")


def as_date(value: object, where: str) -> date:
    """A date of the settings: written as YYYY-MM-DD, with or without quotes; one with a time of day stops."""
    # YAML reads a bare 2026-01-01 00:00:00 as a datetime, a date to isinstance that cannot be compared with
    # one; taking its day would turn the stamp that closes a span into one more day without a word
    if isinstance(value, datetime):
        raise ValueError(f"{where}: {value} is not a date (YYYY-MM-DD): write the day without a time")
    if isinstance(value, date):
        return value
    try:
        return date.fromisoformat(str(value))
    except ValueError:
        raise ValueError(f"{where}: {value!r} is not a date (YYYY-MM-DD)") from None


class UniqueKeyLoader(yaml.SafeLoader):
    """Reads YAML, but stops at a key written twice in one block: YAML keeps the last copy without a word, so
    a run or a reservoir of a config could vanish."""

    def compose_mapping_node(self, anchor: str | None) -> yaml.MappingNode:
        """A block as it is written, before YAML merges others into it (<<)."""
        node = super().compose_mapping_node(anchor)
        first_line: dict[str, int] = {}
        for key_node, _value_node in node.value:
            key, line = str(key_node.value), key_node.start_mark.line + 1
            if key in first_line:
                raise yaml.YAMLError(
                    f"{Path(self.name).name}, line {line}: the key {key!r} comes twice in one block "
                    f"(first on line {first_line[key]})"
                )
            first_line[key] = line
        return node


def load_yaml(path: Path) -> object:
    """The content of a YAML file. Stops with the place of a syntax error or of a key written twice, and at a
    date that no calendar has, 2018-13-01."""
    loader = UniqueKeyLoader(path.read_text(encoding="utf-8"))
    loader.name = str(path)  # PyYAML calls a text "<unicode string>" in the place of a syntax error
    try:
        return loader.get_single_data()
    except yaml.YAMLError as error:
        raise ValueError(str(error)) from None
    except ValueError as error:
        raise ValueError(f"{path.name}: a date that does not exist ({error})") from None
