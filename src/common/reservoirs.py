"""The reservoirs of the polygon file that the study names (block `reservoirs`): one file with polygons and an
id number, in any format GDAL reads. A study names the other columns that its file has."""

from dataclasses import dataclass
from pathlib import Path

import geopandas as gpd
import pandas as pd
import pyogrio
from pyogrio.errors import DataLayerError, DataSourceError
from shapely.geometry.base import BaseGeometry

from common.config import OPTIONAL_COLUMNS, Polygons, study
from common.files import resolve, shown

CRS = "EPSG:4326"  # coordinate system of every polygon in memory
EQUAL_AREA = "EPSG:6933"  # the projection in which areas are measured (EASE-Grid 2.0)
UNKNOWN = -99  # how Global Dam Watch writes a number that it does not know
ID_COLUMNS = ["label", "id"]  # the first two columns of every table of both modules


@dataclass(frozen=True)
class Reservoir:
    reservoir_id: int  # id of the reservoir in the polygon file (GDW_ID for Global Dam Watch)
    name: str  # first filled column of `name_fields`, else "unnamed"; label and id without name columns
    geometry: BaseGeometry  # EPSG:4326
    area_km2: float  # column `area_field`, else the area of the polygon
    utm_crs: str  # EPSG code of the UTM zone, the working CRS of the reservoir passport
    dam_year: int | None  # year the dam was finished, where the file has the column and a value
    dam_height_m: float | None  # the same for the height of the dam
    elevation_m: float | None  # of the water surface, above sea level: of the study, else of the file

    @property
    def title(self) -> str:
        """For the title of a figure: Al Massira (GDW 1642)."""
        return f"{self.name} ({study().reservoirs.label.upper()} {self.reservoir_id})"

    @property
    def printed(self) -> str:
        """For a printed line: gdw1642 Al Massira."""
        label = reservoir_label(self.reservoir_id)
        return label if self.name == label else f"{label} {self.name}"


def reservoir_label(reservoir_id: int) -> str:
    """The label of the study and the id: the name of the folders of a reservoir and part of its file names,
    gdw1642."""
    return f"{study().reservoirs.label}{reservoir_id}"


def reservoir_keys(reservoir_id: int) -> dict[str, object]:
    """The first two columns of every table: the label of the polygon file and the id."""
    return {"label": study().reservoirs.label, "id": reservoir_id}


def reservoir_name(row: gpd.GeoSeries, reservoir_id: int, polygons: Polygons) -> str:
    if not polygons.name_fields:
        return f"{polygons.label}{reservoir_id}"
    # some reservoirs of a file carry no name at all; str() would put "nan" into titles and tables
    names = [row[key] for key in polygons.name_fields if isinstance(row[key], str) and row[key].strip()]
    return names[0] if names else "unnamed"


def polygon_file() -> Path:
    """The polygon file of the study (reservoirs > file). Stops unless it can be read and has the columns that
    the study names."""
    polygons = study().reservoirs
    path = resolve(polygons.file)
    if not path.exists():
        raise FileNotFoundError(f"no polygon file {path} (reservoirs > file of the study file)")
    try:
        info = pyogrio.read_info(path, layer=polygons.layer)
    except (DataLayerError, DataSourceError) as error:  # no layer of that name, or no polygon file at all
        raise ValueError(f"{shown(path)}: {error}") from None
    if not info["crs"]:
        raise ValueError(f"{path.name} names no coordinate system (a shapefile has it in its .prj file)")
    found = list(info["fields"])
    named = [polygons.id_field, *(polygons.name_fields or [])]
    named += [getattr(polygons, key) for key in OPTIONAL_COLUMNS if getattr(polygons, key)]
    missing = sorted(set(named) - set(found))
    if missing:  # a ValueError that names the file, not a bare KeyError from table[columns]
        raise ValueError(f"{path.name} has no column(s) {missing}; its columns are {found}")
    return path


def checked_ids(ids: pd.Series, path: Path) -> pd.Series:
    """The id column of the polygon file at `path` as whole numbers; stops on a text, a gap, a fraction and an
    id that comes twice."""
    if not pd.api.types.is_numeric_dtype(ids) or ids.isna().any() or (ids % 1 != 0).any():
        raise ValueError(f"{path.name}: the ids in the column {ids.name} are not all whole numbers")
    if ids.duplicated().any():
        twice = sorted(ids[ids.duplicated()].astype(int).unique().tolist())
        raise ValueError(f"{path.name}: the ids {twice} in the column {ids.name} come more than once")
    return ids.astype(int)


def polygon_areas_km2(polygons: gpd.GeoDataFrame) -> pd.Series:
    """The area of each polygon in km²; NaN for a row without one."""
    return polygons.to_crs(EQUAL_AREA).area / 1e6


def reservoir_table() -> pd.DataFrame:
    """Every reservoir of the polygon file in the order of the ids, which are the index: `name` and
    `area_km2`."""
    polygons, path = study().reservoirs, polygon_file()
    table = pyogrio.read_dataframe(path, layer=polygons.layer, read_geometry=False)
    ids = checked_ids(table[polygons.id_field], path)
    # not the id of the row, which iterrows() gives as 1642.0 where every column is a number
    names = [reservoir_name(row, ids[index], polygons) for index, row in table.iterrows()]
    areas = pd.Series([positive(row, polygons.area_field) for _, row in table.iterrows()], table.index, float)
    if areas.isna().any():  # the polygons are read only where they give an area
        outlines = pyogrio.read_dataframe(path, layer=polygons.layer, columns=[])
        areas = areas.fillna(polygon_areas_km2(outlines))
    reservoirs = pd.DataFrame({"id": ids, "name": names, "area_km2": areas})
    return reservoirs.sort_values("id").set_index("id")


def chosen_reservoirs(reservoir_ids: int | list[int]) -> pd.DataFrame:
    """Name and area of the reservoirs of a call, by their id: the one or those given, else the `ids` of the
    study. Stops without one, and at an id, of the call or of `per_reservoir`, that the polygon file does not
    have."""
    given = list(reservoir_ids) if pd.api.types.is_list_like(reservoir_ids) else [reservoir_ids]
    reservoir_ids = given or study().reservoirs.ids
    if not reservoir_ids:
        raise ValueError("no reservoir: give its id on the command line, or under reservoirs > ids")
    known, named = reservoir_table(), [*reservoir_ids, *study().per_reservoir]
    unknown = [str(reservoir_id) for reservoir_id in named if reservoir_id not in known.index]
    if unknown:
        raise ValueError(f"no reservoir {', '.join(unknown)} in the polygon file: reservoir-passport --list")
    return known.loc[list(dict.fromkeys(reservoir_ids))]


def load_reservoir(reservoir_id: int) -> Reservoir:
    """The reservoir `reservoir_id` of the polygon file. Stops on an id without a polygon or with more than
    one, and on a column that the study names and the file lacks."""
    polygons, path = study().reservoirs, polygon_file()
    where = f'"{polygons.id_field}" = {reservoir_id}'  # in quotes, since a column can be named index
    # without the heights that a polygon can have, which Earth Engine refuses
    reservoirs = pyogrio.read_dataframe(path, layer=polygons.layer, where=where, force_2d=True)
    if len(reservoirs) != 1:
        raise ValueError(
            f"{polygons.id_field} {reservoir_id}: found {len(reservoirs)} reservoir polygons in {path.name}"
        )
    if reservoirs.crs != CRS:
        reservoirs = reservoirs.to_crs(CRS)
    row = reservoirs.iloc[0]
    # a hand edit can leave the polygon empty, and the first layer of a file can hold points: without this
    # check the error would name neither the file nor the cause
    if not row.geometry or not row.geometry.area:
        raise ValueError(f"{polygons.id_field} {reservoir_id}: no polygon in this layer of {path.name}")
    utm_crs = reservoirs.estimate_utm_crs().to_string()
    area_km2 = positive(row, polygons.area_field) or polygon_areas_km2(reservoirs).iloc[0]
    dam_year = positive(row, polygons.dam_year_field)
    return Reservoir(
        reservoir_id,
        reservoir_name(row, reservoir_id, polygons),
        row.geometry,
        float(area_km2),
        utm_crs,
        None if dam_year is None else int(dam_year),
        positive(row, polygons.dam_height_field),
        surface_elevation(row, reservoir_id, polygons),
    )


def number(row: gpd.GeoSeries, column: str | None) -> float | None:
    """The value of an optional column; None without one (UNKNOWN too). Stops on a text that is no number."""
    try:
        value = float(row[column]) if column and pd.notna(row[column]) else UNKNOWN
    except ValueError:  # 274 m, or 288,5 with a decimal comma
        raise ValueError(f"{column} of the polygon file is {row[column]!r}, which is no number") from None
    return None if value == UNKNOWN else value


def positive(row: gpd.GeoSeries, column: str | None) -> float | None:
    """The value above 0 of an optional column; None without one."""
    value = number(row, column) or 0.0
    return value if value > 0 else None


def surface_elevation(row: gpd.GeoSeries, reservoir_id: int, polygons: Polygons) -> float | None:
    """The elevation of the water surface in m above sea level: the one the study sets for the reservoir, else
    that of the polygon file, which can lie below 0; None where neither gives one."""
    own = study().per_reservoir.get(reservoir_id, {})
    if "elevation_m" in own:
        return float(own["elevation_m"])
    return number(row, polygons.elevation_field)
