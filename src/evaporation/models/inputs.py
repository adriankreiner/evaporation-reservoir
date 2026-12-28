"""What a model takes beside the forcing: the water body of a reservoir (`Water`) and the parameters
(`Parameters`), with the checks of the months.

A month of area 0 has no water: its terms are empty (NaN), and nothing evaporates. The parameters have one
class per block of `parameters` in defaults_evaporation.yaml and one field per value, whose unit and source
stand beside it there. Nothing here reads files.
"""

from dataclasses import dataclass, replace

import numpy as np
import pandas as pd

from common.config import Count, NotNegative, Positive, Share, check_number

type Monthly = float | pd.Series  # one value for all months (static), or one per month (dynamic)


@dataclass(frozen=True)
class Water:
    """The water body of a reservoir. Area, depth and fetch are each one value or a series by month."""

    latitude: float  # degrees, north positive
    elevation_m: float  # of the water surface, above sea level
    area_km2: Monthly  # 0: a month without water
    depth_m: Monthly | None = None  # mean depth, which LEM and LTEM need
    fetch_m: Monthly | None = None  # length of open water along the wind; None: the square root of the area

    def monthly_area(self, months: pd.DatetimeIndex) -> pd.Series:
        """The water area of each of `months` in km², none (NaN) in a month without water."""
        area = pd.Series(self.area_km2, months, dtype=float, name="area_km2")
        check_values(area, pd.Series(True, months))
        return area.where(area > 0)

    def per_month(self, months: pd.DatetimeIndex) -> "Water":
        """The same water body with one value for each of `months`, none (NaN) in a month without water."""
        area = self.monthly_area(months)
        wet = area.notna()
        fetch = np.sqrt(area * 1e6) if self.fetch_m is None else self.fetch_m
        depth = pd.Series(self.depth_m, months, dtype=float, name="depth_m")
        fetch = pd.Series(fetch, months, dtype=float, name="fetch_m")
        for length in (depth, fetch):
            check_values(length.where(length > 0), wet)
        return replace(self, area_km2=area, depth_m=depth.where(wet), fetch_m=fetch.where(wet))


def months_with_water(forcing: pd.DataFrame, columns: list[str], area_km2: pd.Series) -> pd.DataFrame:
    """The columns of the forcing that a model reads, NaN in the months without water (`area_km2` NaN). Stops
    at a missing column and at a month with water that has no value."""
    absent = [column for column in columns if column not in forcing]
    if absent:
        raise ValueError(f"the forcing has no column {', '.join(absent)}")
    wet = area_km2.notna()
    for column in columns:
        check_values(forcing[column], wet)
    return forcing.loc[wet, columns].reindex(forcing.index)


def check_months(months: pd.DatetimeIndex) -> None:
    """Stop unless the months follow each other: a water column carries its heat from one to the next."""
    if not months.equals(pd.date_range(months[0], periods=len(months), freq="MS")):
        raise ValueError(
            "the forcing needs one row for every month, in order, indexed by the date of its first day"
        )


def months_twice(n_months: int, spin_up_months: int) -> int:
    """How many of the first months a water column runs twice, so that the temperature it starts from is
    forgotten: whole years alone, so that the first month follows the season before it."""
    return min(spin_up_months, n_months) // 12 * 12


def check_values(values: pd.Series, needed: pd.Series) -> None:
    """Stop at a month that needs a value (`needed` True) and has none, naming the column and the month."""
    missing = values.index[(needed & ~np.isfinite(values)).to_numpy()]
    if len(missing):
        raise ValueError(
            f"{values.name}: no valid value in {len(missing)} month(s), the first {missing[0]:%Y-%m}"
        )


# The parameters ---------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class RetParameters:
    """Block `ret`. The coefficient is one number, twelve from January to December, or one for each month by
    its name, {"2018-01": 1.05, ...}."""

    kc: float | list[float] | dict[str, float]

    def __post_init__(self) -> None:
        values = {"kc": self.kc}
        if isinstance(self.kc, dict):
            values = {f"kc > {month}": value for month, value in self.kc.items()}
        elif isinstance(self.kc, list):
            if len(self.kc) != 12:
                raise ValueError(f"kc: expected twelve values, January to December, found {len(self.kc)}")
            values = {f"kc > value {number}": value for number, value in enumerate(self.kc, 1)}
        for place, value in values.items():
            check_number(value, Positive, place)

    def monthly_kc(self, months: pd.DatetimeIndex) -> pd.Series:
        """The coefficient of each of `months`. Stops at a month that has none."""
        values = self.kc
        if isinstance(values, dict):
            values = [values.get(month) for month in months.strftime("%Y-%m")]
        elif isinstance(values, list):
            values = np.array(values)[months.month - 1]
        kc = pd.Series(values, months, dtype=float, name="kc")
        check_values(kc, pd.Series(True, months))
        return kc


@dataclass(frozen=True)
class SurfaceParameters:
    """Block `surface`."""

    water_emissivity: Share
    wind_offset: Positive
    wind_slope: Positive
    fetch_exponent: float


@dataclass(frozen=True)
class LemParameters:
    """Block `lem`."""

    epilimnion_factor: Positive
    epilimnion_exponent: Positive
    longwave_slope: Positive
    longwave_offset: Positive
    spin_up_months: Count


@dataclass(frozen=True)
class LtemParameters:
    """Block `ltem`."""

    layer_m: Positive
    inner_step_days: Positive
    spin_up_months: Count
    infrared_share: Share
    infrared_attenuation: Positive
    visible_factor: Positive
    visible_exponent: float
    enhanced_factor: NotNegative
    min_stability: Positive
    skin_thickness_m: NotNegative


@dataclass(frozen=True)
class Parameters:
    """Block `parameters`."""

    ret: RetParameters
    surface: SurfaceParameters
    lem: LemParameters
    ltem: LtemParameters
