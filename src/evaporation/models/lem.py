"""LEM, the Lake Evaporation Model (Zhao and Gao 2019): the monthly evaporation of a reservoir.

The water is one mixed column with one temperature. Every month this temperature moves towards the equilibrium
temperature, at which water and air exchange no heat; the deeper the column, the slower. The heat the column
takes up or releases on the way is the heat storage change in the Penman equation.

    result = lem(forcing, water, parameters)

The equations are those of lakeEvap, the code of the authors (https://github.com/gzhaowater/lakeEvap, MIT).
Two points differ: a month has its own length in place of 30 days, and the albedo comes with the forcing in
place of a constant 0.10. The Penman equation and the terms of the weather are in penman_equation.py, the
parameters in defaults_evaporation.yaml.
"""

import numpy as np
import pandas as pd

from evaporation.models.inputs import Parameters, Water, check_months, months_twice
from evaporation.models.penman_equation import (
    KELVIN,
    SIGMA,
    WATER_HEAT_CAPACITY,
    radiation_and_evaporation,
    surface_terms,
    vapour_pressure_slope,
)


def lem(forcing: pd.DataFrame, water: Water, parameters: Parameters) -> pd.DataFrame:
    """The evaporation of every month in mm/day (`evap_mm_day`), with the energy terms behind it in W/m².

    forcing: the weather, one row per month, indexed by the first day of the month:
        sw_down_wm2          downward shortwave radiation, W/m²
        albedo               albedo of the water, 0 to 1
        air_temp_c           air temperature, °C
        vapour_pressure_kpa  vapour pressure of the air, kPa
        wind_2m_ms           wind speed at 2 m, m/s
    water: latitude, elevation, area, depth and fetch; the depth static (one value) or dynamic (one per month)
    parameters: the block `parameters` of defaults_evaporation.yaml

    A month without water (area 0) evaporates nothing, and the column starts again after it."""
    check_months(forcing.index)
    water = water.per_month(forcing.index)
    terms = surface_terms(forcing, water, parameters)
    depth_m = mixing_depth(water, parameters)
    equilibrium_c = equilibrium_temperature(terms, parameters)
    lag_days = lag_time(terms, depth_m)
    start_c, end_c = mixed_column_temperature(terms, equilibrium_c, lag_days, parameters.lem.spin_up_months)
    storage_mj = heat_storage_change(depth_m, start_c, end_c, terms.days)
    # as in lakeEvap, the water of LEM radiates at the air temperature
    result = radiation_and_evaporation(terms, terms.air_temp_c, storage_mj, parameters)
    return result.assign(water_temp_c=end_c, column_depth_m=depth_m)


def mixing_depth(water: Water, parameters: Parameters) -> pd.Series:
    """Depth of the mixed column in m: the mean depth, at most the epilimnion 4.6 A^0.205 (lakeEvap)."""
    epilimnion_m = parameters.lem.epilimnion_factor * water.area_km2**parameters.lem.epilimnion_exponent
    return np.minimum(water.depth_m, epilimnion_m)


def equilibrium_temperature(terms: pd.DataFrame, parameters: Parameters) -> pd.Series:
    """Temperature in °C at which water and air exchange no heat (Zhao and Gao 2019, Eq. 8):

        Te = [(k εa + f (Δ + γ)) Ta + (1 − α) K − b (εw − εa) − f D] / [k εw + f (Δ + γ)]

    with the longwave radiation as the line k T + b (Eqs. 4 and 5); the other symbols in surface_terms."""
    slope, offset = parameters.lem.longwave_slope, parameters.lem.longwave_offset
    water_emissivity = parameters.surface.water_emissivity
    exchange = terms.wind_function * (terms.slope + terms.gamma)
    return (
        (slope * terms.air_emissivity + exchange) * terms.air_temp_c
        + (1.0 - terms.albedo) * terms.shortwave_mj
        - offset * (water_emissivity - terms.air_emissivity)
        - terms.wind_function * terms.deficit_kpa
    ) / (slope * water_emissivity + exchange)


def lag_time(terms: pd.DataFrame, depth_m: pd.Series) -> pd.Series:
    """Lag of the column behind the equilibrium temperature in days, longer for deeper water (Eq. 10):

    τ = ρw cw h / [4 σ (Twb + 273.15)³ + f (Δwb + γ)]     wb: at the wet-bulb temperature"""
    wet_bulb_c = wet_bulb(terms.air_temp_c, terms.vapour_pressure_kpa)
    radiation = 4.0 * SIGMA * (wet_bulb_c + KELVIN) ** 3
    exchange = terms.wind_function * (vapour_pressure_slope(wet_bulb_c) + terms.gamma)
    return WATER_HEAT_CAPACITY * depth_m / (radiation + exchange)


def wet_bulb(air_temp_c: pd.Series, vapour_pressure_kpa: pd.Series) -> pd.Series:
    """Wet-bulb temperature in °C from the dew point, at an air pressure of 100 kPa (lakeEvap)."""
    log_pressure = np.log(vapour_pressure_kpa)
    dew_point = (116.9 + 237.3 * log_pressure) / (16.78 - log_pressure)
    slope = 4098.0 * vapour_pressure_kpa / (dew_point + 237.3) ** 2
    gamma = 0.00066 * 100.0
    return np.minimum((gamma * air_temp_c + slope * dew_point) / (gamma + slope), air_temp_c)


def mixed_column_temperature(
    terms: pd.DataFrame, equilibrium_c: pd.Series, lag_days: pd.Series, spin_up_months: int
) -> tuple[np.ndarray, np.ndarray]:
    """Temperature of the column in °C at the start and at the end of every month, never below 0 °C (Eq. 9):

        Tw = Te + (Tw,0 − Te) exp(−Δt / τ)

    A month starts where the month before ended. The first month, and the first one after a month without
    water, start at the air temperature. The first months run twice to forget this start (months_twice)."""
    n_months = len(terms)
    air_c, target_c = terms.air_temp_c.to_numpy(), equilibrium_c.to_numpy()
    distance_left = np.exp(-terms.days / lag_days).to_numpy()  # share of the way to Te left after the month
    start_c, end_c = np.full(n_months, np.nan), np.full(n_months, np.nan)
    before_c = np.nan  # the end of the month before; NaN: no water
    for month in [*range(months_twice(n_months, spin_up_months)), *range(n_months)]:
        start_c[month] = air_c[month] if np.isnan(before_c) else before_c
        temp_c = target_c[month] + (start_c[month] - target_c[month]) * distance_left[month]
        end_c[month] = before_c = np.maximum(temp_c, 0.0)
    return start_c, end_c


def heat_storage_change(
    depth_m: pd.Series, start_c: np.ndarray, end_c: np.ndarray, days: pd.Series
) -> pd.Series:
    """Heat the water takes up (positive) or releases in a month: G = ρw cw h (Tw − Tw,0) / Δt (Eq. 11)."""
    return WATER_HEAT_CAPACITY * depth_m * (end_c - start_c) / days
