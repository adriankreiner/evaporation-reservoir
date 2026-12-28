"""LTEM, the Lake Temperature and Evaporation Model (Zhao et al. 2020): the monthly evaporation of a
reservoir.

The water is a column of layers whose temperature profile goes on from month to month. Shortwave radiation
is absorbed with depth, a heat flux passes through the surface, diffusion spreads the heat, and unstable
layers mix. The heat flux through the surface is searched for: with it the top layer ends the month at the
temperature that the satellite measures. The heat the column takes up or releases on the way is the heat
storage change in the Penman equation.

    result = ltem(forcing, water, parameters)

An equation number alone is one of Zhao et al. (2020), who published no code; "ours" marks a rule that the
paper does not give. The Penman equation and the terms of the weather are in penman_equation.py, the
parameters in defaults_evaporation.yaml.
"""

from typing import Any, NamedTuple

import numpy as np
import pandas as pd
from scipy.linalg import solve_banded
from scipy.optimize import brentq

from evaporation.models.inputs import Parameters, Water, check_months, months_twice
from evaporation.models.penman_equation import (
    KELVIN,
    MJ_PER_WM2,
    WATER_HEAT_CAPACITY,
    Values,
    longwave,
    radiation_and_evaporation,
    saturation_vapour_pressure,
    surface_terms,
    vapour_pressure_slope,
)

SATELLITE = ["wst_c", "wst_target_c"]  # the columns of the forcing that LTEM adds to those of LEM

GRAVITY = 9.80665  # m s-2
VON_KARMAN = 0.4
SECONDS_PER_DAY = 86_400.0
HEAT_CAPACITY = WATER_HEAT_CAPACITY * 1e6  # ρw cw, J m-3 K-1
MOLECULAR_DIFFUSIVITY = 1.39e-7  # m2 s-1
WATER_CONDUCTIVITY = 0.6  # W m-1 K-1
# numerical limits: the first two are those of the lake model of VIC (Variable Infiltration Capacity), the
# others are ours
MIN_MIXING_WIND_MS = 1.0
MAX_RICHARDSON_ARGUMENT = 4e4
MIN_LAST_LAYER = 0.25  # share of a layer; a thinner rest at the bed joins the layer above
FIRST_BRACKET_WM2 = 50.0  # half-width of the first bracket around the surface flux
FLUX_TOLERANCE_WM2 = 1e-3

type Month = Any  # one row of the table of months that ltem puts together: every column is an attribute


class Profile(NamedTuple):
    """The temperature of the water column, layer by layer from the surface to the bed."""

    boundaries_m: np.ndarray  # depth of the layer boundaries below the surface, from 0 to the bed
    temp_c: np.ndarray  # one value per layer


def ltem(forcing: pd.DataFrame, water: Water, parameters: Parameters) -> pd.DataFrame:
    """The evaporation of every month in mm/day (`evap_mm_day`), with the energy terms behind it in W/m².

    forcing: the weather and the satellite temperature, one row per month, indexed by the first day of the
        month:
        sw_down_wm2          downward shortwave radiation, W/m²
        albedo               albedo of the water, 0 to 1
        air_temp_c           air temperature, °C
        vapour_pressure_kpa  vapour pressure of the air, kPa
        wind_2m_ms           wind speed at 2 m, m/s
        wst_c                water surface temperature, mean of the month, °C
        wst_target_c         water surface temperature on the last day of the month, °C
    water: latitude, elevation, area, depth and fetch; the depth static (one value) or dynamic (one per month)
    parameters: the block `parameters` of defaults_evaporation.yaml

    A month without a satellite temperature (NaN) follows the energy balance of its own surface. A month
    without water (area 0) evaporates nothing, and the column starts again after it."""
    check_months(forcing.index)
    water = water.per_month(forcing.index)
    terms = surface_terms(forcing, water, parameters)
    satellite = forcing[SATELLITE].where(water.area_km2.notna())  # with the gaps of the satellite
    months = terms.assign(
        depth_m=water.depth_m,
        latitude=water.latitude,
        wind_2m_ms=forcing["wind_2m_ms"],
        net_shortwave_wm2=(1.0 - terms.albedo) * terms.shortwave_mj / MJ_PER_WM2,
        target_c=satellite["wst_target_c"],
        first_flux_wm2=first_flux(terms, satellite["wst_target_c"], parameters),
    )
    column = water_column(months, parameters)
    # the water radiates at the satellite temperature (Eq. 6), without one at that of its top layer (ours)
    surface_c = satellite["wst_c"].fillna(column["surface_temp_c"])
    result = radiation_and_evaporation(terms, surface_c, column.pop("heat_storage_mj"), parameters)
    return result.join(column)


# The water column from month to month -----------------------------------------------------------------------


def water_column(months: pd.DataFrame, parameters: Parameters) -> pd.DataFrame:
    """The heat storage change of every month in MJ m-2 d-1 and the temperatures in °C at its end, of the
    surface, the mean and the bottom; none (NaN) in a month without water.

    A month starts with the profile the month before ended with. The first months run twice to forget the
    temperature of the first start (months_twice). The heat storage change is that of the layers of the month,
    G = ρw cw Σ Δz (T − T0) / Δt (Eq. 2): the heat of the water that a change of the depth adds or removes
    does not count (ours)."""
    names = ["heat_storage_mj", "surface_temp_c", "mean_temp_c", "bottom_temp_c"]
    column, rows = pd.DataFrame(np.nan, months.index, names), list(months.itertuples())
    before = None  # the profile at the end of the month before; None: no water
    n_twice = months_twice(len(rows), parameters.ltem.spin_up_months)
    for index in [*range(n_twice), *range(len(rows))]:
        month = rows[index]
        if month.dry:
            before = None
            continue
        start = start_profile(before, month, parameters)
        flux_wm2 = np.nan if np.isnan(month.target_c) else satellite_flux(start, month, parameters)
        end_c = end_temperature(start, month, flux_wm2, parameters)
        thickness_m = np.diff(start.boundaries_m)
        storage_mj = np.sum(WATER_HEAT_CAPACITY * thickness_m * (end_c - start.temp_c)) / month.days
        column.iloc[index] = storage_mj, end_c[0], np.average(end_c, weights=thickness_m), end_c[-1]
        before = Profile(start.boundaries_m, end_c)
    return column


def start_profile(before: Profile | None, month: Month, parameters: Parameters) -> Profile:
    """The profile at the start of a month, on the layers of its depth (ours).

    It is the one at the end of the month before, by the depth below the surface: a shallower column loses its
    deepest water, a deeper one gains water of the bottom temperature. After a month without water, and in the
    first month, the column has one temperature, that of the satellite or, without one, that of the air."""
    boundaries_m = layer_boundaries(month.depth_m, parameters.ltem.layer_m)
    if before is None:
        start_c = month.air_temp_c if np.isnan(month.target_c) else month.target_c
        return Profile(boundaries_m, np.full(len(boundaries_m) - 1, start_c))
    old_centres_m = layer_centres(before.boundaries_m)
    return Profile(boundaries_m, np.interp(layer_centres(boundaries_m), old_centres_m, before.temp_c))


# The heat flux through the surface --------------------------------------------------------------------------


def satellite_flux(start: Profile, month: Month, parameters: Parameters) -> float:
    """Heat flux through the surface in W/m² with which the top layer ends the month at the temperature of the
    satellite (section 2.4.3, Eqs. 10, 14 and 15).

    The top layer is the warmer the larger the flux, so one flux fits. Brent's method finds it between a flux
    that is too small and one that is too large, on both sides of `first_flux_wm2` (ours: the paper steps
    towards the same flux at a fixed rate)."""

    def too_warm(flux_wm2: float) -> float:
        """Temperature of the top layer at the end of the month above the one sought, in °C."""
        sought_c = temperature_below_skin(month.target_c, flux_wm2, parameters)
        return end_temperature(start, month, flux_wm2, parameters)[0] - sought_c

    centre, half_width = month.first_flux_wm2, FIRST_BRACKET_WM2
    while too_warm(centre - half_width) > 0 or too_warm(centre + half_width) < 0:
        half_width *= 2.0
    return brentq(too_warm, centre - half_width, centre + half_width, xtol=FLUX_TOLERANCE_WM2)


def temperature_below_skin(skin_c: float, flux_wm2: float, parameters: Parameters) -> float:
    """Temperature in °C just below the skin that the satellite sees: Ts − Q δ / k, with the heat flux through
    the surface Q, the thickness of the skin δ and the heat conductivity of water k.

    Water that loses heat (Q < 0) is warmer than its skin (ours: Eq. 15 is printed with the other sign)."""
    return skin_c - flux_wm2 * parameters.ltem.skin_thickness_m / WATER_CONDUCTIVITY


def first_flux(terms: pd.DataFrame, target_c: pd.Series, parameters: Parameters) -> pd.Series:
    """The flux in W/m² around which satellite_flux searches: the energy balance of the surface at the
    satellite temperature, with the evaporation without heat storage (section 2.4.3, step 1)."""
    energy = radiation_and_evaporation(terms, target_c, 0.0, parameters)
    latent_mj = terms.latent_heat * energy.evap_no_storage_mm_day
    outgoing_mj = longwave(parameters.surface.water_emissivity, target_c)
    return surface_balance(terms, target_c, outgoing_mj, latent_mj)


def free_flux(temp_c: float, month: Month, parameters: Parameters) -> tuple[float, float]:
    """The heat flux through the surface of a month without a satellite temperature in W/m², and its
    derivative by the temperature of the top layer in W m-2 K-1: the energy balance of the surface at this
    temperature, with the latent heat f [es(T) − ea] (ours)."""
    outgoing_mj = longwave(parameters.surface.water_emissivity, temp_c)
    latent_mj = month.wind_function * (saturation_vapour_pressure(temp_c) - month.vapour_pressure_kpa)
    exchange = month.wind_function * (vapour_pressure_slope(temp_c) + month.gamma)
    derivative_mj = -4.0 * outgoing_mj / (temp_c + KELVIN) - exchange
    return surface_balance(month, temp_c, outgoing_mj, latent_mj), derivative_mj / MJ_PER_WM2


def surface_balance(terms: Month, temp_c: Values, outgoing_mj: Values, latent_mj: Values) -> Values:
    """Heat flux through the surface into the water in W/m², besides the shortwave radiation, of water at
    `temp_c`: the incoming less the outgoing longwave radiation, the latent heat and the sensible heat
    γ f (T − Ta) (Eqs. 10 and 14)."""
    sensible_mj = terms.gamma * terms.wind_function * (temp_c - terms.air_temp_c)
    return (terms.longwave_in_mj - outgoing_mj - latent_mj - sensible_mj) / MJ_PER_WM2


# The temperature profile ------------------------------------------------------------------------------------


def layer_boundaries(depth_m: float, layer_m: float) -> np.ndarray:
    """Depth of the layer boundaries in m, from 0 at the surface to the bed: whole layers, and the rest at the
    bed as the last one; a rest thinner than a quarter of a layer joins the layer above (ours)."""
    boundaries_m = np.arange(0.0, depth_m, layer_m)
    if len(boundaries_m) > 1 and depth_m - boundaries_m[-1] < MIN_LAST_LAYER * layer_m:
        boundaries_m = boundaries_m[:-1]
    return np.append(boundaries_m, depth_m)


def layer_centres(boundaries_m: np.ndarray) -> np.ndarray:
    """Depth of the centre of every layer in m."""
    return (boundaries_m[:-1] + boundaries_m[1:]) / 2.0


def end_temperature(start: Profile, month: Month, flux_wm2: float, parameters: Parameters) -> np.ndarray:
    """Temperature of every layer in °C at the end of a month, from the heat equation (Eq. 11):

        ρw cw ∂T/∂t = ρw cw ∂/∂z (K ∂T/∂z) + the shortwave radiation absorbed at the depth z

    The heat flux through the surface `flux_wm2` enters the top layer; where it is NaN, free_flux gives it
    from the temperature of this layer. No heat passes the bed. Solved backward in time, in steps of
    `inner_step_days` with the diffusivity K at the start of each (ours); after a step unstable layers
    mix."""
    thickness_m = np.diff(start.boundaries_m)
    spacing_m = np.diff(layer_centres(start.boundaries_m))
    n_steps = max(1, round(month.days / parameters.ltem.inner_step_days))
    step_s = month.days * SECONDS_PER_DAY / n_steps
    warming = month.net_shortwave_wm2 * absorbed_shares(start.boundaries_m, parameters) / HEAT_CAPACITY
    temp_c = start.temp_c
    for _ in range(n_steps):
        flux, slope = free_flux(temp_c[0], month, parameters) if np.isnan(flux_wm2) else (flux_wm2, 0.0)
        exchange = np.zeros(len(temp_c) + 1)  # m/s, over each boundary; none over the surface and the bed
        exchange[1:-1] = diffusivity(temp_c, start.boundaries_m, month, parameters) / spacing_m
        # one equation per layer, in the banded form of solve_banded: the new temperatures of the layer itself
        # (row 1) and of its two neighbours (rows 0 and 2)
        bands = np.zeros((3, len(temp_c)))
        bands[0, 1:] = bands[2, :-1] = -step_s * exchange[1:-1]
        bands[1] = thickness_m + step_s * (exchange[:-1] + exchange[1:])
        right = thickness_m * temp_c + step_s * warming
        # the flux follows the new temperature of the top layer by its derivative `slope`
        bands[1, 0] -= step_s * slope / HEAT_CAPACITY
        right[0] += step_s * (flux - slope * temp_c[0]) / HEAT_CAPACITY
        temp_c = mix_unstable(solve_banded((1, 1), bands, right), thickness_m)
    return temp_c


def absorbed_shares(boundaries_m: np.ndarray, parameters: Parameters) -> np.ndarray:
    """Share of the net shortwave radiation that every layer absorbs; the shares add up to 1.

    The share that reaches the depth z is (1 − s) exp(−η z) + s exp(−1.4 z), with the near infrared share s
    and the attenuation of the visible radiation η = 1.1925 h^−0.424 of the mean depth h (Eq. 9). What
    reaches the bed warms the last layer."""
    numbers = parameters.ltem
    visible_attenuation = numbers.visible_factor * np.diff(boundaries_m).sum() ** numbers.visible_exponent
    visible = (1.0 - numbers.infrared_share) * np.exp(-visible_attenuation * boundaries_m)
    passing = visible + numbers.infrared_share * np.exp(-numbers.infrared_attenuation * boundaries_m)
    absorbed = passing[:-1] - passing[1:]
    absorbed[-1] += passing[-1]
    return absorbed


def diffusivity(
    temp_c: np.ndarray, boundaries_m: np.ndarray, month: Month, parameters: Parameters
) -> np.ndarray:
    """Heat diffusivity K in m²/s at the boundaries between the layers: molecular, wind-driven and enhanced.

    The wind-driven part (Hostetler and Bartlein 1990), at the depth z, under the wind speed u at 2 m and at
    the latitude φ, with the von Karman constant κ:
        κ u* z exp(−k* z) / (1 + 37 Ri²)     u* = 0.0012 u     k* = 6.6 √|sin φ| u^−1.84
        Ri = [−1 + √(1 + 40 N² κ² z² exp(2 k* z) / u*²)] / 20
    The enhanced part is `enhanced_factor` 1.04e-8 N²^−0.43. N² = (g / ρ) ∂ρ/∂z is the stability of the water,
    the square of the Brunt-Väisälä frequency, in 1/s²."""
    depth_m = boundaries_m[1:-1]
    stability = GRAVITY / 1000.0 * np.diff(water_density(temp_c)) / np.diff(layer_centres(boundaries_m))
    wind = max(month.wind_2m_ms, MIN_MIXING_WIND_MS)
    friction_velocity = 0.0012 * wind
    decay = 6.6 * np.sqrt(abs(np.sin(np.radians(month.latitude)))) * wind**-1.84
    growth = np.exp(np.minimum(2.0 * decay * depth_m, 700.0))  # 700: the exponential stays finite
    argument = 1.0 + 40.0 * stability * (VON_KARMAN * depth_m) ** 2 * growth / friction_velocity**2
    richardson = (-1.0 + np.sqrt(np.clip(argument, 0.0, MAX_RICHARDSON_ARGUMENT))) / 20.0
    mixing = VON_KARMAN * friction_velocity * depth_m * np.exp(-decay * depth_m)
    wind_driven = mixing / (1.0 + 37.0 * richardson**2)
    stable = np.maximum(stability, parameters.ltem.min_stability)
    enhanced = parameters.ltem.enhanced_factor * 1.04e-8 * stable**-0.43
    return MOLECULAR_DIFFUSIVITY + wind_driven + enhanced


def water_density(temp_c: Values) -> Values:
    """Density of fresh water in kg/m³, the largest at 3.85 °C (Hostetler and Bartlein 1990)."""
    return 1000.0 * (1.0 - 1.9549e-5 * np.abs(temp_c - 3.85) ** 1.68)


def mix_unstable(temp_c: np.ndarray, thickness_m: np.ndarray) -> np.ndarray:
    """The profile after its unstable layers have mixed: from the surface down, a layer lighter than the water
    above it joins this water at their mean temperature, until no water lies above lighter water. The column
    keeps its heat, and the result is that of the repeated mixing of pairs of layers in the paper."""
    # layers that have mixed: their temperature times thickness, their thickness, their number
    blocks: list[tuple[float, float, int]] = []
    for layer_c, layer_m in zip(temp_c, thickness_m, strict=True):
        block = (layer_c * layer_m, layer_m, 1)
        while blocks:
            above = blocks[-1]
            if water_density(above[0] / above[1]) <= water_density(block[0] / block[1]):
                break
            block = (above[0] + block[0], above[1] + block[1], above[2] + block[2])
            blocks.pop()
        blocks.append(block)
    return np.concatenate([np.full(number, heat / thickness) for heat, thickness, number in blocks])
