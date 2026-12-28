"""The Penman equation of open water, which LEM and LTEM share: the terms of the weather and the evaporation.

    E = [Δ (Rn − G) + γ f D] / [λ (Δ + γ)]     (Zhao and Gao 2019, Eq. 1)

with the net radiation Rn, the heat storage change of the water G, the vapour pressure deficit D and the wind
function f. The equations are those of lakeEvap, the code of the authors
(https://github.com/gzhaowater/lakeEvap, MIT), and of FAO-56 (Allen et al. 1998); an equation number alone is
one of Zhao and Gao (2019). Energy in MJ m-2 d-1, temperatures in °C, pressures in kPa. Every term has one
value per month, and none (NaN) in a month without water. Nothing here reads files.
"""

import numpy as np
import pandas as pd

from evaporation.models.inputs import Parameters, Water, months_with_water

KELVIN = 273.15  # 0 °C in K
SIGMA = 4.9e-9  # Stefan-Boltzmann constant, MJ m-2 K-4 d-1, as lakeEvap rounds it
SOLAR_CONSTANT = 4.92  # MJ m-2 h-1 (FAO-56, Eq. 21)
WATER_HEAT_CAPACITY = 4.2  # ρw cw, MJ m-3 K-1
MJ_PER_WM2 = 0.0864  # 1 W/m² over a day, in MJ m-2
# the limits of lakeEvap, within which the equations stay finite
MIN_WIND_MS = 0.01
MAX_FETCH_M = 10_000.0
MIN_DEFICIT_KPA = 1e-4

WEATHER = ["sw_down_wm2", "albedo", "air_temp_c", "vapour_pressure_kpa", "wind_2m_ms"]  # units: lem.lem
RATES = ["evap_mm_day", "evap_no_storage_mm_day", "evap_aerodynamic_mm_day"]

type Values = float | np.ndarray | pd.Series  # what a formula takes and gives: one value or many


# The terms of the weather -----------------------------------------------------------------------------------


def surface_terms(forcing: pd.DataFrame, water: Water, parameters: Parameters) -> pd.DataFrame:
    """The terms of every month that do not depend on the temperature of the water, one column each:

    dry                  the month has no water
    days                 Δt, the days of the month
    air_temp_c           Ta
    albedo               α
    shortwave_mj         K, downward shortwave radiation
    air_emissivity       εa
    longwave_in_mj       L = εa σ (Ta + 273.15)^4, downward longwave radiation (Eq. 4)
    vapour_pressure_kpa  ea
    deficit_kpa          D, vapour pressure deficit
    latent_heat          λ, latent heat of vaporisation, MJ kg-1 (FAO-56, Annex 3)
    gamma                γ, psychrometric constant, kPa °C-1 (FAO-56, Eqs. 7 and 8)
    slope                Δ, slope of the saturation vapour pressure curve at Ta, kPa °C-1
    wind_function        f, MJ m-2 d-1 kPa-1"""
    weather = months_with_water(forcing, WEATHER, water.area_km2)
    temp, shortwave = weather["air_temp_c"], weather["sw_down_wm2"] * MJ_PER_WM2
    deficit = vapour_pressure_deficit(temp, weather["vapour_pressure_kpa"])
    vapour_pressure = saturation_vapour_pressure(temp) - deficit
    emissivity = air_emissivity(vapour_pressure, temp, cloud_factor(shortwave, water))
    latent_heat = 2.501 - 2.361e-3 * temp
    pressure_kpa = 101.3 * ((KELVIN + temp - 0.0065 * water.elevation_m) / (KELVIN + temp)) ** 5.26
    return pd.DataFrame(
        {
            "dry": water.area_km2.isna(),
            "days": forcing.index.days_in_month,
            "air_temp_c": temp,
            "albedo": weather["albedo"],
            "shortwave_mj": shortwave,
            "air_emissivity": emissivity,
            "longwave_in_mj": longwave(emissivity, temp),
            "vapour_pressure_kpa": vapour_pressure,
            "deficit_kpa": deficit,
            "latent_heat": latent_heat,
            "gamma": 0.00163 * pressure_kpa / latent_heat,
            "slope": vapour_pressure_slope(temp),
            "wind_function": wind_function(weather["wind_2m_ms"], water.fetch_m, latent_heat, parameters),
        }
    )


def saturation_vapour_pressure(temp_c: Values) -> Values:
    """Saturation vapour pressure es in kPa at a temperature (FAO-56, Eq. 11)."""
    return 0.6108 * np.exp(17.27 * temp_c / (temp_c + 237.3))


def vapour_pressure_slope(temp_c: Values) -> Values:
    """Slope of the saturation vapour pressure curve in kPa °C-1 at a temperature (FAO-56, Eq. 13)."""
    return 4098.0 * saturation_vapour_pressure(temp_c) / (temp_c + 237.3) ** 2


def vapour_pressure_deficit(temp_c: Values, vapour_pressure_kpa: Values) -> np.ndarray:
    """Vapour pressure deficit in kPa, D = es − ea, at least 0.0001 kPa and at most 99 % of es (lakeEvap)."""
    saturation = saturation_vapour_pressure(temp_c)
    deficit = saturation - vapour_pressure_kpa
    deficit = np.where(deficit <= 0.0, MIN_DEFICIT_KPA, deficit)
    return np.where(deficit >= saturation, 0.99 * saturation, deficit)


def wind_function(
    wind_2m_ms: pd.Series, fetch_m: pd.Series, latent_heat: pd.Series, parameters: Parameters
) -> pd.Series:
    """Wind function f in MJ m-2 d-1 kPa-1, λ (2.33 + 1.65 u) F^-0.1, with the latent heat λ in MJ kg-1, the
    wind speed u at 2 m in m/s and the fetch F, at most 10 km, in m (McJannet et al. 2012; Eq. 2)."""
    surface = parameters.surface
    wind, fetch = np.maximum(wind_2m_ms, MIN_WIND_MS), np.minimum(fetch_m, MAX_FETCH_M)
    return (surface.wind_offset + surface.wind_slope * wind) * fetch**surface.fetch_exponent * latent_heat


def cloud_factor(shortwave_mj: pd.Series, water: Water) -> pd.Series:
    """Cloud factor c, from 0 (clear sky) to 1: the share of the clear-sky radiation that the clouds keep back
    (FAO-56, Eqs. 21 to 25 and 37), in the middle of the month; 0 where the sun does not rise or not set."""
    day = np.floor(30.4 * shortwave_mj.index.month.to_numpy() - 15.0)
    declination = 0.409 * np.sin(2.0 * np.pi * day / 365.0 - 1.39)
    distance = 1.0 + 0.033 * np.cos(2.0 * np.pi / 365.0 * day)
    latitude = np.radians(water.latitude)
    sunset_cosine = -np.tan(latitude) * np.tan(declination)
    sunset = np.arccos(np.clip(sunset_cosine, -1.0, 1.0))
    extraterrestrial = (24.0 / np.pi * SOLAR_CONSTANT * distance) * (
        sunset * np.sin(latitude) * np.sin(declination)
        + np.cos(latitude) * np.cos(declination) * np.sin(sunset)
    )
    clear_sky = (0.75 + 2e-5 * water.elevation_m) * extraterrestrial
    clearness = np.clip(shortwave_mj / clear_sky, 0.0, 1.0)
    return (1.0 - clearness).where(np.abs(sunset_cosine) < 1.0, 0.0)


def air_emissivity(vapour_pressure_kpa: pd.Series, temp_c: pd.Series, cloud: pd.Series) -> pd.Series:
    """Emissivity of the air under clouds (Satterlund 1979, Brutsaert 1984; in Zhao and Gao 2019):

    εa = 1.08 [1 − exp(−(10 ea)^(T / 2016))] (1 + 0.22 c^2.75)     T: the temperature in K"""
    clear = 1.08 * (1.0 - np.exp(-((vapour_pressure_kpa * 10.0) ** ((temp_c + KELVIN) / 2016.0))))
    return clear * (1.0 + 0.22 * cloud**2.75)


def longwave(emissivity: Values, temp_c: Values) -> Values:
    """Longwave radiation emitted at a temperature: ε σ (T + 273.15)^4."""
    return emissivity * SIGMA * (temp_c + KELVIN) ** 4


# The evaporation --------------------------------------------------------------------------------------------


def radiation_and_evaporation(
    terms: pd.DataFrame, surface_c: pd.Series, storage_mj: pd.Series, parameters: Parameters
) -> pd.DataFrame:
    """Evaporation of water that radiates at `surface_c` and stores the heat `storage_mj`, with its energy
    terms in W/m².

    The three rates in mm/day (RATES) are 0 in a month without water: the evaporation, the evaporation without
    heat storage, and the aerodynamic part, which wind and dry air give without any radiation."""
    longwave_out = longwave(parameters.surface.water_emissivity, surface_c)
    net_radiation = (1.0 - terms.albedo) * terms.shortwave_mj + terms.longwave_in_mj - longwave_out
    result = pd.DataFrame(
        {
            "evap_mm_day": penman(terms, net_radiation - storage_mj),
            "evap_no_storage_mm_day": penman(terms, net_radiation),
            "evap_aerodynamic_mm_day": penman(terms, 0.0),
            "net_radiation_wm2": net_radiation / MJ_PER_WM2,
            "heat_storage_wm2": storage_mj / MJ_PER_WM2,
            "longwave_in_wm2": terms.longwave_in_mj / MJ_PER_WM2,
            "longwave_out_wm2": longwave_out / MJ_PER_WM2,
        }
    )
    result.loc[terms.dry, RATES] = 0.0
    return result


def penman(terms: pd.DataFrame, energy_mj: float | pd.Series) -> pd.Series:
    """Penman equation in mm/day, never negative; `energy_mj` is the available energy Rn − G (Eq. 1)."""
    flux = terms.slope * energy_mj + terms.gamma * terms.wind_function * terms.deficit_kpa
    return np.maximum(flux / (terms.slope + terms.gamma) / terms.latent_heat, 0.0)
