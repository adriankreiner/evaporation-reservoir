"""The albedo of open water (Subin et al. 2012): 0.05 / (cos θz + 0.15) for the direct radiation, with the
solar zenith angle θz, and 0.10 for the diffuse radiation.

Both apply in every hour of the weather (era5.py). The albedo of a month is the radiation the water reflects
in it over the radiation that comes down. The position of the sun is that of FAO-56 (Allen et
al. 1998). Nothing here reads files.
"""

import numpy as np
import pandas as pd

# the mean of Eq. 4 of Subin et al. (2012) over cos θz, as they publish it
DIFFUSE_ALBEDO = 0.1
# the smallest cos θz of Eq. 4, as in the lake albedo of CLM (Community Land Model), for which they wrote it
# (SurfaceAlbedoMod.F90 of CTSM, subroutine SoilAlbedo)
MIN_COS_ZENITH = 0.001


def cos_zenith(times: pd.DatetimeIndex, longitude: float, latitude: float) -> np.ndarray:
    """Cosine of the solar zenith angle at times in UTC (Coordinated Universal Time) and a place in degrees,
    north and east positive, below 0 while the sun is below the horizon: sin φ sin δ + cos φ cos δ cos ω, with
    the latitude φ, the solar declination δ (FAO-56, Eq. 24) and the solar time angle ω, 0 at solar noon,
    π/12 [t + 0.06667 longitude + Sc − 12], of the hour t and the seasonal correction Sc (Eqs. 31 to 33)."""
    day, hour = times.day_of_year.to_numpy(), ((times - times.normalize()) / pd.Timedelta(hours=1)).to_numpy()
    b = 2.0 * np.pi * (day - 81.0) / 364.0
    seasonal = 0.1645 * np.sin(2.0 * b) - 0.1255 * np.cos(b) - 0.025 * np.sin(b)
    angle = (np.pi / 12.0 * (hour + 0.06667 * longitude + seasonal - 12.0) + np.pi) % (2.0 * np.pi) - np.pi
    declination = 0.409 * np.sin(2.0 * np.pi * day / 365.0 - 1.39)
    phi = np.radians(latitude)
    return np.sin(phi) * np.sin(declination) + np.cos(phi) * np.cos(declination) * np.cos(angle)


def reflected_shortwave(downward: np.ndarray, direct: np.ndarray, cos_zenith: np.ndarray) -> np.ndarray:
    """Shortwave radiation that the water reflects, in the unit of `downward`: the direct radiation at its
    albedo (Subin et al. 2012, Eq. 4), 0.331 with the sun at or below the horizon (MIN_COS_ZENITH), the
    diffuse rest at 0.10. The direct radiation is held between 0 and the downward radiation (ours: the packing
    of a reanalysis can leave a trace above it)."""
    direct = np.clip(direct, 0.0, downward)
    albedo_direct = 0.05 / (np.maximum(cos_zenith, MIN_COS_ZENITH) + 0.15)
    return albedo_direct * direct + DIFFUSE_ALBEDO * (downward - direct)
