"""The daily water surface temperature (WST) of a reservoir from its sparse Landsat observations
(forcing/landsat.py observations): a Kalman filter and a Rauch-Tung-Striebel smoother around a seasonal
curve (ours; block `landsat.fusion` of the settings).

The daily-mean skin temperature is T(t) = T_ref(t) + s(t): a seasonal curve plus an anomaly s that follows a
random walk with variance q per day. An observation reads T - T_ref = s + e, with e its error with the
standard deviation m sigma: the overpass of Landsat at about 10:30 local solar time is taken as the daily
mean. q and m are chosen from their grids (fuse); daily_series gives the series of a reservoir, or why it
has none. Nothing here reads the settings or a file.
"""

from typing import NamedTuple

import numpy as np
import pandas as pd

from common.config import Period
from evaporation.settings import FusionSettings

DAYS_PER_YEAR = 365.25
DAILY_COLUMNS = ["date", "wst_c"]


def harmonics(dates: pd.DatetimeIndex, n_harmonics: int) -> np.ndarray:
    """Design matrix of a mean and `n_harmonics` harmonics of the year."""
    angle = 2.0 * np.pi * dates.day_of_year.to_numpy() / DAYS_PER_YEAR
    columns = [np.ones(len(dates))]
    for k in range(1, n_harmonics + 1):
        columns += [np.cos(k * angle), np.sin(k * angle)]
    return np.column_stack(columns)


class Smoothed(NamedTuple):
    anomaly: np.ndarray  # per day
    used: np.ndarray  # per observation: false where the gate skipped it
    log_likelihood: float


def kalman_smoother(
    n_days: int, day: np.ndarray, y: np.ndarray, r: np.ndarray, q: float, fusion: FusionSettings
) -> Smoothed:
    """Random-walk anomaly over `n_days` days with the variance `q` per day (K²), observed on day `day[i]` as
    `y[i]` (K) with variance `r[i]`: the filter runs forward day by day from the anomaly 0 with the standard
    deviation prior_sd_c and skips an observation whose innovation exceeds `gate` standard deviations (it
    counts in the likelihood as if it lay on the gate); the smoother runs back."""
    means, variances, used = np.zeros(n_days), np.zeros(n_days), np.zeros(len(y), bool)
    order = np.argsort(day, kind="stable")
    mean, variance, position, log_likelihood = 0.0, fusion.prior_sd_c**2, 0, 0.0
    for today in range(n_days):
        if today > 0:
            variance += q
        while position < len(order) and day[order[position]] == today:
            i = order[position]
            innovation, innovation_variance = y[i] - mean, variance + r[i]
            squared = innovation**2 / innovation_variance
            log_likelihood -= 0.5 * (np.log(2.0 * np.pi * innovation_variance) + min(squared, fusion.gate**2))
            if squared <= fusion.gate**2:
                gain = variance / innovation_variance
                mean += gain * innovation
                variance *= 1.0 - gain
                used[i] = True
            position += 1
        means[today], variances[today] = mean, variance
    for today in range(n_days - 2, -1, -1):
        weight = variances[today] / (variances[today] + q)
        means[today] += weight * (means[today + 1] - means[today])
    return Smoothed(means, used, log_likelihood)


def fuse(
    observations: pd.DataFrame, days: pd.DatetimeIndex, fusion: FusionSettings
) -> tuple[pd.Series, pd.Series, dict[str, float]]:
    """The daily-mean water surface temperature over `days` from observations (`date`, `time_utc`, `wst_c`,
    `sigma_c`), each taken as the daily mean of its day; which of them it used; and its q, m and RMSE (root
    mean square error). The seasonal curve is a mean and reference_harmonics harmonics of the year, fitted to
    the observations by least squares weighted by 1 / sigma. For every q of q_grid, m is the multiplier with
    the largest likelihood of the innovations; q is then the one with the smallest RMSE of withheld
    observations: every folds-th one in the order of date and time (so that the order of the rows cannot
    change q) withheld once and predicted from the others, as the series fills the days between."""
    observations = observations.sort_values(["date", "time_utc"], kind="stable")
    dates = pd.DatetimeIndex(observations["date"])
    observed, sigma = observations["wst_c"].to_numpy(), observations["sigma_c"].to_numpy()
    day, design = days.get_indexer(dates), harmonics(dates, fusion.reference_harmonics)
    weights = 1.0 / sigma
    curve = np.linalg.lstsq(design * weights[:, None], observed * weights, rcond=None)[0]
    y = observed - design @ curve

    def run(q: float, multiplier: float, keep: np.ndarray) -> Smoothed:
        variance = (multiplier * sigma[keep]) ** 2
        return kalman_smoother(len(days), day[keep], y[keep], variance, q, fusion)

    every = np.ones(len(y), bool)
    folds = np.arange(len(y)) % fusion.folds

    def withheld_rmse(q: float, multiplier: float) -> float:
        errors = [
            run(q, multiplier, folds != fold).anomaly[day[folds == fold]] - y[folds == fold]
            for fold in range(fusion.folds)
        ]
        return float(np.sqrt(np.mean(np.concatenate(errors) ** 2)))

    multipliers = {
        q: max(fusion.multiplier_grid, key=lambda m, q=q: run(q, m, every).log_likelihood)
        for q in fusion.q_grid
    }
    scores = {q: withheld_rmse(q, multiplier) for q, multiplier in multipliers.items()}
    q = min(scores, key=scores.get)
    result = run(q, multipliers[q], every)
    wst = pd.Series(harmonics(days, fusion.reference_harmonics) @ curve + result.anomaly, days, name="wst_c")
    about = {"q_k2_per_day": q, "multiplier": multipliers[q], "cv_rmse_c": round(scores[q], 3)}
    return wst, pd.Series(result.used, observations.index), about


def daily_series(
    observations: pd.DataFrame, window: Period, fusion: FusionSettings
) -> tuple[pd.DataFrame, pd.Series, dict[str, object]]:
    """The daily series of one reservoir from its observations (forcing/landsat.py observations), as
    DAILY_COLUMNS (no row without a series); `used` for every observation (False outside the window,
    failing its gates, skipped by the gate of the filter, or without a series); and what describes the
    series: the number of observations, its span, q, m and the RMSE of the withheld observations.

    The series is fitted to the passing observations inside `window` (q, chosen from a grid, would move with
    each new scene) and spans the months of the first and the last used one: no value is extrapolated beyond
    them. With fewer than min_scenes of them there is no series, `reason` says why, and the profile of LTEM
    runs free (ours)."""
    inside = window.contains(observations["date"])
    passing = observations[observations["qc_pass"].to_numpy(bool) & inside.to_numpy()]
    used = pd.Series(False, index=observations.index)
    record = {"overpasses": len(observations), "passing": len(passing)}
    if len(passing) < fusion.min_scenes:
        reason = f"no series: {len(passing)} good observations of the {fusion.min_scenes} needed (min_scenes)"
        return pd.DataFrame(columns=DAILY_COLUMNS), used, record | {"reason": reason}
    wst, of_passing, about = fuse(passing, whole_months(passing["date"]), fusion)
    used.loc[of_passing.index] = of_passing
    days = whole_months(passing["date"][used])
    record |= {"used": int(used.sum()), "span": f"{days[0]:%Y-%m-%d} to {days[-1]:%Y-%m-%d}", **about}
    return wst.loc[days].rename_axis("date").reset_index(), used, record


def whole_months(dates: pd.Series) -> pd.DatetimeIndex:
    """Every day of the months from the first to the last of some dates."""
    first, last = dates.min().to_period("M"), dates.max().to_period("M")
    return pd.date_range(first.start_time, last.end_time.normalize(), freq="D")
