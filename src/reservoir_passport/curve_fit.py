"""The curve elevation = f(SWOP) of a reservoir for step 3, and the DEM (digital elevation model) that it
gives.

1. The dry ground of each ICESat-2 date. Along a track the elevation falls from the rarely flooded rim to the
   water of the day, and is level over the water. Of each date this keeps the median elevation per 0.01 of
   SWOP over the ground, without outliers. A date whose elevation does not fall towards the often flooded
   pixels is left out; where it is level, it tells a lake level instead.
2. Three curves through the ground of all dates in bins of 0.05 of SWOP: a cubic, a logarithm and a spline.
   The more often a pixel is flooded, the lower it lies, so every curve falls. The best one is taken.
3. The numbers that describe the fit, and the rules it has to pass.

Calculation only: no file is read or written. The rules, their numbers and their order are those of Ragettli
and Kreiner (2025), functions.R and DEM_without_download_ATL08_and_ATL13_hOrtho.R; a docstring names the
function or the step in R that it replaces. A table of points or of bins has the columns `swop`, `ht_ortho`
(elevation in m above sea level) and `date`.
"""

from collections.abc import Callable
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from numpy.lib.stride_tricks import sliding_window_view
from scipy.interpolate import PchipInterpolator
from scipy.optimize import isotonic_regression, lsq_linear
from scipy.stats import theilslopes

from reservoir_passport.settings import Acceptance, BathymetrySettings

LEVEL_TOLERANCE_M = 0.1  # ground lies at least this far above the water; within twice this it is level
MAX_LEVEL_SPREAD_M = 1  # of the elevations of a date that rise instead of falling, to tell a lake level
CHANGE_PENALTY = 1.0  # least gain in likelihood of a change point (changepoint::cpt.meanvar, manual penalty)
WATER_DISTANCE = 0.1  # of SWOP beyond the change point from which on the bins are water
HAMPEL_WINDOW = 4  # bins on each side
MIN_SWOP_RANGE = 0.05  # of the ground of a date
OFTEN_FLOODED, MIN_SWOP_RANGE_OFTEN = 0.3, 0.1  # ground that is all flooded this often needs this range
MAX_SLOPE_NORM = -0.1  # a profile falls where its normalised slope, rounded to one decimal, is below this
DATE_COLUMNS = ["date", "products", "n_points", "outcome"]  # of the table of the dates
SWOP_STEP = 0.001
SWOP_GRID = np.round(np.arange(0, 1 + SWOP_STEP / 2, SWOP_STEP), 3)  # where a curve is evaluated
ACCEPTED = "DEM generated"  # the status of a fit that passes every rule
MIN_BINS = 6  # of a curve
# of the elevations in the bin of the lowest SWOP: rarely flooded ground is best shown by its high side
RIM_QUANTILE = 0.9
SILL_WINDOW = 0.2  # of SWOP over which the curve has to fall by `sill_min_drop_m`
MIN_SPLINE_COVERAGE = 0.45  # share of the SWOP range that a spline has to keep before its sill
HALF_BIN = 0.025  # of SWOP: how far the points reach beyond the middle of the outermost bins
Function = Callable[[np.ndarray], np.ndarray]  # the elevation in m above sea level of values of SWOP


@dataclass(frozen=True)
class Curve:
    """A curve with its agreement with the bins that it was fitted to."""

    name: str
    elevation: Function
    r2: float
    rmse_m: float
    agreement: float  # the mean of `r2` and of the agreement in the range of elevation, 1 at best

    def ends(self, first: float, last: float) -> tuple[float, float]:
        """Its lowest and its highest elevation over the bins from SWOP `first` to `last`."""
        elevation = self.elevation(SWOP_GRID)
        return float(elevation[SWOP_GRID <= last].min()), float(elevation[SWOP_GRID >= first].max())


@dataclass
class Fit:
    """The outcome of the fit; `curve` and `quality` where it came that far."""

    status: str
    # every ICESat-2 date and its outcome
    dates: pd.DataFrame = field(default_factory=lambda: pd.DataFrame(columns=DATE_COLUMNS))
    profiles: pd.DataFrame = field(default_factory=pd.DataFrame)  # the bins over ground of the dates
    levels: pd.DataFrame = field(default_factory=pd.DataFrame)  # the lake levels of the dates without ground
    curve: Curve | None = None
    quality: dict[str, object] = field(default_factory=dict)

    @property
    def accepted(self) -> bool:
        return self.status == ACCEPTED


def fit_reservoir(points: pd.DataFrame, settings: BathymetrySettings) -> Fit:
    """The curve of a reservoir from its ICESat-2 points (step3_bathymetry.fit_points), and whether it
    counts."""
    if points.empty:
        return Fit("No ICESat-2 point in the drawdown zone")
    profiles, levels, dates = date_profiles(points)
    fit = Fit("Too little data for reliable fit.", dates, profiles, levels)
    if len(profiles) < 3:
        return fit
    bins, fit.profiles = swop_bins(profiles, levels)
    if len(bins) < MIN_BINS:
        return fit
    fit.curve, simple = best_curves(bins)
    # that of the best curve, also where the sill leaves too little of it
    of_profiles = fit.curve.elevation(fit.profiles["swop"].to_numpy())
    r2_profiles = r_squared(of_profiles, fit.profiles["ht_ortho"].to_numpy())
    kept, sill = above_sill(fit.curve, bins, settings.sill_min_drop_m)
    if swop_range(kept) / (float(points["swop"].max()) - HALF_BIN) < MIN_SPLINE_COVERAGE:
        fit.curve = simple
        kept, sill = above_sill(simple, bins, settings.sill_min_drop_m)
    if len(kept) < MIN_BINS:
        fit.status = "Too little data with relevant slope."
        return fit
    fit.quality = describe(fit, kept, points, r2_profiles, sill)
    fit.status = verdict(fit.quality, settings.acceptance)
    return fit


def swop_range(bins: pd.DataFrame) -> float:
    """The range of SWOP that the bins cover; NaN without one."""
    return bins["swop"].max() - bins["swop"].min()


# The dry ground of each date --------------------------------------------------------------------------------


def date_profiles(points: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Every date of the points, those with heights of the ground (ATL08) first: the bins over ground, the
    lake levels, and a table with the products, the number of points and the outcome of each date."""
    with_ground = set(points.loc[points["product"] == "ATL08", "date"])
    kept, levels, dates = [], [], []
    for day in [*sorted(with_ground), *sorted(set(points["date"]) - with_ground)]:
        of_day = points[points["date"] == day].reset_index(drop=True)
        ground, level, outcome = profile_of_date(of_day)
        dates.append((day, "+".join(of_day["product"].unique()), len(of_day), outcome))
        if ground is not None:
            kept.append(ground)
        if level is not None:
            levels.append(level)
    columns = ["swop", "ht_ortho", "date"]
    return (
        pd.concat(kept, ignore_index=True) if kept else pd.DataFrame(columns=columns),
        pd.DataFrame(levels, columns=columns).reset_index(drop=True),
        pd.DataFrame(dates, columns=DATE_COLUMNS),
    )


def profile_of_date(points: pd.DataFrame) -> tuple[pd.DataFrame | None, pd.Series | None, str]:
    """The bins of a date over ground, or the lake level that it tells, or neither; and the reason."""
    bins = bin_medians(points)
    swop, elevation = bins["swop"], bins["ht_ortho"]
    if len(bins) < 3:
        return None, None, "fewer than 3 bins"
    if np.polyfit(swop, elevation, 1)[0] >= 0:
        if len(points) > 4 and elevation.max() - elevation.min() < MAX_LEVEL_SPREAD_M:
            return None, lake_level(bins), "level, tells the lake level"
        return None, None, "does not fall"
    ground = ground_part(bins)
    if ground.empty:
        return None, None, "no bin over ground"
    lowest, middle = ground["swop"].min(), swop.min() + (swop.max() - swop.min()) / 2
    water_only = not (points["product"] == "ATL08").any()  # the product of the water surface has to show more
    if lowest > swop.median() or (water_only and lowest > middle):
        return None, None, "ground on the often flooded side"
    ground = without_outliers(ground)
    swop_range = ground["swop"].max() - ground["swop"].min() if len(ground) else 0
    if swop_range <= MIN_SWOP_RANGE:
        return None, None, "SWOP range too small"
    if ground["swop"].min() > OFTEN_FLOODED and swop_range < MIN_SWOP_RANGE_OFTEN:
        return None, None, "SWOP range too small for ground that is often flooded"
    if ground["ht_ortho"].max() - ground["ht_ortho"].min() < 2 * LEVEL_TOLERANCE_M:
        return None, lake_level(ground), "level, tells the lake level"
    if len(ground) < 3:
        return None, None, "fewer than 3 bins over ground"
    if np.round(normalised_slope(ground), 1) >= MAX_SLOPE_NORM:
        return None, None, "slope too small"
    return ground, None, "kept"


def bin_medians(points: pd.DataFrame) -> pd.DataFrame:
    """The median SWOP and elevation of the points of a date per 0.01 of SWOP, from low to high SWOP."""
    medians = points[["swop", "ht_ortho"]].groupby(np.round(points["swop"], 2).to_numpy()).median()
    return medians.assign(date=points["date"].iloc[0]).reset_index(drop=True)


def lake_level(bins: pd.DataFrame) -> pd.Series:
    """The lake level that a level profile tells: the median elevation of its bins, at the SWOP of the
    first."""
    level = bins.iloc[0].copy()
    level["ht_ortho"] = bins["ht_ortho"].median()
    return level


def ground_part(bins: pd.DataFrame) -> pd.DataFrame:
    """The bins of a profile over ground: up to the change point, and above the water beyond it (R
    `water_edge`)."""
    swop, elevation = bins["swop"].to_numpy(float), bins["ht_ortho"].to_numpy(float)
    edge = change_point(elevation)
    if edge is None:
        return bins

    def water_max() -> float:
        return elevation[swop > swop[edge] + WATER_DISTANCE].max(initial=-np.inf)

    if np.isfinite(water_max()):  # move the edge on while its side still lies clearly above the water
        while edge < len(bins) - 1 and elevation[swop >= swop[edge]].max() - water_max() > LEVEL_TOLERANCE_M:
            edge += 1
    water, ground = bins[swop > swop[edge]], bins[swop <= swop[edge]]
    if len(water):
        above = ground["ht_ortho"] > water["ht_ortho"].median() + LEVEL_TOLERANCE_M
        return pd.concat([ground[above], bins.iloc[[edge]]])
    return ground[ground["ht_ortho"] > ground["ht_ortho"].iloc[-1] + LEVEL_TOLERANCE_M]


def change_point(elevation: np.ndarray) -> int | None:
    """The last bin before the one change in mean and variance (R `cpt.meanvar`, AMOC, Normal); None without a
    change that gains CHANGE_PENALTY in likelihood."""

    def cost(segment: np.ndarray) -> float:
        return len(segment) * np.log(max(segment.var(), 1e-10))  # the floor keeps a level segment finite

    if len(elevation) < 4:  # two bins on each side
        return None
    ends = range(2, len(elevation) - 1)
    costs = [cost(elevation[:end]) + cost(elevation[end:]) for end in ends]
    best = int(np.argmin(costs))
    return None if cost(elevation) - costs[best] < CHANGE_PENALTY else ends[best] - 1


def without_outliers(ground: pd.DataFrame) -> pd.DataFrame:
    """The bins of a date over ground, each once and without outliers in elevation."""
    ground = ground.drop_duplicates().reset_index(drop=True)
    if len(ground) > 10:
        ground = ground.drop(index=hampel_outliers(ground["ht_ortho"].to_numpy()))
    if len(ground) >= 5:
        ground = ground[~quantile_outliers(ground["ht_ortho"].to_numpy())]
    return ground.reset_index(drop=True)


def hampel_outliers(elevation: np.ndarray) -> np.ndarray:
    """The indices of the bins further from the median of their window than three scaled median absolute
    deviations (R `pracma::hampel`)."""
    windows = sliding_window_view(elevation, 2 * HAMPEL_WINDOW + 1)
    medians = np.median(windows, axis=1)
    deviations = 1.4826 * np.median(np.abs(windows - medians[:, None]), axis=1)
    middle = elevation[HAMPEL_WINDOW : len(elevation) - HAMPEL_WINDOW]
    return np.flatnonzero(np.abs(middle - medians) > 3.0 * deviations) + HAMPEL_WINDOW


def quantile_outliers(elevation: np.ndarray) -> np.ndarray:
    """True outside the 2.5 % and 97.5 % quantiles widened by 1.5 interquartile ranges (R
    `remove_outliers`)."""
    low, lower, upper, high = np.quantile(elevation, [0.025, 0.25, 0.75, 0.975])
    return (elevation < low - 1.5 * (upper - lower)) | (elevation > high + 1.5 * (upper - lower))


def normalised_slope(bins: pd.DataFrame) -> float:
    """The slope of the elevation over SWOP, divided by five times the SWOP range: a least-squares line up to
    five bins, else that of Theil and Sen (R `lmrob`)."""
    swop, elevation = bins["swop"].to_numpy(float), bins["ht_ortho"].to_numpy(float)
    slope = np.polyfit(swop, elevation, 1)[0] if len(swop) <= 5 else theilslopes(elevation, swop).slope
    return slope / (swop.max() - swop.min()) / 5


# The bins of all dates and the sill -------------------------------------------------------------------------


def bin_of(swop: pd.Series | float) -> np.ndarray:
    """The bin of 0.05 of SWOP by its middle."""
    return np.round(np.asarray(swop, float) * 2, 1) / 2


def swop_bins(profiles: pd.DataFrame, levels: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """The ground of all dates as one elevation per bin of SWOP, the two ends tied to the extremes of the data
    (R step 9); and the profiles with the lowest lake level, where it lies below them."""
    of_bin = bin_of(profiles["swop"])
    elevation = profiles["ht_ortho"].groupby(of_bin).median()
    first = elevation.index[0]
    elevation[first] = np.quantile(profiles.loc[of_bin == first, "ht_ortho"], RIM_QUANTILE)
    elevation = elevation.rename({1.0: 0.975, 0.0: 0.01})  # half bins at the ends
    if len(levels):
        lowest, rarest = levels.loc[levels["ht_ortho"].idxmin()], levels.loc[levels["swop"].idxmin()]
        if lowest["ht_ortho"] < elevation.min():
            elevation = elevation.drop(float(bin_of(lowest["swop"])), errors="ignore")
            elevation[lowest["swop"]] = lowest["ht_ortho"]
            profiles = pd.concat([profiles, lowest.to_frame().T], ignore_index=True)
        if rarest["swop"] < 0.05 and rarest["ht_ortho"] > elevation.max():
            elevation = elevation.drop(float(bin_of(rarest["swop"])), errors="ignore")
            elevation[rarest["swop"]] = rarest["ht_ortho"]
    swop, height = profiles["swop"].astype(float), profiles["ht_ortho"].astype(float)
    data_max, data_min = height[swop == swop.min()].max(), height[swop == swop.max()].min()
    lowest_elevation, highest_elevation = elevation.min(), elevation.max()
    first, last = elevation.index.min(), elevation.index.max()
    elevation[last] = lowest_elevation
    if data_max > elevation[first] != lowest_elevation:
        elevation = elevation.drop(first)
        elevation[swop.min()] = data_max
    if data_min < lowest_elevation != highest_elevation:
        elevation = elevation.drop(last)
        elevation[swop.max()] = data_min
    bins = elevation.sort_index().rename_axis("swop").rename("ht_ortho").reset_index()
    return bins.astype(float), profiles.assign(swop=swop, ht_ortho=height)


def above_sill(curve: Curve, bins: pd.DataFrame, min_drop_m: float) -> tuple[pd.DataFrame, float]:
    """The bins before the first level stretch of the curve (R step 11), and the least drop in elevation over
    SILL_WINDOW. Below a sill the water is cut off, and how often it is flooded no longer tells its depth."""
    window = round(SILL_WINDOW / SWOP_STEP)
    swop = SWOP_GRID[(SWOP_GRID >= bins["swop"].min()) & (SWOP_GRID <= bins["swop"].max() + 0.1)]
    if len(swop) <= window:
        return bins, 99.0
    elevation = curve.elevation(swop)
    drops = elevation[:-window] - elevation[window:]
    if drops.min() < min_drop_m:
        bins = bins[bins["swop"] < swop[:-window][drops < min_drop_m][0]]
    return bins.reset_index(drop=True), float(drops.min())


# The three curves -------------------------------------------------------------------------------------------


def best_curves(bins: pd.DataFrame) -> tuple[Curve, Curve]:
    """The curve that agrees best with the bins (R step 10), and the best one that is no spline."""
    swop, elevation = bins["swop"].to_numpy(float), bins["ht_ortho"].to_numpy(float)
    cubic = scored("monotone polynomial", falling_cubic(swop, elevation), swop, elevation)
    logarithm = scored("log", falling_logarithm(swop, elevation), swop, elevation)
    spline = scored("monotone spline", falling_spline(swop, elevation), swop, elevation)
    simple = max(cubic, logarithm, key=lambda curve: curve.agreement)
    return max(simple, spline, key=lambda curve: curve.agreement), simple


def scored(name: str, function: Function, swop: np.ndarray, observed: np.ndarray) -> Curve:
    """A curve with its agreement with the bins."""
    predicted, on_grid = function(swop), function(SWOP_GRID)
    r2, rmse = r_squared(predicted, observed), float(np.sqrt(np.mean((predicted - observed) ** 2)))
    span = on_grid[SWOP_GRID >= swop.min()].max() - on_grid[SWOP_GRID <= swop.max()].min()
    observed_span = observed.max() - observed.min()
    return Curve(name, function, r2, rmse, (r2 + (1 - abs(observed_span - span) / observed_span)) / 2)


def r_squared(predicted: np.ndarray, observed: np.ndarray) -> float:
    """The share of the variance of `observed` that `predicted` explains."""
    return float(1 - np.sum((predicted - observed) ** 2) / np.sum((observed - observed.mean()) ** 2))


def falling_cubic(swop: np.ndarray, elevation: np.ndarray) -> Function:
    """The least-squares cubic a0 + a1 x + a2 x² + a3 x³ that falls from SWOP 0 to 1 (R `fit_monpol`,
    limSolve::lsei). For that it is enough that a1, a1 + 2 a2 and a1 + 2 a2 + 3 a3 are not above 0.

    These three conditions are bounds on u1, u2, u3 >= 0 in this form of the cubic, so that a bounded
    least-squares solution is exact.
    """
    terms = [np.ones_like(swop), -swop + swop**2 / 2, -(swop**2) / 2 + swop**3 / 3, -(swop**3) / 3]
    bounds = [-np.inf, 0, 0, 0], np.inf
    a0, u1, u2, u3 = lsq_linear(np.column_stack(terms), elevation, bounds=bounds).x
    a1, a2, a3 = -u1, (u1 - u2) / 2, (u2 - u3) / 3
    return lambda x: a0 + a1 * x + a2 * x**2 + a3 * x**3


def falling_logarithm(swop: np.ndarray, elevation: np.ndarray) -> Function:
    """The least-squares line on the logarithm of SWOP."""
    slope, offset = np.polyfit(np.log(swop), elevation, 1)
    return lambda x: slope * np.log(np.maximum(x, 1e-9)) + offset


def falling_spline(swop: np.ndarray, elevation: np.ndarray) -> Function:
    """A shape-preserving spline through the bins, made falling where they rise (isotonic regression), and
    straight on beyond them (replaces R `scam(y ~ s(x, bs = "mpd"))`)."""
    x, y = swop, isotonic_regression(elevation, increasing=False).x
    spline = PchipInterpolator(x, y, extrapolate=False)
    slope_low, slope_high = (y[1] - y[0]) / (x[1] - x[0]), (y[-1] - y[-2]) / (x[-1] - x[-2])

    def predict(values: np.ndarray) -> np.ndarray:
        low, high = y[0] + slope_low * (values - x[0]), y[-1] + slope_high * (values - x[-1])
        return np.where(values < x[0], low, np.where(values > x[-1], high, spline(values)))

    return predict


# What a fit is worth ----------------------------------------------------------------------------------------


def describe(
    fit: Fit, bins: pd.DataFrame, points: pd.DataFrame, r2_profiles: float, sill: float
) -> dict[str, object]:
    """The numbers of a fit on the bins it was cut to (R steps 12 and 14)."""
    curve, first, last = fit.curve, float(bins["swop"].min()), float(bins["swop"].max())
    lowest, highest = curve.ends(first, last)
    data_low, data_high, curve_low, curve_high = compared_ranges(fit, bins, points)
    curve_range, beyond_first = curve_high - curve_low, curve.elevation(SWOP_GRID)[1:]
    swop, elevation = points["swop"], points["ht_ortho"]
    return {
        "fit_type": curve.name,
        "min_elev_data_all": round(float(elevation[swop <= last + HALF_BIN].min()), 2),
        "max_elev_data_all": round(float(elevation[swop >= first - HALF_BIN].max()), 2),
        "min_elev_data_filtered": round(data_low, 2),
        "max_elev_data_filtered": round(data_high, 2),
        "max_elev_perc_fit": round(highest, 2),
        "min_elev_perc_fit": round(lowest, 2),
        "min_occ": first,
        "max_occ": last,
        "occ_range_covered": round((last - first) / (swop.max() - HALF_BIN), 2),
        "data_pts": len(points),
        "elevation_intervals": len(bins),
        "rsq": round(curve.r2, 2),
        "rmse": round(curve.rmse_m / (highest - lowest), 2),  # a share of the range of elevation
        "rsq_all": round(r2_profiles, 2),
        "sill": round(sill, 2),
        "min_date": str(points["date"].min()),
        "max_date": str(points["date"].max()),
        "fit_data_elev_range": round(bins["ht_ortho"].max(), 2) - round(bins["ht_ortho"].min(), 2),
        "fit_range_ratio": curve_range / (data_high - data_low),
        "delta_min": abs((data_low - curve_low) / curve_range),
        "delta_max": abs((data_high - curve_high) / curve_range),
        "fit_grid_range": float(beyond_first.max() - beyond_first.min()),
    }


def compared_ranges(fit: Fit, bins: pd.DataFrame, points: pd.DataFrame) -> tuple[float, float, float, float]:
    """The lowest and the highest elevation of the data, and those of the curve to compare them with: its
    ends, or its value at the SWOP of an extreme that lies beyond the bins."""
    curve, profiles, levels = fit.curve, fit.profiles, fit.levels
    first, last = bins["swop"].min(), bins["swop"].max()
    curve_low, curve_high = curve.ends(first, last)
    elevation, every = profiles["ht_ortho"].to_numpy(), points["ht_ortho"].to_numpy()
    low = without_lone_extreme(elevation, bins["ht_ortho"].min(), curve_low, every)
    high = -without_lone_extreme(-elevation, -bins["ht_ortho"].max(), -curve_high, -every)
    data_low = np.nanmin([low.min(), levels.loc[levels["swop"] >= last, "ht_ortho"].min()])
    data_high = np.nanmax([high.max(), levels["ht_ortho"].max()])
    swop = profiles["swop"].to_numpy()
    swop_of_low, swop_of_high = swop[low.argmin()], swop[high.argmax()]
    if low.min() == data_low and swop_of_low > last:
        curve_low = float(curve.elevation(round(swop_of_low, 2)))
    if high.max() == data_high and swop_of_high < first:
        curve_high = float(curve.elevation(round(swop_of_high, 2)))
    return float(data_low), float(data_high), curve_low, curve_high


def without_lone_extreme(
    elevation: np.ndarray, lowest_bin: float, lowest_fitted: float, every: np.ndarray
) -> np.ndarray:
    """The elevations of the profiles with the lowest one replaced by the next, at most `lowest_bin`, where it
    is the only point (of `every`) that low and the next lies closer to the curve. For the highest one, give
    every elevation negated."""
    lowest, others = elevation.min(), elevation[elevation > elevation.min()]
    alone = round(lowest, 2) < round(lowest_bin, 2) and (every <= lowest).sum() <= 1
    if alone and len(others) and abs(others.min() - lowest_fitted) < abs(lowest - lowest_fitted):
        return np.where(elevation == lowest, min(others.min(), lowest_bin), elevation)
    return elevation


def verdict(quality: dict, limits: Acceptance) -> str:
    """ACCEPTED, or the first rule that the fit breaks (R step 15)."""
    covered, ratio = quality["occ_range_covered"], quality["fit_range_ratio"]
    span, r2, rmse = quality["fit_data_elev_range"], quality["rsq"], quality["rmse"]
    gap_low, gap_high = quality["delta_min"], quality["delta_max"]
    rules = {
        "The covered elevation range is not representative.": covered < limits.min_occ_range_covered,
        f"Less than {limits.min_data_pts} ICESat-2 data points.": quality["data_pts"] < limits.min_data_pts,
        f"Elevation difference unrealistic ({span:.1f} m).": span > limits.max_elev_range_m,
        f"r2 very low ({r2}).": r2 < limits.min_rsq,
        f"normalised rmse too high ({rmse}).": rmse > limits.max_rmse_norm,
        "Fitted elevation range does not reflect data.": ratio < limits.min_fit_range_ratio,
        "Fitted minimum elevation does not reflect data.": gap_low > limits.max_delta_extreme,
        "Fitted maximum elevation does not reflect data.": gap_high > limits.max_delta_extreme,
        "Elevation difference too small.": quality["fit_grid_range"] < limits.min_fit_range_m,
        "rsq of filtered points very low.": quality["rsq_all"] <= limits.min_rsq_all,
    }
    return next((reason for reason, broken in rules.items() if broken), ACCEPTED)


# The DEM ----------------------------------------------------------------------------------------------------


def dem_of(swop: np.ndarray, fit: Fit, outside_swop: float) -> dict[str, np.ndarray]:
    """The two bands of the DEM in m above sea level: `dem`, the curve wherever a pixel was ever water, and
    `dem_extended`, from the SWOP `outside_swop` on and with a straight line below the range of the curve, for
    the pixels that were nearly always water. NaN elsewhere."""
    dem = np.full(swop.shape, np.nan, dtype=np.float32)
    ever = swop > 0  # False where the SWOP is NaN
    dem[ever] = fit.curve.elevation(swop[ever].astype(float))
    low, high = fit.quality["min_elev_perc_fit"], fit.quality["max_elev_perc_fit"]
    first, last = fit.quality["min_occ"], fit.quality["max_occ"]
    slope = (high - low) / (last - first)
    extended = np.where(swop > last, low - (swop - last) * slope, dem)
    return {"dem": dem, "dem_extended": np.where(swop >= outside_swop, extended, np.nan).astype(np.float32)}
