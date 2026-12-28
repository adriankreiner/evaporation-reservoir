"""The four figures of a reservoir passport: the scenes of step 1, the SWOP map, the curve of step 3 and the
time series."""

from pathlib import Path

import matplotlib.dates as mdates
import numpy as np
import pandas as pd
import rasterio
from matplotlib.axes import Axes
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.figure import Figure

from common.reservoirs import Reservoir
from reservoir_passport.curve_fit import SWOP_GRID, Fit

SURFACE, GRID = "#fcfcfb", "#e6e5e1"
TEXT, TEXT_SECONDARY = "#0b0b0b", "#52514e"
SERIES, SERIES_DARK = "#2a78d6", "#1c5cab"
SWOP_RAMP = ["#cde2fb", "#5598e7", "#256abf", "#0d366b"]  # from never to always water


# Style ------------------------------------------------------------------------------------------------------


def figure(width: float, height: float, n_panels: int = 1) -> tuple[Figure, np.ndarray]:
    """A figure in the style of the reservoir passport, of a size in inches, and the axes of its panels one
    below the other. Made without pyplot, it opens no window and needs no closing."""
    fig = Figure(figsize=(width, height), dpi=150, facecolor=SURFACE)
    axes = fig.subplots(n_panels, sharex=True, squeeze=False).ravel()
    for axis in axes:
        axis.set_facecolor(SURFACE)
        axis.tick_params(colors=TEXT_SECONDARY, labelcolor=TEXT_SECONDARY)
        for spine in axis.spines.values():
            spine.set_color(GRID)
    return fig, axes


def graph(axis: Axes, y_label: str, grid_axis: str = "y") -> None:
    """The axis of a graph: its label, a grid behind the data, and no line above and on the right."""
    axis.set_ylabel(y_label, color=TEXT)
    axis.grid(axis=grid_axis, color=GRID, linewidth=0.75)
    axis.set_axisbelow(True)
    axis.spines[["top", "right"]].set_visible(False)


def date_axis(axis: Axes) -> None:
    locator = mdates.AutoDateLocator()
    axis.xaxis.set_major_locator(locator)
    axis.xaxis.set_major_formatter(mdates.ConciseDateFormatter(locator))


def title(axis: Axes, text: str) -> None:
    axis.set_title(text, loc="left", color=TEXT, fontsize=11)


def save(fig: Figure, axis: Axes, path: Path, below: float = 0) -> None:
    """Write the figure, with the legend of `axis` at `below` its height under it."""
    if below:
        place = {"loc": "upper left", "bbox_to_anchor": (0, -below)}
        axis.legend(frameon=False, ncol=4, fontsize=9, labelcolor=TEXT, **place)
    fig.tight_layout()
    fig.savefig(path)


def dots(axis: Axes, dates: pd.Series, values: pd.Series, label: str, hollow: bool = False) -> None:
    """Scenes as dots: filled, or `hollow` for those that are left out."""
    style = {"color": SERIES, "markeredgecolor": SURFACE}
    if hollow:
        style = {"markerfacecolor": SURFACE, "markeredgecolor": TEXT_SECONDARY}
    axis.plot(dates, values, "o", markersize=4, markeredgewidth=0.8, label=label, **style)


# The figures ------------------------------------------------------------------------------------------------


def plot_scenes(reservoir: Reservoir, scenes: pd.DataFrame, path: Path) -> None:
    """All water of the processed area in every clear scene, with the area of the polygon."""
    fig, (axis,) = figure(12, 4.5)
    axis.axhline(
        reservoir.area_km2,
        color=TEXT_SECONDARY,
        linewidth=0.75,
        label=f"area of the polygon, {reservoir.area_km2:.1f} km²",
    )
    clear = scenes[scenes["qc_pass"]]
    dots(axis, pd.to_datetime(clear["date"]), clear["aoi_water_km2"], "clear scene")
    axis.set_ylim(0, max([reservoir.area_km2, *clear["aoi_water_km2"]]) * 1.1)
    title(axis, f"{reservoir.title}: all water of the processed area, other water bodies included")
    graph(axis, "Water area [km²]")
    date_axis(axis)
    save(fig, axis, path, below=0.1)


def plot_swop(reservoir: Reservoir, swop_file: Path, path: Path) -> None:
    """The SWOP map."""
    with rasterio.open(swop_file) as dataset:
        swop, bounds, crs = dataset.read(1), dataset.bounds, dataset.crs.to_string()
        period = dataset.tags()["period"].replace("/", " to ")
    height = 9 * swop.shape[0] / swop.shape[1]
    fig, (axis,) = figure(9, min(max(height, 4), 14))
    ramp = LinearSegmentedColormap.from_list("swop", SWOP_RAMP)
    extent = bounds.left, bounds.right, bounds.bottom, bounds.top
    image = axis.imshow(swop, cmap=ramp, vmin=0, vmax=1, extent=extent, interpolation="nearest")
    bar = fig.colorbar(image, cax=axis.inset_axes([1.02, 0, 0.025, 1]))
    bar.set_label("Share of the clear observations that were water", color=TEXT)
    bar.ax.tick_params(colors=TEXT_SECONDARY, labelcolor=TEXT_SECONDARY)
    title(axis, f"{reservoir.title}: surface water occurrence probability (SWOP), {period}")
    axis.set_xlabel(f"Easting [m], {crs}", color=TEXT)
    axis.set_ylabel("Northing [m]", color=TEXT)
    axis.ticklabel_format(style="plain", useOffset=False)
    save(fig, axis, path)


def plot_fit(reservoir: Reservoir, fit: Fit, points: pd.DataFrame, path: Path) -> None:
    """The ICESat-2 points, the bins and lake levels taken from them, the curve and the SWOP it was fitted
    over."""
    fig, (axis,) = figure(10, 5.5)
    axis.scatter(points["swop"], points["ht_ortho"], s=2, color=GRID, label="ICESat-2 points")
    hollow = {"facecolors": "none", "edgecolors": TEXT_SECONDARY, "linewidths": 0.7}
    bins, levels = fit.profiles, fit.levels
    if len(bins):
        axis.scatter(bins["swop"], bins["ht_ortho"], s=10, label="dry ground of a date", **hollow)
    if len(levels):
        axis.scatter(
            levels["swop"], levels["ht_ortho"], s=24, marker="s", label="lake level of a date", **hollow
        )
    if fit.curve:
        elevation = fit.curve.elevation(SWOP_GRID)
        axis.plot(SWOP_GRID, elevation, color=SERIES, linewidth=2, label="curve")
    outcome = "accepted" if fit.accepted else f"rejected, {fit.status.rstrip('.')}"
    if fit.quality:
        outcome += f", R² {fit.quality['rsq_all']:.2f}"
        for end in (fit.quality["min_occ"], fit.quality["max_occ"]):
            axis.axvline(end, color=TEXT_SECONDARY, linewidth=0.75)
    title(axis, f"{reservoir.title}: elevation of the bed, {outcome}")
    axis.set_xlabel("SWOP, share of the clear observations that were water", color=TEXT)
    graph(axis, "Elevation [m a.s.l.]", grid_axis="both")
    axis.set_xlim(0, 1)
    low, high = points["ht_ortho"].quantile([0.005, 0.995])
    axis.set_ylim(low - 2, high + 2)
    save(fig, axis, path, below=0.12)


def plot_series(reservoir: Reservoir, scenes: pd.DataFrame, monthly: pd.DataFrame, path: Path) -> None:
    """Water area, and with a DEM water level and active storage: every scene, and the median of every
    month."""
    panels = [("water_area_km2", "Water area [km²]", "qc_area")]
    if scenes["water_level_m"].notna().any():
        panels.append(("water_level_m", "Water level [m a.s.l.]", "qc_level"))
        panels.append(("active_storage_mcm", "Active storage [million m³]", "qc_level"))
    n_panels = len(panels)
    fig, axes = figure(12, 1 + 3 * n_panels, n_panels)
    dates, middles = pd.to_datetime(scenes["date"]), pd.to_datetime(monthly["month"] + "-15")
    for axis, (column, y_label, flag) in zip(axes, panels, strict=True):
        passed = scenes[flag]
        dots(axis, dates[passed], scenes[column][passed], "scene")
        dots(axis, dates[~passed], scenes[column][~passed], "scene that fails its quality flag", hollow=True)
        axis.plot(middles, monthly[column], color=SERIES_DARK, linewidth=2, label="monthly median")
        graph(axis, y_label)
    what = "water area, water level and active storage" if n_panels > 1 else "water area"
    title(axes[0], f"{reservoir.title}: {what}")
    date_axis(axes[-1])
    save(fig, axes[-1], path, below=0.15 if n_panels > 1 else 0.25)
