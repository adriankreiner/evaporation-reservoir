"""The settings of the reservoir passport as classes: one class per block, one field per key.

The defaults of every study lie beside this file (defaults_reservoir_passport.yaml). The block
`reservoir_passport` of the study file sets the two periods and can repeat any key of the defaults but
`files` with another value; its block `per_reservoir` sets values for single reservoirs. A key that is
unknown, missing or written twice stops with its name (common.config).
"""

from dataclasses import dataclass
from datetime import date
from pathlib import Path

from common.config import Count, NotNegative, Period, Positive, Share, build, merged, study
from common.passport import DEFAULTS


@dataclass(frozen=True)
class Periods:
    """Block `periods`."""

    swop: Period  # of the SWOP map and the bathymetry
    time_series: Period

    @property
    def both(self) -> Period:
        """From the first to the last day of the two periods: the scenes that step 1 fetches."""
        return Period(min(self.swop.start, self.time_series.start), max(self.swop.end, self.time_series.end))


@dataclass(frozen=True)
class SwopSettings:
    """Block `swop`, step 1."""

    buffer_m: Count | None
    buffer_min_m: Count
    buffer_max_m: Count
    cloud_score_threshold: Share
    min_valid_fraction: Share


@dataclass(frozen=True)
class ReservoirAreaRules:
    """Block `bathymetry.reservoir_area`."""

    flood_margin_m: NotNegative
    fit_on_core: bool


@dataclass(frozen=True)
class ElevationWindow:
    """Block `bathymetry.elevation_window`."""

    min_elev: float | None
    max_elev: float | None
    exclude_dates: list[date]

    def __post_init__(self) -> None:
        if None not in (self.min_elev, self.max_elev) and self.min_elev >= self.max_elev:
            raise ValueError(f"min_elev {self.min_elev} is not below max_elev {self.max_elev}")


@dataclass(frozen=True)
class Acceptance:
    """Block `bathymetry.acceptance`: the rules a curve has to pass."""

    min_occ_range_covered: NotNegative
    min_data_pts: Count
    max_elev_range_m: Positive
    min_rsq: float
    max_rmse_norm: NotNegative
    min_fit_range_ratio: NotNegative
    max_delta_extreme: NotNegative
    min_fit_range_m: NotNegative
    min_rsq_all: float


@dataclass(frozen=True)
class BathymetrySettings:
    """Block `bathymetry`, step 3."""

    outside_swop: Share
    reservoir_area: ReservoirAreaRules
    elevation_window: ElevationWindow
    sill_min_drop_m: NotNegative
    acceptance: Acceptance


@dataclass(frozen=True)
class TimeSeriesSettings:
    """Block `time_series`, step 4."""

    min_shore_px: Count
    dh_std_sigma: NotNegative
    area_dip: NotNegative
    ring_water_max: NotNegative


@dataclass(frozen=True)
class Settings:
    """All settings of the reservoir passport, for one reservoir."""

    root: Path
    output: Path
    periods: Periods
    swop: SwopSettings
    bathymetry: BathymetrySettings
    time_series: TimeSeriesSettings


def load_settings(reservoir_id: int) -> Settings:
    """The settings of a reservoir: the defaults, in their place the values of the study in use, and in theirs
    what the study sets for this reservoir. A wrong value stops with its place."""
    defaults = {key: value for key, value in DEFAULTS.items() if key != "files"}
    config, where = merged(defaults, study().reservoir_passport), f"{study().path.name} > reservoir_passport"
    settings, own = build(Settings, config, where), study().per_reservoir.get(reservoir_id)
    if own is None:
        return settings
    config = merged(config, {"bathymetry": {"elevation_window": own.get("elevation_window")}})
    config = merged(config, {"bathymetry": own.get("bathymetry")})
    if "buffer_m" in own:
        config = merged(config, {"swop": {"buffer_m": own["buffer_m"]}})
    return build(Settings, config, f"{study().path.name} > per_reservoir > {reservoir_id}")
