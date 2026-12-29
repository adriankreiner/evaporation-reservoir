"""The settings of the evaporation module as classes, and the runs that the study file asks for.

The defaults of every study lie beside this file (defaults_evaporation.yaml). The block `evaporation` of the
study file adds the period and the runs, and can repeat any key of the defaults but `files` with another
value. This file is the only reader of these settings. A key that is unknown, missing or written twice
stops with its name (common.config).
"""

import re
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from common.config import (
    Count,
    NotNegative,
    Period,
    Positive,
    Share,
    build,
    check_number,
    load_yaml,
    merged,
    study,
)
from common.files import resolve, shown
from common.reservoirs import reservoir_label
from evaporation.models.inputs import Parameters
from evaporation.models.ltem import SATELLITE
from evaporation.models.model_list import MODELS

DEFAULTS_PATH = Path(__file__).with_name("defaults_evaporation.yaml")
FILES: dict[str, str] = load_yaml(DEFAULTS_PATH)["files"]  # by their name, the same in every study
RUN_KEYS = {"model", "depth", "forcing", "name"}
RUN_NAME = re.compile(r"[A-Za-z][A-Za-z0-9_.-]*")  # a run id is the name of a folder


@dataclass(frozen=True)
class WaterSettings:
    """Block `water`."""

    min_area_km2: NotNegative
    min_depth_m: Positive


@dataclass(frozen=True)
class WaporSettings:
    """Block `wapor_ret`."""

    min_valid_fraction: Share


@dataclass(frozen=True)
class SceneSettings:
    """Block `landsat.scenes`: the statistics of a scene."""

    max_cloud_cover: float
    qa_pixel_bits: list[int]
    mndwi_threshold: float
    core_m: float
    region_buffer_m: float


@dataclass(frozen=True)
class ObservationSettings:
    """Block `landsat.observations`."""

    min_pixels: Count
    max_spread_c: Positive
    min_clear_share: Share
    min_emissivity: Share
    sigma_floor_c: NotNegative
    retrieval_sd_c: Positive  # the inverse uncertainty weights the fit


@dataclass(frozen=True)
class FusionSettings:
    """Block `landsat.fusion`."""

    reference_harmonics: Count
    q_grid: list[float]
    multiplier_grid: list[float]
    folds: Count
    gate: Positive
    prior_sd_c: Positive
    min_scenes: Count

    def __post_init__(self) -> None:
        # every fold withholds an observation; the seasonal curve has 1 + 2 x harmonics coefficients
        least = max(self.folds, 1 + 2 * self.reference_harmonics)
        if self.folds < 2 or self.min_scenes < least:
            raise ValueError(f"expected folds of 2 or more and min_scenes of {least} or more")


@dataclass(frozen=True)
class LandsatSettings:
    """Block `landsat`."""

    window: Period
    scenes: SceneSettings
    observations: ObservationSettings
    fusion: FusionSettings


@dataclass(frozen=True)
class Settings:
    """The whole config."""

    root: Path  # the inputs
    output: Path  # the results
    combined: Path  # the results of all reservoirs together
    period: Period  # the months a run reports
    warm_up_months: Count
    water: WaterSettings
    wapor_ret: WaporSettings
    landsat: LandsatSettings
    parameters: Parameters
    runs: list[dict[str, object]]

    @property
    def simulated_months(self) -> pd.DatetimeIndex:
        """The months of the period and of the warm-up before it."""
        return self.period.months(before=self.warm_up_months)


@dataclass(frozen=True)
class Run:
    """One line of `runs`: a model, its depth and its forcing."""

    run_id: str
    model: str
    depth: float | Path | None = None  # m, or a table of the user by month; None: the reservoir passport
    forcing: Path | None = None  # a table of the user in the form of forcing.csv; None: the downloads

    @property
    def depth_used(self) -> str | None:
        """The depth that the model reads, in words: reservoir passport, that of the line (30 m), or the table
        of the user. None where it reads no depth."""
        if isinstance(self.depth, Path):
            return shown(self.depth)
        if self.depth is not None:
            return f"{self.depth:g} m"
        return "reservoir passport" if MODELS[self.model].heat_storage else None


def run_of_line(line: object) -> Run:
    """The run of a line {model: ltem, depth: <m or file>, forcing: <file>, name: <id>}, of which only the
    model is needed. Without a name the id follows from the line: ltem-depth-30m, ltem-depth-my_depth,
    lem-forcing-station."""
    if not isinstance(line, dict) or str(line.get("model")) not in MODELS or set(line) - RUN_KEYS:
        raise ValueError(f"{line!r}: expected a model of {list(MODELS)} and keys of {sorted(RUN_KEYS)}")
    model, depth, forcing = line["model"], line.get("depth"), line.get("forcing")
    run_id = model
    if depth is not None:
        if not MODELS[model].heat_storage:
            raise ValueError(f"{line!r}: {model} reads no depth")
        if isinstance(depth, str):  # a table of the user
            depth = resolve(depth)
            run_id += f"-depth-{depth.stem}"
        else:
            check_number(depth, Positive, "depth")
            run_id += f"-depth-{depth:g}m"
    if forcing is not None:
        forcing = resolve(str(forcing))
        run_id += f"-forcing-{forcing.stem}"
    run_id = line.get("name", run_id)
    if not (isinstance(run_id, str) and RUN_NAME.fullmatch(run_id)):
        raise ValueError(
            f"{line!r}: the run id {run_id!r} cannot name a folder (letters, digits, '_', '-' and '.', the "
            "first a letter); `name` sets another one"
        )
    return Run(run_id, model, depth, forcing)


def all_runs(settings: Settings) -> dict[str, Run]:
    """Every run of the study file by its id, in the order of the lines."""
    if not settings.runs:
        raise ValueError("expected a list of lines {model: ...}, found none")
    runs = [run_of_line(line) for line in settings.runs]
    names = [run.run_id.casefold() for run in runs]  # Mac and Windows keep LTEM and ltem in one folder
    twice = [run.run_id for run in runs if names.count(run.run_id.casefold()) > 1]
    if twice:
        raise ValueError(f"{twice}: a run comes twice; give one line a name of its own (name: <name>)")
    return {run.run_id: run for run in runs}


def default_parameters() -> Parameters:
    """The parameters of the defaults, for a call from Python: lem(forcing, water, default_parameters())."""
    return build(Parameters, load_yaml(DEFAULTS_PATH)["parameters"], f"{DEFAULTS_PATH.name} > parameters")


def load_settings() -> Settings:
    """The settings of the study in use."""
    where = f"{study().path.name} > evaporation"
    defaults = load_yaml(DEFAULTS_PATH)
    del defaults["files"]
    settings = build(Settings, merged(defaults, study().evaporation), where)
    try:
        runs = all_runs(settings)
    except ValueError as error:
        raise ValueError(f"{where} > runs: {error}") from None
    try:
        settings.parameters.ret.monthly_kc(settings.period.months())
    except ValueError as error:
        raise ValueError(f"{where} > parameters > ret: {error}") from None
    if any(set(MODELS[run.model].forcing) & set(SATELLITE) for run in runs.values() if not run.forcing):
        check_window(settings, f"{where} > landsat > window")
    return settings


def check_window(settings: Settings, where: str) -> None:
    """Stop where the scenes of Landsat do not cover every month simulated."""
    window, months = settings.landsat.window, settings.simulated_months
    if window.start > months[0].date() or window.end < (months[-1] + pd.offsets.MonthEnd(0)).date():
        raise ValueError(
            f"{where}: {window.start} to {window.end} does not cover the months of the period and its "
            f"warm-up, {months[0]:%Y-%m} to {months[-1]:%Y-%m}"
        )


def data_file(settings: Settings, name: str, reservoir_id: int | None = None, **parts: object) -> Path:
    """A file by its name in FILES: data_file(settings, "results", 1642, run="ltem")."""
    if reservoir_id is not None:
        parts["reservoir"] = reservoir_label(reservoir_id)
    folders = {"root": settings.root, "output": settings.output, "combined": settings.combined}
    return Path(FILES[name].format(**folders, **parts))
