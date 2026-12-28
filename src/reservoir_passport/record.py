"""passport.yaml: what each step of a reservoir passport was run with, beside its results.

One entry per step, written when the step ends: the time (UTC), the code, the periods and the settings for
this reservoir. A step that runs alone replaces its own entry only, so that an entry always belongs to the
files that its step wrote last.
"""

from dataclasses import asdict
from functools import cache

from common.config import load_yaml
from common.files import utc_now, write_yaml
from common.passport import passport_file
from common.reservoirs import reservoir_keys
from common.versions import code_version

PACKAGES = ("reservoir_passport", "common")  # the code of a reservoir passport
STEPS = ("swop", "icesat2", "bathymetry", "time_series", "postprocessing", "icesat2_check")  # in their order


@cache
def passport_code() -> dict[str, object]:
    """The code of a reservoir passport, looked up once per command."""
    return code_version(PACKAGES)


def entries(reservoir_id: int) -> dict[str, dict]:
    """The entries of passport.yaml by their step; none for a reservoir passport without the file."""
    path = passport_file(reservoir_id, "metadata")
    return load_yaml(path)["steps"] if path.exists() else {}


def write_step(reservoir_id: int, step: str, settings: object | None = None, **facts: object) -> None:
    """Write the entry of `step` in place of its earlier one: when it ended, its code, the `facts` that the
    step names, and its `settings`, a dataclass of settings.py."""
    entry = {"written": utc_now(), "code": passport_code(), **facts}
    if settings is not None:
        entry["settings"] = asdict(settings)
    steps = entries(reservoir_id) | {step: entry}
    steps = {name: steps[name] for name in STEPS if name in steps}
    write_yaml(reservoir_keys(reservoir_id) | {"steps": steps}, passport_file(reservoir_id, "metadata"))
