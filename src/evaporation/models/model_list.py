"""The models by their name in `runs` of the study file, with what each reads. A new model is a function in a
file of its own in this folder, with the same three inputs, one line here, and for its parameters a block of
its name in defaults_evaporation.yaml and inputs.py."""

from collections.abc import Callable
from typing import NamedTuple

import pandas as pd

from evaporation.models.inputs import Parameters, Water
from evaporation.models.lem import lem
from evaporation.models.ltem import SATELLITE, ltem
from evaporation.models.penman_equation import WEATHER
from evaporation.models.ret import REFERENCE, ret


class Model(NamedTuple):
    """A model and what it reads."""

    function: Callable[[pd.DataFrame, Water, Parameters], pd.DataFrame]
    forcing: list[str]  # the columns of the forcing table
    parameters: tuple[str, ...]  # the blocks of `parameters` in the defaults
    # it needs the depth of the water and a warm-up before the period, with `spin_up_months` in its parameters
    heat_storage: bool


MODELS = {
    "ret": Model(ret, REFERENCE, ("ret",), heat_storage=False),
    "lem": Model(lem, WEATHER, ("surface", "lem"), heat_storage=True),
    "ltem": Model(ltem, [*WEATHER, *SATELLITE], ("surface", "ltem"), heat_storage=True),
}
