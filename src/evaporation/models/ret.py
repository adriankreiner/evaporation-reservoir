"""RET × Kc, the benchmark: the monthly evaporation of a reservoir from the reference evapotranspiration.

    E = Kc RET     (FAO-56, Allen et al. 1998)

RET is the reference evapotranspiration of a short grass surface. The water itself enters only through the
open-water coefficient Kc and through the months without water. Kc is 1.15 in defaults_evaporation.yaml. It
can be another number or have monthly values (inputs.RetParameters).

    result = ret(forcing, water, parameters)
"""

import pandas as pd

from evaporation.models.inputs import Parameters, Water, months_with_water

REFERENCE = ["et0_mm_day"]  # the column of the forcing that the benchmark reads


def ret(forcing: pd.DataFrame, water: Water, parameters: Parameters) -> pd.DataFrame:
    """The evaporation of every month in mm/day (`evap_mm_day`).

    forcing: one row per month, indexed by the first day of the month:
        et0_mm_day  reference evapotranspiration, mm/day
    water: the area, static (one value) or dynamic (one per month); depth and fetch are not read
    parameters: the block `parameters` of defaults_evaporation.yaml

    A month without water (area 0) evaporates nothing."""
    area_km2 = water.monthly_area(forcing.index)
    et0_mm_day = months_with_water(forcing, REFERENCE, area_km2)["et0_mm_day"]
    kc = parameters.ret.monthly_kc(forcing.index)
    rate = (kc * et0_mm_day).mask(area_km2.isna(), 0.0)
    return pd.DataFrame({"evap_mm_day": rate})
