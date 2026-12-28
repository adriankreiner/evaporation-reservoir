"""The monthly evaporation of reservoirs with RET × Kc, LEM and LTEM (README.md of this folder).

The command is reservoir-evaporation, from Python calculate_evaporation (run.py). Each model is also a
function of its own with three inputs:

    from evaporation.models.inputs import Water
    from evaporation.models.lem import lem
    from evaporation.settings import default_parameters

    result = lem(forcing, Water(latitude, elevation_m, area_km2, depth_m, fetch_m), default_parameters())
"""
