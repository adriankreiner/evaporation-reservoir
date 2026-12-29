# Evaporation module

This module calculates the monthly evaporation of a reservoir as a rate (mm/day) and as a volume (million m³). There
are three methods, and all of them use the water area from the reservoir passport.

![Overview of the evaporation module with its input, models and output](evaporation_workflow.svg)

The coloured dots show which data each model uses. TIR stands for thermal infrared.

The code follows the figure: [forcing/](forcing/) and [water_body.py](water_body.py) prepare the input,
[models/](models/) has the three methods, and [outputs.py](outputs.py) writes the results.

## Methods

| Name | Method | Paper | Code and data |
|---|---|---|---|
| `ret` | RET × Kc, the benchmark: reference evapotranspiration (RET) times an open-water coefficient (Kc). The default of 1.15 is provisional, [set your own](#settings). | [FAO-56](https://www.fao.org/4/x0490e/x0490e00.htm) for RET | [WaPOR v3](https://data.apps.fao.org/wapor/) of FAO |
| `lem` | LEM (Lake Evaporation Model): Penman equation with the heat stored in one mixed water column | [Zhao and Gao 2019](https://doi.org/10.1016/j.rse.2019.03.015), [Zhao et al. 2022](https://doi.org/10.1038/s41467-022-31125-6) | code [gzhaowater/lakeEvap](https://github.com/gzhaowater/lakeEvap), global dataset [GLEV](https://doi.org/10.5281/zenodo.4646621) |
| `ltem` | LTEM (Lake Temperature and Evaporation Model): Penman equation with the heat stored in a layered water column, whose top layer is matched to the satellite temperature at the end of each month | [Zhao et al. 2020](https://doi.org/10.1016/j.rse.2020.112104) | code not published, NASA product [MOD28C3](https://doi.org/10.5067/MODIS/MOD28C3.061) |

The equations are in the code in [models/](models/), each with its source. LEM and LTEM share the wind function of
[McJannet et al. 2012](https://doi.org/10.1016/j.envsoft.2011.11.017). They differ from the papers in these points:

| | In the papers | In this module |
|---|---|---|
| Weather | TerraClimate; the LEM papers also use three other datasets, ERA5 among them | ERA5 |
| Water surface temperature | MODIS (Moderate Resolution Imaging Spectroradiometer), 1 km, mean of the month | Landsat, 100 m; the top layer of the water ends each month at the temperature of the last day |
| Mean depth | one value per lake (LEM), or from the bathymetry for each time step (LTEM) | from the reservoir passport for each month, or one value of your own |
| Fetch | outline of the lake and dominant wind direction | outline of the water and axis of the wind in each month |
| Albedo of the water | 0.10 (LEM), or a formula at one sun angle for all radiation (LTEM) | hour by hour, the formula of [Subin et al. 2012](https://doi.org/10.1029/2011MS000072) for direct and 0.10 for diffuse radiation |

Smaller choices, such as the time step of the temperature profile, are marked "ours" in the code.

## Input

Before the first run you need:

- the reservoir passport, created with `reservoir-passport 1642` ([guide](../reservoir_passport/README.md))
- a Google Earth Engine account for ERA5 and Landsat (WaPOR works without a login)
- a study file with the reservoirs, the period and the runs, such as
  [config/study_example.yaml](../../config/study_example.yaml)

LEM and LTEM also need the mean depth of the reservoir. It comes from the reservoir passport if the reservoir is larger
than 2 km² and its bathymetry was accepted. Otherwise set it yourself under `runs`, for example
`{model: lem, depth: 8}`. Such a run uses this depth at every reservoir.

For the air pressure both models also use the elevation of the water surface. If your polygon file has no column for it,
the tool takes it from the terrain model of the reservoir passport.

| Data | Used for | Resolution | Methods |
|---|---|---|---|
| Reservoir passport | water area, mean depth, fetch (length of open water along the wind) | 10 m, monthly | all methods (depth and fetch only LEM and LTEM) |
| [WaPOR v3](https://www.fao.org/in-action/remote-sensing-for-water-productivity/en), `L1-RET-M` | reference evapotranspiration | 0.3125° × 0.25°, monthly | RET × Kc |
| [ERA5](https://developers.google.com/earth-engine/datasets/catalog/ECMWF_ERA5_HOURLY) | shortwave radiation, albedo of the water, air temperature, vapour pressure, wind | 0.25°, hourly | LEM, LTEM |
| [Landsat 8 and 9](https://developers.google.com/earth-engine/datasets/catalog/LANDSAT_LC08_C02_T1_L2), `ST_B10` | water surface temperature from thermal infrared (TIR) | 100 m, every 8 to 16 days | LTEM |

## How to run

```bash
export RESERVOIR_STUDY=config/study_example.yaml
reservoir-evaporation 1642
```

The first line names the study file. Instead, you can add `--config <file>` to each command.

| Command | What it does |
|---|---|
| `reservoir-evaporation 1642` | downloads the missing data and runs the three methods |
| `reservoir-evaporation 1642 --run ltem` | runs only one method |
| `reservoir-evaporation 1642 --offline` | runs without any download |

The first run of the example takes a few minutes because of the downloads.

In Python, the function `calculate_evaporation` does the same as the command and returns the results as a table:

```python
from evaporation.run import calculate_evaporation

evaporation = calculate_evaporation(1642, "config/study_example.yaml")
```

The notebook [evaporation_example.ipynb](../../notebook/evaporation_example.ipynb) guides you through the three methods
with the example, and shows how to check the input and how to change the depth or the weather.

The reservoir passport must cover the `period` in the study file. Let its `time_series` end a few months later,
because the last months may have no usable scene. For RET × Kc the period must not start before 2018, the first year of
WaPOR v3. For LEM and LTEM it must end at least three months ago, because newer ERA5 values can still change. Landsat
scenes are used until June 2026. If the period ends later, move this date too, for example with
`landsat: {window: {end: 2026-09-30}}` under `evaporation`.

If there is a mistake in the study file, the command stops and tells you where it is. If one reservoir fails, the
others still run. The command prints the reason in one line and adds the full error to
`output/evaporation/errors.log`. Send this file when you report a problem.

## Output

The results of each run are saved in `output/evaporation/gdw1642/<run>/`:

| File | Content |
|---|---|
| `results.csv` | evaporation rate `evap_mm_day`, volume `evap_mcm` (million m³) and water area of each month. Rate and volume are 0 in a month without water. |
| `diagnostics.csv` | energy terms (W/m²) and water temperatures (°C) of each month, only for LEM and LTEM |
| `inputs.csv` | the monthly values that went into the model |
| `run.yaml` | settings, data and code version of the run. A run that fails keeps only this file, which names the reason. |

The columns are explained in the code, those of the evaporation in [outputs.py](outputs.py) and those of the water
body in [water_body.py](water_body.py).

The reservoir passports and the runs of all reservoirs of your polygon file are combined in
`output/combined/reservoir_monthly.csv`. The table `runs.csv` beside it lists every run with the depth it used, for
example `reservoir passport` or `30 m`.

## Settings

Each line under `runs` in the study file is one run:

| Line | Meaning | Name of the run |
|---|---|---|
| `{model: ltem}` | depth of each month from the reservoir passport (dynamic) | `ltem` |
| `{model: ltem, depth: 30}` | mean depth of 30 m in every month (static) | `ltem-depth-30m` |
| `{model: ltem, depth: data/my_depth.csv}` | mean depth of each month from your own table: columns `id`, `month` (such as `2018-01`) and `depth_m`, also for the 24 months before the period | `ltem-depth-my_depth` |
| `{model: lem, forcing: data/my_forcing.csv}` | [your own forcing table](#your-own-forcing-table) in place of the downloaded data | `lem-forcing-my_forcing` |

All other settings are in [defaults_evaporation.yaml](defaults_evaporation.yaml). To change one for your study, repeat
it under `evaporation` in the study file. For example, the open-water coefficient:

```yaml
evaporation:
  parameters:
    ret:
      kc: 1.10                                    # one number for all months
      # kc: [1.05, 1.05, 1.10, ...]               # or twelve, January to December, the same in every year
      # kc: {2018-01: 1.05, 2018-02: 1.05, ...}   # or one for each month of the period
```

The new value applies to every run that uses it. Run all reservoirs again, so that the new results replace the old ones.
A command with only some of the reservoirs stops, because one run has the same settings everywhere. To keep both results,
rename the line, for example from `{model: ret}` to `{model: ret, name: ret-kc-1.1}`.

### Your own forcing table

Copy `data/evaporation/gdw1642/forcing.csv` to a place outside `data/evaporation/`, change its values and name the copy
under `runs`, as in the table above. It has one row for each reservoir (`id`) and month (`month`). The column names
contain the units, which the tool does not check:

- RET × Kc reads `et0_mm_day`, the reference evapotranspiration.
- LEM and LTEM read `sw_down_wm2` (downward shortwave radiation), `albedo` (of the water, 0 to 1), `air_temp_c`,
  `vapour_pressure_kpa`, `wind_2m_ms` (wind speed at a height of 2 m) and `wind_axis_deg` (axis of the wind, in
  degrees clockwise from north).
- LTEM also reads the water surface temperature, as the mean of the month (`wst_c`) and on its last day
  (`wst_target_c`). Only these two columns can have blank months.

LEM and LTEM also need the 24 months before the period, so that the water starts with the heat of these months. If your
data start later, set `warm_up_months: 0` under `evaporation`.

## Use in Python

Each method is also a Python function, and all three take the same input:

```python
import pandas as pd

from evaporation.models.inputs import Water
from evaporation.models.lem import lem  # the same for ltem and ret
from evaporation.settings import default_parameters

forcing = pd.read_csv("data/evaporation/gdw1642/forcing.csv", index_col="month", parse_dates=True)
forcing = forcing.loc["2018":]  # RET starts in 2018
water = Water(latitude=32.5, elevation_m=274, area_km2=80, depth_m=10)  # or series with the index of forcing
result = lem(forcing, water, default_parameters())
result["evap_mm_day"]
```

How to add a method is written in [model_list.py](models/model_list.py), how to add a data source in
[table.py](forcing/table.py).

## Limitations

- The module contains no validation. The spread between the three methods is its only measure of uncertainty.
- LEM and LTEM do not include ice. They are not made for reservoirs that freeze.
- The ERA5 weather is an average over land cells of 0.25° at the mean height of the cell, and RET is the
  evapotranspiration of a grass surface.
- The Landsat temperature is used only under a clear sky and where the water is wider than 400 m. Between clear
  overpasses it is interpolated. With fewer than 24 of them, LTEM follows the energy balance of the water surface.
- The depth from the reservoir passport is uncertain if the reservoir was hardly drawn down in the observed years. A
  run with a fixed depth shows how much this matters.
