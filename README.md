# evaporation-reservoir

This tool calculates the monthly evaporation of a reservoir from Earth Observation (EO) data. The input is the polygon
of the reservoir. The output is the evaporation of every month as a rate (mm/day) and as a volume (million m³).

![Overview of the tool with its input, its two modules and their output](overview.svg)

The tool has two modules, which run one after the other:

1. [Reservoir passport](src/reservoir_passport/README.md): water area, bathymetry, water level and active storage, from
   Sentinel-2 and ICESat-2. The bathymetry gives the depth for the second module.
2. [Evaporation](src/evaporation/README.md): three methods. All use the water area of the reservoir passport, and in
   addition:
   - RET × Kc, the benchmark: reference evapotranspiration (RET) from WaPOR and an open-water coefficient (Kc)
   - Lake Evaporation Model (LEM): depth, and weather from ERA5
   - Lake Temperature and Evaporation Model (LTEM): depth, weather from ERA5, and water surface temperature from
     thermal infrared (TIR) images of Landsat

| Method | Paper | Code and data |
|---|---|---|
| RET × Kc | [FAO-56](https://www.fao.org/4/x0490e/x0490e00.htm) for RET | [WaPOR v3](https://data.apps.fao.org/wapor/) of FAO |
| LEM | [Zhao and Gao 2019](https://doi.org/10.1016/j.rse.2019.03.015) | code [gzhaowater/lakeEvap](https://github.com/gzhaowater/lakeEvap) |
| LTEM | [Zhao et al. 2020](https://doi.org/10.1016/j.rse.2020.112104) | code not published, NASA product [MOD28C3](https://doi.org/10.5067/MODIS/MOD28C3.061) |

## Setup

You need Python 3.12 on macOS (15 or newer), Linux or Windows, a [Google Earth Engine](https://earthengine.google.com/)
account and a free [NASA Earthdata login](https://urs.earthdata.nasa.gov/users/new).

1. Clone this repository and go into its folder:

   ```bash
   git clone <address of this repository>
   cd evaporation-reservoir
   ```

2. Install the tool in an environment of its own:

   ```bash
   python3.12 -m venv .venv && source .venv/bin/activate
   pip install -e ".[dev]"
   ```

3. Log in to Google Earth Engine, once per computer. The command opens your browser:

   ```bash
   earthengine authenticate
   ```

4. Enter your logins. Copy the template, then open the new file `.env`:

   ```bash
   cp .env.example .env
   ```

   Write the id of your Google Earth Engine project after `GEE_PROJECT=`, and your NASA login after
   `EARTHDATA_USERNAME=` and `EARTHDATA_PASSWORD=`. The file stays on your computer and is never committed.

5. Check the installation. This prints the reservoir of the example and needs no login:

   ```bash
   reservoir-passport --list --config config/study_example.yaml
   ```

To get the exact package versions of `uv.lock`, use `uv sync --extra dev` in place of the `pip` line.

On Windows, use PowerShell. Two commands of this guide are different there:

| macOS and Linux | Windows |
|---|---|
| `python3.12 -m venv .venv && source .venv/bin/activate` | `py -3.12 -m venv .venv; .venv\Scripts\Activate.ps1` |
| `export RESERVOIR_STUDY=<file>` | `$env:RESERVOIR_STUDY = "<file>"` |

If PowerShell does not allow the script, first run
`Set-ExecutionPolicy -ExecutionPolicy RemoteSigned -Scope CurrentUser`.

## Run the example

The example is Al Massira in Morocco (id 1642). Two notebooks run it in Python, step by step, first the
[reservoir passport](notebook/reservoir_passport_example.ipynb) and then the
[evaporation](notebook/evaporation_example.ipynb). Open them in VS Code, or in JupyterLab after
`pip install jupyterlab`.

You can also run the example in a terminal, from the project folder:

```bash
export RESERVOIR_STUDY=config/study_example.yaml
reservoir-passport 1642
reservoir-evaporation 1642
```

The first line names the study file. Instead, you can add `--config <file>` to each command. The second line runs the
first module, the third line runs the second module with all three methods.

Each command first downloads the missing data. The first time this takes about an hour and a half for the reservoir
passport and a few minutes for the evaporation. For a small reservoir of 3 km² the reservoir passport takes about
15 minutes. With `--offline` a command uses only the data on disk.

The results are saved in `output/reservoir_passport/gdw1642/` and `output/evaporation/gdw1642/`, and
`output/combined/reservoir_monthly.csv` combines them for all reservoirs of your polygon file. The example gives about
59.6 (RET × Kc with Kc = 1.15), 54.1 (LEM) and 53.6 (LTEM) million m³ per year, the mean of 2018 to 2025.

## Run your own reservoirs

1. Copy [config/study_example.yaml](config/study_example.yaml). Under `reservoirs`, enter your polygon file (GeoPackage,
   shapefile or GeoJSON), a `label` of its own and the names of its columns. Only a column with an id in whole numbers
   is required. Leave out the others if your file does not have them.
2. Run `export RESERVOIR_STUDY=<your file>` and then `reservoir-passport --list`, which prints the reservoirs with their
   ids. Enter the ones you want under `ids`, and set the periods.
3. Run `reservoir-passport` and `reservoir-evaporation`. Without an id they take all reservoirs under `ids`.

LEM and LTEM need the depth of the reservoir. It comes from the reservoir passport if the reservoir is larger than 2 km²
and its bathymetry was accepted. Otherwise enter a mean depth yourself under `runs`, for example
`{model: lem, depth: 8}`.

All other settings have defaults for the
[reservoir passport](src/reservoir_passport/defaults_reservoir_passport.yaml) and the
[evaporation](src/evaporation/defaults_evaporation.yaml), which you can change in the study file.

## For developers

This section is only for those who edit the Python code of the tool. It has no tests, so check a change in two steps:

1. `ruff check . && ruff format --check .` looks for mistakes and for a uniform layout of the code, without running it.
2. `reservoir-passport 1642 --offline` and `reservoir-evaporation 1642 --offline` run the example again from the data on
   disk, in about a minute. They must print the same numbers as before your change, unless you meant to change a result.

## Licence

The code is under the [MIT licence](LICENSE). The sources and licences of the data are in
[data/README.md](data/README.md).
