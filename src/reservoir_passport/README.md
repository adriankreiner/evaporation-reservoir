# Reservoir passport

This module maps the bathymetry of a reservoir from satellite data and follows its water area, water level and storage
over time. It needs the outline of the reservoir and no measurements on the ground.

![Overview of the reservoir passport with its input, steps and output](reservoir_passport_workflow.svg)

Blue arrows show data from Sentinel-2, orange arrows data from ICESat-2.

## Method

The deeper a pixel of the reservoir lies, the more often it is under water. Sentinel-2 shows how often that was, and
the laser altimeter ICESat-2 measures the elevation of the ground that is dry on the day of its pass. A curve through
both gives the elevation of every pixel. The method is that of
[Ragettli and Kreiner (2025)](https://doi.org/10.5281/zenodo.14979466)
([CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)), ported to Python and extended:

| Step | Name | What it does |
|---|---|---|
| 1 | `swop` | finds the water in every Sentinel-2 scene that is at least 95 % clear, with the modified normalised difference water index (MNDWI, [Xu 2006](https://doi.org/10.1080/01431160600589179)) and a threshold for each scene ([Donchyts et al. 2016](https://doi.org/10.3390/rs8050386)). Then it maps the surface water occurrence probability (SWOP), the share of the clear observations of a pixel that show water. |
| 2 | `icesat2` | downloads the ICESat-2 elevations of ground and water |
| 3 | `bathymetry` | selects the pixels of the reservoir and fits a falling curve, elevation = f(SWOP), to the ICESat-2 elevations. The curve turns the SWOP map into a digital elevation model (DEM) of the reservoir bed. |
| 4 | `time_series` | calculates the water area of each scene, the water level (median elevation of the DEM along the shoreline) and the active storage (volume of water between this level and the lowest point of the DEM) |
| 5 | `postprocessing` | turns them into daily, dekadal (10 days) and monthly values |
| 6 | `icesat2_check` | compares the water levels with ICESat-2 |

Each step has its own file, from [step1_swop.py](step1_swop.py) to [step6_icesat2_check.py](step6_icesat2_check.py).

## Input

Before the first run you need:

- a polygon file with the outline of the reservoir and an id number (GeoPackage, shapefile or GeoJSON)
- a Google Earth Engine account and a free NASA Earthdata login ([setup](../../README.md#setup))
- a study file with the reservoirs and the two periods, such as
  [config/study_example.yaml](../../config/study_example.yaml)

| Data | Used for | Resolution | Access |
|---|---|---|---|
| Sentinel-2 Level-1C and [Cloud Score+](https://doi.org/10.1109/CVPRW59228.2023.00206) | water area, SWOP | 10 m, about every 5 days | Google Earth Engine |
| ICESat-2 [ATL08](https://doi.org/10.5067/ATLAS/ATL08.007) and [ATL13](https://doi.org/10.5067/ATLAS/ATL13.007), version 007 | elevation of the ground and of the water | along its tracks, since October 2018 | NASA Earthdata |
| [Copernicus DEM](https://doi.org/10.5270/ESA-c5d3d65) GLO-30 | leaving out ground that is too high to be flooded | 30 m | public, no login |
| geoid of the Earth Gravitational Model 2008 ([EGM2008](https://doi.org/10.1029/2011JB008916)) | heights above sea level from the ICESat-2 heights | 2.5 arc-minutes | public, no login |

The study file has two periods. The period `swop` determines the bathymetry, because the SWOP map and the ICESat-2 data
come from it. Sediment changes the reservoir bed over the years, so choose this period as short as possible, but long
enough to include the highest and the lowest water level. The period `time_series` is that of the results. You can
extend it later without changing the bathymetry.

## How to run

```bash
export RESERVOIR_STUDY=config/study_example.yaml
reservoir-passport 1642
```

The first line names the study file. Instead, you can add `--config <file>` to each command.

| Command | What it does |
|---|---|
| `reservoir-passport --list` | shows the id, area and name of every reservoir in the polygon file |
| `reservoir-passport 1642` | downloads the missing data and runs all steps |
| `reservoir-passport 1642 --offline` | runs all steps without any download |
| `reservoir-passport 1642 --step swop` | runs only this step, not the ones after it |
| `reservoir-passport --status` | runs no step, only writes the table `passport_status.csv` again |

The first run of the example takes about an hour and a half, almost all of it for the downloads. They are kept in
`data/reservoir_passport/gdw1642/`, and later runs fetch only what is missing. If a run is interrupted, start it again:
it continues where it stopped. NASA publishes ICESat-2 data up to four months after a pass. If your period ended
recently, run the command again later to add the last passes.

In Python, the function `make_passport` does the same as the command and returns the monthly values as a table:

```python
from reservoir_passport.run import make_passport

passport = make_passport(1642, "config/study_example.yaml")
```

The notebook [reservoir_passport_example.ipynb](../../notebook/reservoir_passport_example.ipynb) guides you through the
six steps with the example and shows how to check the result of each.

If there is a mistake in the study file, the command stops and tells you where it is. If one reservoir fails, the
others still run. The command prints the reason in one line and adds the full error to
`output/reservoir_passport/errors.log`. Send this file when you report a problem.

## Output

The results are saved in `output/reservoir_passport/gdw1642/`. The id is part of the file names, for example
`dem_gdw1642.tif`.

| File | Content |
|---|---|
| `time_series_monthly.csv`, `time_series_dekadal.csv` | median water area `water_area_km2`, water level `water_level_m` (m above sea level) and active storage `active_storage_mcm` (million m³), with the number of scenes |
| `time_series_daily.csv` | the same for each day, interpolated between the scenes. `days_to_scene` (area) and `days_to_scene_level` (level and storage) are the distance to the nearest scene that counts. |
| `time_series_scenes.csv` | the same for each scene, with the quality flags `qc_area` and `qc_level`. `level_hyps` is the level at which the DEM has the water area of the scene, for comparison. |
| `dem.tif` | bathymetry (m above sea level). Level and storage use the band `dem_extended`, which leaves out ground with a SWOP below 5 %. |
| `hypsometry.csv` | area and volume of the DEM below each level |
| `swop.tif` | SWOP from 0 to 1 and the number of clear observations |
| `reservoir_area.tif`, `.gpkg` | the reservoir as pixels and as outline: `extent` is its largest water area, `core` the part that is flooded regularly |
| `dem_fit.csv`, `icesat2_metrics.csv` | quality of the bathymetry, and error of the water levels against ICESat-2 |
| `*.png` | figures of the scenes, the SWOP map, the curve and the time series |
| `passport.yaml` | settings, period and code version of each step |
| `../passport_status.csv` | one row for each reservoir: what its reservoir passport has and how good it is |

The daily, dekadal and monthly values leave out scenes that cannot be right:

- A scene fails `qc_area` if its water area drops below 10 % of the scene before and recovers within 60 days (dust,
  haze), or if more than 10 % of its water lies in a ring of 50 m around the reservoir (terrain shadow).
- A scene fails `qc_level`, which counts for level and storage, if its shoreline has fewer than 50 usable pixels or if
  the elevations along it scatter much more than usual.

## Settings

All settings are in [defaults_reservoir_passport.yaml](defaults_reservoir_passport.yaml). To change one for your study,
repeat it under `reservoir_passport` in the study file. Some can also be set for a single reservoir:

```yaml
reservoir_passport:
  time_series:
    min_shore_px: 30                                   # all reservoirs: a level needs 30 shoreline pixels
per_reservoir:
  1642:                                                # only this reservoir
    buffer_m: 800                                      # m around the polygon in which water is mapped
    elevation_window: {min_elev: 235, max_elev: 280}   # plausible elevations of the bed, m above sea level
    bathymetry: {acceptance: {min_rsq: 0.6}}           # any setting of step 3
```

A finished reservoir passport keeps its outline, its buffer and its `cloud_score_threshold`. To change one of them,
delete the folder `data/reservoir_passport/gdw1642/` and run the command again.

## Limitations

- Only the active storage is known. The DEM ends at the lowest water level of the period `swop`, and the water below it
  is not measured. A reservoir that was hardly drawn down shows little of its storage. The DEM also leaves out ground
  that was hardly ever under water, so at very high water the level and the storage come out too low.
- Some reservoirs get no bathymetry, because too few ICESat-2 tracks cross dry ground or the water level hardly moved.
  The column `bathymetry_reason` in `passport_status.csv` names the reason. These reservoirs still get their SWOP map
  and water area, and the columns for level and storage stay empty.
- Water levels can be wrong although the bathymetry was accepted, for example at steep banks or in terrain shadow. The
  column `level_rmse_m` is their error against ICESat-2. This is no independent validation, because the DEM is built
  from the same data. With few passes the number can also be far too high, because ICESat-2 may have measured dry
  ground where the check expects water.
- Cloudy months rest on few scenes (`n_scenes`, for level and storage `n_scenes_level`), and a daily value is measured
  only where its distance to the nearest scene is 0.
