# Data

The two commands save their downloads and working files in this folder, and the results in `output/`. Only this file and
the polygon of the example are in git.

| Data | Source | Licence | Read by |
|---|---|---|---|
| Polygon of Al Massira (`al_massira.geojson`, in git) | Global Dam Watch v1.0, GDW_ID 1642 (Lehner et al. 2024, https://doi.org/10.1038/s41597-024-03752-9) | CC BY 4.0 | both modules |
| Sentinel-2 Level-1C and Cloud Score+ | Google Earth Engine, `COPERNICUS/S2_HARMONIZED`, `GOOGLE/CLOUD_SCORE_PLUS/V1/S2_HARMONIZED` | Copernicus Sentinel data, free and open | reservoir passport, step 1 |
| ICESat-2 ATL08 and ATL13, version 007 | NASA Earthdata (NSIDC) | free and open | reservoir passport, step 2 |
| Copernicus DEM GLO-30 | bucket `copernicus-dem-30m`, https://doi.org/10.5270/ESA-c5d3d65 | Copernicus DEM licence, notice below | reservoir passport, step 2; LEM and LTEM where no elevation is given |
| EGM2008 geoid, 2.5 arc-minutes | https://cdn.proj.org/us_nga_egm08_25.tif (Pavlis et al. 2012, https://doi.org/10.1029/2011JB008916) | public domain | reservoir passport, step 2 |
| ERA5 hourly weather, 0.25 degree | Google Earth Engine, `ECMWF/ERA5/HOURLY` (Hersbach et al. 2020, https://doi.org/10.1002/qj.3803; dataset https://doi.org/10.24381/cds.adbb2d47) | Copernicus licence | LEM, LTEM |
| Landsat 8 and 9 Collection 2 Level 2 | Google Earth Engine, `LANDSAT/LC08/C02/T1_L2`, `LANDSAT/LC09/C02/T1_L2` (https://doi.org/10.5066/P9OGBGM6) | USGS, free and open | LTEM |
| WaPOR v3 reference evapotranspiration `L1-RET-M`, 0.3125 × 0.25 degree | bucket `fao-gismgr-wapor-3-data`; cite "FAO WaPOR database" | CC BY 4.0 | RET × Kc |

The results of Al Massira in the notebooks are made from these data. They contain modified Copernicus Sentinel data 2016
to 2026 and modified Copernicus Climate Change Service information 2026.

Copernicus DEM, notice for adapted data: produced using Copernicus WorldDEM-30 © DLR e.V. 2010-2014 and © Airbus
Defence and Space GmbH 2014-2018 provided under COPERNICUS by the European Union and ESA; all rights reserved.
