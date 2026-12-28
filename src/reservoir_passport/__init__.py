"""Module 1, the reservoir passport: water area, bathymetry, water level and active storage of a reservoir
from Sentinel-2 and ICESat-2. The command is reservoir-passport, from Python make_passport (run.py)."""

import warnings

# earthaccess looks for the progress bar of notebooks, which this module does not use
warnings.filterwarnings("ignore", "IProgress not found")
