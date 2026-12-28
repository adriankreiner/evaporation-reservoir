"""GeoTIFF files whose bands have names."""

from pathlib import Path

import numpy as np
import rasterio
from rasterio.transform import Affine

from common.files import written_whole


def write_geotiff(
    path: Path,
    bands: dict[str, np.ndarray],
    transform: Affine,
    crs: str,
    nodata: float | None = None,
    tags: dict[str, object] | None = None,
) -> None:
    """Compressed GeoTIFF of the `bands` by their name, all on one grid and of one type."""
    stack = np.stack(list(bands.values()))
    profile = {
        "driver": "GTiff",
        "dtype": stack.dtype.name,
        "count": stack.shape[0],
        "height": stack.shape[1],
        "width": stack.shape[2],
        "crs": crs,
        "transform": transform,
        "nodata": nodata,
        "compress": "deflate",
    }
    with written_whole(path) as part, rasterio.MemoryFile() as memory:
        with memory.open(**profile) as dataset:
            dataset.write(stack)
            for index, name in enumerate(bands, start=1):
                dataset.set_band_description(index, name)
            if tags:
                dataset.update_tags(**{key: str(value) for key, value in tags.items()})
        part.write_bytes(memory.read())  # GDAL itself closes a file on a full disk without an error


def read_band(path: Path, band: str) -> tuple[np.ndarray, dict]:
    """The band named `band` of a GeoTIFF, and the rasterio profile of the file."""
    with rasterio.open(path) as dataset:
        if band not in dataset.descriptions:
            raise ValueError(f"band {band!r} not in {path.name}; bands are {dataset.descriptions}")
        return dataset.read(dataset.descriptions.index(band) + 1), dataset.profile
