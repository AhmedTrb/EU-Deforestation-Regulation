"""GeoTIFF files on the tile grid. One writer and one reader, so every layer is stored alike."""

from pathlib import Path

import numpy as np
import rasterio

from eudr.io.build_change_dataset import SIZE, Tile

MISSING = -32768  # int16 nodata, for pixels without any observation
SAR_SCALE = 100  # decibels are stored as whole hundredths


def write_tile(
    path: Path,
    data: np.ndarray,
    tile: Tile,
    bands: list[str],
    nodata: int | None = None,
    tags: dict[str, str] | None = None,
) -> None:
    """Write (band, SIZE, SIZE) integers. Goes through a temporary file: never half written."""
    if data.shape != (len(bands), SIZE, SIZE):
        raise ValueError(f"{path.name}: shape {data.shape} does not fit {len(bands)} bands")
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".partial")
    with rasterio.open(
        temporary,
        "w",
        driver="GTiff",
        count=len(bands),
        height=SIZE,
        width=SIZE,
        dtype=data.dtype,
        crs=f"EPSG:{tile.epsg}",
        transform=tile.transform,
        nodata=nodata,
        compress="deflate",
        predictor=2,
        interleave="band",
    ) as out:
        out.write(data)
        out.descriptions = tuple(bands)
        out.update_tags(**(tags or {}))
    temporary.replace(path)


def to_int16(data: np.ndarray) -> np.ndarray:
    """Rounded int16, with NaN stored as MISSING."""
    return np.where(np.isnan(data), MISSING, np.rint(data)).astype(np.int16)


def read_float(path: Path) -> np.ndarray:
    """All bands as float32, with MISSING turned back into NaN."""
    with rasterio.open(path) as source:
        data = source.read().astype(np.float32)
    data[data == MISSING] = np.nan
    return data
