"""The same files seen through TorchGeo, which samples by coordinates instead of by file.

All tiles of one dataset must share a CRS: TorchGeo would otherwise resample the others, masks
included. Use `files_in_zone` to choose one UTM zone.
"""

from pathlib import Path

from torchgeo.datasets import RasterDataset

from eudr.datasets.series import DB_MIN, DB_RANGE, S2_MAX
from eudr.io.optical_series import BANDS, COUNT_BAND
from eudr.io.rasters import MISSING, SAR_SCALE

NAME = r"\d+_\d+_\d+_(?P<date>\d{4})\.tif$"


def scale_optical(sample: dict) -> dict:
    image = sample["image"]
    return {**sample, "image": (image / S2_MAX).clamp(0, 1) * (image != MISSING).all(0)}


def scale_sar(sample: dict) -> dict:
    """36 stored bands -> (12, 2, H, W), like SarSeriesDataset."""
    db = sample["image"].unflatten(0, (12, 3))[:, :2]
    image = ((db / SAR_SCALE - DB_MIN) / DB_RANGE).clamp(0, 1)
    return {**sample, "image": image * (db != MISSING).all(1, keepdim=True)}


class OpticalGeo(RasterDataset):
    filename_glob = "*.tif"
    filename_regex = NAME
    date_format = "%Y"
    all_bands = (*BANDS, COUNT_BAND)

    def __init__(self, paths, **kw):
        super().__init__(paths, bands=BANDS, transforms=scale_optical, **kw)


class SarGeo(RasterDataset):
    filename_glob = "*.tif"
    filename_regex = NAME
    date_format = "%Y"

    def __init__(self, paths, **kw):
        super().__init__(paths, transforms=scale_sar, **kw)


class MaskGeo(RasterDataset):
    filename_glob = "*.tif"
    filename_regex = NAME
    date_format = "%Y"
    is_image = False


def files_in_zone(root: str | Path, layer: str, tiles: list[str], epsg: int) -> list[str]:
    """Files of the given tiles that lie in one UTM zone. Passing tiles keeps the splits apart."""
    chosen = [t for t in tiles if t.startswith(f"{epsg}_")]
    return [str(f) for t in chosen for f in sorted((Path(root) / layer).glob(f"{t}_*.tif"))]
