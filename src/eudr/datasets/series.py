"""Optical, radar and combined datasets.

One sample = one (tile, year), and the three classes agree on it:
    OpticalDataset     image (6, H, W)                     dry-season composite of the year
    SarSeriesDataset   image (12, 2, H, W) + dates         October of the year before .. September
    MultimodalDataset  both, for the samples that have both
All return the same cumulative PRODES mask (H, W): 0 not cleared so far, 1 cleared, 255 ignore.
"""

import json
from datetime import date
from pathlib import Path

import numpy as np
import rasterio
import torch
from torch.utils.data import Dataset

from eudr.io.manifest import read_manifest
from eudr.io.rasters import SAR_SCALE, read_float
from eudr.labels.change_mask import IGNORE

S2_MAX = 5000.0  # reflectance 0.5; brighter than almost all land, so 0..1 keeps the detail
DB_MIN, DB_RANGE = -30.0, 30.0
EPOCH = date(2019, 1, 1)  # day 0 of the `dates` tensor


def _days(iso: str) -> int:
    return (date.fromisoformat(iso[:10]) - EPOCH).days


class SeriesDataset(Dataset):
    """Shared part: which samples exist, and their mask. `layers` are the folders needed."""

    layers: tuple[str, ...] = ()

    def __init__(self, root, manifest, split: str, years=None, transform=None):
        self.root = Path(root)
        self.transform = transform
        table = read_manifest(manifest)
        table = table[table["split"] == split]
        self.region = dict(zip(table["tile"], table["region"], strict=True))
        needed = (*self.layers, "masks")
        self.samples = [
            (tile, int(path.stem.rsplit("_", 1)[1]))
            for tile in sorted(self.region)
            for path in sorted((self.root / "masks").glob(f"{tile}_*.tif"))
            if all((self.root / layer / path.name).exists() for layer in needed)
        ]
        if years is not None:
            self.samples = [s for s in self.samples if s[1] in set(years)]
        if not self.samples:
            raise FileNotFoundError(f"no {split} samples with {needed} in {self.root}")

    def __len__(self) -> int:
        return len(self.samples)

    def path(self, layer: str, index: int) -> Path:
        tile, year = self.samples[index]
        return self.root / layer / f"{tile}_{year}.tif"

    def load(self, index: int) -> dict:
        raise NotImplementedError

    def __getitem__(self, index: int) -> dict:
        tile, year = self.samples[index]
        with rasterio.open(self.path("masks", index)) as source:
            mask = torch.from_numpy(source.read(1).astype(np.int64))
        sample = {"mask": mask, "tile": tile, "year": year, "region": self.region[tile]}
        sample |= self.load(index)
        return self.transform(sample) if self.transform else sample


def read_optical(path: Path) -> dict:
    """image: 6 bands in 0..1, missing pixels 0. observed: where there is an image at all."""
    data = read_float(path)
    bands, n_clear = data[:-1], data[-1]
    observed = np.isfinite(bands).all(0)
    image = np.clip(np.nan_to_num(bands) / S2_MAX, 0, 1) * observed
    return {
        "image": torch.from_numpy(image.astype(np.float32)),
        "observed": torch.from_numpy(observed),
        "n_clear": torch.from_numpy(n_clear),
    }


def check_months(months: list[str]) -> None:
    """Twelve consecutive months, oldest first. Anything else would silently confuse a model."""
    numbers = [int(m[:4]) * 12 + int(m[5:7]) for m in months]
    if len(months) != 12 or any(b - a != 1 for a, b in zip(numbers, numbers[1:], strict=False)):
        raise ValueError(f"expected 12 consecutive months, got {months}")


def read_sar(path: Path) -> dict:
    """image: (12, VV/VH, H, W) in 0..1. observed: (12, H, W). dates: (12,) days since EPOCH.

    A month without an image keeps its place: its pixels are 0, `observed` is False and its date is
    the 15th. Dropping it instead would shift all later months.
    """
    data = read_float(path)
    with rasterio.open(path) as source:
        tags = source.tags()
    months, acquired = json.loads(tags["months"]), json.loads(tags["acquired"])
    check_months(months)

    series = data.reshape(len(months), 3, *data.shape[1:])  # (month, VV/VH/count, H, W)
    db, n_images = series[:, :2] / SAR_SCALE, series[:, 2]
    observed = np.isfinite(db).all(1)
    image = np.clip((np.nan_to_num(db) - DB_MIN) / DB_RANGE, 0, 1) * observed[:, None]
    dates = [
        np.mean([_days(t) for t in times]) if times else _days(f"{month}-15")
        for month, times in zip(months, acquired, strict=True)
    ]
    return {
        "image": torch.from_numpy(image.astype(np.float32)),
        "observed": torch.from_numpy(observed),
        "dates": torch.tensor(dates, dtype=torch.float32),
        "n_images": torch.from_numpy(n_images),
    }


class OpticalDataset(SeriesDataset):
    layers = ("s2",)

    def load(self, index: int) -> dict:
        return read_optical(self.path("s2", index))


class SarSeriesDataset(SeriesDataset):
    layers = ("s1",)

    def load(self, index: int) -> dict:
        return read_sar(self.path("s1", index))


class MultimodalDataset(SeriesDataset):
    """Keys get a prefix: optical_image, sar_image, sar_dates, ..."""

    layers = ("s2", "s1")

    def load(self, index: int) -> dict:
        paths = [self.path(layer, index) for layer in (*self.layers, "masks")]
        check_same_grid(paths)
        optical, sar = read_optical(paths[0]), read_sar(paths[1])
        return {f"optical_{k}": v for k, v in optical.items()} | {
            f"sar_{k}": v for k, v in sar.items()
        }


def check_same_grid(paths: list[Path]) -> None:
    """Pixel (r, c) must be the same ground in every file."""
    grids = []
    for path in paths:
        with rasterio.open(path) as source:
            grids.append((source.crs, source.transform, source.shape))
    if any(grid != grids[0] for grid in grids[1:]):
        raise ValueError(f"not on one grid: {[p.parent.name + '/' + p.name for p in paths]}")


def hide_unobserved(sample: dict) -> dict:
    """Transform for single-image models: do not train on pixels without any optical data."""
    mask = torch.where(sample["observed"], sample["mask"], IGNORE)
    return {**sample, "mask": mask}
