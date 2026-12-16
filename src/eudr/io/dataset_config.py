"""Read configs/datasets/*.yaml into typed objects. Complete: nothing to implement here."""

from dataclasses import dataclass
from pathlib import Path

import yaml

from eudr.io.build_change_dataset import Tile, grid_tiles, sample_tiles

SPLITS = ("train", "val", "test")
BLOCKS = "blocks"  # the region is divided into train and val blocks (see eudr.io.manifest)


@dataclass(frozen=True)
class Region:
    name: str
    bbox: tuple[float, float, float, float]
    split: str

    def __post_init__(self):
        west, south, east, north = self.bbox
        if not (west < east and south < north):
            raise ValueError(f"{self.name}: bbox must be west, south, east, north")
        if (west + 180) // 6 != (east + 180 - 1e-9) // 6:
            raise ValueError(f"{self.name}: bbox crosses a UTM zone edge; split it in two regions")
        if self.split not in (*SPLITS, BLOCKS):
            raise ValueError(f"{self.name}: split must be one of {(*SPLITS, BLOCKS)}")


@dataclass(frozen=True)
class OpticalConfig:
    years: tuple[int, ...]
    season: tuple[str, str]
    max_scene_cloud: float
    min_clear: float


@dataclass(frozen=True)
class SarConfig:
    start: str
    end: str
    step_months: int
    orbit: str


@dataclass(frozen=True)
class PartitionConfig:
    block_tiles: int
    val_share: float
    buffer_m: float
    tiles: dict[str, int]
    enriched_share: float
    enriched_min: float


@dataclass(frozen=True)
class DatasetConfig:
    name: str
    regions: tuple[Region, ...]
    tiles_per_region: int | None  # v1 configs; newer ones use `partition`
    seed: int
    optical: OpticalConfig
    sar: SarConfig
    partition: PartitionConfig | None = None

    def tiles(self, region: Region) -> list[Tile]:
        """The random tiles of one region. Same config, same tiles."""
        if self.tiles_per_region is None:
            raise ValueError(f"{self.name} has no tiles_per_region: read its manifest instead")
        return sample_tiles(grid_tiles(region.bbox), self.tiles_per_region, self.seed)


def load_config(path: str | Path) -> DatasetConfig:
    raw = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    optical, sar = raw["optical"], raw["sar"]
    return DatasetConfig(
        name=raw["name"],
        regions=tuple(Region(r["name"], tuple(r["bbox"]), r["split"]) for r in raw["regions"]),
        tiles_per_region=raw.get("tiles_per_region"),
        seed=raw["seed"],
        optical=OpticalConfig(
            years=tuple(optical["years"]),
            season=tuple(optical["season"]),
            max_scene_cloud=optical["max_scene_cloud"],
            min_clear=optical["min_clear"],
        ),
        sar=SarConfig(**sar),
        partition=PartitionConfig(**raw["partition"]) if "partition" in raw else None,
    )
