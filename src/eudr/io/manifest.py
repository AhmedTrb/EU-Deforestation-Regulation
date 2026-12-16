"""Which tiles to use, and which split each one belongs to.

    tiles of a region -> 20 km blocks -> train / val -> buffer between them -> sample -> GeoJSON

The result is a small file, committed to git, that every download and every experiment reads. Two
models trained on the same manifest are therefore compared on exactly the same ground.

    python -m eudr.io.manifest --config configs/datasets/amazon_v2.yaml
"""

import argparse
import logging
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
from pyproj import Geod
from shapely import box
from shapely.ops import nearest_points

from eudr.io.build_change_dataset import TILE_M, Tile, grid_tiles, read_prodes
from eudr.io.dataset_config import BLOCKS, DatasetConfig, PartitionConfig, Region, load_config

RECENT = 2021  # first PRODES year counted as recent clearing when enriching the train set
DROPPED = "buffer"

log = logging.getLogger(__name__)


def find_prodes() -> Path:
    """The PRODES yearly shapefile under data/raw/."""
    found = next(Path("data/raw").glob("yearly_deforestation_biome_amazonia*/*.shp"), None)
    if found is None:
        raise FileNotFoundError("no data/raw/yearly_deforestation_biome_amazonia*/*.shp")
    return found


def tile_table(region: Region, block_tiles: int) -> gpd.GeoDataFrame:
    """Every tile of a region with its square footprint (UTM metres) and its block."""
    tiles = grid_tiles(region.bbox)
    size = block_tiles * TILE_M
    return gpd.GeoDataFrame(
        {
            "tile": [t.id for t in tiles],
            "region": region.name,
            "block": [f"{region.name}_{t.x0 // size}_{t.y0 // size}" for t in tiles],
            "epsg": [t.epsg for t in tiles],
            "x0": [t.x0 for t in tiles],
            "y0": [t.y0 for t in tiles],
        },
        geometry=[box(t.x0, t.y0 - TILE_M, t.x0 + TILE_M, t.y0) for t in tiles],
        crs=tiles[0].epsg,
    )


def split_blocks(tiles: gpd.GeoDataFrame, cfg: PartitionConfig, seed: int) -> pd.Series:
    """train / val by whole block; train tiles too close to a val tile become DROPPED."""
    blocks = np.random.default_rng(seed).permutation(np.unique(tiles["block"]))
    val_blocks = blocks[: max(1, round(cfg.val_share * len(blocks)))]
    is_val = tiles["block"].isin(val_blocks)
    too_close = tiles.distance(tiles[is_val].union_all()) < cfg.buffer_m
    split = np.select([is_val, too_close], ["val", DROPPED], default="train")
    return pd.Series(split, index=tiles.index)


def cleared_share(tiles: gpd.GeoDataFrame, prodes: gpd.GeoDataFrame) -> pd.Series:
    """Share of each tile that PRODES maps as cleared since RECENT."""
    recent = prodes[prodes["year"].astype(int) >= RECENT][["geometry"]]
    pieces = gpd.overlay(tiles[["tile", "geometry"]], recent, how="intersection")
    area = pieces.area.groupby(pieces["tile"]).sum()
    return tiles["tile"].map(area).fillna(0) / TILE_M**2


def sample_split(tiles: gpd.GeoDataFrame, split: str, cfg: PartitionConfig, seed: int):
    """Random tiles of one split, in random order; train is enriched with recent clearing."""
    pool = tiles[tiles["split"] == split].sample(frac=1, random_state=seed)
    count = cfg.tiles[split]
    if split != "train":
        return pool.head(count).assign(drawn="random")
    enriched = pool[pool["recent"] >= cfg.enriched_min].head(round(cfg.enriched_share * count))
    others = pool.drop(enriched.index).head(count - len(enriched))
    both = pd.concat([enriched.assign(drawn="enriched"), others.assign(drawn="random")])
    return both.sample(frac=1, random_state=seed)


def build_manifest(cfg: DatasetConfig, prodes_path: Path) -> gpd.GeoDataFrame:
    """One row per chosen tile. `rank` is the download order: rank < k is a valid small pilot."""
    if cfg.partition is None:
        raise ValueError(f"config {cfg.name} has no partition section")
    chosen = []
    for region in cfg.regions:
        tiles = tile_table(region, cfg.partition.block_tiles)
        tiles["split"] = (
            split_blocks(tiles, cfg.partition, cfg.seed) if region.split == BLOCKS else region.split
        )
        prodes = read_prodes(prodes_path, region.bbox, tiles.crs.to_epsg())
        tiles["recent"] = cleared_share(tiles, prodes).round(4)
        log.info("%s: %s", region.name, tiles["split"].value_counts().to_dict())
        for split in sorted(set(tiles["split"]) - {DROPPED}):
            part = sample_split(tiles, split, cfg.partition, cfg.seed)
            chosen.append(part.assign(rank=range(len(part))).to_crs(4326))
    return gpd.GeoDataFrame(pd.concat(chosen, ignore_index=True), crs=4326)


def min_gap_m(tiles: gpd.GeoDataFrame, a: str = "train", b: str = "val") -> float:
    """Smallest distance in metres between a tile of split `a` and one of split `b`."""
    gaps = []
    for epsg, zone in tiles.groupby("epsg"):
        zone = zone.to_crs(epsg)
        first, second = zone[zone["split"] == a], zone[zone["split"] == b]
        if len(first) and len(second):
            gaps.append(first.distance(second.union_all()).min())
    return min(gaps, default=float("inf"))


def block_outlines(tiles: gpd.GeoDataFrame, block_tiles: int) -> gpd.GeoDataFrame:
    """The square outline (EPSG:4326) of every block that contains a chosen tile, for maps."""
    size = block_tiles * TILE_M
    parts = []
    for epsg, zone in tiles.groupby("epsg"):
        blocks = zone.drop_duplicates("block")
        x, y = (blocks[c].to_numpy() // size * size for c in ("x0", "y0"))
        # y0 is the TOP of a tile, so the rows of a block reach one tile below y.
        squares = box(x, y - TILE_M, x + size, y + size - TILE_M)
        table = blocks[["block", "region", "split"]].reset_index(drop=True)
        parts.append(gpd.GeoDataFrame(table, geometry=squares, crs=epsg).to_crs(4326))
    return gpd.GeoDataFrame(pd.concat(parts, ignore_index=True), crs=4326)


def region_distances_km(tiles: gpd.GeoDataFrame) -> pd.DataFrame:
    """Shortest distance between the tiles of each pair of regions, on the ellipsoid."""
    geod = Geod(ellps="WGS84")
    areas = tiles.groupby("region")["geometry"].apply(lambda g: g.union_all())
    table = pd.DataFrame(0.0, index=areas.index, columns=areas.index)
    for a in areas.index:
        for b in areas.index:
            p, q = nearest_points(areas[a], areas[b])
            table.loc[a, b] = geod.inv(p.x, p.y, q.x, q.y)[2] / 1000
    return table


def manifest_path(config: str | Path) -> Path:
    config = Path(config)
    return config.with_name(f"{config.stem}_manifest.geojson")


def read_manifest(path: str | Path) -> gpd.GeoDataFrame:
    return gpd.read_file(path)


def to_tile(row) -> Tile:
    """A manifest row as the Tile used by the download functions."""
    geometry = row.geometry
    centre = geometry.centroid
    return Tile(int(row.epsg), int(row.x0), int(row.y0), centre.x, centre.y, geometry.bounds)


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--config", default="configs/datasets/amazon_v2.yaml")
    p.add_argument("--prodes", type=Path)
    a = p.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(message)s")

    manifest = build_manifest(load_config(a.config), a.prodes or find_prodes())
    out = manifest_path(a.config)
    manifest.to_file(out, driver="GeoJSON")
    summary = manifest.groupby(["region", "split"]).agg(
        tiles=("tile", "size"), blocks=("block", "nunique"), recent=("recent", "mean")
    )
    log.info("%s\nsmallest train-val gap: %.0f m", summary.to_string(), min_gap_m(manifest))
    log.info("written to %s", out)


if __name__ == "__main__":
    main()
