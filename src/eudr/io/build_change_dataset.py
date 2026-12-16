"""Build a two-date change dataset over a large area.

"before" is always the 2020 dry season. "after" is the dry season of each year in --years.
Images come from Earth Engine; labels from JRC GFC2020 (forest) and PRODES (clearing).

    python -m eudr.io.build_change_dataset --dry-run                  # count tiles
    python -m eudr.io.build_change_dataset --limit 10 --years 2025    # small trial
    python -m eudr.io.build_change_dataset --years 2022 2023 2024 2025

Writes data/chips/<name>/{train,val,test}/<tile>_<year>.npz (x, y, crs, origin) and index.csv.
Downloads are cached under data/cache/gee_tiles/, so a stopped run continues where it was and a
changed label rule needs no new download.
"""

import argparse
import logging
import os
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path

import ee
import geopandas as gpd
import numpy as np
import pandas as pd
from affine import Affine
from pyproj import Transformer

from eudr.io.gee_dataset import (
    AOI,
    BEFORE,
    NODATA,
    RES,
    SIZE,
    composite,
    forest2020,
    lossyear,
    split_of,
)
from eudr.labels.change_mask import IGNORE, make_label
from eudr.preprocess.chips import normalise

TILE_M = SIZE * RES
# Areas never used for training (ROADMAP: F2, Sao Felix do Xingu).
TEST_AOIS = ((-52.2, -6.8, -52.0, -6.6),)
# PRODES 2021 straddles the 31 Dec 2020 cut-off, so the first usable "after" year is 2022.
YEARS = range(2022, 2026)
PROJECT_VARS = ("GEE_PROJECT_ID", "GEE_PROJECT_NAME", "GEE_PROJECT_NUMBER")

log = logging.getLogger(__name__)
Fetch = Callable[["Tile", str | int], np.ndarray]


@dataclass(frozen=True)
class Tile:
    """One square of a fixed UTM grid. (x0, y0) is its top-left corner in metres."""

    epsg: int
    x0: int
    y0: int
    lon: float
    lat: float
    bbox: tuple[float, float, float, float]

    @property
    def id(self) -> str:
        return f"{self.epsg}_{self.x0}_{self.y0}"

    @property
    def transform(self) -> Affine:
        return Affine(RES, 0, self.x0, 0, -RES, self.y0)


def grid_tiles(bbox: tuple[float, float, float, float]) -> list[Tile]:
    """Non-overlapping tiles whose centre lies inside bbox (west, south, east, north)."""
    west, south, east, north = bbox
    lon, lat = (west + east) / 2, (south + north) / 2
    epsg = (32600 if lat >= 0 else 32700) + int((lon + 180) // 6) + 1
    to_utm = Transformer.from_crs(4326, epsg, always_xy=True)
    to_ll = Transformer.from_crs(epsg, 4326, always_xy=True)
    xmin, ymin, xmax, ymax = to_utm.transform_bounds(*bbox)

    tiles = []
    for x0 in range(int(xmin // TILE_M) * TILE_M, int(xmax) + 1, TILE_M):
        for y0 in range(int(ymin // TILE_M) * TILE_M, int(ymax) + TILE_M + 1, TILE_M):
            clon, clat = to_ll.transform(x0 + TILE_M / 2, y0 - TILE_M / 2)
            if west <= clon <= east and south <= clat <= north:
                footprint = to_ll.transform_bounds(x0, y0 - TILE_M, x0 + TILE_M, y0)
                tiles.append(Tile(epsg, x0, y0, clon, clat, footprint))
    return tiles


def sample_tiles(tiles: list[Tile], limit: int, seed: int = 42) -> list[Tile]:
    """A reproducible random subset; a larger limit keeps all tiles of a smaller one."""
    order = np.random.default_rng(seed).permutation(len(tiles))[:limit]
    return [tiles[i] for i in order]


def split_for(tile: Tile) -> str:
    """Held-out areas are test; everything else is hashed by 0.25 degree block."""
    west, south, east, north = tile.bbox
    for w, s, e, n in TEST_AOIS:
        if west < e and east > w and south < n and north > s:
            return "test"
    return split_of(tile.lon, tile.lat)


def make_change_label(
    prodes: gpd.GeoDataFrame,
    forest: np.ndarray,
    loss: np.ndarray,
    nodata: np.ndarray,
    transform: Affine,
    year: int,
) -> np.ndarray:
    """0 = stable forest, 1 = cleared between the cut-off and `year`, 255 = ignore."""
    label = make_label(prodes, forest, forest.shape, transform, year)
    # Hansen saw a loss that PRODES does not map (fire, thinning, small patch): unsure.
    label[(label == 0) & (loss > 0) & (loss <= year - 2000)] = IGNORE
    label[nodata] = IGNORE
    return label


def ee_fetch(tile: Tile, layer: str | int) -> np.ndarray:
    """Download one layer of a tile: "ref" (forest, loss year), "before", or an "after" year."""
    if layer == "ref":
        image = forest2020().rename("forest").addBands(lossyear().rename("loss"))
    else:
        dates = BEFORE if layer == "before" else (f"{layer}-07-01", f"{layer}-10-01")
        image = composite(ee.Geometry.Rectangle(list(tile.bbox)), dates)
    return download(image, tile)


def download(image: ee.Image, tile: Tile) -> np.ndarray:
    """All bands of `image` on the tile's pixel grid: (band, SIZE, SIZE), NODATA where masked."""
    array = ee.data.computePixels(
        {
            "expression": image.toFloat().unmask(NODATA),
            "fileFormat": "NUMPY_NDARRAY",
            "grid": {
                "dimensions": {"width": SIZE, "height": SIZE},
                "crsCode": f"EPSG:{tile.epsg}",
                "affineTransform": {
                    "scaleX": RES,
                    "shearX": 0,
                    "translateX": tile.x0,
                    "shearY": 0,
                    "scaleY": -RES,
                    "translateY": tile.y0,
                },
            },
        }
    )
    return np.stack([array[name] for name in array.dtype.names]).astype("float32")


def _save(path: Path, **arrays) -> None:
    """Write through a temporary file, so a stopped run never leaves a half-written file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f"{path.stem}.tmp.npz")
    np.savez_compressed(temporary, **arrays)
    temporary.replace(path)


def _cached(tile: Tile, layer: str | int, cache: Path, fetch: Fetch) -> np.ndarray:
    path = cache / tile.id / f"{layer}.npz"
    if path.exists():
        with np.load(path) as stored:
            return stored["data"]
    data = fetch(tile, layer)
    _save(path, data=data)
    return data


def _model_input(image: np.ndarray) -> np.ndarray:
    """8 raw bands (S2 digital numbers, S1 dB) -> 0..1."""
    return normalise(image[:6] / 10000, image[6:8])


def build_tile(
    tile: Tile,
    years: list[int],
    prodes: gpd.GeoDataFrame,
    out: Path,
    cache: Path,
    min_valid: float = 0.3,
    fetch: Fetch = ee_fetch,
) -> list[dict]:
    """Write one sample per year for this tile and return a summary row for each."""
    forest, loss = _cached(tile, "ref", cache, fetch)
    forest = forest == 1
    if forest.mean() < min_valid:  # mostly farmland or water: do not download imagery
        return []

    near = prodes.cx[tile.x0 : tile.x0 + TILE_M, tile.y0 - TILE_M : tile.y0]
    before = _cached(tile, "before", cache, fetch)
    split = split_for(tile)
    rows = []
    for year in years:
        after = _cached(tile, year, cache, fetch)
        nodata = (before == NODATA).any(0) | (after == NODATA).any(0)
        y = make_change_label(near, forest, loss, nodata, tile.transform, year)
        valid = float((y != IGNORE).mean())
        if valid < min_valid:
            continue
        x = np.concatenate([_model_input(before), _model_input(after)]).astype("float32")
        x[:, nodata] = 0
        _save(
            out / split / f"{tile.id}_{year}.npz",
            x=x,
            y=y,
            crs=f"EPSG:{tile.epsg}",
            origin=(tile.x0, tile.y0),
        )
        rows.append(
            {
                "tile": tile.id,
                "year": year,
                "split": split,
                "lon": round(tile.lon, 5),
                "lat": round(tile.lat, 5),
                "valid": round(valid, 4),
                "cleared": round(float((y == 1).mean()), 4),
            }
        )
    return rows


def read_prodes(path: Path, bbox: tuple, epsg: int) -> gpd.GeoDataFrame:
    prodes = gpd.read_file(path, bbox=bbox, encoding="cp1252")
    if prodes.empty:
        raise SystemExit("no PRODES polygons here: is the area inside the Brazilian Amazon?")
    return prodes[["year", "geometry"]].to_crs(epsg)


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--bbox", nargs=4, type=float, default=AOI, metavar=("W", "S", "E", "N"))
    p.add_argument("--years", nargs="+", type=int, choices=YEARS, default=[2025])
    p.add_argument("--name", default="pilot", help="dataset folder under data/chips/")
    p.add_argument(
        "--prodes", type=Path, help="PRODES yearly shapefile (found in data/raw/ if unset)"
    )
    p.add_argument(
        "--project", default=next((os.environ[v] for v in PROJECT_VARS if os.environ.get(v)), None)
    )
    p.add_argument("--limit", type=int, help="build only this many random tiles")
    p.add_argument("--workers", type=int, default=8, help="parallel downloads (quota: 40)")
    p.add_argument("--dry-run", action="store_true", help="count tiles and stop")
    a = p.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(message)s")

    tiles = grid_tiles(tuple(a.bbox))
    if a.limit:
        tiles = sample_tiles(tiles, a.limit)
    log.info("%d tiles x %d years", len(tiles), len(a.years))
    if a.dry_run:
        return
    if not a.project:
        p.error(f"pass --project or set one of {', '.join(PROJECT_VARS)}")
    shapefile = a.prodes or next(
        Path("data/raw").glob("yearly_deforestation_biome_amazonia*/*.shp"), None
    )
    if shapefile is None:
        p.error("PRODES shapefile not found: pass --prodes")
    prodes = read_prodes(shapefile, tuple(a.bbox), tiles[0].epsg)
    ee.Initialize(project=a.project, opt_url="https://earthengine-highvolume.googleapis.com")

    out, cache = Path("data/chips") / a.name, Path("data/cache/gee_tiles")
    rows, failed = [], 0
    with ThreadPoolExecutor(max_workers=a.workers) as pool:
        jobs = {pool.submit(build_tile, t, a.years, prodes, out, cache): t for t in tiles}
        for done, job in enumerate(as_completed(jobs), 1):
            try:
                rows += job.result()
            except Exception as error:  # one bad tile must not stop a run of thousands
                failed += 1
                log.warning("tile %s failed: %s", jobs[job].id, error)
            if done % 25 == 0 or done == len(jobs):
                log.info("%d/%d tiles, %d samples, %d failed", done, len(jobs), len(rows), failed)

    if rows:
        out.mkdir(parents=True, exist_ok=True)
        table = pd.DataFrame(rows).sort_values(["split", "tile", "year"])
        table.to_csv(out / "index.csv", index=False)
        summary = table.groupby("split").agg(samples=("tile", "size"), cleared=("cleared", "mean"))
        log.info("%s\nwritten to %s", summary.to_string(), out)
    if failed:
        raise SystemExit(f"{failed} tiles failed; run the same command again to retry them")


if __name__ == "__main__":
    main()
