"""Download the tiles of a manifest: Sentinel-2 per year, Sentinel-1 per month, and the labels.

    python -m eudr.io.build_series_dataset --per-group 4      # pilot: 4 tiles per region and split
    python -m eudr.io.build_series_dataset --layers s2 labels # everything, optical only

data/datasets/<name>/
    s2/<tile>_<year>.tif           6 bands (reflectance x 10000) + n_clear
    s1/<tile>_<year>.tif           VV, VH (dB x 100) and n_images for Oct year-1 .. Sep year
    masks/<tile>_<year>.tif        0 not cleared so far, 1 cleared so far, 255 ignore
    clear_year/<tile>.tif          first clearing year, 0 = never (the masks come from it)
    jrc2020/<tile>.tif             JRC GFC2020 forest, 1 = forest (baseline only, never a label)

Every file of a tile has the same CRS, origin, size and resolution. Files that exist are skipped, so
a stopped run continues where it was.
"""

import argparse
import json
import logging
import os
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import UTC, datetime
from pathlib import Path

import ee
import geopandas as gpd
import numpy as np

from eudr.io import optical_series as optical
from eudr.io import sar_series as sar
from eudr.io.build_change_dataset import NODATA, PROJECT_VARS, Tile, download, read_prodes
from eudr.io.dataset_config import DatasetConfig, SarConfig, load_config
from eudr.io.gee_dataset import forest2020
from eudr.io.manifest import find_prodes, manifest_path, read_manifest, to_tile
from eudr.io.rasters import MISSING, SAR_SCALE, to_int16, write_tile
from eudr.io.series import Window, ee_fetcher
from eudr.labels.cumulative import clear_year, cumulative_mask, read_old_clearing

LAYERS = ("labels", "jrc2020", "s2", "s1")
SAR_BANDS = (*sar.POLARISATIONS, sar.COUNT_BAND)

log = logging.getLogger(__name__)


def year_windows(year: int) -> list[Window]:
    """The 12 months before the end of the optical season: October of the year before to September.

    Not the official PRODES year (August to July): PRODES images are sometimes from late August or
    September, and a clearing mapped there would be missing from a series that stops in July.
    """
    return sar.time_windows(f"{year - 1}-10-01", f"{year}-10-01", 1)


def sar_year_image(region: ee.Geometry, windows: list[Window], cfg: SarConfig) -> ee.Image:
    """The monthly composites of one year as one image, so a year is a single download."""
    months = [
        sar.sar_composite(region, start, end, cfg).rename([f"{b}_{start[:7]}" for b in SAR_BANDS])
        for start, end in windows
    ]
    return ee.Image.cat(months)


def sar_dates(region: ee.Geometry, windows: list[Window], cfg: SarConfig) -> list[list[str]]:
    """Acquisition times (UTC) behind each monthly composite; an empty list for an empty month."""
    images = sar.sar_collection(region, windows[0][0], windows[-1][1], cfg)
    stamps = sorted(images.aggregate_array("system:time_start").getInfo())
    times = [datetime.fromtimestamp(s / 1000, UTC).strftime("%Y-%m-%dT%H:%M:%S") for s in stamps]
    return [[t for t in times if start <= t[:10] < end] for start, end in windows]


def save_labels(root: Path, tile: Tile, years, prodes: gpd.GeoDataFrame, raster: Path) -> None:
    first = clear_year(tile, prodes, read_old_clearing(raster, tile))
    write_tile(root / "clear_year" / f"{tile.id}.tif", first[None], tile, ["clear_year"])
    for year in years:
        mask = cumulative_mask(first, year)
        write_tile(root / "masks" / f"{tile.id}_{year}.tif", mask[None], tile, ["cleared"])


def save_jrc(root: Path, tile: Tile) -> None:
    path = root / "jrc2020" / f"{tile.id}.tif"
    if not path.exists():
        forest = download(forest2020().rename("forest"), tile)
        write_tile(path, (forest == 1).astype(np.uint8), tile, ["forest2020"])


def save_optical(root: Path, tile: Tile, cfg: DatasetConfig) -> None:
    fetch = ee_fetcher(optical.optical_composite)
    for start, end in optical.season_windows(cfg.optical.years, cfg.optical.season):
        path = root / "s2" / f"{tile.id}_{start[:4]}.tif"
        if path.exists():
            continue
        data = to_int16(fetch(tile, start, end, cfg.optical))
        bands = [*optical.BANDS, optical.COUNT_BAND]
        write_tile(path, data, tile, bands, MISSING, {"start": start, "end": end})


def save_sar(root: Path, tile: Tile, cfg: DatasetConfig) -> None:
    region = ee.Geometry.Rectangle(list(tile.bbox))
    for year in cfg.optical.years:
        path = root / "s1" / f"{tile.id}_{year}.tif"
        if path.exists():
            continue
        windows = year_windows(year)
        raw = download(sar_year_image(region, windows, cfg.sar), tile)
        data = np.where(raw == NODATA, np.nan, raw)
        is_count = np.arange(len(data)) % len(SAR_BANDS) == len(SAR_BANDS) - 1
        data[~is_count] *= SAR_SCALE
        bands = [f"{band}_{start[:7]}" for start, _ in windows for band in SAR_BANDS]
        tags = {
            "months": json.dumps([start[:7] for start, _ in windows]),
            "acquired": json.dumps(sar_dates(region, windows, cfg.sar)),
            "orbit": cfg.sar.orbit,
        }
        write_tile(path, to_int16(data), tile, bands, MISSING, tags)


def check_sar_period(cfg: DatasetConfig) -> None:
    """The months follow from the years (see year_windows), so the config must say the same."""
    first, last = min(cfg.optical.years), max(cfg.optical.years)
    expected = (f"{first - 1}-10-01", f"{last}-10-01", 1)
    if (cfg.sar.start, cfg.sar.end, cfg.sar.step_months) != expected:
        raise ValueError(f"{cfg.name}: sar start, end, step_months must be {expected}")


def build(cfg: DatasetConfig, manifest: gpd.GeoDataFrame, root: Path, layers, workers: int) -> int:
    """Download the chosen layers of every tile. Returns the number of failed jobs."""
    check_sar_period(cfg)
    jobs = []
    if "labels" in layers:
        raster, shapefile = next(Path("data/raw").glob("prodes_brasil*/*.tif")), find_prodes()
        for name, group in manifest.groupby("region"):
            region = next(r for r in cfg.regions if r.name == name)
            prodes = read_prodes(shapefile, region.bbox, int(group["epsg"].iloc[0]))
            for row in group.itertuples():
                save_labels(root, to_tile(row), cfg.optical.years, prodes, raster)
        log.info("labels: %d tiles", len(manifest))
    for row in manifest.itertuples():
        tile = to_tile(row)
        if "jrc2020" in layers:
            jobs.append(("jrc2020", save_jrc, (root, tile)))
        if "s2" in layers:
            jobs.append(("s2", save_optical, (root, tile, cfg)))
        if "s1" in layers:
            jobs.append(("s1", save_sar, (root, tile, cfg)))

    failed = 0
    with ThreadPoolExecutor(max_workers=workers) as pool:
        running = {pool.submit(save, *args): (name, args[1].id) for name, save, args in jobs}
        for done, job in enumerate(as_completed(running), 1):
            if error := job.exception():  # one bad tile must not stop a run of thousands
                failed += 1
                log.warning("%s %s failed: %s", *running[job], error)
            if done % 25 == 0 or done == len(running):
                log.info("%d/%d downloads, %d failed", done, len(running), failed)
    return failed


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--config", default="configs/datasets/amazon_v2.yaml")
    p.add_argument("--per-group", type=int, help="only the first N tiles per region and split")
    p.add_argument("--layers", nargs="+", choices=LAYERS, default=LAYERS)
    p.add_argument("--workers", type=int, default=8, help="parallel downloads (quota: 40)")
    p.add_argument(
        "--project", default=next((os.environ[v] for v in PROJECT_VARS if os.environ.get(v)), None)
    )
    a = p.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", datefmt="%H:%M:%S")

    cfg = load_config(a.config)
    manifest = read_manifest(manifest_path(a.config))
    if a.per_group:
        manifest = manifest[manifest["rank"] < a.per_group]
    if set(a.layers) != {"labels"}:
        # Without --project, the project saved by `earthengine authenticate` is used.
        ee.Initialize(project=a.project, opt_url="https://earthengine-highvolume.googleapis.com")
    failed = build(cfg, manifest, Path("data/datasets") / cfg.name, a.layers, a.workers)
    if failed:
        raise SystemExit(f"{failed} downloads failed; run the same command again to retry them")


if __name__ == "__main__":
    main()
