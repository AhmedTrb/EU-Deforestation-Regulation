"""Datasets on small synthetic files: shapes, order, missing data, shared grid. No network."""

import json

import geopandas as gpd
import numpy as np
import pytest
from shapely.geometry import box

from eudr.io import build_series_dataset as build
from eudr.io.build_change_dataset import SIZE, grid_tiles
from eudr.io.dataset_config import load_config
from eudr.io.rasters import MISSING, write_tile

pytest.importorskip("torch")
from torch.utils.data import DataLoader  # noqa: E402

from eudr.datasets import series as ds  # noqa: E402

TILES = grid_tiles((-55.0, -7.3, -54.9, -7.2))[:2]
WINDOWS = build.year_windows(2021)
MONTHS = [start[:7] for start, _ in WINDOWS]
EMPTY = 4  # index of the month without any image


def _write(root, tile, months=MONTHS, shift=0):
    optical = np.full((7, SIZE, SIZE), 2500, np.int16)
    optical[6] = 20
    optical[:6, 0, 0] = MISSING
    name = f"{tile.id}_2021.tif"
    write_tile(root / "s2" / name, optical, tile, list("abcdef") + ["n_clear"], MISSING)

    radar = np.stack(
        [np.full((SIZE, SIZE), v, np.int16) for _ in range(12) for v in (-900, -1500, 2)]
    )
    for month in range(12):
        radar[month * 3, 5, 5] = -1200 + month * 100  # VV rises with time
    radar[EMPTY * 3 : EMPTY * 3 + 2], radar[EMPTY * 3 + 2] = MISSING, 0
    acquired = [[f"{m}-03T09:00:00", f"{m}-15T09:00:00"] for m in months]
    acquired[EMPTY] = []
    tags = {"months": json.dumps(months), "acquired": json.dumps(acquired)}
    write_tile(root / "s1" / name, radar, tile, [f"b{i}" for i in range(36)], MISSING, tags)

    mask = np.zeros((1, SIZE, SIZE), np.uint8)
    mask[0, :, :100] = 1
    write_tile(root / "masks" / name, mask, tile, ["cleared"])


@pytest.fixture
def data(tmp_path):
    for tile in TILES:
        _write(tmp_path, tile)
    manifest = tmp_path / "manifest.geojson"
    gpd.GeoDataFrame(
        {"tile": [t.id for t in TILES], "region": "demo", "split": ["train", "val"]},
        geometry=[box(*t.bbox) for t in TILES],
        crs=4326,
    ).to_file(manifest, driver="GeoJSON")
    return tmp_path, manifest


def test_radar_year_ends_with_the_optical_season():
    assert len(WINDOWS) == 12
    assert (WINDOWS[0][0], WINDOWS[-1]) == ("2020-10-01", ("2021-09-01", "2021-10-01"))


def test_config_period_must_match_the_years():
    cfg = load_config("configs/datasets/amazon_v2.yaml")
    build.check_sar_period(cfg)
    with pytest.raises(ValueError, match="2019-10-01"):
        build.check_sar_period(load_config("configs/datasets/amazon_v1.yaml"))


def test_optical_sample(data):
    sample = ds.OpticalDataset(*data, "train")[0]
    assert sample["image"].shape == (6, SIZE, SIZE) and sample["mask"].shape == (SIZE, SIZE)
    assert sample["image"][0, 9, 9] == 0.5
    assert not sample["observed"][0, 0] and sample["image"][0, 0, 0] == 0
    assert ds.hide_unobserved(sample)["mask"][0, 0] == ds.IGNORE


def test_sar_sample_keeps_order_and_marks_the_empty_month(data):
    sample = ds.SarSeriesDataset(*data, "train")[0]
    assert sample["image"].shape == (12, 2, SIZE, SIZE)
    assert sample["observed"].flatten(1).any(1).tolist() == [m != EMPTY for m in range(12)]
    assert (sample["image"][EMPTY] == 0).all()
    seen = [m for m in range(12) if m != EMPTY]
    assert (sample["image"][seen, 0, 5, 5].diff() > 0).all()
    assert (sample["dates"].diff() > 0).all()


def test_wrong_month_order_is_refused():
    with pytest.raises(ValueError, match="consecutive"):
        ds.check_months(MONTHS[::-1])
    with pytest.raises(ValueError, match="consecutive"):
        ds.check_months(MONTHS[:3] + MONTHS[4:] + ["2021-10"])


def test_multimodal_sample_and_batch(data):
    both = ds.MultimodalDataset(*data, "train")
    batch = next(iter(DataLoader(both, 1)))
    assert batch["optical_image"].shape == (1, 6, SIZE, SIZE)
    assert batch["sar_image"].shape == (1, 12, 2, SIZE, SIZE)
    assert (batch["mask"] == ds.OpticalDataset(*data, "train")[0]["mask"]).all()


def test_files_on_different_grids_are_refused(data):
    root, manifest = data
    (root / "s1" / f"{TILES[0].id}_2021.tif").unlink()
    _write(root / "elsewhere", TILES[1])
    (root / "elsewhere/s1" / f"{TILES[1].id}_2021.tif").replace(
        root / "s1" / f"{TILES[0].id}_2021.tif"
    )
    with pytest.raises(ValueError, match="not on one grid"):
        ds.MultimodalDataset(root, manifest, "train")[0]


def test_splits_do_not_share_tiles(data):
    train, val = (ds.OpticalDataset(*data, s) for s in ("train", "val"))
    assert not {t for t, _ in train.samples} & {t for t, _ in val.samples}


def test_torchgeo_returns_the_same_pixels(data):
    pytest.importorskip("torchgeo")
    import torch
    from torchgeo.samplers import GridGeoSampler

    from eudr.datasets import geo

    root, _ = data
    files = {k: [str(root / k / f"{TILES[0].id}_2021.tif")] for k in ("s2", "s1", "masks")}
    pair = geo.OpticalGeo(files["s2"]) & geo.MaskGeo(files["masks"])
    queries = list(GridGeoSampler(pair, size=SIZE, stride=SIZE))
    ours, radar = ds.OpticalDataset(*data, "train")[0], ds.SarSeriesDataset(*data, "train")[0]

    assert len(queries) == 1
    theirs = pair[queries[0]]
    assert torch.allclose(theirs["image"], ours["image"])
    assert (theirs["mask"] == ours["mask"]).all()
    assert torch.allclose(geo.SarGeo(files["s1"])[queries[0]]["image"], radar["image"])
