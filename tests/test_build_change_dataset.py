"""Tests for the large-area dataset builder. Earth Engine is replaced by a fake download."""

import geopandas as gpd
import numpy as np
from shapely.geometry import box

from eudr.io import build_change_dataset as build
from eudr.labels.change_mask import IGNORE

PILOT = (-52.6, -7.2, -51.4, -6.0)


def _prodes(tile, years_and_boxes):
    """Polygons given in metres from the tile's top-left corner."""
    geoms = [
        box(tile.x0 + x1, tile.y0 - y2, tile.x0 + x2, tile.y0 - y1)
        for _, (x1, y1, x2, y2) in years_and_boxes
    ]
    years = [year for year, _ in years_and_boxes]
    return gpd.GeoDataFrame({"year": years}, geometry=geoms, crs=f"EPSG:{tile.epsg}")


def test_grid_tiles_do_not_overlap_and_ids_do_not_depend_on_the_area():
    tiles = build.grid_tiles(PILOT)
    smaller = build.grid_tiles((-52.3, -6.9, -51.9, -6.5))

    assert len({(t.x0, t.y0) for t in tiles}) == len(tiles)
    assert all(t.x0 % build.TILE_M == 0 and t.y0 % build.TILE_M == 0 for t in tiles)
    assert {t.id for t in smaller} <= {t.id for t in tiles}
    assert 2000 < len(tiles) < 3500


def test_sample_tiles_is_spread_out_and_nested():
    tiles = build.grid_tiles(PILOT)

    small, large = build.sample_tiles(tiles, 30), build.sample_tiles(tiles, 100)

    assert large[:30] == small
    assert len({t.x0 for t in small}) > 15 and len({t.y0 for t in small}) > 15


def test_tiles_touching_the_held_out_area_are_always_test():
    held_out = build.grid_tiles((-52.19, -6.79, -52.01, -6.61))

    assert held_out and {build.split_for(t) for t in held_out} == {"test"}


def test_label_rules():
    tile = build.grid_tiles(PILOT)[0]
    prodes = _prodes(
        tile,
        [(2023, (0, 0, 500, 500)), (2021, (1000, 0, 1500, 500)), (2025, (2000, 0, 2500, 500))],
    )
    forest = np.ones((256, 256), bool)
    loss = np.zeros((256, 256))
    loss[100:120, 0:20] = 23  # Hansen only, before the "after" year
    loss[150:170, 0:20] = 25  # Hansen only, later than the "after" year
    nodata = np.zeros((256, 256), bool)
    nodata[200, 200] = True

    y = build.make_change_label(prodes, forest, loss, nodata, tile.transform, year=2024)

    assert y[25, 25] == 1  # PRODES 2023
    assert y[25, 125] == IGNORE  # PRODES 2021 straddles the cut-off
    assert y[25, 225] == IGNORE  # cleared after the "after" image
    assert y[110, 10] == IGNORE  # maps disagree
    assert y[160, 10] == 0  # still forest in 2024
    assert y[200, 200] == IGNORE and y[230, 100] == 0


def _fake_fetch(calls, forest_value=1.0):
    def fetch(tile, layer):
        calls.append(layer)
        if layer == "ref":
            return np.stack([np.full((256, 256), forest_value), np.zeros((256, 256))])
        return np.concatenate([np.full((6, 256, 256), 1000.0), np.full((2, 256, 256), -10.0)])

    return fetch


def test_build_tile_writes_one_sample_per_year_and_reuses_downloads(tmp_path):
    tile = build.grid_tiles(PILOT)[0]
    prodes = _prodes(tile, [(2023, (0, 0, 500, 500))])
    calls = []
    args = (tile, [2022, 2024], prodes, tmp_path / "chips", tmp_path / "cache")

    rows = build.build_tile(*args, fetch=_fake_fetch(calls))
    build.build_tile(*args, fetch=_fake_fetch(calls))

    assert calls == ["ref", "before", 2022, 2024]  # second run downloads nothing
    assert [row["year"] for row in rows] == [2022, 2024]
    assert rows[0]["cleared"] == 0 and rows[1]["cleared"] > 0
    with np.load(tmp_path / "chips" / rows[0]["split"] / f"{tile.id}_2024.npz") as chip:
        assert chip["x"].shape == (16, 256, 256) and chip["x"].dtype == np.float32
        np.testing.assert_allclose(chip["x"][[0, 6], 0, 0], [0.2, 2 / 3], rtol=1e-5)


def test_build_tile_skips_imagery_for_non_forest(tmp_path):
    tile = build.grid_tiles(PILOT)[0]
    calls = []

    rows = build.build_tile(
        tile,
        [2025],
        _prodes(tile, [(2023, (0, 0, 500, 500))]),
        tmp_path / "chips",
        tmp_path / "cache",
        fetch=_fake_fetch(calls, forest_value=0.0),
    )

    assert rows == [] and calls == ["ref"]
