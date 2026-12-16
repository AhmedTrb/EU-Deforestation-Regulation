"""Spatial split and cumulative labels. Synthetic data, no network."""

import geopandas as gpd
import numpy as np
import pytest
from shapely.geometry import box

from eudr.io import manifest as m
from eudr.io.build_change_dataset import SIZE, TILE_M
from eudr.io.dataset_config import PartitionConfig, Region
from eudr.labels.change_mask import IGNORE
from eudr.labels.cumulative import clear_year, codes_to_years, cumulative_mask

REGION = Region("demo", (-55.6, -7.6, -54.8, -6.8), "blocks")
CFG = PartitionConfig(8, 0.2, 5120, {"train": 20, "val": 10, "test": 10}, 0.5, 0.02)


@pytest.fixture(scope="module")
def tiles():
    table = m.tile_table(REGION, CFG.block_tiles)
    table["split"] = m.split_blocks(table, CFG, seed=1)
    return table


def test_a_block_is_never_both_train_and_val(tiles):
    used = tiles[tiles["split"] != m.DROPPED]
    assert (used.groupby("block")["split"].nunique() == 1).all()
    assert set(used["split"]) == {"train", "val"}


def test_buffer_separates_train_from_val(tiles):
    assert m.min_gap_m(tiles) >= CFG.buffer_m


def test_block_outline_contains_exactly_its_own_tiles(tiles):
    blocks = m.block_outlines(tiles, CFG.block_tiles).to_crs(tiles.crs)
    blocks = blocks[["block", "geometry"]].rename(columns={"block": "outline"})
    centres = tiles.assign(geometry=tiles.centroid)
    found = gpd.sjoin(centres, blocks, predicate="within")
    assert len(found) == len(tiles)
    assert (found["block"] == found["outline"]).all()


def test_split_is_reproducible(tiles):
    assert m.split_blocks(tiles, CFG, seed=1).equals(tiles["split"])


def test_cleared_share_is_an_area_fraction_and_skips_old_clearing(tiles):
    x, y = tiles.loc[0, ["x0", "y0"]]
    half = box(x, y - TILE_M, x + TILE_M / 2, y)
    prodes = gpd.GeoDataFrame({"year": [2023, 2015]}, geometry=[half, half], crs=tiles.crs)

    share = m.cleared_share(tiles, prodes)

    assert share[0] == pytest.approx(0.5)
    assert share[1:].sum() == pytest.approx(0, abs=1e-9)


def test_only_train_is_enriched(tiles):
    table = tiles.assign(recent=np.where(np.arange(len(tiles)) % 4 == 0, 0.1, 0.0))

    train = m.sample_split(table, "train", CFG, seed=1)
    val = m.sample_split(table, "val", CFG, seed=1)

    assert len(train) == 20 and (train["drawn"] == "enriched").sum() == 10
    assert len(val) == 10 and (val["drawn"] == "random").all()


def test_manifest_row_gives_back_the_same_tile(tiles):
    original = m.grid_tiles(REGION.bbox)[0]
    row = next(tiles.to_crs(4326).itertuples())
    tile = m.to_tile(row)
    assert (tile.id, tile.transform) == (original.id, original.transform)
    assert np.allclose(tile.bbox, original.bbox, atol=1e-6)


def test_raster_codes():
    codes = np.array([0, 7, 8, 25, 50, 65, 91, 100], np.uint8)
    assert codes_to_years(codes).tolist() == [2007, 2007, 0, 0, 2010, 2025, 0, 0]


def test_first_clearing_year_wins():
    tile = m.grid_tiles(REGION.bbox)[0]
    x, y = tile.x0, tile.y0
    left, all_of_it = box(x, y - TILE_M, x + TILE_M / 2, y), box(x, y - TILE_M, x + TILE_M, y)
    prodes = gpd.GeoDataFrame(
        {"year": [2015, 2022]}, geometry=[left, all_of_it], crs=f"EPSG:{tile.epsg}"
    )
    old = np.zeros((SIZE, SIZE), np.int16)
    old[0, 0] = 2007

    years = clear_year(tile, prodes, old)

    assert (years[0, 0], years[5, 5], years[5, 200]) == (2007, 2015, 2022)


def test_mask_accumulates_and_never_loses_a_clearing():
    years = np.repeat(np.array([[0, 2007, 2021, 2022, 2023]], np.int16), 2, axis=0)

    masks = {y: cumulative_mask(years, y, edge_px=0)[0].tolist() for y in (2020, 2021, 2023)}

    assert masks[2020] == [0, 1, IGNORE, 0, 0]
    assert masks[2021] == [0, 1, 1, IGNORE, 0]
    assert masks[2023] == [0, 1, 1, 1, 1]


def test_outline_is_ignored_but_not_the_tile_border():
    years = np.zeros((10, 10), np.int16)
    years[:, :5] = 2010

    row = cumulative_mask(years, 2020, edge_px=1)[0].tolist()

    assert row == [1, 1, 1, 1, IGNORE, IGNORE, 0, 0, 0, 0]
