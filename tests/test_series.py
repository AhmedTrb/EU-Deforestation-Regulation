"""Tests for the optical and SAR builders. No Earth Engine: downloads are replaced by fakes.

The config tests pass already. The others fail until you implement the task named in the error.
Run one group:  uv run pytest tests/test_series.py -k season
"""

from pathlib import Path

import numpy as np
import pytest

from eudr.io.dataset_config import Region, load_config
from eudr.io.optical_series import season_windows
from eudr.io.sar_series import power_to_db, time_windows
from eudr.io.series import build_stack

CONFIG = Path(__file__).parents[1] / "configs/datasets/amazon_v1.yaml"


# --- config (given) ---


def test_config_loads_and_tiles_are_reproducible():
    cfg = load_config(CONFIG)

    tiles = cfg.tiles(cfg.regions[0])

    assert {r.split for r in cfg.regions} == {"train", "val", "test"}
    assert len(tiles) == cfg.tiles_per_region
    assert tiles == cfg.tiles(cfg.regions[0])


def test_region_crossing_a_utm_zone_is_refused():
    with pytest.raises(ValueError, match="UTM"):
        Region("bad", (-54.5, -7.0, -53.5, -6.0), "train")


# --- task 1 ---


def test_season_windows_one_per_year():
    assert season_windows((2020, 2025), ("06-01", "10-01")) == [
        ("2020-06-01", "2020-10-01"),
        ("2025-06-01", "2025-10-01"),
    ]


def test_season_crossing_new_year_ends_in_the_next_year():
    assert season_windows((2020,), ("11-01", "02-01")) == [("2020-11-01", "2021-02-01")]


# --- task 5 ---


def test_build_stack_keeps_time_order_and_shape():
    windows = [("2020-06-01", "2020-10-01"), ("2021-06-01", "2021-10-01")]

    def fake_fetch(tile, start, end, cfg):
        return np.full((3, 4, 4), float(start[:4]))

    stack = build_stack(None, windows, None, fake_fetch)

    assert stack.shape == (2, 3, 4, 4)
    assert stack.dtype == np.float32
    assert stack[:, 0, 0, 0].tolist() == [2020, 2021]


def test_build_stack_refuses_no_windows():
    with pytest.raises(ValueError):
        build_stack(None, [], None, lambda *_: np.zeros((1, 2, 2)))


# --- task 6 ---


def test_time_windows_monthly_without_gaps():
    windows = time_windows("2020-01-01", "2026-01-01", 1)

    assert len(windows) == 72
    assert windows[0] == ("2020-01-01", "2020-02-01")
    assert windows[-1] == ("2025-12-01", "2026-01-01")
    assert all(a[1] == b[0] for a, b in zip(windows, windows[1:], strict=False))


def test_time_windows_last_one_stops_at_the_end():
    assert time_windows("2020-01-01", "2020-05-01", 3) == [
        ("2020-01-01", "2020-04-01"),
        ("2020-04-01", "2020-05-01"),
    ]


# --- task 7 ---


def test_power_to_db():
    db = power_to_db(np.array([1.0, 0.1, 0.0, -1.0]))

    assert np.allclose(db[:2], [0, -10])
    assert np.isnan(db[2:]).all()
