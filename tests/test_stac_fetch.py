"""Tests for the STAC route. No network: the catalogue and the pixel reads are replaced by fakes."""

from types import SimpleNamespace

import numpy as np
import pytest
import xarray as xr

from eudr.io import optical_series as optical
from eudr.io import sar_series as sar
from eudr.io import stac_composite as stac
from eudr.io.build_change_dataset import SIZE, grid_tiles
from eudr.io.dataset_config import OpticalConfig, SarConfig

TILE = grid_tiles((-55.0, -7.3, -54.9, -7.2))[0]
OPTICAL = OpticalConfig((2020,), ("06-01", "10-01"), 70, 0.7)
SAR = SarConfig("2020-01-01", "2021-01-01", 1, "DESCENDING")


def _s2(day, version):
    properties = {"s2:processing_baseline": version, "s2:mgrs_tile": "21MYN"}
    return SimpleNamespace(datetime=day, properties=properties)


def _cube(values):
    """One constant image per value."""
    return xr.DataArray(
        np.stack([np.full((SIZE, SIZE), float(v)) for v in values]), dims=("time", "y", "x")
    )


def test_end_date_is_exclusive(monkeypatch):
    asked = []
    monkeypatch.setattr(stac, "find", lambda c, bbox, dates, query: asked.append(dates) or [])

    stac.tile_items("any", TILE, "2020-06-01", "2020-10-01", {})

    assert asked == ["2020-06-01/2020-09-30"]


def test_reprocessed_image_is_kept_once_in_its_newest_version():
    kept = stac.newest_versions([_s2(1, "05.10"), _s2(1, "05.09"), _s2(2, "05.09")])

    assert [(i.datetime, stac.baseline(i)) for i in kept] == [(1, 5.1), (2, 5.09)]


def test_optical_removes_offset_and_clouds(monkeypatch):
    # day 1: old version, value 300. day 2: new version, 1500 - 1000 = 500. day 3: cloud.
    items = [_s2(1, "03.00"), _s2(2, "05.09"), _s2(3, "05.09")]

    def fake_load(group, tile, bands, **_):
        days = [i.datetime for i in group]
        data = {b: _cube([{1: 300, 2: 1500, 3: 9000}[d] for d in days]) for b in bands}
        ds = xr.Dataset(data | {"SCL": _cube([9 if d == 3 else 4 for d in days])})
        return ds.assign_coords(time=[np.datetime64(f"2020-06-0{d}", "ns") for d in days])

    monkeypatch.setattr(optical, "tile_items", lambda *_: items)
    monkeypatch.setattr(optical, "load_on_tile", fake_load)

    image = optical.stac_optical_fetch(TILE, "2020-06-01", "2020-10-01", OPTICAL)

    assert image.shape == (7, SIZE, SIZE)
    assert (image[:6] == 400).all() and (image[6] == 2).all()


def test_two_granules_of_one_pass_count_as_one_clear_day(monkeypatch):
    items = [_s2(1, "03.00"), _s2(2, "03.00"), _s2(3, "03.00")]
    times = ["2020-06-01T14:00:49", "2020-06-01T14:00:59", "2020-06-06T14:00:49"]

    def fake_load(group, tile, bands, **_):
        data = {b: _cube([4 if b == "SCL" else 300] * 3) for b in bands}
        return xr.Dataset(data).assign_coords(time=np.array(times, "datetime64[ns]"))

    monkeypatch.setattr(optical, "tile_items", lambda *_: items)
    monkeypatch.setattr(optical, "load_on_tile", fake_load)

    image = optical.stac_optical_fetch(TILE, "2020-06-01", "2020-10-01", OPTICAL)

    assert (image[6] == 2).all()


def test_sar_averages_power_and_ignores_missing_pixels(monkeypatch):
    item = SimpleNamespace(assets={"vv": 0, "vh": 0})
    cube = _cube([0.1, 0.3])
    cube[1, 0, 0] = -32768  # nodata in the second image
    cube[:, 5, 5] = np.nan  # never observed
    monkeypatch.setattr(sar, "tile_items", lambda *_: [item])
    monkeypatch.setattr(sar, "load_on_tile", lambda *_, **__: xr.Dataset({"vv": cube, "vh": cube}))

    image = sar.stac_sar_fetch(TILE, "2020-01-01", "2020-02-01", SAR)

    assert np.allclose(image[:2, 9, 9], 10 * np.log10(0.2)) and image[2, 9, 9] == 2
    assert np.allclose(image[:2, 0, 0], -10) and image[2, 0, 0] == 1
    assert np.isnan(image[:2, 5, 5]).all() and image[2, 5, 5] == 0


@pytest.mark.parametrize(
    ("module", "fetch", "cfg", "bands"),
    [(optical, "stac_optical_fetch", OPTICAL, 7), (sar, "stac_sar_fetch", SAR, 3)],
)
def test_window_without_images_is_all_missing(monkeypatch, module, fetch, cfg, bands):
    monkeypatch.setattr(module, "tile_items", lambda *_: [])

    image = getattr(module, fetch)(TILE, "2020-01-01", "2020-02-01", cfg)

    assert image.shape == (bands, SIZE, SIZE)
    assert np.isnan(image[:-1]).all() and (image[-1] == 0).all()
