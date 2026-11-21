"""Smoke test: package imports and the first AOI config is sane."""

import importlib
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]
SUBPACKAGES = ["io", "preprocess", "labels", "detectors", "scoring", "eval"]


@pytest.mark.parametrize("name", SUBPACKAGES)
def test_subpackage_imports(name: str) -> None:
    module = importlib.import_module(f"eudr.{name}")
    assert module.__doc__


def test_rondonia_aoi_config_is_valid() -> None:
    cfg = yaml.safe_load((ROOT / "configs" / "aois" / "rondonia_01.yaml").read_text())

    minlon, minlat, maxlon, maxlat = cfg["bbox"]
    assert cfg["name"] == "rondonia_01"
    assert -180 <= minlon < maxlon <= 180
    assert -90 <= minlat < maxlat <= 90
    assert cfg["start"] <= "2020-12-31" <= cfg["end"]  # window must span the EUDR cut-off
    assert cfg["n_plots"] > 0
