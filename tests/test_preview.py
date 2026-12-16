import numpy as np
import pytest

from eudr.eval import preview
from eudr.labels.change_mask import IGNORE


def _write_chip(folder, name):
    folder.mkdir(parents=True, exist_ok=True)
    y = np.zeros((8, 8), np.uint8)
    y[:2] = 1
    y[2:4] = IGNORE
    np.savez(folder / f"{name}.npz", x=np.zeros((16, 8, 8), "float32"), y=y)


def test_class_balance_counts_chips_and_pixels(tmp_path):
    _write_chip(tmp_path / "train", "a")

    report = preview.class_balance(tmp_path)

    assert report["train"] == {"chips": 1, "forest": 0.5, "cleared": 0.25, "ignore": 0.25}
    assert report["val"]["chips"] == 0


def test_overlay_tints_only_labelled_pixels_without_mutating_input():
    image = np.zeros((2, 2, 3))
    y = np.array([[1, 0], [IGNORE, 0]])

    out = preview.overlay(image, y)

    assert out[0, 0, 0] > 0 and out[1, 0, 1] > 0
    assert (out[:, 1] == 0).all() and (image == 0).all()


def test_main_writes_one_png_per_chip(tmp_path):
    pytest.importorskip("matplotlib")
    _write_chip(tmp_path / "chips" / "val", "a")

    preview.main(["--chips", str(tmp_path / "chips"), "--out", str(tmp_path / "out")])

    assert (tmp_path / "out" / "val_a.png").stat().st_size > 0
