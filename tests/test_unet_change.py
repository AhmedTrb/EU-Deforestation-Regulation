import numpy as np
import pytest

pytest.importorskip("torch")
pytest.importorskip("mlflow")

from eudr.detectors import unet_change  # noqa: E402


def test_training_runs(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    rng = np.random.default_rng(0)
    for split in ("train", "val"):
        (tmp_path / split).mkdir()
        before = rng.random((8, 128, 128)).astype("float32") * 0.1
        label = np.zeros((128, 128), np.uint8)
        label[30:90, 30:90] = 1
        after = before + label.astype("float32") * 0.6
        pair = np.concatenate([before, after])
        for i in range(2):
            part = slice(i * 64, i * 64 + 64)
            np.savez(tmp_path / split / f"{i}.npz", x=pair[:, part, part], y=label[part, part])
    unet_change.main(["--train", "train", "--val", "val", "--epochs", "2"])
