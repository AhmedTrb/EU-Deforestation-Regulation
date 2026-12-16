"""Tests for eudr.fields.trazo. No download: tiny fake models and a synthetic checkpoint."""

import numpy as np
import pytest

pytest.importorskip("torch")
pytest.importorskip("segmentation_models_pytorch")

import segmentation_models_pytorch as smp  # noqa: E402
import torch  # noqa: E402

from eudr.fields import trazo  # noqa: E402


def _pointwise_model(seed: int = 0) -> torch.nn.Module:
    """1x1 conv: each output pixel depends only on its input pixel, so tiling must be exact."""
    torch.manual_seed(seed)
    return torch.nn.Conv2d(trazo.N_INPUT_CHANNELS, len(trazo.CLASS_NAMES), kernel_size=1).eval()


def test_stack_windows_keeps_window_a_first():
    a = np.full((4, 5, 6), 1.0)
    b = np.full((4, 5, 6), 2.0)

    stack = trazo.stack_windows(a, b)

    assert stack.shape == (8, 5, 6)
    assert stack.dtype == np.float32
    assert (stack[:4] == 1).all() and (stack[4:] == 2).all()


@pytest.mark.parametrize(
    "a_shape, b_shape", [((3, 5, 6), (3, 5, 6)), ((4, 5, 6), (4, 5, 7))], ids=["bands", "size"]
)
def test_stack_windows_rejects_bad_shapes(a_shape, b_shape):
    with pytest.raises(ValueError):
        trazo.stack_windows(np.zeros(a_shape), np.zeros(b_shape))


def test_normalize_divides_by_3000_and_fills_nan():
    stack = np.array([[[3000.0, np.nan]]])

    out = trazo.normalize(stack)

    np.testing.assert_allclose(out, [[[1.0, 0.0]]])


def test_harmonize_removes_offset_only_from_baseline_04():
    dn = np.array([500, 1500, 3000], dtype=np.uint16)

    np.testing.assert_array_equal(trazo.harmonize_dn(dn, "05.10"), [0, 500, 2000])
    np.testing.assert_array_equal(trazo.harmonize_dn(dn, "03.01"), [500, 1500, 3000])


def test_tiled_prediction_matches_single_pass():
    rng = np.random.default_rng(0)
    stack = rng.uniform(0, 4000, size=(8, 70, 45)).astype(np.float32)
    model = _pointwise_model()

    tiled = trazo.predict_probs(model, stack, patch_size=64, margin=8, resize_factor=1)
    direct = trazo.predict_patch(model, torch.from_numpy(trazo.normalize(stack))[None], 1)[0]

    assert tiled.shape == (3, 70, 45)
    np.testing.assert_allclose(tiled, direct.numpy(), atol=1e-6)
    np.testing.assert_allclose(tiled.sum(axis=0), 1.0, atol=1e-5)


def test_resize_factor_keeps_output_grid():
    stack = np.ones((8, 40, 40), dtype=np.float32)

    probs = trazo.predict_probs(_pointwise_model(), stack, patch_size=64, margin=8, resize_factor=2)

    assert probs.shape == (3, 40, 40)


def test_predict_probs_rejects_bad_patch_size():
    with pytest.raises(ValueError):
        trazo.predict_probs(_pointwise_model(), np.zeros((8, 10, 10)), patch_size=100)


def test_summarize_plot_counts_only_masked_pixels():
    probs = np.zeros((3, 2, 2), dtype=np.float32)
    probs[1, 0, :] = 1.0  # top row interior
    probs[0, 1, :] = 1.0  # bottom row background
    mask = np.array([[True, True], [True, False]])

    summary = trazo.summarize_plot(probs, mask)

    assert summary["n_pixels"] == 3
    assert summary["frac_interior"] == pytest.approx(2 / 3)
    assert summary["frac_background"] == pytest.approx(1 / 3)
    assert summary["p_field"] == pytest.approx(2 / 3)


def test_summarize_plot_rejects_empty_mask():
    with pytest.raises(ValueError):
        trazo.summarize_plot(np.zeros((3, 2, 2)), np.zeros((2, 2), dtype=bool))


def test_load_model_reads_lightning_checkpoint(tmp_path):
    net = smp.Unet(encoder_name="resnet18", encoder_weights=None, in_channels=8, classes=3)
    hparams = {"model": "unet", "backbone": "resnet18", "in_channels": 8, "num_classes": 3}
    weights = {f"model.{k}": v for k, v in net.state_dict().items()}
    ckpt = {
        "hyper_parameters": hparams,
        "state_dict": {**weights, "criterion.weight": torch.ones(3)},
    }
    path = tmp_path / "fake.ckpt"
    torch.save(ckpt, path)

    model = trazo.load_model(path)

    assert not model.training
    x = torch.rand(1, 8, 64, 64)
    torch.testing.assert_close(model(x), net.eval()(x))


@pytest.mark.parametrize("shape", [(20, 30), (64, 64), (130, 300)], ids=["small", "exact", "wide"])
def test_tiling_covers_any_image_size(shape):
    rng = np.random.default_rng(1)
    stack = rng.uniform(0, 4000, size=(8, *shape)).astype(np.float32)
    model = _pointwise_model()

    tiled = trazo.predict_probs(model, stack, patch_size=64, margin=8, resize_factor=1)
    direct = trazo.predict_patch(model, torch.from_numpy(trazo.normalize(stack))[None], 1)[0]

    np.testing.assert_allclose(tiled, direct.numpy(), atol=1e-6)


def test_tile_starts_end_flush_with_image():
    assert trazo._tile_starts(length=100, tile=64, stride=48) == [0, 36]
    assert trazo._tile_starts(length=64, tile=64, stride=48) == [0]
