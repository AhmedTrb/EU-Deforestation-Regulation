"""TrazoSA field-boundary segmentation: load the checkpoint and run it on Sentinel-2 stacks.

Model: WRI "Trazo" (South America), https://huggingface.co/worldresourcesinstitute/TrazoSA,
CC-BY-4.0. A Fields-of-the-World (FTW) U-Net, EfficientNet-B3 encoder (segmentation_models_pytorch).
Checked in the checkpoint's `hyper_parameters`: unet / efficientnet-b3 / in_channels 8 / 3 classes.

Input contract (from the FTW inference code, `ftw_tools/inference`, which Trazo calls):
- Sentinel-2 L2A, 10 m, two seasonal windows A (earlier, e.g. planting) and B (later, e.g. harvest).
- 8 channels: [B04, B03, B02, B08] of window A, then the same 4 bands of window B.
- Raw reflectance DN (uint16 scale, BOA offset removed = "harmonized"), NaN -> 0, divided by 3000.
Output: per-pixel softmax over (0 background, 1 field interior, 2 field boundary),
on the same grid as the input.

In this project it is a land-use signal (is the plot an active crop field, and where are its
edges), not a change detector: it does not follow the `Detector` protocol.
"""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import segmentation_models_pytorch as smp
import torch
import torch.nn.functional as F

HF_REPO_ID = "worldresourcesinstitute/TrazoSA"
HF_FILENAME = "TrazoSA.ckpt"
HF_REVISION = "79121c08e1a8fb0dc8f62acd8dce1939e91e28c8"  # pinned commit, checked 2026-12-11
DEFAULT_CACHE_DIR = Path("data/cache/models")

S2_BANDS: tuple[str, ...] = ("B04", "B03", "B02", "B08")  # R, G, B, NIR, per window
N_INPUT_CHANNELS = 2 * len(S2_BANDS)
CLASS_NAMES: tuple[str, ...] = ("background", "interior", "boundary")
NORMALIZATION_DIVISOR = 3000.0  # ftw_tools DEFAULT_NORMALIZATION for checkpoint files

# Processing baseline 04.00 (from 2022-01-25) adds +1000 to L2A DN; GEE "HARMONIZED" removes it.
BOA_ADD_OFFSET = 1000
OFFSET_BASELINE = "04.00"

UNET_SIZE_MULTIPLE = 32  # 5 down-sampling stages: patch sides must divide by 2**5
DEFAULT_PATCH_SIZE = 512  # max tile side; bigger tiles = more context, fewer seams
DEFAULT_MARGIN = 32  # ftw: ceil(patch / 16); tile edges are discarded to avoid border artefacts
DEFAULT_RESIZE_FACTOR = 2  # ftw CLI default: patches are upsampled x2 before the model


def download_checkpoint(cache_dir: Path = DEFAULT_CACHE_DIR, revision: str = HF_REVISION) -> Path:
    """Download TrazoSA.ckpt from Hugging Face once; later calls return the cached file."""
    from huggingface_hub import hf_hub_download

    path = hf_hub_download(HF_REPO_ID, HF_FILENAME, revision=revision, cache_dir=str(cache_dir))
    return Path(path)


def load_model(ckpt_path: Path, device: str | torch.device = "cpu") -> torch.nn.Module:
    """Build the U-Net described by the Lightning checkpoint and load its weights (eval mode).

    `weights_only=True`: the checkpoint holds only tensors and plain Python types, so no
    arbitrary pickled code is executed.
    """
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    hparams = ckpt["hyper_parameters"]
    if hparams["model"] != "unet":
        raise ValueError(f"expected a 'unet' checkpoint, got {hparams['model']!r}")
    if hparams["in_channels"] != N_INPUT_CHANNELS:
        raise ValueError(
            f"expected {N_INPUT_CHANNELS} input channels, got {hparams['in_channels']}"
        )

    # Lightning stores the net under `model.`; drop training-only keys such as `criterion.weight`.
    state_dict = {
        key.removeprefix("model."): value
        for key, value in ckpt["state_dict"].items()
        if key.startswith("model.")
    }
    model = smp.Unet(
        encoder_name=hparams["backbone"],
        encoder_weights=None,
        in_channels=hparams["in_channels"],
        classes=hparams["num_classes"],
    )
    model.load_state_dict(state_dict, strict=True)
    return model.eval().to(device)


def harmonize_dn(dn: np.ndarray, processing_baseline: str) -> np.ndarray:
    """Remove the +1000 L2A offset for processing baseline >= 04.00 (float out, NaN kept)."""
    out = dn.astype(np.float32)
    if processing_baseline >= OFFSET_BASELINE:  # "05.10" >= "04.00": same-width version strings
        out = np.clip(out - BOA_ADD_OFFSET, 0, None)
    return out


def stack_windows(window_a: np.ndarray, window_b: np.ndarray) -> np.ndarray:
    """Join two (4, H, W) composites in `S2_BANDS` order into the (8, H, W) model input."""
    expected = (len(S2_BANDS),)
    if window_a.shape[:1] != expected or window_b.shape[:1] != expected:
        raise ValueError(f"each window must be (4, H, W) in order {S2_BANDS}")
    if window_a.shape != window_b.shape:
        raise ValueError(f"window shapes differ: {window_a.shape} vs {window_b.shape}")
    return np.concatenate([window_a, window_b], axis=0).astype(np.float32)


def normalize(stack: np.ndarray) -> np.ndarray:
    """NaN (masked / no data) -> 0, then divide by 3000, as the FTW inference code does."""
    return np.nan_to_num(stack, nan=0.0) / NORMALIZATION_DIVISOR


def predict_probs(
    model: torch.nn.Module,
    stack: np.ndarray,
    patch_size: int = DEFAULT_PATCH_SIZE,
    margin: int = DEFAULT_MARGIN,
    resize_factor: int = DEFAULT_RESIZE_FACTOR,
) -> np.ndarray:
    """Class probabilities (3, H, W) for an (8, H, W) DN stack of any size.

    Sliding window: the image is reflect-padded by `margin`, cut into tiles of at most
    `patch_size` that overlap by 2 * `margin`, and only the centre of each tile is kept. The
    last tile of a row/column is placed flush with the image edge, so no tile is mostly padding.
    """
    if stack.ndim != 3 or stack.shape[0] != N_INPUT_CHANNELS:
        raise ValueError(f"stack must be ({N_INPUT_CHANNELS}, H, W), got {stack.shape}")
    if patch_size % UNET_SIZE_MULTIPLE:
        raise ValueError(f"patch_size must be a multiple of {UNET_SIZE_MULTIPLE}")
    if patch_size - 2 * margin <= 0:
        raise ValueError("margin too large for patch_size")

    _, height, width = stack.shape
    tile_h = _tile_side(height, patch_size, margin)
    tile_w = _tile_side(width, patch_size, margin)
    padded = _reflect_pad(normalize(stack), margin, tile_h, tile_w)
    device = next(model.parameters()).device
    out = np.zeros((len(CLASS_NAMES), *padded.shape[1:]), dtype=np.float32)

    for y0 in _tile_starts(padded.shape[1], tile_h, tile_h - 2 * margin):
        for x0 in _tile_starts(padded.shape[2], tile_w, tile_w - 2 * margin):
            tile = torch.from_numpy(padded[None, :, y0 : y0 + tile_h, x0 : x0 + tile_w])
            probs = predict_patch(model, tile.to(device), resize_factor)[0].cpu().numpy()
            inner = np.s_[:, margin : tile_h - margin, margin : tile_w - margin]
            out[:, y0 + margin : y0 + tile_h - margin, x0 + margin : x0 + tile_w - margin] = probs[
                inner
            ]
    return out[:, margin : margin + height, margin : margin + width]


@torch.inference_mode()
def predict_patch(model: torch.nn.Module, batch: torch.Tensor, resize_factor: int) -> torch.Tensor:
    """Softmax probabilities for a normalized (B, 8, h, w) batch; h and w divisible by 32."""
    x = batch
    if resize_factor > 1:
        x = F.interpolate(x, scale_factor=resize_factor, mode="bilinear", align_corners=False)
    probs = torch.softmax(model(x), dim=1)
    if resize_factor > 1:
        probs = F.avg_pool2d(probs, kernel_size=resize_factor)
    return probs


def _tile_side(length: int, patch_size: int, margin: int) -> int:
    """Tile side along one axis: `patch_size`, or less for small images (multiple of 32)."""
    needed = math.ceil((length + 2 * margin) / UNET_SIZE_MULTIPLE) * UNET_SIZE_MULTIPLE
    return min(patch_size, needed)


def _reflect_pad(image: np.ndarray, margin: int, tile_h: int, tile_w: int) -> np.ndarray:
    """Pad `margin` on every side, plus extra bottom/right so the image holds at least one tile."""
    _, height, width = image.shape
    extra_h = max(0, tile_h - (height + 2 * margin))
    extra_w = max(0, tile_w - (width + 2 * margin))
    pad = ((0, 0), (margin, margin + extra_h), (margin, margin + extra_w))
    return np.pad(image, pad, mode="reflect")


def _tile_starts(length: int, tile: int, stride: int) -> list[int]:
    """Tile origins every `stride`, with the last tile flush with the end (overlap, no gap)."""
    starts = list(range(0, length - tile, stride))
    return [*starts, length - tile]


def classify(probs: np.ndarray) -> np.ndarray:
    """Hard labels (H, W) uint8: 0 background, 1 interior, 2 boundary."""
    return probs.argmax(axis=0).astype(np.uint8)


def summarize_plot(probs: np.ndarray, plot_mask: np.ndarray) -> dict[str, float]:
    """Per-plot field statistics: class fractions (argmax) and mean P(field) inside the mask.

    `p_field` = mean of P(interior) + P(boundary): how strongly the plot looks like a crop field.
    """
    if plot_mask.shape != probs.shape[1:]:
        raise ValueError(f"mask {plot_mask.shape} does not match probs {probs.shape[1:]}")
    n_pixels = int(plot_mask.sum())
    if n_pixels == 0:
        raise ValueError("plot mask is empty")

    labels = classify(probs)[plot_mask]
    summary = {f"frac_{name}": float((labels == i).mean()) for i, name in enumerate(CLASS_NAMES)}
    summary["p_field"] = float((probs[1] + probs[2])[plot_mask].mean())
    summary["n_pixels"] = n_pixels
    return summary
