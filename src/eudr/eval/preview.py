"""Preview images and class balance for change-segmentation chips.

python -m eudr.eval.preview --chips data/chips/gee --out data/results/preview_gee
"""

import argparse
from pathlib import Path

import numpy as np

from eudr.labels.change_mask import IGNORE

SPLITS = ("train", "val", "test")
# Channels of x: before (B2 B3 B4 B8 B11 B12 VV VH), then the same eight "after".
BEFORE_RGB = (2, 1, 0)
AFTER_RGB = (10, 9, 8)
# Chips store reflectance / 0.5. Show 0..0.3 reflectance, so forest is not almost black.
DISPLAY_GAIN = 0.5 / 0.3
CLEARED_COLOUR = np.array([1.0, 0.0, 0.0])
IGNORE_COLOUR = np.array([0.6, 0.6, 0.6])
ALPHA = 0.45


def rgb(x: np.ndarray, channels: tuple[int, int, int]) -> np.ndarray:
    """(16, H, W) chip -> (H, W, 3) natural colour in 0..1."""
    return np.clip(x[list(channels)].transpose(1, 2, 0) * DISPLAY_GAIN, 0, 1)


def overlay(image: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Copy of `image` with cleared pixels tinted red and ignored pixels grey."""
    out = image.copy()
    for value, colour in ((1, CLEARED_COLOUR), (IGNORE, IGNORE_COLOUR)):
        where = y == value
        out[where] = (1 - ALPHA) * out[where] + ALPHA * colour
    return out


def class_balance(folder: Path) -> dict[str, dict[str, float]]:
    """Per split: chip count and pixel fractions of forest (0), cleared (1) and ignore."""
    report = {}
    for split in SPLITS:
        files = sorted((folder / split).glob("*.npz"))
        counts = np.zeros(3, np.int64)
        for file in files:
            with np.load(file) as chip:
                counts += [(chip["y"] == v).sum() for v in (0, 1, IGNORE)]
        total = max(int(counts.sum()), 1)
        report[split] = {
            "chips": len(files),
            "forest": counts[0] / total,
            "cleared": counts[1] / total,
            "ignore": counts[2] / total,
        }
    return report


def save_preview(chip_file: Path, out_file: Path) -> None:
    """One PNG: before RGB, after RGB, after RGB with the label mask."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    with np.load(chip_file) as chip:
        x, y = chip["x"], chip["y"]
    after = rgb(x, AFTER_RGB)
    panels = [
        ("before (2020)", rgb(x, BEFORE_RGB)),
        ("after", after),
        ("after + mask (red cleared, grey ignore)", overlay(after, y)),
    ]
    fig, axes = plt.subplots(1, 3, figsize=(15, 5.4))
    for axis, (title, image) in zip(axes, panels, strict=True):
        axis.imshow(image, interpolation="nearest")
        axis.set_title(title)
        axis.axis("off")
    valid = y != IGNORE
    fig.suptitle(
        f"{chip_file.parent.name}/{chip_file.stem}  valid={valid.mean():.0%}  "
        f"cleared={(y == 1).mean():.1%}"
    )
    fig.tight_layout()
    fig.savefig(out_file, dpi=110)
    plt.close(fig)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--chips", type=Path, default=Path("data/chips/gee"))
    parser.add_argument("--out", type=Path, default=Path("data/results/preview_gee"))
    parser.add_argument("--limit", type=int, default=50, help="most PNGs to draw")
    args = parser.parse_args(argv)

    files = [f for split in SPLITS for f in sorted((args.chips / split).glob("*.npz"))]
    if not files:
        parser.error(f"no chips under {args.chips}")
    args.out.mkdir(parents=True, exist_ok=True)
    drawn = files[:: max(1, len(files) // args.limit)][: args.limit]
    for file in drawn:
        save_preview(file, args.out / f"{file.parent.name}_{file.stem}.png")

    print(f"{'split':6} {'chips':>5} {'forest':>7} {'cleared':>8} {'ignore':>7}")
    for split, row in class_balance(args.chips).items():
        print(
            f"{split:6} {row['chips']:5d} {row['forest']:7.1%} "
            f"{row['cleared']:8.1%} {row['ignore']:7.1%}"
        )
    print(f"{len(drawn)} previews in {args.out}")


if __name__ == "__main__":
    main()
