"""Pixel metrics for cleared / not cleared maps, and the two reference methods.

Counts are kept per probability bin, so every metric of a whole split comes from one small table
and no prediction has to stay in memory.
"""

import numpy as np

from eudr.labels.change_mask import IGNORE

BINS = 200
RED, NIR = 2, 3  # positions in the optical image


class PixelScores:
    """Accumulates (probability, label) pairs; IGNORE pixels are skipped."""

    def __init__(self):
        self.counts = np.zeros((2, BINS), np.int64)  # [label, probability bin]

    def add(self, prob: np.ndarray, label: np.ndarray) -> None:
        keep = label != IGNORE
        bins = np.clip((prob[keep] * BINS).astype(int), 0, BINS - 1)
        for value in (0, 1):
            self.counts[value] += np.bincount(bins[label[keep] == value], minlength=BINS)

    def at(self, threshold: float) -> dict[str, float]:
        """Scores when every pixel with probability >= threshold is called cleared."""
        cut = round(threshold * BINS)
        (fp, tp), (n0, n1) = self.counts[:, cut:].sum(1), self.counts.sum(1)
        return {
            "precision": _ratio(tp, tp + fp),
            "recall": _ratio(tp, n1),
            "f1": _ratio(2 * tp, 2 * tp + fp + (n1 - tp)),
            "iou": _ratio(tp, n1 + fp),
            "pixels": int(n0 + n1),
            "cleared_share": _ratio(n1, n0 + n1),
        }

    def fpr_at_recall(self, target: float = 0.9) -> float:
        """Share of intact pixels wrongly called cleared when `target` of the cleared are found."""
        from_top = self.counts[:, ::-1].cumsum(1)
        totals = from_top[:, -1]
        if not totals.all():
            return float("nan")
        first = np.argmax(from_top[1] >= target * totals[1])
        return float(from_top[0, first] / totals[0])

    def best_threshold(self) -> float:
        """The threshold with the highest F1. Choose it on train, never on the scored split."""
        cuts = np.arange(1, BINS) / BINS
        return float(cuts[np.nanargmax([self.at(c)["f1"] for c in cuts])])


def _ratio(a, b) -> float:
    return float(a / b) if b else float("nan")


def ndvi_score(image: np.ndarray) -> np.ndarray:
    """Baseline: the lower the NDVI, the more likely cleared. Returns 0..1. Axis -3 is the band."""
    red, nir = image[..., RED, :, :], image[..., NIR, :, :]
    ndvi = (nir - red) / np.maximum(nir + red, 1e-6)
    return (1 - ndvi) / 2


def converted_after_2020(
    cleared_2020: np.ndarray, cleared_now: np.ndarray, forest2020: np.ndarray
) -> np.ndarray:
    """The EUDR question: forest in 2020 (JRC), not yet cleared in 2020, cleared now.

    Without the middle condition, pixels where JRC and the cleared map already disagreed in 2020
    (regrowth on old pasture, for example) would be reported as new deforestation.
    """
    return (forest2020 == 1) & (cleared_2020 == 0) & (cleared_now == 1)
