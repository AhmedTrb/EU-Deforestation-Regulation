"""Scale satellite values to model input."""

import numpy as np


def normalise(s2, s1):
    """8 channels in roughly 0..1: six optical bands, VV and VH in dB."""
    return np.concatenate([np.clip(s2 / 0.5, 0, 1), np.clip((s1 + 30) / 30, 0, 1)])
