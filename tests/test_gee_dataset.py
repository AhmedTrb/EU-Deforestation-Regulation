import numpy as np

from eudr.io.gee_dataset import IGNORE, NODATA, split_of, to_chip


def test_to_chip_label_rules():
    s = np.zeros((18, 64, 64), "float32")
    s[16] = 1  # forest in 2020
    s[17, 10:40, 10:40] = 23  # cleared after the cut-off
    s[17, 50:, :10] = 15  # old loss
    s[16, :, 60:] = 0  # not forest
    s[0, 0, 0] = NODATA  # cloud gap
    x, y = to_chip(s)
    assert x.shape == (16, 64, 64) and y[25, 25] == 1 and y[5, 30] == 0
    assert y[60, 5] == y[5, 62] == y[0, 0] == y[10, 10] == IGNORE


def test_split_is_stable_per_block():
    assert split_of(-52.01, -6.51) == split_of(-52.02, -6.52)
