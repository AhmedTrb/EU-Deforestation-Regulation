import numpy as np
import pytest

from eudr.eval.segmentation import PixelScores, converted_after_2020, ndvi_score


def test_scores_ignore_255_and_match_hand_count():
    scores = PixelScores()
    scores.add(np.array([0.9, 0.8, 0.7, 0.2, 0.1, 0.9]), np.array([1, 1, 0, 1, 0, 255]))

    found = scores.at(0.5)

    assert found["pixels"] == 5
    assert found["precision"] == pytest.approx(2 / 3)
    assert found["recall"] == pytest.approx(2 / 3)
    assert found["iou"] == pytest.approx(2 / 4)


def test_false_positive_rate_at_recall():
    scores = PixelScores()
    scores.add(np.array([0.9, 0.5, 0.7, 0.1]), np.array([1, 1, 0, 0]))
    assert scores.fpr_at_recall(0.5) == 0.0
    assert scores.fpr_at_recall(1.0) == 0.5


def test_bare_soil_scores_higher_than_forest():
    image = np.zeros((6, 1, 2))
    image[2], image[3] = [[0.02, 0.3]], [[0.6, 0.35]]  # red, NIR: forest, then soil
    forest, soil = ndvi_score(image)[0]
    assert soil > forest


def test_conversion_needs_forest_in_2020_and_a_new_clearing():
    before, now, forest = np.array([[0, 1, 0, 0], [1, 1, 1, 0], [1, 1, 0, 1]])
    assert converted_after_2020(before, now, forest).tolist() == [True, False, False, False]
