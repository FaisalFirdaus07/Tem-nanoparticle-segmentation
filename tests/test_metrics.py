"""DICE, IoU and Hausdorff distance against hand-computed values and SciPy's reference."""

import numpy as np
import pytest
from scipy.spatial.distance import directed_hausdorff

import segment_nanoparticles as sn


def square(h, w, y0, y1, x0, x1):
    m = np.zeros((h, w), np.uint8)
    m[y0:y1, x0:x1] = 255
    return m


def test_identical_masks_score_perfectly():
    m = square(20, 20, 5, 15, 5, 15)
    assert sn.calc_dice(m, m) == 1.0
    assert sn.calc_iou(m, m) == 1.0
    assert sn.calc_hausdorff(m, m) == 0.0


def test_half_overlap():
    a = square(20, 20, 0, 10, 0, 10)  # 100 px
    b = square(20, 20, 0, 10, 5, 15)  # 100 px, 50 px shared
    assert sn.calc_dice(a, b) == pytest.approx(2 * 50 / 200)
    assert sn.calc_iou(a, b) == pytest.approx(50 / 150)


def test_disjoint_and_empty_masks():
    a = square(20, 20, 0, 5, 0, 5)
    b = square(20, 20, 10, 15, 10, 15)
    empty = np.zeros((20, 20), np.uint8)
    assert sn.calc_dice(a, b) == 0.0
    assert sn.calc_iou(a, b) == 0.0
    assert sn.calc_dice(empty, empty) == 1.0
    assert sn.calc_hausdorff(empty, empty) == 0.0
    assert sn.calc_hausdorff(a, empty) == float("inf")


@pytest.mark.parametrize("seed", range(5))
def test_hausdorff_matches_scipy(seed):
    """The distance-transform version equals the pairwise definition used by the course script."""
    rng = np.random.default_rng(seed)
    a = (rng.random((40, 50)) > 0.9).astype(np.uint8) * 255
    b = (rng.random((40, 50)) > 0.9).astype(np.uint8) * 255
    pa, pb = np.column_stack(np.where(a > 0)), np.column_stack(np.where(b > 0))
    expected = max(directed_hausdorff(pa, pb)[0], directed_hausdorff(pb, pa)[0])
    assert sn.calc_hausdorff(a, b) == pytest.approx(expected)
