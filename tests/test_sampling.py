import numpy as np
import pytest

from casda import sampling


def test_sqrt_class_share_and_inverse_k():
    cls = np.array([1] * 4 + [3] * 16)
    k = np.ones(20, int)
    k[:2] = 2
    w = sampling.weights(cls, np.array(["train"] * 20), np.ones(20, bool), k)
    assert w.dtype == np.float32 and w.sum() == pytest.approx(1)
    assert w[cls == 1].sum() == pytest.approx(1 / 3) and w[cls == 3].sum() == pytest.approx(2 / 3)
    assert w[2] == pytest.approx(2 * w[0])


def test_val_and_dropped_get_zero():
    cls = np.array([1, 1, 1, 2, 2])
    split = np.array(["train", "val", "train", "val", "val"])
    keep = np.array([True, True, False, True, True])
    w = sampling.weights(cls, split, keep, np.ones(5, int))
    assert w.tolist() == [1, 0, 0, 0, 0]
