import numpy as np

from casda import rle


def test_roundtrip_random():
    rng = np.random.default_rng(0)
    for p in (0.01, 0.5, 0.99):
        m = (rng.random((256, 1600)) < p).astype(np.uint8)
        assert np.array_equal(rle.decode(rle.encode(m)), m)


def test_empty():
    m = np.zeros((256, 1600), np.uint8)
    assert rle.encode(m) == ""
    assert not rle.decode("").any()


def test_column_major_one_based():
    # 1-based column-major: 1 = (row 0, col 0), 2 = (row 1, col 0), 257 = (row 0, col 1)
    m = rle.decode("2 1 257 1")
    assert m.shape == (256, 1600) and m.dtype == np.uint8
    assert sorted(zip(*map(list, np.nonzero(m)))) == [(0, 1), (1, 0)]


def test_border_pixels():
    m = np.zeros((256, 1600), np.uint8)
    m[0, 0] = m[255, 1599] = m[255, 0] = m[0, 1] = 1
    assert rle.encode(m) == "1 1 256 2 409600 1"
    assert np.array_equal(rle.decode(rle.encode(m)), m)
