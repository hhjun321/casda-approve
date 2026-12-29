import numpy as np

from casda import steel_mask


def test_black_left_area():
    rng = np.random.default_rng(0)
    g = rng.integers(80, 180, (256, 1600)).astype(np.uint8)
    g[:, :300] = 0
    d = steel_mask.dark_mask(g)
    assert d.dtype == bool and d.shape == g.shape
    assert 0.17 < d.mean() < 0.19  # 300/1600 = 0.1875
    assert d[:, :290].all() and not d[:, 310:].any()


def test_small_dark_spot_is_opened_away():
    g = np.full((256, 1600), 120, np.uint8)
    g[100:112, 100:112] = 0
    assert not steel_mask.dark_mask(g).any()
