import cv2
import numpy as np
import pytest
from skimage.feature import local_binary_pattern

from casda import cells


# AROMA scripts/distribution_profiling.py:213 원문 복사 (대조용, 고치지 않는다)
def _extract_context_features(patch):
    """Compute 5 physical context descriptors from a uint8 grayscale patch."""
    p = patch.astype(np.float64)

    # 1. Local variance
    local_variance = float(np.var(p))

    # 2. Edge density: mean Sobel magnitude
    sx = cv2.Sobel(p, cv2.CV_64F, 1, 0, ksize=3)
    sy = cv2.Sobel(p, cv2.CV_64F, 0, 1, ksize=3)
    mag = np.sqrt(sx ** 2 + sy ** 2)
    edge_density = float(mag.mean())

    # 3. Texture entropy: LBP P=8 R=1 uniform, 10-bin histogram
    lbp = local_binary_pattern(patch, P=8, R=1, method="uniform")
    counts_lbp, _ = np.histogram(lbp.ravel(), bins=10)
    p_lbp = counts_lbp / (counts_lbp.sum() + 1e-6) + 1e-12
    texture_entropy = float(-np.sum(p_lbp * np.log2(p_lbp)))

    # 4. Frequency energy: ratio of high-frequency (outer 75% radius) FFT energy
    fft_mag = np.abs(np.fft.fft2(p))
    fft_mag = np.fft.fftshift(fft_mag)
    hf, wf = fft_mag.shape
    cy, cx = hf // 2, wf // 2
    r = min(hf, wf) // 4                   # low-frequency radius threshold
    Y, X = np.ogrid[:hf, :wf]
    lf_mask = (Y - cy) ** 2 + (X - cx) ** 2 <= r ** 2
    frequency_energy = float(fft_mag[~lf_mask].sum() / (fft_mag.sum() + 1e-10))

    # 5. Orientation consistency: gradient direction entropy (low = more consistent)
    angles = np.arctan2(sy, sx)
    hist_a, _ = np.histogram(angles, bins=18, range=(-np.pi, np.pi))
    p_a = hist_a / (hist_a.sum() + 1e-6) + 1e-12
    orientation_consistency = float(-np.sum(p_a * np.log2(p_a)))

    return {
        "local_variance": local_variance,
        "edge_density": edge_density,
        "texture_entropy": texture_entropy,
        "frequency_energy": frequency_energy,
        "orientation_consistency": orientation_consistency,
    }


def image():
    rng = np.random.default_rng(0)
    g = cv2.GaussianBlur(rng.integers(0, 256, (256, 1600)).astype(np.uint8), (5, 5), 1)
    g[:, :100] = 0
    return g


def test_features_match_aroma():
    g = image()
    defect = np.zeros(g.shape, bool)
    feats, dark, occ = cells.image_cells(g, defect)
    assert feats.shape == (100, 5) and feats.dtype == np.float32
    for i in range(4):
        for j in range(25):
            ref = _extract_context_features(g[i * 64:(i + 1) * 64, j * 64:(j + 1) * 64])
            assert feats[i * 25 + j] == pytest.approx([ref[n] for n in cells.FEATURES], rel=1e-6)


def test_dark_and_defect_per_cell():
    g = image()
    defect = np.zeros(g.shape, bool)
    defect[64, 128] = True  # row 1, col 2
    _, dark, occ = cells.image_cells(g, defect)
    assert dark.shape == occ.shape == (100,) and dark.dtype == np.float32 and occ.dtype == bool
    assert np.flatnonzero(occ).tolist() == [27]
    assert dark[0] == 1.0 and dark[5] == 0.0


def test_edges_use_non_dark_cells():
    feats = np.zeros((10, 100, 5), np.float32)
    feats[:] = np.arange(100)[None, :, None]
    dark = np.zeros((10, 100), np.float32)
    dark[:, 50:] = 0.5  # 0.5 이상은 제외
    edges, n = cells.tertile_edges(feats, dark)
    assert n == 500 and edges.shape == (5, 2)
    assert edges[0] == pytest.approx(np.percentile(np.tile(np.arange(50), 10), [100 / 3, 200 / 3]))


def test_keys_range_and_order():
    edges = np.tile([1.0, 2.0], (5, 1))
    f = np.array([[0, 0, 0, 0, 0], [3, 3, 3, 3, 3], [3, 0, 0, 0, 0], [0, 0, 0, 0, 1.5]], np.float32)
    keys = cells.cell_keys(f, edges)
    assert keys.tolist() == [0, 242, 162, 1] and keys.dtype == np.int16
    assert cells.cell_keys(f.reshape(2, 2, 5), edges).shape == (2, 2)
