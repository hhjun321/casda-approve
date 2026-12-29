"""SOP 1단계 5번: 64px 셀 특징, clean 3분위 기준값, 셀 키."""
from multiprocessing import Pool
from typing import Dict

import cv2
import numpy as np
from skimage.feature import local_binary_pattern

from casda import paths, rle, steel_mask

CELL = 64
FEATURES = ["local_variance", "edge_density", "texture_entropy", "frequency_energy", "orientation_consistency"]
DARK_CELL = 0.5


# AROMA scripts/distribution_profiling.py:213 그대로 (수정 금지)
def _extract_context_features(patch: np.ndarray) -> Dict[str, float]:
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


def image_cells(gray, defect):
    """(feats (100,5), dark (100,), defect (100,)). 셀 순서는 행 우선 i*25+j."""
    dm = steel_mask.dark_mask(gray)
    feats, dark, occ = [], [], []
    for y in range(0, gray.shape[0], CELL):
        for x in range(0, gray.shape[1], CELL):
            win = np.s_[y:y + CELL, x:x + CELL]
            f = _extract_context_features(gray[win])
            feats.append([f[n] for n in FEATURES])
            dark.append(dm[win].mean())
            occ.append(defect[win].any())
    return np.array(feats, np.float32), np.array(dark, np.float32), np.array(occ, bool)


def _work(job):
    data, image_id, rles = job
    gray = paths.read_gray(data, image_id)
    defect = np.zeros(gray.shape, bool)
    for r in rles:
        defect |= rle.decode(r, *gray.shape).astype(bool)
    return image_cells(gray, defect)


def compute(data, image_ids, rles_by_image, workers=None):
    """(feats (N,100,5), dark (N,100), defect (N,100)). 순서는 image_ids와 같다."""
    jobs = [(data, i, rles_by_image.get(i, [])) for i in image_ids]
    with Pool(workers) as pool:
        res = pool.map(_work, jobs, chunksize=8)
    return tuple(np.stack(a) for a in zip(*res))


def tertile_edges(feats, dark):
    """검은 비율 < 0.5인 셀의 특징별 33.33·66.67 백분위 (5,2)와 사용한 셀 수."""
    sel = feats[dark < DARK_CELL].astype(np.float64)
    return np.percentile(sel, [100 / 3, 200 / 3], axis=0).T, len(sel)


def cell_keys(feats, edges):
    """키 = sum d_f * 3^(4-f), 0..242."""
    key = np.zeros(feats.shape[:-1], np.int16)
    for f in range(len(FEATURES)):
        key = key * 3 + np.digitize(feats[..., f], edges[f]).astype(np.int16)
    return key
