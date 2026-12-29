"""SOP 1단계 9번: class별 실제 결함 / 빈 경우(같은 mask를 clean에 얹음) 지표 분포."""
import cv2
import numpy as np

from casda import paths, rle

METRICS = ["mean", "grad", "lstd", "ks"]
N_MAX = 300
SEED = 42


def metrics(gray, mask):
    """mask 안과 띠(17x17 dilation - mask)의 차이 지표 4개."""
    g = gray.astype(np.float32)
    band = cv2.dilate(mask.astype(np.uint8), np.ones((17, 17), np.uint8)).astype(bool) & ~mask
    grad = np.hypot(cv2.Sobel(g, cv2.CV_32F, 1, 0), cv2.Sobel(g, cv2.CV_32F, 0, 1))
    lstd = np.sqrt(np.maximum(cv2.blur(g * g, (5, 5)) - cv2.blur(g, (5, 5)) ** 2, 0))

    def score(x):
        return abs(x[mask].mean() - x[band].mean()) / (x[band].std() + 1)

    ci, cb = (np.cumsum(np.histogram(g[s], 32, (0, 256))[0]) / s.sum() for s in (mask, band))
    return [score(g), score(grad), score(lstd), np.abs(ci - cb).max()]


def compute(data, defects, clean_ids, n_max=N_MAX, seed=SEED):
    """empty_dist.npz에 담을 배열 dict."""
    if not clean_ids:
        raise ValueError("clean 이미지가 없습니다")
    rng = np.random.default_rng(seed)
    out = {"metrics": np.array(METRICS)}
    for c in (1, 2, 3, 4):
        g = defects[(defects.class_id == c) & (defects["tail"] != "low")]
        g = g.iloc[rng.choice(len(g), min(len(g), n_max), replace=False)]
        real, empty = [], []
        for r in g.itertuples():
            mask = rle.decode(r.rle).astype(bool)
            real.append(metrics(paths.read_gray(data, r.image_id), mask))
            empty.append(metrics(paths.read_gray(data, clean_ids[rng.integers(len(clean_ids))]), mask))
        out[f"real_c{c}"] = np.array(real, np.float32).reshape(-1, len(METRICS))
        out[f"empty_c{c}"] = np.array(empty, np.float32).reshape(-1, len(METRICS))
        out[f"defect_id_c{c}"] = np.array(g.defect_id.tolist(), str)
    return out
