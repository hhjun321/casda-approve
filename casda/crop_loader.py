"""학습 때 쓰는 crop 잘라내기: 원본 → bucket 크기 이미지·힌트·띠·loss 0 영역. CASDA-005가 import."""
import cv2
import numpy as np

from casda import crops, rle

BAND = 8  # 원본 px
TRIES = 5


def row(npz, i):
    """crops_cap*.npz의 i번째 crop."""
    return {k: npz[k][i].item() for k in npz.keys()}


def wide_windows(npz, defect_id):
    """wide_windows.npz에서 결함 하나의 (x0, dark)."""
    i = int(np.flatnonzero(npz["defect_id"] == defect_id)[0])
    s = slice(npz["ptr"][i], npz["ptr"][i + 1])
    return npz["x0"][s], npz["dark"][s]


def _position(crop, dark, rng, wide):
    if crop["wide"]:
        x0, frac = wide
        p = 1 - np.asarray(frac, float)
        return int(x0[rng.choice(len(x0), p=p / p.sum())]), 0
    for _ in range(TRIES):
        x = int(rng.integers(crop["x_min"], crop["x_max"] + 1))
        y = int(rng.integers(crop["y_min"], crop["y_max"] + 1))
        if crops.dark_frac(dark, x, y, crop["win_w"], crop["win_h"]) <= crops.DARK_MAX:
            return x, y
    return (crop["x_min"] + crop["x_max"]) // 2, (crop["y_min"] + crop["y_max"]) // 2


def _band(mask):
    """mask를 BAND px 넓힌 것(mask 포함)."""
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * BAND + 1, 2 * BAND + 1))
    return cv2.dilate(mask, kernel)


def load(crop, image, dark, defects, rng, wide=None):
    """crop: row(). defects: 그 이미지의 결함 전부(tail=low 포함). wide: 넓은 결함의 wide_windows()."""
    x0, y0 = _position(crop, dark, rng, wide)
    w, h = crop["win_w"], crop["win_h"]
    size = crops.BUCKETS[crop["bucket"]]

    def cut(a, interpolation=cv2.INTER_NEAREST):
        return cv2.resize(a[y0:y0 + h, x0:x0 + w], size, interpolation=interpolation)

    same, other = np.zeros(image.shape, np.uint8), np.zeros(image.shape, np.uint8)
    for r in defects.itertuples():
        m = same if r.class_id == crop["class_id"] else other
        m |= rle.decode(r.rle)
    return dict(image=cut(image, cv2.INTER_CUBIC), hint=cut(same).astype(bool),
                ring=cut(_band(same) & (1 - same)).astype(bool), ignore=cut(_band(other)).astype(bool),
                x0=x0, y0=y0, **{k: crop[k] for k in ("class_id", "leaf", "subtype", "bg_group", "z")})
