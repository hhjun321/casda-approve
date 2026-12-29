"""SOP 1단계 1·2번: 8-연결 연결성분, class별 크기 꼬리, aspect·solidity."""
import cv2
import numpy as np
import pandas as pd
from skimage.measure import regionprops

from casda import paths, rle

COLUMNS = ["defect_id", "image_id", "class_id", "x", "y", "w", "h", "area", "rle", "tail", "aspect", "solidity"]
TAIL_SIGMA = 2.5


def components(mask):
    n, lab, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8), connectivity=8)
    out = []
    for k in range(1, n):
        x, y, w, h, area = (int(v) for v in stats[k])
        comp = lab == k
        p = regionprops(comp[y:y + h, x:x + w].astype(np.uint8))[0]
        major, minor = p.axis_major_length, p.axis_minor_length
        aspect = major / minor if minor > 0 else major
        out.append(dict(k=k, x=x, y=y, w=w, h=h, area=area, rle=rle.encode(comp),
                        aspect=max(1.0, float(aspect)), solidity=float(p.solidity)))
    return out


def mark_tails(df):
    """df에 tail 컬럼을 넣고 {class_id: (하한, 상한)} 면적 기준을 돌려준다."""
    df["tail"] = "none"
    bounds = {}
    for c, g in df.groupby("class_id"):
        lg = np.log10(g.area.astype(float))
        mu, sd = lg.mean(), lg.std(ddof=1)
        lo, hi = 10 ** (mu - TAIL_SIGMA * sd), 10 ** (mu + TAIL_SIGMA * sd)
        df.loc[g.index[g.area < lo], "tail"] = "low"
        df.loc[g.index[g.area > hi], "tail"] = "high"
        bounds[int(c)] = (float(lo), float(hi))
    return bounds


def extract(data, split, limit=None):
    """(defects DataFrame, class별 면적 기준). limit: 결함 이미지 앞 N장."""
    table = paths.train_table(data, split)
    keep = set(paths.image_lists(data, split, limit)[0]) if limit else set(table.ImageId)
    rows = []
    for r in table[table.ImageId.isin(keep)].sort_values(["ImageId", "ClassId"]).itertuples():
        for c in components(rle.decode(r.EncodedPixels)):
            rows.append(dict(defect_id=f"{r.ImageId}_{r.ClassId}_{c.pop('k')}",
                             image_id=r.ImageId, class_id=int(r.ClassId), **c))
    df = pd.DataFrame(rows, columns=[c for c in COLUMNS if c != "tail"])
    bounds = mark_tails(df)
    return df[COLUMNS], bounds
