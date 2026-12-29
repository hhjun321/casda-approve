"""SOP 1단계 6~8·10번: 결함별 셀, bg 그룹 확정, subtype, leaf."""
import numpy as np

from casda.cells import CELL
from casda.groups import histograms

N_ROWS, N_COLS = 4, 25
MIN_GROUP_IMAGES = 30
CLASSES = (1, 2, 3, 4)


def _span(lo, hi, n):
    """(결함 수, n) bool: lo <= i <= hi."""
    i = np.arange(n)
    return (i >= lo[:, None]) & (i <= hi[:, None])


def defect_cells(defects):
    """(footprint, ring) (N,100) bool. 셀 순서는 행 우선 r*25+c."""
    x, y, w, h = (defects[k].to_numpy() for k in ("x", "y", "w", "h"))
    r0, r1, c0, c1 = y // CELL, (y + h - 1) // CELL, x // CELL, (x + w - 1) // CELL

    def grid(k):
        rows = _span(r0 - k, r1 + k, N_ROWS)
        cols = _span(c0 - k, c1 + k, N_COLS)
        return (rows[:, :, None] & cols[:, None, :]).reshape(len(x), N_ROWS * N_COLS)

    footprint = grid(0)
    return footprint, grid(1) & ~footprint


def final_groups(cells, label, defects):
    """{class_id: (M,) int16}. class 결함 이미지가 30장 미만인 그룹은 중심이 가장 가까운 그룹에 합친다."""
    X = np.sqrt(histograms(cells["keys"], cells["dark"], cells["defect"]))
    center = {g: X[label == g].mean(axis=0) for g in np.unique(label)}
    kept = defects[defects["tail"] != "low"]
    out = {}
    for c in CLASSES:
        has = np.isin(cells["image_id"], kept[kept.class_id == c].image_id)
        new = np.where(has, label, -1).astype(np.int16)
        while True:
            g, n = np.unique(new[has], return_counts=True)
            if len(g) < 2 or n.min() >= MIN_GROUP_IMAGES:
                break
            small = g[n.argmin()]
            target = min((o for o in g if o != small), key=lambda o: np.linalg.norm(center[o] - center[small]))
            new[new == small] = target
        out[c] = new
    return out
