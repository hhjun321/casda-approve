"""SOP 1단계 6~8·10번: 결함별 셀, bg 그룹 확정, subtype, leaf."""
import numpy as np
import pandas as pd
from skimage.filters import threshold_otsu

from casda.cells import CELL
from casda.groups import histograms

N_ROWS, N_COLS = 4, 25
MIN_GROUP_IMAGES = 30
CLASSES = (1, 2, 3, 4)
MIN_LEAF_MASKS = 20
SUBTYPES = ("linear_scratch", "irregular", "compact_blob")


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


def subtypes(defects):
    """((N,) int8, {class: {aspect, solidity}}). 기준값은 tail != low에서 구하고 판정은 전부 한다."""
    kept = defects[defects["tail"] != "low"]
    out = np.full(len(defects), SUBTYPES.index("compact_blob"), np.int8)
    cuts = {}
    for c, g in kept.groupby("class_id"):
        aspect = float(np.exp(threshold_otsu(np.log(g.aspect.to_numpy(float)))))
        solidity = float(threshold_otsu(g.solidity.to_numpy(float)))
        cuts[str(c)] = dict(aspect=aspect, solidity=solidity)
        sel = (defects.class_id == c).to_numpy()
        out[sel & (defects.solidity < solidity).to_numpy()] = SUBTYPES.index("irregular")
        out[sel & (defects.aspect > aspect).to_numpy()] = SUBTYPES.index("linear_scratch")
    return out, cuts


def _merge_small(feats, sub, idx):
    """idx 결함들을 subtype별 leaf로 나누고 20개 미만을 특징 중심이 가장 가까운 leaf에 합친다."""
    parts = {int(s): idx[sub[idx] == s] for s in np.unique(sub[idx])}
    clusters = [([s], m) for s, m in parts.items()]
    while len(clusters) > 1:
        small = min(range(len(clusters)), key=lambda i: len(clusters[i][1]))
        if len(clusters[small][1]) >= MIN_LEAF_MASKS:
            break
        names, members = clusters.pop(small)
        center = feats[members].mean(axis=0)
        t = min(range(len(clusters)), key=lambda i: np.linalg.norm(feats[clusters[i][1]].mean(axis=0) - center))
        clusters[t] = (clusters[t][0] + names, np.concatenate([clusters[t][1], members]))
    out = [(max(sorted(names), key=lambda s: len(parts[s])), sorted(names), members) for names, members in clusters]
    return sorted(out, key=lambda x: x[0])


def leaves(defects, subtype, image_id, bg):
    """((N,) int16 leaf, hierarchy DataFrame). bg = final_groups 결과, image_id = 그 배열의 순서."""
    cls = defects.class_id.to_numpy()
    kept = (defects["tail"] != "low").to_numpy()
    pos = pd.Index(image_id).get_indexer(defects.image_id)
    if (pos < 0).any():
        raise ValueError("defects.csv에 cells.npz에 없는 이미지가 있습니다")
    group = np.full(len(defects), -1)
    feats = np.stack([np.log(defects.aspect.to_numpy(float)), defects.solidity.to_numpy(float)], axis=1)
    for c in CLASSES:
        sel = kept & (cls == c)
        group[sel] = bg[c][pos[sel]]
        if sel.any():
            sd = feats[sel].std(axis=0)
            feats[sel] = (feats[sel] - feats[sel].mean(axis=0)) / np.where(sd > 0, sd, 1)
    leaf = np.full(len(defects), -1, np.int16)
    rows = []
    for c, g in sorted(set(zip(cls[kept].tolist(), group[kept].tolist()))):
        for rep, names, members in _merge_small(feats, subtype, np.flatnonzero(kept & (cls == c) & (group == g))):
            leaf[members] = len(rows)
            merged = ";".join(f"c{c}_g{g}_{SUBTYPES[s]}" for s in names) if len(names) > 1 else ""
            rows.append(dict(leaf=len(rows), class_id=c, bg_group=g, subtype=SUBTYPES[rep],
                             n_masks=len(members), merged_from=merged))
    columns = ["leaf", "class_id", "bg_group", "subtype", "n_masks", "merged_from"]
    return leaf, pd.DataFrame(rows, columns=columns)
