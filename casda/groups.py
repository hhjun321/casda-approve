"""SOP 1단계 6번 앞부분: bg 그룹 K 후보 KMeans와 샘플 그림."""
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans

from casda import paths
from casda.cells import DARK_CELL

KS = (8, 10, 12)
N_KEYS = 243
SEED = 42
N_SAMPLE = 4
TILE_W, TILE_H, HEAD_W = 400, 64, 200


def histograms(keys, dark, defect):
    """이미지별 셀 키 히스토그램(검은/결함 셀 제외, 합 1). (N,243)."""
    out = np.zeros((len(keys), N_KEYS))
    for i, sel in enumerate((dark < DARK_CELL) & ~defect):
        h = np.bincount(keys[i][sel], minlength=N_KEYS)
        out[i] = h / max(h.sum(), 1)
    return out


def _preview_row(data, ids, kind, members, head, rng):
    tiles = [np.full((TILE_H, HEAD_W), 0, np.uint8)]
    for n, text in enumerate(head):
        cv2.putText(tiles[0], text, (4, 18 + 20 * n), cv2.FONT_HERSHEY_SIMPLEX, 0.45, 255, 1)
    for name in ("clean", "defect"):
        pool = members[kind[members] == name]
        pick = rng.choice(pool, min(N_SAMPLE, len(pool)), replace=False)
        tiles += [cv2.resize(paths.read_gray(data, ids[i]), (TILE_W, TILE_H)) for i in pick]
        tiles += [np.zeros((TILE_H, TILE_W), np.uint8)] * (N_SAMPLE - len(pick))  # 모자라면 빈 칸
    return np.hstack(tiles)


def compute(data, cells, defects, out_dir):
    """K{k}.png, K{k}.npz, summary.csv를 쓴다. summary.csv를 마지막에 써서 완료 표시로 쓴다."""
    out_dir = Path(out_dir)
    ids, kind = cells["image_id"], cells["kind"]
    X = np.sqrt(histograms(cells["keys"], cells["dark"], cells["defect"]))
    kept = defects[defects["tail"] != "low"]
    has_class = {c: np.isin(ids, kept[kept.class_id == c].image_id) for c in (1, 2, 3, 4)}
    rows = []
    for k in KS:
        label = KMeans(k, n_init=10, random_state=SEED).fit_predict(X).astype(np.int16)
        with paths.atomic(out_dir / f"K{k}.npz") as tmp:
            np.savez(tmp, image_id=ids, label=label)
        rng = np.random.default_rng(SEED)
        strips = []
        for g in range(k):
            members = np.flatnonzero(label == g)
            share = float((kind[members] == "defect").mean()) if len(members) else 0.0
            rows.append(dict(K=k, group=g, n_images=len(members), defect_share=share,
                             **{f"n_c{c}": int(has_class[c][members].sum()) for c in has_class}))
            head = [f"g{g} n={len(members)}", f"defect={share:.2f}"]
            strips.append(_preview_row(data, ids, kind, members, head, rng))
        with paths.atomic(out_dir / f"K{k}.png") as tmp:
            if not cv2.imwrite(str(tmp), np.vstack(strips)):
                raise OSError(f"그림 저장 실패: {tmp}")
    with paths.atomic(out_dir / "summary.csv") as tmp:
        pd.DataFrame(rows).to_csv(tmp, index=False)
