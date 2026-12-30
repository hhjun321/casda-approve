"""SOP 2단계 8번, S5: class별 이미지 단위 검증 분리."""
import numpy as np
import pandas as pd

MIN_VAL = 15
VAL_PERCENT = 5
SEED = 42


def split(defects):
    """(image_id, class_basis, split). 대상: 중심 결함(tail != low)이 있는 이미지."""
    count = defects[defects["tail"] != "low"].groupby(["image_id", "class_id"]).size().unstack(fill_value=0)
    basis = count.idxmax(axis=1)  # 동률이면 앞 열 = 작은 class
    out = pd.DataFrame(dict(image_id=basis.index, class_basis=basis.to_numpy(), split="train"))
    rng = np.random.default_rng(SEED)
    for _, g in out.groupby("class_basis"):
        n = min(len(g), max(MIN_VAL, -(-len(g) * VAL_PERCENT // 100)))
        out.loc[rng.choice(g.index, n, replace=False), "split"] = "val"
    return out
