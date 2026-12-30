"""smoke 출력($CASDA_SMOKE_OUT/stage1)이 contract.md를 만족하는지 검사한다. 변수가 없으면 skip."""
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from casda import cells, rle

if not os.environ.get("CASDA_SMOKE_OUT"):
    pytest.skip("CASDA_SMOKE_OUT 없음", allow_module_level=True)
ROOT = Path(os.environ["CASDA_SMOKE_OUT"]) / "stage1"


def table(name):
    return pd.read_csv(ROOT / name, keep_default_na=False)


def test_defects_csv():
    d = table("defects.csv")
    assert list(d.columns) == ["defect_id", "image_id", "class_id", "x", "y", "w", "h", "area", "rle",
                               "tail", "aspect", "solidity"]
    assert len(d) and d.defect_id.is_unique and set(d.class_id) <= {1, 2, 3, 4}
    assert set(d["tail"]) <= {"none", "low", "high"} and (d.aspect >= 1).all() and (d.solidity > 0).all()
    assert d.defect_id.str.match(r"^.+\.jpg_[1-4]_[1-9]\d*$").all()
    for r in d.iloc[:: max(1, len(d) // 50)].itertuples():
        ys, xs = np.nonzero(rle.decode(r.rle))
        assert (len(xs), xs.min(), ys.min(), np.ptp(xs) + 1, np.ptp(ys) + 1) == (r.area, r.x, r.y, r.w, r.h)


def test_steel_mask_csv():
    s = table("steel_mask.csv")
    assert list(s.columns) == ["image_id", "kind", "dark_rle", "dark_frac"]
    assert s.image_id.is_unique and set(s.kind) == {"defect", "clean"}
    assert s.dark_frac.between(0, 1).all()
    for r in s.iloc[:: max(1, len(s) // 50)].itertuples():
        assert rle.decode(r.dark_rle).mean() == pytest.approx(r.dark_frac)
    assert set(table("defects.csv").image_id) <= set(s[s.kind == "defect"].image_id)


def test_cells_and_edges():
    s = table("steel_mask.csv")
    z = np.load(ROOT / "cells.npz")
    n = len(s)
    assert z["image_id"].tolist() == s.image_id.tolist() and z["kind"].tolist() == s.kind.tolist()
    for key, shape, dtype in (("feats", (n, 100, 5), np.float32), ("dark", (n, 100), np.float32),
                              ("defect", (n, 100), bool), ("keys", (n, 100), np.int16)):
        assert z[key].shape == shape and z[key].dtype == dtype, key
    assert np.isfinite(z["feats"]).all() and z["keys"].min() >= 0 and z["keys"].max() <= 242
    assert not z["defect"][z["kind"] == "clean"].any() and z["defect"][z["kind"] == "defect"].any(axis=1).all()

    e = json.loads((ROOT / "cell_edges.json").read_text(encoding="utf-8"))
    assert e["features"] == cells.FEATURES and list(e["edges"]) == cells.FEATURES
    assert e["source"] == "clean cells with dark < 0.5"
    assert e["n_cells"] == int((z["dark"][z["kind"] == "clean"] < 0.5).sum())
    edges = np.array([e["edges"][f] for f in cells.FEATURES])
    assert np.array_equal(cells.cell_keys(z["feats"], edges), z["keys"])


def test_empty_dist():
    z = np.load(ROOT / "empty_dist.npz")
    d = table("defects.csv")
    assert z["metrics"].tolist() == ["mean", "grad", "lstd", "ks"]
    for c in (1, 2, 3, 4):
        n = min(300, int(((d.class_id == c) & (d["tail"] != "low")).sum()))
        for key in (f"real_c{c}", f"empty_c{c}"):
            assert z[key].shape == (n, 4) and z[key].dtype == np.float32 and np.isfinite(z[key]).all()
        assert z[f"defect_id_c{c}"].shape == (n,) and set(z[f"defect_id_c{c}"]) <= set(d.defect_id)


def test_groups_preview():
    ids = np.load(ROOT / "cells.npz")["image_id"].tolist()
    s = table("groups_preview/summary.csv")
    assert list(s.columns) == ["K", "group", "n_images", "defect_share", "n_c1", "n_c2", "n_c3", "n_c4"]
    for k in (8, 10, 12):
        z = np.load(ROOT / "groups_preview" / f"K{k}.npz")
        assert z["image_id"].tolist() == ids and z["label"].dtype == np.int16
        assert z["label"].shape == (len(ids),) and (ROOT / "groups_preview" / f"K{k}.png").stat().st_size > 0
        assert s[s.K == k].n_images.tolist() == np.bincount(z["label"], minlength=k).tolist()


def test_defect_cells_npz():
    d = table("defects.csv")
    z = np.load(ROOT / "defect_cells.npz")
    assert sorted(z.files) == ["defect_id", "footprint", "ring"]
    assert z["defect_id"].tolist() == d.defect_id.tolist()
    for key in ("footprint", "ring"):
        assert z[key].shape == (len(d), 100) and z[key].dtype == bool
    assert z["footprint"].any(axis=1).all() and not (z["footprint"] & z["ring"]).any()


def test_bg_groups_npz():
    z = np.load(ROOT / "bg_groups.npz")
    k10 = np.load(ROOT / "groups_preview" / "K10.npz")
    assert sorted(z.files) == ["image_id", "label", "label_c1", "label_c2", "label_c3", "label_c4"]
    assert z["image_id"].tolist() == np.load(ROOT / "cells.npz")["image_id"].tolist()
    assert np.array_equal(z["label"], k10["label"]) and z["label"].dtype == np.int16
    d = table("defects.csv")
    for c in (1, 2, 3, 4):
        new = z[f"label_c{c}"]
        has = np.isin(z["image_id"], d[(d.class_id == c) & (d["tail"] != "low")].image_id)
        assert new.shape == z["label"].shape and new.dtype == np.int16
        assert np.array_equal(new >= 0, has) and set(new[has]) <= set(z["label"].tolist())
        n = np.unique(new[has], return_counts=True)[1]
        assert len(n) <= 1 or n.min() >= 30


def test_defect_leaf_and_hierarchy():
    d = table("defects.csv")
    z = np.load(ROOT / "defect_leaf.npz")
    assert sorted(z.files) == ["defect_id", "leaf", "subtype"]
    assert z["defect_id"].tolist() == d.defect_id.tolist()
    assert z["subtype"].shape == z["leaf"].shape == (len(d),)
    assert z["subtype"].dtype == np.int8 and z["leaf"].dtype == np.int16 and set(z["subtype"]) <= {0, 1, 2}
    assert np.array_equal(z["leaf"] == -1, (d["tail"] == "low").to_numpy())

    h = table("hierarchy.csv")
    assert list(h.columns) == ["leaf", "class_id", "bg_group", "subtype", "n_masks", "merged_from"]
    assert h.leaf.tolist() == list(range(len(h)))
    assert set(h.subtype) <= {"linear_scratch", "irregular", "compact_blob"}
    assert h.n_masks.sum() == (z["leaf"] >= 0).sum()
    assert np.bincount(z["leaf"][z["leaf"] >= 0], minlength=len(h)).tolist() == h.n_masks.tolist()
    alone = h.groupby(["class_id", "bg_group"]).leaf.transform("size") == 1
    assert ((h.n_masks >= 20) | alone).all()


def test_subtype_cuts_json():
    cuts = json.loads((ROOT / "subtype_cuts.json").read_text(encoding="utf-8"))
    d = table("defects.csv")
    assert list(cuts) == [str(c) for c in sorted(set(d[d["tail"] != "low"].class_id))]
    for v in cuts.values():
        assert v["aspect"] >= 1 and 0 < v["solidity"] <= 1


def test_summary_json():
    s = json.loads((ROOT / "summary.json").read_text(encoding="utf-8"))
    assert list(s["stages"]) == ["defects", "steel", "cells", "empty", "groups", "hierarchy"]
    for st in s["stages"].values():
        assert {"status", "seconds", "input", "output"} <= set(st)
    assert {"defects", "bounds", "match"} <= set(s["expected_check"]) and "limit" in s["options"]
    assert s["expected_check"]["subtype_cuts"] is None or "match" in s["expected_check"]["subtype_cuts"]
    assert {"groups", "leaves", "merged_leaves"} == set(s["hierarchy"])
