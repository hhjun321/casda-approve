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


def test_summary_json():
    s = json.loads((ROOT / "summary.json").read_text(encoding="utf-8"))
    assert list(s["stages"]) == ["defects", "steel", "cells", "empty", "groups"]
    for st in s["stages"].values():
        assert {"status", "seconds", "input", "output"} <= set(st)
    assert {"defects", "bounds", "match"} <= set(s["expected_check"]) and "limit" in s["options"]
