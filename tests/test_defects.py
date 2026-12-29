import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from casda import defects, paths, rle


def blank():
    return np.zeros((256, 1600), np.uint8)


def test_diagonal_touch_is_one_component():
    m = blank()
    m[10:20, 10:20] = 1
    m[20:30, 20:30] = 1
    (c,) = defects.components(m)
    assert (c["k"], c["x"], c["y"], c["w"], c["h"], c["area"]) == (1, 10, 10, 20, 20, 200)
    assert np.array_equal(rle.decode(c["rle"]), m)


def test_separate_blobs_are_two_components():
    m = blank()
    m[10:20, 10:20] = 1
    m[50:60, 500:540] = 1
    cs = defects.components(m)
    assert [c["k"] for c in cs] == [1, 2]
    assert sorted(c["area"] for c in cs) == [100, 400]
    assert np.array_equal(sum(rle.decode(c["rle"]) for c in cs), m)


def test_shape_features():
    m = blank()
    m[100:110, 100:140] = 1  # 10x40 rectangle
    m[5, 5:25] = 1           # 1px line: minor axis 0 -> aspect = major
    m[200, 1000] = 1         # single pixel
    cs = {c["area"]: c for c in defects.components(m)}
    line, rect, dot = cs[20], cs[400], cs[1]
    assert rect["aspect"] == pytest.approx(4.0, rel=0.02)
    assert rect["solidity"] == pytest.approx(1.0)
    assert line["aspect"] > 20
    assert dot["aspect"] == 1.0


def test_tail_marks_extremes_per_class():
    rng = np.random.default_rng(0)
    frames = []
    for c, mu in ((1, 3.0), (2, 4.0)):
        area = list(10 ** rng.normal(mu, 0.1, 500)) + [10 ** (mu - 1), 10 ** (mu + 1)]
        frames.append(pd.DataFrame({"class_id": c, "area": area}))
    df = pd.concat(frames, ignore_index=True)
    bounds = defects.mark_tails(df)
    for c, mu in ((1, 3.0), (2, 4.0)):
        g = df[df.class_id == c]
        assert g["tail"].iloc[-2:].tolist() == ["low", "high"]
        assert (g["tail"] == "none").mean() > 0.95
        lo, hi = bounds[c]
        lg = np.log10(g.area)
        assert lo == pytest.approx(10 ** (lg.mean() - 2.5 * lg.std(ddof=1)))
        assert hi == pytest.approx(10 ** (lg.mean() + 2.5 * lg.std(ddof=1)))


def test_extract_uses_train_split_only(tmp_path):
    m = blank()
    m[10:30, 10:30] = 1
    r = rle.encode(m)
    pd.DataFrame({"ImageId": ["a.jpg", "b.jpg", "c.jpg"], "ClassId": [1, 2, 3], "EncodedPixels": [r, r, r]}
                 ).to_csv(tmp_path / "train.csv", index=False)
    (tmp_path / "split.csv").write_text("# comment\n#\nImageId,Split\na.jpg,train\nb.jpg,val\nc.jpg,test\n")
    df, _ = defects.extract(tmp_path, tmp_path / "split.csv")
    assert df.defect_id.tolist() == ["a.jpg_1_1"]
    assert list(df.columns) == ["defect_id", "image_id", "class_id", "x", "y", "w", "h", "area", "rle",
                                "tail", "aspect", "solidity"]


def test_missing_env_names_the_variable(monkeypatch):
    monkeypatch.delenv("SPLIT", raising=False)
    with pytest.raises(SystemExit, match="SPLIT"):
        paths.env("SPLIT")


def test_tail_compares_with_unrounded_bound(monkeypatch):
    monkeypatch.setattr(defects, "TAIL_SIGMA", 0.0)  # 하한 = 기하평균 97.33
    df = pd.DataFrame({"class_id": 3, "area": [97, 97, 98]})
    defects.mark_tails(df)
    assert df["tail"].tolist() == ["low", "low", "high"]


def script():
    path = Path(__file__).resolve().parents[1] / "scripts" / "stage1_prepare.py"
    spec = importlib.util.spec_from_file_location("stage1_prepare", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_expected_values():
    m = script()
    assert m.EXPECTED_COUNT == {1: 2071, 2: 218, 3: 9993, 4: 1324}
    assert m.EXPECTED_LOW == {1: 171.1, 2: 413.1, 3: 97.1, 4: 141.6}


def test_expected_check_tolerance(tmp_path, monkeypatch):
    m = script()
    pd.DataFrame({"class_id": [1, 1], "area": [100, 100], "tail": ["none", "none"]}
                 ).to_csv(tmp_path / "defects.csv", index=False)
    monkeypatch.setattr(m, "EXPECTED_COUNT", {1: 2})
    for low, match in ((100.05, True), (100.2, False)):
        monkeypatch.setattr(m, "EXPECTED_LOW", {1: low})
        assert m.expected_check(tmp_path, None)["match"] is match
