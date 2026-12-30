import numpy as np
import pandas as pd
import pytest

from casda import crop_loader, crops, rle

DARK0 = np.zeros((256, 1600), bool)
IMAGE = np.full((256, 1600), 100, np.uint8)


def box(x, y, w, h):
    m = np.zeros((256, 1600), bool)
    m[y:y + h, x:x + w] = True
    return m


def defects(*rows):
    return pd.DataFrame([dict(class_id=c, rle=rle.encode(box(*b))) for c, b in rows])


def crop(x, y, w, h, cap=4, class_id=3):
    return dict(class_id=class_id, leaf=7, subtype=2, bg_group=5, **crops.geometry(x, y, w, h, cap))


class Rng:
    """정해진 값을 차례로 돌려주고 호출을 센다."""

    def __init__(self, *values):
        self.values, self.calls = list(values), 0

    def integers(self, lo, hi):
        self.calls += 1
        v = self.values.pop(0) if self.values else lo
        assert lo <= v < hi
        return v


def test_output_is_bucket_size_and_prompt_values():
    out = crop_loader.load(crop(700, 100, 200, 40), IMAGE, DARK0, defects((3, (700, 100, 200, 40))),
                           np.random.default_rng(0))
    for key in ("image", "hint", "ring", "ignore"):
        assert out[key].shape == (256, 512), key  # bucket 5 = (512, 256)
    assert (out["class_id"], out["leaf"], out["subtype"], out["bg_group"]) == (3, 7, 2, 5)
    assert out["z"] == pytest.approx(512 / 232)


def test_hint_same_class_only_and_not_dilated():
    c = crop(700, 100, 20, 20)  # z=4, 창 128x128
    d = defects((3, (700, 100, 20, 20)), (3, (730, 100, 10, 10)), (1, (660, 100, 10, 10)))
    out = crop_loader.load(c, IMAGE, DARK0, d, Rng(c["x_min"], c["y_min"]))
    x0, y0 = out["x0"], out["y0"]
    want = (box(700, 100, 20, 20) | box(730, 100, 10, 10))[y0:y0 + 128, x0:x0 + 128]
    assert np.array_equal(out["hint"], want.repeat(4, 0).repeat(4, 1))
    ring = out["ring"]
    assert ring.any() and not (ring & out["hint"]).any()
    assert ring[(100 - y0) * 4, (700 - 8 - x0) * 4] and not ring[(100 - y0) * 4, (700 - 9 - x0) * 4]


def test_other_class_and_band_is_ignored():
    c = crop(700, 100, 20, 20)
    d = defects((3, (700, 100, 20, 20)), (1, (650, 100, 10, 10)))
    out = crop_loader.load(c, IMAGE, DARK0, d, Rng(c["x_min"], c["y_min"]))
    x0, y0 = out["x0"], out["y0"]
    y, at = (105 - y0) * 4, lambda x: (x - x0) * 4
    assert out["ignore"][y, at(655)] and not out["hint"][y, at(655)]
    assert x0 == 592 and out["ignore"][y, at(667)] and not out["ignore"][y, at(668)]  # 띠 8px
    assert not out["ignore"][y, at(710)]


def test_band_from_defect_outside_window():
    c = crop(700, 100, 20, 20)
    d = defects((3, (700, 100, 20, 20)), (1, (582, 100, 5, 5)))  # 창(x0=592) 밖 5px
    out = crop_loader.load(c, IMAGE, DARK0, d, Rng(c["x_min"], c["y_min"]))
    assert out["ignore"][(102 - out["y0"]) * 4, 0]


def test_dark_redraw_then_center():
    c = crop(700, 100, 20, 20)
    dark = DARK0.copy()
    dark[:, :620] = True  # x_min 창은 검고, 가운데 창은 괜찮다
    d = defects((3, (700, 100, 20, 20)))
    ok = c["x_max"]
    rng = Rng(c["x_min"], c["y_min"], ok, c["y_min"])
    assert crop_loader.load(c, IMAGE, dark, d, rng)["x0"] == ok and rng.calls == 4
    rng = Rng(*[c["x_min"], c["y_min"]] * 5)
    out = crop_loader.load(c, IMAGE, dark, d, rng)
    assert rng.calls == 10
    assert (out["x0"], out["y0"]) == ((c["x_min"] + c["x_max"]) // 2, (c["y_min"] + c["y_max"]) // 2)


def test_wide_candidates_weighted():
    c = crop(100, 100, 400, 20)
    wide = (np.array([64, 128], np.int16), np.array([0.0, 0.1], np.float32))
    seen = {}

    class Pick:
        def choice(self, n, p):
            seen.update(n=n, p=p)
            return 1

    out = crop_loader.load(c, IMAGE, DARK0, defects((3, (100, 100, 400, 20))), Pick(), wide)
    assert (out["x0"], out["y0"]) == (128, 0) and out["image"].shape == (512, 512)
    assert seen["n"] == 2 and seen["p"] == pytest.approx([1 / 1.9, 0.9 / 1.9])


def test_row_and_wide_windows():
    z = dict(defect_id=np.array(["a", "b"]), z=np.array([2, 4], np.float32))
    assert crop_loader.row(z, 1) == dict(defect_id="b", z=4)
    w = dict(defect_id=np.array(["a", "b"]), ptr=np.array([0, 1, 3]), x0=np.array([0, 64, 128]),
             dark=np.array([0.0, 0.05, 0.1]))
    x0, dark = crop_loader.wide_windows(w, "b")
    assert x0.tolist() == [64, 128] and dark.tolist() == [0.05, 0.1]
