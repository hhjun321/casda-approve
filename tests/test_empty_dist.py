import cv2
import numpy as np
import pandas as pd

from casda import empty_dist, rle


def make(tmp_path, n=6):
    rng = np.random.default_rng(0)
    (tmp_path / "train_images").mkdir()
    rows, clean = [], []
    for i in range(n):
        g = rng.normal(100, 4, (256, 1600)).clip(0, 255).astype(np.uint8)
        clean.append(f"c{i}.jpg")
        cv2.imwrite(str(tmp_path / "train_images" / clean[-1]), g)
        m = np.zeros(g.shape, np.uint8)
        m[50 + i:90 + i, 200:260] = 1
        d = g.copy()
        d[m == 1] = rng.integers(150, 250, int(m.sum()))
        cv2.imwrite(str(tmp_path / "train_images" / f"d{i}.jpg"), d)
        for c in (1, 2, 3, 4):
            rows.append(dict(defect_id=f"d{i}.jpg_{c}_1", image_id=f"d{i}.jpg", class_id=c, rle=rle.encode(m),
                             tail="low" if i == 0 else "none"))
    return pd.DataFrame(rows), clean


def test_real_defect_scores_above_empty(tmp_path):
    df, clean = make(tmp_path)
    out = empty_dist.compute(tmp_path, df, clean)
    assert out["metrics"].tolist() == ["mean", "grad", "lstd", "ks"]
    for c in (1, 2, 3, 4):
        real, empty, ids = out[f"real_c{c}"], out[f"empty_c{c}"], out[f"defect_id_c{c}"]
        assert real.shape == empty.shape == (5, 4) and real.dtype == np.float32  # tail=low 제외
        assert f"d0.jpg_{c}_1" not in ids.tolist()
        assert (real.mean(0) > empty.mean(0)).all() and (real[:, 0] > empty[:, 0].max()).all()


def test_sample_limit_and_seed(tmp_path):
    df, clean = make(tmp_path)
    a = empty_dist.compute(tmp_path, df, clean, n_max=3)
    b = empty_dist.compute(tmp_path, df, clean, n_max=3)
    assert a["real_c1"].shape == (3, 4)
    assert a["defect_id_c1"].tolist() == b["defect_id_c1"].tolist()
    assert np.array_equal(a["empty_c1"], b["empty_c1"])
