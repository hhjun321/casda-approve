import cv2
import numpy as np
import pandas as pd

from casda import groups


def test_histograms_skip_dark_and_defect_cells():
    keys = np.zeros((1, 100), np.int16)
    keys[0, :10], keys[0, 10:20] = 5, 7
    dark = np.zeros((1, 100), np.float32)
    dark[0, :10] = 0.5
    defect = np.zeros((1, 100), bool)
    defect[0, 10:20] = True
    h = groups.histograms(keys, dark, defect)
    assert h.shape == (1, 243) and h[0, 0] == 1.0 and h[0, 5] == h[0, 7] == 0
    assert not groups.histograms(keys, np.ones((1, 100)), defect).any()


def test_groups_outputs(tmp_path):
    rng = np.random.default_rng(0)
    (tmp_path / "train_images").mkdir()
    ids = np.array([f"i{i:02d}.jpg" for i in range(60)])
    for i in ids:
        cv2.imwrite(str(tmp_path / "train_images" / i), np.full((256, 1600), 100, np.uint8))
    kind = np.array(["defect"] * 20 + ["clean"] * 40)
    keys = rng.integers(0, 243, (60, 100)).astype(np.int16)
    zeros = np.zeros((60, 100))
    cells = dict(image_id=ids, kind=kind, keys=keys, dark=zeros, defect=zeros.astype(bool))
    df = pd.DataFrame({"image_id": ["i00.jpg", "i00.jpg", "i01.jpg", "i02.jpg"], "class_id": [1, 1, 3, 4],
                       "tail": ["none", "none", "none", "low"]})
    out = tmp_path / "groups_preview"
    groups.compute(tmp_path, cells, df, out)
    for k in (8, 10, 12):
        z = np.load(out / f"K{k}.npz")
        assert z["image_id"].tolist() == ids.tolist()
        assert z["label"].shape == (60,) and z["label"].dtype == np.int16 and z["label"].max() < k
        img = cv2.imread(str(out / f"K{k}.png"), cv2.IMREAD_GRAYSCALE)
        assert img.shape == (64 * k, groups.HEAD_W + 8 * 400)
    s = pd.read_csv(out / "summary.csv")
    assert list(s.columns) == ["K", "group", "n_images", "defect_share", "n_c1", "n_c2", "n_c3", "n_c4"]
    for k in (8, 10, 12):
        g = s[s.K == k]
        assert len(g) == k and g.n_images.sum() == 60
        assert (g.n_c1.sum(), g.n_c3.sum(), g.n_c4.sum()) == (1, 1, 0)  # 이미지 수, tail=low 제외
        assert (g.defect_share * g.n_images).sum().round() == 20
