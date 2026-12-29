import numpy as np
import pandas as pd

from casda import hierarchy


def boxes(*rows):
    return pd.DataFrame(rows, columns=["x", "y", "w", "h"])


def cells_of(*rc):
    out = np.zeros(100, bool)
    for r, c in rc:
        out[r * 25 + c] = True
    return out


def test_defect_cells_small_bbox():
    foot, ring = hierarchy.defect_cells(boxes((70, 70, 10, 10)))
    assert foot.shape == ring.shape == (1, 100) and foot.dtype == ring.dtype == bool
    assert np.array_equal(foot[0], cells_of((1, 1)))
    assert np.array_equal(ring[0], cells_of(*[(r, c) for r in (0, 1, 2) for c in (0, 1, 2) if (r, c) != (1, 1)]))


def test_defect_cells_cell_boundary():
    foot, ring = hierarchy.defect_cells(boxes((64, 64, 64, 64), (63, 0, 2, 65)))
    assert np.array_equal(foot[0], cells_of((1, 1)))
    assert np.array_equal(foot[1], cells_of((0, 0), (0, 1), (1, 0), (1, 1)))
    assert not (foot & ring).any()


def test_defect_cells_clipped_at_image_corner():
    foot, ring = hierarchy.defect_cells(boxes((0, 0, 1, 1), (1599, 255, 1, 1)))
    assert np.array_equal(foot[0], cells_of((0, 0))) and np.array_equal(ring[0], cells_of((0, 1), (1, 0), (1, 1)))
    assert np.array_equal(foot[1], cells_of((3, 24))) and np.array_equal(ring[1], cells_of((2, 23), (2, 24), (3, 23)))


def make_groups(spec):
    """spec: [(그룹 번호, 이미지 수, 셀 키 0의 비율 %)] → (cells, label, class 1 defects)."""
    keys, label = [], []
    for g, n, p in spec:
        keys += [np.where(np.arange(100) < p, 0, 1)] * n
        label += [g] * n
    m = len(label)
    ids = np.array([f"i{i:04d}" for i in range(m)])
    cells = dict(image_id=ids, keys=np.array(keys, np.int16), dark=np.zeros((m, 100)),
                 defect=np.zeros((m, 100), bool))
    df = pd.DataFrame({"image_id": ids, "class_id": 1, "tail": "none"})
    return cells, np.array(label, np.int16), df


def merged(spec):
    cells, label, df = make_groups(spec)
    out = hierarchy.final_groups(cells, label, df)
    assert sorted(out) == [1, 2, 3, 4] and out[1].dtype == np.int16
    return {g: set(out[1][label == g].tolist()) for g, _, _ in spec}


def test_small_group_merges_into_nearest_center():
    got = merged([(0, 30, 0), (1, 40, 100), (2, 29, 90), (3, 50, 30), (4, 50, 60)])
    assert got == {0: {0}, 1: {1}, 2: {1}, 3: {3}, 4: {4}}  # 30장은 그대로


def test_merge_repeats_with_receiver_original_center():
    got = merged([(0, 10, 30), (1, 15, 40), (2, 50, 100), (3, 60, 0)])
    assert got == {0: {3}, 1: {3}, 2: {2}, 3: {3}}


def test_single_group_left():
    assert merged([(0, 5, 0), (1, 10, 100)]) == {0: {1}, 1: {1}}


def test_images_without_class_defect_are_minus_one():
    cells, label, df = make_groups([(0, 40, 0), (1, 40, 100)])
    df = df.iloc[:41].copy()
    df.loc[40, "tail"] = "low"
    out = hierarchy.final_groups(cells, label, df)
    assert out[1].tolist() == [0] * 40 + [-1] * 40
    assert (out[2] == -1).all()
