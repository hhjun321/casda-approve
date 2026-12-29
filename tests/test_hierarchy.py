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


def test_subtypes_otsu_and_order():
    rows = [(1.5, 0.95)] * 20 + [(1.5, 0.6)] * 20 + [(10.0, 0.95)] * 20 + [(10.0, 0.6)] * 20
    df = pd.DataFrame(rows, columns=["aspect", "solidity"]).assign(class_id=2, tail="none")
    df.loc[len(df)] = [50.0, 0.1, 2, "low"]  # 기준값에는 안 쓰고 판정은 한다
    sub, cuts = hierarchy.subtypes(df)
    assert sub.dtype == np.int8 and sub.tolist() == [2] * 20 + [1] * 20 + [0] * 40 + [0]
    assert list(cuts) == ["2"] and 1.5 < cuts["2"]["aspect"] < 10 and 0.6 < cuts["2"]["solidity"] < 0.95


SHAPE = {0: (10.0, 0.9), 1: (1.5, 0.6), 2: (1.5, 0.95)}


def leaf_input(spec):
    """spec: [(class, 그룹, subtype, 개수[, tail])]. 이미지 하나에 결함 하나."""
    rows, group, sub = [], [], []
    for c, g, s, n, *tail in spec:
        rows += [(c, *SHAPE[s], tail[0] if tail else "none")] * n
        group += [g] * n
        sub += [s] * n
    df = pd.DataFrame(rows, columns=["class_id", "aspect", "solidity", "tail"])
    df["image_id"] = [f"i{i:04d}" for i in range(len(df))]
    label = np.array(group, np.int16)
    bg = {c: np.where(df.class_id == c, label, -1).astype(np.int16) for c in (1, 2, 3, 4)}
    return hierarchy.leaves(df, np.array(sub, np.int8), df.image_id.to_numpy(), bg)


def test_small_leaf_merges_into_nearest():
    leaf, h = leaf_input([(1, 0, 0, 30), (1, 0, 1, 19), (1, 0, 2, 40), (1, 0, 2, 1, "low")])
    assert leaf.dtype == np.int16 and leaf.tolist() == [0] * 30 + [1] * 59 + [-1]
    assert list(h.columns) == ["leaf", "class_id", "bg_group", "subtype", "n_masks", "merged_from"]
    assert h.values.tolist() == [[0, 1, 0, "linear_scratch", 30, ""],
                                 [1, 1, 0, "compact_blob", 59, "c1_g0_irregular;c1_g0_compact_blob"]]


def test_leaf_of_20_stays():
    _, h = leaf_input([(1, 0, 1, 20), (1, 0, 2, 40)])
    assert h.n_masks.tolist() == [20, 40] and h.merged_from.tolist() == ["", ""]


def test_leaf_merge_repeats():
    _, h = leaf_input([(1, 0, 1, 7), (1, 0, 2, 5), (1, 0, 0, 40)])
    assert h.values.tolist() == [[0, 1, 0, "linear_scratch", 52,
                                  "c1_g0_linear_scratch;c1_g0_irregular;c1_g0_compact_blob"]]


def test_leaf_under_20_total_is_one_and_numbering_order():
    leaf, h = leaf_input([(3, 1, 2, 25), (1, 5, 1, 4), (1, 5, 2, 9), (1, 2, 0, 21)])
    assert h[["class_id", "bg_group", "subtype", "n_masks"]].values.tolist() == [
        [1, 2, "linear_scratch", 21], [1, 5, "compact_blob", 13], [3, 1, "compact_blob", 25]]
    assert leaf.tolist() == [2] * 25 + [1] * 13 + [0] * 21
