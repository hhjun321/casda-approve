import pandas as pd

from casda import holdout


def defects(spec):
    """spec: [(image_id, class_id, tail)]."""
    return pd.DataFrame(spec, columns=["image_id", "class_id", "tail"])


def test_min_15_and_ceil_5_percent():
    spec = [(f"a{i:04}", 1, "none") for i in range(40)] + [(f"b{i:04}", 3, "none") for i in range(321)]
    h = holdout.split(defects(spec))
    assert list(h.columns) == ["image_id", "class_basis", "split"]
    assert h.image_id.is_unique and len(h) == 361 and set(h.split) == {"train", "val"}
    assert h[h.split == "val"].class_basis.value_counts().to_dict() == {1: 15, 3: 17}  # ceil(16.05)
    assert holdout.split(defects(spec)).equals(h)  # seed 고정


def test_class_basis_majority_tie_and_low():
    h = holdout.split(defects([("x", 3, "none"), ("x", 3, "none"), ("x", 1, "none"),
                               ("y", 4, "none"), ("y", 2, "none"),
                               ("z", 1, "low"), ("z", 1, "low"), ("z", 4, "none"),
                               ("only_low", 2, "low")]))
    assert dict(zip(h.image_id, h.class_basis)) == {"x": 3, "y": 2, "z": 4}
