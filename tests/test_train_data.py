import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from casda import crops, rle, sampling, train_data

KEYS = ("defect_id", "image_id", "class_id", "leaf", "subtype", "bg_group", "split", "wide", "z", "bucket",
        "win_w", "win_h", "x_min", "x_max", "y_min", "y_max", "keep", "overlap_k", "weight")
# (class, bbox, split): 모양이 달라야 bucket이 갈린다
DEFECTS = [(1, (100, 40, 20, 20), "train"), (2, (300, 40, 20, 100), "train"), (3, (500, 100, 100, 20), "train"),
           (4, (700, 40, 40, 40), "train"), (3, (900, 40, 400, 20), "train"), (1, (1400, 40, 20, 20), "val"),
           (3, (1500, 100, 90, 20), "val")]


def box(x, y, w, h):
    m = np.zeros((256, 1600), bool)
    m[y:y + h, x:x + w] = True
    return m


@pytest.fixture
def dirs(tmp_path):
    """(data, stage out): 이미지마다 결함 하나, 결함 안만 밝다."""
    data, out = tmp_path / "data", tmp_path / "out"
    for d in (data / "train_images", out / "stage1", out / "stage2"):
        d.mkdir(parents=True)
    import cv2
    ids = [f"img{i}.jpg" for i in range(len(DEFECTS))]
    for image_id, (_, b, _) in zip(ids, DEFECTS):
        cv2.imwrite(str(data / "train_images" / image_id), np.where(box(*b), 220, 60).astype(np.uint8))
    pd.DataFrame([dict(image_id=i, class_id=c, rle=rle.encode(box(*b)))
                  for i, (c, b, _) in zip(ids, DEFECTS)]).to_csv(out / "stage1/defects.csv", index=False)
    pd.DataFrame(dict(image_id=ids, dark_rle="")).to_csv(out / "stage1/steel_mask.csv", index=False)
    for cap in crops.CAPS:
        rows = []
        for n, (image_id, (c, b, split)) in enumerate(zip(ids, DEFECTS)):
            rows.append(dict(crops.geometry(*b, cap), defect_id=f"d{n}", image_id=image_id, class_id=c, leaf=n,
                             subtype=n % 3, bg_group=5, split=split, keep=True, overlap_k=1, weight=0))
        t = {k: np.array([r[k] for r in rows]) for k in KEYS}
        t["weight"] = sampling.weights(t["class_id"], t["split"], t["keep"], t["overlap_k"])
        np.savez(out / f"stage2/crops_cap{cap}.npz", **t)
    np.savez(out / "stage2/wide_windows.npz", defect_id=np.array(["d4"]), ptr=np.array([0, 2]),
             x0=np.array([960, 1024]), y0=np.array([0, 0]), dark=np.array([0.05, 0.0], np.float32))
    return data, out


def make(dirs, cap=None):
    return train_data.CropData(*dirs, cap or {c: 4 for c in "1234"})


def test_compose_takes_each_class_from_its_cap_file(dirs):
    table = train_data.compose(dirs[1] / "stage2", {"1": 6, "2": 3, "3": 4, "4": 4})
    assert len(table["defect_id"]) == len(DEFECTS) and table["defect_id"].tolist()[0] == "d0"
    for i, c in enumerate(table["class_id"]):
        cap = {1: 6, 2: 3, 3: 4, 4: 4}[int(c)]
        with np.load(dirs[1] / f"stage2/crops_cap{cap}.npz") as z:
            assert table["z"][i] == z["z"][i] and table["win_h"][i] == z["win_h"][i]
    assert table["weight"] == pytest.approx(sampling.weights(table["class_id"], table["split"], table["keep"],
                                                             table["overlap_k"]))


def test_bucket_batch_is_inverse_area():
    assert [train_data.bucket_batch(1, b) for b in range(7)] == [1, 4, 2, 1, 4, 2, 1]
    assert [train_data.bucket_batch(8, b) for b in range(7)] == [8, 32, 16, 11, 32, 16, 11]


def test_sampler_exposure_follows_weight():
    # bucket 0(배치 1)과 bucket 1(배치 4)
    table = dict(bucket=np.array([0, 0, 1, 1, 1]), weight=np.array([0.3, 0.2, 0.25, 0.25, 0], np.float32))
    sampler = train_data.Sampler(table, B=1, seed=0)
    seen = np.zeros(5)
    for _ in range(20000):
        rows, seeds = sampler.next()
        assert len(set(table["bucket"][rows])) == 1 and len(seeds) == len(rows)
        assert len(rows) == train_data.bucket_batch(1, int(table["bucket"][rows[0]]))
        np.add.at(seen, rows, 1)
    assert seen / seen.sum() == pytest.approx(table["weight"], abs=0.01)


def test_sampler_state_restores_next_batch():
    table = dict(bucket=np.array([0] * 50 + [1] * 50), weight=np.full(100, 0.01, np.float32))
    a = train_data.Sampler(table, B=2, seed=0)
    for _ in range(3):
        a.next()
    state = a.state
    peeked = a.peek()
    want = [a.next() for _ in range(3)]
    b = train_data.Sampler(table, B=2, seed=999)
    b.state = state
    got = [b.next() for _ in range(3)]
    for (r1, s1), (r2, s2) in zip(want, got):
        assert r1.tolist() == r2.tolist() and s1.tolist() == s2.tolist()
    assert peeked.tolist() == want[0][0].tolist()


def test_prompt_and_zoom_rounding():
    assert train_data.prompt(3, 2, 5, 4.0) == "compact_blob, steel defect class 3, on bg_g5 surface, zoom 4x"
    assert train_data.prompt(1, 0, 0, 2.2).startswith("linear_scratch, steel defect class 1, on bg_g0")
    zooms = [train_data.prompt(1, 1, 0, z).rsplit(" ", 1)[1] for z in (2.0, 2.4, 2.6, 3.4, 3.6, 4.9, 5.1, 6.0)]
    assert zooms == ["2x", "2x", "3x", "3x", "4x", "4x", "6x", "6x"]


def test_flip_moves_image_and_masks_together(dirs):
    data = make(dirs)
    plain = data.item(0, seed=0, flip=False)
    flipped = 0
    for seed in range(12):
        out = data.item(0, seed)
        assert out["image"][out["hint"]].mean() > 180 and out["image"][~out["hint"] & ~out["ring"]].mean() < 80
        base = data.item(0, seed, flip=False)
        for axes in [(), (0,), (1,), (0, 1)]:
            if np.array_equal(out["image"], np.flip(base["image"], axes)):
                assert all(np.array_equal(out[k], np.flip(base[k], axes)) for k in ("hint", "ring", "ignore"))
                flipped += bool(axes)
                break
        else:
            pytest.fail("뒤집기 결과가 아님")
    assert flipped and plain["prompt"].startswith("linear_scratch, steel defect class 1")


def test_region_map_priority():
    hint, ring, ignore = (np.zeros((16, 40), bool) for _ in range(3))
    hint[0, 0] = True
    ignore[1, 1] = ignore[0, 9] = True  # 칸 (0,0) hint와 겹침, 칸 (0,1)
    ring[2, 2] = ring[3, 10] = ring[0, 17] = True  # hint 칸, ignore 칸, 띠만 있는 칸
    got = train_data.region_map(hint, ring, ignore)
    assert got.shape == (2, 5)
    assert got.tolist() == [[0, 3, 1, 2, 2], [2, 2, 2, 2, 2]]


def test_validation_set_is_fixed(dirs):
    a, b = make(dirs), make(dirs)
    assert a.val_rows.tolist() == [5, 6]
    for n in range(2):
        x, y = a.val_item(n, seed=42), b.val_item(n, seed=42)
        assert x.keys() == y.keys()
        assert all(np.array_equal(x[k], y[k]) for k in x)
    assert a.val_item(0, 42)["noise_seed"] != a.val_item(1, 42)["noise_seed"]
    assert 0 <= a.val_item(0, 42)["timestep"] < 1000
    # 가운데 위치, 뒤집기 없음
    row = {k: a.table[k][5] for k in ("x_min", "x_max", "y_min", "y_max")}
    item = a.val_item(0, 42)
    assert (item["x0"], item["y0"]) == ((row["x_min"] + row["x_max"]) // 2, (row["y_min"] + row["y_max"]) // 2)
    assert sorted(n for group in a.val_batches(B=1) for n in group) == [0, 1]


def test_wide_validation_uses_least_dark_candidate(dirs):
    data = make(dirs)
    data.val_rows = np.array([4])
    assert data.val_item(0, 42)["x0"] == 1024


def test_batch_is_same_with_threads(dirs):
    data = make(dirs)
    rows, seeds = np.array([0, 1, 0]), np.array([1, 2, 3])
    for x, y in zip(data.batch(rows, seeds, workers=0), data.batch(rows, seeds, workers=4)):
        assert np.array_equal(x["image"], y["image"]) and x["prompt"] == y["prompt"]


def test_l4_summary():
    """T3: 추천 B와 스텝 상한. 측정 자체는 Colab에서."""
    path = Path(__file__).resolve().parents[1] / "scripts" / "measure_l4.py"
    spec = importlib.util.spec_from_file_location("measure_l4", path)
    measure = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(measure)

    def run(B, bucket, sec, mem, oom=False):
        return dict(B=B, bucket=bucket, batch=B, step_sec_median=sec, max_mem_gb=mem, oom=oom)

    runs = [run(1, 0, 1.0, 10), run(1, 1, 2.0, 10), run(2, 0, 2.0, 17), run(2, 1, 4.0, 12),
            run(4, 0, 3.0, 18), run(4, 1, 6.0, 12), run(8, 0, None, None, True), run(8, 1, 9.0, 12)]
    probs = {B: {0: 0.75, 1: 0.25} for B in (1, 2, 4, 8)}
    out = measure.summarize(runs, 20.0, probs, 1000)  # 85% = 17
    assert out["recommended_B"] == 2
    assert out["max_steps"] == 320  # floor(1000 * 0.8 / (0.75*2 + 0.25*4))
    assert measure.summarize(runs, 10.0, probs, 1000)["max_steps"] is None
