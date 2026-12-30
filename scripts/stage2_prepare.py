"""2단계 진입점: holdout → crops(cap 3·4·6) → wide → weights. 산출물이 있으면 건너뛴다. 입력은 $OUT/stage1."""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from casda import crops, holdout, paths, rle, sampling  # noqa: E402
from casda.hierarchy import CLASSES, SUBTYPES  # noqa: E402

STAGES = ["holdout", "crops", "wide", "weights"]
CROPS = [f"crops_cap{c}.npz" for c in crops.CAPS]
OUTPUTS = {"holdout": ["holdout.csv"], "crops": CROPS, "wide": ["wide_windows.npz"], "weights": CROPS}
DTYPES = dict(defect_id=str, image_id=str, class_id=np.int8, leaf=np.int16, subtype=np.int8, bg_group=np.int16,
              split=str, wide=bool, z=np.float32, bucket=np.int8, win_w=np.int16, win_h=np.int16,
              x_min=np.int16, x_max=np.int16, y_min=np.int16, y_max=np.int16, dark_center=np.float32,
              keep=bool, overlap_k=np.int16)


def read_csv(path):
    return pd.read_csv(path, keep_default_na=False)


def load_npz(path):
    with np.load(path) as z:
        return {k: z[k] for k in z.files}


def save_npz(path, data):
    with paths.atomic(path) as tmp:
        np.savez(tmp, **data)


def load_defects(a):
    """stage1 결함 표. --limit이면 앞 이미지 N장."""
    df = read_csv(a.src / "defects.csv")
    return df[df.image_id.isin(df.image_id.unique()[:a.limit])] if a.limit else df


def images(a, df):
    """(이미지 결함 표, 검은 영역 mask)."""
    dark = read_csv(a.src / "steel_mask.csv").set_index("image_id").dark_rle
    for image_id, g in df.groupby("image_id", sort=False):
        yield g, rle.decode(dark[image_id])


def run_holdout(a):
    out = holdout.split(load_defects(a))
    with paths.atomic(a.out / "holdout.csv") as tmp:
        out.to_csv(tmp, index=False)
    return len(out), int((out.split == "val").sum())


def run_crops(a):
    df = load_defects(a)
    split = read_csv(a.out / "holdout.csv").set_index("image_id").split
    leaf_of = pd.DataFrame(load_npz(a.src / "defect_leaf.npz")).set_index("defect_id").leaf
    subtype = read_csv(a.src / "hierarchy.csv").subtype.map(SUBTYPES.index).to_numpy()  # 행 번호 = leaf
    bg = load_npz(a.src / "bg_groups.npz")
    index = {i: n for n, i in enumerate(bg["image_id"].tolist())}
    rows = {cap: [] for cap in crops.CAPS}
    for g, dark in images(a, df):
        image_id = g.image_id.iloc[0]
        wide = crops.wide_for_image(g, dark)
        for cap in crops.CAPS:
            for r in crops.crops_for_image(g, dark, cap, wide):
                leaf = leaf_of[r["defect_id"]]
                rows[cap].append(dict(r, image_id=image_id, split=split[image_id], leaf=leaf, subtype=subtype[leaf],
                                      bg_group=bg[f"label_c{r['class_id']}"][index[image_id]]))
    central = df[df["tail"] != "low"].defect_id.tolist()  # 계약: defects.csv의 행 순서
    for cap, name in zip(crops.CAPS, CROPS):
        if [r["defect_id"] for r in rows[cap]] != central:
            raise SystemExit("crops: crop 행 순서가 defects.csv와 다릅니다 (이미지별 행이 흩어져 있음)")
        save_npz(a.out / name, {k: np.array([r[k] for r in rows[cap]], t) for k, t in DTYPES.items()})
    return df.image_id.nunique(), len(central)


def run_wide(a):
    df = load_defects(a)
    found = {}
    for g, dark in images(a, df):
        found.update(crops.wide_for_image(g, dark))
    ids = [i for i in df.defect_id if i in found]  # crop 행 순서
    x0 = np.concatenate([found[i][0] for i in ids] or [np.zeros(0, np.int16)])
    save_npz(a.out / "wide_windows.npz", dict(
        defect_id=np.array(ids, str), ptr=np.cumsum([0] + [len(found[i][0]) for i in ids]).astype(np.int32),
        x0=x0, y0=np.zeros_like(x0),
        dark=np.concatenate([found[i][1] for i in ids] or [np.zeros(0, np.float32)]),
        boundary_ok=np.array([found[i][2] for i in ids], bool)))
    return len(ids), len(x0)


def run_weights(a):
    for name in CROPS:
        data = load_npz(a.out / name)
        data["weight"] = sampling.weights(data["class_id"], data["split"], data["keep"], data["overlap_k"])
        save_npz(a.out / name, data)
    return len(data["weight"]), int((data["weight"] > 0).sum())  # output: 마지막 cap 기준


def done(out, name):
    if not all((out / f).exists() for f in OUTPUTS[name]):
        return False
    return name != "weights" or all("weight" in load_npz(out / f) for f in CROPS)


def per_class(values):
    return {c: int((values == c).sum()) for c in CLASSES}


def counts(out):
    """산출물에서 센 요약. 아직 없는 산출물의 항목은 None."""
    c = dict.fromkeys(["central", "wide", "keep_false", "boundary_ok_false", "bucket", "overlap_gt1", "val_images"])
    if (out / "holdout.csv").exists():
        h = read_csv(out / "holdout.csv")
        c["val_images"] = per_class(h[h.split == "val"].class_basis)
    if not all((out / f).exists() for f in CROPS):
        return c
    data = {cap: load_npz(out / f) for cap, f in zip(crops.CAPS, CROPS)}
    first = data[crops.CAPS[0]]
    cls, wide = first["class_id"], first["wide"]  # cap과 무관
    c["central"], c["wide"] = per_class(cls), per_class(cls[wide])
    c["keep_false"] = {cap: dict(dark=per_class(cls[~d["keep"] & ~wide]),
                                 wide_no_candidate=per_class(cls[~d["keep"] & wide])) for cap, d in data.items()}
    c["bucket"] = {cap: {b: int((d["bucket"] == b).sum()) for b in range(len(crops.BUCKETS))}
                   for cap, d in data.items()}
    c["overlap_gt1"] = {cap: per_class(cls[d["overlap_k"] > 1]) for cap, d in data.items()}
    if (out / "wide_windows.npz").exists():
        w = load_npz(out / "wide_windows.npz")
        c["boundary_ok_false"] = per_class(cls[wide][~w["boundary_ok"]])
    return c


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--limit", type=int, help="stage1 결함 이미지 앞 N장만 (smoke)")
    p.add_argument("--only", choices=STAGES)
    p.add_argument("--force", action="store_true", help="산출물이 있어도 다시 만든다")
    a = p.parse_args(argv)
    root = paths.env("OUT")
    a.src, a.out = root / "stage1", root / "stage2"
    a.out.mkdir(parents=True, exist_ok=True)

    path = a.out / "summary.json"
    old = json.loads(path.read_text(encoding="utf-8"))["stages"] if path.exists() else {}
    stages = {s: old[s] for s in STAGES if s in old}
    for name in [a.only] if a.only else STAGES:
        if not a.force and done(a.out, name):
            prev = stages.get(name, dict(seconds=None, input=None, output=None, limit=a.limit))
            if prev["limit"] != a.limit:  # --limit 산출물이 전체 실행에 섞이지 않게
                raise SystemExit(f"{name}: 기존 산출물은 --limit {prev['limit']}로 만들었습니다. --force 또는 다른 OUT")
            stages[name] = dict(prev, status="skipped")
        else:
            print(f"[{name}] 실행", flush=True)
            t = time.time()
            n_in, n_out = globals()[f"run_{name}"](a)
            stages[name] = dict(status="done", seconds=round(time.time() - t, 1),
                                input=int(n_in), output=int(n_out), limit=a.limit)
        summary = dict(stages={s: stages[s] for s in STAGES if s in stages}, counts=counts(a.out),
                       options=dict(limit=a.limit, only=a.only, force=a.force))
        with paths.atomic(path) as tmp:
            tmp.write_text(json.dumps(summary, indent=1), encoding="utf-8")
        print(f"[{name}] {stages[name]}", flush=True)
    print(json.dumps(summary["counts"]))


if __name__ == "__main__":
    main()
