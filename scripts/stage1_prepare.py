"""1단계 진입점: defects → steel → cells → empty → groups. 산출물이 있으면 건너뛴다."""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from casda import cells, defects, empty_dist, groups, paths, rle, steel_mask  # noqa: E402

STAGES = ["defects", "steel", "cells", "empty", "groups"]
OUTPUTS = {"defects": ["defects.csv"], "steel": ["steel_mask.csv"], "cells": ["cells.npz", "cell_edges.json"],
           "empty": ["empty_dist.npz"], "groups": ["groups_preview/summary.csv"]}
EXPECTED_COUNT = {1: 2071, 2: 218, 3: 9993, 4: 1324}
EXPECTED_LOW = {1: 171.1, 2: 413.1, 3: 97.1, 4: 141.6}


def read_csv(path):
    return pd.read_csv(path, keep_default_na=False)


def run_defects(a):
    df, _ = defects.extract(a.data, a.split, a.limit)
    with paths.atomic(a.out / "defects.csv") as tmp:
        df.to_csv(tmp, index=False)
    return df.image_id.nunique(), len(df)


def run_steel(a):
    rows = []
    for kind, ids in zip(("defect", "clean"), paths.image_lists(a.data, a.split, a.limit)):
        for i in ids:
            d = steel_mask.dark_mask(paths.read_gray(a.data, i))
            rows.append(dict(image_id=i, kind=kind, dark_rle=rle.encode(d), dark_frac=float(d.mean())))
    with paths.atomic(a.out / "steel_mask.csv") as tmp:
        pd.DataFrame(rows).to_csv(tmp, index=False)
    return len(rows), len(rows)


def run_cells(a):
    s = read_csv(a.out / "steel_mask.csv")
    rles = read_csv(a.out / "defects.csv").groupby("image_id").rle.apply(list).to_dict()
    feats, dark, occ = cells.compute(a.data, s.image_id.tolist(), rles, a.workers)
    clean = (s.kind == "clean").to_numpy()
    edges, n = cells.tertile_edges(feats[clean], dark[clean])
    with paths.atomic(a.out / "cells.npz") as tmp:
        np.savez(tmp, image_id=np.array(s.image_id.tolist(), str), kind=np.array(s.kind.tolist(), str),
                 feats=feats, dark=dark, defect=occ, keys=cells.cell_keys(feats, edges))
    meta = dict(features=cells.FEATURES, edges={f: edges[i].tolist() for i, f in enumerate(cells.FEATURES)},
                source="clean cells with dark < 0.5", n_cells=n)
    with paths.atomic(a.out / "cell_edges.json") as tmp:
        tmp.write_text(json.dumps(meta, indent=1), encoding="utf-8")
    return len(s), feats.shape[0] * feats.shape[1]


def run_empty(a):
    df = read_csv(a.out / "defects.csv")
    s = read_csv(a.out / "steel_mask.csv")
    out = empty_dist.compute(a.data, df, s[s.kind == "clean"].image_id.tolist())
    with paths.atomic(a.out / "empty_dist.npz") as tmp:
        np.savez(tmp, **out)
    return len(df), sum(len(out[f"real_c{c}"]) for c in (1, 2, 3, 4))


def run_groups(a):
    with np.load(a.out / "cells.npz") as z:
        data = {k: z[k] for k in ("image_id", "kind", "keys", "dark", "defect")}
    groups.compute(a.data, data, read_csv(a.out / "defects.csv"), a.out / "groups_preview")
    return len(data["image_id"]), sum(groups.KS)


def expected_check(out, limit):
    """defects.csv를 기대값과 대조한다. --limit 실행은 대조 대상이 아니다(match=null)."""
    path = out / "defects.csv"
    if not path.exists():
        return dict(defects=None, bounds=None, match=None)
    df = read_csv(path)
    count = df[df["tail"] != "low"].class_id.value_counts()
    count = {c: int(count.get(c, 0)) for c in EXPECTED_COUNT}
    low = {c: b[0] for c, b in defects.mark_tails(df).items()}
    match = None
    if not limit:
        match = count == EXPECTED_COUNT and all(abs(low.get(c, 0) - v) <= 0.1 for c, v in EXPECTED_LOW.items())
    return dict(defects=dict(total=sum(count.values()), per_class=count, expected=EXPECTED_COUNT),
                bounds=dict(low=low, expected=EXPECTED_LOW), match=match)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--limit", type=int, help="결함 이미지 N장 + clean N장만 (smoke)")
    p.add_argument("--workers", type=int, help="셀 특징 프로세스 수 (기본: CPU 수)")
    p.add_argument("--only", choices=STAGES)
    p.add_argument("--force", action="store_true", help="산출물이 있어도 다시 만든다")
    a = p.parse_args(argv)
    a.data, a.split, a.out = paths.env("DATA"), paths.env("SPLIT"), paths.env("OUT") / "stage1"
    a.out.mkdir(parents=True, exist_ok=True)

    path = a.out / "summary.json"
    old = json.loads(path.read_text(encoding="utf-8"))["stages"] if path.exists() else {}
    stages = {s: old[s] for s in STAGES if s in old}
    for name in [a.only] if a.only else STAGES:
        if not a.force and all((a.out / f).exists() for f in OUTPUTS[name]):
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
        summary = dict(stages={s: stages[s] for s in STAGES if s in stages},
                       expected_check=expected_check(a.out, stages.get("defects", {}).get("limit", a.limit)),
                       options=dict(limit=a.limit, workers=a.workers, only=a.only, force=a.force))
        with paths.atomic(path) as tmp:
            tmp.write_text(json.dumps(summary, indent=1), encoding="utf-8")
        print(f"[{name}] {stages[name]}", flush=True)
    print(json.dumps(summary["expected_check"]))


if __name__ == "__main__":
    main()
