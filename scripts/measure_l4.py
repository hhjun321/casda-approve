"""L4 측정(spec T11): bucket 7종 × B {1,2,4,8}의 스텝 시간과 최대 메모리 → $OUT/l4_measure.json. 환경변수 DATA, OUT."""
import argparse
import gc
import json
import math
import statistics
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

BS = (1, 2, 4, 8)
STEPS, WARMUP = 20, 5
MEM_LIMIT = 0.85
FORMULA = "max_steps = floor(session_sec * 0.8 / sum(bucket 확률 * step_sec_median)), B = recommended_B"


def summarize(runs, total_mem_gb, probs, session_sec):
    """probs: {B: {bucket: 샘플러의 bucket 확률}}."""
    by_B = {B: {r["bucket"]: r for r in runs if r["B"] == B} for B in probs}
    fits = [B for B, found in by_B.items()
            if found.keys() >= probs[B].keys()
            and all(not r["oom"] and r["max_mem_gb"] <= MEM_LIMIT * total_mem_gb for r in found.values())]
    best = max(fits, default=None)
    steps = None
    if best is not None:
        sec = sum(p * by_B[best][b]["step_sec_median"] for b, p in probs[best].items())
        steps = math.floor(session_sec * 0.8 / sec)
    return dict(recommended_B=best, max_steps_formula=FORMULA, session_sec=session_sec, max_steps=steps)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--session-sec", type=int, required=True, help="Colab 세션 시간(초)")
    p.add_argument("--config", type=Path, default=ROOT / "configs" / "train_default.json")
    a = p.parse_args(argv)
    import numpy as np
    import torch

    from casda import paths, train, train_data

    cfg = json.loads(a.config.read_text(encoding="utf-8"))
    out = paths.env("OUT")
    torch.manual_seed(cfg["seed"])
    data = train_data.CropData(paths.env("DATA"), out, cfg["cap"])
    device = torch.device("cuda")
    m = train.load_models(cfg, device)
    optimizer = train.make_optimizer(cfg, m.controlnet)
    gpu = torch.cuda.get_device_properties(device)
    total = gpu.total_memory / 2 ** 30
    samplers = {B: train_data.Sampler(data.table, B, cfg["seed"]) for B in BS}
    probs = {B: dict(zip(s.buckets, s.p.tolist())) for B, s in samplers.items()}

    runs = []
    for B, s in samplers.items():
        for b in s.buckets:  # train crop이 없는 bucket은 학습에도 안 나온다
            size = s.size[b]
            run = dict(bucket=b, B=B, batch=size,
                       step_sec_median=None, max_mem_gb=None, oom=False)
            rng = np.random.default_rng(cfg["seed"])
            gc.collect()
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()
            try:
                seconds = []
                for _ in range(STEPS):
                    t0 = time.perf_counter()
                    rows = rng.choice(s.rows[b], size=size, p=s.within[b])
                    items = data.batch(rows, rng.integers(2 ** 63, size=size), workers=cfg["num_workers"])
                    train.train_step(m, items, optimizer, cfg)
                    torch.cuda.synchronize()
                    seconds.append(time.perf_counter() - t0)
                run["step_sec_median"] = statistics.median(seconds[WARMUP:])
                run["max_mem_gb"] = torch.cuda.max_memory_allocated() / 2 ** 30
            except torch.cuda.OutOfMemoryError:
                run["oom"] = True
                optimizer.zero_grad(set_to_none=True)
            runs.append(run)
            print(json.dumps(run), flush=True)
            # 세션이 끊겨도 잰 만큼 남도록 조합마다 저장
            result = dict(gpu=gpu.name, total_mem_gb=total, runs=runs,
                          **summarize(runs, total, probs, a.session_sec))
            with paths.atomic(out / "l4_measure.json") as tmp:
                tmp.write_text(json.dumps(result, indent=1), encoding="utf-8")
    print(json.dumps({k: v for k, v in result.items() if k != "runs"}, indent=1))


if __name__ == "__main__":
    main()
