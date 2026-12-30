"""ControlNet 학습(torch): 모델 불러오기, loss, 학습 스텝, 검증, checkpoint, 학습 루프. 데이터는 casda/train_data.py.

diffusers, bitsandbytes, safetensors는 쓰는 함수 안에서 import한다(loss·checkpoint 테스트는 torch만 필요).
"""
import json
import math
import re
import shutil
import time
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import torch

from casda import train_data

KEEP = 3
SAMPLES, SAMPLE_STEPS = 4, 30
WEIGHTS_FILE = "diffusion_pytorch_model.safetensors"


def min_snr_weight(alphas_cumprod, timesteps, gamma):
    """Min-SNR (epsilon 예측): min(SNR, gamma) / SNR. SNR 계산은 원본 _compute_snr."""
    a = alphas_cumprod.to(device=timesteps.device, dtype=torch.float32)[timesteps]
    snr = a / (1 - a)
    return snr.clamp(max=gamma) / snr


def region_loss(pred, target, region, ratio):
    """(표본별 loss (B,), 영역별 평균 (B,3): 안·띠·바깥, 없는 영역은 NaN). 무시 칸은 어디에도 안 들어간다."""
    mse = (pred - target).square().mean(1)  # (B,h,w)
    masks = torch.stack([region == r for r in (train_data.IN, train_data.BAND, train_data.OUTSIDE)], 1)
    n = masks.sum((2, 3))
    mean = (mse[:, None] * masks).sum((2, 3)) / n.clamp(min=1)
    w = torch.tensor(ratio, dtype=mean.dtype, device=mean.device) * (n > 0)
    total = (w * mean).sum(1) / w.sum(1).clamp(min=1e-8)
    return total, mean.detach().masked_fill(n == 0, float("nan"))


def load_models(cfg, device):
    from diffusers import AutoencoderKL, ControlNetModel, DDPMScheduler, UNet2DConditionModel
    from transformers import CLIPTextModel, CLIPTokenizer

    base = cfg["base_model"]
    noise_scheduler = DDPMScheduler.from_pretrained(base, subfolder="scheduler")
    if noise_scheduler.config.prediction_type != "epsilon":
        raise SystemExit(f"{base}: epsilon 예측 모델만 지원합니다")

    def frozen(cls, sub):
        model = cls.from_pretrained(base, subfolder=sub)
        return model.requires_grad_(False).eval().to(device, dtype=torch.bfloat16)

    controlnet = ControlNetModel.from_pretrained(cfg["controlnet_init"], torch_dtype=torch.float32)
    controlnet.to(device, dtype=torch.float32).train()
    controlnet.enable_gradient_checkpointing()
    return SimpleNamespace(
        device=device, noise_scheduler=noise_scheduler, controlnet=controlnet,
        tokenizer=CLIPTokenizer.from_pretrained(base, subfolder="tokenizer"),
        text_encoder=frozen(CLIPTextModel, "text_encoder"), vae=frozen(AutoencoderKL, "vae"),
        unet=frozen(UNet2DConditionModel, "unet"))


def make_optimizer(cfg, controlnet):
    import bitsandbytes as bnb
    return bnb.optim.AdamW8bit(controlnet.parameters(), lr=cfg["lr"], weight_decay=cfg["weight_decay"])


def encode_text(m, prompts):
    ids = m.tokenizer(prompts, padding="max_length", max_length=m.tokenizer.model_max_length,
                      truncation=True, return_tensors="pt").input_ids
    return m.text_encoder(ids.to(m.device))[0]


def stack(items, key, device):
    """(B,3,H,W) float32. 회색조를 3채널로 복제."""
    a = np.stack([x[key] for x in items]).astype(np.float32)
    return torch.from_numpy(a).to(device)[:, None].expand(-1, 3, -1, -1)


def denoise(m, noisy, t, text, hint):
    """ControlNet + UNet의 noise 예측 (fp32)."""
    with torch.autocast(m.device.type, dtype=torch.bfloat16):
        down, mid = m.controlnet(noisy, t, encoder_hidden_states=text, controlnet_cond=hint, return_dict=False)
        pred = m.unet(noisy, t, encoder_hidden_states=text, down_block_additional_residuals=down,
                      mid_block_additional_residual=mid).sample
    return pred.float()


def losses(m, items, noise, t, cfg, sample_latent=True):
    """(Min-SNR를 곱한 표본별 loss, 영역별 평균)."""
    with torch.no_grad():
        image = stack(items, "image", m.device) / 127.5 - 1
        dist = m.vae.encode(image.to(m.vae.dtype)).latent_dist
        latents = (dist.sample() if sample_latent else dist.mode()).float() * m.vae.config.scaling_factor
        text = encode_text(m, [x["prompt"] for x in items])
    noisy = m.noise_scheduler.add_noise(latents, noise, t)
    pred = denoise(m, noisy, t, text, stack(items, "hint", m.device))
    region = np.stack([train_data.region_map(x["hint"], x["ring"], x["ignore"]) for x in items])
    total, parts = region_loss(pred, noise, torch.from_numpy(region).to(m.device), cfg["loss_ratio"])
    return total * min_snr_weight(m.noise_scheduler.alphas_cumprod, t, cfg["snr_gamma"]), parts


def latent_shape(items):
    h, w = items[0]["hint"].shape
    return 4, h // 8, w // 8


def train_step(m, items, optimizer, cfg):
    """한 배치 학습. (loss, 영역별 평균 (3,))."""
    noise = torch.randn(len(items), *latent_shape(items), device=m.device)
    t = torch.randint(0, m.noise_scheduler.config.num_train_timesteps, (len(items),), device=m.device)
    total, parts = losses(m, items, noise, t, cfg)
    loss = total.mean()
    if not torch.isfinite(loss):  # 망가진 가중치를 checkpoint로 남기지 않는다
        raise SystemExit(f"loss가 유한하지 않습니다: {loss.item()}")
    loss.backward()
    optimizer.step()
    optimizer.zero_grad(set_to_none=True)
    return loss.item(), parts.nanmean(0)


def noise_of(item, shape):
    return torch.randn(shape, generator=torch.Generator().manual_seed(item["noise_seed"]))


@torch.no_grad()
def validate(m, data, cfg):
    """검증 crop 전부. (loss, 영역별 평균 (3,)). 전역 난수를 쓰지 않아 학습 순서에 영향이 없다."""
    totals, parts = [], []
    for group in data.val_batches(cfg["B"]):
        items = [data.val_item(n, cfg["seed"]) for n in group]
        noise = torch.stack([noise_of(x, latent_shape(items)) for x in items]).to(m.device)
        t = torch.tensor([x["timestep"] for x in items], device=m.device)
        total, part = losses(m, items, noise, t, cfg, sample_latent=False)
        totals.append(total)
        parts.append(part)
    return torch.cat(totals).mean().item(), torch.cat(parts).nanmean(0)


@torch.no_grad()
def save_samples(m, data, cfg, path):
    """검증 crop 앞 4개: 위 힌트, 아래 생성 결과. 고정 seed."""
    from diffusers import DDIMScheduler

    scheduler = DDIMScheduler.from_config(m.noise_scheduler.config)
    scheduler.set_timesteps(SAMPLE_STEPS, device=m.device)
    columns = []
    for n in range(min(SAMPLES, len(data.val_rows))):
        item = data.val_item(n, cfg["seed"])
        latents = noise_of(item, latent_shape([item]))[None].to(m.device)
        text = encode_text(m, [item["prompt"]])
        hint = stack([item], "hint", m.device)
        for t in scheduler.timesteps:  # shortcut: CFG 없음. 3단계 생성 설정이 정해지면 맞춘다.
            latents = scheduler.step(denoise(m, latents, t, text, hint), t, latents).prev_sample
        image = m.vae.decode(latents.to(m.vae.dtype) / m.vae.config.scaling_factor).sample.float()
        gray = ((image[0].mean(0) + 1) * 127.5).clamp(0, 255).byte().cpu().numpy()
        columns.append(np.vstack([item["hint"].astype(np.uint8) * 255, np.full((4, gray.shape[1]), 128, np.uint8),
                                  gray]))
    height = max(c.shape[0] for c in columns)
    grid = np.hstack([np.pad(c, ((0, height - c.shape[0]), (0, 4)), constant_values=128) for c in columns])
    path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(path), grid)


def checkpoints(ckpt):
    """step 순서의 step_{n} 폴더."""
    found = [(int(m[1]), p) for p in Path(ckpt).glob("step_*") if (m := re.fullmatch(r"step_(\d+)", p.name))]
    return [p for _, p in sorted(found)]


def latest_checkpoint(ckpt):
    found = checkpoints(ckpt)
    return found[-1] if found else None


def _write(path, controlnet, state):
    """다 쓴 뒤 이름을 바꾼다. 중단돼도 반쪽 checkpoint가 '최신'이 되지 않는다."""
    tmp, old = path.with_name(path.name + ".tmp"), path.with_name(path.name + ".old")
    for p in (tmp, old):
        shutil.rmtree(p, ignore_errors=True)
    controlnet.save_pretrained(tmp / "controlnet", safe_serialization=True)
    torch.save(state, tmp / "state.pt")
    if path.exists():
        path.rename(old)
    tmp.rename(path)
    shutil.rmtree(old, ignore_errors=True)


def save_checkpoint(ckpt, step, controlnet, optimizer, scheduler, sampler, *, best_val, bad_evals, best):
    ckpt = Path(ckpt)
    ckpt.mkdir(parents=True, exist_ok=True)
    state = dict(step=step, optimizer=optimizer.state_dict(), lr_scheduler=scheduler.state_dict(),
                 sampler=sampler.state, torch_rng=torch.get_rng_state(),
                 cuda_rng=torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
                 best_val=best_val, bad_evals=bad_evals)
    if best:
        _write(ckpt / "best", controlnet, state)
    _write(ckpt / f"step_{step}", controlnet, state)
    for p in checkpoints(ckpt)[:-KEEP]:
        shutil.rmtree(p)


def load_checkpoint(path, controlnet, optimizer, scheduler, sampler):
    """이미 만든 객체에 상태를 불러온다(객체를 바꾸지 않는다). (step, best_val, bad_evals)."""
    from safetensors.torch import load_file

    path = Path(path)
    controlnet.load_state_dict(load_file(str(path / "controlnet" / WEIGHTS_FILE)))
    state = torch.load(path / "state.pt", map_location="cpu", weights_only=False)  # 내가 쓴 파일
    optimizer.load_state_dict(state["optimizer"])
    scheduler.load_state_dict(state["lr_scheduler"])
    sampler.state = state["sampler"]
    torch.set_rng_state(state["torch_rng"])
    if state["cuda_rng"] is not None and torch.cuda.is_available():
        torch.cuda.set_rng_state_all(state["cuda_rng"])
    return state["step"], state["best_val"], state["bad_evals"]


def log_line(path, step, kind, loss, parts, lr, sec):
    values = [None if math.isnan(v) else v for v in parts.tolist()]
    line = dict(step=step, kind=kind, loss=loss, loss_in=values[0], loss_band=values[1], loss_out=values[2],
                lr=lr, sec=round(sec, 3))
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(line) + "\n")
    print(json.dumps(line), flush=True)


def train(cfg, data_dir, out_dir, ckpt_dir, resume=None):
    from diffusers.optimization import get_scheduler

    ckpt = Path(ckpt_dir)
    latest = latest_checkpoint(ckpt)
    if latest and not resume:  # 새 학습이 기존 checkpoint를 지우거나 best를 덮지 않게
        raise SystemExit(f"{ckpt}에 checkpoint가 있습니다. --resume latest 또는 다른 CKPT")
    ckpt.mkdir(parents=True, exist_ok=True)

    torch.manual_seed(cfg["seed"])
    data = train_data.CropData(data_dir, out_dir, cfg["cap"])
    sampler = train_data.Sampler(data.table, cfg["B"], cfg["seed"])
    m = load_models(cfg, torch.device("cuda"))
    optimizer = make_optimizer(cfg, m.controlnet)
    scheduler = get_scheduler("cosine", optimizer, num_warmup_steps=cfg["warmup"],
                              num_training_steps=cfg["max_steps"])
    step, best_val, bad_evals = 0, math.inf, 0
    if latest:
        step, best_val, bad_evals = load_checkpoint(latest, m.controlnet, optimizer, scheduler, sampler)
    print(f"시작 step {step}, 다음 배치 {sampler.peek().tolist()}", flush=True)

    log = ckpt / "log.jsonl"
    while step < cfg["max_steps"] and bad_evals < cfg["patience"]:
        t0 = time.perf_counter()
        items = data.batch(*sampler.next(), workers=cfg["num_workers"])
        lr = scheduler.get_last_lr()[0]
        loss, parts = train_step(m, items, optimizer, cfg)
        scheduler.step()
        step += 1
        log_line(log, step, "train", loss, parts, lr, time.perf_counter() - t0)
        if step % cfg["eval_every"] and step != cfg["max_steps"]:
            continue
        t0 = time.perf_counter()
        val, parts = validate(m, data, cfg)
        best = val < best_val
        best_val, bad_evals = (val, 0) if best else (best_val, bad_evals + 1)
        log_line(log, step, "val", val, parts, lr, time.perf_counter() - t0)
        save_samples(m, data, cfg, ckpt / "samples" / f"step_{step}.png")
        save_checkpoint(ckpt, step, m.controlnet, optimizer, scheduler, sampler,
                        best_val=best_val, bad_evals=bad_evals, best=best)
        print(f"저장 step {step}, 다음 배치 {sampler.peek().tolist()}", flush=True)
    print(f"끝: step {step}, 최고 검증 {best_val}, 나아지지 않은 검증 {bad_evals}회", flush=True)
