"""torch 부분. torch가 import되지 않는 PC(로컬)에서는 모듈 전체를 건너뛴다. Colab에서 실행."""
import numpy as np
import pytest

try:
    import torch
except Exception as e:  # 깨진 설치는 ImportError 말고 다른 오류도 낸다
    pytest.skip(f"torch import 실패: {e}", allow_module_level=True)

from casda import train, train_data  # noqa: E402

RATIO = [1, 0.5, 0.1]


def cells(values):
    """칸별 MSE가 values인 예측 (B,4,1,W)."""
    v = torch.tensor(values, dtype=torch.float32).sqrt()
    return v[:, None, None, :].repeat(1, 4, 1, 1)


def test_region_loss_matches_hand_calculation():
    pred = cells([[1, 4, 9, 100], [1, 3, 5, 100]])
    region = torch.tensor([[[0, 1, 2, 3]], [[2, 2, 2, 3]]])
    loss, parts = train.region_loss(pred, torch.zeros_like(pred), region, RATIO)
    assert loss.tolist() == pytest.approx([(1 + 0.5 * 4 + 0.1 * 9) / 1.6, 3])
    assert parts[0].tolist() == pytest.approx([1, 4, 9])
    assert torch.isnan(parts[1, 0]) and torch.isnan(parts[1, 1]) and parts[1, 2] == pytest.approx(3)


def test_ignored_cells_get_no_gradient():
    pred = torch.ones(2, 4, 1, 4, requires_grad=True)
    region = torch.tensor([[[0, 1, 2, 3]], [[3, 3, 3, 3]]])
    loss, _ = train.region_loss(pred, torch.zeros(2, 4, 1, 4), region, RATIO)
    loss.sum().backward()
    assert loss[1] == 0 and torch.isfinite(pred.grad).all()
    assert (pred.grad[0, :, :, :3] != 0).all()
    assert (pred.grad[0, :, :, 3] == 0).all() and (pred.grad[1] == 0).all()


def test_min_snr_weight():
    alphas = torch.tensor([0.9, 0.5])  # SNR 9, 1
    w = train.min_snr_weight(alphas, torch.tensor([0, 1]), 5.0)
    assert w.tolist() == pytest.approx([5 / 9, 1])


class Tiny(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.linear = torch.nn.Linear(4096, 1)  # bitsandbytes는 4096개 이상만 8bit로 둔다

    def save_pretrained(self, path, safe_serialization=True):
        from safetensors.torch import save_file
        path.mkdir(parents=True)
        save_file(self.state_dict(), str(path / "diffusion_pytorch_model.safetensors"))


def setup(seed, optimizer=torch.optim.AdamW):
    torch.manual_seed(seed)
    model = Tiny()
    opt = optimizer(model.parameters(), lr=1e-2)
    scheduler = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: 1 / (1 + s))
    table = dict(bucket=np.array([0] * 20), weight=np.full(20, 0.05, np.float32))
    return model, opt, scheduler, train_data.Sampler(table, B=4, seed=seed)


def step(model, opt, scheduler, sampler):
    rows, _ = sampler.next()
    model.linear(torch.randn(len(rows), 4096, device=model.linear.weight.device)).square().mean().backward()
    opt.step()
    scheduler.step()
    opt.zero_grad(set_to_none=True)
    return rows.tolist()


def roundtrip(tmp_path, optimizer=torch.optim.AdamW, device="cpu"):
    a = setup(0, optimizer)
    a[0].to(device)
    for _ in range(3):
        step(*a)
    train.save_checkpoint(tmp_path, 3, *a, best_val=0.5, bad_evals=2, best=True)
    want = [step(*a) for _ in range(2)]

    b = setup(1, optimizer)  # 다른 가중치에서 시작
    b[0].to(device)
    held = b[0].linear.weight
    assert train.latest_checkpoint(tmp_path) == tmp_path / "step_3"
    assert train.load_checkpoint(tmp_path / "step_3", *b) == (3, 0.5, 2)
    assert b[0].linear.weight is held  # 만든 객체에 그대로 불러온다
    assert [step(*b) for _ in range(2)] == want
    for x, y in zip(a[0].parameters(), b[0].parameters()):
        assert torch.equal(x, y)
    assert a[2].state_dict() == b[2].state_dict()


def test_checkpoint_roundtrip(tmp_path):
    roundtrip(tmp_path)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="GPU 없음")
def test_checkpoint_roundtrip_adamw8bit(tmp_path):
    bnb = pytest.importorskip("bitsandbytes")
    roundtrip(tmp_path, bnb.optim.AdamW8bit, "cuda")


def test_keeps_last_three_and_best(tmp_path):
    a = setup(0)
    for n in (5, 10, 20, 100, 200):
        train.save_checkpoint(tmp_path, n, *a, best_val=1.0, bad_evals=0, best=n == 5)
    assert sorted(p.name for p in tmp_path.iterdir()) == ["best", "step_100", "step_20", "step_200"]
    assert train.latest_checkpoint(tmp_path) == tmp_path / "step_200"
