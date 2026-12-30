"""ControlNet 학습 진입점. 환경변수 DATA(원본), OUT(stage1·stage2 산출물), CKPT(checkpoint 폴더)."""
import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", type=Path, default=ROOT / "configs" / "train_default.json")
    p.add_argument("--resume", choices=["latest"], help="CKPT의 가장 최근 step에서 이어서")
    a = p.parse_args(argv)
    from casda import paths, train  # torch 없이 --help가 되게 여기서

    cfg = json.loads(a.config.read_text(encoding="utf-8"))
    train.train(cfg, paths.env("DATA"), paths.env("OUT"), paths.env("CKPT"), a.resume)


if __name__ == "__main__":
    main()
