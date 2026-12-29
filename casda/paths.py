"""환경변수 DATA, SPLIT, OUT → 경로, 입력 목록, 원자적 쓰기."""
import os
from contextlib import contextmanager
from pathlib import Path

import cv2
import pandas as pd


def env(name):
    value = os.environ.get(name)
    if not value:
        raise SystemExit(f"환경변수 {name} 이(가) 필요합니다")
    return Path(value)


def train_table(data, split):
    """train.csv 중 split이 train인 행."""
    t = pd.read_csv(Path(data) / "train.csv")
    s = pd.read_csv(split, comment="#")
    return t[t.ImageId.isin(s[s.Split == "train"].ImageId)]


def image_lists(data, split, limit=None):
    """(train 결함 이미지, clean 이미지). clean = train.csv에 없는 이미지."""
    defect = sorted(train_table(data, split).ImageId.unique())
    labeled = set(pd.read_csv(Path(data) / "train.csv").ImageId)
    clean = sorted(p.name for p in (Path(data) / "train_images").glob("*.jpg") if p.name not in labeled)
    return defect[:limit], clean[:limit]


def read_gray(data, image_id):
    path = Path(data) / "train_images" / image_id
    img = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise FileNotFoundError(path)
    return img


@contextmanager
def atomic(path):
    """임시 파일에 쓴 뒤 교체한다. 중단된 실행의 반쪽 산출물을 '있음'으로 보고 건너뛰지 않게."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name("tmp_" + path.name)
    yield tmp
    os.replace(tmp, path)
