"""학습 데이터 조립(numpy만): crop 조합, 샘플러, 배치, 영역 가중치 맵, 검증 세트. casda/train.py가 import."""
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd

from casda import crop_loader, crops, paths, rle, sampling
from casda.hierarchy import CLASSES, SUBTYPES

ZOOMS = (2, 3, 4, 6)
IN, BAND, OUTSIDE, IGNORE = 0, 1, 2, 3  # 영역 번호
MASKS = ("hint", "ring", "ignore")


def _load_npz(path):
    with np.load(path) as z:
        return {k: z[k] for k in z.files}


def compose(stage2, cap):
    """class c 행은 crops_cap{cap[c]}.npz에서. 가중치는 합친 표에서 다시 계산."""
    files = {n: _load_npz(Path(stage2) / f"crops_cap{n}.npz") for n in sorted(set(cap.values()))}
    first = next(iter(files.values()))
    table = {k: v.copy() for k, v in first.items()}
    for c in CLASSES:
        part = files[cap[str(c)]]
        if not np.array_equal(part["defect_id"], first["defect_id"]):
            raise ValueError("crops_cap*.npz의 행 순서가 다릅니다")
        m = first["class_id"] == c
        for k in table:
            table[k][m] = part[k][m]
    table["weight"] = sampling.weights(table["class_id"], table["split"], table["keep"], table["overlap_k"])
    return table


def bucket_batch(B, bucket):
    """512x512 배치 B에서 면적에 반비례한 bucket 배치."""
    w, h = crops.BUCKETS[bucket]
    return max(1, round(B * crops.CANVAS ** 2 / (w * h)))


class Sampler:
    """bucket 확률 ∝ W_b / B_b, bucket 안에서 가중치 비례 복원 추출. crop 노출이 가중치에 비례한다."""

    def __init__(self, table, B, seed):
        weight, bucket = np.asarray(table["weight"], float), np.asarray(table["bucket"])
        self.rng = np.random.default_rng(seed)
        self.buckets = [int(b) for b in np.unique(bucket[weight > 0])]
        self.rows = {b: np.flatnonzero((bucket == b) & (weight > 0)) for b in self.buckets}
        self.within = {b: weight[r] / weight[r].sum() for b, r in self.rows.items()}
        self.size = {b: bucket_batch(B, b) for b in self.buckets}
        p = np.array([weight[self.rows[b]].sum() / self.size[b] for b in self.buckets])
        self.p = p / p.sum()

    def next(self):
        """(crop 행 번호, crop마다의 seed). seed가 위치와 뒤집기를 정한다."""
        b = self.buckets[self.rng.choice(len(self.buckets), p=self.p)]
        rows = self.rng.choice(self.rows[b], size=self.size[b], p=self.within[b])
        return rows, self.rng.integers(2 ** 63, size=len(rows))

    @property
    def state(self):
        return self.rng.bit_generator.state

    @state.setter
    def state(self, value):
        self.rng.bit_generator.state = value

    def peek(self):
        """다음 배치의 행 번호. 상태는 그대로."""
        state = self.state
        rows, _ = self.next()
        self.state = state
        return rows


def prompt(class_id, subtype, bg_group, z):
    zoom = min(ZOOMS, key=lambda v: abs(v - z))
    return f"{SUBTYPES[subtype]}, steel defect class {class_id}, on bg_g{bg_group} surface, zoom {zoom}x"


def region_map(hint, ring, ignore):
    """8배 max-pool 뒤 칸마다 hint > ignore > ring > 바깥."""
    h, w = hint.shape

    def pool(m):
        return m.reshape(h // 8, 8, w // 8, 8).any((1, 3))

    out = np.full((h // 8, w // 8), OUTSIDE, np.int64)
    out[pool(ring)] = BAND
    out[pool(ignore)] = IGNORE
    out[pool(hint)] = IN
    return out


class _Center:
    """검증용 rng: 허용 범위 가운데, 넓은 결함은 검은 영역이 가장 적은 후보."""

    def integers(self, lo, hi):
        return (lo + hi - 1) // 2

    def choice(self, n, p):
        return int(np.argmax(p))


class CropData:
    def __init__(self, data, out, cap):
        out = Path(out)
        self.data = data
        self.table = compose(out / "stage2", cap)
        self.wide = _load_npz(out / "stage2" / "wide_windows.npz")
        df = pd.read_csv(out / "stage1" / "defects.csv", keep_default_na=False)
        self.defects = dict(tuple(df.groupby("image_id")))
        mask = pd.read_csv(out / "stage1" / "steel_mask.csv", keep_default_na=False)
        self.dark_rle = dict(zip(mask.image_id, mask.dark_rle))
        self.val_rows = np.flatnonzero((self.table["split"] == "val") & self.table["keep"])
        self._image = lru_cache(maxsize=1024)(self._read)

    def _read(self, image_id):
        return paths.read_gray(self.data, image_id), rle.decode(self.dark_rle[image_id])

    def _load(self, i, rng):
        crop = crop_loader.row(self.table, i)
        image, dark = self._image(crop["image_id"])
        wide = crop_loader.wide_windows(self.wide, crop["defect_id"]) if crop["wide"] else None
        out = crop_loader.load(crop, image, dark, self.defects[crop["image_id"]], rng, wide)
        out["prompt"] = prompt(out["class_id"], out["subtype"], out["bg_group"], out["z"])
        return out

    def item(self, i, seed, flip=True):
        rng = np.random.default_rng(seed)
        out = self._load(i, rng)
        axes = tuple(axis for axis in (0, 1) if rng.random() < 0.5)
        if flip and axes:
            for k in ("image", *MASKS):
                out[k] = np.flip(out[k], axes).copy()
        return out

    def batch(self, rows, seeds, workers=0):
        """item 목록. 순서와 값은 workers와 무관."""
        if not workers:
            return [self.item(i, s) for i, s in zip(rows, seeds)]
        # shortcut: 배치 안에서만 병렬(prefetch 없음, resume가 단순). GPU가 기다리면 prefetch를 넣는다.
        with ThreadPoolExecutor(workers) as ex:
            return list(ex.map(self.item, rows, seeds))

    def val_item(self, n, seed):
        """n번째 검증 crop. 위치, noise seed, timestep이 고정."""
        out = self._load(self.val_rows[n], _Center())
        rng = np.random.default_rng([seed, n])
        out["noise_seed"], out["timestep"] = int(rng.integers(2 ** 62)), int(rng.integers(1000))
        return out

    def val_batches(self, B):
        """같은 bucket끼리 묶은 검증 순번 목록."""
        out = []
        bucket = self.table["bucket"][self.val_rows]
        for b in np.unique(bucket):
            n, size = np.flatnonzero(bucket == b), bucket_batch(B, int(b))
            out += [n[i:i + size].tolist() for i in range(0, len(n), size)]
        return out
