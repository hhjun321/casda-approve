"""Severstal RLE: column-major, 시작 위치 1-based, 공백 구분."""
import numpy as np


def decode(rle, h=256, w=1600):
    a = np.array(rle.split(), dtype=np.int64)
    flat = np.zeros(h * w, np.uint8)
    for start, length in zip(a[0::2] - 1, a[1::2]):
        flat[start:start + length] = 1
    return flat.reshape(w, h).T


def encode(mask):
    flat = np.concatenate([[0], np.asarray(mask, bool).ravel(order="F"), [0]]).astype(np.int8)
    edges = np.flatnonzero(np.diff(flat))
    starts, ends = edges[0::2], edges[1::2]
    return " ".join(f"{s + 1} {e - s}" for s, e in zip(starts, ends))
