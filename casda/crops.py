"""SOP 2단계 4번: 줌 crop 기하, 넓은 결함 창 후보(S7), 겹침 무리(S6). 좌표는 원본 px."""
import numpy as np

H, W = 256, 1600
PAD = 16
MAX_SIDE = 256  # 여백 상자의 긴 변이 이보다 크면 넓은 결함
CANVAS = 512
BUCKETS = ((512, 512), (128, 512), (256, 512), (384, 512), (512, 128), (512, 256), (512, 384))  # (가로, 세로)
CAPS = (3, 4, 6)
DARK_MAX = 0.1
STRIDE = 64
IOU_LINK = 0.5


def dark_frac(dark, x, y, w, h):
    return float(dark[y:y + h, x:x + w].mean())


def geometry(x, y, w, h, cap):
    """bbox 하나의 배율, bucket, 창 크기, 창 왼쪽 위 허용 범위(양 끝 포함)."""
    w0, h0 = w + 2 * PAD, min(h + 2 * PAD, H)
    long = max(w0, h0)
    if long > MAX_SIDE:
        return dict(wide=True, z=2.0, bucket=0, win_w=MAX_SIDE, win_h=MAX_SIDE,
                    x_min=-1, x_max=-1, y_min=-1, y_max=-1)
    z = min(cap, CANVAS / long)
    bucket = 0
    if w0 != h0:  # 짧은 변이 상자를 덮는 것 중 가장 작은 bucket
        ids, side, short = ((4, 5, 6), 1, h0) if w0 > h0 else ((1, 2, 3), 0, w0)
        bucket = next((b for b in ids if BUCKETS[b][side] >= short * z - 1e-6), 0)
    win_w, win_h = (round(s / z) for s in BUCKETS[bucket])

    def span(lo, size, win, limit):
        a, b = max(0, lo - PAD), min(limit, lo + size + PAD)
        return max(0, b - win), min(a, limit - win)

    x_min, x_max = span(x, w, win_w, W)
    y_min, y_max = span(y, h, win_h, H)
    return dict(wide=False, z=float(z), bucket=bucket, win_w=win_w, win_h=win_h,
                x_min=x_min, x_max=x_max, y_min=y_min, y_max=y_max)


def wide_candidates(x, w, others, dark):
    """(x0 int16, 검은 비율 float32, boundary_ok). others: 다른 모든 결함의 (x, w). 창 높이는 이미지 전체."""
    cand = [x0 for x0 in range(0, W - MAX_SIDE + 1, STRIDE) if x <= x0 + MAX_SIDE // 2 < x + w]
    frac = {x0: dark_frac(dark, x0, 0, MAX_SIDE, H) for x0 in cand}
    lit = [x0 for x0 in cand if frac[x0] <= DARK_MAX]
    good = [x0 for x0 in lit
            if all(o >= x0 and o + n <= x0 + MAX_SIDE
                   for o, n in others if o < x0 + MAX_SIDE and o + n > x0)]
    use = good or lit
    return np.array(use, np.int16), np.array([frac[x0] for x0 in use], np.float32), bool(good)


def _linked(a, b):
    """창 (x, y, w, h) 묶음 a, b 중 IoU >= IOU_LINK인 쌍이 있는가."""
    a, b = a[:, None, :].astype(float), b[None, :, :].astype(float)
    side = np.minimum(a[..., :2] + a[..., 2:], b[..., :2] + b[..., 2:]) - np.maximum(a[..., :2], b[..., :2])
    inter = side.clip(0).prod(axis=2)
    return bool((inter >= IOU_LINK * (a[..., 2:].prod(axis=2) + b[..., 2:].prod(axis=2) - inter)).any())


def overlap_sizes(windows):
    """windows: crop마다 (M,4) 창 배열. crop마다 이어진 무리 크기."""
    label = np.arange(len(windows))
    for i in range(len(windows)):
        for j in range(i):
            if label[i] != label[j] and _linked(windows[i], windows[j]):
                label[label == label[i]] = label[j]
    return np.bincount(label, minlength=len(windows))[label]


def wide_for_image(g, dark):
    """이미지 하나의 결함 표(tail 전부) → {defect_id: (x0, dark, boundary_ok)} (넓은 중심 결함만)."""
    out = {}
    for i, r in enumerate(g.itertuples()):
        if r.tail != "low" and geometry(r.x, r.y, r.w, r.h, CAPS[0])["wide"]:
            others = [(o.x, o.w) for j, o in enumerate(g.itertuples()) if j != i]
            out[r.defect_id] = wide_candidates(r.x, r.w, others, dark)
    return out


def crops_for_image(g, dark, cap, wide):
    """이미지 하나의 crop 행(중심 결함 = tail != low, g 순서)."""
    rows, windows = [], []
    for r in g[g["tail"] != "low"].itertuples():
        geo = geometry(r.x, r.y, r.w, r.h, cap)
        if geo["wide"]:
            x0, frac, _ = wide[r.defect_id]
            win = np.array([(x, 0, MAX_SIDE, H) for x in x0], int).reshape(-1, 4)
            keep = len(x0) > 0
            # 후보가 없으면 1.0
            center = float(frac.min()) if keep else 1.0
        else:
            x, y = (geo["x_min"] + geo["x_max"]) // 2, (geo["y_min"] + geo["y_max"]) // 2
            win = np.array([(x, y, geo["win_w"], geo["win_h"])])
            center = dark_frac(dark, x, y, geo["win_w"], geo["win_h"])
            keep = center <= DARK_MAX
        rows.append(dict(defect_id=r.defect_id, class_id=r.class_id, **geo, dark_center=center, keep=keep))
        windows.append(win)
    for key in {(r["class_id"], r["wide"]) for r in rows}:  # 같은 class, 일반끼리·넓은 것끼리
        idx = [i for i, r in enumerate(rows) if (r["class_id"], r["wide"]) == key]
        for i, k in zip(idx, overlap_sizes([windows[i] for i in idx])):
            rows[i]["overlap_k"] = int(k)
    return rows
