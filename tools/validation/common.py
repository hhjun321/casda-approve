import numpy as np, pandas as pd, cv2, os
H, W, C = 256, 1600, 64
ROOT = 'D:/project/severstal-steel-defect-detection'
IMG = ROOT + '/train_images'
SPLIT = 'D:/project/severstal_project/splits/split_70_15_15_seed42.csv'
OUT = os.path.dirname(os.path.abspath(__file__)) + '/out'
os.makedirs(OUT, exist_ok=True)
CUT = {1: 171, 2: 413, 3: 97, 4: 142}  # Q3 lower 2.5σ (measured)
FEATS = ['local_variance', 'edge_density', 'texture_entropy', 'frequency_energy', 'orientation_consistency']


def dec(r):
    a = np.array(r.split(), dtype=np.int64); m = np.zeros(H * W, np.uint8)
    for st, ln in zip(a[0::2] - 1, a[1::2]): m[st:st + ln] = 1
    return m.reshape(W, H).T


def load_tables():
    t = pd.read_csv(ROOT + '/train.csv')
    s = pd.read_csv(SPLIT, comment='#')
    allimg = sorted(os.listdir(IMG))
    t = t.merge(s[['ImageId', 'Split']], on='ImageId', how='left')
    clean = sorted(set(allimg) - set(t.ImageId))
    return t, s, clean


def gray(iid):
    return cv2.imread(f'{IMG}/{iid}', cv2.IMREAD_GRAYSCALE)


def dark_mask(g):
    d = (cv2.blur(g, (15, 15)) < 20).astype(np.uint8)
    return cv2.morphologyEx(d, cv2.MORPH_OPEN, np.ones((15, 15), np.uint8)).astype(bool)


def cell_feats(c):
    c = c.astype(np.float32)
    gx = cv2.Sobel(c, cv2.CV_32F, 1, 0); gy = cv2.Sobel(c, cv2.CV_32F, 0, 1)
    mag = np.sqrt(gx * gx + gy * gy)
    h = np.histogram(c, 32, (0, 256))[0] / c.size; h = h[h > 0]
    F = np.abs(np.fft.fftshift(np.fft.fft2(c - c.mean()))) ** 2
    yy, xx = np.mgrid[-32:32, -32:32]; r = np.sqrt(xx * xx + yy * yy)
    hf = F[r > 8].sum() / (F.sum() + 1e-9)
    jxx, jyy, jxy = (gx * gx).mean(), (gy * gy).mean(), (gx * gy).mean()
    coh = np.sqrt((jxx - jyy) ** 2 + 4 * jxy ** 2) / (jxx + jyy + 1e-9)
    return [c.var(), mag.mean(), -(h * np.log2(h)).sum(), hf, coh]


def image_cells(g):
    """100 cells x 5 feats + dark fraction per cell (row-major 4x25)."""
    dm = dark_mask(g); out = []; dk = []
    for i in range(H // C):
        for j in range(W // C):
            out.append(cell_feats(g[i*C:(i+1)*C, j*C:(j+1)*C]))
            dk.append(dm[i*C:(i+1)*C, j*C:(j+1)*C].mean())
    return np.array(out, np.float32), np.array(dk, np.float32)


def keys_of(feats, edges):
    k = np.zeros(len(feats), np.int64)
    for f in range(5):
        k = k * 3 + np.digitize(feats[:, f], edges[f])
    return k  # 0..242


def hist(keys, sel):
    h = np.bincount(keys[sel], minlength=243).astype(np.float64)
    return h / h.sum() if h.sum() else h
