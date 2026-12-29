# V9: NORMAL vs MIXED clone — seam BGD and defect contrast retention (real defects on random clean)
import pickle, numpy as np, pandas as pd, cv2
from common import *
from s3 import seam_bgd
d = pickle.load(open(OUT + '/s1.pkl', 'rb')); cd, F, clean = d['cd'], d['F'], d['clean']
rng = np.random.default_rng(0)
cl = [i for i in clean if F[i][1].mean() == 0]
def ctr(g, m):
    band = cv2.dilate(m.astype(np.uint8), np.ones((17, 17), np.uint8)).astype(bool) & ~m
    return g[m].astype(float).mean() - g[band].astype(float).mean()
rows = []
smp = pd.concat([g.sample(min(len(g), 100), random_state=1) for _, g in cd.groupby('cls')])
for r in smp.itertuples():
    if r.w > 400 or r.h > 220: continue
    m = np.unpackbits(r.m)[:r.mshape[0] * r.mshape[1]].reshape(r.mshape).astype(bool)
    sg = gray(r.img); full = np.zeros((H, W), bool); full[r.y:r.y + r.h, r.x:r.x + r.w] = m
    c0 = ctr(sg, full)
    pad = 16; y0, x0 = max(0, r.y - pad), max(0, r.x - pad); y1, x1 = min(H, r.y + r.h + pad), min(W, r.x + r.w + pad)
    tex = cv2.cvtColor(sg[y0:y1, x0:x1], cv2.COLOR_GRAY2BGR); mm = full[y0:y1, x0:x1]
    m8 = cv2.dilate(mm.astype(np.uint8), np.ones((17, 17), np.uint8))
    bgg = gray(cl[rng.integers(len(cl))]); bg = cv2.cvtColor(bgg, cv2.COLOR_GRAY2BGR)
    th, tw = mm.shape; ty = int(rng.integers(0, H - th + 1)); tx = int(rng.integers(0, W - tw + 1))
    place = np.zeros((H, W), bool); place[ty:ty + th, tx:tx + tw] = mm
    p8 = np.zeros((H, W), bool); p8[ty:ty + th, tx:tx + tw] = m8.astype(bool)
    rec = dict(c=r.cls, src=c0)
    for name, flag in (('normal', cv2.NORMAL_CLONE), ('mixed', cv2.MIXED_CLONE)):
        try: out = cv2.seamlessClone(tex, bg, m8 * 255, (tx + tw // 2, ty + th // 2), flag)
        except cv2.error: break
        og = cv2.cvtColor(out, cv2.COLOR_BGR2GRAY)
        rec[name + '_bgd'] = seam_bgd(og, bgg, p8); rec[name + '_ctr'] = ctr(og, place)
    rows.append(rec)
x = pd.DataFrame(rows).dropna()
for n in ('normal', 'mixed'): x[n + '_keep'] = (x[n + '_ctr'] / x.src).clip(-2, 3)
print('n', len(x))
print(x.groupby('c')[['normal_bgd', 'mixed_bgd', 'normal_keep', 'mixed_keep']].median().round(2))
print('all', x[['normal_bgd', 'mixed_bgd', 'normal_keep', 'mixed_keep']].median().round(2).to_dict())
