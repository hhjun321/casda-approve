# V6: empty-fill metric candidates. real defect (inside vs band) vs same mask on random clean.
import pickle, numpy as np, pandas as pd, cv2
from common import *
d = pickle.load(open(OUT + '/s1.pkl', 'rb')); cd, clean = d['cd'], d['clean']
rng = np.random.default_rng(0)
def feats(g, m):
    g = g.astype(np.float32)
    band = cv2.dilate(m.astype(np.uint8), np.ones((17, 17), np.uint8)).astype(bool) & ~m
    gm = np.hypot(cv2.Sobel(g, cv2.CV_32F, 1, 0), cv2.Sobel(g, cv2.CV_32F, 0, 1))
    ls = np.sqrt(np.maximum(cv2.blur(g * g, (5, 5)) - cv2.blur(g, (5, 5)) ** 2, 0))
    sd = g[band].std() + 1
    hi, _ = np.histogram(g[m], 32, (0, 256)); hb, _ = np.histogram(g[band], 32, (0, 256))
    ci, cb = np.cumsum(hi) / hi.sum(), np.cumsum(hb) / hb.sum()
    return dict(mean=abs(g[m].mean() - g[band].mean()) / sd,
                grad=abs(gm[m].mean() - gm[band].mean()) / (gm[band].std() + 1),
                lstd=abs(ls[m].mean() - ls[band].mean()) / (ls[band].std() + 1),
                ks=np.abs(ci - cb).max())
rows = []
smp = pd.concat([g.sample(min(len(g), 300), random_state=0) for _, g in cd.groupby('cls')])
for r in smp.itertuples():
    m = np.unpackbits(r.m)[:r.mshape[0] * r.mshape[1]].reshape(r.mshape).astype(bool)
    full = np.zeros((H, W), bool); full[r.y:r.y + r.h, r.x:r.x + r.w] = m
    rows.append(dict(c=r.cls, real=1, **feats(gray(r.img), full)))
    rows.append(dict(c=r.cls, real=0, **feats(gray(clean[rng.integers(len(clean))]), full)))
x = pd.DataFrame(rows); fs = ['mean', 'grad', 'lstd', 'ks']
# combined: max of per-feature rank-normalized vs empty distribution (percentile within empty)
for f in fs:
    e = np.sort(x[x.real == 0][f].values); x[f + '_p'] = np.searchsorted(e, x[f].values) / len(e)
x['comb'] = x[[f + '_p' for f in fs]].max(1)
out = []
for c in (1, 2, 3, 4):
    g = x[x.c == c]; row = {'c': c}
    for f in fs + ['comb']:
        a, b = g[g.real == 1][f].values, g[g.real == 0][f].values
        row[f + '_auc'] = round((a[:, None] > b[None]).mean() + 0.5 * (a[:, None] == b[None]).mean(), 3)
        row[f + '_pass@e95'] = round(float((a > np.percentile(b, 95)).mean()), 2)
    out.append(row)
print(pd.DataFrame(out).set_index('c').T)
print('--- threshold at real p10 (keep 90% real) -> empty false pass')
for c in (1, 2, 3, 4):
    g = x[x.c == c]
    for f in ('grad', 'comb'):
        t = np.percentile(g[g.real == 1][f], 10)
        print(f'C{c} {f}: empty pass {(g[g.real == 0][f] > t).mean():.2f}')
