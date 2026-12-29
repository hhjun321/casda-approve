"""Stage 2 quick validation: zoom crops (Z6/Z7), exclusions (K1', S1'), buckets, region shares (W3), holdout."""
import pickle, numpy as np, pandas as pd, cv2
from common import *

MARGIN, ZMIN, ZMAX, GEN = 32, 2, 4, 512
c64 = lambda v: int(np.ceil(v / 64) * 64)

if __name__ == '__main__':
    d = pickle.load(open(OUT + '/s1.pkl', 'rb')); cd = d['cd']
    t, _, _ = load_tables(); tr = t[t.Split == 'train']
    rng = np.random.default_rng(42)
    rows = []
    for iid, g in cd.groupby('img'):
        im = gray(iid); dm = dark_mask(im)
        cm = {r.ClassId: dec(r.EncodedPixels).astype(bool) for r in tr[tr.ImageId == iid].itertuples()}
        for r in g.itertuples():
            same = cm[r.cls]; other = np.zeros_like(same)
            for k, v in cm.items():
                if k != r.cls: other |= v
            L = max(r.w, r.h)
            if L <= 256:
                cw, ch = min(r.w + MARGIN, W), min(r.h + MARGIN, H)
                z = float(np.clip(GEN / max(cw, ch), ZMIN, ZMAX))
                cands = []
                for _ in range(5):  # jitter inside margin, keep lowest dark
                    x0 = int(np.clip(r.x - (cw - r.w) // 2 + rng.integers(-8, 9), 0, W - cw))
                    y0 = int(np.clip(r.y - (ch - r.h) // 2 + rng.integers(-8, 9), 0, H - ch))
                    cands.append((dm[y0:y0+ch, x0:x0+cw].mean(), x0, y0))
                dk, x0, y0 = min(cands); kind = 'zoom'
            else:  # wide: z=2, 256 window, T1' prefer no cut defect then low dark
                cw = ch = 256; z = 2.0; cands = []
                for _ in range(8):
                    x0 = int(rng.integers(max(0, r.x - 256 + 64), min(W - 256, r.x + r.w - 64) + 1))
                    win = same[:, x0:x0+256]
                    cut = win[:, 0].any() or win[:, -1].any()
                    cands.append((cut, dm[:, x0:x0+256].mean(), x0, 0))
                cut, dk, x0, y0 = min(cands); kind = 'window'
            box = (slice(y0, y0 + ch), slice(x0, x0 + cw))
            mk = same[box]
            band = cv2.dilate(mk.astype(np.uint8), np.ones((17, 17), np.uint8)).astype(bool) & ~mk
            gw, gh = c64(cw * z), c64(ch * z)
            rows.append(dict(cls=r.cls, img=iid, kind=kind, z=z, gw=gw, gh=gh, dark=dk,
                             other=bool(other[box].any()), fin=mk.mean(), fband=band.mean(),
                             x0=x0, y0=y0, cw=cw, ch=ch))
    s = pd.DataFrame(rows)
    rep = []
    s['excl_dark'] = s.dark > 0.10; s['excl_other'] = s.other
    s['keep'] = ~s.excl_dark & ~s.excl_other
    for c, g in s.groupby('cls'):
        rep.append(f'C{c} crops {len(g)} | zoom {(g.kind=="zoom").mean():.2f} window {(g.kind=="window").mean():.2f} | '
                   f'excl dark {g.excl_dark.sum()} other-class {g.excl_other.sum()} | keep {g.keep.sum()} ({g.keep.mean():.1%})')
        z = g[g.kind == 'zoom'].z
        rep.append(f'    z p10/50/90 = {np.percentile(z, [10, 50, 90]).round(2).tolist()} | at cap 4: {(z >= 4).mean():.1%}')
        rep.append(f'    defect pixel share in crop: median {g.fin.median():.3f} (band {g.fband.median():.3f})')
    k = s[s.keep]
    px = k.gw * k.gh / 512 ** 2
    rep.append(f'[budget] gen px / 512^2 : p50 {px.median():.2f} p90 {px.quantile(.9):.2f} max {px.max():.2f} | over 1.0: {(px > 1.0).mean():.1%}')
    rep.append(f'[buckets] distinct {k.groupby(["gw","gh"]).ngroups} | top: ' +
               str(k.groupby(['gw', 'gh']).size().sort_values(ascending=False).head(8).to_dict()))
    rep.append(f'[up-scale check] min z = {s.z.min()} (>=2 → generate then shrink only)')
    # U1 overlap dedup: same image/class crops with IoU>0.5
    dup = 0
    for (iid, c), g in k.groupby(['img', 'cls']):
        b = g[['x0', 'y0', 'cw', 'ch']].values
        for i in range(len(b)):
            for j in range(i + 1, len(b)):
                ix = max(0, min(b[i,0]+b[i,2], b[j,0]+b[j,2]) - max(b[i,0], b[j,0]))
                iy = max(0, min(b[i,1]+b[i,3], b[j,1]+b[j,3]) - max(b[i,1], b[j,1]))
                inter = ix * iy; u = b[i,2]*b[i,3] + b[j,2]*b[j,3] - inter
                dup += inter / u > 0.5
    rep.append(f'[U1] crop pairs IoU>0.5 (merge candidates): {dup}')
    ims = np.array(sorted(k.img.unique())); rng.shuffle(ims); ho = set(ims[:int(len(ims) * .05)])
    rep.append(f'[S6 holdout 5% by image] images {len(ho)} crops {k.img.isin(ho).sum()} | per class {k[k.img.isin(ho)].cls.value_counts().sort_index().to_dict()}')
    # old design comparison: fixed 256 window at 2x defect share
    old = (cd.area / (256 * 256))
    rep.append(f'[vs old 256 window] defect share median old {old.median():.3f} → new {k.fin.median():.3f}')
    s.to_pickle(OUT + '/s2.pkl')
    open(OUT + '/s2.txt', 'w', encoding='utf-8').write('\n'.join(rep)); print('\n'.join(rep))
