"""Stage 3 quick validation with REAL defect texture as stand-in for generated defects.
Checks: empty-fill metric separability (R1-3'), clean assignment + reuse<=2 (D4/X5),
ring placement + brightness + dark/overlap (D5/X6/Z4), count per image (X3),
blending BGD (U3/X8), band quality spread (X9), labels (X11)."""
import pickle, numpy as np, pandas as pd, cv2
from common import *

N_PER_CLASS = 60
rng = np.random.default_rng(42)


def contrast(g, m):
    band = cv2.dilate(m.astype(np.uint8), np.ones((17, 17), np.uint8)).astype(bool) & ~m
    return abs(g[m].mean() - g[band].mean()) / (g[band].std() + 1.0)


def cell_block(x, y, w, h):
    return (y // C, min(3, (y + h - 1) // C), x // C, min(24, (x + w - 1) // C))


def ring_idx(r0, r1, c0, c1, with_fp):
    idx = []
    for i in range(max(0, r0 - 1), min(3, r1 + 1) + 1):
        for j in range(max(0, c0 - 1), min(24, c1 + 1) + 1):
            inside = r0 <= i <= r1 and c0 <= j <= c1
            if with_fp or not inside: idx.append(i * 25 + j)
    return np.array(idx)


def seam_bgd(comp, clean, m8):
    edge = cv2.morphologyEx(m8.astype(np.uint8), cv2.MORPH_GRADIENT, np.ones((3, 3), np.uint8)).astype(bool)
    gm = lambda a: np.hypot(cv2.Sobel(a.astype(np.float32), cv2.CV_32F, 1, 0), cv2.Sobel(a.astype(np.float32), cv2.CV_32F, 0, 1))
    return np.abs(gm(comp) - gm(clean))[edge].mean()


if __name__ == '__main__':
    d = pickle.load(open(OUT + '/s1.pkl', 'rb'))
    cd, F, keys, clus, clean = d['cd'], d['F'], d['keys'], d['clus'], d['clean']
    rep = []
    # --- empty-fill metric: real defect vs same mask on clean bg ---
    smp = pd.concat([g.sample(min(len(g), 300), random_state=0) for _, g in cd.groupby('cls')])
    real, empty = [], []
    for r in smp.itertuples():
        m = np.unpackbits(r.m)[:r.mshape[0] * r.mshape[1]].reshape(r.mshape).astype(bool)
        pad = 16; g = gray(r.img)
        x0, y0 = max(0, r.x - pad), max(0, r.y - pad)
        full = np.zeros((H, W), bool); full[r.y:r.y + r.h, r.x:r.x + r.w] = m
        real.append((r.cls, contrast(g, full)))
        cg = gray(clean[rng.integers(len(clean))])
        empty.append((r.cls, contrast(cg, full)))
    real, empty = pd.DataFrame(real, columns=['c', 'v']), pd.DataFrame(empty, columns=['c', 'v'])
    for c in (1, 2, 3, 4):
        a, b = real[real.c == c].v.values, empty[empty.c == c].v.values
        auc = (a[:, None] > b[None, :]).mean()
        thr = np.percentile(b, 95)
        rep.append(f'[empty-fill C{c}] real p10/50 {np.percentile(a,[10,50]).round(2).tolist()} | empty p50/95 {np.percentile(b,[50,95]).round(2).tolist()} | AUC {auc:.3f} | real pass @empty-p95 {np.mean(a > thr):.1%}')
    # --- clean assignment (D4/X5) ---
    darkfrac = {i: F[i][1].mean() for i in clean}
    assign = {}
    for c in (1, 2, 3, 4):
        X = np.sqrt(np.array([hist(keys[i], F[i][1] < 0.5) for i in clean]))
        dist = ((X[:, None, :] - clus[c]['cent'][None]) ** 2).sum(-1)
        assign[c] = pd.DataFrame(dict(img=clean, k=dist.argmin(1), d=dist.min(1), dark=[darkfrac[i] for i in clean]))
        rep.append(f'[assign C{c}] clean per cluster {assign[c].k.value_counts().sort_index().to_dict()}')
    # --- defects per image distribution (X3) ---
    per = cd.groupby(['img', 'cls']).size()
    p95 = {c: int(np.percentile(per.xs(c, level=1), 95)) for c in (1, 2, 3, 4)}
    rep.append(f'[X3] defects per image p95 cap {p95}')
    # --- placement + compose ---
    used = {}
    out, viz = [], []
    for c in (1, 2, 3, 4):
        A = assign[c].sort_values(['dark', 'd'])  # low dark first, then similarity
        src = cd[cd.cls == c]
        for _ in range(N_PER_CLASS):
            k = int(rng.integers(len(clus[c]['cent'])))
            pool = A[(A.k == k) & A.img.map(lambda i: used.get(i, 0) < 2)]
            if not len(pool): pool = A[A.img.map(lambda i: used.get(i, 0) < 2)]
            nid = pool.img.iloc[0]; used[nid] = used.get(nid, 0) + 1
            bgc = cv2.imread(f'{IMG}/{nid}'); bgg = cv2.cvtColor(bgc, cv2.COLOR_BGR2GRAY); dm = dark_mask(bgg)
            cand = src[src.clu == k]
            n_def = int(min(p95[c], rng.choice(per.xs(c, level=1).values)))
            occupied = np.zeros((H, W), bool); comp = {m: bgc.copy() for m in ('hard', 'normal', 'mixed')}
            labels = []
            for r in cand.sample(min(n_def, len(cand)), random_state=int(rng.integers(1e9))).itertuples():
                m = np.unpackbits(r.m)[:r.mshape[0] * r.mshape[1]].reshape(r.mshape).astype(np.uint8)
                sg = cv2.imread(f'{IMG}/{r.img}')
                pad = 16
                x0, y0 = max(0, r.x - pad), max(0, r.y - pad); x1, y1 = min(W, r.x + r.w + pad), min(H, r.y + r.h + pad)
                tex = sg[y0:y1, x0:x1]; mm = np.zeros(tex.shape[:2], np.uint8); mm[r.y - y0:r.y - y0 + r.h, r.x - x0:r.x - x0 + r.w] = m
                # X4/Z3: flip + scale 0.75-1.25 on native mask
                if rng.random() < .5: tex, mm = tex[:, ::-1], mm[:, ::-1]
                if rng.random() < .5: tex, mm = tex[::-1], mm[::-1]
                s = rng.uniform(.75, 1.25)
                nh, nw = min(H, int(tex.shape[0] * s)), min(W, int(tex.shape[1] * s))
                tex = cv2.resize(np.ascontiguousarray(tex), (nw, nh), interpolation=cv2.INTER_AREA if s < 1 else cv2.INTER_LINEAR)
                mm = cv2.resize(np.ascontiguousarray(mm), (nw, nh), interpolation=cv2.INTER_NEAREST)
                if mm.sum() == 0: continue
                # source ring hist
                r0, r1, c0, c1 = cell_block(r.x, r.y, r.w, r.h)
                ri = ring_idx(r0, r1, c0, c1, False); sk = keys[r.img][ri]; sk = sk[(F[r.img][1][ri] < .5)]
                hs = np.bincount(sk, minlength=243) / max(1, len(sk))
                # candidate sites on 64 grid
                sites = []
                for ty in range(0, max(1, H - nh + 1), C):
                    for tx in range(0, max(1, W - nw + 1), C):
                        b = cell_block(tx, ty, nw, nh); ti = ring_idx(*b, True)
                        tk = keys[nid][ti]; ok = F[nid][1][ti] < .5
                        ht = np.bincount(tk[ok], minlength=243) / max(1, ok.sum())
                        sites.append((np.minimum(hs, ht).sum(), tx, ty))
                sites.sort(reverse=True); top = sites[:5]
                placed = False
                for _try in range(10):
                    p = np.array([t[0] for t in top]) + 1e-6
                    _, tx, ty = top[rng.choice(len(top), p=p / p.sum())]
                    tx = int(np.clip(tx + rng.integers(-32, 33), 0, W - nw)); ty = int(np.clip(ty + rng.integers(-32, 33), 0, H - nh))
                    m8 = cv2.dilate(mm, np.ones((17, 17), np.uint8)).astype(bool)
                    reg = (slice(ty, ty + nh), slice(tx, tx + nw))
                    if (dm[reg] & m8).any() or (occupied[reg] & m8).any(): continue
                    bd = abs(float(tex[..., 0][~mm.astype(bool)].mean()) - float(bgg[reg][~mm.astype(bool)].mean()))
                    if bd > 30: continue
                    placed = True; break
                if not placed: out.append(dict(c=c, ok=False)); continue
                full8 = np.zeros((H, W), bool); full8[reg] = m8; fullm = np.zeros((H, W), bool); fullm[reg] = mm.astype(bool)
                occupied |= full8
                # hard paste
                comp['hard'][reg][m8] = tex[m8]
                ctr = (tx + nw // 2, ty + nh // 2)
                mask255 = (m8 * 255).astype(np.uint8)
                try:
                    comp['normal'] = cv2.seamlessClone(np.ascontiguousarray(tex), comp['normal'], mask255, ctr, cv2.NORMAL_CLONE)
                    comp['mixed'] = cv2.seamlessClone(np.ascontiguousarray(tex), comp['mixed'], mask255, ctr, cv2.MIXED_CLONE)
                except cv2.error:
                    out.append(dict(c=c, ok=False, err='clone')); continue
                labels.append((fullm, full8))
                out.append(dict(c=c, ok=True, nid=nid, bd=bd, score=top[0][0],
                                dark_hit=bool((dm & full8).any())))
            if not labels: continue
            cg = cv2.cvtColor(comp['normal'], cv2.COLOR_BGR2GRAY)
            for mth in ('hard', 'normal', 'mixed'):
                g2 = cv2.cvtColor(comp[mth], cv2.COLOR_BGR2GRAY)
                for fullm, full8 in labels:
                    out.append(dict(c=c, bgd_m=mth, bgd=seam_bgd(g2, bgg, full8)))
            # X11 labels: per-component bbox; X9 band quality
            lab_cnt = 0
            for fullm, full8 in labels:
                n, _, st, _ = cv2.connectedComponentsWithStats(fullm.astype(np.uint8), connectivity=8)
                lab_cnt += n - 1
                out.append(dict(c=c, q=contrast(cg, fullm)))
            out.append(dict(c=c, nlab=lab_cnt, nplace=len(labels)))
            if len(viz) < 8 and len(labels) >= 1:
                v = comp['normal'].copy()
                for fullm, _ in labels:
                    ys, xs = np.nonzero(fullm); cv2.rectangle(v, (xs.min(), ys.min()), (xs.max(), ys.max()), (0, 0, 255), 2)
                    cnt, _ = cv2.findContours(fullm.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                    cv2.drawContours(v, cnt, -1, (0, 255, 0), 1)
                cv2.putText(v, f'C{c} {nid} n={len(labels)}', (8, 22), cv2.FONT_HERSHEY_SIMPLEX, .7, (0, 255, 255), 2)
                viz.append(np.vstack([bgc, v]))
    o = pd.DataFrame(out)
    pl = o[o.ok.notna()]
    for c in (1, 2, 3, 4):
        g = pl[pl.c == c]
        rep.append(f'[place C{c}] tried {len(g)} placed {int(g.ok.sum())} ({g.ok.mean():.1%}) | dark hit {int(g.dark_hit.fillna(False).sum())} | brightness diff p50 {g.bd.median():.1f} | top-site score p50 {g.score.median():.3f}')
    b = o.dropna(subset=['bgd_m'])
    rep.append('[BGD seam, lower=better] ' + str(b.groupby('bgd_m').bgd.mean().round(2).to_dict()))
    q = o.q.dropna()
    rep.append(f'[X9 band quality spread] p10/50/90 {np.percentile(q,[10,50,90]).round(2).tolist()} std {q.std():.2f}')
    n = o.dropna(subset=['nlab'])
    rep.append(f'[X11 labels] placements {int(n.nplace.sum())} → component labels {int(n.nlab.sum())}')
    rep.append(f'[reuse] max uses per clean image {max(used.values())} | images used {len(used)}')
    cv2.imwrite(OUT + '/s3_samples.png', np.vstack(viz))
    open(OUT + '/s3.txt', 'w', encoding='utf-8').write('\n'.join(rep)); print('\n'.join(rep))
