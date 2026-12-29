"""Stage 1 quick validation: components, leak, cell features, tertiles, clusters, leaves."""
import pickle, numpy as np, pandas as pd, cv2
from multiprocessing import Pool
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from common import *


def work(args):
    iid, rles = args
    g = gray(iid)
    f, dk = image_cells(g)
    occ = np.zeros(100, bool)  # cells overlapping any defect
    for r in rles:
        m = dec(r)
        occ |= m.reshape(4, C, 25, C).any(axis=(1, 3)).ravel()
    return iid, f, dk, occ


def subtype(m):
    ys, xs = np.nonzero(m)
    pts = np.stack([xs, ys], 1).astype(np.float64)
    ev = np.linalg.eigvalsh(np.cov(pts.T)) if len(pts) > 2 else np.array([1, 1.])
    lin = 1 - ev[0] / (ev[1] + 1e-9)
    hh, ww = m.shape; asp = max(hh, ww) / max(1, min(hh, ww))
    cnt, _ = cv2.findContours(m.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    hull = cv2.contourArea(cv2.convexHull(np.vstack(cnt)))
    sol = m.sum() / max(hull, 1)
    if lin > 0.7: return 'linear_scratch'
    if asp > 3: return 'elongated'
    if sol > 0.8: return 'compact_blob'
    return 'irregular'


if __name__ == '__main__':
    t, s, clean = load_tables()
    rep = []
    tr = t[t.Split == 'train']
    leak = set(tr.ImageId) & set(s[s.Split != 'train'].ImageId)
    rep.append(f'[leak] train∩(val|test) = {len(leak)}  | clean∩split = {len(set(clean) & set(s.ImageId))}')
    # components
    comps = []
    for _, r in tr.iterrows():
        m = dec(r.EncodedPixels)
        n, lab, st, _ = cv2.connectedComponentsWithStats(m, connectivity=8)
        for i in range(1, n):
            x, y, w, h, a = st[i]
            if a < CUT[r.ClassId]: continue
            cm = lab[y:y+h, x:x+w] == i
            comps.append(dict(img=r.ImageId, cls=r.ClassId, x=x, y=y, w=w, h=h, area=a, m=np.packbits(cm), mshape=cm.shape, sub=subtype(cm)))
    cd = pd.DataFrame(comps)
    rep.append(f'[comps] kept {len(cd)} | per class {cd.cls.value_counts().sort_index().to_dict()}')
    # features
    rl = tr.groupby('ImageId').EncodedPixels.apply(list).to_dict()
    jobs = [(i, rl[i]) for i in rl] + [(i, []) for i in clean]
    with Pool(8) as p:
        res = p.map(work, jobs, chunksize=32)
    F = {i: (f, dk, occ) for i, f, dk, occ in res}
    # tertiles from clean non-dark cells (G2-c)
    cf = np.concatenate([F[i][0][F[i][1] < 0.5] for i in clean])
    edges = [np.percentile(cf[:, k], [100/3, 200/3]) for k in range(5)]
    rep.append('[tertile edges from clean] ' + ', '.join(f'{n}={e.round(3).tolist()}' for n, e in zip(FEATS, edges)))
    keys = {i: keys_of(F[i][0], edges) for i in F}
    darkcell = np.mean([(F[i][1] >= 0.5).mean() for i in clean])
    rep.append(f'[dark] clean images with dark cell {np.mean([(F[i][1] >= 0.5).any() for i in clean]):.3f}, dark cell share {darkcell:.3f}')
    bg = lambda i: (F[i][1] < 0.5) & ~F[i][2]
    # clusters per class (D1~D3)
    clus = {}
    for c in (1, 2, 3, 4):
        ims = sorted(cd[cd.cls == c].img.unique())
        X = np.sqrt(np.array([hist(keys[i], bg(i)) for i in ims]))
        best = (1, None, -1)
        for k in range(2, 9):
            km = KMeans(k, n_init=10, random_state=42).fit(X)
            if np.bincount(km.labels_).min() < 30: continue
            sc = silhouette_score(X, km.labels_)
            if sc > best[2]: best = (k, km, sc)
        k, km, sc = best
        lab = km.labels_ if km is not None else np.zeros(len(ims), int)
        cent = km.cluster_centers_ if km is not None else X.mean(0, keepdims=True)
        clus[c] = dict(ims=ims, lab=dict(zip(ims, lab)), cent=cent)
        rep.append(f'[cluster C{c}] images {len(ims)} K={k} silhouette={sc:.3f} sizes={np.bincount(lab).tolist()}')
    cd['clu'] = [clus[r.cls]['lab'][r.img] for r in cd.itertuples()]
    # leaves + merge <20 (G4/G5): merge into largest sibling within same class/cluster
    cd['leaf'] = cd.cls.astype(str) + '/' + cd.clu.astype(str) + '/' + cd['sub']
    vc = cd.leaf.value_counts()
    rep.append(f'[leaves before merge] {len(vc)} | <20: {(vc < 20).sum()} ({vc[vc < 20].sum()} masks)')
    for lf in vc[vc < 20].index:
        c, k, _ = lf.split('/')
        sib = cd[(cd.cls == int(c)) & (cd.clu == int(k)) & (cd.leaf != lf)].leaf.value_counts()
        sib = sib[sib >= 20]
        if len(sib): cd.loc[cd.leaf == lf, 'leaf'] = sib.index[0]
    vc = cd.leaf.value_counts()
    rep.append(f'[leaves after merge] {len(vc)} | min size {vc.min()} | <20 left {(vc < 20).sum()}')
    for c in (1, 2, 3, 4):
        g = cd[cd.cls == c]
        rep.append(f'  C{c} subtype mix ' + str(g['sub'].value_counts().to_dict()))
    pickle.dump(dict(cd=cd, F=F, keys=keys, edges=edges, clus=clus, clean=clean), open(OUT + '/s1.pkl', 'wb'))
    open(OUT + '/s1.txt', 'w', encoding='utf-8').write('\n'.join(rep))
    print('\n'.join(rep))
