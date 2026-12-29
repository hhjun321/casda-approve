# V4: bucket schemes. crop (cw,ch native) * z -> target. Fixed buckets: extend native crop to bucket aspect (more context, no pad).
import numpy as np, pandas as pd
from common import OUT
s = pd.read_pickle(OUT + '/s2.pkl'); s = s[~s.excl_dark & ~s.other]
c64 = lambda v, st: np.ceil(v / st) * st
for st in (64, 128):
    k = s.assign(gw=c64(s.cw * s.z, st), gh=c64(s.ch * s.z, st))
    print(f'step {st}: buckets {k.groupby(["gw","gh"]).ngroups}')
# fixed list, long side 512, short side in {128,192,256,320,384,448,512} both orientations
fixed = sorted({(a, 512) for a in (128, 192, 256, 320, 384, 448, 512)} | {(512, a) for a in (128, 192, 256, 320, 384, 448)})
ar = np.array([w / h for w, h in fixed])
for nb_name, lst in [('13 (64-step short)', fixed), ('7 (128-step short)', [f for f in fixed if min(f) in (128, 256, 384, 512)])]:
    a = np.array([w / h for w, h in lst]); r = (s.cw / s.ch).values
    # pick bucket with smallest aspect gap that does not cut crop: bucket aspect >= or <= handled by extending the short dim
    idx = np.abs(np.log(a)[None] - np.log(r)[:, None]).argmin(1)
    ba = a[idx]
    extra = np.where(ba > r, ba / r, r / ba) - 1  # extra native context fraction
    print(f'fixed {nb_name}: used {len(set(idx))} | extra context p50 {np.median(extra):.2f} p90 {np.percentile(extra,90):.2f}')
