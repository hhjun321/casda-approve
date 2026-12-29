# V2 data-driven per-class subtype thresholds: Otsu (per feature) vs GMM(BIC)
import numpy as np, pandas as pd
from skimage.filters import threshold_otsu
from sklearn.mixture import GaussianMixture
from common import OUT
x = pd.read_pickle(OUT + '/i2.pkl')
x['la'] = np.log(x.asp)
print('lin vs 1-1/asp^2 max abs diff:', np.abs(x.lin - (1 - 1 / x.asp**2)).max().round(4))
rows = []
for c, g in x.groupby('c'):
    ta = float(np.exp(threshold_otsu(g.la.values))); ts = float(threshold_otsu(g.sol.values))
    q = lambda v: np.percentile(v, [10, 50, 90]).round(2).tolist()
    print(f'C{c} n={len(g)} asp p10/50/90 {q(g.asp)} sol {q(g.sol)} | Otsu asp {ta:.2f} sol {ts:.3f}')
    def lab(r):
        if r.asp > ta: return 'linear_scratch'
        if r.sol < ts: return 'irregular'
        return 'compact_blob'
    g = g.assign(otsu=[lab(r) for r in g.itertuples()])
    print('   otsu 3종:', g.otsu.value_counts().to_dict())
    X = g[['la', 'sol']].values
    bic = {k: GaussianMixture(k, random_state=0, n_init=3).fit(X).bic(X) for k in range(1, 6)}
    k = min(bic, key=bic.get); gm = GaussianMixture(k, random_state=0, n_init=3).fit(X)
    cen = [(round(float(np.exp(m[0])), 2), round(float(m[1]), 3)) for m in gm.means_]
    print(f'   GMM BIC k={k} sizes {np.bincount(gm.predict(X)).tolist()} centers(asp,sol) {cen}')
