# Is validation K=10 joint group g9 (diamond) / g3 (peeled) reproduced by CASDA-002 groups (AROMA feats)?
# usage: python g9cmp.py <casda002 OUT dir>
import sys, pickle, numpy as np, pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score
from common import *
d = pickle.load(open(OUT + '/s1.pkl', 'rb')); F, keys, cd, clean = d['F'], d['keys'], d['cd'], d['clean']
dimg = sorted(cd.img.unique()); ims = dimg + clean
X = np.sqrt(np.array([hist(keys[i], (F[i][1] < .5) & ~F[i][2]) for i in ims]))
old = pd.Series(KMeans(10, n_init=10, random_state=42).fit_predict(X), index=ims)
isdef = pd.Series(np.r_[np.ones(len(dimg)), np.zeros(len(clean))], index=ims)
print('old group sizes / defect share:'); print(pd.DataFrame({'n': old.value_counts().sort_index(), 'def': isdef.groupby(old).mean().round(3)}).T.to_string())
new_dir = sys.argv[1]
for K in (8, 10, 12):
    z = np.load(f'{new_dir}/groups_preview/K{K}.npz', allow_pickle=True)
    new = pd.Series(z['label'], index=z['image_id'])
    com = old.index.intersection(new.index); o, n = old[com], new[com]
    print(f'\nK={K} common={len(com)} ARI(old K10, new K{K})={adjusted_rand_score(o, n):.3f}')
    ct = pd.crosstab(o, n)
    for g in (9, 3):  # g9 diamond, g3 peeled (numbers valid only if old labels reproduce i8c; checked via sizes)
        row = ct.loc[g]; best = row.idxmax()
        purity = ct[best].loc[g] / ct[best].sum()
        print(f'  old g{g} (n={row.sum()}): top new group {best} holds {row.max()} ({row.max()/row.sum():.1%} recall), '
              f'that group purity {purity:.1%} (size {ct[best].sum()}), top3 {row.sort_values(ascending=False).head(3).to_dict()}')
