# Joint clustering clean + train-defect images: which surface groups exist, defect share per group
import pickle, numpy as np, cv2, pandas as pd
from sklearn.cluster import KMeans
from common import *
d = pickle.load(open(OUT + '/s1.pkl', 'rb')); F, keys, cd, clean = d['F'], d['keys'], d['cd'], d['clean']
dimg = sorted(cd.img.unique()); ims = dimg + clean; isdef = np.r_[np.ones(len(dimg)), np.zeros(len(clean))]
X = np.sqrt(np.array([hist(keys[i], (F[i][1] < .5) & ~F[i][2]) for i in ims]))
rng = np.random.default_rng(0); K = 10
lab = KMeans(K, n_init=10, random_state=42).fit_predict(X)
base = isdef.mean(); rows = []; tab = []
for j in np.argsort([isdef[lab == j].mean() for j in range(K)]):
    sel = lab == j; tab.append((j, int(sel.sum()), round(isdef[sel].mean(), 3)))
    idx = rng.choice(np.where(sel & (isdef == 0))[0], 4, replace=False) if (sel & (isdef == 0)).sum() >= 4 else rng.choice(np.where(sel)[0], 4)
    row = np.hstack([cv2.resize(gray(ims[i]), (400, 64)) for i in idx])
    cv2.putText(row, f'g{j} n={sel.sum()} def={isdef[sel].mean():.2f}', (4, 14), cv2.FONT_HERSHEY_SIMPLEX, .45, 255, 1)
    rows.append(row)
print('overall defect share', round(base, 3)); print(pd.DataFrame(tab, columns=['grp', 'n', 'defect_share']).to_string(index=False))
cv2.imwrite(f'{OUT}/i8c_joint_K{K}.png', np.vstack(rows))
dl = pd.DataFrame({'img': dimg, 'g': lab[:len(dimg)]})
m = cd[['img', 'cls']].drop_duplicates().merge(dl, on='img')
print(pd.crosstab(m.cls, m.g))
