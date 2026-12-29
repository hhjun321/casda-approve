# montage: old g9 split parts vs old g3 in new K10 groups
import sys, pickle, numpy as np, pandas as pd, cv2
from sklearn.cluster import KMeans
from common import *
d = pickle.load(open(OUT + '/s1.pkl', 'rb')); F, keys, cd, clean = d['F'], d['keys'], d['cd'], d['clean']
ims = sorted(cd.img.unique()) + clean
X = np.sqrt(np.array([hist(keys[i], (F[i][1] < .5) & ~F[i][2]) for i in ims]))
old = pd.Series(KMeans(10, n_init=10, random_state=42).fit_predict(X), index=ims)
z = np.load(sys.argv[1] + '/groups_preview/K10.npz', allow_pickle=True); new = pd.Series(z['label'], index=z['image_id'])
rows = []
for og, ng in [(9, 3), (9, 8), (3, 8), (9, 4)]:
    s = [i for i in old.index if old[i] == og and new.get(i, -1) == ng]
    pick = pd.Series(s).sample(min(6, len(s)), random_state=0).tolist()
    for i in pick:
        r = cv2.resize(gray(i), (800, 128)); cv2.putText(r, f'old g{og} -> new g{ng} (n={len(s)})', (4, 16), cv2.FONT_HERSHEY_SIMPLEX, .5, 255, 1); rows.append(r)
cv2.imwrite(OUT + '/g9view.png', np.vstack(rows))
