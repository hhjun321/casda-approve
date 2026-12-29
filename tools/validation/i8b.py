# Do bg clusters capture surface types (diamond plate, peeled/wrinkled)? montage per cluster, K=2 (current) and K=6
import pickle, numpy as np, cv2
from sklearn.cluster import KMeans
from common import *
d = pickle.load(open(OUT + '/s1.pkl', 'rb')); F, keys, clus, cd = d['F'], d['keys'], d['clus'], d['cd']
c = 3; ims = clus[c]['ims']
bg = lambda i: (F[i][1] < .5) & ~F[i][2]
X = np.sqrt(np.array([hist(keys[i], bg(i)) for i in ims]))
rng = np.random.default_rng(0)
for k in (2, 6):
    lab = KMeans(k, n_init=10, random_state=42).fit_predict(X)
    rows = []
    for j in range(k):
        idx = rng.choice(np.where(lab == j)[0], 4, replace=False)
        row = np.hstack([cv2.resize(gray(ims[i]), (400, 64)) for i in idx])
        cv2.putText(row, f'K{k} c{j} n={int((lab==j).sum())}', (4, 14), cv2.FONT_HERSHEY_SIMPLEX, .45, 255, 1)
        rows.append(row)
    cv2.imwrite(f'{OUT}/i8b_C{c}_K{k}.png', np.vstack(rows))
