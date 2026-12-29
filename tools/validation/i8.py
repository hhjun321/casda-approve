# V8: bright-blob contamination in clean images vs defect-free area of defect images
import numpy as np, pandas as pd, cv2
from multiprocessing import Pool
from common import *
def blob(iid):
    g = gray(iid); b = cv2.GaussianBlur(g, (5, 5), 0)
    thr = min(235, max(200, np.percentile(b, 50) + 4 * (np.percentile(b, 75) - np.percentile(b, 25)) + 1))
    m = (b > thr).astype(np.uint8)
    n, _, st, _ = cv2.connectedComponentsWithStats(m, connectivity=8)
    a = st[1:, 4] if n > 1 else np.array([0])
    return iid, int((a >= 200).sum()), int(a.max())
if __name__ == '__main__':
    t, s, clean = load_tables()
    nondef = t[t.Split == 'train'].ImageId.unique()
    with Pool(8) as p: r = p.map(blob, list(clean), chunksize=64)
    x = pd.DataFrame(r, columns=['img', 'nblob', 'maxa'])
    for k in (1, 3, 5): print(f'clean with >= {k} bright blobs(>=200px): {(x.nblob >= k).sum()} ({(x.nblob >= k).mean():.1%})')
    print('check samples', x[x.img.isin(['bd411a664.jpg', 'c61d682a4.jpg'])].values.tolist())
    x.to_pickle(OUT + '/i8.pkl')
    top = x.sort_values('nblob', ascending=False).img.head(6).tolist()
    cv2.imwrite(OUT + '/i8_top.png', np.vstack([cv2.resize(gray(i), (800, 128)) for i in top]))
    mid = x[(x.nblob >= 1) & (x.nblob <= 2)].sample(6, random_state=0).img.tolist()
    cv2.imwrite(OUT + '/i8_mid.png', np.vstack([cv2.resize(gray(i), (800, 128)) for i in mid]))
