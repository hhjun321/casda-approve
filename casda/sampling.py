"""SOP 2단계 7번, S6: class 몫은 제곱근, class 안은 1/겹침 무리 크기."""
import numpy as np


def weights(class_id, split, keep, overlap_k):
    """(N,) float32. train이고 keep인 crop만 > 0, 합 1."""
    train = split == "train"
    use = train & keep
    w = np.zeros(len(class_id))
    for c in np.unique(class_id[use]):
        m = use & (class_id == c)
        inv = 1 / overlap_k[m]
        w[m] = np.sqrt((train & (class_id == c)).sum()) * inv / inv.sum()
    return (w / w.sum()).astype(np.float32)
