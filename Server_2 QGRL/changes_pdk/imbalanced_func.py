import numpy as np


def make_synthetic_ratio(X, y, a, b, random_state=None):
    if a > b:
        a, b = b, a
    X = np.asarray(X)
    y = np.asarray(y)
    classes, counts = np.unique(y, return_counts=True)
    if len(classes) != 2:
        raise ValueError(f"Expected a binary dataset, got {len(classes)} classes.")
    min_cls = classes[np.argmin(counts)]
    maj_cls = classes[np.argmax(counts)]
    min_idx = np.where(y == min_cls)[0]
    maj_idx = np.where(y == maj_cls)[0]
    p, q = len(min_idx), len(maj_idx)   # natural counts: p <= q
    # Prefer keeping all minority samples and downsampling majority.
    n_maj_target = int(round(p * b / a))
    if n_maj_target <= q:
        n_min_new, n_maj_new = p, n_maj_target
    else:
        # Desired ratio requires more majority than available → keep all majority
        # and downsample minority to match.
        n_maj_new = q
        n_min_new = min(int(round(q * a / b)), p)
    rng = np.random.default_rng(random_state)
    sel_min = rng.choice(min_idx, size=n_min_new, replace=False)
    sel_maj = rng.choice(maj_idx, size=n_maj_new, replace=False)
    sel = np.concatenate([sel_min, sel_maj])
    rng.shuffle(sel)
    return X[sel], y[sel]