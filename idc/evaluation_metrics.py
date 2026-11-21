import numpy as np


def purity_score(y_true, y_pred):
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)

    total = 0
    for cluster in np.unique(y_pred):
        mask = y_pred == cluster
        labels, counts = np.unique(y_true[mask], return_counts=True)
        total += counts.max()

    return total / len(y_true)