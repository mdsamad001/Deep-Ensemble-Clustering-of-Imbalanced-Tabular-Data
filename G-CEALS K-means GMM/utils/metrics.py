from sklearn import metrics
import numpy as np
from functools import partial

ari = metrics.adjusted_rand_score
nmi = partial(metrics.normalized_mutual_info_score, average_method="arithmetic")
# nmi = metrics.adjusted_mutual_info_score

# def acc(y_true, y_pred):
#     """
#     Calculate clustering accuracy. Require scikit-learn installed

#     # Arguments
#         y: true labels, numpy.array with shape `(n_samples,)`
#         y_pred: predicted labels, numpy.array with shape `(n_samples,)`

#     # Return
#         accuracy, in [0,1]
#     """
#     y_true = y_true.astype(np.int64)
#     assert y_pred.size == y_true.size
#     D = max(y_pred.max(), y_true.max()) + 1
#     w = np.zeros((D, D), dtype=np.int64)
#     for i in range(y_pred.size):
#         w[y_pred[i], y_true[i]] += 1
#     # from sklearn.utils.linear_assignment_ import linear_assignment # deprecated
#     from scipy.optimize import linear_sum_assignment as linear_assignment
#     ind = linear_assignment(w.max() - w)
#     return sum([w[i, j] for i, j in ind]) * 1.0 / y_pred.size

# pasted from gceals
# default code can not handle when N(y_pred) != N(y_true)
def linear_assignment(cost_matrix):
      try:
        import lap
        _, x, y = lap.lapjv(cost_matrix, extend_cost=True)
        return np.array([[y[i], i] for i in x if i >= 0])
      except ImportError:
        from scipy.optimize import linear_sum_assignment
        x, y = linear_sum_assignment(cost_matrix)
        return np.array(list(zip(x, y)))

def acc(y_true, y_pred):
    """
    Calculate clustering accuracy. Require scikit-learn installed

    # Arguments
        y: true labels, numpy.array with shape `(n_samples,)`
        y_pred: predicted labels, numpy.array with shape `(n_samples,)`

    # Return
        accuracy, in [0,1]
    """
    y_true = y_true.astype(np.int64)
    assert y_pred.size == y_true.size
    D = max(y_pred.max(), y_true.max()) + 1
    w = np.zeros((D, D), dtype=np.int64)
    for i in range(y_pred.size):
        w[y_pred[i], y_true[i]] += 1
    ind = linear_assignment(w.max() - w)
    return sum([w[i, j] for i, j in ind]) * 1.0 / y_pred.size


# +
# import numpy as np
# from sklearn.utils.linear_assignment_ import linear_assignment
from sklearn.metrics import f1_score

def f1_clustering(y_true, y_pred, average='macro'):
    """
    Calculate clustering F1 score. Require scikit-learn installed.

    # Arguments
        y_true: true labels, numpy.array with shape `(n_samples,)`
        y_pred: predicted labels, numpy.array with shape `(n_samples,)`
        average: str, 'macro' | 'micro' | 'weighted' (default 'macro')

    # Return
        F1 score, in [0,1]
    """
    y_true = y_true.astype(np.int64)
    assert y_pred.size == y_true.size

    D = max(y_pred.max(), y_true.max()) + 1
    w = np.zeros((D, D), dtype=np.int64)
    for i in range(y_pred.size):
        w[y_pred[i], y_true[i]] += 1

    ind = linear_assignment(w.max() - w)
    mapping = {i: j for i, j in ind}
    y_pred_aligned = np.array([mapping[label] for label in y_pred])

    return f1_score(y_true, y_pred_aligned, average=average)



# +
def _as_probs(x, eps=1e-8):
    """Row-normalize to probabilities with numerical safety."""
    x = x.clamp_min(eps)
    return x / x.sum(dim=1, keepdim=True)

def loss_balance_uniform(dist, detach=True, eps=1e-8):
    """
    Batch-average balance: H(U, p_bar) = -(1/K) * sum log p_bar_k
    Minimizing keeps average cluster usage near-uniform.
    """
    if detach:
        dist = dist.detach()
    dist = _as_probs(dist, eps)
    p_bar = dist.mean(dim=0).clamp_min(eps)
    p_bar = p_bar / p_bar.sum()
    K = p_bar.numel()
    return -(p_bar.log().sum()) / K


# +
from sklearn.metrics import silhouette_score
import numpy as np

def safe_silhouette(X, labels, sample_size=None):
    """
    Compute silhouette score safely:
    - Returns np.nan if fewer than 2 clusters
    - Allows optional subsampling for large datasets
    """
    labels = np.asarray(labels)
    # Need at least 2 distinct clusters
    if len(np.unique(labels)) < 2:
        return float("nan")
    
    try:
        score = silhouette_score(X, labels, sample_size=sample_size, random_state=42)
    except Exception as e:
        print(f"[safe_silhouette] Failed: {e}")
        return float("nan")
    return score

