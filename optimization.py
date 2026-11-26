"""Optimization function and evaluation helpers
"""
import numpy as np
from sklearn.base import clone
from sklearn.metrics import auc, precision_recall_curve, roc_auc_score
from sklearn.model_selection import StratifiedKFold


def weighted_score(y, p, thresh, inference_speed=0.0):
    """Course composite score + the individual metrics, at a given threshold."""
    y = np.asarray(y).astype(int)
    p = np.asarray(p, dtype=float)
    flag = p >= thresh
    tp = np.sum(flag & (y == 1)); fp = np.sum(flag & (y == 0)); fn = np.sum(~flag & (y == 1))
    f1 = 2 * tp / (2 * tp + fp + fn) if (2 * tp + fp + fn) else 0.0
    precision, recall, _ = precision_recall_curve(y, p)
    auprc = auc(recall, precision)
    n = len(y)
    net_benefit = tp / n - (thresh / (1 - thresh)) * (fp / n)
    # ECE: split predictions into 10 bins by probability; in each bin compare
    # the average predicted risk with the actual death rate.
    edges = np.linspace(0, 1, 11)
    ece = 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        in_bin = (p > lo) & (p <= hi)
        if in_bin.any():
            ece += in_bin.sum() * abs(y[in_bin].mean() - p[in_bin].mean()) / n
    score = (0.60 * (f1 - 0.142) / 0.064 + 0.40 * (auprc - 0.105) / 0.032
             + 0.65 * (net_benefit - 0.040) / 0.065 - 0.60 * (ece - 0.045) / 0.104
             - 0.05 * (inference_speed - 0.001) / 0.002) / 1.8
    return {"weighted": score, "AUC": roc_auc_score(y, p), "AUPRC": auprc, "F1": f1,
            "NetBenefit": net_benefit, "ECE": ece, "thresh": thresh}


def best_threshold(y, p, grid=np.arange(0.02, 0.61, 0.01)):
    """Threshold that maximizes the weighted score (F1 and net benefit depend on it)."""
    scores = [weighted_score(y, p, t)["weighted"] for t in grid]
    return float(round(grid[int(np.argmax(scores))], 2))


def cv_probabilities(model, X, y, n_splits=5, seed=0):
    """Out-of-fold probabilities: each child is predicted by a copy of the
    model that never saw that child during training."""
    X = np.asarray(X, dtype=float); y = np.asarray(y).astype(int)
    oof = np.zeros(len(y))
    for train_idx, val_idx in StratifiedKFold(n_splits, shuffle=True, random_state=seed).split(X, y):
        m = clone(model).fit(X[train_idx], y[train_idx])
        oof[val_idx] = m.predict_proba(X[val_idx])[:, 1]
    return oof


def evaluate_cv(model, X, y, repeats=3):
    """Repeated 5-fold CV. Returns mean and std of each metric, with the
    threshold re-optimized in each repeat (slightly optimistic)."""
    rows = []
    for r in range(repeats):
        p = cv_probabilities(model, X, y, seed=r)
        rows.append(weighted_score(y, p, best_threshold(y, p)))
    keys = rows[0].keys()
    return {k: (float(np.mean([r[k] for r in rows])), float(np.std([r[k] for r in rows]))) for k in keys}


# ---- Statistical comparison of two models -------------------------------------------------

GRID = np.round(np.arange(0.02, 0.61, 0.01), 2)


def best_weighted_score(y, p, grid=GRID):
    """Weighted score at the best threshold (no speed penalty).

    Same number as weighted_score(y, p, best_threshold(y, p)), but it scores all thresholds at
    once instead of one by one, so it is fast enough to run thousands of times in a permutation test.
    """
    y = np.asarray(y).astype(int)
    p = np.asarray(p, dtype=float)
    precision, recall, _ = precision_recall_curve(y, p)
    auprc = auc(recall, precision)
    n = len(y)
    edges = np.linspace(0, 1, 11)
    ece = 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        in_bin = (p > lo) & (p <= hi)
        if in_bin.any():
            ece += in_bin.sum() * abs(y[in_bin].mean() - p[in_bin].mean()) / n
    flag = p[None, :] >= grid[:, None]          # one row per threshold
    tp = (flag & (y == 1)).sum(1); fp = (flag & (y == 0)).sum(1); fn = (y == 1).sum() - tp
    f1 = np.where(2 * tp + fp + fn > 0, 2 * tp / np.maximum(2 * tp + fp + fn, 1), 0.0)
    net_benefit = tp / n - (grid / (1 - grid)) * (fp / n)
    score = (0.60 * (f1 - 0.142) / 0.064 + 0.40 * (auprc - 0.105) / 0.032
             + 0.65 * (net_benefit - 0.040) / 0.065 - 0.60 * (ece - 0.045) / 0.104
             - 0.05 * (0.0 - 0.001) / 0.002) / 1.8
    return float(score.max())


def paired_permutation_test(y, p_a, p_b, n_resamples=9999, seed=0):
    """Is model B's weighted score really different from model A's, or could it be chance?

    p_a and p_b are out-of-fold predictions for the same children on the same folds. Each
    resample randomly swaps the two models' predictions within each child and recomputes the
    difference. Returns (observed difference B - A, two-sided p-value).
    """
    from scipy.stats import permutation_test
    y = np.asarray(y).astype(int)
    res = permutation_test(
        (np.asarray(p_a, dtype=float), np.asarray(p_b, dtype=float)),
        lambda a, b: best_weighted_score(y, b) - best_weighted_score(y, a),
        permutation_type="samples", vectorized=False, n_resamples=n_resamples,
        alternative="two-sided", rng=np.random.default_rng(seed))
    return float(res.statistic), float(res.pvalue)
