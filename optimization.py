"""Optimization function and evaluation helpers
"""
import gc
import sys
from time import perf_counter
import numpy as np
from sklearn.base import clone
from sklearn.metrics import auc, precision_recall_curve, roc_auc_score
from sklearn.model_selection import StratifiedKFold
from python_modelBuilding.preprocessor import Preprocessor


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
    thresholds = np.asarray(thresh, dtype=float)
    inference_speed = float(inference_speed)
    if not np.isfinite(inference_speed) or inference_speed < 0:
        raise ValueError("Inference speed must be finite nonnegative seconds per patient")
    net_benefit = np.mean(flag * (y - thresholds / (1 - thresholds) * (1 - y)))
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
            "NetBenefit": net_benefit, "ECE": ece, "thresh": float(thresholds.mean()),
            "inference_speed": inference_speed}


def best_threshold(y, p, grid=np.arange(0.02, 0.61, 0.01)):
    """Maximize the weighted score; inference cost is constant across thresholds."""
    scores = [weighted_score(y, p, t)["weighted"] for t in grid]
    return float(round(grid[int(np.argmax(scores))], 2))


def _synchronize(model):
    """Wait for this model's accelerator work without importing another backend."""
    torch = sys.modules.get("torch")
    if torch is None:
        return
    devices = [getattr(model, "device", None)]
    devices.extend(getattr(model, "devices_", None) or [])
    if any(str(device).startswith("cuda") for device in devices):
        torch.cuda.synchronize()
    elif any(str(device).startswith("mps") for device in devices):
        torch.mps.synchronize()


def _predict(model, pre, raw, threshold):
    """Time the raw-input prediction call; fitting and loading stay outside."""
    _synchronize(model)
    started = perf_counter()
    features = raw.drop(columns="inhospital_mortality", errors="ignore")
    values = pre.transform(features)
    probability = np.asarray(model.predict_proba(values.values)[:, 1], dtype=float)
    _ = probability >= threshold
    _synchronize(model)
    elapsed = perf_counter() - started
    if probability.shape != (len(raw),) or not np.isfinite(probability).all():
        raise ValueError("The classifier must return one finite probability per patient")
    if ((probability < 0) | (probability > 1)).any():
        raise ValueError("Classifier probabilities must be in [0, 1]")
    return probability, elapsed / len(raw)


def _fit_predict(model, train_raw, y_train, val_raw, pre_options=None,
                 return_speed=False, threshold=.5):
    """Fresh preprocessing and model, both learned from these training rows only."""
    pre = Preprocessor(**(pre_options or {})).fit(train_raw)
    X_train = pre.transform(train_raw)
    m = clone(model).fit(X_train.values, y_train)
    p, seconds = _predict(m, pre, val_raw, threshold)
    del m
    gc.collect()
    return (p, seconds) if return_speed else p


def cv_probabilities(model, X, y, n_splits=5, seed=0, pre_options=None):
    """Out-of-fold probabilities: each child is predicted by a copy of the
    model and preprocessor that never saw that child during fitting.
    X must be the RAW DataFrame, not a preprocessed feature matrix."""
    if not hasattr(X, "iloc"):
        raise TypeError("Pass the raw admission DataFrame so preprocessing can be fitted inside each fold")
    y = np.asarray(y).astype(int)
    oof = np.zeros(len(y))
    for train_idx, val_idx in StratifiedKFold(n_splits, shuffle=True, random_state=seed).split(X, y):
        oof[val_idx] = _fit_predict(model, X.iloc[train_idx], y[train_idx],
                                     X.iloc[val_idx], pre_options)
    return oof


def evaluate_cv(model, X, y, repeats=3, pre_options=None, return_details=False,
                n_splits=5, threshold_splits=5):
    """Repeated 5-fold CV on raw training data, with training-only thresholds.

    Each outer training fold gets inner OOF predictions to choose its threshold.
    Only its untouched validation rows contribute to the reported score.
    Each outer-fold raw-input prediction call is timed after fitting. Its
    preprocessing, prediction and thresholding time enters the weighted score.
    Mean/std are over pooled repeat scores, weighting speed by patient count.
    With return_details=True, return probabilities, thresholds, times and scores.
    """
    if not hasattr(X, "iloc"):
        raise TypeError("Pass the raw admission DataFrame, not preprocessed features")
    y = np.asarray(y).astype(int)
    rows = []
    details = []
    for r in range(repeats):
        p = np.zeros(len(y)); thresholds = np.zeros(len(y)); folds = np.zeros(len(y), dtype=int)
        speeds = np.zeros(len(y))
        fold_scores = []
        for k, (train_idx, val_idx) in enumerate(
                StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=r).split(X, y)):
            print(f"repeat {r + 1}/{repeats}, fold {k + 1}/{n_splits}", flush=True)
            train_raw = X.iloc[train_idx]
            # Never choose a threshold from the outer validation outcomes.
            p_train = cv_probabilities(model, train_raw, y[train_idx],
                                       n_splits=threshold_splits, seed=r, pre_options=pre_options)
            thresh = best_threshold(y[train_idx], p_train)
            p[val_idx], seconds = _fit_predict(model, train_raw, y[train_idx], X.iloc[val_idx],
                                               pre_options, return_speed=True, threshold=thresh)
            thresholds[val_idx] = thresh; folds[val_idx] = k
            speeds[val_idx] = seconds
            fold_scores.append({"repeat": r, "fold": k,
                                **weighted_score(y[val_idx], p[val_idx], thresh, seconds)})
        rows.append(weighted_score(y, p, thresholds, float(speeds.mean())))
        details.append({"seed": r, "p": p, "thresholds": thresholds,
                        "fold": folds, "inference_speed": speeds, "fold_scores": fold_scores})
    keys = rows[0].keys()
    summary = {k: (float(np.mean([r[k] for r in rows])), float(np.std([r[k] for r in rows]))) for k in keys}
    return (summary, details) if return_details else summary


def benchmark_training_fold(model, X, y, pre_options=None, n_splits=5, seed=0,
                            fold=0, timing_repeats=5, threshold=.5):
    """Fit on one outer training portion and time only its unseen raw rows.

    The first call supplies the score's seconds/patient; repeated warm calls are
    reported separately. No validation outcomes select a threshold or model.
    """
    if not hasattr(X, "iloc") or len(X) != len(y):
        raise ValueError("Provide raw training rows and one outcome per row")
    if timing_repeats < 1 or not 0 <= fold < n_splits:
        raise ValueError("Use a valid fold index and at least one warm timing repeat")
    if not np.isfinite(threshold) or not 0 <= threshold < 1:
        raise ValueError("Use a fixed threshold in [0, 1)")
    y = np.asarray(y).astype(int)
    partitions = list(StratifiedKFold(n_splits, shuffle=True, random_state=seed).split(X, y))
    train_idx, val_idx = partitions[fold]
    pre = Preprocessor(**(pre_options or {})).fit(X.iloc[train_idx])
    values = pre.transform(X.iloc[train_idx])
    fitted = clone(model).fit(values.values, y[train_idx])
    probability, first = _predict(fitted, pre, X.iloc[val_idx], threshold)
    warm = []
    for _ in range(timing_repeats):
        repeated, seconds = _predict(fitted, pre, X.iloc[val_idx], threshold)
        if not np.allclose(probability, repeated, atol=1e-4, rtol=1e-4):
            raise ValueError("Repeated inference changed held-out probabilities")
        warm.append(seconds)
    del fitted
    gc.collect()
    return {"n_train": len(train_idx), "n_validation": len(val_idx),
            "train_indices": train_idx.tolist(), "validation_indices": val_idx.tolist(),
            "probabilities": probability.tolist(), "threshold": float(threshold),
            "first_call_seconds_per_patient": float(first),
            "warm_seconds_per_patient": warm,
            "median_warm_seconds_per_patient": float(np.median(warm)),
            "inference_speed": float(first),
            "timing_scope": "Raw preprocessing, predict_proba and thresholding; fit and loading excluded"}


# ---- Statistical comparison of two models -------------------------------------------------

GRID = np.round(np.arange(0.02, 0.61, 0.01), 2)


def best_weighted_score(y, p, grid=GRID):
    """Threshold-search score using the common inference_speed=0 reference.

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


def paired_permutation_test(y, p_a, p_b, thresh_a, thresh_b, n_resamples=9999, seed=0):
    """Is model B's weighted score really different from model A's, or could it be chance?

    p_a and p_b are out-of-fold predictions for the same children on the same folds. Each
    resample swaps the whole (probability, training-selected threshold) pair for
    each child. Thresholds are never optimized on validation outcomes here.
    This predictive-only comparison fixes inference_speed=0; a hardware timing
    measurement is not treated as independent patient-level evidence.
    It is exploratory and conditional on the fitted folds.
    Returns (observed difference B - A, two-sided p-value).
    """
    y = np.asarray(y).astype(int)
    p_a = np.asarray(p_a, dtype=float); p_b = np.asarray(p_b, dtype=float)
    thresh_a = np.broadcast_to(np.asarray(thresh_a, dtype=float), p_a.shape)
    thresh_b = np.broadcast_to(np.asarray(thresh_b, dtype=float), p_b.shape)
    observed = weighted_score(y, p_b, thresh_b)["weighted"] - weighted_score(y, p_a, thresh_a)["weighted"]
    rng = np.random.default_rng(seed)
    low = high = 0
    for _ in range(n_resamples):
        swap = rng.random(len(y)) < 0.5
        a = weighted_score(y, np.where(swap, p_b, p_a), np.where(swap, thresh_b, thresh_a))["weighted"]
        b = weighted_score(y, np.where(swap, p_a, p_b), np.where(swap, thresh_a, thresh_b))["weighted"]
        difference = b - a
        low += difference <= observed + 1e-12
        high += difference >= observed - 1e-12
    pvalue = min(1.0, 2 * min(low + 1, high + 1) / (n_resamples + 1))
    return float(observed), float(pvalue)
