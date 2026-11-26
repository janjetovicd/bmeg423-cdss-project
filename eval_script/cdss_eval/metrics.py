#!/usr/bin/env python
# Metrics for the mortality models. The scoring follows the course scorer in
# vendor/course_reference/evaluate_performance.py, plus a few extra diagnostics.
import numpy as np
from scipy.optimize import brentq, minimize
from scipy.special import expit
from sklearn.metrics import auc, average_precision_score, precision_recall_curve, roc_auc_score

# Thresholds tried when choosing the cut-off: 0.02, 0.03, ..., 0.60 (the team's original grid)
THRESHOLD_GRID = np.round(np.arange(0.02, 0.601, 0.01), 2)

# Function to check the labels, probabilities and thresholds before scoring.
# Returns them as arrays, with one threshold per record.
def _inputs(y, p, threshold):
    labels = np.asarray(y, dtype=float).reshape(-1)
    probabilities = np.asarray(p, dtype=float).reshape(-1)
    thresholds = np.broadcast_to(np.asarray(threshold, dtype=float), probabilities.shape)

    if len(labels) != len(probabilities) or not len(labels):
        raise ValueError('Labels and predictions must have the same nonzero length')
    if not np.isin(labels, [0, 1]).all():
        raise ValueError('Scoring requires known binary outcomes (0 or 1)')

    # Probabilities must be real numbers between 0 and 1
    if not np.isfinite(probabilities).all() or ((probabilities < 0) | (probabilities > 1)).any():
        raise ValueError('Mortality probabilities must be finite and between 0 and 1')

    # A threshold of 1 would divide by zero in the net benefit
    if not np.isfinite(thresholds).all() or ((thresholds < 0) | (thresholds >= 1)).any():
        raise ValueError('Thresholds must be finite and in [0, 1)')
    return labels.astype(int), probabilities, thresholds

# Function to calculate ECE (Expected Calibration Error) the same way the course scorer does.
# The course version leaves out probabilities that are exactly 0. Set include_zero=True to
# count them in the first bin instead (reported separately as a diagnostic).
def ece(y, p, *, include_zero=False, n_bins=10):
    bin_edges = np.linspace(0, 1, n_bins + 1)
    value = 0.0
    for i in range(n_bins):
        low = bin_edges[i]
        high = bin_edges[i + 1]

        # Find the predictions that fall in this bin
        if include_zero and i == 0:
            above_low = p >= low
        else:
            above_low = p > low
        bin_mask = above_low & (p <= high)

        # Add the gap between the death rate and the mean prediction, weighted by bin size
        if bin_mask.any():
            bin_acc = y[bin_mask].mean()
            bin_conf = p[bin_mask].mean()
            value += bin_mask.sum() * abs(bin_acc - bin_conf) / len(p)
    return float(value)

# Function to calculate the course's weighted score from its five parts.
# Same weights and reference values as evaluate_model in the course scorer.
def composite(f1, pr_auc, net_benefit, calibration_error, seconds_per_patient=0.0):
    f1_part = 0.60 * (f1 - 0.142) / 0.064
    pr_auc_part = 0.40 * (pr_auc - 0.105) / 0.032
    net_benefit_part = 0.65 * (net_benefit - 0.040) / 0.065
    calibration_part = 0.60 * (calibration_error - 0.045) / 0.104
    speed_part = 0.05 * (seconds_per_patient - 0.001) / 0.002

    # Calibration error and slow predictions lower the score
    return (f1_part + pr_auc_part + net_benefit_part - calibration_part - speed_part) / 1.8

# Function to measure calibration on the log-odds scale. This is only a diagnostic: the
# predictions themselves are never changed.
# Intercept: a in logit(y) = a + logit(p), with the slope held at 1. It is 0 when the average
# prediction matches the death rate, positive when the model predicts too low.
# Slope: b in logit(y) = a + b * logit(p). It is 1 for a well calibrated model and below 1
# when the predictions are too extreme.
def calibration_parameters(y, p):
    # The fit needs both outcomes
    if len(np.unique(y)) < 2:
        return np.nan, np.nan

    # Turn the probabilities into log-odds, keeping them away from exactly 0 and 1
    clipped = np.clip(p, 1e-6, 1 - 1e-6)
    logits = np.log(clipped / (1 - clipped))

    # Intercept: the shift that makes the predicted number of deaths equal the observed number
    def death_count_gap(shift):
        return expit(shift + logits).sum() - y.sum()

    intercept = float(brentq(death_count_gap, -40, 40))

    # No slope can be fitted when every prediction is the same
    if np.ptp(logits) < 1e-10:
        return intercept, np.nan

    # No slope exists when the predictions separate the two outcomes completely
    died = logits[y == 1]
    survived = logits[y == 0]
    if died.min() >= survived.max() or died.max() <= survived.min():
        return intercept, np.nan

    # Slope: logistic regression of the outcome on the log-odds
    X = np.column_stack([np.ones(len(y)), logits])

    def objective(beta):
        z = X @ beta
        loss = np.logaddexp(0, z).sum() - y @ z
        gradient = X.T @ (expit(z) - y)
        return loss, gradient

    result = minimize(objective, [0., 1.], jac=True, method='BFGS', options={'gtol': 1e-6})

    # Report no slope if the fit did not settle
    if not np.isfinite(result.x).all() or np.max(np.abs(result.jac)) > 1e-3:
        return intercept, np.nan
    return intercept, float(result.x[1])

# Function to divide two counts, giving NaN (not zero) when there is nothing to divide by
def _safe_ratio(numerator, denominator):
    return float(numerator / denominator) if denominator else np.nan

# Function to calculate every metric for one set of predictions, at full precision.
# threshold can be one number, or one number per record. The cross-validation summary uses one
# per record, because each fold chose its own threshold. The net benefit is then the average of
# each record's benefit at its own threshold, which is not the same thing as the test score
# at a single fixed threshold.
def compute_metrics(y, p, threshold, seconds_per_patient=0.0, *, include_calibration=True):
    labels, probabilities, thresholds = _inputs(y, p, threshold)
    prediction_labels = probabilities >= thresholds

    # Compute confusion matrix
    tp = int(np.sum(prediction_labels & (labels == 1)))
    fp = int(np.sum(prediction_labels & (labels == 0)))
    fn = int(np.sum(~prediction_labels & (labels == 1)))
    tn = int(np.sum(~prediction_labels & (labels == 0)))

    # F1 is 0 when there is nothing to divide by, as in the course scorer
    denominator = 2 * tp + fp + fn
    f1 = float(2 * tp / denominator) if denominator else 0.0

    # Areas under the curves. PR needs at least one death, ROC needs both outcomes.
    if labels.sum():
        precision, recall, _ = precision_recall_curve(labels, probabilities)
        pr_auc = float(auc(recall, precision))
        average_precision = float(average_precision_score(labels, probabilities))
    else:
        pr_auc = np.nan
        average_precision = np.nan
    if len(np.unique(labels)) == 2:
        roc_auc = float(roc_auc_score(labels, probabilities))
    else:
        roc_auc = np.nan

    # Net benefit: deaths caught, minus false alarms weighted by the odds of the threshold
    odds = thresholds / (1 - thresholds)
    net_benefit = float(np.mean(prediction_labels * (labels - odds * (1 - labels))))

    # Calibration error, the course version and the one that also counts zeros
    calibration_error = ece(labels, probabilities)
    corrected_calibration_error = ece(labels, probabilities, include_zero=True)

    # Simplified composite score
    weighted_score = float(composite(f1, pr_auc, net_benefit, calibration_error,
                                     seconds_per_patient))

    # One threshold is reported only when every record used the same one
    if np.all(thresholds == thresholds[0]):
        reported_threshold = float(thresholds[0])
    else:
        reported_threshold = np.nan

    # Scores
    result = {
        'n': len(labels),
        'deaths': int(labels.sum()),
        'prevalence': float(labels.mean()),
        'tp': tp,
        'fp': fp,
        'fn': fn,
        'tn': tn,
        'roc_auc': roc_auc,
        'pr_auc': pr_auc,
        'average_precision': average_precision,
        'f1': f1,
        'sensitivity': _safe_ratio(tp, tp + fn),
        'specificity': _safe_ratio(tn, tn + fp),
        'ppv': _safe_ratio(tp, tp + fp),
        'npv': _safe_ratio(tn, tn + fn),
        'accuracy': _safe_ratio(tp + tn, len(labels)),
        'alert_rate': float(prediction_labels.mean()),
        'brier': float(np.mean((probabilities - labels) ** 2)),
        'net_benefit': net_benefit,
        'ece': calibration_error,
        'corrected_ece': corrected_calibration_error,
        'seconds_per_patient': float(seconds_per_patient),
        'weighted_score': weighted_score,
        'threshold': reported_threshold
    }
    if include_calibration:
        intercept, slope = calibration_parameters(labels, probabilities)
        result['calibration_intercept'] = intercept
        result['calibration_slope'] = slope
    return result

# Function to choose the threshold that gives the highest course score on out-of-fold
# predictions. When several thresholds tie, the smallest one wins.
def best_threshold(y, p, grid=THRESHOLD_GRID):
    grid = np.sort(np.unique(np.asarray(grid, dtype=float)))
    labels, probabilities, _ = _inputs(y, p, grid[0])
    if not labels.sum() or len(np.unique(labels)) != 2:
        raise ValueError('Threshold selection needs both outcome classes')
    if ((grid < 0) | (grid >= 1)).any():
        raise ValueError('Threshold grid must be in [0, 1)')

    # Confusion counts at every threshold at once (one row per threshold)
    prediction_labels = probabilities[None, :] >= grid[:, None]
    tp = (prediction_labels & (labels == 1)).sum(axis=1)
    fp = (prediction_labels & (labels == 0)).sum(axis=1)
    fn = labels.sum() - tp

    # F1 and net benefit change with the threshold
    denominator = 2 * tp + fp + fn
    f1 = np.divide(2 * tp, denominator, out=np.zeros(len(grid)), where=denominator != 0)
    net_benefit = tp / len(labels) - grid / (1 - grid) * fp / len(labels)

    # PR AUC and ECE are the same at every threshold
    precision, recall, _ = precision_recall_curve(labels, probabilities)
    pr_auc = auc(recall, precision)
    calibration_error = ece(labels, probabilities)

    # np.argmax returns the first of the best scores, which is the smallest threshold
    scores = composite(f1, pr_auc, net_benefit, calibration_error, 0.)
    return float(grid[int(np.argmax(scores))])
