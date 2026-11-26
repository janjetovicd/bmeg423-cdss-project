# Abteen Fix: Leakage and accidental test-set use were not regression-tested. -> Check fold-local preprocessing, training-only thresholds and held-out file exclusion.
"""Regression checks for raw-row CV and training-only threshold selection."""
import ast
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from scipy.special import expit
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.model_selection import StratifiedKFold

import optimization as opt


class SpyPreprocessor:
    fitted = []
    transforms = []

    def __init__(self, **options):
        self.options = options

    def fit(self, raw):
        self.seen = frozenset(raw.row_id)
        self.mean = raw.x.mean()
        # Keeping the objects alive also makes object-identity checks reliable.
        self.fitted.append(self)
        return self

    def transform(self, raw):
        query = frozenset(raw.row_id)
        # Transforming the exact fit rows is needed to train the classifier.
        # Every held-out transform must instead be completely disjoint.
        assert not self.seen.intersection(query) or query == self.seen
        self.transforms.append((self.seen, query))
        return pd.DataFrame({"value": raw.x - self.mean, "row_id": raw.row_id}, index=raw.index)


class ContextClassifier(ClassifierMixin, BaseEstimator):
    fitted = []

    def fit(self, X, y):
        X = np.asarray(X)
        self.seen = frozenset(X[:, 1])
        self.center = float(X[:, 0].mean())
        self.prevalence = float(np.mean(y))
        self.classes_ = np.array([0, 1])
        self.fitted.append(self)
        return self

    def predict_proba(self, X):
        X = np.asarray(X)
        assert not self.seen.intersection(X[:, 1]), "A prediction row was already in the fitted context"
        p = expit((X[:, 0] - self.center) / 3 - 1.2 + .3 * self.prevalence)
        return np.column_stack([1 - p, p])


@pytest.fixture
def admissions(monkeypatch):
    monkeypatch.setattr(opt, "Preprocessor", SpyPreprocessor)
    SpyPreprocessor.fitted = []
    SpyPreprocessor.transforms = []
    ContextClassifier.fitted = []
    raw = pd.DataFrame({"x": np.random.default_rng(5).normal(size=60), "row_id": np.arange(60)})
    return raw, np.arange(60) % 2


def test_cv_fits_preprocessor_only_on_its_own_training_rows(admissions):
    raw, y = admissions
    probabilities = opt.cv_probabilities(ContextClassifier(), raw, y, n_splits=3, seed=0,
                                        pre_options={"add_risk_scores": False})
    assert probabilities.shape == (len(raw),)
    assert np.isfinite(probabilities).all()
    assert len(SpyPreprocessor.fitted) == 3
    assert len({id(pre) for pre in SpyPreprocessor.fitted}) == 3
    assert len(ContextClassifier.fitted) == 3
    expected = [frozenset(raw.iloc[train].row_id)
                for train, _ in StratifiedKFold(3, shuffle=True, random_state=0).split(raw, y)]
    assert [pre.seen for pre in SpyPreprocessor.fitted] == expected
    assert all(pre.options == {"add_risk_scores": False} for pre in SpyPreprocessor.fitted)


def test_nested_cv_uses_fresh_inner_and_outer_preprocessors(admissions):
    raw, y = admissions
    summary, details = opt.evaluate_cv(ContextClassifier(), raw, y, repeats=2,
                                       pre_options={}, return_details=True,
                                       n_splits=3, threshold_splits=2)
    assert len(details) == 2
    expected_fits = 2 * 3 * (2 + 1)
    assert len(SpyPreprocessor.fitted) == expected_fits
    assert len({id(pre) for pre in SpyPreprocessor.fitted}) == expected_fits
    assert len(ContextClassifier.fitted) == expected_fits
    scores = []
    for repeat, detail in enumerate(details):
        assert detail["seed"] == repeat
        assert np.asarray(detail["p"]).shape == (len(raw),)
        assert np.asarray(detail["thresholds"]).shape == (len(raw),)
        folds = np.asarray(detail["fold"])
        assert set(folds) == {0, 1, 2}
        for fold in np.unique(folds):
            assert len(np.unique(np.asarray(detail["thresholds"])[folds == fold])) == 1
        scores.append(opt.weighted_score(y, detail["p"], detail["thresholds"]))
    # Summaries must score the independent fold policies, not select a new
    # threshold using these validation outcomes.
    for metric in scores[0]:
        values = [score[metric] for score in scores]
        np.testing.assert_allclose(summary[metric], [np.mean(values), np.std(values)], atol=1e-12)


def test_outer_validation_cannot_choose_its_threshold(admissions, monkeypatch):
    raw, y = admissions
    outer = list(StratifiedKFold(3, shuffle=True, random_state=0).split(raw, y))
    real_splitter = StratifiedKFold

    class FixedOuter:
        def split(self, X, labels):
            assert len(X) == len(raw)
            yield from outer

    def splitter(n_splits=5, *, shuffle=False, random_state=None):
        return FixedOuter() if n_splits == 3 else real_splitter(n_splits, shuffle=shuffle, random_state=random_state)

    monkeypatch.setattr(opt, "StratifiedKFold", splitter)
    _, before = opt.evaluate_cv(ContextClassifier(), raw, y, repeats=1, return_details=True,
                                n_splits=3, threshold_splits=2)
    changed_raw, changed_y = raw.copy(), y.copy()
    held_out = outer[0][1]
    changed_raw.loc[held_out, "x"] += 1000
    changed_y[held_out] = 1 - changed_y[held_out]
    _, after = opt.evaluate_cv(ContextClassifier(), changed_raw, changed_y, repeats=1,
                               return_details=True, n_splits=3, threshold_splits=2)
    np.testing.assert_array_equal(np.asarray(before[0]["thresholds"])[held_out],
                                  np.asarray(after[0]["thresholds"])[held_out])


def test_constant_threshold_vector_matches_official_course_score():
    # Frozen outputs of the supplied evaluate_performance.py, so this check
    # does not need private course data or a sibling evaluator checkout.
    expected = {
        .02: {"weighted": 8.72, "AUPRC": .712, "ECE": .3738, "F1": .727},
        .13: {"weighted": 7.55, "AUPRC": .712, "ECE": .3738, "F1": .667},
        .50: {"weighted": 5.87, "AUPRC": .712, "ECE": .3738, "F1": .571},
    }
    y = np.array([0, 1, 1, 0, 0, 1, 0, 1])
    p = np.array([0., 1., .13, .13, .02, .08, .85, .5])
    for threshold in [.02, .13, .5]:
        scalar = opt.weighted_score(y, p, threshold, .001234)
        vector = opt.weighted_score(y, p, np.full(len(y), threshold), .001234)
        for key in scalar:
            np.testing.assert_allclose(scalar[key], vector[key], atol=1e-12)
        assert round(scalar["weighted"], 2) == expected[threshold]["weighted"]
        assert round(scalar["AUPRC"], 3) == expected[threshold]["AUPRC"]
        assert round(scalar["ECE"], 4) == expected[threshold]["ECE"]
        assert round(scalar["F1"], 3) == expected[threshold]["F1"]
    # Preserve the assignment's ECE convention: p=0 is excluded, p=1 included.
    assert opt.weighted_score(np.array([1, 0]), np.array([0., 1.]), .5)["ECE"] == .5


def test_pooled_net_benefit_uses_each_records_training_threshold():
    y = np.array([1, 0, 1, 0])
    p = np.array([.6, .4, .2, .7])
    thresholds = np.array([.5, .3, .1, .8])
    result = opt.weighted_score(y, p, thresholds)
    flag = p >= thresholds
    expected = np.mean(flag * (y - thresholds / (1 - thresholds) * (1 - y)))
    assert result["NetBenefit"] == pytest.approx(expected)
    assert result["thresh"] == pytest.approx(thresholds.mean())


def test_permutation_swaps_probability_and_threshold_as_a_pair(monkeypatch):
    y = np.array([0, 1, 0, 1])
    p_a = np.array([.11, .22, .33, .44]); p_b = np.array([.51, .62, .73, .84])
    t_a = np.array([.05, .15, .25, .35]); t_b = np.array([.45, .55, .65, .75])
    calls = []

    def no_optimization(*args, **kwargs):
        raise AssertionError("Permutation must not optimize thresholds on validation labels")

    def fixed_score(labels, probabilities, thresh, inference_speed=0.0):
        np.testing.assert_array_equal(labels, y)
        probabilities = np.asarray(probabilities); thresh = np.asarray(thresh)
        for i, pair in enumerate(zip(probabilities, thresh)):
            assert pair in [(p_a[i], t_a[i]), (p_b[i], t_b[i])]
        calls.append((probabilities.copy(), thresh.copy()))
        return {"weighted": float(np.sum(probabilities + .37 * thresh))}

    monkeypatch.setattr(opt, "best_threshold", no_optimization)
    monkeypatch.setattr(opt, "best_weighted_score", no_optimization, raising=False)
    monkeypatch.setattr(opt, "weighted_score", fixed_score)
    delta, p_value = opt.paired_permutation_test(y, p_a, p_b, t_a, t_b,
                                                n_resamples=19, seed=4)
    expected = np.sum(p_b + .37 * t_b) - np.sum(p_a + .37 * t_a)
    assert delta == pytest.approx(expected)
    assert 0 < p_value <= 1
    assert len(calls) >= 2 * 19
    for a, b in zip(calls[::2], calls[1::2]):
        for i in range(len(y)):
            assert {tuple([a[0][i], a[1][i]]), tuple([b[0][i], b[1][i]])} == {
                (p_a[i], t_a[i]), (p_b[i], t_b[i])}


def test_notebooks_leave_test_files_and_pooling_out_of_executable_code():
    root = Path(__file__).resolve().parents[1]
    for filename in ["models.ipynb", "tabpfn.ipynb"]:
        notebook = json.loads((root / filename).read_text())
        for cell in notebook["cells"]:
            if cell["cell_type"] != "code":
                continue
            source = "".join(cell["source"])
            tree = ast.parse(source)
            names = {node.id for node in ast.walk(tree) if isinstance(node, ast.Name)}
            assert not {"X_all", "y_all"}.intersection(names), filename
            for node in ast.walk(tree):
                if isinstance(node, ast.Constant) and isinstance(node.value, str):
                    text = node.value.lower()
                    assert not (("test_" in text or "validate_" in text) and text.endswith((".csv", ".pickle"))), filename
