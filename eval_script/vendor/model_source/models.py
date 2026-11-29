"""Logistic regression and LightGBM for the BMEG 423 sepsis CDSS

Note: TabPFN lives in tabpfn.ipynb instead: on macOS, PyTorch (used by TabPFN) and
LightGBM each load their own OpenMP library, and loading both in one Python
process crashes (segmentation fault) or freezes. Keeping them in separate
notebooks keeps them in separate processes.

Each function returns an unfitted scikit-learn-style estimator, so every model
is used the same way: model.fit(X, y) and model.predict_proba(X)[:, 1].

Input X: one row per child, all numeric columns, produced by the team's
data-processing/feature step. Logistic regression needs NO missing values;
LightGBM can handle NaN itself.
"""
from typing import Any

from lightgbm import LGBMClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


def make_lr(C=0.05):
    """Baseline: L2-penalized logistic regression on standardized features.
    Small C = strong penalty, which keeps it from fitting noise with 77 deaths."""
    return make_pipeline(StandardScaler(), LogisticRegression(C=C, max_iter=5000))


def make_lgbm(**overrides):
    """Main model: gradient-boosted trees, deliberately restrained so they
    don't memorize individual children (the provided example overfit badly)."""
    params: dict[str, Any] = dict(
        n_estimators=300, # number of small trees
        learning_rate=0.02, # each tree corrects only a little -> smoother fit
        num_leaves=7, # shallow trees
        min_child_samples=30, # every leaf must contain at least 30 children
        subsample=0.8, # each tree sees 80% of children...
        subsample_freq=1,
        colsample_bytree=0.5, # ...and 50% of the features
        reg_lambda=5.0, # penalty on large leaf values
        random_state=0,
        verbose=-1,
    )
    params.update(overrides)
    return LGBMClassifier(**params)


MODELS = {"lr": make_lr, "lgbm": make_lgbm}
