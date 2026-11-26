#!/usr/bin/env python
# Example of a model adapter for the evaluator's generic cross-validation: a logistic
# regression on a few numeric features. It is not one of the four course models, and it
# does not show that a smaller model works on another dataset. Use a DatasetSpec to bring
# another dataset's units, outcome and admission-time measurements in line first.
import numpy as np, pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

# Logistic regression with its own preprocessing: missing values are filled with the median,
# then the features are scaled. Everything is fitted again inside each fold.
class NumericLogisticAdapter:
    def __init__(self, features, C=0.05):
        self.features = list(features)
        self.C = C

    # Pick the declared features from the raw table, as numbers
    def _values(self, raw):
        absent = sorted(set(self.features) - set(raw.columns))
        if absent:
            raise ValueError(f'Numeric adapter is missing declared features: {absent}')
        values = raw[self.features].apply(pd.to_numeric, errors='coerce')

        # The course files use this number as their code for a missing measurement
        values = values.replace(-2147483648, np.nan)
        if np.isinf(values.to_numpy()).any():
            raise ValueError('Correct infinite input measurements before scoring')
        return values

    def fit(self, raw, y):
        values = self._values(raw)
        if values.isna().all().any():
            raise ValueError('A declared numeric feature is entirely missing in this training fold')
        self.pipeline = make_pipeline(
            SimpleImputer(strategy='median', add_indicator=True),
            StandardScaler(),
            LogisticRegression(C=self.C, max_iter=5000, random_state=423)
        )
        self.pipeline.fit(values, y)
        return self

    # Probability of the outcome 1 for each raw row
    def predict_proba(self, raw):
        classes = self.pipeline.classes_
        positive = int(np.flatnonzero(classes == 1)[0])
        return self.pipeline.predict_proba(self._values(raw))[:, positive]

# Example, after loading and checking a labelled dataset:
# from cdss_eval import create_fold_manifest, cross_validate
# features = ['agecalc_adm', 'muac_mm_adm', 'hr_bpm_adm']
# folds = create_fold_manifest(raw, y, features=features, spec=spec)
# results = cross_validate(raw, y, lambda: NumericLogisticAdapter(features), folds)
