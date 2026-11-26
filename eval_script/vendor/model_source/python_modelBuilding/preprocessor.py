"""Preprocessor: raw sepsis data -> numeric feature table (feature/preprocessing role).

Usage (this is the interface the model-building notebooks expect):

    pre = Preprocessor().fit(train_raw)      # learns encoder/imputer from TRAINING rows only
    X_train = pre.transform(train_raw)
    X_test = pre.transform(test_raw)         # same steps, nothing re-learned

What it does, in order (steps marked [prof] are the instructor's original preprocessing,
steps marked [mine] come from my data exploration):
  1. [mine] Accept both the course CSVs (Yes/No/Unknown) and the instructor's pickles
            (TRUE/FALSE/NA) by recoding every categorical column to the pickle labels.
  2. [prof] Replace 'NA' and the sentinel -2147483648 with NaN.
  3. [mine] Impossible zeros (glucose, living children) -> NaN, before imputation.
  4. [prof] One-hot encode the categorical columns (encoder fitted on training rows only).
  5. [prof] Fill missing numeric values with IterativeImputer (fitted on training rows only).
  6. [prof, with my guard] Add the shock index SI = heart rate / systolic pressure; it is NaN
     (never infinite) wherever the systolic pressure is not positive.
  7. [mine] Add pulse pressure = systolic - diastolic pressure.

Options:
  impute=True   (default) fills missing numbers; needed for logistic regression.
  impute=False  leaves NaN in the numeric columns; LightGBM and TabPFN accept NaN.
  add_features=False  returns only the prof's columns plus SI (to measure what my features add).
  add_risk_scores=True  also adds the clinical score lqsofa_bcs_adapted (see risk_scores.py). Off by
                        default so the existing feature table (and any model trained on it) is unchanged.
  fill_risk_scores=True  with impute=True, also fills a missing risk score with its training median.
                        Default False: a score with any missing component stays NaN (a missing sign is
                        not assumed normal). LightGBM and TabPFN accept that NaN; logistic regression
                        does not, so use fill_risk_scores=True for it.

If the fitted object is saved with joblib for the submission, this file must be in the zip,
because joblib needs to import the class when loading.
"""
import numpy as np
import pandas as pd
from sklearn.experimental import enable_iterative_imputer  # noqa: F401  (activates IterativeImputer)
from sklearn.impute import IterativeImputer
from sklearn.preprocessing import OneHotEncoder

try:  # team layout: the repo root is the working directory and python_modelBuilding/ is a package
    from python_modelBuilding.adjustments import (
        add_pressure_features, add_shock_index, set_impossible_zeros_to_nan)
    from python_modelBuilding.risk_scores import add_lqsofa
except ImportError:  # running from inside the python_modelBuilding/ folder itself
    from adjustments import add_pressure_features, add_shock_index, set_impossible_zeros_to_nan
    from risk_scores import add_lqsofa

# The instructor's list of categorical columns (copied from training.ipynb).
CAT_FEATS = [
    'sex_adm', 'spo2onoxy_adm', 'respdistress_adm',
    'caprefill_adm', 'bcseye_adm', 'bcsmotor_adm',
    'bcsverbal_adm', 'bcgscar_adm', 'vaccmeasles_adm',
    'vaccpneumoc_adm', 'vaccdpt_adm', 'priorweekabx_adm',
    'priorweekantimal_adm', 'symptoms_adm_rash', 'symptoms_adm_cough',
    'symptoms_adm_cough_chronic', 'symptoms_adm_diarrhea', 'symptoms_adm_diarrhea_chronic',
    'symptoms_adm_fever', 'symptoms_adm_fever_chronic', 'symptoms_adm_vomiting',
    'symptoms_adm_sleepy', 'symptoms_adm_edemafeet', 'symptoms_adm_urinecolor',
    'symptoms_adm_oliguria', 'symptoms_adm_bloodstool', 'symptoms_adm_seizures',
    'symptoms_adm_jaundice', 'comorbidity_adm_airway', 'comorbidity_adm_cardiac',
    'comorbidity_adm_sicklecell', 'comorbidity_adm_tuberculosis', 'comorbidity_adm_disability',
    'priorhosp_adm', 'prioryearwheeze_adm', 'prioryearcough_adm',
    'diarrheaoften_adm', 'tbcontact_adm', 'feedingstatus_adm',
    'birthdetail_adm_premature', 'travelmethod_adm', 'traveldist_adm',
    'badhealthduration_adm', 'waterpure_adm', 'cookloc_adm',
    'lightfuel_adm', 'tobacco_adm', 'bednet_adm',
    'hctpretransfusion_adm', 'hivstatus_adm', 'malariastatuspos_adm',
]

TARGET = "inhospital_mortality"
NON_FEATURES = [TARGET, "studyid_adm"]  # studyid_adm only exists in the CSVs and is an ID, not a feature
MISSING_SENTINEL = -2147483648          # the instructor's "missing" code for numeric columns


def _normalise_label(value):
    """Recode one categorical value to the instructor's pickle labels (my step 1).

    CSV -> pickle:  Yes -> TRUE, No -> FALSE, Unknown -> NA, "Not applicable ..." -> NA.
    Values that are already pickle-style (TRUE/FALSE/NA, or real booleans) are kept, and any
    other label (for example a feeding-status category) is left exactly as it is.
    I checked on the training data that these four rules are the ONLY differences between
    the CSV and the pickle, so this is a complete mapping and does not touch other categories.
    """
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return np.nan
    if isinstance(value, (bool, np.bool_)):
        return "TRUE" if value else "FALSE"
    text = str(value).strip()
    lowered = text.lower()
    if lowered in ("yes", "true"):
        return "TRUE"
    if lowered in ("no", "false"):
        return "FALSE"
    if lowered in ("na", "unknown", "nan", "") or lowered.startswith("not applicable"):
        return np.nan
    return text


class Preprocessor:
    def __init__(self, impute=True, add_features=True, add_risk_scores=False, fill_risk_scores=False):
        self.impute = impute
        self.add_features = add_features
        self.add_risk_scores = add_risk_scores
        self.fill_risk_scores = fill_risk_scores

    # ---- steps that need no fitting -------------------------------------------------
    def _clean(self, raw):
        """Steps 1-3: recode labels, missing codes -> NaN, impossible zeros -> NaN."""
        missing = [c for c in self.cat_feats_ + self.numeric_feats_ if c not in raw.columns]
        if missing:
            raise ValueError(f"Input data is missing required columns: {missing}")
        df = raw[self.cat_feats_ + self.numeric_feats_].copy()

        for col in self.cat_feats_:
            df[col] = df[col].map(_normalise_label).astype(object)
        for col in self.numeric_feats_:
            df[col] = pd.to_numeric(df[col].replace("NA", np.nan), errors="coerce")
        df[self.numeric_feats_] = df[self.numeric_feats_].replace(MISSING_SENTINEL, np.nan)

        return set_impossible_zeros_to_nan(df)

    # ---- fit / transform ------------------------------------------------------------
    def fit(self, train_raw):
        """Learn the encoder and imputer from TRAINING rows only."""
        self.cat_feats_ = list(CAT_FEATS)
        self.numeric_feats_ = [c for c in train_raw.columns
                               if c not in CAT_FEATS and c not in NON_FEATURES]
        df = self._clean(train_raw)

        self.encoder_ = OneHotEncoder(sparse_output=False, handle_unknown="ignore")
        self.encoder_.fit(df[self.cat_feats_])
        self.onehot_names_ = [
            f"{feat}_category_{k}"
            for feat, cats in zip(self.cat_feats_, self.encoder_.categories_)
            for k in range(len(cats))
        ]
        self.imputer_ = None
        if self.impute:
            self.imputer_ = IterativeImputer(random_state=0).fit(df[self.numeric_feats_])

        built = self._build(train_raw)
        # Only SI and pulse pressure always get a fallback value. An incomplete clinical score stays
        # missing unless fill_risk_scores=True (needed for logistic regression).
        fill_cols = ["SI"] + (["pulse_pressure"] if self.add_features else []) \
            + (["lqsofa_bcs_adapted"] if (self.add_risk_scores and self.fill_risk_scores) else [])
        self.fallback_ = built[fill_cols].median()
        self.feature_names_ = list(built.columns)
        return self

    def transform(self, raw):
        """Apply the fitted steps to any raw data (train, test, or the instructor's data)."""
        out = self._build(raw)
        if self.imputer_ is not None:
            # With imputation on, no NaN may be left (logistic regression cannot take them).
            # SI / pulse pressure can still be NaN if the imputer predicted a pressure <= 0,
            # so fill those with the median seen in training (and the risk score, if asked to).
            out = out.fillna(self.fallback_)
        return out

    def _build(self, raw):
        df = self._clean(raw)
        cats = pd.DataFrame(self.encoder_.transform(df[self.cat_feats_]),
                            columns=self.onehot_names_, index=df.index)
        if self.imputer_ is not None:
            nums = pd.DataFrame(self.imputer_.transform(df[self.numeric_feats_]),
                                columns=self.numeric_feats_, index=df.index)
        else:
            nums = df[self.numeric_feats_]
        out = pd.concat([nums, cats], axis=1)
        # The instructor's SI, but safe when the systolic pressure is not positive (see adjustments.py).
        out = add_shock_index(out)
        if self.add_features:
            out = add_pressure_features(out)
        # getattr: Preprocessor objects saved before this option existed must still load and run.
        if getattr(self, "add_risk_scores", False):
            # Computed from the cleaned raw columns (before encoding/imputation): a missing sign is
            # not assumed normal, so the score is NaN when a component is missing.
            out = add_lqsofa(out, df)
        return out
