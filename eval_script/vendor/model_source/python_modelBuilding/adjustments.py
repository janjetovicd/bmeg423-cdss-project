"""Adjustments to the instructor's preprocessing, based on my data exploration (exploration.ipynb).

Both training_adjusted.ipynb and adjusted_get_sepsis_score.py import these two functions,
so the model sees exactly the same transformations when it is trained and when it is scored.
If the submission is packaged as a zip, this file has to be included next to the scoring file.
"""
import numpy as np


# Columns where a recorded value of exactly 0 is physiologically impossible.
# In my exploration I found 7 children in the training set with glucose = 0 mmol/L.
# A living, admitted child cannot have a glucose of 0, so these are almost certainly
# missing values that were entered as 0 rather than real measurements.
# The same reasoning applies to alivechildren_adm (living children in the family): 2 training
# children have 0, but the admitted child is themself a living child, so the count is at least 1.
# I deliberately did NOT include deadchildren_adm: 0 is a real, very common answer there
# (1,522 of 1,979 children), not a missing value.
# Blood pressure and heart rate belong here too: a living child cannot have a systolic pressure,
# diastolic pressure or heart rate of 0 (or below). None of these occur in the training data, but
# the instructor's scoring data is unseen, and a systolic pressure of 0 would make the shock
# index SI = HR / SBP infinite, so I treat any non-positive value as missing as a precaution.
ZERO_MEANS_MISSING = [
    "glucose_mmolpl_adm",
    "alivechildren_adm",
    "sysbp_mmhg_adm",
    "diasbp_mmhg_adm",
    "hr_bpm_adm",
]


def set_impossible_zeros_to_nan(df):
    """Turn impossible zeros (and negative values) into NaN (my adjustment #1).

    This must run BEFORE the imputer. If the zeros were left in, the IterativeImputer
    would treat them as real glucose measurements: they would pull the imputed values
    for other missing columns toward 0, and the glucose column would keep a fake value
    instead of getting a sensible imputed one.
    Works on a copy, so the raw data passed in is never modified.
    """
    df = df.copy()
    for col in ZERO_MEANS_MISSING:
        if col in df.columns:
            # "<= 0" rather than "== 0": none of these columns can legitimately be negative either.
            df.loc[df[col] <= 0, col] = np.nan
    return df


def add_pressure_features(values):
    """Add the pulse pressure feature (my adjustment #2).

    Pulse pressure = systolic - diastolic blood pressure. It is a marker of circulatory
    status that the model cannot easily build for itself from two separate columns
    (a tree model only splits on one column at a time). It follows the same idea as the
    instructor's shock index (SI = HR / SBP), which is added in the same place.

    This runs AFTER imputation, next to SI, so both pressures are already filled in.
    A systolic pressure at or below the diastolic one is not physiologically possible (it would
    give a zero or negative pulse pressure), so those rows get NaN instead of a meaningless
    number, the same way SI is protected. This can only happen with bad input data or an
    unlucky imputed value; Preprocessor fills such NaNs with a training median when imputing.
    Expects the columns sysbp_mmhg_adm and diasbp_mmhg_adm to be present (names taken from my
    exploration notebook).
    """
    pulse_pressure = values["sysbp_mmhg_adm"] - values["diasbp_mmhg_adm"]
    return values.assign(pulse_pressure=pulse_pressure.where(pulse_pressure > 0))


def add_shock_index(values):
    """Shock index SI = heart rate / systolic pressure, protected against a bad denominator.

    The instructor's version is a plain division, which gives infinity when the systolic
    pressure is 0 and a meaningless negative value when it is below 0. I only divide where the
    systolic pressure is strictly positive; everywhere else SI is NaN, never inf.
    This check is needed even after imputation, because the imputer predicts values with a
    regression and nothing forces a predicted pressure to stay above 0.
    A NaN is fine for LightGBM and TabPFN; Preprocessor fills it with a training median when
    it is asked to impute (logistic regression cannot take NaN).
    """
    sbp = values["sysbp_mmhg_adm"]
    return values.assign(SI=values["hr_bpm_adm"] / sbp.where(sbp > 0))
