"""Clinical risk score features (the prof suggested adding standard clinical scores as features).

Currently implemented: LqSOFA, a qSOFA adapted for children in low-resource settings, using the
Blantyre Coma Scale (BCS) in place of AVPU. I implement a BCS-adapted LqSOFA, with an additional
dataset-specific capillary-refill approximation (see the choices below), following:

    "Identifying critically ill children in Malawi: A modified qSOFA score for low-resource
    settings", PLOS Global Public Health (2024), doi:10.1371/journal.pgph.0002388
    Supplementary Table B (components) and Table C (heart / respiratory rate cut-offs).

Each of four components scores 0 (criterion absent) or 1 (criterion present); the total is 0 to 4.
A value below the 99th-centile cut-off is "not flagged", which is not necessarily clinically normal:
    1. Capillary refill time >= 3 seconds
    2. Blantyre Coma Scale < 5 (the paper's replacement for AVPU)
    3. Heart rate above the age-specific Bonafide 99th centile
    4. Respiratory rate above the age-specific Bonafide 99th centile

Choices I made that the paper does not fully settle (please keep these in the report):
  * Bonafide column: Table C lists "99-1" (the 99th-centile cut-offs) and "99-2" (a simplified
    version). I use 99-1. The 99-2 values are kept below so a sensitivity check is easy.
  * Capillary refill: the paper says "> 3 seconds"; this dataset's question is "3 or more
    seconds" (caprefill_adm), so I use the dataset's definition.
  * Missing data: if ANY of the four components is missing, the total is NaN. A missing sign is not
    assumed to be normal.
  * Unrecognised labels: a label that is present but not one of the expected spellings (for example a
    typo in a Blantyre Coma Scale answer) is also treated as missing, but it raises a UserWarning that
    names the column and the unexpected labels, so it is not confused with genuinely missing data.
    It is a warning and not an error on purpose, so a scoring run is never stopped by it.
  * Known limitation: BCS < 5 may overcount in young infants (the motor "localizes pain" response
    may not yet be developed below about 9 months). I have not applied any age correction.

Input to these functions is the CLEANED raw table (Preprocessor._clean): categorical labels already
recoded to TRUE/FALSE, missing codes already NaN, and age in months (agecalc_adm).
"""
import warnings

import numpy as np
import pandas as pd

# Age band edges in months: [0,3) [3,6) [6,9) [9,12) [12,18) [18,24) [2,3)y [3,4)y [4,5)y [5,6)y
# [6,8)y [8,12)y [12,13)y [13,15)y [15,18)y. Ages outside 0 to 18 years give NaN (component missing).
AGE_EDGES_MONTHS = np.array([0, 3, 6, 9, 12, 18, 24, 36, 48, 60, 72, 96, 144, 156, 180, 216])

# Table C, "BONAFIDE 99-1" columns (99th-centile cut-offs). Respiratory rate for 0-<1 week up to
# 2-<3 months is 76 in every sub-band, so those are merged into the first band.
HR_99_1 = np.array([186, 182, 178, 176, 173, 170, 167, 164, 161, 161, 155, 147, 138, 138, 132])
RR_99_1 = np.array([76, 71, 67, 63, 60, 57, 54, 52, 50, 50, 46, 41, 35, 35, 32])

# Table C, "BONAFIDE 99-2" (simplified), kept only for a possible sensitivity analysis.
HR_99_2 = np.array([180, 180, 180, 180, 170, 170, 170, 160, 160, 160, 150, 150, 140, 140, 140])
RR_99_2 = np.array([75, 75, 65, 65, 55, 55, 55, 50, 50, 50, 45, 45, 35, 35, 35])

# Blantyre Coma Scale labels as they appear in the data (identical in the CSVs and the pickles).
BCS_EYE = {"Watches or follows": 1, "Fails to watch or follow": 0}
BCS_MOTOR = {
    "Localizes painful stimulus": 2,
    "Withdraws limb from painful stimulus": 1,
    "No response or inappropriate response": 0,
}
BCS_VERBAL = {
    "Cries appropriately with pain, or, if verbal, speaks": 2,
    "Moan or abnormal cry with pain": 1,
    "No vocal response to pain": 0,
}


def _map_labels(series, mapping, column):
    """Map text labels to points. Unrecognised (non-missing) labels become NaN and trigger a warning."""
    mapped = series.map(mapping)
    unexpected = series[mapped.isna() & series.notna()].unique()
    if len(unexpected):
        warnings.warn(
            f"{column}: unrecognised label(s) {sorted(map(str, unexpected))} treated as missing "
            f"(expected one of {sorted(map(str, mapping))})",
            UserWarning, stacklevel=3)
    return mapped


def _age_band(age_months):
    """Index of the age band for each child, as an integer array.

    Invalid ages return -1: a missing age, or an age outside 0 to 18 years (0 <= age < 216 months).
    Callers must treat -1 as "no age band" (lqsofa_components turns it into a missing component),
    never as a real band index, because -1 would otherwise wrap around to the last band in a lookup.
    """
    age = pd.to_numeric(age_months, errors="coerce").to_numpy(dtype=float)
    band = np.searchsorted(AGE_EDGES_MONTHS, age, side="right") - 1
    valid = ~np.isnan(age) & (age >= AGE_EDGES_MONTHS[0]) & (age < AGE_EDGES_MONTHS[-1])
    return np.where(valid, band, -1)


def blantyre_coma_score(df):
    """Blantyre Coma Scale total, 0 to 5 (eye 0-1 + motor 0-2 + verbal 0-2). NaN if any part is missing."""
    parts = [
        _map_labels(df["bcseye_adm"], BCS_EYE, "bcseye_adm"),
        _map_labels(df["bcsmotor_adm"], BCS_MOTOR, "bcsmotor_adm"),
        _map_labels(df["bcsverbal_adm"], BCS_VERBAL, "bcsverbal_adm"),
    ]
    total = parts[0] + parts[1] + parts[2]  # NaN propagates: any missing part -> NaN total
    return total.rename("bcs_total")


def lqsofa_components(df, hr_cutoffs=HR_99_1, rr_cutoffs=RR_99_1):
    """The four 0/1 components and their total. NaN components are kept so they can be inspected."""
    band = _age_band(df["agecalc_adm"])
    in_range = band >= 0

    def above(values, cutoffs):
        v = pd.to_numeric(values, errors="coerce").to_numpy(dtype=float)
        limit = np.where(in_range, cutoffs[np.where(in_range, band, 0)], np.nan)
        # Non-finite or non-positive vital signs cannot give a usable component (a negative rate must
        # not count as "not flagged", and +infinity must not count as flagged).
        valid = np.isfinite(v) & (v > 0) & np.isfinite(limit)
        out = np.where(valid, (v > limit).astype(float), np.nan)
        return pd.Series(out, index=df.index)

    crt = _map_labels(df["caprefill_adm"], {"TRUE": 1.0, "FALSE": 0.0}, "caprefill_adm")
    bcs = blantyre_coma_score(df)
    comp = pd.DataFrame({
        "lq_crt": crt,
        "lq_bcs_below_5": (bcs < 5).astype(float).where(bcs.notna()),
        "lq_hr_above_99": above(df["hr_bpm_adm"], hr_cutoffs),
        "lq_rr_above_99": above(df["rr_brpm_app_adm"], rr_cutoffs),
    }, index=df.index)
    components = comp.copy()
    # Audit column only (how many of the four components were available); it is not added to the model.
    comp["lqsofa_components_available"] = components.notna().sum(axis=1)
    # The total requires all four components: min_count=4 gives NaN if any one is missing.
    comp["lqsofa_bcs_adapted"] = components.sum(axis=1, min_count=4)
    return comp


def add_lqsofa(values, cleaned):
    """Append the LqSOFA total (column lqsofa_bcs_adapted) to the feature table.

    `cleaned` is the cleaned raw table (before one-hot encoding / imputation); `values` is the
    feature table being built. Both share the same index.
    """
    return values.assign(lqsofa_bcs_adapted=lqsofa_components(cleaned)["lqsofa_bcs_adapted"])
