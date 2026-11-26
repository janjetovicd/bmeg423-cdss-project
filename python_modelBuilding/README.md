# Preprocessing and features (BMEG 423 sepsis CDSS)

Turns raw admission data into the numeric table the models use. It accepts both the course CSVs and the instructor's pickles, so a model trained on one can be scored on the other.

## Files
| File | What it does |
|---|---|
| `preprocessor.py` | The `Preprocessor` class: raw DataFrame in, numeric feature table out (`fit` on training rows, `transform` on anything) |
| `adjustments.py` | Cleaning and feature functions used by the `Preprocessor`: impossible zeros → missing, a safe shock index, pulse pressure |
| `risk_scores.py` | Clinical risk score feature: LqSOFA (a qSOFA adapted for children, using the Blantyre Coma Scale) |
| `exploration.ipynb` | Data exploration behind the decisions below (missingness, age trends, correlations, mortality by category) |

All three `.py` files must stay together in `python_modelBuilding/` and ship together, because the fitted `Preprocessor` is saved inside the model file and `joblib` needs to import them when loading.

## Usage
Run from the repository root (the folder that contains `python_modelBuilding/`):
```python
from python_modelBuilding.preprocessor import Preprocessor

pre = Preprocessor().fit(train_raw)      # learns encoder and imputer from TRAINING rows only
X_train = pre.transform(train_raw)
X_test = pre.transform(test_raw)         # same steps, nothing re-learned
```
`transform` works on a whole table or a single row, ignores a missing `inhospital_mortality` column and any extra columns, and gives the same output for CSV and pickle input.

## What it does, in order
1. **Recode labels** so CSV and pickle look the same: `Yes`→`TRUE`, `No`→`FALSE`, `Unknown` and `Not applicable…`→`NA`. These four rules are the only differences between the CSVs and the pickles (checked on the training data). Without this step the one-hot encoder, which is set to ignore unknown categories, silently zeroes about 40 columns when the format changes. `studyid_adm` (CSV only) is ignored.
2. **Missing codes → NaN**: the string `'NA'` and the sentinel `-2147483648` (instructor's step).
3. **Impossible zeros → NaN**, before imputation: glucose, living children (`alivechildren_adm`), systolic and diastolic pressure, heart rate. `deadchildren_adm` is not included, since 0 is a real answer there. In the training data this affects 7 glucose and 2 living-children cells.
4. **One-hot encode** the categorical columns, fitted on training rows only (instructor's step).
5. **Impute** missing numeric values with `IterativeImputer`, fitted on training rows only (instructor's step).
6. **Shock index** `SI = HR / systolic pressure` (instructor's feature), written so it is NaN, never infinite, when the systolic pressure is not positive.
7. **Pulse pressure** `systolic − diastolic` (NaN if not positive).
8. *(optional)* **LqSOFA** score, see below.

## Options
| Option | Default | Effect |
|---|---|---|
| `impute` | `True` | Fill missing numbers. Logistic regression needs it; LightGBM and TabPFN accept NaN so `impute=False` is possible. |
| `add_features` | `True` | Adds pulse pressure. `False` gives the instructor's columns plus SI only. |
| `add_risk_scores` | `False` | Adds the column `lqsofa_bcs_adapted`. Off by default so the feature table, and any model trained on it, is unchanged. |
| `fill_risk_scores` | `False` | With `impute=True`, fills a missing risk score with its training median. Leave off for LightGBM and TabPFN (the NaN is kept). **Logistic regression needs `True`.** |

Default output is 174 columns; with `add_risk_scores=True` it is 175.

## LqSOFA (`risk_scores.py`)
A BCS-adapted LqSOFA following the supplementary tables of *Identifying critically ill children in Malawi: a modified qSOFA score for low-resource settings* (PLOS Global Public Health, 2024). Four components, each 0 (criterion absent) or 1 (criterion present), total 0 to 4:
- capillary refill ≥ 3 seconds (`caprefill_adm`)
- Blantyre Coma Scale < 5 (summed from `bcseye_adm`, `bcsmotor_adm`, `bcsverbal_adm`)
- heart rate above the age-specific Bonafide 99th centile
- respiratory rate above the age-specific Bonafide 99th centile

Choices to keep in mind (also in the module docstring):
- The paper's Table C has two Bonafide columns; this uses "99-1". The simplified "99-2" values are in the file for a sensitivity check.
- The paper says capillary refill "> 3 seconds"; the dataset asks "3 or more seconds", so the dataset's definition is used.
- If any component is missing the total is NaN. A missing sign is not assumed to be normal.
- A label that is present but unrecognised (for example a typo in a coma-scale answer) is also treated as missing, but raises a `UserWarning` naming the column and the labels, so it is not mistaken for genuinely missing data.
- Known limitation: BCS < 5 may overcount in young infants (the motor "localizes pain" response may not be developed under about 9 months). No age correction is applied. In this data 9.9% of children under 9 months and 8.9% of older children score below 5.

The threshold tables were checked cell by cell against the paper's supplement.

## Feature checks
- The LqSOFA threshold tables were checked cell by cell against the paper's supplement (included here as `journal.pgph.0002388.s002.docx`; Tables B and C).
- On its own, LqSOFA reaches an AUC of 0.665 for in-hospital mortality on the pooled train + test data (the paper reports 0.68 and 0.70 in its two cohorts).
- CSV and pickle input give identical features, so a model trained on one format can be scored on the other.
- Model-level results (scores with and without these features) are in the model-building README, since model evaluation lives with the model-building branch. A comparison with real LightGBM is still to be run.

## For packaging the submission
- Ship `preprocessor.py`, `adjustments.py` and `risk_scores.py` together inside a folder named `python_modelBuilding/` that is importable from where the code runs.
- Use the same scikit-learn version as in training (`requirements.txt`): fitted scikit-learn objects are saved inside the `Preprocessor`.
- The instructor's scoring script passes the whole raw cohort to `get_sepsis_score` in one call. Batch speed is about 0.0001 s per patient; a single-row call is much slower (about 0.04 s) but is not how the script times it.

## Not done
- PEWS and Phoenix scores (suggested by the instructor). The dataset has no platelets, clotting tests or vasoactive drug data, so Phoenix could only be a partial version.
- Age-adjusted vital signs and a weight-for-age z-score (needs the WHO reference tables).
