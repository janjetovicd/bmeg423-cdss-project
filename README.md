# Model building — BMEG 423 sepsis CDSS

This part trains and compares the classifiers, defines the optimization function (the course weighted score and the decision threshold), and saves the final model for the submission packager.

## Files
| File | What it does |
|---|---|
| `models.py` | Logistic regression baseline and LightGBM, scikit-learn style (`.fit(X, y)`, `.predict_proba(X)`) |
| `optimization.py` | The course weighted score (identical to the instructor's `evaluate_performance.py`), threshold search, and repeated cross-validation |
| `models.ipynb` | LR and LightGBM: load features → compare with CV → train/test score → fit the final model and save it |
| `tabpfn.ipynb` | TabPFN, same steps, in its own notebook (see TabPFN notes for why), plus a paired permutation test of 1 vs 2 passes |
| `python_modelBuilding/preprocessor.py`, `adjustments.py` | Yasmine's preprocessing (raw data → numeric table); must stay in this folder because `preprocessor.py` imports from `python_modelBuilding` |
| `requirements.txt` | Exact package versions used |

## Setup
```
conda create -n bmeg423 python=3.11 -y
conda activate bmeg423
pip install -r requirements.txt
```
Mac only: LightGBM also needs OpenMP: `conda install -c conda-forge llvm-openmp -y` (or `brew install libomp` without conda).

Then put the three course CSVs (`train_2026-11-11.csv`, `test_2026-11-11.csv`, `validate_2026-11-11.csv`, from the assignment package on Canvas) in a folder called `data/`. The folder is in `.gitignore` and is never committed.

In VS Code, select the `bmeg423` interpreter/kernel before running the notebooks.

## Versions used
Python 3.11, numpy 2.4.6, pandas 3.1.1, scikit-learn 1.9.1, LightGBM 4.7.0, joblib 1.6.0, TabPFN 10.2.0 (PyTorch 2.15.0).

## How to run
Run all cells of `models.ipynb` (seconds) and of `tabpfn.ipynb` (about 10–12 minutes on a laptop CPU, including the permutation test). Both notebooks use the same input and the same evaluation, so their tables are directly comparable:
1. **Input data**: Yasmine's `Preprocessor`, fitted on the training rows only and applied to train and test.
2. **Model comparison**: repeated 5-fold cross-validation on train + test pooled (2,886 children, 125 deaths; 3 repeats × 5 folds = 15 fits per model). Use this to choose between models and settings.
3. **Train → test**: fit on the training set, threshold chosen by CV on the training set, scored once on the test set, including the inference-speed penalty. This is the number the rubric asks for.
4. **Final model**: refit the preprocessor and the chosen model on all labelled data and save them.

`tabpfn.ipynb` also has section 3.5, a paired permutation test comparing 1 and 2 passes.

## Input
```python
from python_modelBuilding.preprocessor import Preprocessor
pre = Preprocessor(impute=True, add_features=True).fit(train_raw)   # learns from training rows only
X_train = pre.transform(train_raw)
X_test = pre.transform(test_raw)
```
It accepts both the CSVs (`Yes`/`No`) and the instructor's pickles (`TRUE`/`FALSE`), turns the missing codes and impossible zeros into missing values, one-hot encodes, imputes, and adds the shock index and pulse pressure (174 columns, no missing values). Age-adjusted features from the feature roles are still to come.

## What the packager gets from me
`<model>_final.joblib` (not committed) containing the fitted preprocessor (`saved["preprocessor"]`), the threshold, the expected feature columns, and:
- **LR / LightGBM:** the fitted model, `saved["model"]`. This is a scikit-learn pickle, so load it with the same scikit-learn version.
- **TabPFN:** not a fitted object but the context data, `saved["X_context"]`, `saved["y_context"]`, and `saved["settings"]` (`{"n_estimators": 1}`). Rebuild it once in `load_sepsis_model`:
  ```python
  from tabpfn import TabPFNClassifier
  model = TabPFNClassifier(device="cpu", **saved["settings"]).fit(saved["X_context"], saved["y_context"])
  ```
  TabPFN's `.fit()` only stores the context rows, so this is fast and avoids pickling PyTorch objects. To avoid a weights download on the instructor's laptop, bundle the checkpoint file in the zip and pass its path as `model_path` in the settings.

Because the saved preprocessor is a `Preprocessor` object, `preprocessor.py` and `adjustments.py` must be importable when the `.joblib` is loaded.

## TabPFN notes
- Approved by the instructor as our one extra package (`pip install tabpfn`, which pulls in PyTorch). He asked us to report how well it works.
- **TabPFN is not trained or fine-tuned.** Its weights were pretrained once by Prior Labs and never change; it predicts by in-context learning, reading our labelled training rows together with the new patients in one forward pass (Hollmann et al., Nature 2025).
- **One-time setup (free).** The TabPFN weights (version 2.5 and later) are under a free non-commercial license that must be accepted once before the first download:
  1. Register at https://ux.priorlabs.ai, accept the license on the **Licenses** tab, and copy a key from the **API Keys** tab.
  2. In a terminal with the `bmeg423` environment active, run:
     ```
     export TABPFN_TOKEN="your-key"
     python -c "import numpy as np; from tabpfn import TabPFNClassifier; TabPFNClassifier(device='cpu').fit(np.random.rand(20,3), np.array([0,1]*10)); print('TabPFN ready')"
     ```
  3. The weights (876 MB for TabPFN-3.5) are now cached locally and TabPFN runs offline; the key isn't needed again on this machine.
- **Never put the key in the notebook or any repo file.**
- Without this setup, `tabpfn.ipynb` stops with a `TabPFNLicenseError`. `models.ipynb` is unaffected.
- **TabPFN and LightGBM can't run in the same Python process on macOS.** PyTorch and LightGBM each load their own OpenMP library, and loading both crashes (segmentation fault) or freezes. That's why TabPFN has its own notebook, and why the final submission must be one model, not a LightGBM + TabPFN ensemble.
- **Speed.** `n_estimators` (TabPFN's internal ensemble size) sets the speed. With Yasmine's preprocessing, 1 pass took 0.0082 s per patient and 2 passes 0.0180 s, costing roughly 0.1 and 0.2 points of weighted score through the speed penalty (the default setting costs ≈ 1.6).
- **1 vs 2 passes.** A paired permutation test on out-of-fold predictions (9,999 permutations) found no significant difference in weighted score (stand-in preprocessing: −0.11, p = 0.27; Yasmine's preprocessing: −0.08, p = 0.44), so we use 1 pass.
- On CPU, the current TabPFN models handle up to 5,000 training rows; we have 2,886.
- A trained TabPFN is the pretrained weights plus our training rows (its context), so a TabPFN submission would contain the course training data. Waiting on the instructor's confirmation that this is acceptable.
- The instructor's laptop would hit the same license step. If TabPFN is our final model, we either bundle the weights in the zip (check that the license allows sharing them, and that 876 MB fits Canvas's upload limit) or fall back to the TabPFN-2 weights, which are Apache 2.0 with attribution and need no sign-up.

## Results
Weighted score; CV is the mean ± SD over 3 repeats of 5-fold cross-validation (no speed penalty); train → test includes the speed penalty. "Stand-in" is the early placeholder (one-hot encoding + median fill); "Yasmine's" is her `Preprocessor` (cleaning, shock index, pulse pressure; no age-adjusted features yet). Stand-in results are tagged `results-standin` in git.

| Model | Preprocessing | CV weighted score | Train → test weighted score |
|---|---|---|---|
| Logistic regression | Stand-in | 0.78 ± 0.07 | 1.22 |
| Logistic regression | Yasmine's | 0.82 ± 0.04 | 1.26 |
| LightGBM | Stand-in | 2.20 ± 0.18 | 3.05 |
| LightGBM | Yasmine's | 2.01 ± 0.27 | 2.96 |
| TabPFN (1 pass) | Stand-in | 4.00 ± 0.13 | 3.08 |
| TabPFN (1 pass) | Yasmine's | 3.85 ± 0.22 | 3.24 |
| TabPFN (2 passes) | Stand-in | 3.96 ± 0.12 | 2.72 |
| TabPFN (2 passes) | Yasmine's | 3.90 ± 0.11 | 3.33 |

The cleaning made no measurable difference (all changes are within SD), because the CSVs were already clean; its value is that the model now also works on the instructor's pickle format. TabPFN (1 pass) is the strongest model in cross-validation (AUC 0.90, AUPRC 0.43 vs LightGBM's 0.82 and 0.25, a gap of about 7 SDs in weighted score); on the single test split (48 deaths) the gap is smaller (3.24 vs 2.96). LightGBM clears both rubric bars and remains the safe first submission.

## Next steps
1. Rerun both notebooks once the age-adjusted features are added to the `Preprocessor`.
2. Test TabPFN vs LightGBM with the same paired permutation test (save each notebook's out-of-fold predictions, compare in one cell).
3. Settle the TabPFN submission questions with the instructor (training data as context, weights licence and size) before using it as our model.