# Model building — BMEG 423 sepsis CDSS

This part trains and compares the classifiers, defines the optimization function (the course weighted score and the decision threshold), and saves the final model for the submission packager.

## Status (Nov 24, 2026)
- **Current recommendation: LightGBM** as the submitted model, with TabPFN-2 reported as a comparison in the paper. With the open TabPFN-2 weights the instructor asked us to use, TabPFN only ties LightGBM in cross-validation and scores lower on the test split (see Results). The team still has to confirm this.
- **Ready for evaluation:** `lgbm_final.joblib` (Yasmine's preprocessing, saved Nov 23). `lr_final.joblib` can be made in seconds from `models.ipynb` (set `CHOSEN = "lr"` in section 4).
- **Not for submission:** `tabpfn_final.joblib` (saved Nov 24) uses the TabPFN-2 weights but with **1 pass** (threshold 0.08), the setting that fell just under the 1.5 test bar. It can be used to compare against LightGBM, but it is not a submission candidate. If the team picks TabPFN-2 instead of LightGBM, rerun section 4 of `tabpfn.ipynb` with `N_CHOSEN = 2` first.
- **Not yet in the models:** the clinical risk score features (Phoenix, PEWS, qSOFA) the instructor suggested. All results below are without them.

## Files
| File | What it does |
|---|---|
| `models.py` | Logistic regression baseline and LightGBM, scikit-learn style (`.fit(X, y)`, `.predict_proba(X)`) |
| `optimization.py` | The course weighted score (identical to the instructor's `evaluate_performance.py`), threshold search, and repeated cross-validation |
| `models.ipynb` | LR and LightGBM: load features → compare with CV → train/test score → fit the final model and save it |
| `tabpfn.ipynb` | TabPFN-2, same steps, in its own notebook (see TabPFN notes for why), plus a paired permutation test of 1 vs 2 passes (3.5) and a batch-invariance (leakage) check (3.6) |
| `python_modelBuilding/preprocessor.py`, `adjustments.py` | Yasmine's preprocessing (raw data → numeric table); must stay in this folder because `preprocessor.py` imports from `python_modelBuilding` |
| `requirements.txt` | Exact package versions used |

## Setup
```
conda create -n bmeg423 python=3.11 -y
conda activate bmeg423
pip install -r requirements.txt
```
Mac only: LightGBM also needs OpenMP: `conda install -c conda-forge llvm-openmp -y` (or `brew install libomp` without conda).

Then put the three course CSVs (`train_2026-11-11.csv`, `test_2026-11-11.csv`, `validate_2026-11-11.csv`, from the assignment package on Canvas) in a folder called `data/`. The folder is in `.gitignore` and is never committed. (`validate_2026-11-11.csv` is the hidden set: 1,800 children with the outcome column empty.)

In VS Code, select the `bmeg423` interpreter/kernel before running the notebooks.

The first run of `tabpfn.ipynb` needs internet once: it downloads the TabPFN-2 weights (no account needed), then they are cached.

## Versions used
Python 3.11, numpy 2.4.6, pandas 3.1.1, scikit-learn 1.9.1, LightGBM 4.7.0, joblib 1.6.0, TabPFN 10.2.0 (PyTorch 2.15.0).

## How to run
`models.ipynb` runs in seconds. `tabpfn.ipynb` takes about 45 minutes on a laptop CPU with TabPFN-2 (section 2 ≈ 19 min, section 3 ≈ 5 min, 3.5 ≈ 7 min, 3.6 ≈ 7 min), plus about 15–20 min for section 4 if the TabPFN model is saved. To save time when rerunning, set `SETTINGS = [2]` in cell 1 (1 pass is ruled out, see TabPFN notes). Both notebooks use the same input and the same evaluation, so their tables are directly comparable:
1. **Input data**: Yasmine's `Preprocessor`, fitted on the training rows only and applied to train and test.
2. **Model comparison**: repeated 5-fold cross-validation on train + test pooled (2,886 children, 125 deaths; 3 repeats × 5 folds = 15 fits per model). Use this to choose between models and settings.
3. **Train → test**: fit on the training set, threshold chosen by CV on the training set, scored once on the test set, including the inference-speed penalty. This is the number the rubric asks for.
4. **Final model**: refit the preprocessor and the chosen model on all labelled data and save them.

## Input
```python
from python_modelBuilding.preprocessor import Preprocessor
pre = Preprocessor(impute=True, add_features=True).fit(train_raw)   # learns from training rows only
X_train = pre.transform(train_raw)
X_test = pre.transform(test_raw)
```
It accepts both the CSVs (`Yes`/`No`) and the instructor's pickles (`TRUE`/`FALSE`), turns the missing codes and impossible zeros into missing values, one-hot encodes, imputes, and adds the shock index and pulse pressure (174 columns when fitted on the training set, no missing values). `transform` only applies what `fit` learned, one row at a time; nothing is re-learned from new data. Clinical risk scores and age-adjusted features are still to come.

## What the packager gets from me
`<model>_final.joblib` (not committed; share it directly) is one Python dictionary. Every version contains:
- `saved["preprocessor"]`: the fitted `Preprocessor`, used to clean the instructor's raw data exactly like ours,
- `saved["thresh"]`: the decision threshold (probability at or above it = flagged high risk),
- `saved["feature_columns"]`: the column names in the order the model expects,

and, depending on the model:
- **LR / LightGBM:** the fitted model, `saved["model"]`. This is a scikit-learn pickle, so load it with the same scikit-learn version.
- **TabPFN-2:** not a fitted object but the context data, `saved["X_context"]` (all 2,886 labelled children, cleaned) and `saved["y_context"]` (their outcomes), the weights version `saved["model_version"]` (`"v2"`) and `saved["settings"]` (`{"n_estimators": 2, "random_state": 0, "ignore_pretraining_limits": True}` if 2 passes are chosen). Rebuild it once in `load_sepsis_model`:
  ```python
  from tabpfn import TabPFNClassifier
  from tabpfn.constants import ModelVersion
  model = TabPFNClassifier.create_default_for_version(
      ModelVersion(saved["model_version"]), device="cpu", **saved["settings"]
  ).fit(saved["X_context"], saved["y_context"])
  ```
  TabPFN's `.fit()` only stores the context rows, so this is fast and avoids pickling PyTorch objects. Plain `TabPFNClassifier(...)` would load the newest (gated) weights instead, so keep `create_default_for_version`. Keep `ignore_pretraining_limits` in the settings or the rebuild fails on the instructor's laptop (see TabPFN notes). The TabPFN-2 weights download automatically on first use with no account; to avoid any download on the instructor's laptop, bundle the checkpoint file in the zip and pass `model_path=<path to the .ckpt>` as an extra keyword.

The `.joblib` holds the preprocessor's learned values but not its code, so `python_modelBuilding/preprocessor.py` and `adjustments.py` must be in the zip and importable when the `.joblib` is loaded.

## TabPFN notes
- Approved by the instructor as our one extra package (`pip install tabpfn`, which pulls in PyTorch). He asked us to report how well it works.
- **TabPFN is not trained or fine-tuned.** Its weights were pretrained once by Prior Labs and never change; it predicts by in-context learning, reading our labelled training rows together with the new patients in one forward pass (Hollmann et al., Nature 2025).
- **Weights: TabPFN-2 (open source, no setup).** On Nov 23 the instructor asked us not to use weights that need a sign-up or licence (TabPFN-2.5 and later) and to use the TabPFN-2 weights, which are under a modified Apache 2.0 licence (attribution required). `tabpfn.ipynb` selects them with `TabPFNClassifier.create_default_for_version(ModelVersion.V2, ...)`; the first run downloads the classifier checkpoint from Hugging Face (`Prior-Labs/TabPFN-v2-clf`) without any account or key, and it is cached for offline use after that.
- **CPU guard.** The `tabpfn` package refuses to run TabPFN-2 (and 2.5) on a CPU with more than 1,000 labelled training rows, because it expects that to be slow; the 3/3.5 weights allow 5,000, which is why the error only appeared after switching. Only the labelled rows count, not the children being predicted. `ignore_pretraining_limits=True` lifts this guard. It also skips the check that the data is inside TabPFN-2's pretraining range (10,000 rows, 500 columns), but we have 2,886 rows and 174–177 columns, so that check would pass anyway. It changes no predictions. It is set in the saved settings rather than through the `TABPFN_ALLOW_CPU_LARGE_DATASET` environment variable, because the variable would not exist on the instructor's computer.
- **TabPFN and LightGBM can't run in the same Python process on macOS.** PyTorch and LightGBM each load their own OpenMP library, and loading both crashes (segmentation fault) or freezes. That's why TabPFN has its own notebook, and why the final submission must be one model, not a LightGBM + TabPFN ensemble.
- **Speed (TabPFN-2, laptop CPU).** 1 pass took 0.030 s per child and 2 passes 0.049 s, which costs about 0.4 and 0.7 points of weighted score through the speed penalty. (The older TabPFN-3.5 weights took 0.008 and 0.018 s.) The instructor's script predicts about 4,700 children in total (training, test and hidden), so even 2 passes finish in about 4 minutes; the cost is in the score, not the waiting.
- **1 vs 2 passes.** TabPFN-2: 2 passes beat 1 pass by 0.52 in CV (paired permutation test on out-of-fold predictions, 9,999 permutations, p = 0.057, borderline), and also on the test split (2.33 vs 1.45, where 1 pass falls just under the 1.5 rubric bar). So if TabPFN-2 is used, use 2 passes. (With the older 3.5 weights there was no difference: −0.08, p = 0.44.)
- **Training data in the model file.** A TabPFN model is the pretrained weights plus our labelled rows (its context), so a TabPFN submission contains the course training data. The instructor allowed this on Nov 23 (either load his pickle files or include the data in the `.joblib`; we include it), while noting that this design would be unusual in real clinical deployment.
- **Leakage check (section 3.6).** The instructor was concerned that scoring the whole unseen cohort at once lets a child's prediction use other unseen children. We ran the whole pipeline (raw row → `Preprocessor.transform` → TabPFN) on 100 random test children as one batch, in reversed order, and, for 10 of them, one child at a time. The largest difference in predicted probability was 4.0 × 10⁻⁷ (one at a time) and 3.6 × 10⁻⁷ (reversed), i.e. rounding error, so predictions do not depend on the other unseen children. This matches the TabPFN-2 code, where new rows attend only to the labelled training rows (`tabpfn/architectures/tabpfn_v2.py`, `AlongColumnAttention`).

## Results
Weighted score; CV is the mean ± SD over 3 repeats of 5-fold cross-validation (no speed penalty); train → test includes the speed penalty. "Stand-in" is the early placeholder (one-hot encoding + median fill); "Yasmine's" is her `Preprocessor` (cleaning, shock index, pulse pressure; no clinical scores or age-adjusted features yet). Stand-in results are tagged `results-standin` in git. Rubric bars: above 1.5 on the test set and above 1.0 on the hidden set.

| Model | Preprocessing | CV weighted score | Train → test weighted score |
|---|---|---|---|
| Logistic regression | Stand-in | 0.78 ± 0.07 | 1.22 |
| Logistic regression | Yasmine's | 0.82 ± 0.04 | 1.26 |
| LightGBM | Stand-in | 2.20 ± 0.18 | 3.05 |
| LightGBM | Yasmine's | 2.01 ± 0.27 | 2.96 |
| TabPFN-3.5 weights (1 pass) | Stand-in | 4.00 ± 0.13 | 3.08 |
| TabPFN-3.5 weights (1 pass) | Yasmine's | 3.85 ± 0.22 | 3.24 |
| TabPFN-3.5 weights (2 passes) | Stand-in | 3.96 ± 0.12 | 2.72 |
| TabPFN-3.5 weights (2 passes) | Yasmine's | 3.90 ± 0.11 | 3.33 |
| **TabPFN-2 weights (1 pass)** | Yasmine's | 1.89 ± 0.29 | 1.45 |
| **TabPFN-2 weights (2 passes)** | Yasmine's | 2.25 ± 0.21 | 2.33 |

Other CV metrics (Yasmine's preprocessing): LightGBM AUC 0.82, AUPRC 0.25; TabPFN-2 (2 passes) AUC 0.82, AUPRC 0.27, F1 0.37, ECE 0.011; TabPFN-2 (1 pass) AUC 0.80, AUPRC 0.25; TabPFN-3.5 (1 pass) AUC 0.90, AUPRC 0.43.

**What this means.**
- The cleaning made no measurable difference (all changes are within SD), because the CSVs were already clean; its value is that the model also works on the instructor's pickle format.
- **TabPFN-2 vs LightGBM:** level in CV (2.25 ± 0.21 vs 2.01 ± 0.27, within one SD, same AUC), and lower on the test split (2.33 vs 2.96), partly because of TabPFN-2's speed penalty (about 0.7 points). Not yet compared with a formal paired test.
- **Weights matter more than the method:** with the gated TabPFN-3.5 weights, TabPFN was clearly the best model (about 7 SDs above LightGBM in CV); with the open TabPFN-2 weights that lead disappears. The 3.5 rows are kept as a comparison for the paper only (pending the instructor's OK to report them); they are not a submission option.
- LightGBM clears both rubric bars on our test split, is fast, needs no PyTorch, and its model file contains no patient data, so it is the recommended submission. Logistic regression stays as the baseline.

## Next steps
1. Add the clinical risk scores (partial Phoenix, PEWS, age-adjusted qSOFA) and age-adjusted vital signs to the `Preprocessor` (Yasmine and Quinlan), then rerun both notebooks with and without them.
2. Test whether 16% missing lactate (as in the hidden set) hurts: blank lactate in 16% of each validation fold and compare, and compare with dropping lactate.
3. Compare TabPFN-2 (2 passes) and LightGBM with the same paired permutation test (save each notebook's out-of-fold predictions, compare in one cell).
4. Team decision: LightGBM (recommended) or TabPFN-2 (2 passes) as the submitted model. If TabPFN-2, rerun section 4 of `tabpfn.ipynb` with `N_CHOSEN = 2`.
5. Abteen: run each `.joblib` through `score_submission.ipynb` before any submission.
