# Model building: BMEG 423 sepsis CDSS

This folder has the models for our sepsis project: logistic regression as the baseline, LightGBM as our main model, and TabPFN as a comparison. It also has the course scoring function and the code that saves the final model for the submission.

## Where things stand (Nov 25)

Currently, **LightGBM without the risk score** (`lgbm_final.joblib`) is in the lead. It scored 2.01 ± 0.27 in cross-validation and 2.96 on the test set, which clears the rubric's test-set bar (above 1.5). The hidden-set bar (above 1.0) only gets checked when we submit. TabPFN with the open weights the instructor asked us to use did no better in cross-validation, scored lower on the test set and is much slower, so it's only a comparison in the report. Adding the "LqSOFA risk score" feature didn't improve LightGBM either (p = 0.97), so the final model doesn't use it.

`lgbm_final.joblib` is on GitHub (it holds no patient data). `tabpfn_final.joblib` is not, because it contains all the labelled training children; it's TabPFN-2 with 1 pass and only kept for comparison.

## Files

| File | What it does |
|---|---|
| `models.py` | Logistic regression and LightGBM, both used as `model.fit(X, y)` and `model.predict_proba(X)` |
| `optimization.py` | The course weighted score (same as the instructor's `evaluate_performance.py`), the threshold search, repeated cross-validation, and the paired permutation test for comparing two models |
| `models.ipynb` | LR and LightGBM: preprocess, compare with cross-validation, test whether differences are real, score on the test set, save the final model |
| `tabpfn.ipynb` | TabPFN-2 with the same steps, plus a 1 vs 2 pass test and the leakage check |
| `python_modelBuilding/` | Yasmine's preprocessing (`preprocessor.py`, `adjustments.py`) and risk scores (`risk_scores.py`). Her own README in that folder explains the details |
| `requirements.txt` | Package versions |

## Setup

```
conda create -n bmeg423 python=3.11 -y
conda activate bmeg423
pip install -r requirements.txt
```
On a Mac, LightGBM also needs OpenMP: `conda install -c conda-forge llvm-openmp -y`.

Put the three course CSVs from Canvas (`train_2026-11-11.csv`, `test_2026-11-11.csv`, `validate_2026-11-11.csv`) in a folder called `data/`. It's in `.gitignore`, so the data never goes on GitHub. `validate` is the hidden set: 1,800 children with no outcomes. In VS Code, pick the `bmeg423` kernel before running anything.

Versions used: Python 3.11, numpy 2.4.6, pandas 3.1.1, scikit-learn 1.9.1, LightGBM 4.7.0, joblib 1.6.0, TabPFN 10.2.0 (PyTorch 2.15.0).

## How to run

`models.ipynb` takes about a minute, most of it for the permutation tests. `tabpfn.ipynb` takes about 45 minutes on a laptop CPU, so only rerun it if you really need to.

Both notebooks follow the same steps, so their numbers can be compared directly. Section 1 preprocesses the data (fitted on the training rows only). Section 2 compares the models with cross-validation: train and test are pooled (2,886 children, 125 deaths) and each model is fit 15 times (5 folds, repeated 3 times). Section 3 trains on the training set and scores once on the test set, with the speed penalty; this is the number the rubric asks for. Section 4 retrains on all labelled children and saves the model.

In `models.ipynb`, `USE_RISK_SCORES` in section 1 turns LqSOFA on or off. With it on, section 4 saves `lgbm_with_risk_scores_final.joblib` instead, so the main model file isn't overwritten.

## What's in a .joblib file

Each file is one Python dictionary with the fitted preprocessor, the model, the threshold and the column order. That's everything the scoring script needs to clean the instructor's raw data and make predictions:

```python
saved = joblib.load("lgbm_final.joblib")
X = saved["preprocessor"].transform(raw_cohort)[saved["feature_columns"]]
prob = saved["model"].predict_proba(X.values)[:, 1]
flag = prob >= saved["thresh"]   # flagged as high risk
```

The file doesn't contain any code, so `python_modelBuilding/preprocessor.py`, `adjustments.py` and `risk_scores.py` have to be in the submission zip too. Load it with the same scikit-learn version.

A TabPFN file is different. Instead of a fitted model it holds the labelled children (`X_context`, `y_context`), the weights version (`"v2"`) and the settings, and the model is rebuilt when it loads:

```python
from tabpfn import TabPFNClassifier
from tabpfn.constants import ModelVersion
model = TabPFNClassifier.create_default_for_version(
    ModelVersion(saved["model_version"]), device="cpu", **saved["settings"]
).fit(saved["X_context"], saved["y_context"])
```

## TabPFN notes

TabPFN isn't trained by us. Its weights were pretrained by Prior Labs, and it predicts by comparing each new child to our labelled children in one pass (Hollmann et al., Nature 2025). The instructor approved it as our one extra package.

On Nov 23 the instructor asked us not to use weights that need a sign-up, so we switched from TabPFN-3.5 to the open TabPFN-2 weights (modified Apache 2.0 licence). They download automatically the first time, with no account. TabPFN-2 refuses to run on a CPU with more than 1,000 labelled rows, so we set `ignore_pretraining_limits=True`. That only lifts this speed check (our 2,886 rows and 174 columns are well inside what TabPFN-2 was built for) and doesn't change any predictions. It's saved in the model settings so it also works on the instructor's laptop.

The instructor was worried that scoring all unseen children at once could let one child's prediction use the others' data. We checked this in section 3.6 of `tabpfn.ipynb`: scoring 100 test children together, in reverse order, and one at a time gave probabilities that differed by at most 4 × 10⁻⁷, which is just rounding. He accepted this.

TabPFN and LightGBM crash when they run in the same Python session on a Mac, which is why they're in separate notebooks. TabPFN-2 is also slow on a laptop: 0.030 s per child with 1 pass and 0.049 s with 2, which costs about 0.4 and 0.7 points through the speed penalty.

## Results

Weighted score. Cross-validation is the mean ± SD over 3 repeats of 5-fold cross-validation, without the speed penalty. The test score includes the speed penalty. "Stand-in" was my early placeholder preprocessing; "Yasmine's" is her `Preprocessor`.

| Model | Preprocessing | Cross-validation | Test |
|---|---|---|---|
| Logistic regression | Stand-in | 0.78 ± 0.07 | 1.22 |
| Logistic regression | Yasmine's | 0.82 ± 0.04 | 1.26 |
| Logistic regression | Yasmine's + LqSOFA | 0.82 ± 0.04 | 1.27 |
| LightGBM | Stand-in | 2.20 ± 0.18 | 3.05 |
| **LightGBM (submitted)** | **Yasmine's** | **2.01 ± 0.27** | **2.96** |
| LightGBM | Yasmine's + LqSOFA | 2.04 ± 0.26 | 2.72 |
| TabPFN-2, 1 pass | Yasmine's | 1.89 ± 0.29 | 1.45 |
| TabPFN-2, 2 passes | Yasmine's | 2.25 ± 0.21 | 2.33 |
| TabPFN-3.5, 1 pass (not allowed) | Yasmine's | 3.85 ± 0.22 | 3.24 |
| TabPFN-3.5, 2 passes (not allowed) | Yasmine's | 3.90 ± 0.11 | 3.33 |

Other cross-validation numbers: LightGBM AUC 0.82 and AUPRC 0.25; TabPFN-2 (2 passes) AUC 0.82 and AUPRC 0.27; TabPFN-3.5 AUC 0.90 and AUPRC 0.43.

**Statistical tests.** We used paired permutation tests: both models predict every child on the same folds, and the test swaps their predictions at random 9,999 times to see how often a difference this big happens by chance. LightGBM is clearly better than logistic regression (+1.56, p = 0.0002). Adding LqSOFA to LightGBM made no difference (−0.003, p = 0.97). For TabPFN-2, 2 passes beat 1 pass (+0.52, p = 0.057, borderline). We didn't run a formal test between TabPFN-2 and LightGBM.

**Why LqSOFA didn't help.** The score itself works: the death rate goes from 2.3% at a score of 0 to 6.6% at 1 and about 11% at 2 or more, and it's missing for only 0.35% of children. But it's built from heart rate, breathing rate, capillary refill and the Blantyre coma scale, which LightGBM already uses. The Blantyre answers are among its most important features. With and without LqSOFA, LightGBM's predictions correlate at 0.99. The lower test score with LqSOFA (2.72 vs 2.96) is within the noise of a single test split.

**What else we learned.** Cleaning the data made no measurable difference, because the CSVs were already clean; its value is that the model also works on the instructor's pickle files. And with TabPFN, the weights matter more than the method: with TabPFN-3.5 it was by far the best model, but with the open TabPFN-2 weights it's no better than LightGBM. We'll only mention TabPFN-3.5 in the report without its numbers, since the instructor asked us not to use it.
