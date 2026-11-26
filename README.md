# Model building: BMEG 423 sepsis CDSS

<!-- # Abteen Fix: The workspace overview claimed ignored data and full runs were included. -> Describe the source and selected plots published in this branch. -->
## Source and plots

This branch publishes the model/evaluator code and selected plots:

| Location | Contents |
|---|---|
| [`models.ipynb`](models.ipynb), [`tabpfn.ipynb`](tabpfn.ipynb) and `python_modelBuilding/` | Corrected training-only model workflow and preprocessing source; notebook execution outputs are removed |
| [`eval_script/`](eval_script/README.md) | Frozen-model evaluation, statistics, report-generation code, literature references and the dataset API |
| [`eval_script/figures/`](eval_script/figures/) | Selected PNG/SVG plots grouped under `frozen_exports/`, `trained_by_evaluator/` and `before_fixes/` |
| [`external_validation/`](external_validation/README.md) | Dataset acquisition, mapping and preparation scripts; downloaded datasets are local |

The evaluator reads locally generated model-project CV predictions and training-only exports; it does not train replacement models. The [`trained_by_evaluator` plots](eval_script/figures/trained_by_evaluator/) describe an earlier evaluator-trained comparison. Its test results and thresholds belong to a separate workflow from the corrected notebook CV summaries below.

Course inputs, fitted model files, `cv_results/`, evaluator `outputs/`, generated result notebooks, local tests, runtime environments, caches and ignored lock snapshots remain local. A fresh clone supplies source and plots; obtain the course inputs separately and run the notebooks locally to generate exports and evaluation inputs.

Follow [`eval_script/README.md`](eval_script/README.md) for evaluator setup and commands, or [`external_validation/README.md`](external_validation/README.md) for external-dataset scripts. Individual PNG/SVG plots can be viewed directly on GitHub. Full HTML reports, raw predictions and complete run directories are generated locally and are not part of this branch.

<!-- # Abteen Fix: The earlier workflow mixed model comparison with held-out test evaluation. -> Keep the current notebook workflow training-only and defer test scoring. -->
This folder has the models for our sepsis project: logistic regression as the baseline, LightGBM as our main model, and TabPFN as a comparison. The notebooks now compare the models using only the original training CSV, choose thresholds within the training folds, and save separately named training-only artifacts.

<!-- # Abteen Fix: The old status presented pooled-data and test scores as current evidence. -> Identify the corrected workflow and its tracked fixes before reporting current results. -->
## Where things stand (Nov 25)

<!-- # Abteen Fix: The status named a local working branch instead of the submission branch. -> Identify abteens_branch and retain the training-only cohort and issue references. -->
The validated fixes are on branch `abteens_branch`, updated with `main` and the existing team model history. They address [issue #3: fold-specific preprocessing](https://github.com/janjetovicd/bmeg423-cdss-project/issues/3), [issue #4: keep test out](https://github.com/janjetovicd/bmeg423-cdss-project/issues/4), and [issue #5: training-only threshold selection](https://github.com/janjetovicd/bmeg423-cdss-project/issues/5). The current data are **1,980 training children with 77 deaths**; neither the test file nor the unlabelled validation file is read during this rerun.

<!-- # Abteen Fix: The previous final artifact included original test patients. -> Preserve that historical file and write new artifacts containing training data only. -->
<!-- # Abteen Fix: The artifact description implied generated model files were supplied by a clone. -> Identify the exports and historical model as local ignored files. -->
`lgbm_train_only.joblib` and `tabpfn_train_only.joblib` are generated locally by the notebooks and are ignored rather than shipped in this branch. The historical `lgbm_final.joblib` was fitted on pooled training and test data; an existing local copy is not the output of the corrected run.

## Files

<!-- # Abteen Fix: The old file descriptions included pooled preprocessing and test scoring. -> Describe the corrected raw-data CV workflow and its local audit outputs. -->
| File | What it does |
|---|---|
| `models.py` | Logistic regression and LightGBM, both used as `model.fit(X, y)` and `model.predict_proba(X)` |
| `optimization.py` | The course weighted score, threshold search, raw-data repeated CV, and fixed-threshold paired permutation comparisons |
| `models.ipynb` | LR and LightGBM: training-only CV, risk-score comparison, deferred test evaluation, and training-only export |
| `tabpfn.ipynb` | TabPFN-2 with the same CV steps, one versus two estimators, and a training-fold batch-invariance check |
| `python_modelBuilding/` | Yasmine's preprocessing (`preprocessor.py`, `adjustments.py`) and risk scores (`risk_scores.py`); the README in that folder explains the features |
| `requirements.txt` | The original package versions, unchanged by this fix |
| `tests/test_cv.py` (local development only) | Ignored regression checks for fold isolation, threshold selection, score parity, permutations and held-out-file exclusion; not shipped in a clone |
| `cv_results/` (local generated files) | Ignored numeric summaries, fold scores, OOF predictions, permutation results, final thresholds and audit files; not shipped in a clone |

## Setup

```
conda create -n bmeg423 python=3.11 -y
conda activate bmeg423
pip install -r requirements.txt
```
On a Mac, LightGBM also needs OpenMP: `conda install -c conda-forge llvm-openmp -y`.

<!-- # Abteen Fix: The original setup implied all three course cohorts were needed for model comparison. -> Require only the training CSV for the corrected notebook run. -->
Put `train_2026-11-11.csv` from Canvas in `data/`, which is ignored by Git. The notebooks also accept the directory in `BMEG423_DATA`; in this workspace they fall back to `../data/BMEG423_CDSS_Assignment_2026/Data` if no local `data/` exists. Test and unlabelled validation files may remain in that directory, but are not opened. In VS Code, pick the `bmeg423` kernel before running anything.

Versions used: Python 3.11, numpy 2.4.6, pandas 3.1.1, scikit-learn 1.9.1, LightGBM 4.7.0, joblib 1.6.0, TabPFN 10.2.0 (PyTorch 2.15.0).

## How to run

<!-- # Abteen Fix: The run instructions did not report the completed TabPFN notebook duration. -> Record both completed notebook runtimes while retaining separate-kernel execution. -->
Run all cells in `models.ipynb`, then run `tabpfn.ipynb` in a separate kernel. The corrected LR/LightGBM notebook completed in 143 seconds on this machine; the TabPFN notebook completed in 3409 seconds (about 57 minutes). These runs include the inner threshold-selection fits, outer CV fits and their comparison checks.

<!-- # Abteen Fix: The old workflow selected thresholds from the validation predictions it scored. -> Choose an outer fold threshold from inner OOF predictions within that fold training portion. -->
Both notebooks retain **three repeats of stratified five-fold CV**, with seeds 0, 1 and 2. In each outer fold, five inner folds of its training portion produce OOF probabilities for threshold selection on the existing grid. Every inner and outer fit gets a new encoder, imputer, fallback values and classifier; logistic-regression scaling stays inside its fold model. The outer validation rows contribute only to scoring at the frozen threshold. The original model settings and features are unchanged.

<!-- # Abteen Fix: A single threshold could not represent independent outer-fold operating points. -> Carry each validation record probability and its training-selected threshold together when summarizing a repeat. -->
The summary is the **mean ± SD of three repeat-level pooled OOF scores**, preserving the earlier reporting style. Each record uses its own outer-fold threshold; the displayed mean threshold is descriptive, not one threshold applied to all folds. SD describes variation across repeats and is **not a confidence interval**. CV uses zero inference time in the course formula, as before; it is not a speed benchmark. `AUPRC` is the course trapezoidal PR area, not average precision.

<!-- # Abteen Fix: The old permutation tests reoptimized thresholds on their evaluated outcomes. -> Reuse cached OOF probabilities and swap each probability with its fixed fold threshold. -->
The paired comparisons reuse first-repeat predictions on the same children and folds. Each permutation swaps the whole `(probability, threshold)` pair between models, without optimizing on validation outcomes. These comparisons are exploratory and conditional on the fitted folds; overlapping training folds limit their interpretation as independent confirmation.

<!-- # Abteen Fix: The old test and export sections reopened the original test cohort. -> Defer test scoring and fit final preprocessing and export context on training records only. -->
Section 3 explicitly defers test evaluation. Section 4 chooses the final operating threshold from the median of the best thresholds for the three cached training OOF arrays, then fits fresh preprocessing and the chosen model on all 1,980 original training records. That final threshold choice is for future data; the same arrays are not rescored as an independent evaluation. With `USE_RISK_SCORES = True`, the LightGBM export is `lgbm_with_risk_scores_train_only.joblib`; otherwise it is `lgbm_train_only.joblib`.

<!-- # Abteen Fix: The earlier instructions did not identify regression checks for the evaluation defects. -> Provide the command that tests fold-local preprocessing and training-only threshold selection. -->
<!-- # Abteen Fix: The test command could be read as available in every clone. -> Mark it as a local development check requiring the ignored test files. -->
Local development only: if the ignored `tests/test_cv.py` file is available, run it in an environment with `pytest` installed. These test files are not shipped with the branch:

```bash
# Abteen Fix: Evaluation leakage was not guarded by automated checks. -> Run the regression checks before rerunning the notebooks.
python -m pytest tests/test_cv.py -q
```

<!-- # Abteen Fix: The old outputs did not retain fold-level probabilities and audit evidence. -> Save local machine-readable CV outputs and training-only data-access records. -->
`cv_results/model_summary.csv` and `tabpfn_summary.csv` hold numeric means and SDs. The matching `*_fold_scores.csv` and `*_oof.csv` files retain each fold, repeat, patient ID, true outcome, probability and training-selected threshold. The directory also contains risk-score comparison OOF predictions, permutation tables, final export thresholds, and `tabpfn_batch_invariance.csv`. For the guarded rerun, `models_data_reads.jsonl`, `tabpfn_data_reads.jsonl`, `models_execution.json` and `tabpfn_execution.json` record file accesses, execution status and the optimization-source hash. Generated outputs and artifacts stay local through `.gitignore`.

## What's in a .joblib file

<!-- # Abteen Fix: The old loading example selected the pooled-data artifact. -> Load the new training-only artifact with its frozen preprocessing and feature order. -->
<!-- # Abteen Fix: The loading example could imply fitted exports were included in the repository. -> Require local notebook execution to create the files before loading them. -->
After local notebook execution, each generated file is a Python dictionary with the fitted preprocessor, model, threshold and column order. It also records `training_only`, `training_rows` and `training_deaths`. The following LightGBM scoring example requires that local export:

```python
# Abteen Fix: The old scoring example loaded a model fitted on test patients. -> Load the separately named training-only model and reuse its fitted preprocessing.
saved = joblib.load("lgbm_train_only.joblib")
X = saved["preprocessor"].transform(raw_cohort)[saved["feature_columns"]]
prob = saved["model"].predict_proba(X.values)[:, 1]
flag = prob >= saved["thresh"]   # flagged as high risk
```

The file doesn't contain any code, so `python_modelBuilding/preprocessor.py`, `adjustments.py` and `risk_scores.py` have to be in the submission zip too. Load it with the same scikit-learn version.

<!-- # Abteen Fix: The earlier TabPFN export included test patients and cast its feature context to float32. -> Store only original training context at the full preprocessing output precision. -->
A TabPFN file holds labelled training context (`X_context`, `y_context`), the weights version (`"v2"`) and settings. The current context is copied without narrowing precision and contains only the 1,980 training children and 77 deaths. Rebuild the pretrained classifier from that context when loading:

```python
# Abteen Fix: The prior loader example did not identify the training-only context file. -> Load that file and reconstruct TabPFN using its saved settings and context.
from tabpfn import TabPFNClassifier
from tabpfn.constants import ModelVersion
saved = joblib.load("tabpfn_train_only.joblib")
model = TabPFNClassifier.create_default_for_version(
    ModelVersion(saved["model_version"]), device="cpu", **saved["settings"]
).fit(saved["X_context"], saved["y_context"])
```

## TabPFN notes

TabPFN isn't trained by us. Its weights were pretrained by Prior Labs, and it predicts by comparing each new child to our labelled children in one pass (Hollmann et al., Nature 2025). The instructor approved it as our one extra package.

<!-- # Abteen Fix: The earlier capacity note described the pooled context used by the superseded workflow. -> Describe the original training-only context used by the corrected export. -->
On Nov 23 the instructor asked us not to use weights that need a sign-up, so we switched from TabPFN-3.5 to the open TabPFN-2 weights (modified Apache 2.0 licence). They download automatically the first time, with no account. TabPFN-2 refuses to run on a CPU with more than 1,000 labelled rows, so we retain `ignore_pretraining_limits=True`. The current full context is 1,980 rows and 174 features. `n_estimators=1` and `2` are ensemble sizes, not training epochs; their existing settings are unchanged.

<!-- # Abteen Fix: The updated batch-invariance notes omitted the completed validation-fold check. -> Report its saved probability differences and training-only validation cohort. -->
Section 3.6 fits preprocessing and TabPFN on the first outer training portion, then checks 100 of that fold's validation children together and in reverse order, plus the first 10 one at a time. Both the preprocessing and labelled context exclude those validation children. The maximum absolute differences were 1.32e-07 for batch versus single-row predictions and 1.15e-07 for batch versus reversed order. These saved results are in `cv_results/tabpfn_batch_invariance.csv`; the check does not use the original test set.

<!-- # Abteen Fix: The old speed comparison came from the superseded test-scoring workflow. -> Keep the Mac process-separation requirement while deferring new test-speed claims. -->
TabPFN and LightGBM previously crashed or froze when loaded in the same Mac Python session, so they remain in separate notebooks and kernels. This training-only rerun does not report a new test inference speed or a speed-adjusted test score.

<!-- # Abteen Fix: The old results table used pooled data and thresholds optimized on scored outcomes. -> Report the corrected training-only CV results separately from the historical numbers. -->
## Current results: training-only CV

<!-- # Abteen Fix: The current results description still treated completed TabPFN CV settings as unfinished. -> Identify both completed summary files as the sources for the training-only CV table. -->
Mean ± SD over three repeat-level OOF summaries; these are training-only validation scores, not test scores. All four settings below have completed cross-validation. LR and LightGBM come from `cv_results/model_summary.csv`; both TabPFN settings come from `cv_results/tabpfn_summary.csv`.

<!-- # Abteen Fix: The current comparison table still had placeholders for completed TabPFN settings. -> Fill both rows with the saved training-only CV means and standard deviations. -->
| Model | Weighted score | AUROC | AUPRC | F1 |
|---|---|---|---|---|
| Logistic regression | 0.373 ± 0.065 | 0.743 ± 0.008 | 0.126 ± 0.007 | 0.206 ± 0.003 |
| LightGBM | 1.108 ± 0.197 | 0.808 ± 0.009 | 0.177 ± 0.011 | 0.265 ± 0.022 |
| TabPFN-2, 1 estimator | 0.825 ± 0.045 | 0.767 ± 0.004 | 0.153 ± 0.003 | 0.253 ± 0.005 |
| TabPFN-2, 2 estimators | 1.138 ± 0.144 | 0.799 ± 0.010 | 0.179 ± 0.008 | 0.273 ± 0.017 |

<!-- # Abteen Fix: The earlier permutation results used pooled outcomes and repeated threshold optimization. -> Label the corrected first-repeat fixed-policy comparisons as exploratory. -->
In the current first-repeat comparisons, LightGBM minus LR is +1.002 in weighted score (`p = 0.0032`); adding LqSOFA to LightGBM is −0.401 (`p = 0.0190`). These use only training OOF predictions and frozen fold thresholds. They are exploratory results, not new test evidence. The final training-only LightGBM export uses threshold 0.12, the median of 0.07, 0.12 and 0.12 from the cached repeat-level OOF arrays.

<!-- # Abteen Fix: The current comparison text omitted the completed TabPFN permutation result. -> Add the saved first-repeat fixed-policy comparison without presenting it as new test evidence. -->
For the current first-repeat TabPFN comparison, two estimators minus one is +0.565 in weighted score (`p = 0.0340`). This is the saved exploratory comparison of fixed training-only OOF probability/threshold pairs, not the difference between the three-repeat means and not a test-set result.

<!-- # Abteen Fix: The current export notes omitted the completed training-only TabPFN operating point. -> Record the saved threshold and retain the original one-estimator export setting. -->
The completed TabPFN export retains the original `N_CHOSEN = 1` setting and uses threshold 0.07, the median of 0.08, 0.06, 0.07 from its cached training OOF arrays. Its training-only context is saved in `tabpfn_train_only.joblib`.

<!-- # Abteen Fix: The original status and results described a superseded pooled-data evaluation. -> Retain those records under an explicit historical label rather than presenting them as current. -->
## Historical (superseded)

<!-- # Abteen Fix: The earlier results have preprocessing leakage and outcome-tuned validation thresholds. -> Treat the preserved material below as historical and use the corrected results above for this rerun. -->
The following is retained from the earlier README. Its status statements, model choices, pooled-CV scores, test scores and significance claims refer to the **old workflow**. They are superseded for the current comparison. Earlier test exposure remains a limitation even though the present notebooks leave test data out.

<!-- # Abteen Fix: The old status could still be read as the current model assessment. -> Present its original wording as an explicitly historical quotation. -->
### Earlier status

> Currently, **LightGBM without the risk score** (`lgbm_final.joblib`) is in the lead. It scored 2.01 ± 0.27 in cross-validation and 2.96 on the test set, which clears the rubric's test-set bar (above 1.5). The hidden-set bar (above 1.0) only gets checked when we submit. TabPFN with the open weights the instructor asked us to use did no better in cross-validation, scored lower on the test set and is much slower, so it's only a comparison in the report. Adding the "LqSOFA risk score" feature didn't improve LightGBM either (p = 0.97), so the final model doesn't use it.

> The historical model files came from the earlier workflow and are local ignored artifacts. `tabpfn_final.joblib` contains labelled context; these generated files are excluded from this branch.

<!-- # Abteen Fix: The earlier pooled-data table is not the corrected CV result. -> Keep it below the superseded label for provenance only. -->
### Earlier results and interpretation

<!-- # Abteen Fix: This result or interpretation came from the superseded evaluation. -> Preserve it as historical context without using it as a current validation claim. -->
Weighted score. Cross-validation is the mean ± SD over 3 repeats of 5-fold cross-validation, without the speed penalty. The test score includes the speed penalty. "Stand-in" was my early placeholder preprocessing; "Yasmine's" is her `Preprocessor`.

<!-- # Abteen Fix: This result or interpretation came from the superseded evaluation. -> Preserve it as historical context without using it as a current validation claim. -->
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

<!-- # Abteen Fix: This result or interpretation came from the superseded evaluation. -> Preserve it as historical context without using it as a current validation claim. -->
Other cross-validation numbers: LightGBM AUC 0.82 and AUPRC 0.25; TabPFN-2 (2 passes) AUC 0.82 and AUPRC 0.27; TabPFN-3.5 AUC 0.90 and AUPRC 0.43.

<!-- # Abteen Fix: This result or interpretation came from the superseded evaluation. -> Preserve it as historical context without using it as a current validation claim. -->
**Statistical tests.** We used paired permutation tests: both models predict every child on the same folds, and the test swaps their predictions at random 9,999 times to see how often a difference this big happens by chance. LightGBM is clearly better than logistic regression (+1.56, p = 0.0002). Adding LqSOFA to LightGBM made no difference (−0.003, p = 0.97). For TabPFN-2, 2 passes beat 1 pass (+0.52, p = 0.057, borderline). We didn't run a formal test between TabPFN-2 and LightGBM.

<!-- # Abteen Fix: This result or interpretation came from the superseded evaluation. -> Preserve it as historical context without using it as a current validation claim. -->
**Why LqSOFA didn't help.** The score itself works: the death rate goes from 2.3% at a score of 0 to 6.6% at 1 and about 11% at 2 or more, and it's missing for only 0.35% of children. But it's built from heart rate, breathing rate, capillary refill and the Blantyre coma scale, which LightGBM already uses. The Blantyre answers are among its most important features. With and without LqSOFA, LightGBM's predictions correlate at 0.99. The lower test score with LqSOFA (2.72 vs 2.96) is within the noise of a single test split.

<!-- # Abteen Fix: This result or interpretation came from the superseded evaluation. -> Preserve it as historical context without using it as a current validation claim. -->
**What else we learned.** Cleaning the data made no measurable difference, because the CSVs were already clean; its value is that the model also works on the instructor's pickle files. And with TabPFN, the weights matter more than the method: with TabPFN-3.5 it was by far the best model, but with the open TabPFN-2 weights it's no better than LightGBM. We'll only mention TabPFN-3.5 in the report without its numbers, since the instructor asked us not to use it.
