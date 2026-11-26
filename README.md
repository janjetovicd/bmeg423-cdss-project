# BMEG 423 CDSS: in-hospital mortality prediction

This project compares logistic regression, LightGBM and TabPFN-2 for predicting in-hospital mortality from pediatric admission records. The outcome is `inhospital_mortality`: `0` means survived and `1` means died. The model notebooks use the original **1,980 training admissions, including 77 deaths**. Test evaluation is deferred.

## Project layout

| Location | Purpose |
| --- | --- |
| [`models.ipynb`](models.ipynb) | Logistic regression and LightGBM cross-validation, optional risk-score comparison and final export |
| [`tabpfn.ipynb`](tabpfn.ipynb) | TabPFN-2 comparisons, batch-consistency check and context export |
| [`models.py`](models.py), [`optimization.py`](optimization.py) | Estimator factories, nested validation, threshold selection, metrics and paired comparisons |
| [`python_modelBuilding/`](python_modelBuilding/README.md) | Raw-data preprocessing, derived features and adapted LqSOFA |
| [`eval_script/`](eval_script/README.md) | Evaluation of saved predictions and exports, diagnostic plots, statistics, reports and dataset/model adapters |
| [`external_validation/`](external_validation/README.md) | Scripts for acquiring and mapping additional datasets locally |

Course data, fitted artifacts, `cv_results/`, complete evaluator runs and runtime environments are generated or obtained locally and ignored by Git. Selected diagnostic PNGs are available in [`eval_script/figures/`](eval_script/figures/); their workflow provenance is explained in the evaluator README.

## Setup and data

Run from the repository root:

```bash
conda create -n bmeg423 python=3.11 -y
conda activate bmeg423
python -m pip install -r requirements.txt
python -m ipykernel install --user --name bmeg423 --display-name "BMEG 423"
```

On macOS, install OpenMP for LightGBM with `conda install -c conda-forge llvm-openmp -y`.

Place `train_2026-11-11.csv` in the local `data/` directory, or point `BMEG423_DATA` to the directory containing it:

```bash
export BMEG423_DATA="/absolute/path/to/course/Data"
```

Only the training CSV is needed for the model notebooks. Select the `BMEG 423` kernel and run all cells in `models.ipynb`. Run `tabpfn.ipynb` in a **separate, fresh kernel**. On macOS, LightGBM and the PyTorch runtime used by TabPFN can conflict when loaded in the same process.

## Features and models

The models use **69 raw admission predictors: 18 numeric and 51 categorical**. Identifiers and the outcome are excluded from the feature table. Preprocessing recodes CSV/pickle labels and missing values, cleans specified impossible zeros, learns categorical encoding and numeric imputation, and adds shock index and pulse pressure. The full-training default produces 174 processed columns; individual folds can contain fewer observed categories. See the [preprocessing guide](python_modelBuilding/README.md) for the exact schema and options.

Logistic regression applies fold-fitted standardization and L2 regularization. LightGBM uses restrained gradient-boosted trees. TabPFN-2 uses pretrained transformer weights with labelled training context; it does not train a new neural network on this cohort. The notebook compares one and two ensemble estimators, and retains one estimator for the export. Its CPU configuration permits the 1,980-row context with `ignore_pretraining_limits=True`. Weights may download on first use.

`USE_RISK_SCORES` in `models.ipynb` controls the optional BCS-adapted LqSOFA feature. The chosen preprocessing options are also used for final export.

## Validation and timing

Both notebooks use the same **three repeats of stratified five-fold outer CV**, with partition seeds 0, 1 and 2. For each outer fold:

1. Five inner folds of the outer-training records produce OOF probabilities for threshold selection.
2. Every inner and outer fit learns a fresh preprocessor and classifier using its own training rows. Logistic-regression scaling is inside that fitted model.
3. The selected threshold is frozen before scoring the untouched outer-validation records.
4. The first held-out raw-input call after fitting measures preprocessing, prediction and thresholding. Model loading and fitting are excluded. Its seconds per patient contribute to the course weighted score.

A complete OOF score is calculated for each repeat using each patient's own fold-selected threshold and the patient-weighted mean of its outer-fold times. Reports show the **mean ± SD of the three repeat scores**; SD describes partition variability and is not a confidence interval. `AUPRC` uses the course's trapezoidal precision–recall area. Paired permutation comparisons reuse cached OOF predictions with frozen thresholds. These exploratory comparisons fix `inference_speed=0` for both models and compare predictive performance; a hardware timing measurement is not permuted as independent patient evidence.

The notebooks leave the original test and unlabelled validation files unopened. Later evaluation is handled separately by the [evaluator](eval_script/README.md). Earlier test exposure during project development limits claims of an independent test evaluation.

### Benchmark saved CV results

From the repository root, run:

```bash
python benchmark_cv.py
```

This benchmarks LR, LightGBM and the two TabPFN ensemble settings in separate worker processes, using training data from `data/` or `BMEG423_DATA`. Each worker fits one outer training partition and times its held-out first preprocessing/prediction/thresholding call; warm-call medians are reported separately. Loading and fitting are outside the timer.

Results go to `cv_results/training_fold_benchmark/`: `speed.csv` records first-call and warm timing, while `repeat_scores_speed_included.csv`, `fold_scores_speed_included.csv` and `summary_speed_included.csv` rescore the saved OOF predictions. The original OOF and summary files are not overwritten. A single held-out-fold timing is applied across all saved repeats: this is an explicit timing overlay, not a rerun that times every outer fold. The notebook's full CV workflow records each outer fold's own first-call time when rerun.

The measured CPU benchmark below fitted 1,584 training records and scored 396 held-out records on an Apple M4 Pro. All four configurations reproduced the saved fold probabilities exactly. Timing includes raw preprocessing, probability prediction and thresholding; fitting and loading are excluded.

| Model | First call (ms/patient) | Speed-included weighted score | AUROC |
| --- | ---: | ---: | ---: |
| Logistic regression | 0.063 | 0.372 ± 0.065 | 0.743 ± 0.008 |
| LightGBM | 0.071 | 1.107 ± 0.197 | 0.808 ± 0.009 |
| TabPFN-2, 1 estimator | 36.659 | 0.315 ± 0.045 | 0.767 ± 0.004 |
| TabPFN-2, 2 estimators | 59.010 | 0.318 ± 0.144 | 0.799 ± 0.010 |

The weighted-score column applies the one-fold latency estimate to the three saved OOF repeats. Its SD describes variation across those repeats, not uncertainty in runtime. Warm medians are saved separately. These machine- and batch-specific timings do not reproduce the instructor's already-warmed train-then-test call order or establish performance on another machine. The original test cohort remains outside this benchmark.

## Generated results and exports

`cv_results/model_summary.csv` and `cv_results/tabpfn_summary.csv` contain repeat summaries. The corresponding `*_fold_scores.csv` and `*_oof.csv` files retain fold assignments, outcomes, probabilities and training-selected thresholds. Comparison tables, final thresholds, timing records and the TabPFN batch-consistency check are saved locally alongside them. Regenerate results after changing code or settings; latency depends on the execution environment and batch size.

Final operating thresholds are the median of the thresholds selected from the three cached training OOF arrays. Fresh preprocessing and the chosen model are then fitted on all training records. This deployment threshold is separate from the fold-specific thresholds used for reported CV metrics.

The default exports are `lgbm_train_only.joblib` and `tabpfn_train_only.joblib`. Enabling risk scores produces `lgbm_with_risk_scores_train_only.joblib`. Each export records preprocessing, feature order, threshold and training-cohort metadata. The files are created by local notebook execution and are not included in a clone.

### LightGBM prediction

Use the saved preprocessor and feature order without refitting:

```python
import joblib
import pandas as pd

raw = pd.read_csv("path/to/admissions.csv")
saved = joblib.load("lgbm_train_only.joblib")
X = saved["preprocessor"].transform(raw)[saved["feature_columns"]]
probability = saved["model"].predict_proba(X.values)[:, 1]
high_risk = probability >= saved["thresh"]
```

### TabPFN prediction

In a separate process, reconstruct TabPFN from the saved settings and labelled training context:

```python
import joblib
import pandas as pd
from tabpfn import TabPFNClassifier
from tabpfn.constants import ModelVersion

raw = pd.read_csv("path/to/admissions.csv")
saved = joblib.load("tabpfn_train_only.joblib")
model = TabPFNClassifier.create_default_for_version(
    ModelVersion(saved["model_version"]), device="cpu", **saved["settings"]
).fit(saved["X_context"], saved["y_context"])
X = saved["preprocessor"].transform(raw)[saved["feature_columns"]]
probability = model.predict_proba(X.values)[:, 1]
high_risk = probability >= saved["thresh"]
```

TabPFN context retains the original preprocessing precision. Keep the importable `python_modelBuilding/` modules with either export and use the recorded package versions from `requirements.txt` when loading fitted objects. Compatible external cohorts can be inspected and mapped through the [evaluator API](eval_script/README.md); column definitions, units and the outcome must match the intended task.
