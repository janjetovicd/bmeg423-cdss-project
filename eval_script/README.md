# BMEG 423 CDSS evaluation

This folder contains evaluation code and PNG/SVG plots. The current evaluator reads
cross-validation predictions and frozen training-only exports produced in the parent
repository (`..`); it does not train models. The outcome is in-hospital death (`1` = died).
Data, model exports, complete runs, generated reports and local environments are not
included here.

## Saved plots

| Folder | What the plots represent |
|---|---|
| [`figures/frozen_exports/`](figures/frozen_exports/) | the current evaluation using saved CV predictions and frozen exports |
| [`figures/trained_by_evaluator/`](figures/trained_by_evaluator/) | the earlier workflow that trained models in the evaluator |
| [`figures/before_fixes/`](figures/before_fixes/) | the earlier workflow before the corrections |

The groups preserve the history of the analyses. Earlier plots are superseded for the
current comparison. The course test set was previously exposed during development, and the
course dictionary describes synthetic data; these figures do not establish independent
clinical validation. The literature and interpretation guidance are in `literature/`.

## Setup (once)

From this repository's `eval_script/` directory:

```bash
python3.11 -m venv .venv
.venv/bin/python -m pip install -e '.[tabpfn,excel]'
```

On a Mac, LightGBM also needs OpenMP:

```bash
conda create --prefix "$PWD/.native" --override-channels -c conda-forge llvm-openmp --yes
```

## Local inputs and new runs

Place the course train, test and unlabelled-validation CSVs locally in `../data/`, the
standard model-notebook location. Data directories remain ignored by Git. The examples
below select that location explicitly with `--data-dir ../data`.

Run `models.ipynb` and `tabpfn.ipynb` in the parent repository first, following its setup
instructions. Those notebooks create the ignored `cv_results/` predictions and
`*_train_only.joblib` exports required by the evaluator. Their `BMEG423_DATA` environment
variable points to the local course CSV directory.

Then, from `eval_script/`, pass that data location and choose a new local output directory:

```bash
./run.sh --data-dir ../data --output outputs/new_evaluation
```

For CSVs elsewhere, use `--data-dir /path/to/course/Data` or
`--data-dir "$BMEG423_DATA"`; the evaluator CLI does not read `BMEG423_DATA` automatically.
It imports the saved CV predictions, scores the test set with
the frozen exports, times each export in an isolated process and generates local statistics,
figures, an HTML report and a results notebook. Models with saved CV predictions enter the
CV analysis; test and validation scoring also require a training-only export.

For the fast models:

```bash
./run.sh --data-dir ../data --models lr lgbm --output outputs/quick_new
```

Generated runs and notebooks remain local and ignored. Open the new run's `report.html`
after it finishes. A repeated command resumes only when its inputs, exports, source
fingerprints and settings still match; after retraining or changing code, use a fresh
`--output` directory.

Other commands: `.venv/bin/python -m cdss_eval --help`. Dataset/model adapters and the
`inspect` and `predict` commands support compatible additional datasets. Column mapping,
units, endpoint and required predictors must match before an existing model can score them.
The preparation tools in [`../external_validation/`](../external_validation/) can acquire
and map additional sources locally.

## Source folders

| Folder or file | What is in it |
|---|---|
| `cdss_eval/` | evaluation code and the HTML template |
| `make_notebook.py` | creates a notebook from a completed local run |
| `examples/` | examples for another model or dataset |
| `vendor/course_reference/` | the instructor's scoring script |
| `vendor/model_source/` | an older model-code snapshot, retained as a fallback |
| `literature/` | the literature review and supporting references |
| `figures/` | saved PNG/SVG plots grouped by workflow |
