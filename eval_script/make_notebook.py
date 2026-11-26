#!/usr/bin/env python
# Creates a small notebook for looking at the results of a finished run.
# The notebook only reads saved files. It does not train or tune anything.
import argparse, nbformat, platform
from pathlib import Path

# Text and code of the notebook cells, in the order they appear
INTRODUCTION = """# BMEG 423 — mortality model evaluation

This notebook inspects a completed evaluation run. Running all cells does **not** retrain
models or retune thresholds. The command-line evaluator produces the folds, frozen predictions,
uncertainty intervals and figures first.

**Interpretation:** the course test set was previously inspected during model development, so
it is not independent external validation. The course dictionary describes synthetic data; its
subgroup patterns do not establish real clinical effects. `1` means in-hospital death, not a
confirmed sepsis diagnosis. The unlabelled validation cohort supplies predictions only."""

SETUP_CODE = """from pathlib import Path
import json
import sys
import pandas as pd
from IPython.display import display, Markdown, Image, FileLink

# Find the project folder (the one that holds cdss_eval) from wherever this notebook is opened
PROJECT_ROOT = Path.cwd()
while not (PROJECT_ROOT / 'cdss_eval').is_dir() and PROJECT_ROOT != PROJECT_ROOT.parent:
    if (PROJECT_ROOT / 'eval_script' / 'cdss_eval').is_dir():
        PROJECT_ROOT = PROJECT_ROOT / 'eval_script'
        break
    PROJECT_ROOT = PROJECT_ROOT.parent
if not (PROJECT_ROOT / 'cdss_eval').is_dir():
    PROJECT_ROOT = Path({recorded_root})
RUN_DIR = PROJECT_ROOT / {run_location}
sys.path.insert(0, str(PROJECT_ROOT))
from cdss_eval.reporting import build_report

def read_table(name):
    path = RUN_DIR / name
    try:
        return pd.read_csv(path) if path.exists() else pd.DataFrame()
    except pd.errors.EmptyDataError:
        return pd.DataFrame()

def show_figure(name):
    path = RUN_DIR / 'figures' / name
    if path.exists():
        display(Image(filename=str(path), width=1000))

print('Saved run:', RUN_DIR)
"""

COHORT_TEXT = """## Cohort and input quality

Raw summaries normalize missing codes and impossible nonpositive values, without imputation.
Inspect age ranges and unknown outcomes before interpreting model performance."""

COHORT_CODE = """display(read_table('statistics/cohort_overview.csv'))
audit_path = RUN_DIR / 'data_audit.json'
if audit_path.exists():
    print(json.dumps(json.loads(audit_path.read_text()), indent=2))
show_figure('cohort_missingness.png')"""

METRICS_TEXT = """## Cross-validation and frozen test evaluation

Every fold fits its preprocessing using training rows only. Threshold selection is restricted
to development data. PR AUC uses the course trapezoidal definition; average precision is
reported separately."""

METRICS_CODE = """metrics = read_table('metrics.csv')
display(metrics)
for split in ['cv', 'test']:
    show_figure(f'{split}_roc_pr.png')
    show_figure(f'{split}_calibration.png')"""

UNCERTAINTY_TEXT = """## Test uncertainty and paired model comparisons

The ordinary paired bootstrap samples the same test children for every model, keeping fitted
models and thresholds fixed. It measures evaluation-sample uncertainty, not model-training
uncertainty. Delta is model B minus model A; direction of improvement depends on the metric."""

UNCERTAINTY_CODE = """display(read_table('statistics/test_metric_intervals.csv'))
display(read_table('statistics/paired_model_differences.csv'))"""

FAILURES_TEXT = """## Failure and success cases

Compare **FN vs TP among deaths** and **FP vs TN among survivors**. Counts and confidence
intervals matter more than a ranking of small subgroups. These are exploratory associations,
not explanations of causation."""

FAILURE_FIGURES_CODE = """models = []
if not metrics.empty:
    models = metrics['model'].drop_duplicates().tolist()
for model in models:
    for suffix in ['errors', 'age_predictions', 'measurements', 'subgroups']:
        show_figure(f'{model}_test_{suffix}.png')
subgroups = read_table('statistics/subgroup_performance.csv')
if not subgroups.empty:
    is_shown = (subgroups['split'] == 'test') & subgroups['variable'].isin(['age', 'sex'])
    display(subgroups[is_shown])"""

FAILURE_TABLES_CODE = """comparisons = read_table('statistics/failure_comparisons.csv')
if not comparisons.empty:
    test_comparisons = comparisons[comparisons['split'] == 'test']
    display(test_comparisons[test_comparisons['level'] == 'continuous'])
    display(test_comparisons[test_comparisons['level'] != 'continuous'].head(40))
notes_path = RUN_DIR / 'statistics' / 'analysis_notes.json'
if notes_path.exists():
    print(json.dumps(json.loads(notes_path.read_text()), indent=2))"""

LITERATURE_TEXT = """## Literature and reusable interfaces

Prespecified subgroup choices use pediatric low-resource acute-care literature. Dataset
adapters must explicitly map units, predictors, outcome horizon and population. A dataset
missing required predictors cannot automatically validate the full course model."""

LITERATURE_CODE = """literature_paths = [
    PROJECT_ROOT / 'literature_review.md',
    PROJECT_ROOT / 'docs' / 'literature_review.md',
    PROJECT_ROOT / 'literature' / 'literature_review.md',
    PROJECT_ROOT / 'reports' / 'literature_review.md',
    PROJECT_ROOT / 'LITERATURE_REVIEW.md'
]
for path in literature_paths:
    if path.exists():
        display(Markdown(path.read_text()))
        break
else:
    display(Markdown('See the HTML report for primary-source references and interpretation '
                     'limits.'))"""

REPORT_TEXT = """## Portable report

Rebuilding the HTML embeds saved figures and tables; it does not rerun training or bootstrap
analyses. See the project README for the Python API and CLI commands for new runs or
datasets."""

REPORT_CODE = """report_path = build_report(RUN_DIR, PROJECT_ROOT)
display(FileLink(str(report_path)))
print('Report ready:', report_path)"""

# Function to write notebooks/evaluation_report.ipynb for a run. Returns the notebook's path.
def create_notebook(project_root, run_dir):
    project_root = Path(project_root).resolve()
    run_dir = Path(run_dir).resolve()

    # Record the run folder relative to the project when possible, so that the notebook also
    # works on a teammate's computer
    try:
        run_location = repr(run_dir.relative_to(project_root).as_posix())
    except ValueError:
        run_location = repr(str(run_dir))
    setup_code = SETUP_CODE.format(recorded_root=repr(str(project_root)),
                                   run_location=run_location)

    # Put the cells together
    markdown = nbformat.v4.new_markdown_cell
    code = nbformat.v4.new_code_cell
    cells = [
        markdown(INTRODUCTION),
        code(setup_code),
        markdown(COHORT_TEXT),
        code(COHORT_CODE),
        markdown(METRICS_TEXT),
        code(METRICS_CODE),
        markdown(UNCERTAINTY_TEXT),
        code(UNCERTAINTY_CODE),
        markdown(FAILURES_TEXT),
        code(FAILURE_FIGURES_CODE),
        code(FAILURE_TABLES_CODE),
        markdown(LITERATURE_TEXT),
        code(LITERATURE_CODE),
        markdown(REPORT_TEXT),
        code(REPORT_CODE)
    ]
    notebook = nbformat.v4.new_notebook(cells=cells, metadata={
        'kernelspec': {'display_name': 'Python 3', 'language': 'python', 'name': 'python3'},
        'language_info': {'name': 'python', 'version': platform.python_version()}
    })
    output = project_root / 'notebooks' / 'evaluation_report.ipynb'
    output.parent.mkdir(parents=True, exist_ok=True)
    nbformat.write(notebook, output)
    return output

if __name__ == '__main__':
    parser = argparse.ArgumentParser(
        description='Create a lightweight, executable notebook for inspecting an existing run.'
    )
    parser.add_argument('run_dir', type=Path)
    parser.add_argument('--project-root', type=Path, default=Path(__file__).resolve().parent)
    args = parser.parse_args()
    print(create_notebook(args.project_root, args.run_dir))
