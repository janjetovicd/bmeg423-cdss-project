#!/usr/bin/env python
# Evaluation tools for the BMEG 423 mortality models.
# The model libraries (LightGBM, TabPFN) are only loaded inside their own worker processes,
# so the heavier parts of this package are imported the first time they are asked for.
from .data import DatasetSpec, load_dataset, compatibility_report
from .metrics import compute_metrics, best_threshold

__all__ = [
    'DatasetSpec', 'load_dataset', 'compatibility_report', 'compute_metrics', 'best_threshold',
    'cross_validate', 'create_fold_manifest', 'RunConfig', 'run_evaluation',
    'load_scoring_artifact', 'benchmark_run'
]

# Function that Python calls when cdss_eval.<name> has not been imported yet
def __getattr__(name):
    if name in {'cross_validate', 'create_fold_manifest', 'RunConfig', 'run_evaluation'}:
        from . import runner
        return getattr(runner, name)
    if name == 'load_scoring_artifact':
        from .scoring import load_scoring_artifact
        return load_scoring_artifact
    if name == 'benchmark_run':
        from .benchmark import benchmark_run
        return benchmark_run
    raise AttributeError(name)
