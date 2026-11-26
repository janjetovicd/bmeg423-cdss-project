#!/usr/bin/env python
# Checks on a finished run: nothing changed since it was made, the saved files agree with
# each other, and the test score matches the instructor's own scoring script.
import numpy as np, pandas as pd, importlib.util, json
from pathlib import Path
from .data import PROJECT_ROOT, file_sha256
from .metrics import compute_metrics
from .runner import write_json

# Function to check that the frozen exports, the code and the data are still the ones the
# run used
def _check_sources(run_dir, manifest, config):
    for model, export in manifest['model_repository']['exports'].items():
        artifact = run_dir / 'artifacts' / f'{model}.joblib'
        if not artifact.is_file():
            raise ValueError(f'Missing frozen scoring artifact: {model}')
        if file_sha256(artifact) != export['sha256']:
            raise ValueError(f'Frozen export changed since the run was prepared: {model}')
    for name, expected in manifest['evaluator_source_hashes'].items():
        if file_sha256(PROJECT_ROOT / 'cdss_eval' / name) != expected:
            raise ValueError(f'Evaluator source changed: {name}')
    for name, expected in manifest['source_hashes'].items():
        if file_sha256(Path(config['source_dir']) / name) != expected:
            raise ValueError(f'Pinned model source changed: {name}')
    audit = json.loads((run_dir / 'data_audit.json').read_text())
    for split, info in audit['partitions'].items():
        if file_sha256(info['path']) != manifest['data_sha256'][split]:
            raise ValueError(f'Raw {split} source changed')

# Function to load the instructor's scoring script as a module
def _load_official_scorer():
    source = PROJECT_ROOT / 'vendor/course_reference/evaluate_performance.py'
    module_spec = importlib.util.spec_from_file_location('_cdss_reference_verification', source)
    official = importlib.util.module_from_spec(module_spec)
    module_spec.loader.exec_module(official)
    return official

# Function to check the saved metrics of one model and split against the saved predictions
def _check_metrics(data, metrics, model, split, official):
    if not data.y_true.isin([0, 1]).all():
        raise ValueError('Missing/nonbinary evaluation outcomes')
    row = metrics[(metrics.model == model) & (metrics.split == split)]
    if len(row) != 1:
        raise ValueError('Missing or repeated metric row')
    row = row.iloc[0]

    # Recompute the metrics from the predictions
    recomputed = compute_metrics(data.y_true, data.probability, data.threshold.to_numpy(),
                                 row.seconds_per_patient)
    for key in ['tp', 'fn', 'fp', 'tn', 'roc_auc', 'average_precision', 'weighted_score']:
        if not np.isclose(recomputed[key], row[key], atol=1e-10, rtol=1e-10, equal_nan=True):
            raise ValueError(f'Saved metric mismatch: {model}/{split}/{key}')

    # The test score must also agree with the instructor's script
    if split == 'test':
        expected = official.evaluate_model(data.y_true.to_numpy(), data.probability.to_numpy(),
                                           float(data.threshold.iloc[0]), 'Testing',
                                           row.seconds_per_patient)

        # The script prints two decimals, so agree to within half a unit of the last one
        if abs(row.weighted_score - expected['Weighted Score']) > 0.005 + 1e-9:
            raise ValueError(f'Official score parity failure for {model}')

# Function to verify a finished run. Raises an error at the first problem. Otherwise writes
# verification.json and returns its contents.
def verify_run(run_dir):
    run_dir = Path(run_dir)
    manifest = json.loads((run_dir / 'manifest.json').read_text())
    config = json.loads((run_dir / 'config.json').read_text())
    status = json.loads((run_dir / 'status.json').read_text())
    if not status['complete']:
        raise ValueError('Model run is not complete')
    _check_sources(run_dir, manifest, config)
    official = _load_official_scorer()
    metrics = pd.read_csv(run_dir / 'metrics.csv')
    exported = manifest['model_repository']['exports']
    checks = []
    for model in config['models']:
        for split, source_split in [('cv', 'train'), ('test', 'test'), ('validate', 'validate')]:
            if source_split not in manifest['record_ids']:
                continue

            # Only a model with a frozen export has test and validation predictions
            if split != 'cv' and model not in exported:
                continue
            path = run_dir / 'predictions' / f'{model}_{split}.csv'
            if not path.is_file():
                raise ValueError(f'Missing prediction file: {path}')
            data = pd.read_csv(path)

            # Same records in the same order as the source data, with valid probabilities
            if data.record_id.tolist() != manifest['record_ids'][source_split]:
                raise ValueError(f'Record order differs from source: {path}')
            if data.record_id.duplicated().any() or not data.probability.between(0, 1).all():
                raise ValueError(f'Invalid record IDs/probabilities: {path}')

            # The saved flags must follow from the saved probabilities and thresholds
            expected_flags = (data.probability >= data.threshold).astype(int).to_numpy()
            if not np.array_equal(data.prediction.to_numpy(), expected_flags):
                raise ValueError(f'Class labels differ from frozen thresholds: {path}')
            if split == 'validate':
                # The validation set has no outcomes, so it must not have been scored
                if data.y_true.notna().any() or data.error_type.notna().any():
                    raise ValueError('Unlabelled validation was assigned outcomes/error labels')
            else:
                _check_metrics(data, metrics, model, split, official)
            checks.append({'model': model, 'split': split, 'records': len(data), 'passed': True})
    result = {
        'passed': True,
        'checks': checks,
        'official_test_score_parity': True,
        'source_and_export_hashes': True,
        'unlabelled_validation_not_scored': True
    }
    write_json(run_dir / 'verification.json', result)
    return result
