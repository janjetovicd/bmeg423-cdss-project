#!/usr/bin/env python
# Speed test of the saved models: one model at a time, each in a fresh process, timing the
# first scoring of the whole test set. Nothing is refitted, no threshold changes and the saved
# predictions stay as they are. Only the test speed and the score that depends on it are
# updated. The timings measured during the run itself are kept for comparison.
import numpy as np, pandas as pd, argparse, hashlib, importlib.metadata, json, os, platform
import subprocess, sys
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo
from .data import DatasetSpec, PROJECT_ROOT, file_sha256, load_dataset
from .metrics import compute_metrics
from .runner import collect_metrics, timed_predict, worker_environment, write_json

TIMING_PROTOCOL = 'isolated first call after artifact loading'

# Function to read the settings and the manifest of a finished run
def _read_run(run_dir):
    status_path = run_dir / 'status.json'
    if not status_path.is_file() or not json.loads(status_path.read_text()).get('complete'):
        raise ValueError('Isolated benchmarking requires a completed model run; no active '
                         'workers may remain.')
    config = json.loads((run_dir / 'config.json').read_text())
    manifest = json.loads((run_dir / 'manifest.json').read_text())
    return config, manifest

# Function to find the test CSV of a run
def _test_source(config):
    paths = sorted(Path(config['data_dir']).glob('test*.csv'))
    if len(paths) != 1:
        raise ValueError(f'Expected one frozen test CSV, found {len(paths)}.')
    return paths[0]

# Function to read the dataset description named in the run settings (or the course default)
def _load_spec(config):
    spec_path = config.get('dataset_spec')
    if spec_path:
        return DatasetSpec.from_json(spec_path)
    return DatasetSpec()

# Function to describe exactly what a benchmark measures: the model file, the data, the code
# and the software versions. A saved benchmark is only reused when all of these still match.
# Returns a fingerprint of the description, and the description itself.
def _identity(run_dir, model_name):
    config, manifest = _read_run(run_dir)
    if model_name not in config['models']:
        raise ValueError(f'Model {model_name!r} was not requested by this run.')

    # The model code and the evaluation code must be the ones the run was made with
    source_hashes = {}
    for name, expected in manifest['source_hashes'].items():
        actual = file_sha256(Path(config['source_dir']) / name)
        if actual != expected:
            raise ValueError(f'Frozen model source changed before benchmarking: {name}')
        source_hashes[name] = actual
    engine_hashes = {}
    for name, expected in manifest['evaluator_source_hashes'].items():
        actual = file_sha256(PROJECT_ROOT / 'cdss_eval' / name)
        if actual != expected:
            raise ValueError(f'Frozen evaluator source changed before benchmarking: {name}')
        engine_hashes[name] = actual

    # So must the test data and the OpenMP library
    test_hash = file_sha256(_test_source(config))
    if test_hash != manifest['data_sha256']['test']:
        raise ValueError('Raw test input changed since the run was prepared.')
    spec = _load_spec(config)
    native_library = PROJECT_ROOT / '.native/lib/libomp.dylib'
    native_hash = file_sha256(native_library) if native_library.is_file() else None
    if 'native_openmp_sha256' in manifest and native_hash != manifest['native_openmp_sha256']:
        raise ValueError('Native OpenMP runtime changed since the run was prepared.')
    versions = {}
    for package in manifest.get('versions', {}):
        try:
            versions[package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            versions[package] = None

    # The number of parallel jobs and the bootstrap count are left out on purpose: they are
    # no reason to time a model again.
    identity = {
        'run_fingerprint': manifest['run_fingerprint'],
        'model': model_name,
        'artifact_sha256': file_sha256(run_dir / 'artifacts' / f'{model_name}.joblib'),
        'prediction_sha256': file_sha256(run_dir / 'predictions' / f'{model_name}_test.csv'),
        'raw_test_sha256': test_hash,
        'dataset_spec': spec.to_dict(),
        'model_source_sha256': source_hashes,
        'evaluator_source_sha256': engine_hashes,
        'benchmark_source_sha256': file_sha256(__file__),
        'native_openmp_sha256': native_hash,
        'versions': versions,
        'device': 'cpu',
        'threads_per_worker': 4,
        'timing_protocol': TIMING_PROTOCOL
    }
    digest = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()
    return digest, identity

# Function to get back the metric rows as the model worker first wrote them. After an earlier
# benchmark the test row already holds the isolated timing, and its original_worker_* fields
# hold the worker's own measurement.
def _original_worker_rows(rows):
    originals = []
    for row in rows:
        row = dict(row)
        if 'original_worker_seconds_per_patient' in row:
            row['seconds_per_patient'] = row.pop('original_worker_seconds_per_patient')
            row['weighted_score'] = row.pop('original_worker_weighted_score')
            row.pop('timing_protocol', None)
        originals.append(row)
    return originals

# Function to put the benchmarked speed into the model's test metrics and recompute the
# score that depends on it. The worker's own numbers are backed up first.
def _publish_test_metrics(run_dir, model_name, benchmark):
    metric_path = run_dir / 'metrics' / f'{model_name}.json'
    backup = run_dir / 'isolated_benchmarks' / 'original_worker_metrics' / f'{model_name}.json'
    rows = json.loads(metric_path.read_text())
    if not backup.exists():
        write_json(backup, _original_worker_rows(rows))
    original_rows = json.loads(backup.read_text())
    originals = [row for row in original_rows if row.get('split') == 'test']
    tests = [row for row in rows if row.get('split') == 'test']
    if len(originals) != 1 or len(tests) != 1:
        raise ValueError(f'Expected exactly one test metric row for {model_name}.')

    # Recompute the score from the saved predictions with the benchmarked speed
    frozen = pd.read_csv(run_dir / 'predictions' / f'{model_name}_test.csv')
    updated = compute_metrics(
        frozen.y_true.to_numpy(), frozen.probability.to_numpy(),
        frozen.threshold.to_numpy(), benchmark['seconds_per_patient'],
        include_calibration=False
    )
    tests[0].update(
        seconds_per_patient=updated['seconds_per_patient'],
        weighted_score=updated['weighted_score'],
        timing_protocol=TIMING_PROTOCOL,
        original_worker_seconds_per_patient=originals[0]['seconds_per_patient'],
        original_worker_weighted_score=originals[0]['weighted_score']
    )
    write_json(metric_path, rows)

# Function that times one model in its own process. Loading the model file is not timed.
def run_benchmark_worker(run_dir, model_name):
    # Import the loader only here, in the child process. The parent process never opens a
    # saved model, so it never loads LightGBM's or TabPFN's OpenMP library.
    from .scoring import load_scoring_artifact

    run_dir = Path(run_dir).resolve()
    fingerprint, identity = _identity(run_dir, model_name)
    config, manifest = _read_run(run_dir)
    spec = _load_spec(config)
    raw = load_dataset(_test_source(config), spec, split='test')

    # The saved predictions must belong to exactly these test rows
    frozen = pd.read_csv(run_dir / 'predictions' / f'{model_name}_test.csv')
    if (frozen.record_id.tolist() != raw.attrs['record_ids']
            or frozen.record_id.tolist() != manifest['record_ids']['test']
            or not np.array_equal(frozen.y_true.to_numpy(), raw[spec.target].to_numpy())):
        raise ValueError('Frozen test prediction rows or outcomes differ from the canonical '
                         'input.')
    predictor = load_scoring_artifact(
        run_dir / 'artifacts' / f'{model_name}.joblib', Path(config['source_dir'])
    )
    try:
        if not np.allclose(frozen.threshold, predictor.threshold, atol=1e-12, rtol=0):
            raise ValueError('Frozen artifact threshold differs from the saved test operating '
                             'point.')

        # Score the whole test set exactly once. The clock covers the same steps as the
        # course's timing (see runner.timed_predict).
        probability, labels, seconds = timed_predict(predictor, raw, predictor.threshold,
                                                     spec.target)

        # The reloaded model must reproduce the saved predictions
        delta = float(np.max(np.abs(probability - frozen.probability.to_numpy())))
        class_agreement = np.array_equal(labels, frozen.prediction.to_numpy(dtype=bool))
        if delta > 1e-6 or not class_agreement:
            raise ValueError(
                f'Reloaded predictions differ from frozen results: max delta={delta:.3g}, '
                f'class agreement={class_agreement}. Metrics were not changed.'
            )
    finally:
        predictor.close()

    # Save the result
    worker_timing_path = run_dir / 'timings' / f'{model_name}.json'
    if worker_timing_path.exists():
        original_worker_timings = json.loads(worker_timing_path.read_text())
    else:
        original_worker_timings = None
    result = {
        'complete': True,
        'fingerprint': fingerprint,
        'identity': identity,
        'model': model_name,
        'timing_protocol': TIMING_PROTOCOL,
        'created_at': datetime.now(ZoneInfo('America/Vancouver')).isoformat(),
        'seconds_per_patient': seconds,
        'cohort_records': len(raw),
        'batch_seconds_from_rounded_per_patient': seconds * len(raw),
        'inference_calls': 1,
        'artifact_loading_inside_clock': False,
        'max_probability_absolute_difference': delta,
        'class_agreement': bool(class_agreement),
        'device': 'cpu',
        'threads_per_worker': 4,
        'python': sys.version,
        'platform': platform.platform(),
        'worker_pid': os.getpid(),
        'original_worker_timings': original_worker_timings,
        'predictions_retained': 'original frozen prediction CSV; reload predictions are '
                                'verification only'
    }
    write_json(run_dir / 'isolated_benchmarks' / f'{model_name}.json', result)

# Function to tell whether a saved benchmark result can be reused
def _benchmark_is_current(result, fingerprint):
    if not result:
        return False
    return (result.get('complete') and result.get('fingerprint') == fingerprint
            and result.get('class_agreement') and result.get('inference_calls') == 1
            and result.get('max_probability_absolute_difference', np.inf) <= 1e-6)

# Function to benchmark every model of a run, one after the other. A model that was already
# benchmarked is not timed again unless something about it changed.
def benchmark_run(run_dir):
    run_dir = Path(run_dir).resolve()
    config, _ = _read_run(run_dir)
    for model_name in config['models']:
        # A model without a frozen export has no test evaluation to time
        if not (run_dir / 'artifacts' / f'{model_name}.joblib').is_file():
            continue
        fingerprint, _ = _identity(run_dir, model_name)
        result_path = run_dir / 'isolated_benchmarks' / f'{model_name}.json'
        result = json.loads(result_path.read_text()) if result_path.exists() else None
        if not _benchmark_is_current(result, fingerprint):
            log_path = run_dir / 'isolated_benchmarks' / 'logs' / f'{model_name}.log'
            log_path.parent.mkdir(parents=True, exist_ok=True)
            print(f'Isolated first-call benchmark: {model_name}', flush=True)
            command = [sys.executable, '-m', 'cdss_eval.benchmark', '--run-dir', str(run_dir),
                       '--model', model_name]
            with log_path.open('a', buffering=1) as log:
                subprocess.run(command, cwd=PROJECT_ROOT, env=worker_environment(), stdout=log,
                               stderr=subprocess.STDOUT, check=True)
            result = json.loads(result_path.read_text())
            if not result.get('complete') or result.get('fingerprint') != fingerprint:
                raise ValueError(f'Isolated benchmark identity mismatch for {model_name}.')

        # Update the metrics every time. This also repairs a run that crashed after the
        # benchmark was saved but before the metrics were updated.
        _publish_test_metrics(run_dir, model_name, result)
    collect_metrics(run_dir)

def main(argv=None):
    parser = argparse.ArgumentParser(
        description='Sequential, isolated first-call timing of already frozen scoring '
                    'artifacts.'
    )
    parser.add_argument('--run-dir', type=Path, required=True)
    parser.add_argument('--model', help=argparse.SUPPRESS)
    args = parser.parse_args(argv)
    if args.model:
        run_benchmark_worker(args.run_dir, args.model)
    else:
        benchmark_run(args.run_dir)

if __name__ == '__main__':
    main()
