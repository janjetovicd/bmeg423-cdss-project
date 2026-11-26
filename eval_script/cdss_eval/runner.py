#!/usr/bin/env python
# The evaluation run. The models are trained in the model repository, and only there. This
# file brings in what that repository saved (cross-validation predictions and frozen
# exports), scores the test set with one worker process per exported model, and can resume
# an interrupted run.
# The nested cross-validation functions (create_fold_manifest, cross_validate) are a general
# tool for trying other models. The evaluation run does not use them.
import numpy as np, pandas as pd, gc, hashlib, importlib.metadata, json, os, platform, shutil
import subprocess, sys, time
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold
from .data import (DEFAULT_DATA_DIR, PROJECT_ROOT, DatasetSpec, audit_datasets, file_sha256,
                   grouping_keys, load_dataset)
from .metrics import best_threshold, compute_metrics
from .models import MODEL_NAMES, REQUIRED_FEATURES, THREAD_SETTINGS

# Where the team trains its models, and the files of that repository that are read here
def _default_model_repo(project_root):
    parent = Path(project_root).resolve().parent
    if ((parent / 'models.py').is_file() and
            (parent / 'python_modelBuilding/preprocessor.py').is_file()):
        return parent
    return parent / 'bmeg423-cdss-project'

DEFAULT_MODEL_REPO = _default_model_repo(PROJECT_ROOT)
CV_PREDICTION_FILES = ('cv_results/model_oof.csv', 'cv_results/tabpfn_oof.csv')
CV_PREDICTION_COLUMNS = ['model', 'repeat', 'fold', 'studyid_adm', 'y', 'p', 'threshold',
                         'prediction']
EXPORT_PATTERN = '*_train_only.joblib'

# Function to turn a value into something the json module can write. Undefined numbers
# (NaN, infinity) become null, because NaN is not valid JSON.
def _json_ready(value):
    if isinstance(value, dict):
        return {str(key): _json_ready(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_ready(item) for item in value]
    if isinstance(value, np.ndarray):
        return _json_ready(value.tolist())
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (float, np.floating)):
        return float(value) if np.isfinite(value) else None
    if isinstance(value, Path):
        return str(value)
    return value

# Function to write a JSON file. It is written under a temporary name first and then renamed,
# so a crash can never leave a half-written file behind.
def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(_json_ready(value), indent=2) + '\n')
    temporary.replace(path)

# The settings of one evaluation run
class RunConfig:
    def __init__(self, data_dir=str(DEFAULT_DATA_DIR), model_repo=str(DEFAULT_MODEL_REPO),
                 source_dir=None, output_dir=str(PROJECT_ROOT / 'outputs/course_evaluation'),
                 models=None, seed=423, cv_repeat=0, bootstrap=2000, timing_repeats=5, jobs=2,
                 dataset_spec=None):
        self.data_dir = data_dir
        self.model_repo = model_repo

        # The team's code that the exports are opened with: normally the model repository
        self.source_dir = source_dir or model_repo
        self.output_dir = output_dir

        # None means every model with saved cross-validation predictions. A model named
        # twice would start two workers that write the same files.
        self.models = None if models is None else tuple(dict.fromkeys(models))

        # seed is for the bootstrap in the report. cv_repeat is the saved repeat that the
        # record-by-record analysis uses.
        self.seed = seed
        self.cv_repeat = cv_repeat
        self.bootstrap = bootstrap
        self.timing_repeats = timing_repeats
        self.jobs = jobs
        self.dataset_spec = dataset_spec

    # All settings as a new dictionary
    def to_dict(self):
        return {
            'data_dir': self.data_dir,
            'model_repo': self.model_repo,
            'source_dir': self.source_dir,
            'output_dir': self.output_dir,
            'models': self.models,
            'seed': self.seed,
            'cv_repeat': self.cv_repeat,
            'bootstrap': self.bootstrap,
            'timing_repeats': self.timing_repeats,
            'jobs': self.jobs,
            'dataset_spec': self.dataset_spec
        }

# Function to read the dataset description named in the run settings (or the course default)
def _load_spec(dataset_spec):
    if dataset_spec:
        return DatasetSpec.from_json(dataset_spec)
    return DatasetSpec()

# Function to look up the installed version of each package (None when it is not installed)
def _package_versions(names):
    versions = {}
    for name in names:
        try:
            versions[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            versions[name] = None
    return versions

# Function to build the environment for a worker process: four threads, quiet libraries
def worker_environment():
    env = os.environ.copy()
    for name in THREAD_SETTINGS:
        env[name] = '4'
    env['TOKENIZERS_PARALLELISM'] = 'false'
    env['TABPFN_DISABLE_TELEMETRY'] = '1'
    env['PYTHONUNBUFFERED'] = '1'
    return env

# Function to load the train, test and (optional) validate CSV files of the course data
def load_course_partitions(data_dir, spec=None):
    spec = spec or DatasetSpec()
    frames = {}
    for split in ('train', 'test', 'validate'):
        paths = sorted(Path(data_dir).glob(f'{split}*.csv'))
        if len(paths) != 1:
            # The validation file may be absent; the other two are required
            if split == 'validate' and not paths:
                continue
            raise ValueError(f'Expected exactly one {split}*.csv in {data_dir}; found {len(paths)}')
        frames[split] = load_dataset(paths[0], spec, split=split)
    for split in ('train', 'test'):
        if frames[split][spec.target].isna().any():
            raise ValueError(f'{split} requires known outcomes for every record')
    return frames

# Function to split rows into folds with the same share of deaths in each. Rows of the same
# group (same person, or identical predictors) always stay together.
def _splits(y, groups, n_splits, seed):
    if np.bincount(np.asarray(y, dtype=int), minlength=2).min() < n_splits:
        raise ValueError(f'Each outcome class needs at least {n_splits} records for '
                         'stratified folds')
    placeholder = np.zeros(len(y))
    if len(np.unique(groups)) == len(groups):
        splitter = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
        iterator = splitter.split(placeholder, y)
    else:
        splitter = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
        iterator = splitter.split(placeholder, y, groups)

    # Check every fold before using it
    result = []
    for train, val in iterator:
        if set(groups[train]) & set(groups[val]):
            raise AssertionError('Patient/duplicate groups crossed a fold boundary')
        if len(np.unique(y[train])) < 2 or len(np.unique(y[val])) < 2:
            raise ValueError('A fold lacks an outcome class; reduce folds or review grouping')
        result.append((train, val))
    return result

# Function to create the folds that every model shares. Each outer fold also gets its own
# inner folds. The numbers are row positions in the training table.
def create_fold_manifest(raw, y, *, features, spec=None, outer_folds=5, inner_folds=5, seed=423):
    spec = spec or DatasetSpec()
    if not np.isin(np.asarray(y), [0, 1]).all():
        raise ValueError('Development outcomes must be known binary labels')
    y = np.asarray(y, dtype=int)
    groups = grouping_keys(raw, features, spec)
    folds = []
    outer_splits = _splits(y, groups, outer_folds, seed)
    for outer_index in range(len(outer_splits)):
        train, val = outer_splits[outer_index]

        # Split this outer fold's training rows again, with a different seed for each fold
        inner = []
        inner_splits = _splits(y[train], groups[train], inner_folds, seed + 100 + outer_index)
        for inner_index in range(len(inner_splits)):
            inner_train, inner_val = inner_splits[inner_index]
            inner.append({
                'fold': inner_index,
                'train': train[inner_train].tolist(),
                'validation': train[inner_val].tolist()
            })
        folds.append({
            'fold': outer_index,
            'train': train.tolist(),
            'validation': val.tolist(),
            'inner': inner,
            'training_deaths': int(y[train].sum()),
            'validation_deaths': int(y[val].sum())
        })
    return {
        'seed': seed,
        'outer_folds': outer_folds,
        'inner_folds': inner_folds,
        'grouped': len(np.unique(groups)) != len(raw),
        'folds': folds
    }

# Function to get probabilities from an adapter and check that they are usable
def _checked_probability(adapter, raw):
    probabilities = np.asarray(adapter.predict_proba(raw), dtype=float)
    wrong_shape = probabilities.shape != (len(raw),)
    if wrong_shape or not np.isfinite(probabilities).all() or \
            ((probabilities < 0) | (probabilities > 1)).any():
        raise ValueError('Adapter must return one finite probability in [0,1] per raw record')
    return probabilities

# Function to check a list of row positions from a fold file
def _checked_indices(values, n):
    array = np.asarray(values)
    if array.ndim != 1 or not np.issubdtype(array.dtype, np.integer) or not len(array):
        raise ValueError('Fold indices must be nonempty integer vectors')
    if (array < 0).any() or (array >= n).any() or len(np.unique(array)) != len(array):
        raise ValueError('Fold indices are duplicated or outside the development table')
    return array

# Function to check that folds really split the data: every row is validated exactly once,
# and nothing is in both the training and the validation part of a fold
def _validate_manifest(fold_manifest, n):
    coverage = np.zeros(n, dtype=int)
    for outer in fold_manifest['folds']:
        train = _checked_indices(outer['train'], n)
        val = _checked_indices(outer['validation'], n)
        if set(train) & set(val) or len(train) + len(val) != n:
            raise ValueError('Outer training and validation rows must be disjoint and partition '
                             'development data')
        coverage[val] += 1

        # The inner folds must split exactly this outer fold's training rows
        inner_coverage = np.zeros(n, dtype=int)
        for inner in outer['inner']:
            inner_train = _checked_indices(inner['train'], n)
            inner_val = _checked_indices(inner['validation'], n)
            if set(inner_train) & set(inner_val) or set(inner_train) | set(inner_val) != set(train):
                raise ValueError('Inner train/validation rows must partition only their outer '
                                 'training rows')
            inner_coverage[inner_val] += 1
        if not np.all(inner_coverage[train] == 1) or np.any(inner_coverage[val]):
            raise ValueError('Inner validation folds must cover outer training rows exactly once')
    if not np.all(coverage == 1):
        raise ValueError('Outer validation folds must cover every development row exactly once')

# Function to save arrays to a .npz file under a temporary name first, then rename it
def _atomic_npz(path, **values):
    temporary = Path(path).with_suffix('.npz.tmp')
    with temporary.open('wb') as handle:
        np.savez_compressed(handle, **values)
    temporary.replace(path)

# Function to fingerprint an adapter factory, including the code of the adapter it builds.
# Pickling stores an importable class by its name only, so on its own it would keep matching
# an old checkpoint folder after the adapter's code was edited.
def _factory_identity(adapter_factory):
    import cloudpickle
    import inspect
    digest = hashlib.sha256(cloudpickle.dumps(adapter_factory))
    try:
        digest.update(inspect.getsource(type(adapter_factory())).encode())
    except (OSError, TypeError):
        pass
    return digest.hexdigest()

# Function to make sure a checkpoint folder belongs to exactly this data, these folds, this
# adapter and this version of the evaluation code. Saved results from anything else are refused.
def _check_checkpoint_identity(cache, raw, y, fold_manifest, adapter_factory, checkpoint_identity):
    cache.mkdir(parents=True, exist_ok=True)
    factory_identity = checkpoint_identity or _factory_identity(adapter_factory)
    row_hashes = pd.util.hash_pandas_object(raw, index=True).to_numpy().tobytes()
    raw_hash = hashlib.sha256(row_hashes + str(list(raw.columns)).encode()).hexdigest()
    dependency_versions = _package_versions(['numpy', 'pandas', 'scikit-learn', 'scipy',
                                             'lightgbm', 'torch', 'tabpfn'])
    identity = {
        'raw': raw_hash,
        'labels': y.tolist(),
        'folds': fold_manifest,
        'package_versions': dependency_versions,
        'factory': factory_identity,
        'runner': file_sha256(__file__),
        'metrics': file_sha256(Path(__file__).with_name('metrics.py'))
    }
    cache_identity = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()
    identity_path = cache / 'identity.json'
    if identity_path.exists():
        if json.loads(identity_path.read_text())['fingerprint'] != cache_identity:
            raise ValueError('Checkpoint identity differs from raw data, labels, factory, folds, '
                             'or evaluation code; choose a new cache directory')
    if not identity_path.exists():
        write_json(identity_path, {'fingerprint': cache_identity})

# Function to let go of a fitted adapter so that its memory is freed before the next fit
def _release(adapter):
    if hasattr(adapter, 'close'):
        adapter.close()
    del adapter
    gc.collect()

# Function to get a prediction for every training row of one outer fold, each made by a model
# that did not see that row (the inner folds). Finished inner folds are read back from disk.
def _inner_fold_probabilities(raw, y, entry, adapter_factory, cache, emit):
    outer_number = entry['fold'] + 1
    inner_probabilities = np.full(len(raw), np.nan)
    for inner in entry['inner']:
        inner_number = inner['fold'] + 1
        inner_train = np.asarray(inner['train'])
        inner_val = np.asarray(inner['validation'])
        inner_path = cache / f"outer_{entry['fold']}_inner_{inner['fold']}.npz" if cache else None

        # Use the saved predictions when this inner fold was already done
        if inner_path and inner_path.exists():
            with np.load(inner_path) as saved:
                if not np.array_equal(inner_val, saved['validation']):
                    raise ValueError('Checkpoint inner split mismatch')
                inner_probabilities[inner_val] = saved['probability']
            emit(f'outer {outer_number}, inner {inner_number}: restored')
            continue

        # Otherwise fit on the inner training rows and predict the inner validation rows
        emit(f'outer {outer_number}, inner {inner_number}: fitting {len(inner_train)} raw '
             'training records')
        adapter = adapter_factory().fit(raw.iloc[inner_train], y[inner_train])
        inner_probabilities[inner_val] = _checked_probability(adapter, raw.iloc[inner_val])
        if inner_path:
            _atomic_npz(inner_path, validation=inner_val,
                        probability=inner_probabilities[inner_val])
        _release(adapter)
    return inner_probabilities

# Function to run nested cross-validation for any adapter, course model or not.
# adapter_factory() must return a new, untrained object with fit(raw, y) and
# predict_proba(raw). For each outer fold, the threshold is chosen from the inner-fold
# predictions only, so the fold's own validation rows never influence it.
def cross_validate(raw, y, adapter_factory, fold_manifest, *, checkpoint_dir=None, progress=None,
                   checkpoint_identity=None):
    if not np.isin(np.asarray(y), [0, 1]).all():
        raise ValueError('Development outcomes must be known binary labels')
    y = np.asarray(y, dtype=int)
    if len(raw) != len(y):
        raise ValueError('Raw rows and labels must have the same length')
    _validate_manifest(fold_manifest, len(raw))
    probabilities = np.full(len(y), np.nan)
    thresholds = np.full(len(y), np.nan)
    fold_numbers = np.full(len(y), -1, dtype=int)
    fold_metrics = []

    # Prepare the checkpoint folder, if one is used
    cache = Path(checkpoint_dir) if checkpoint_dir else None
    if cache:
        _check_checkpoint_identity(cache, raw, y, fold_manifest, adapter_factory,
                                   checkpoint_identity)

    def no_progress(message):
        return None

    emit = progress or no_progress
    for entry in fold_manifest['folds']:
        fold = entry['fold']
        train = np.asarray(entry['train'])
        val = np.asarray(entry['validation'])
        complete_path = cache / f'outer_{fold}.npz' if cache else None
        if complete_path and complete_path.exists():
            # This outer fold was finished in an earlier run
            with np.load(complete_path) as saved:
                if not np.array_equal(val, saved['validation']):
                    raise ValueError('Checkpoint fold differs from split manifest')
                fold_probabilities = saved['probability']
                threshold = float(saved['threshold'])
                seconds = float(saved['seconds_per_patient'])
            emit(f'outer {fold + 1}: restored completed checkpoint')
        else:
            # Choose the threshold from the inner-fold predictions of the training rows
            inner_probabilities = _inner_fold_probabilities(raw, y, entry, adapter_factory,
                                                            cache, emit)
            if not np.isfinite(inner_probabilities[train]).all():
                raise AssertionError('Incomplete inner OOF predictions')
            threshold = best_threshold(y[train], inner_probabilities[train])
            emit(f'outer {fold + 1}: threshold={threshold:.2f}; refitting {len(train)} records')

            # Refit on all training rows of the fold, then predict and time its validation rows
            adapter = adapter_factory().fit(raw.iloc[train], y[train])
            start = time.perf_counter()
            fold_probabilities = _checked_probability(adapter, raw.iloc[val])
            _ = fold_probabilities >= threshold
            seconds = round((time.perf_counter() - start) / len(val), 6)
            if complete_path:
                _atomic_npz(complete_path, validation=val, probability=fold_probabilities,
                            threshold=threshold, seconds_per_patient=seconds)
            _release(adapter)

        # Store the fold's results
        if np.isfinite(probabilities[val]).any():
            raise AssertionError('A raw row appeared in multiple outer validation folds')
        probabilities[val] = fold_probabilities
        thresholds[val] = threshold
        fold_numbers[val] = fold
        fold_row = {'fold': fold}
        fold_row.update(compute_metrics(y[val], fold_probabilities, threshold, seconds))
        fold_metrics.append(fold_row)
        emit(f'outer {fold + 1}: complete; {int(y[val].sum())} validation deaths')
    if not np.isfinite(probabilities).all() or (fold_numbers < 0).any():
        raise AssertionError('Incomplete outer OOF predictions')
    return {
        'probabilities': probabilities,
        'thresholds': thresholds,
        'folds': fold_numbers,
        'fold_metrics': pd.DataFrame(fold_metrics)
    }

# Function to predict a whole table and time it the way the course does: the clock covers
# dropping the outcome column, the preprocessing, the prediction and the flagging.
# Returns the probabilities, the flags and the seconds per patient.
def timed_predict(adapter, raw, threshold, target):
    start = time.perf_counter()
    values = raw.drop(columns=target, errors='ignore')
    probability = _checked_probability(adapter, values)
    flag = probability >= threshold
    elapsed = round((time.perf_counter() - start) / len(raw), 6)
    return probability, flag, elapsed

# Function to build the table of predictions that is saved for every record:
# probability, threshold, flag, and whether the record is a TP, FN, FP or TN
def prediction_table(frame, split, y, p, threshold, fold=-1):
    probabilities = np.asarray(p)
    thresholds = np.broadcast_to(threshold, probabilities.shape)
    flag = probabilities >= thresholds
    labels = np.asarray(y, dtype=float)

    # Records without a known outcome keep an empty error type
    errors = np.full(len(labels), '', dtype=object)
    errors[(labels == 1) & flag] = 'TP'
    errors[(labels == 1) & ~flag] = 'FN'
    errors[(labels == 0) & flag] = 'FP'
    errors[(labels == 0) & ~flag] = 'TN'
    return pd.DataFrame({
        'record_id': frame.attrs['record_ids'],
        'split': split,
        'fold': fold,
        'y_true': labels,
        'probability': probabilities,
        'threshold': thresholds,
        'prediction': flag.astype(int),
        'error_type': errors
    })

# Function to read the cross-validation predictions that the model repository saved: one row
# per model, repeat and training record. Returns the table, and each file's fingerprint.
def load_cv_predictions(model_repo):
    tables = []
    hashes = {}
    for name in CV_PREDICTION_FILES:
        path = Path(model_repo) / name
        if not path.is_file():
            continue
        table = pd.read_csv(path)
        missing = [column for column in CV_PREDICTION_COLUMNS if column not in table]
        if missing:
            raise ValueError(f'{path} is missing columns: {missing}')
        speed, protocol = _cv_timing_values(table)
        table = table.assign(inference_speed=speed, timing_protocol=protocol)
        tables.append(table[CV_PREDICTION_COLUMNS + ['inference_speed', 'timing_protocol']])
        hashes[name] = file_sha256(path)
    if not tables:
        raise ValueError(f'No saved cross-validation predictions found in {model_repo}; run the '
                         'notebooks of the model repository first')
    return pd.concat(tables, ignore_index=True), hashes

# Function to list the frozen exports of the model repository with their fingerprints
def _find_exports(model_repo):
    exports = {}
    for path in sorted(Path(model_repo).glob(EXPORT_PATTERN)):
        exports[path.name] = file_sha256(path)
    return exports

# Function to check the exports against the model repository's own record of its last
# training run (cv_results/validation.json), when it has one
def _check_repository_record(model_repo, export_hashes, train_sha256):
    record_path = Path(model_repo) / 'cv_results' / 'validation.json'
    if not record_path.is_file():
        return
    record = json.loads(record_path.read_text())
    if record.get('training_data_sha256', train_sha256) != train_sha256:
        raise ValueError('The model repository was trained on a different training file than '
                         'the one in --data-dir')
    recorded = record.get('artifact_sha256', {})
    for name, sha256 in export_hashes.items():
        if name in recorded and recorded[name] != sha256:
            raise ValueError(f'{name} is not the export that the model repository recorded for '
                             'its last training run; rerun its notebooks')

# Function to ask a frozen export what it says about itself: model name, threshold and
# training data. Opening an export loads its model library, so this is done in a separate
# process.
def _describe_export(path, source_dir):
    command = [sys.executable, '-m', 'cdss_eval.worker', '--describe-export', str(path),
               '--source-dir', str(source_dir)]
    result = subprocess.run(command, capture_output=True, text=True, env=worker_environment())
    if result.returncode:
        raise ValueError(f'Cannot read the export {path}:\n{result.stderr[-2000:]}')
    return json.loads(result.stdout.strip().splitlines()[-1])

# Function to describe every export and keep the ones that can be evaluated. An export must
# say that it was fitted on exactly the training file, so that no test record was seen.
# Returns {model name: details}, and the names of the export files that were left out.
def _usable_exports(config, export_hashes, models, train, spec):
    exports = {}
    ignored = []
    deaths = int(train[spec.target].sum())
    for name, sha256 in export_hashes.items():
        info = _describe_export(Path(config.model_repo) / name, config.source_dir)

        # An export of a model without saved cross-validation predictions is left out
        if info['model'] not in models:
            ignored.append(name)
            continue
        on_training_file = (info['training_only'] is True and
                            info['training_rows'] == len(train) and
                            info['training_deaths'] == deaths)
        if not on_training_file:
            raise ValueError(f'{name} does not declare that it was fitted on exactly the '
                             f'training file ({len(train)} records, {deaths} deaths)')
        if info['model'] in exports:
            raise ValueError(f"More than one export for the model {info['model']}")
        exports[info['model']] = {
            'file': name,
            'sha256': sha256,
            'threshold': info['threshold'],
            'training_rows': info['training_rows'],
            'training_deaths': info['training_deaths']
        }
    return exports, ignored

# Function to read the git commit of the model repository and whether it has uncommitted
# changes (None when that cannot be found out)
def _git_state(folder):
    commit = subprocess.run(['git', '-C', str(folder), 'rev-parse', 'HEAD'],
                            capture_output=True, text=True)
    status = subprocess.run(['git', '-C', str(folder), 'status', '--porcelain'],
                            capture_output=True, text=True)
    return {
        'commit': commit.stdout.strip() if commit.returncode == 0 else None,
        'uncommitted_changes': bool(status.stdout.strip()) if status.returncode == 0 else None
    }

# Function to fingerprint the team's code that the exports are opened with
def _source_hashes(source_dir):
    source_dir = Path(source_dir)
    paths = sorted(source_dir.glob('*.py')) + sorted(source_dir.glob('python_modelBuilding/*.py'))
    hashes = {}
    for path in paths:
        hashes[str(path.relative_to(source_dir))] = file_sha256(path)
    return hashes

def _cv_timing_values(table):
    """Keep saved held-out timings; explicitly mark legacy files as unmeasured."""
    if 'inference_speed' not in table:
        return np.zeros(len(table)), 'not measured in legacy saved CV'
    speed = pd.to_numeric(table.inference_speed, errors='coerce').to_numpy(float)
    if not np.isfinite(speed).all() or (speed < 0).any():
        raise ValueError('Saved cross-validation inference times must be finite and nonnegative')
    if 'timing_protocol' in table:
        protocol = table.timing_protocol.fillna('saved outer-validation prediction time')
    else:
        protocol = 'saved outer-validation prediction time'
    return speed, protocol


# Function to turn one saved repeat into the evaluator's table after checking its records.
def _cv_prediction_table(saved_cv, model, repeat, train, spec):
    if not spec.id_column or spec.id_column not in train:
        raise ValueError('Saved cross-validation predictions are matched by record id; the '
                         'dataset needs an id column')
    rows = saved_cv[(saved_cv.model == model) & (saved_cv.repeat == repeat)]
    rows = rows.set_index('studyid_adm')
    ids = train[spec.id_column]
    if rows.index.duplicated().any() or len(rows) != len(ids) or set(rows.index) != set(ids):
        raise ValueError(f'Saved cross-validation predictions of {model} (repeat {repeat}) do '
                         'not cover every training record exactly once')

    # Put the rows in the order of the training file and compare the outcomes
    rows = rows.loc[ids.to_numpy()]
    outcomes = train[spec.target].to_numpy(dtype=int)
    if not np.array_equal(rows.y.to_numpy(dtype=int), outcomes):
        raise ValueError(f'Saved cross-validation outcomes of {model} differ from the '
                         'training file')
    flags = (rows.p >= rows.threshold).astype(int).to_numpy()
    if not np.array_equal(flags, rows.prediction.to_numpy(dtype=int)):
        raise ValueError(f'Saved cross-validation flags of {model} do not follow from its '
                         'probabilities and thresholds')
    table = prediction_table(train, 'train', outcomes, rows.p.to_numpy(),
                             rows.threshold.to_numpy(), rows.fold.to_numpy())
    speed, protocol = _cv_timing_values(rows)
    if isinstance(protocol, pd.Series):
        protocol = protocol.to_numpy()
    return table.assign(split='cv', inference_speed=speed, timing_protocol=protocol)

# Function to calculate every saved fold's metrics, preserving its measured inference cost.
def _cv_fold_metrics(saved_cv, model):
    rows = []
    of_model = saved_cv[saved_cv.model == model]
    for (repeat, fold), part in of_model.groupby(['repeat', 'fold'], sort=True):
        row = {'repeat': int(repeat), 'fold': int(fold)}
        speed, protocol = _cv_timing_values(part)
        row.update(compute_metrics(part.y, part.p, part.threshold.to_numpy(), float(speed.mean())))
        row['timing_protocol'] = protocol if isinstance(protocol, str) else '; '.join(protocol.unique())
        rows.append(row)
    return pd.DataFrame(rows)

# Function to calculate the metric row of a model's imported cross-validation predictions
def cv_metric_row(run_dir, model):
    table = pd.read_csv(Path(run_dir) / 'predictions' / f'{model}_cv.csv')
    row = {'model': model, 'split': 'cv'}
    speed, protocol = _cv_timing_values(table)
    row.update(compute_metrics(table.y_true, table.probability, table.threshold.to_numpy(), float(speed.mean())))
    row['timing_protocol'] = protocol if isinstance(protocol, str) else '; '.join(protocol.unique())
    return row

# Function to copy what the model repository provides into the run folder: the saved
# cross-validation predictions of every model, and the frozen export of each exported model
def _import_model_outputs(output, config, models, exports, saved_cv, train, spec):
    prediction_dir = output / 'predictions'
    fold_dir = output / 'fold_metrics'
    prediction_dir.mkdir(exist_ok=True)
    fold_dir.mkdir(exist_ok=True)
    for model in models:
        table = _cv_prediction_table(saved_cv, model, config.cv_repeat, train, spec)
        table.to_csv(prediction_dir / f'{model}_cv.csv', index=False)
        fold_metrics = _cv_fold_metrics(saved_cv, model)
        fold_metrics.assign(model=model).to_csv(fold_dir / f'{model}.csv', index=False)
        if model not in exports:
            # Without an export there is no test evaluation: the metrics are complete now
            write_json(output / 'metrics' / f'{model}.json', [cv_metric_row(output, model)])
            continue

        # Keep an unchanged copy of the export in the run folder
        export = exports[model]
        artifact = output / 'artifacts' / f'{model}.joblib'
        if not artifact.is_file() or file_sha256(artifact) != export['sha256']:
            artifact.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(Path(config.model_repo) / export['file'], artifact)
        write_json(output / 'selected_config' / f'{model}.json', {
            'model': model,
            'threshold': export['threshold'],
            'threshold_source': 'frozen export of the model repository',
            'export_file': export['file'],
            'export_sha256': export['sha256'],
            'training_rows': export['training_rows'],
            'training_deaths': export['training_deaths']
        })

# Function to set up a run folder. The model repository is the only place where models are
# trained: this checks the data, records exactly what goes into the run, and brings in the
# repository's saved cross-validation predictions and frozen exports. Calling it again for
# the same run only checks that nothing changed.
def prepare_run(config):
    spec = _load_spec(config.dataset_spec)
    features = list(REQUIRED_FEATURES)
    frames = load_course_partitions(config.data_dir, spec)
    audit = audit_datasets(frames, features, spec)
    train = frames['train']

    # What the model repository provides
    saved_cv, cv_hashes = load_cv_predictions(config.model_repo)
    export_hashes = _find_exports(config.model_repo)
    _check_repository_record(config.model_repo, export_hashes, train.attrs['source_sha256'])
    saved_models = set(saved_cv.model)
    models = [name for name in MODEL_NAMES if name in saved_models]
    if config.models is not None:
        absent = [name for name in config.models if name not in models]
        if absent:
            raise ValueError(f'No saved cross-validation predictions for: {absent}')
        models = list(config.models)
    repeats = sorted(int(repeat) for repeat in saved_cv.repeat.unique())
    if config.cv_repeat not in repeats:
        raise ValueError(f'Repeat {config.cv_repeat} is not among the saved repeats {repeats}')

    # Fingerprint everything that can change the results
    source_hashes = _source_hashes(config.source_dir)
    engine_hashes = {}
    for name in ['data.py', 'models.py', 'metrics.py', 'runner.py', 'scoring.py']:
        engine_hashes[name] = file_sha256(Path(__file__).with_name(name))
    native_library = PROJECT_ROOT / '.native/lib/libomp.dylib'
    native_sha256 = file_sha256(native_library) if native_library.exists() else None
    versions = _package_versions(['numpy', 'pandas', 'scikit-learn', 'lightgbm', 'tabpfn',
                                  'torch', 'scipy', 'joblib', 'matplotlib'])
    data_hashes = {}
    for split, frame in frames.items():
        data_hashes[split] = frame.attrs['source_sha256']
    identity = {
        'config': config.to_dict(),
        'models': models,
        'data_sha256': data_hashes,
        'cv_predictions': cv_hashes,
        'exports': export_hashes,
        'model_source': source_hashes,
        'evaluator_source': engine_hashes,
        'package_versions': versions,
        'native_openmp_sha256': native_sha256,
        'dataset_spec': spec.to_dict()
    }

    # The number of parallel jobs and the bootstrap count (used only in the report) do not
    # change the results. Neither does where the folders are: the contents of the data, the
    # model repository's files and the dataset description are fingerprinted above, so a run
    # that was moved or renamed can still be resumed.
    for name in ['jobs', 'bootstrap', 'data_dir', 'model_repo', 'source_dir', 'output_dir',
                 'dataset_spec', 'models']:
        identity['config'].pop(name)
    digest = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()

    output = Path(config.output_dir)
    output.mkdir(parents=True, exist_ok=True)
    if (output / 'manifest.json').exists():
        # An existing run must have been made from the same inputs and settings
        existing = json.loads((output / 'manifest.json').read_text())
        if existing['run_fingerprint'] != digest:
            raise ValueError('Existing run uses different inputs/configuration; select a new '
                             '--output directory')
        exports = existing['model_repository']['exports']
    else:
        # A new run: look inside the exports and write down what the run is made of
        exports, ignored_exports = _usable_exports(config, export_hashes, models, train, spec)
        record_ids = {}
        for split, frame in frames.items():
            record_ids[split] = frame.attrs['record_ids']
        model_repository = _git_state(config.model_repo)
        model_repository['cv_predictions'] = cv_hashes
        model_repository['exports'] = exports
        model_repository['ignored_exports'] = ignored_exports
        write_json(output / 'manifest.json', {
            'created_at': datetime.now(ZoneInfo('America/Vancouver')).isoformat(),
            'run_fingerprint': digest,
            'model_repository': model_repository,
            'cross_validation': {
                'repeats': len(repeats),
                'folds': int(saved_cv.fold.nunique()),
                'analysed_repeat': config.cv_repeat
            },
            'source_hashes': source_hashes,
            'data_sha256': identity['data_sha256'],
            'evaluator_source_hashes': engine_hashes,
            'native_openmp_sha256': native_sha256,
            'record_ids': record_ids,
            'feature_allowlist': features,
            'versions': versions,
            'python': sys.version,
            'platform': platform.platform(),
            'device': 'cpu',
            'threads_per_worker': 4,
            'historical_test_exposure': True,
            'synthetic_course_data': True,
            'cv_interpretation': 'Out-of-fold predictions saved by the model repository; each '
                                 'fold threshold was chosen on its inner folds only',
            'test_interpretation': 'Frozen training-only exports of the model repository, '
                                   'scored on the previously exposed course test set'
        })

    # The settings are saved with the list of models that was actually found
    settings = config.to_dict()
    settings['models'] = models
    write_json(output / 'config.json', settings)
    write_json(output / 'data_audit.json', audit)
    _import_model_outputs(output, config, models, exports, saved_cv, train, spec)
    return output

# Function to stop a worker when the data, the evaluation code or the frozen export changed
# after the run was prepared
def _check_run_unchanged(run_dir, model_name, frames, frozen_manifest):
    for split, frame in frames.items():
        if frame.attrs['source_sha256'] != frozen_manifest['data_sha256'][split]:
            raise ValueError(f'{split} data changed after the run was prepared')
    for name, expected in frozen_manifest['evaluator_source_hashes'].items():
        if file_sha256(Path(__file__).with_name(name)) != expected:
            raise ValueError(f'Evaluator source changed after run preparation: {name}')
    export = frozen_manifest['model_repository']['exports'][model_name]
    if file_sha256(run_dir / 'artifacts' / f'{model_name}.joblib') != export['sha256']:
        raise ValueError(f'The frozen export of {model_name} changed after the run was prepared')

# Function to score and time the test set (and the validation set, which has no outcomes)
# with a frozen export. Returns the metric row of the test set.
def _score_export(run_dir, model_name, config, spec, frames, predictor):
    prediction_dir = run_dir / 'predictions'
    threshold = predictor.threshold
    timings = {}
    test_row = None
    for split in ('test', 'validate'):
        if split not in frames:
            continue
        frame = frames[split]

        # The first call gives the predictions that are saved, and the official timing
        probability, labels, seconds = timed_predict(predictor, frame, threshold, spec.target)
        outcomes = frame[spec.target].to_numpy(dtype=float)
        table = prediction_table(frame, split, outcomes, probability, threshold)
        table.to_csv(prediction_dir / f'{model_name}_{split}.csv', index=False)
        timings[split] = {
            'official_first_seconds_per_patient': seconds,
            'repeat_seconds_per_patient': [seconds]
        }
        if split == 'test':
            test_row = {'model': model_name, 'split': 'test'}
            test_row.update(compute_metrics(frame[spec.target], probability, threshold, seconds))

        # Repeat the same prediction only to measure the timing again
        for repeat in range(max(0, config.timing_repeats - 1)):
            again, again_labels, elapsed = timed_predict(predictor, frame, threshold, spec.target)
            if not np.allclose(probability, again, atol=1e-6, rtol=1e-6):
                raise ValueError('Frozen batch probabilities changed between timing repeats')
            timings[split]['repeat_seconds_per_patient'].append(elapsed)
        repeats = timings[split]['repeat_seconds_per_patient']
        timings[split]['median_seconds_per_patient'] = float(np.median(repeats))
    write_json(run_dir / 'timings' / f'{model_name}.json', timings)
    return test_row

# Function that evaluates one exported model in its own process: it opens the frozen export
# and scores the test set at the export's own threshold. Nothing is trained here.
def run_model_worker(run_dir, model_name):
    from .scoring import load_scoring_artifact
    run_dir = Path(run_dir)
    config = RunConfig(**json.loads((run_dir / 'config.json').read_text()))
    spec = _load_spec(config.dataset_spec)
    frames = load_course_partitions(config.data_dir, spec)
    frozen_manifest = json.loads((run_dir / 'manifest.json').read_text())
    _check_run_unchanged(run_dir, model_name, frames, frozen_manifest)

    def progress(message):
        print(f'[{model_name}] {message}', flush=True)

    progress('opening the frozen export of the model repository')
    predictor = load_scoring_artifact(run_dir / 'artifacts' / f'{model_name}.joblib',
                                      Path(config.source_dir))
    progress(f'scoring the test set, exported threshold={predictor.threshold:.2f}')
    test_row = _score_export(run_dir, model_name, config, spec, frames, predictor)
    predictor.close()
    rows = [cv_metric_row(run_dir, model_name), test_row]
    write_json(run_dir / 'metrics' / f'{model_name}.json', rows)
    progress('COMPLETE')

# Function to gather every model's metric rows into metrics.csv
def collect_metrics(run_dir):
    rows = []
    for path in sorted((Path(run_dir) / 'metrics').glob('*.json')):
        rows.extend(json.loads(path.read_text()))
    frame = pd.DataFrame(rows)
    if len(frame):
        frame.to_csv(Path(run_dir) / 'metrics.csv', index=False)
    return frame

# Function to tell whether an exported model already has all of its output files
def _model_complete(output, model, splits):
    required = [
        output / 'metrics' / f'{model}.json',
        output / 'artifacts' / f'{model}.joblib',
        output / 'timings' / f'{model}.json',
        output / 'predictions' / f'{model}_cv.csv',
        output / 'predictions' / f'{model}_test.csv'
    ]
    if 'validate' in splits:
        required.append(output / 'predictions' / f'{model}_validate.csv')
    return all(path.is_file() for path in required)

# Function to run the whole evaluation: prepare the run, then start one worker process per
# exported model (at most config.jobs at a time) to score the test set, then gather the
# results.
def run_evaluation(config, *, resume=True):
    output = prepare_run(config)
    manifest = json.loads((output / 'manifest.json').read_text())
    models = json.loads((output / 'config.json').read_text())['models']
    exported = [model for model in models if model in manifest['model_repository']['exports']]
    splits = manifest['record_ids']

    # Models that are already finished are skipped when resuming
    pending = []
    for model in exported:
        if not (resume and _model_complete(output, model, splits)):
            pending.append(model)
    active = {}
    log_dir = output / 'logs'
    log_dir.mkdir(exist_ok=True)
    failures = {}
    while pending or active:
        # Start workers while there is a free slot
        while pending and len(active) < max(1, config.jobs):
            model = pending.pop(0)
            handle = (log_dir / f'{model}.log').open('a', buffering=1)
            command = [sys.executable, '-m', 'cdss_eval.worker', '--run-dir', str(output),
                       '--model', model]
            process = subprocess.Popen(command, stdout=handle, stderr=subprocess.STDOUT,
                                       env=worker_environment())
            active[model] = (process, handle)
            print(f"Started {model}; log: {log_dir / (model + '.log')}", flush=True)

        # Check which workers have finished
        for model in list(active):
            process, handle = active[model]
            status = process.poll()
            if status is not None:
                handle.close()
                del active[model]
                if status:
                    failures[model] = status
                outcome = 'complete' if status == 0 else 'FAILED (' + str(status) + ')'
                print(f'{model}: {outcome}', flush=True)
                collect_metrics(output)
        if active:
            time.sleep(1)

    # The run is complete when every model has its cross-validation row and every exported
    # model also has its test row
    frame = collect_metrics(output)
    write_json(output / 'status.json', {
        'complete': not failures and len(frame) == len(models) + len(exported),
        'failures': failures,
        'requested_models': models,
        'exported_models': exported
    })
    if failures:
        raise RuntimeError(f'Model workers failed: {failures}. Inspect logs and resume the '
                           'same run.')
    return output
