#!/usr/bin/env python
# Loading of saved model files, to score new records without fitting anything again.
# A TabPFN file holds the labelled training rows. Load it in its own process, and never
# import LightGBM in that process.
import numpy as np, os
from pathlib import Path
from .models import (THREAD_SETTINGS, _source_preprocessor, bootstrap_native_runtime,
                     make_adapter)

_BUNDLED_SOURCE = Path(__file__).resolve().parents[1] / 'vendor' / 'model_source'
_PARENT_MODEL_REPO = Path(__file__).resolve().parents[2]
_DEFAULT_SOURCE = (
    _PARENT_MODEL_REPO
    if ((_PARENT_MODEL_REPO / 'models.py').is_file() and
        (_PARENT_MODEL_REPO / 'python_modelBuilding/preprocessor.py').is_file())
    else _BUNDLED_SOURCE
)

# A saved model ready for scoring: probabilities of death, and flags at the saved threshold
class FrozenPredictor:
    def __init__(self, adapter, threshold):
        threshold = float(threshold)
        if not np.isfinite(threshold) or not 0 < threshold < 1:
            raise ValueError('Saved scoring threshold must be finite and strictly between '
                             '0 and 1.')
        self._adapter = adapter
        self.threshold = threshold
        self._adapter.threshold = threshold

    @property
    def required_features(self):
        return self._adapter.required_features

    @property
    def feature_columns(self):
        return self._adapter.feature_columns

    # Probability of death for each raw row
    def predict_proba(self, raw):
        return self._adapter.predict_proba(raw)

    # Same interface as the course's get_sepsis_score: the probabilities and the flags
    def get_sepsis_score(self, raw):
        probabilities = self.predict_proba(raw)
        return probabilities, probabilities >= self.threshold

    def close(self):
        self._adapter.close()

# Function to rebuild a TabPFN model from the training rows stored in its file
def _restore_tabpfn(saved, restored_source, seed):
    from threadpoolctl import threadpool_limits

    for name in THREAD_SETTINGS:
        os.environ[name] = '4'

    # Importing the team's models.py here would also import LightGBM
    import torch
    from tabpfn import TabPFNClassifier
    from tabpfn.constants import ModelVersion

    version = saved.get('model_version', 'v2')
    if version != 'v2':
        raise ValueError('Only the supplied open TabPFN-v2 checkpoint is supported, '
                         f'got {version!r}.')
    if 'X_context' not in saved or 'y_context' not in saved:
        raise ValueError('TabPFN artifact requires labelled X_context and y_context arrays.')
    settings = dict(saved.get('settings', {}))
    estimators = int(settings.get('n_estimators', 1))
    adapter = make_adapter(f'tabpfn_{estimators}', restored_source, seed)
    torch.set_num_threads(4)
    torch.manual_seed(seed)

    # Check the stored training rows before using them
    context = np.asarray(saved['X_context'])
    labels = np.asarray(saved['y_context'])
    context_ok = (context.ndim == 2 and labels.ndim == 1 and len(context) == len(labels) and
                  context.shape[1] == len(saved['feature_columns']) and
                  np.isfinite(context).all() and np.isin(labels, [0, 1]).all() and
                  len(np.unique(labels)) == 2)
    if not context_ok:
        raise ValueError('Saved TabPFN context has invalid dimensions, features, values or '
                         'binary labels.')

    # "Fitting" TabPFN only hands it the stored rows, so this gives back the same model
    model = TabPFNClassifier.create_default_for_version(
        ModelVersion.V2, device='cpu', n_estimators=estimators,
        random_state=int(settings.get('random_state', seed)),
        ignore_pretraining_limits=bool(settings.get('ignore_pretraining_limits', True))
    )
    with threadpool_limits(limits=4):
        model.fit(context, labels)
    adapter._context = context
    adapter._context_labels = labels
    return adapter, model

# Function to open a saved model file and return the dictionary inside it.
# The team's code must stay importable: the file stores the Preprocessor by the name of its
# class.
def _read_artifact(path, source_dir):
    import joblib

    # Import the team's preprocessor first. The saved object is found by its module name,
    # python_modelBuilding.preprocessor, when the file is opened.
    _source_preprocessor(source_dir)
    try:
        saved = joblib.load(Path(path))
    except OSError as error:
        # Opening a saved LightGBM model imports LightGBM, which on a Mac needs the OpenMP
        # library. Load that library and try once more, but only for this error. TabPFN
        # files never need LightGBM and must keep PyTorch's own OpenMP copy to themselves.
        if 'libomp' not in str(error).lower() or not bootstrap_native_runtime():
            raise
        saved = joblib.load(Path(path))

    # Check what the file contains
    if not isinstance(saved, dict):
        raise ValueError("Scoring artifacts must contain the evaluator's model dictionary.")
    required_keys = {'model_name', 'preprocessor', 'feature_columns', 'thresh'}
    missing = sorted(required_keys - saved.keys())
    if missing:
        raise ValueError(f'Scoring artifact is missing required fields: {missing}')
    return saved

# Function to report what a frozen export of the model repository says about itself, without
# rebuilding the model: the evaluator's name for the model, the threshold, and the training
# data it was fitted on
def describe_export(path, source_dir=None):
    source = Path(source_dir).resolve() if source_dir is not None else _DEFAULT_SOURCE
    saved = _read_artifact(path, source)
    model_name = saved['model_name']
    if model_name == 'tabpfn':
        # The evaluator names TabPFN by its number of passes: tabpfn_1 or tabpfn_2
        estimators = int(dict(saved.get('settings', {})).get('n_estimators', 1))
        model_name = f'tabpfn_{estimators}'
    return {
        'model': model_name,
        'threshold': saved['thresh'],
        'training_only': saved.get('training_only'),
        'training_rows': saved.get('training_rows'),
        'training_deaths': saved.get('training_deaths')
    }

# Function to load a model file written by the model repository (or by the evaluator).
# Pass source_dir when the team's code is somewhere other than vendor/model_source.
def load_scoring_artifact(path, source_dir=None):
    explicit_source = Path(source_dir).resolve() if source_dir is not None else None
    bootstrap_source = explicit_source or _DEFAULT_SOURCE
    saved = _read_artifact(path, bootstrap_source)
    if saved['thresh'] is None:
        raise ValueError('Artifact has no scoring threshold; save it with the '
                         'development-selected threshold.')
    threshold = float(saved['thresh'])
    if not np.isfinite(threshold) or not 0 < threshold < 1:
        raise ValueError('Saved scoring threshold must be finite and strictly between '
                         '0 and 1.')

    # Decide which copy of the team's code the adapter should point to
    embedded = Path(saved['source_dir']).expanduser() if saved.get('source_dir') else None
    if explicit_source:
        restored_source = explicit_source
    elif _DEFAULT_SOURCE != _BUNDLED_SOURCE:
        restored_source = _DEFAULT_SOURCE
    elif embedded is not None and embedded.is_dir():
        restored_source = embedded.resolve()
    else:
        restored_source = _BUNDLED_SOURCE
    model_name = saved['model_name']
    seed = int(saved.get('seed', 423))

    # Rebuild the classifier
    if model_name == 'tabpfn' or str(model_name).startswith('tabpfn_'):
        adapter, model = _restore_tabpfn(saved, restored_source, seed)
    else:
        if 'model' not in saved:
            raise ValueError('Scoring artifact is missing its fitted classifier.')
        adapter = make_adapter(model_name, restored_source, seed)
        model = saved['model']
        if not callable(getattr(model, 'predict_proba', None)):
            raise ValueError('Saved classifier does not implement predict_proba.')

    # Put the saved pieces into the adapter
    adapter.model = model
    adapter.preprocessor = saved['preprocessor']
    if not callable(getattr(adapter.preprocessor, 'transform', None)):
        raise ValueError('Saved preprocessor does not implement transform.')
    adapter.feature_columns = list(saved['feature_columns'])
    columns_unique = len(set(adapter.feature_columns)) == len(adapter.feature_columns)
    if not adapter.feature_columns or not columns_unique:
        raise ValueError('Saved model feature columns must be nonempty and unique.')
    return FrozenPredictor(adapter, threshold)
