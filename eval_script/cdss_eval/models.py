#!/usr/bin/env python
# Wrappers ("adapters") around the team's models, so that the evaluator can train and score
# every model the same way, starting from the raw admission records.
# On a Mac, TabPFN and LightGBM crash when they share a Python process. This file therefore
# imports neither library until a model is actually fitted.
import numpy as np, pandas as pd, hashlib, importlib, importlib.util, os, sys
from pathlib import Path

NUMERIC_FEATURES = (
    'agecalc_adm', 'height_cm_adm', 'weight_kg_adm', 'muac_mm_adm',
    'hr_bpm_adm', 'rr_brpm_app_adm', 'sysbp_mmhg_adm', 'diasbp_mmhg_adm',
    'temp_c_adm', 'spo2site1_pc_oxi_adm', 'spo2site2_pc_oxi_adm',
    'momagefirstpreg_adm', 'householdsize_adm', 'alivechildren_adm',
    'deadchildren_adm', 'hematocrit_gpdl_adm', 'lactate_mmolpl_adm',
    'glucose_mmolpl_adm'
)
CAT_FEATURES = (
    'sex_adm', 'spo2onoxy_adm', 'respdistress_adm', 'caprefill_adm',
    'bcseye_adm', 'bcsmotor_adm', 'bcsverbal_adm', 'bcgscar_adm',
    'vaccmeasles_adm', 'vaccpneumoc_adm', 'vaccdpt_adm', 'priorweekabx_adm',
    'priorweekantimal_adm', 'symptoms_adm_rash', 'symptoms_adm_cough',
    'symptoms_adm_cough_chronic', 'symptoms_adm_diarrhea',
    'symptoms_adm_diarrhea_chronic', 'symptoms_adm_fever',
    'symptoms_adm_fever_chronic', 'symptoms_adm_vomiting', 'symptoms_adm_sleepy',
    'symptoms_adm_edemafeet', 'symptoms_adm_urinecolor', 'symptoms_adm_oliguria',
    'symptoms_adm_bloodstool', 'symptoms_adm_seizures', 'symptoms_adm_jaundice',
    'comorbidity_adm_airway', 'comorbidity_adm_cardiac',
    'comorbidity_adm_sicklecell', 'comorbidity_adm_tuberculosis',
    'comorbidity_adm_disability', 'priorhosp_adm', 'prioryearwheeze_adm',
    'prioryearcough_adm', 'diarrheaoften_adm', 'tbcontact_adm',
    'feedingstatus_adm', 'birthdetail_adm_premature', 'travelmethod_adm',
    'traveldist_adm', 'badhealthduration_adm', 'waterpure_adm', 'cookloc_adm',
    'lightfuel_adm', 'tobacco_adm', 'bednet_adm', 'hctpretransfusion_adm',
    'hivstatus_adm', 'malariastatuspos_adm'
)

# The 69 raw columns a course model needs. Ids, outcomes and other columns are never used.
REQUIRED_FEATURES = NUMERIC_FEATURES + CAT_FEATURES
MODEL_NAMES = ('lr', 'lgbm', 'tabpfn_1', 'tabpfn_2')

# Measurements that cannot be zero or negative in a living child. The course preprocessing
# (ZERO_MEANS_MISSING in adjustments.py) treats such values as missing.
NONPOSITIVE_MISSING = (
    'glucose_mmolpl_adm', 'alivechildren_adm', 'sysbp_mmhg_adm',
    'diasbp_mmhg_adm', 'hr_bpm_adm'
)

# Environment variables that limit how many processor threads the numerical libraries use
THREAD_SETTINGS = ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS',
                   'VECLIB_MAXIMUM_THREADS')

# Keeps the OpenMP library loaded once it has been loaded
_LOCAL_OPENMP_HANDLE = None

# Function to load the project's own OpenMP library, which LightGBM needs on a Mac.
# Returns True when the library is loaded. TabPFN workers must not call this: PyTorch
# brings its own copy, and two copies in one process crash.
def bootstrap_native_runtime():
    global _LOCAL_OPENMP_HANDLE
    if sys.platform != 'darwin':
        return False
    if _LOCAL_OPENMP_HANDLE is not None:
        return True
    library = Path(__file__).resolve().parents[1] / '.native' / 'lib' / 'libomp.dylib'
    if not library.is_file():
        return False
    import ctypes

    # Keeping the handle keeps the library available for the later import of LightGBM
    _LOCAL_OPENMP_HANDLE = ctypes.CDLL(str(library), mode=ctypes.RTLD_GLOBAL)
    return True

# Function to import the team's Preprocessor class from the pinned copy of their code
def _source_preprocessor(source_dir):
    source_dir = source_dir.resolve()
    expected = source_dir / 'python_modelBuilding' / 'preprocessor.py'
    if not expected.is_file():
        raise FileNotFoundError(f'Course preprocessing source is missing: {expected}')
    source_path = str(source_dir)
    if source_path not in sys.path:
        sys.path.insert(0, source_path)

    # Make sure the module that gets imported really is the pinned one
    module_name = 'python_modelBuilding.preprocessor'
    existing = sys.modules.get(module_name)
    if existing is not None and Path(existing.__file__).resolve() != expected:
        raise RuntimeError(
            'A different course preprocessor is already imported. '
            'Run this model source in a fresh worker process.'
        )
    module = importlib.import_module(module_name)
    if Path(module.__file__).resolve() != expected:
        raise RuntimeError(f'Imported preprocessing outside the pinned source: {module.__file__}')
    if tuple(module.CAT_FEATS) != CAT_FEATURES:
        raise ValueError('Pinned course categorical schema differs from the evaluator schema.')
    return module.Preprocessor

# Function to import the team's models.py (make_lr, make_lgbm). It is loaded under its own
# name so that it cannot be confused with this file, which is also called models.py.
def _source_factories(source_dir):
    bootstrap_native_runtime()
    filename = source_dir.resolve() / 'models.py'
    if not filename.is_file():
        raise FileNotFoundError(f'Course model factories are missing: {filename}')
    suffix = hashlib.sha256(str(filename).encode()).hexdigest()[:12]
    name = f'_cdss_course_models_{suffix}'
    if name not in sys.modules:
        spec = importlib.util.spec_from_file_location(name, filename)
        if spec is None or spec.loader is None:
            raise ImportError(f'Cannot load course model factories: {filename}')
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        try:
            spec.loader.exec_module(module)
        except BaseException:
            sys.modules.pop(name, None)
            raise
    return sys.modules[name]

# One of the team's models together with its preprocessing. fit() trains a fresh
# preprocessor and classifier on raw training rows; predict_proba() gives the probability
# of death for raw rows. Ids, outcomes and extra columns are always left out.
# The threshold is chosen by the evaluator: set .threshold, or pass it to save().
class CourseModelAdapter:
    required_features = REQUIRED_FEATURES

    def __init__(self, model_name, source_dir, seed=423):
        if model_name not in MODEL_NAMES:
            raise ValueError(f'Unknown model {model_name!r}; choose from {MODEL_NAMES}.')
        self.model_name = model_name
        self.source_dir = Path(source_dir).resolve()
        self.seed = int(seed)
        self.threshold = None
        self.feature_columns = []
        self.preprocessor = None
        self.model = None
        self._context = None
        self._context_labels = None

    # Check the raw table and return a copy with just the required features
    def _raw_features(self, raw, *, training):
        if not isinstance(raw, pd.DataFrame):
            raise TypeError('Course models require a pandas DataFrame of raw admission features.')
        if raw.empty:
            raise ValueError('Cannot fit or predict an empty admission table.')
        duplicates = raw.columns[raw.columns.duplicated()].tolist()
        if duplicates:
            raise ValueError(f'Input has duplicate column names: {duplicates}')
        missing = [c for c in self.required_features if c not in raw.columns]
        if missing:
            raise ValueError(f'Input is missing required course features: {missing}')
        selected = raw.loc[:, list(self.required_features)].copy()

        # Parquet files and pandas' newer column types mark a missing value with pd.NA, which
        # the course preprocessor would read as the text "<NA>". Give it plain values instead.
        for col in CAT_FEATURES:
            values = selected[col].astype(object)
            selected[col] = values.where(values.notna(), np.nan)
        for col in NUMERIC_FEATURES:
            dtype = selected[col].dtype
            is_extension = pd.api.types.is_extension_array_dtype(dtype)
            if is_extension and pd.api.types.is_numeric_dtype(dtype):
                selected[col] = selected[col].astype(float)

        # Look at each numeric feature the way the course cleaning will see it
        entirely_missing = []
        for col in NUMERIC_FEATURES:
            numeric = pd.to_numeric(selected[col].replace('NA', np.nan), errors='coerce')
            numeric = numeric.mask(numeric == -2147483648)
            if np.isinf(numeric.to_numpy(dtype=float, na_value=np.nan)).any():
                raise ValueError(f'Numeric feature {col!r} contains infinite values; '
                                 'correct its units/data.')
            if col in NONPOSITIVE_MISSING:
                numeric = numeric.mask(numeric <= 0)
            if training and numeric.isna().all():
                entirely_missing.append(col)
        if entirely_missing:
            raise ValueError(
                'Training numeric features are entirely missing after course cleaning: '
                f'{entirely_missing}. Supply observed training measurements or define a '
                'separately validated model/schema; this fold cannot fit the course imputer.'
            )
        return selected

    # Build the classifier (not yet trained) for this adapter's model name
    def _new_model(self):
        if self.model_name.startswith('tabpfn_'):
            # Do not import the team's models.py here: it imports LightGBM
            import torch
            from tabpfn import TabPFNClassifier
            from tabpfn.constants import ModelVersion

            torch.set_num_threads(4)
            torch.manual_seed(self.seed)
            estimators = int(self.model_name.rsplit('_', 1)[1])
            return TabPFNClassifier.create_default_for_version(
                ModelVersion.V2, device='cpu', n_estimators=estimators,
                random_state=self.seed, ignore_pretraining_limits=True
            )
        factories = _source_factories(self.source_dir)
        if self.model_name == 'lr':
            return factories.make_lr()
        return factories.make_lgbm(random_state=self.seed, n_jobs=4)

    # Train the preprocessing and the classifier on raw training rows
    def fit(self, raw, y):
        selected = self._raw_features(raw, training=True)
        labels = np.asarray(y)
        if labels.ndim != 1 or len(labels) != len(selected):
            raise ValueError('Training labels must be a one-dimensional array matching the '
                             'raw rows.')
        if not np.isin(labels, [0, 1]).all() or len(np.unique(labels)) != 2:
            raise ValueError('Training labels must contain both binary mortality outcomes, '
                             '0 and 1.')
        labels = labels.astype(int)
        self.close()

        # Set the thread limits before the numerical libraries load. The worker owns this process.
        for name in THREAD_SETTINGS:
            os.environ[name] = '4'
        from threadpoolctl import threadpool_limits

        # Fit the team's preprocessing on these rows only, then build the feature table
        preprocessor_type = _source_preprocessor(self.source_dir)
        with threadpool_limits(limits=4):
            preprocessor = preprocessor_type(
                impute=True, add_features=True, add_risk_scores=False
            ).fit(selected)
            features = preprocessor.transform(selected)
        values = features.to_numpy(dtype=float)
        if not np.isfinite(values).all():
            raise ValueError("Course preprocessing left non-finite training features; "
                             "inspect the fold's measurements.")

        # Train the classifier
        model = self._new_model()
        with threadpool_limits(limits=4):
            model.fit(values, labels)
        self.preprocessor = preprocessor
        self.model = model
        self.feature_columns = list(features.columns)
        if self.model_name.startswith('tabpfn_'):
            # TabPFN predicts from the training rows themselves. Keep them exactly as fitted:
            # storing them with less precision changes the probabilities after a reload.
            self._context = values.copy()
            self._context_labels = labels.copy()
        return self

    # Forget the fitted model, which also frees the memory TabPFN holds between folds
    def close(self):
        had_tabpfn = self.model is not None and self.model_name.startswith('tabpfn_')
        self.model = None
        self.preprocessor = None
        self.feature_columns = []
        self._context = None
        self._context_labels = None
        if had_tabpfn:
            import gc

            gc.collect()

    # Probability of death for each raw row
    def predict_proba(self, raw):
        if self.model is None or self.preprocessor is None:
            raise RuntimeError('Fit the adapter before requesting mortality predictions.')
        from threadpoolctl import threadpool_limits

        # Apply the fitted preprocessing, keeping the columns in the fitted order
        selected = self._raw_features(raw, training=False)
        with threadpool_limits(limits=4):
            features = self.preprocessor.transform(selected).loc[:, self.feature_columns]
        values = features.to_numpy(dtype=float)
        if not np.isfinite(values).all():
            raise ValueError('Course preprocessing left non-finite prediction features.')
        with threadpool_limits(limits=4):
            probabilities = np.asarray(self.model.predict_proba(values), dtype=float)

        # Pick the column that belongs to the outcome 1 (died)
        classes = np.asarray(self.model.classes_)
        positive = np.flatnonzero(classes == 1)
        shape_ok = (probabilities.ndim == 2 and probabilities.shape[0] == len(raw) and
                    probabilities.shape[1] == len(classes))
        if not shape_ok or len(positive) != 1:
            raise ValueError('Classifier returned an invalid probability shape or mortality '
                             'class mapping.')
        result = probabilities[:, positive[0]]
        if not np.isfinite(result).all() or ((result < 0) | (result > 1)).any():
            raise ValueError('Classifier returned non-finite probabilities or values outside '
                             '[0, 1].')
        return result

    # Save the fitted model in the same dictionary format the team's notebooks use.
    # A TabPFN file holds the labelled training rows instead of a fitted classifier.
    # A missing threshold is saved as None; it must be set before the file is used for scoring.
    def save(self, path, threshold=None):
        if self.model is None:
            raise RuntimeError('Fit the adapter before saving an artifact.')
        import joblib

        chosen_threshold = self.threshold if threshold is None else float(threshold)
        if chosen_threshold is not None and not 0 < chosen_threshold < 1:
            raise ValueError('The scoring threshold must lie strictly between 0 and 1.')
        saved = {
            'model_name': self.model_name,
            'preprocessor': self.preprocessor,
            'risk_scores': False,
            'thresh': chosen_threshold,
            'feature_columns': self.feature_columns,
            'required_features': list(self.required_features),
            'source_dir': str(self.source_dir),
            'seed': self.seed
        }
        if self.model_name.startswith('tabpfn_'):
            saved.update(
                model_name='tabpfn', model_version='v2',
                settings={
                    'n_estimators': int(self.model_name.rsplit('_', 1)[1]),
                    'random_state': self.seed,
                    'ignore_pretraining_limits': True
                },
                X_context=self._context, y_context=self._context_labels
            )
        else:
            saved['model'] = self.model
        destination = Path(path)
        destination.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(saved, destination)

# Function to create the adapter for one of the model names in MODEL_NAMES
def make_adapter(model_name, source_dir, seed=423):
    return CourseModelAdapter(model_name, source_dir, seed)
