#!/usr/bin/env python
# Loading of the data files, the description of a dataset (which column means what), and
# the checks made on the data before any model is trained.
import numpy as np, pandas as pd, copy, hashlib, json
from pathlib import Path
from .models import NONPOSITIVE_MISSING

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_DATA_DIR = PROJECT_ROOT.parent / 'data/BMEG423_CDSS_Assignment_2026/Data'

# Description of one dataset. Column names in the file are first renamed to the course names
# (column_mapping), then units and categories are converted.
# id_column names the records. group_column, when there is one, names the person, so that
# repeated admissions of the same child can be kept together.
# A course model still needs every original course feature, whatever the mapping says.
class DatasetSpec:
    def __init__(self, name='bmeg423_course', target='inhospital_mortality',
                 id_column='studyid_adm', group_column=None, feature_columns=None,
                 column_mapping=None, unit_multipliers=None, unit_offsets=None,
                 categorical_mappings=None, outcome_mapping=None,
                 endpoint='all-cause in-hospital mortality', prediction_time='admission',
                 provenance='Course data dictionary describes synthetic data; '
                            'per-file lineage unspecified'):
        self.name = name
        self.target = target
        self.id_column = id_column
        self.group_column = group_column
        self.feature_columns = feature_columns

        # Every dataset gets its own dictionaries, never a shared default
        self.column_mapping = {} if column_mapping is None else column_mapping
        self.unit_multipliers = {} if unit_multipliers is None else unit_multipliers
        self.unit_offsets = {} if unit_offsets is None else unit_offsets
        self.categorical_mappings = {} if categorical_mappings is None else categorical_mappings
        if outcome_mapping is None:
            outcome_mapping = {'0': 0, '1': 1, 'No': 0, 'Yes': 1}
        self.outcome_mapping = outcome_mapping

        self.endpoint = endpoint
        self.prediction_time = prediction_time
        self.provenance = provenance

    # Read a description saved as a JSON file
    @classmethod
    def from_json(cls, path):
        return cls(**json.loads(Path(path).read_text()))

    # All settings as a dictionary (a separate copy, safe to change)
    def to_dict(self):
        settings = {
            'name': self.name,
            'target': self.target,
            'id_column': self.id_column,
            'group_column': self.group_column,
            'feature_columns': self.feature_columns,
            'column_mapping': self.column_mapping,
            'unit_multipliers': self.unit_multipliers,
            'unit_offsets': self.unit_offsets,
            'categorical_mappings': self.categorical_mappings,
            'outcome_mapping': self.outcome_mapping,
            'endpoint': self.endpoint,
            'prediction_time': self.prediction_time,
            'provenance': self.provenance
        }
        return copy.deepcopy(settings)

# Function to calculate the SHA-256 fingerprint of a file, reading it one megabyte at a time
def file_sha256(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as handle:
        block = handle.read(1024 * 1024)
        while block != b'':
            digest.update(block)
            block = handle.read(1024 * 1024)
    return digest.hexdigest()

# Function to turn one cell into NaN when it is a code for "missing", and to write yes/no
# answers the same way everywhere (TRUE / FALSE)
def _missing_value(value):
    if pd.isna(value):
        return np.nan
    if isinstance(value, str):
        text = value.strip()
        lowered = text.lower()
        if lowered in ('', 'na', 'nan', 'unknown', 'none') or lowered.startswith('not applicable'):
            return np.nan
        if lowered in ('true', 'yes'):
            return 'TRUE'
        if lowered in ('false', 'no'):
            return 'FALSE'
        return text

    # The course files use this number as their code for a missing measurement
    if value == -2147483648:
        return np.nan
    return value

# Function to clean a table for the data checks only. The models do their own cleaning.
def normalize_missing(frame):
    cleaned = frame.copy()
    for column in cleaned:
        cleaned[column] = cleaned[column].map(_missing_value)

    # The models treat impossible non-positive measurements as missing, so the checks do too
    for column in NONPOSITIVE_MISSING:
        if column in cleaned:
            numeric = pd.to_numeric(cleaned[column], errors='coerce')
            cleaned[column] = cleaned[column].mask(numeric <= 0)
    return cleaned

# Function to write a code or an identifier as text, so that 1, 1.0 and "1 " all match.
# A column of whole-number codes is read as 1.0, 2.0, ... as soon as it has one blank cell.
def _code_text(value):
    is_float = isinstance(value, (float, np.floating))
    if is_float and np.isfinite(value) and float(value).is_integer():
        return str(int(value))
    return str(value).strip()

# Function to replace the values that have an entry in mapping, and keep the others
def _apply_mapping(series, mapping):
    def convert(value):
        if str(value) in mapping:
            return mapping[str(value)]
        return mapping.get(_code_text(value), value)

    return series.map(convert)

# Function to read a table from a CSV, Parquet, Excel or pickle file
def _read_table(path, allow_pickle):
    suffix = path.suffix.lower()
    if suffix == '.csv':
        return pd.read_csv(path)
    if suffix in ('.parquet', '.pq'):
        return pd.read_parquet(path)
    if suffix in ('.xls', '.xlsx'):
        return pd.read_excel(path)
    if suffix in ('.pickle', '.pkl'):
        if not allow_pickle:
            raise ValueError('Pickle loading executes Python objects; set allow_pickle=True '
                             'for a trusted course file')
        return pd.DataFrame(pd.read_pickle(path))
    raise ValueError(f'Unsupported dataset suffix: {suffix}; register another loader through '
                     'your Python adapter')

# Function to convert measurements to the course units (for example years to months)
def _convert_units(frame, spec):
    for column in set(spec.unit_multipliers) | set(spec.unit_offsets):
        if column in frame:
            # Remove the missing codes first. Otherwise the conversion would turn a code into
            # a number that looks like a real measurement.
            numeric = pd.to_numeric(frame[column].map(_missing_value), errors='coerce')
            multiplier = spec.unit_multipliers.get(column, 1)
            offset = spec.unit_offsets.get(column, 0)
            frame[column] = numeric * multiplier + offset

# Function to turn the outcome column into 0 / 1 / NaN and refuse anything else
def _convert_outcome(frame, spec):
    if spec.target not in frame:
        frame[spec.target] = np.nan
        return

    target = frame[spec.target]
    mapped = _apply_mapping(target, spec.outcome_mapping)
    numeric = pd.to_numeric(mapped, errors='coerce')

    # A value that is neither a number nor a known "missing" word cannot be used
    invalid = target.notna() & numeric.isna()
    invalid &= ~target.astype(str).str.lower().isin(['na', 'unknown', 'nan', ''])
    if invalid.any() or not numeric.dropna().isin([0, 1]).all():
        raise ValueError(f'Unmapped/nonbinary outcomes in {spec.target}')
    frame[spec.target] = numeric

# Function to give every record a name, from the id column or else from its row number
def _record_names(frame, spec):
    if spec.id_column and spec.id_column in frame:
        if frame[spec.id_column].isna().any():
            raise ValueError('Record identifier contains missing values; use a unique record ID '
                             'or id_column=None')
        names = frame[spec.id_column].astype(str)
    else:
        row_names = [f'row_{i:06d}' for i in range(len(frame))]
        names = pd.Series(row_names, index=frame.index)
    if names.duplicated().any():
        raise ValueError('Record identifiers must be unique within a partition; specify a '
                         'separate group_column for repeated people')
    return names

# Function to load one data file and bring it to the course column names, units and outcome.
# The record names, the file path and the file fingerprint are kept in frame.attrs.
def load_dataset(path, spec=None, *, split='external', allow_pickle=False):
    spec = spec or DatasetSpec()
    path = Path(path)
    frame = _read_table(path, allow_pickle)

    # Rename the columns to the course names
    frame = frame.rename(columns=spec.column_mapping)
    if frame.columns.duplicated().any():
        raise ValueError('Column mappings produce duplicate canonical columns')

    # Convert units, categories and the outcome
    _convert_units(frame, spec)
    for column, mapping in spec.categorical_mappings.items():
        if column in frame:
            frame[column] = _apply_mapping(frame[column], mapping)
    _convert_outcome(frame, spec)

    # Remember which record is which and where the data came from
    names = _record_names(frame, spec)
    frame.attrs['record_ids'] = (split + ':' + names).tolist()
    frame.attrs['source_path'] = str(path.resolve())
    frame.attrs['source_sha256'] = file_sha256(path)
    return frame

# Function to report whether a dataset has what a model needs: the features, the same
# outcome and the same prediction time. Missing variables are reported, never filled in.
def compatibility_report(frame, required_features, *, spec=None,
                         expected_endpoint='all-cause in-hospital mortality',
                         expected_prediction_time='admission'):
    spec = spec or DatasetSpec()
    required = list(required_features)
    missing = [column for column in required if column not in frame]
    endpoint_match = spec.endpoint.strip().lower() == expected_endpoint.strip().lower()
    time_match = spec.prediction_time.strip().lower() == expected_prediction_time.strip().lower()
    return {
        'compatible': not missing and endpoint_match and time_match,
        'missing_features': missing,
        'available_features': [column for column in required if column in frame],
        'ignored_columns': [column for column in frame if column not in required],
        'endpoint': spec.endpoint,
        'expected_endpoint': expected_endpoint,
        'endpoint_matches': endpoint_match,
        'prediction_time': spec.prediction_time,
        'expected_prediction_time': expected_prediction_time,
        'prediction_time_matches': time_match,
        'provenance': spec.provenance,
        'note': 'Matching column names do not establish matching units, timing, or '
                'patient-level independence.'
    }

# Function to write one cleaned cell as text, so that 37, 37.0 and "37" look the same
def _cell_text(value):
    if pd.isna(value):
        return '<MISSING>'
    try:
        return format(float(value), '.12g')
    except (TypeError, ValueError):
        return str(value)

# Function to give each row a fingerprint of its feature values. Two rows with the same
# fingerprint have identical predictors. The outcome is not part of it.
def predictor_fingerprints(frame, features):
    cleaned = normalize_missing(frame[list(features)])
    strings = cleaned.map(_cell_text)
    return pd.util.hash_pandas_object(strings, index=False).astype(str).to_numpy()

# Function to describe one partition (train, test or validate) for the audit.
# Also returns the fingerprint of every row.
def _audit_partition(split, frame, features, spec):
    check = compatibility_report(frame, features, spec=spec)
    if not check['compatible']:
        raise ValueError(f'{split} incompatible: {check}')
    cleaned = normalize_missing(frame[features])
    fingerprints = predictor_fingerprints(frame, features)
    labels = frame[spec.target]
    known = labels.notna()

    # Identical children must not have different outcomes
    duplicates = pd.Series(fingerprints).duplicated().sum()
    if duplicates:
        groups = pd.DataFrame({'fingerprint': fingerprints, 'target': labels})
        if (groups.groupby('fingerprint').target.nunique() > 1).any():
            raise ValueError(f'Contradictory outcomes for identical predictors in {split}')

    missing_fraction = {}
    for column, fraction in cleaned.isna().mean().items():
        missing_fraction[column] = float(fraction)
    summary = {
        'n': len(frame),
        'known_outcomes': int(known.sum()),
        'deaths': int(labels[known].sum()),
        'prevalence': float(labels[known].mean()) if known.any() else None,
        'path': frame.attrs.get('source_path'),
        'sha256': frame.attrs.get('source_sha256'),
        'exact_predictor_duplicates': int(duplicates),
        'missing_fraction': missing_fraction,
        'compatibility': check
    }
    return summary, fingerprints

# Function to count what two partitions share: record ids, people and identical rows.
# Training and test data must not share people or identical rows.
def _audit_overlap(a, b, frames, spec, fingerprints):
    same = set(fingerprints[a]) & set(fingerprints[b])

    # Record ids used in both partitions
    id_overlap = None
    if spec.id_column and spec.id_column in frames[a] and spec.id_column in frames[b]:
        ids_a = set(frames[a][spec.id_column].map(_code_text))
        ids_b = set(frames[b][spec.id_column].map(_code_text))
        id_overlap = len(ids_a & ids_b)

    # People who appear in both partitions
    group_overlap = None
    if spec.group_column:
        for name in (a, b):
            has_column = spec.group_column in frames[name]
            if not has_column or frames[name][spec.group_column].isna().any():
                raise ValueError('Patient grouping column is absent or incomplete')
        people_a = set(frames[a][spec.group_column].map(_code_text))
        people_b = set(frames[b][spec.group_column].map(_code_text))
        group_overlap = len(people_a & people_b)

    overlap = {
        'partition_a': a,
        'partition_b': b,
        'reused_ids': id_overlap,
        'known_patient_groups': group_overlap,
        'exact_predictor_fingerprints': len(same)
    }
    return overlap, same, group_overlap

# Function to check the data before a run and summarize it: sizes, deaths, missing values,
# duplicated rows, and anything shared between the partitions
def audit_datasets(frames, features, spec):
    features = list(features)
    report = {'dataset': spec.to_dict(), 'partitions': {}, 'overlaps': [], 'warnings': []}

    # These cautions describe the course files only
    if spec.name == DatasetSpec().name:
        labelled = 0
        for frame in frames.values():
            labelled += int(frame[spec.target].notna().sum())
        if labelled != 2686:
            report['warnings'].append('Course dictionary says N=2686; actual labeled files '
                                      f'contain {labelled} rows.')
        report['warnings'].append('The course test set influenced earlier model development.')
        report['warnings'].append('Synthetic data patterns do not establish clinical subgroup '
                                  'effects.')

    # Describe each partition
    fingerprints = {}
    for split, frame in frames.items():
        summary, fingerprints[split] = _audit_partition(split, frame, features, spec)
        report['partitions'][split] = summary

    # Compare every pair of partitions
    names = list(frames)
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            a = names[i]
            b = names[j]
            overlap, same, group_overlap = _audit_overlap(a, b, frames, spec, fingerprints)
            report['overlaps'].append(overlap)
            if group_overlap and {a, b} == {'train', 'test'}:
                raise ValueError('Known patient groups cross the training/test boundary; use a '
                                 'patient-disjoint holdout')
            if same and 'test' in (a, b) and 'train' in (a, b):
                raise ValueError('Exact predictor duplicates cross the training/test boundary; '
                                 'resolve the source partition')
    return report

# Function to label the rows that must stay in the same fold: admissions of the same person
# and rows with identical predictors. Returns one group number per row.
def grouping_keys(frame, features, spec):
    n = len(frame)

    # Every row starts as its own group; parent[i] points towards the group's first row
    parent = list(range(n))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    def union(a, b):
        parent[find(b)] = find(a)

    # Rows are joined when they share a predictor fingerprint, or the same person
    vectors = [predictor_fingerprints(frame, features)]
    if spec.group_column:
        if spec.group_column not in frame or frame[spec.group_column].isna().any():
            raise ValueError('Requested patient grouping column is absent or incomplete')
        vectors.append(frame[spec.group_column].map(_code_text).to_numpy())
    for values in vectors:
        seen = {}
        for i, value in enumerate(values):
            if value in seen:
                union(seen[value], i)
            else:
                seen[value] = i
    return np.asarray([find(i) for i in range(n)])
