#!/usr/bin/env python
# Description of the data and of the models' mistakes: the tables in statistics/ and the
# figures in figures/. Nothing in this file fits, tunes or recalibrates a model. Comparisons
# on the test set describe what was observed and never feed back into training.
import matplotlib

matplotlib.use('Agg')
# Fixed element ids, so that an unchanged figure is saved as the same SVG file every time
matplotlib.rcParams['svg.hashsalt'] = 'cdss_eval'
import matplotlib.pyplot as plt
import numpy as np, pandas as pd, itertools, json, warnings
from pathlib import Path
from scipy import stats
from sklearn.metrics import precision_recall_curve, roc_curve
from .data import DatasetSpec, load_dataset
from .metrics import compute_metrics
from .models import NONPOSITIVE_MISSING

COLORS = {'TN': '#4c78a8', 'FP': '#e6a03b', 'TP': '#3a9c79', 'FN': '#d55354'}
ERROR_ORDER = ['TN', 'FP', 'TP', 'FN']

# Numeric variables that are summarized and compared, with the labels used in the figures
NUMERIC = {
    'agecalc_adm': 'Age (months)',
    'muac_mm_adm': 'MUAC (mm)',
    'spo2site1_pc_oxi_adm': 'SpO₂ site 1 (%)',
    'spo2site2_pc_oxi_adm': 'SpO₂ site 2 (%)',
    'lactate_mmolpl_adm': 'Lactate (mmol/L)',
    'glucose_mmolpl_adm': 'Glucose (mmol/L)',
    'hr_bpm_adm': 'Heart rate (beats/min)',
    'rr_brpm_app_adm': 'Respiratory rate (breaths/min)',
    'sysbp_mmhg_adm': 'Systolic pressure (mmHg)',
    'diasbp_mmhg_adm': 'Diastolic pressure (mmHg)',
    'temp_c_adm': 'Temperature (°C)',
    'weight_kg_adm': 'Weight (kg)',
    'height_cm_adm': 'Height (cm)',
    'hematocrit_gpdl_adm': 'Hematocrit (%)',
    'bcs_total': 'Blantyre Coma Scale',
    'spo2_site1_minus_site2': 'SpO₂ site 1 minus site 2 (percentage points)',
    'missing_count': 'Missing raw predictors'
}

# Metrics that get a bootstrap confidence interval
CI_METRICS = ['roc_auc', 'pr_auc', 'average_precision', 'f1', 'sensitivity', 'specificity',
              'ppv', 'npv', 'brier', 'net_benefit', 'ece', 'weighted_score']

# The order in which the groups of a variable are listed
GROUP_ORDER = {
    'age': ['<6 months', '6–<12 months', '12–<24 months', '24–<60 months', '≥60 months',
            'Missing'],
    'muac_age_6_to_59_months': ['<115 mm', '115–<125 mm', '≥125 mm', 'Missing',
                                'Outside 6–<60 months', 'Missing age'],
    'spo2_site1': ['<90%', '90–<94%', '≥94%', 'Missing'],
    'spo2_site2_sensitivity': ['<90%', '90–<94%', '≥94%', 'Missing'],
    'lactate': ['<2 mmol/L', '2–4 mmol/L', '>4 mmol/L', 'Missing'],
    'glucose': ['<2.5 mmol/L', '2.5–<3 mmol/L', '≥3 mmol/L', 'Missing'],
    'bcs': ['<5', '5', 'Missing'],
    'missing_predictors': ['0', '1–2', '≥3']
}
GROUP_TITLES = {
    'age': 'Age',
    'sex': 'Recorded sex',
    'muac_age_6_to_59_months': 'MUAC (6–<60 months)',
    'spo2_site1': 'SpO₂ site 1',
    'lactate': 'Lactate',
    'glucose': 'Glucose',
    'bcs': 'BCS',
    'missing_predictors': 'Missing predictors'
}

# Subgroup variables shown in the per-model subgroup figure
PRIMARY_SUBGROUPS = {'age', 'sex', 'muac_age_6_to_59_months', 'spo2_site1', 'lactate',
                     'glucose', 'bcs', 'missing_predictors'}

# Points of the Blantyre Coma Scale for each recorded answer
BCS_POINTS = {
    'bcseye_adm': {'Watches or follows': 1, 'Fails to watch or follow': 0},
    'bcsmotor_adm': {'Localizes painful stimulus': 2,
                     'Withdraws limb from painful stimulus': 1,
                     'No response or inappropriate response': 0},
    'bcsverbal_adm': {'Cries appropriately with pain, or, if verbal, speaks': 2,
                      'Moan or abnormal cry with pain': 1,
                      'No vocal response to pain': 0}
}

# Columns that are not measurements and so never count as "missing predictors"
NOT_PREDICTORS = {'record_id', 'studyid_adm', 'inhospital_mortality', 'bcs_total',
                  'missing_count', 'spo2_site1_minus_site2'}

# Function to list the groups of a variable in their usual order; any other group follows
# in alphabetical order
def _ordered_groups(variable, labels):
    present = list(labels.unique())
    preferred = GROUP_ORDER.get(variable, [])
    ordered = [value for value in preferred if value in present]
    others = [value for value in present if value not in preferred]
    return ordered + sorted(others, key=str)

# Function to calculate the Wilson 95% confidence interval of a proportion.
# With nothing to count (total 0) the interval is undefined.
def wilson_interval(successes, total):
    if not total:
        return np.nan, np.nan
    z = stats.norm.ppf(0.975)
    p = successes / total
    denominator = 1 + z * z / total
    center = (p + z * z / (2 * total)) / denominator
    half = z * np.sqrt(p * (1 - p) / total + z * z / (4 * total**2)) / denominator

    # Rounding error must never push a bound past the estimate itself
    low = min(p, max(0.0, center - half))
    high = max(p, min(1.0, center + half))
    return low, high

# Function to adjust p-values for multiple testing (Benjamini-Hochberg).
# Missing p-values stay missing and do not count as tests.
def _bh_adjust(values):
    p_values = values.to_numpy(dtype=float)
    adjusted = np.full(len(p_values), np.nan)
    indices = np.flatnonzero(np.isfinite(p_values))
    if not len(indices):
        return adjusted

    # Sort the p-values, scale each by (number of tests / rank), and keep them increasing
    order = indices[np.argsort(p_values[indices])]
    ranked = p_values[order] * len(order) / np.arange(1, len(order) + 1)
    adjusted[order] = np.minimum(1, np.minimum.accumulate(ranked[::-1])[::-1])
    return adjusted

# Function to turn one text cell into NaN when it is a code for "missing"
def _missing_text_to_nan(value):
    if isinstance(value, str):
        lowered = value.strip().lower()
        if lowered in {'na', 'nan', 'unknown', ''} or lowered.startswith('not applicable'):
            return np.nan
    return value

# Function to prepare a raw table for description: missing codes become NaN, impossible
# values become NaN, and a few derived columns are added (number of missing predictors,
# coma score, difference between the two SpO2 readings). Nothing is imputed.
def _clean_raw(raw, *, feature_columns=None, exclude_columns=()):
    data = raw.copy()

    # Missing codes, in text columns and as the course's numeric code
    for column in data:
        if data[column].dtype == object or pd.api.types.is_string_dtype(data[column].dtype):
            data[column] = data[column].map(_missing_text_to_nan)
    data = data.replace(-2147483648, np.nan)
    for column in NUMERIC:
        if column in data:
            data[column] = pd.to_numeric(data[column], errors='coerce')

    # Measurements that cannot be zero or negative
    for column in NONPOSITIVE_MISSING:
        if column in data:
            numeric = pd.to_numeric(data[column], errors='coerce')
            data[column] = numeric.where(numeric > 0)

    # Count the missing predictors of each child (ids and the outcome are not predictors)
    excluded = {'studyid_adm', 'inhospital_mortality', 'record_id', *exclude_columns}
    if feature_columns is not None:
        raw_features = [c for c in feature_columns if c in data and c not in excluded]
    else:
        raw_features = [c for c in data if c not in excluded]
    data['missing_count'] = data[raw_features].isna().sum(axis=1)
    data.attrs['audit_features'] = raw_features

    # Blantyre Coma Scale total (missing when any of its three parts is missing)
    if all(column in data for column in BCS_POINTS):
        parts = [data[column].map(points) for column, points in BCS_POINTS.items()]
        data['bcs_total'] = parts[0] + parts[1] + parts[2]
    if {'spo2site1_pc_oxi_adm', 'spo2site2_pc_oxi_adm'}.issubset(data):
        data['spo2_site1_minus_site2'] = (data['spo2site1_pc_oxi_adm'] -
                                          data['spo2site2_pc_oxi_adm'])
    return data

# Function to load and clean the train, test and validate files. The tables are indexed by
# record id, and the outcome column is always called inhospital_mortality.
def _load_raw(data_dir, spec=None):
    spec = spec or DatasetSpec()
    raw = {}
    for split in ('train', 'test', 'validate'):
        paths = sorted(data_dir.glob(f'{split}*.csv'))
        if len(paths) != 1:
            if not paths:
                continue
            raise ValueError(f'Expected one {split} CSV in {data_dir}, found {len(paths)}')
        data = load_dataset(paths[0], spec, split=split)
        data['record_id'] = data.attrs['record_ids']
        if data['record_id'].duplicated().any():
            raise ValueError(f'Duplicate record IDs in {paths[0]}')

        # Take the ids out while cleaning, so they are never counted as a missing predictor
        record_id = data.pop('record_id')
        if spec.target != 'inhospital_mortality':
            data = data.rename(columns={spec.target: 'inhospital_mortality'})
        id_columns = [c for c in [spec.id_column, spec.group_column] if c]
        data = _clean_raw(data, feature_columns=spec.feature_columns, exclude_columns=id_columns)
        data.insert(0, 'record_id', record_id)
        raw[split] = data.set_index('record_id', drop=False)
    return raw

# Function to write one yes/no answer as Yes, No or Missing
def _yes_no_text(value):
    if pd.isna(value):
        return 'Missing'
    text = str(value).strip()
    if text.lower() in {'yes', 'true', '1', '1.0'}:
        return 'Yes'
    if text.lower() in {'no', 'false', '0', '0.0'}:
        return 'No'
    return text

def _binary_label(series):
    return series.map(_yes_no_text)

# Function to sort measurements into bands. A band includes its lower edge but not its
# upper edge. Missing measurements get the label Missing.
def _bands(values, edges, labels):
    return pd.cut(values, edges, labels=labels, right=False).astype(object).fillna('Missing')

# Function to assign every child to the clinical groups chosen before looking at results.
# The groups use the recorded measurements, before any imputation.
def subgroup_labels(raw):
    groups = {}
    if 'agecalc_adm' in raw:
        groups['age'] = _bands(raw['agecalc_adm'], [-np.inf, 6, 12, 24, 60, np.inf],
                               ['<6 months', '6–<12 months', '12–<24 months', '24–<60 months',
                                '≥60 months'])
    if 'sex_adm' in raw:
        groups['sex'] = raw['sex_adm'].fillna('Missing').astype(str)

    # The MUAC cut-offs only apply to children aged 6 to under 60 months
    if 'muac_mm_adm' in raw and 'agecalc_adm' in raw:
        muac = _bands(raw['muac_mm_adm'], [-np.inf, 115, 125, np.inf],
                      ['<115 mm', '115–<125 mm', '≥125 mm'])
        in_age_range = raw['agecalc_adm'].between(6, 60, inclusive='left')
        muac = muac.where(in_age_range, 'Outside 6–<60 months')

        # An unknown age is not the same as an age outside the range
        groups['muac_age_6_to_59_months'] = muac.where(raw['agecalc_adm'].notna(), 'Missing age')
    for column, name in [('spo2site1_pc_oxi_adm', 'spo2_site1'),
                         ('spo2site2_pc_oxi_adm', 'spo2_site2_sensitivity')]:
        if column in raw:
            groups[name] = _bands(raw[column], [-np.inf, 90, 94, np.inf],
                                  ['<90%', '90–<94%', '≥94%'])
    if 'lactate_mmolpl_adm' in raw:
        value = raw['lactate_mmolpl_adm']
        lactate = np.select([value < 2, value.between(2, 4), value > 4],
                            ['<2 mmol/L', '2–4 mmol/L', '>4 mmol/L'], default='Missing')
        groups['lactate'] = pd.Series(lactate, index=raw.index)
    if 'glucose_mmolpl_adm' in raw:
        groups['glucose'] = _bands(raw['glucose_mmolpl_adm'], [-np.inf, 2.5, 3, np.inf],
                                   ['<2.5 mmol/L', '2.5–<3 mmol/L', '≥3 mmol/L'])

    # Coma score, also split by age because the scale is harder to read in young infants
    if 'bcs_total' in raw:
        groups['bcs'] = _bands(raw['bcs_total'], [-np.inf, 5, np.inf], ['<5', '5'])
        if 'agecalc_adm' in raw:
            age_text = np.where(raw.agecalc_adm < 9, '<9 months', '≥9 months')
            age_context = pd.Series(age_text, index=raw.index)
            by_age = age_context + ': BCS ' + groups['bcs']
            groups['bcs_age_sensitivity'] = by_age.where(raw.agecalc_adm.notna(), 'Missing age')
    for column, name in [('caprefill_adm', 'capillary_refill_ge_3s'),
                         ('spo2onoxy_adm', 'oxygen_recorded'),
                         ('hivstatus_adm', 'hiv'), ('malariastatuspos_adm', 'malaria')]:
        if column in raw:
            groups[name] = _binary_label(raw[column])
    if 'symptoms_adm_edemafeet' in raw:
        groups['oedema_recorded'] = _binary_label(raw['symptoms_adm_edemafeet'])
    if 'spo2_site1' in groups and 'oxygen_recorded' in groups:
        groups['spo2_with_oxygen_context'] = (groups['spo2_site1'] + '; oxygen ' +
                                              groups['oxygen_recorded'])

    # Do the two SpO2 readings agree on low oxygen (below 90%)?
    if {'spo2site1_pc_oxi_adm', 'spo2site2_pc_oxi_adm'}.issubset(raw):
        site1 = raw['spo2site1_pc_oxi_adm']
        site2 = raw['spo2site2_pc_oxi_adm']
        agreement = np.select(
            [site1.isna() | site2.isna(), (site1 < 90) & (site2 < 90),
             (site1 < 90) & (site2 >= 90), (site1 >= 90) & (site2 < 90)],
            ['Missing reading', 'Both <90%', 'Only site 1 <90%', 'Only site 2 <90%'],
            default='Both ≥90%'
        )
        groups['spo2_hypoxemia_agreement'] = pd.Series(agreement, index=raw.index)
    if 'traveldist_adm' in raw:
        groups['travel_time'] = raw['traveldist_adm'].fillna('Missing').astype(str)
    groups['missing_predictors'] = _bands(raw['missing_count'], [-np.inf, 1, 3, np.inf],
                                          ['0', '1–2', '≥3'])
    return groups

# Function to save a figure as PNG and SVG and close it
def _save_figure(fig, folder, name):
    fig.savefig(folder / f'{name}.png', dpi=160, bbox_inches='tight', facecolor='white')
    fig.savefig(folder / f'{name}.svg', bbox_inches='tight', facecolor='white',
                metadata={'Date': None})
    plt.close(fig)

# Function to plot the variables with the most missing values, for each data file
def _plot_cohort_missingness(missing, figures):
    pivot = missing.pivot(index='variable', columns='split', values='fraction_missing').fillna(0)
    most_missing = pivot.max(axis=1).sort_values(ascending=False).head(18).index
    pivot = pivot.loc[most_missing]
    fig, ax = plt.subplots(figsize=(10, 7))
    pivot.iloc[::-1].mul(100).plot.barh(
        ax=ax, width=.8, color=['#426b95', '#db9c43', '#6c9f8a'][:len(pivot.columns)]
    )
    ax.set(xlabel='Missing raw measurements (%)', ylabel='',
           title='Missingness after normalizing recorded missing codes')
    ax.grid(axis='x', alpha=.2)
    _save_figure(fig, figures, 'cohort_missingness')

# Function to plot heart rate and respiratory rate against age, for survivors and deaths,
# in the training and the test data
def _plot_cohort_age_vitals(raw, figures):
    vital_columns = ['hr_bpm_adm', 'rr_brpm_app_adm']
    sources = [source for source in ['train', 'test'] if source in raw]

    # Only draw the figure when there is an age and at least one vital sign to show
    drawable = False
    for source in sources:
        has_vital = any(column in raw[source] for column in vital_columns)
        if 'agecalc_adm' in raw[source] and has_vital:
            drawable = True
    if not drawable:
        return
    fig, axes = plt.subplots(2, 2, figsize=(12, 8), sharex=True, sharey='col', squeeze=False)
    ages = [raw[source]['agecalc_adm'].dropna() for source in sources
            if 'agecalc_adm' in raw[source]]
    age_values = pd.concat(ages)
    upper_age = max(60., float(age_values.max())) * 1.04 if len(age_values) else 64.
    outcome_styles = [(0, 'Survived', '#4c78a8', .18, 12), (1, 'Died', '#c95443', .85, 27)]
    for row, source in enumerate(['train', 'test']):
        for column_index, column in enumerate(vital_columns):
            ax = axes[row, column_index]
            needed = {'agecalc_adm', column, 'inhospital_mortality'}
            if source not in raw or not needed.issubset(raw[source]):
                ax.set_visible(False)
                continue
            data = raw[source]
            for outcome, label, color, alpha, size in outcome_styles:
                observed = data.loc[data.inhospital_mortality == outcome,
                                    ['agecalc_adm', column]].dropna()
                ax.scatter(observed.agecalc_adm, observed[column], s=size, alpha=alpha,
                           color=color, edgecolors='none',
                           label=f'{label} (observed n={len(observed)})',
                           zorder=3 if outcome else 2)

            # Shade the ages outside 6 to 60 months and mark the age-group boundaries
            ax.axvspan(0, 6, color='#e5e8eb', alpha=.6, zorder=0)
            ax.axvspan(60, upper_age, color='#e5e8eb', alpha=.6, zorder=0)
            for boundary in [6, 12, 24, 60]:
                ax.axvline(boundary, ls=':', color='#84909a', linewidth=.8, zorder=1)
            vital_name = 'heart rate' if column_index == 0 else 'respiratory rate'
            ax.set(title=f'{source.capitalize()}: {vital_name}',
                   xlabel='Age at admission (months)', ylabel=NUMERIC[column],
                   xlim=(0, upper_age))
            ax.set_xticks([6, 12, 24, 36, 48, 60])
            ax.legend(fontsize=8)
            ax.grid(axis='y', alpha=.12)
    fig.suptitle('Age and observed admission vital signs — no imputation', y=1.01)
    fig.tight_layout()
    _save_figure(fig, figures, 'cohort_age_vitals')

# Function to describe the data files: sizes and deaths, missing values, the numeric
# variables, and the death rate in each clinical group
def _cohort_exploration(raw, statistics, figures):
    overview = []
    numerical = []
    categorical = []
    missingness = []
    for split, data in raw.items():
        no_outcome = pd.Series(np.nan, index=data.index)
        outcomes = pd.to_numeric(data.get('inhospital_mortality', no_outcome), errors='coerce')
        known = outcomes.notna()
        overview.append({
            'split': split,
            'n': len(data),
            'known_outcomes': int(known.sum()),
            'deaths': int(outcomes[known].sum()) if known.any() else np.nan,
            'mortality': outcomes[known].mean(),
            'median_missing_predictors': data['missing_count'].median()
        })

        # Missing values of every predictor
        default_features = [c for c in data if c not in NOT_PREDICTORS]
        for column in data.attrs.get('audit_features', default_features):
            missingness.append({
                'split': split,
                'variable': column,
                'n_missing': int(data[column].isna().sum()),
                'fraction_missing': data[column].isna().mean(),
                'n': len(data)
            })

        # Numeric variables, for everyone and by outcome
        outcome_groups = [('All', pd.Series(True, index=data.index)),
                          ('Survived', outcomes == 0), ('Died', outcomes == 1)]
        for column in [c for c in NUMERIC if c in data]:
            for outcome, mask in outcome_groups:
                values = data.loc[mask, column].dropna()
                numerical.append({
                    'split': split,
                    'outcome': outcome,
                    'variable': column,
                    'n': int(mask.sum()),
                    'observed': len(values),
                    'median': values.median(),
                    'q25': values.quantile(.25),
                    'q75': values.quantile(.75),
                    'min': values.min(),
                    'max': values.max()
                })

        # Death rate in every clinical group
        for variable, labels in subgroup_labels(data).items():
            for group in _ordered_groups(variable, labels):
                mask = labels == group
                observed = outcomes[mask].dropna()
                deaths = int(observed.sum()) if len(observed) else 0
                low, high = wilson_interval(deaths, len(observed))
                categorical.append({
                    'split': split,
                    'variable': variable,
                    'group': group,
                    'n': int(mask.sum()),
                    'known_outcomes': len(observed),
                    'deaths': deaths if len(observed) else np.nan,
                    'mortality': observed.mean(),
                    'mortality_ci_low': low,
                    'mortality_ci_high': high
                })
    pd.DataFrame(overview).to_csv(statistics / 'cohort_overview.csv', index=False)
    pd.DataFrame(numerical).to_csv(statistics / 'numeric_summary.csv', index=False)
    pd.DataFrame(categorical).to_csv(statistics / 'cohort_subgroups.csv', index=False)
    missing = pd.DataFrame(missingness)
    missing.to_csv(statistics / 'missingness.csv', index=False)
    if not missing.empty:
        _plot_cohort_missingness(missing, figures)
    _plot_cohort_age_vitals(raw, figures)

# Function to load every saved prediction file (cross-validation and test) and pair it with
# the raw rows of the same children. The saved files are checked against the source data.
# Returns {(model, split): (predictions, raw rows)}.
def _prediction_tables(run_dir, raw):
    tables = {}
    for path in sorted((run_dir / 'predictions').glob('*.csv')):
        # Only files named <model>_cv.csv or <model>_test.csv are model predictions
        model, _, split = path.stem.rpartition('_')
        if not model or split not in {'cv', 'test'}:
            continue
        predictions = pd.read_csv(path)
        required = {'record_id', 'y_true', 'probability', 'threshold', 'prediction',
                    'error_type'}
        if not required.issubset(predictions):
            raise ValueError(f'Prediction file {path} is missing '
                             f'{sorted(required - set(predictions))}')
        if predictions['record_id'].duplicated().any():
            raise ValueError(f'Duplicate predictions in {path}')
        source = raw['train' if split == 'cv' else 'test']
        predictions = predictions.set_index('record_id', drop=False)
        if not predictions.index.isin(source.index).all():
            raise ValueError(f'Unmatched prediction IDs in {path}')

        # The outcomes in the file must be the ones in the source data
        outcome = pd.to_numeric(predictions['y_true'], errors='coerce')
        if not outcome.isin([0, 1]).all():
            raise ValueError(f'Missing or nonbinary outcomes in {path}')
        source_outcome = pd.to_numeric(source.loc[predictions.index, 'inhospital_mortality'],
                                       errors='coerce')
        if not np.array_equal(outcome.to_numpy(float), source_outcome.to_numpy(float)):
            raise ValueError(f'Prediction outcomes differ from the source data in {path}')

        # The flags and error types must follow from the probabilities and thresholds
        expected_flag = (predictions.probability.to_numpy(float) >=
                         predictions.threshold.to_numpy(float))
        expected_error = np.select(
            [(outcome == 1) & expected_flag, (outcome == 1) & ~expected_flag,
             (outcome == 0) & expected_flag],
            ['TP', 'FN', 'FP'], default='TN'
        )
        flags_match = np.array_equal(predictions.prediction.to_numpy(int),
                                     expected_flag.astype(int))
        if not flags_match or not np.array_equal(predictions.error_type, expected_error):
            raise ValueError('Prediction/error labels disagree with saved probabilities and '
                             f'thresholds in {path}')

        # The scores come from the prediction file; the raw rows only describe the children
        tables[(model, split)] = (predictions, source.loc[predictions.index])
    return tables

# Function to plot, for one model, the share of missed deaths and of false alerts in each
# clinical group of the test set
def _plot_subgroups(frame, model, figures):
    is_shown = ((frame.model == model) & (frame.split == 'test') &
                frame.variable.isin(PRIMARY_SUBGROUPS))
    data = frame[is_shown].copy()
    if data.empty:
        return
    data = data.iloc[::-1].reset_index(drop=True)
    fig, axes = plt.subplots(1, 2, figsize=(14, max(7, .33 * len(data))), sharey=True)
    panels = [
        (axes[0], 'false_negative_rate', 'fnr_ci_low', 'fnr_ci_high', 'deaths',
         'Missed deaths / deaths (FNR)'),
        (axes[1], 'false_positive_rate', 'fpr_ci_low', 'fpr_ci_high', 'survivors',
         'False alerts / survivors (FPR)')
    ]
    for ax, metric, lower, upper, denominator, title in panels:
        values = data[metric].to_numpy(float)
        valid = np.isfinite(values)
        below = np.maximum(0, values[valid] - data.loc[valid, lower])
        above = np.maximum(0, data.loc[valid, upper] - values[valid])
        ax.errorbar(values[valid], np.flatnonzero(valid), xerr=[below, above], fmt='o',
                    markersize=4, color='#426b95', ecolor='#91a5b9', capsize=2)
        for i, row in data.iterrows():
            ax.text(1.02, i, f'n={int(row[denominator])}', fontsize=7, va='center')
        ax.set(xlim=(-.03, 1.22), xlabel='Rate with Wilson 95% interval', title=title)
        ax.set_xticks([0, .25, .5, .75, 1])
        ax.grid(axis='x', alpha=.2)
    axes[0].set_yticks(np.arange(len(data)))
    titles = data.variable.map(lambda variable: GROUP_TITLES.get(variable, variable))
    axes[0].set_yticklabels(titles + ': ' + data.group.astype(str), fontsize=8)
    fig.suptitle(f'{model}: test subgroups (small event counts imply wide uncertainty)',
                 y=1.005)
    _save_figure(fig, figures, f'{model}_test_subgroups')

# Function to count, in every clinical group, how many deaths each model missed and how
# many survivors it flagged, with Wilson intervals
def _subgroups(tables, statistics, figures):
    rows = []
    for (model, split), (pred, raw) in tables.items():
        for variable, labels in subgroup_labels(raw).items():
            for group in _ordered_groups(variable, labels):
                mask = labels == group
                outcomes = pred.loc[mask, 'y_true'].to_numpy(dtype=int)
                flagged = pred.loc[mask, 'prediction'].to_numpy(dtype=int)
                tp = int(((outcomes == 1) & (flagged == 1)).sum())
                fn = int(((outcomes == 1) & (flagged == 0)).sum())
                fp = int(((outcomes == 0) & (flagged == 1)).sum())
                tn = int(((outcomes == 0) & (flagged == 0)).sum())
                fnr_low, fnr_high = wilson_interval(fn, tp + fn)
                fpr_low, fpr_high = wilson_interval(fp, tn + fp)
                rows.append({
                    'model': model,
                    'split': split,
                    'variable': variable,
                    'group': group,
                    'n': len(outcomes),
                    'deaths': tp + fn,
                    'survivors': tn + fp,
                    'tp': tp,
                    'fn': fn,
                    'fp': fp,
                    'tn': tn,
                    'false_negative_rate': fn / (tp + fn) if tp + fn else np.nan,
                    'fnr_ci_low': fnr_low,
                    'fnr_ci_high': fnr_high,
                    'false_positive_rate': fp / (tn + fp) if tn + fp else np.nan,
                    'fpr_ci_low': fpr_low,
                    'fpr_ci_high': fpr_high,
                    'sensitivity': tp / (tp + fn) if tp + fn else np.nan,
                    'specificity': tn / (tn + fp) if tn + fp else np.nan,
                    'sparse_events': tp + fn < 10
                })
    frame = pd.DataFrame(rows)
    frame.to_csv(statistics / 'subgroup_performance.csv', index=False)
    if frame.empty:
        return
    for model in frame['model'].unique():
        _plot_subgroups(frame, model, figures)

# Function to compare one numeric variable between the failures and the successes
# (Mann-Whitney U test). The effect is positive when the failures tend to have higher values.
def _compare_numeric(raw, failure, success, column):
    failure_values = raw.loc[failure, column].dropna()
    success_values = raw.loc[success, column].dropna()
    if len(failure_values) and len(success_values):
        result = stats.mannwhitneyu(failure_values, success_values, alternative='two-sided',
                                    method='auto')
        p_value = result.pvalue
        effect = 2 * result.statistic / (len(failure_values) * len(success_values)) - 1
    else:
        p_value = np.nan
        effect = np.nan
    return {
        'variable': column,
        'level': 'continuous',
        'test': 'Mann–Whitney U',
        'failure_n': len(failure_values),
        'success_n': len(success_values),
        'failure_missing': int(failure.sum()) - len(failure_values),
        'success_missing': int(success.sum()) - len(success_values),
        'failure_median': failure_values.median(),
        'failure_q25': failure_values.quantile(.25),
        'failure_q75': failure_values.quantile(.75),
        'success_median': success_values.median(),
        'success_q25': success_values.quantile(.25),
        'success_q75': success_values.quantile(.75),
        'median_difference': failure_values.median() - success_values.median(),
        'rank_biserial': effect,
        'p_value': p_value
    }

# Function to compare how often one answer (level) occurs among the failures and among the
# successes (Fisher exact test of that answer against all other answers)
def _compare_level(labels, failure, success, column, level):
    failure_n = int(failure.sum())
    success_n = int(success.sum())
    failure_with = int((failure & (labels == level)).sum())
    success_with = int((success & (labels == level)).sum())
    if failure_n and success_n:
        table = [[failure_with, failure_n - failure_with], [success_with, success_n - success_with]]
        odds, p_value = stats.fisher_exact(table)
    else:
        odds = np.nan
        p_value = np.nan
    return {
        'variable': column,
        'level': level,
        'test': 'Fisher exact (level versus rest)',
        'failure_n': failure_n,
        'success_n': success_n,
        'failure_with_level': failure_with,
        'success_with_level': success_with,
        'failure_fraction': failure_with / failure_n if failure_n else np.nan,
        'success_fraction': success_with / success_n if success_n else np.nan,
        'odds_ratio': odds,
        'p_value': p_value
    }

# Function to pick the p-values that count once in the multiple-testing correction.
# A yes/no variable gives the same Fisher test twice (one row per answer), and an answer
# that no child in the two compared groups has cannot be tested at all.
# Returns the p-values that count (the others set to NaN), and for each repeated row the
# row it repeats.
def _bh_family(result):
    family = result['p_value'].copy()
    repeats = {}
    categorical = result[result['level'] != 'continuous']
    grouped = categorical.groupby(['model', 'split', 'comparison', 'variable'], sort=False)
    for _, rows in grouped:
        seen = {}
        for index, row in rows.iterrows():
            with_level = (int(row.failure_with_level), int(row.success_with_level))
            without_level = (int(row.failure_n) - with_level[0],
                             int(row.success_n) - with_level[1])
            if with_level == (0, 0) or without_level == (0, 0):
                family[index] = np.nan
                continue
            key = frozenset([with_level, without_level])
            if key in seen:
                family[index] = np.nan
                repeats[index] = seen[key]
            else:
                seen[key] = index
    return family, repeats

# Function to compare failures with successes: missed deaths (FN) with detected deaths (TP),
# and false alerts (FP) with correctly unflagged survivors (TN)
def _failure_comparisons(tables, statistics):
    comparisons = [(('FN', 'TP'), 'Missed versus detected deaths'),
                   (('FP', 'TN'), 'False alerts versus correctly unflagged survivors')]
    compared_groups = {'sex', 'capillary_refill_ge_3s', 'oxygen_recorded', 'hiv', 'malaria',
                       'travel_time', 'oedema_recorded'}
    rows = []
    for (model, split), (pred, raw) in tables.items():
        for errors, label in comparisons:
            failure = pred.error_type == errors[0]
            success = pred.error_type == errors[1]
            shared = {
                'model': model,
                'split': split,
                'comparison': label,
                'failure_type': errors[0],
                'success_type': errors[1]
            }
            for column in [c for c in NUMERIC if c in raw]:
                row = dict(shared)
                row.update(_compare_numeric(raw, failure, success, column))
                rows.append(row)
            for column, labels in subgroup_labels(raw).items():
                if column not in compared_groups:
                    continue
                for level in sorted(labels.unique(), key=str):
                    row = dict(shared)
                    row.update(_compare_level(labels, failure, success, column, level))
                    rows.append(row)
    result = pd.DataFrame(rows)

    # Correct for multiple testing within each model and split, counting each test once
    if not result.empty:
        family, repeats = _bh_family(result)
        by_run = family.groupby([result['model'], result['split']], sort=False)
        result['q_value_bh'] = by_run.transform(_bh_adjust)
        for index, first in repeats.items():
            result.loc[index, 'q_value_bh'] = result.loc[first, 'q_value_bh']
    result.to_csv(statistics / 'failure_comparisons.csv', index=False)

# Function to show, for each model, how often each predictor is missing among the missed
# deaths, detected deaths, false alerts and unflagged survivors of the test set
def _missingness_by_error(tables, statistics, figures):
    rows = []
    order = ['FN', 'TP', 'FP', 'TN']
    labels = {'FN': 'Missed deaths', 'TP': 'Detected deaths', 'FP': 'False alerts',
              'TN': 'Unflagged survivors'}
    for (model, split), (pred, raw) in tables.items():
        if split != 'test':
            continue
        candidates = raw.attrs.get('audit_features', raw.columns)
        features = [column for column in candidates if column not in NOT_PREDICTORS]
        if not features:
            continue

        # Show the 15 predictors that are missing most often overall
        overall = raw[features].isna().mean().sort_values(ascending=False, kind='stable')
        displayed = list(overall.head(15).index)
        values = np.full((len(displayed), len(order)), np.nan)
        for index, error in enumerate(order):
            mask = pred.error_type == error
            missing = raw.loc[mask, features].isna().sum()
            n = int(mask.sum())
            for feature in features:
                fraction = float(missing[feature] / n) if n else np.nan
                rows.append({
                    'model': model,
                    'split': split,
                    'error_type': error,
                    'variable': feature,
                    'group_n': n,
                    'missing_count': int(missing[feature]),
                    'fraction_missing': fraction,
                    'overall_test_fraction_missing': float(overall[feature]),
                    'display_top15': feature in displayed
                })
                if feature in displayed:
                    values[displayed.index(feature), index] = fraction * 100

        # Draw the table as a heat map with the percentage written in each cell
        fig, ax = plt.subplots(figsize=(9, max(5, .34 * len(displayed))))
        finite = values[np.isfinite(values)]
        vmax = max(5., float(finite.max())) if len(finite) else 100.
        plotted = ax.imshow(np.ma.masked_invalid(values), aspect='auto', cmap='Blues', vmin=0,
                            vmax=vmax)
        for (row, column), value in np.ndenumerate(values):
            is_dark = np.isfinite(value) and value > vmax * .55
            ax.text(column, row, f'{value:.1f}%' if np.isfinite(value) else '—', ha='center',
                    va='center', fontsize=8, color='white' if is_dark else '#203548')
        column_labels = []
        for error in order:
            group_size = int((pred.error_type == error).sum())
            column_labels.append(f'{error}: {labels[error]}\nn={group_size}')
        ax.set_xticks(np.arange(4), column_labels, fontsize=8)
        row_labels = [NUMERIC.get(column, column.removesuffix('_adm')) for column in displayed]
        ax.set_yticks(np.arange(len(displayed)), row_labels, fontsize=8)
        ax.axvline(1.5, color='#8293a0', linewidth=1.5)
        ax.set(title=f'{model}: test missingness by prediction group',
               xlabel='Death groups (FN/TP) and survivor groups (FP/TN)')
        fig.colorbar(plotted, ax=ax, label='Missing raw measurements (%)', pad=.03)
        fig.text(.5, -.02,
                 f'{len(displayed)} predictors with highest overall test missingness; selected '
                 'without error labels. Observed data, no imputation.',
                 ha='center', fontsize=8, color='#5b6b7a')
        fig.tight_layout()
        _save_figure(fig, figures, f'{model}_test_missingness_by_error')
    pd.DataFrame(rows).to_csv(statistics / 'missingness_by_error.csv', index=False)

# Function to give sensitivity, specificity and the other rates with Wilson intervals
def _classification_rate_intervals(tables, statistics):
    rows = []
    for (model, split), (pred, _) in tables.items():
        counts = pred.error_type.value_counts()
        tp = int(counts.get('TP', 0))
        fp = int(counts.get('FP', 0))
        fn = int(counts.get('FN', 0))
        tn = int(counts.get('TN', 0))

        # Each rate is a count divided by another count
        definitions = {
            'sensitivity': (tp, tp + fn),
            'specificity': (tn, tn + fp),
            'ppv': (tp, tp + fp),
            'npv': (tn, tn + fn),
            'false_negative_rate': (fn, tp + fn),
            'false_positive_rate': (fp, tn + fp),
            'accuracy': (tp + tn, len(pred)),
            'alert_rate': (tp + fp, len(pred))
        }
        for metric, (numerator, denominator) in definitions.items():
            low, high = wilson_interval(numerator, denominator)
            rows.append({
                'model': model,
                'split': split,
                'metric': metric,
                'numerator': numerator,
                'denominator': denominator,
                'estimate': numerator / denominator if denominator else np.nan,
                'ci_low': low,
                'ci_high': high,
                'method': 'Wilson 95%; record-level binomial interval'
            })
    pd.DataFrame(rows).to_csv(statistics / 'classification_rate_intervals.csv', index=False)

# Function to read the speed of a model's test predictions from the metrics table
def _test_timing(metrics, model):
    row = metrics[(metrics.model == model) & (metrics.split == 'test')]
    if len(row):
        for name in ['seconds_per_patient', 'inference_seconds_per_patient', 'inference_speed']:
            if name in row:
                return float(row.iloc[0][name])
    return 0.0

# Function to take the 2.5% and 97.5% points of the bootstrap values that could be computed
def _percentile_interval(values):
    valid = values[np.isfinite(values)]
    if len(valid):
        low, high = np.quantile(valid, [.025, .975])
    else:
        low, high = np.nan, np.nan
    return low, high, len(valid)

# Function to calculate bootstrap confidence intervals for the test metrics of every model,
# and for the difference between every pair of models. The same resampled children are used
# for all models (paired). The models, thresholds and speeds stay fixed. When the data has a
# patient group column, whole patients are resampled instead of single records.
def _bootstrap(tables, statistics, bootstrap, seed, metrics, group_column=None):
    models = sorted(model for model, split in tables if split == 'test')
    if not models or bootstrap <= 0:
        # Intervals left by an earlier call would no longer describe this analysis
        for name in ('test_metric_intervals.csv', 'paired_model_differences.csv'):
            (statistics / name).unlink(missing_ok=True)
        return
    first = tables[(models[0], 'test')][0].sort_index()
    ids = first.index
    outcomes = first.y_true.to_numpy(dtype=int)

    # Group the rows of each patient, when patients are known
    clusters = None
    if group_column:
        source = tables[(models[0], 'test')][1].loc[ids]
        if group_column not in source or source[group_column].isna().any():
            raise ValueError('Bootstrap patient group column is absent or incomplete')
        codes, names = pd.factorize(source[group_column], sort=False)
        clusters = [np.flatnonzero(codes == index) for index in range(len(names))]

    # Collect the predictions of every model, in the same order of children
    arrays = {}
    samples = {}
    point = {}
    for model in models:
        predictions = tables[(model, 'test')][0].sort_index()
        if not predictions.index.equals(ids) or not np.array_equal(predictions.y_true, outcomes):
            raise ValueError('Paired bootstrap requires identical test children and outcomes '
                             'for every model')
        timing = _test_timing(metrics, model)
        arrays[model] = (predictions.probability.to_numpy(float),
                         predictions.threshold.to_numpy(float), timing)
        point[model] = compute_metrics(outcomes, arrays[model][0], arrays[model][1],
                                       seconds_per_patient=timing, include_calibration=False)
        samples[model] = {key: np.full(bootstrap, np.nan) for key in CI_METRICS}

    # Resample and recompute the metrics. Some metrics cannot be computed for a resample
    # (for example one without deaths); numpy and scikit-learn warn about that.
    rng = np.random.default_rng(seed)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', RuntimeWarning)
        warnings.simplefilter('ignore', UserWarning)
        for iteration in range(bootstrap):
            if clusters is not None:
                chosen = rng.integers(0, len(clusters), len(clusters))
                draw = np.concatenate([clusters[index] for index in chosen])
            else:
                draw = rng.integers(0, len(outcomes), len(outcomes))
            for model in models:
                probabilities, thresholds, timing = arrays[model]
                scored = compute_metrics(outcomes[draw], probabilities[draw], thresholds[draw],
                                         seconds_per_patient=timing, include_calibration=False)
                for key in CI_METRICS:
                    samples[model][key][iteration] = scored.get(key, np.nan)

    # Interval of each metric of each model
    if clusters is not None:
        method = (f'paired cluster bootstrap ({group_column}); fitted model and threshold '
                  'fixed')
    else:
        method = 'ordinary paired record bootstrap; fitted model and threshold fixed'
    rows = []
    for model in models:
        for key in CI_METRICS:
            low, high, n_valid = _percentile_interval(samples[model][key])
            rows.append({
                'model': model,
                'split': 'test',
                'metric': key,
                'estimate': point[model].get(key, np.nan),
                'ci_low': low,
                'ci_high': high,
                'bootstrap_requested': bootstrap,
                'bootstrap_valid': n_valid,
                'method': method
            })

    # Interval of the difference between each pair of models (second minus first)
    deltas = []
    for model_a, model_b in itertools.combinations(models, 2):
        for key in CI_METRICS:
            low, high, n_valid = _percentile_interval(samples[model_b][key] -
                                                      samples[model_a][key])
            deltas.append({
                'model_a': model_a,
                'model_b': model_b,
                'split': 'test',
                'metric': key,
                'delta_b_minus_a': (point[model_b].get(key, np.nan) -
                                    point[model_a].get(key, np.nan)),
                'ci_low': low,
                'ci_high': high,
                'bootstrap_valid': n_valid
            })
    pd.DataFrame(rows).to_csv(statistics / 'test_metric_intervals.csv', index=False)
    pd.DataFrame(deltas).to_csv(statistics / 'paired_model_differences.csv', index=False)

# Function to plot the ROC and precision-recall curves of every model for one split
def _plot_roc_pr(split, selected, figures):
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.7))
    for model, (pred, _) in selected:
        outcomes = pred.y_true.to_numpy(int)
        probabilities = pred.probability.to_numpy(float)
        scores = compute_metrics(outcomes, probabilities, pred.threshold.to_numpy(float),
                                 seconds_per_patient=0)
        if len(np.unique(outcomes)) == 2:
            fpr, tpr, _ = roc_curve(outcomes, probabilities)
            axes[0].plot(fpr, tpr, label=f"{model} (AUC {scores['roc_auc']:.3f})")
            precision, recall, _ = precision_recall_curve(outcomes, probabilities)
            axes[1].plot(recall, precision,
                         label=f"{model} (AP {scores['average_precision']:.3f})")
    axes[0].plot([0, 1], [0, 1], '--', color='#a0a0a0', linewidth=1)
    prevalence = float(selected[0][1][0].y_true.mean())
    axes[1].axhline(prevalence, ls='--', color='#a0a0a0', label=f'Prevalence {prevalence:.1%}')
    axes[0].set(xlabel='False positive rate', ylabel='Sensitivity',
                title=f'{split.upper()}: ROC')
    axes[1].set(xlabel='Recall / sensitivity', ylabel='Precision / PPV',
                title=f'{split.upper()}: precision–recall')
    for ax in axes:
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1.02)
        ax.legend(fontsize=8)
        ax.grid(alpha=.18)
    fig.tight_layout()
    _save_figure(fig, figures, f'{split}_roc_pr')

# Function to plot predicted against observed mortality in five equally sized groups of
# children, and the distribution of the predictions. Returns the rows behind the plot.
def _plot_calibration(split, selected, figures):
    rows = []
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.7))
    for model, (pred, _) in selected:
        probabilities = pred.probability.to_numpy(float)
        outcomes = pred.y_true.to_numpy(int)

        # Sort the children by predicted risk and cut them into five groups
        order = np.argsort(probabilities, kind='stable')
        parts = np.array_split(order, min(5, len(order)))
        bins = [indices for indices in parts if len(indices)]
        mean_p = []
        event_rate = []
        low = []
        high = []
        for number, indices in enumerate(bins, 1):
            events = int(outcomes[indices].sum())
            n = len(indices)
            bin_low, bin_high = wilson_interval(events, n)
            mean_p.append(probabilities[indices].mean())
            event_rate.append(events / n)
            low.append(bin_low)
            high.append(bin_high)
            rows.append({
                'model': model,
                'split': split,
                'bin': number,
                'n': n,
                'deaths': events,
                'mean_probability': probabilities[indices].mean(),
                'observed_rate': events / n,
                'ci_low': bin_low,
                'ci_high': bin_high,
                'binning': '5 equal-count bins (descriptive)'
            })
        axes[0].errorbar(mean_p, event_rate,
                         yerr=[np.array(event_rate) - low, np.array(high) - event_rate],
                         fmt='o-', label=model, markersize=4, capsize=2)
        axes[1].hist(probabilities, bins=np.linspace(0, 1, 26), histtype='step', label=model,
                     linewidth=1.6)
    axes[0].plot([0, 1], [0, 1], '--', color='#999999', label='Ideal')
    axes[0].set(xlabel='Mean predicted mortality probability',
                ylabel='Observed mortality with Wilson 95% interval',
                title=f'{split.upper()}: descriptive calibration (five bins)', xlim=(0, 1),
                ylim=(0, 1))
    axes[1].set(xlabel='Predicted mortality probability', ylabel='Children',
                title='Prediction distribution', xlim=(0, 1))
    for ax in axes:
        ax.legend(fontsize=8)
        ax.grid(alpha=.18)
    fig.tight_layout()
    _save_figure(fig, figures, f'{split}_calibration')
    return rows

# Function to plot one model's confusion matrix and the predicted probabilities of its
# correct and wrong decisions
def _plot_errors(model, split, pred, figures):
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.2))
    matrix = np.array([
        [(pred.error_type == 'TN').sum(), (pred.error_type == 'FP').sum()],
        [(pred.error_type == 'FN').sum(), (pred.error_type == 'TP').sum()]
    ])
    axes[0].imshow(matrix, cmap='Blues')
    for (row, column), value in np.ndenumerate(matrix):
        axes[0].text(column, row, str(value), ha='center', va='center', fontsize=17,
                     color='white' if value > matrix.max() * .55 else '#24384a')
    axes[0].set(xticks=[0, 1], yticks=[0, 1], xticklabels=['Not flagged', 'Flagged'],
                yticklabels=['Survived', 'Died'], xlabel='Prediction', ylabel='Observed',
                title='Confusion matrix')
    panels = [(axes[1], ['TP', 'FN'], 'Deaths: detected versus missed'),
              (axes[2], ['TN', 'FP'], 'Survivors: unflagged versus false alerts')]
    for ax, types, title in panels:
        for error in types:
            values = pred.loc[pred.error_type == error, 'probability']
            ax.hist(values, bins=np.linspace(0, 1, 21), color=COLORS[error], alpha=.65,
                    label=f'{error} (n={len(values)})')

        # Mark the threshold when all records share one
        thresholds = pred.threshold.unique()
        if len(thresholds) == 1:
            ax.axvline(thresholds[0], color='#444444', ls='--',
                       label=f'Threshold {thresholds[0]:.3f}')
        ax.set(xlabel='Predicted mortality probability', ylabel='Children', title=title,
               xlim=(0, 1))
        ax.legend(fontsize=8)
    fig.suptitle(f'{model}: {split.upper()}', y=1.02)
    fig.tight_layout()
    _save_figure(fig, figures, f'{model}_{split}_errors')

# Function to plot one model's test predictions against age
def _plot_age_predictions(model, pred, raw, figures):
    fig, ax = plt.subplots(figsize=(9, 5))
    for error in ERROR_ORDER:
        mask = pred.error_type == error
        ax.scatter(raw.loc[mask, 'agecalc_adm'], pred.loc[mask, 'probability'], s=22,
                   alpha=.8 if error in {'FN', 'TP'} else .35, color=COLORS[error],
                   marker='x' if error in {'FN', 'FP'} else 'o',
                   label=f'{error} (n={mask.sum()})')
    ax.axhline(pred.threshold.iloc[0], ls='--', color='#444444', linewidth=1)
    ax.set(xlabel='Age at admission (months)', ylabel='Predicted mortality probability',
           title=f'{model}: test predictions by age and outcome', ylim=(-.02, 1.02))
    ax.legend(ncol=4, fontsize=8)
    ax.grid(alpha=.15)
    _save_figure(fig, figures, f'{model}_test_age_predictions')

# Function to plot box plots of the main measurements for the TN, FP, TP and FN children
# of the test set
def _plot_measurements(model, pred, raw, figures):
    candidates = ['agecalc_adm', 'muac_mm_adm', 'spo2site1_pc_oxi_adm', 'lactate_mmolpl_adm',
                  'glucose_mmolpl_adm', 'sysbp_mmhg_adm', 'hr_bpm_adm', 'bcs_total',
                  'missing_count']
    variables = [column for column in candidates if column in raw]
    fig, axes = plt.subplots(3, 3, figsize=(12, 10))
    for ax, column in zip(axes.flat, variables):
        arrays = [raw.loc[pred.error_type == error, column].dropna().to_numpy()
                  for error in ERROR_ORDER]
        boxes = ax.boxplot(arrays, patch_artist=True, showfliers=True,
                           flierprops={'markersize': 2, 'alpha': .4})
        tick_labels = [f'{error}\nn={len(values)}' for error, values in zip(ERROR_ORDER, arrays)]
        ax.set_xticks(np.arange(1, len(ERROR_ORDER) + 1), tick_labels)
        for box, error in zip(boxes['boxes'], ERROR_ORDER):
            box.set_facecolor(COLORS[error])
            box.set_alpha(.6)
        ax.set_ylabel(NUMERIC[column])
        ax.grid(axis='y', alpha=.15)
    for ax in list(axes.flat)[len(variables):]:
        ax.set_visible(False)
    fig.suptitle(f'{model}: observed test measurements by prediction group (no imputation)')
    fig.tight_layout()
    _save_figure(fig, figures, f'{model}_test_measurements')

# Function to calculate one model's net benefit over a range of thresholds, next to the net
# benefit of flagging every child and of flagging no child
def _decision_curve_rows(model, outcomes, probabilities):
    rows = []
    for threshold in np.linspace(.005, .30, 120):
        flagged = probabilities >= threshold
        true_alerts = ((outcomes == 1) & flagged).sum() / len(outcomes)
        false_alerts = ((outcomes == 0) & flagged).sum() / len(outcomes)
        net_benefit = true_alerts - false_alerts * threshold / (1 - threshold)
        flag_all = outcomes.mean() - (1 - outcomes.mean()) * threshold / (1 - threshold)
        rows.append({
            'model': model,
            'threshold': threshold,
            'net_benefit': net_benefit,
            'flag_all': flag_all,
            'flag_none': 0
        })
    return rows

# Function to plot the decision curves of all models on the test set
def _plot_decision_curves(curves, figures):
    fig, ax = plt.subplots(figsize=(9, 5))
    for model, data in curves.groupby('model'):
        ax.plot(data.threshold, data.net_benefit, label=model)
    data = curves[curves.model == curves.model.iloc[0]]
    ax.plot(data.threshold, data.flag_all, '--', color='#777777', label='Flag all')
    ax.axhline(0, color='#333333', linewidth=1, label='Flag none')
    ax.set(xlabel='Illustrative risk threshold', ylabel='Net benefit per child',
           title='Test decision curves: exploratory; no clinical action has been validated',
           ylim=(-.03, max(.06, float(curves.net_benefit.max()) * 1.2)))
    ax.legend(fontsize=8)
    ax.grid(alpha=.2)
    _save_figure(fig, figures, 'test_decision_curves')

# Function to draw all performance figures and write the tables behind the calibration plot
# and the decision curves
def _performance_plots(tables, statistics, figures):
    calibration_rows = []
    decision_rows = []

    # Figures that compare the models: one set for cross-validation and one for the test set
    for split in ('cv', 'test'):
        selected = [(model, pair) for (model, table_split), pair in tables.items()
                    if table_split == split]
        if not selected:
            continue
        _plot_roc_pr(split, selected, figures)
        calibration_rows.extend(_plot_calibration(split, selected, figures))

    # Figures for each model
    for (model, split), (pred, raw) in tables.items():
        outcomes = pred.y_true.to_numpy(int)
        probabilities = pred.probability.to_numpy(float)
        _plot_errors(model, split, pred, figures)
        if split == 'test':
            if 'agecalc_adm' in raw:
                _plot_age_predictions(model, pred, raw, figures)
            _plot_measurements(model, pred, raw, figures)
            decision_rows.extend(_decision_curve_rows(model, outcomes, probabilities))
    pd.DataFrame(calibration_rows).to_csv(statistics / 'calibration_bins.csv', index=False)
    curves = pd.DataFrame(decision_rows)
    curves.to_csv(statistics / 'decision_curves.csv', index=False)
    if not curves.empty:
        _plot_decision_curves(curves, figures)

# Function to write all statistics and figures for a finished run. It only reads the saved
# predictions and the raw data.
def analyze_run(run_dir, data_dir, bootstrap=2000, seed=423):
    run_dir = Path(run_dir)
    data_dir = Path(data_dir)
    statistics = run_dir / 'statistics'
    figures = run_dir / 'figures'
    statistics.mkdir(parents=True, exist_ok=True)
    figures.mkdir(parents=True, exist_ok=True)

    # Load the raw data with the same dataset description as the run
    config_path = run_dir / 'config.json'
    config = json.loads(config_path.read_text()) if config_path.exists() else {}
    spec_path = config.get('dataset_spec')
    if spec_path:
        spec = DatasetSpec.from_json(Path(spec_path).expanduser())
    else:
        spec = DatasetSpec()
    raw = _load_raw(data_dir, spec)

    # The data files must be the ones the run was made from
    manifest_path = run_dir / 'manifest.json'
    manifest = json.loads(manifest_path.read_text()) if manifest_path.exists() else {}
    for split, expected in manifest.get('data_sha256', {}).items():
        if split not in raw or raw[split].attrs.get('source_sha256') != expected:
            raise ValueError(f'Analysis input source hash differs from saved run for {split}; '
                             'use the original data files')

    # Tables and figures
    _cohort_exploration(raw, statistics, figures)
    tables = _prediction_tables(run_dir, raw)
    metrics = pd.read_csv(run_dir / 'metrics.csv')
    _subgroups(tables, statistics, figures)
    _failure_comparisons(tables, statistics)
    _missingness_by_error(tables, statistics, figures)
    _classification_rate_intervals(tables, statistics)
    _bootstrap(tables, statistics, bootstrap, seed, metrics, group_column=spec.group_column)
    _performance_plots(tables, statistics, figures)

    # Notes on how the numbers were made and how far they can be trusted
    if spec.group_column:
        resampling_unit = f'patient group: {spec.group_column}'
        bootstrap_method = 'paired cluster bootstrap'
    else:
        resampling_unit = 'record (no repeated-person group specified)'
        bootstrap_method = 'ordinary paired record bootstrap'
    notes = {
        'bootstrap': {
            'replicates': bootstrap,
            'seed': seed,
            'resampling_unit': resampling_unit,
            'method': bootstrap_method,
            'limitation': 'Conditional on the fitted models; does not capture model-training '
                          'uncertainty.'
        },
        'comparisons': 'FN versus TP among deaths; FP versus TN among survivors. Associations '
                       'are exploratory, not causal.',
        'multiple_testing': 'Benjamini–Hochberg correction across all continuous/categorical '
                            'failure-comparison tests within each model and split.',
        'subgroups': 'Observed raw values before imputation; missing values shown explicitly. '
                     'Sparse-event flag means fewer than 10 deaths and is a display caution, '
                     'not a formal inferential rule.',
        'clinical_context': 'SpO2 site 1 primary; site 2 sensitivity. Oxygen treatment is '
                            'recorded context, not a causal exposure. MUAC clinical bands apply '
                            'only to age 6–<60 months. Glucose bands require nutritional '
                            'context. BCS in young infants requires caution.',
        'calibration': 'Five equal-count bins are descriptive, with Wilson outcome intervals; '
                       'binning does not establish probability calibration.',
        'course_test': 'Course test data were used during historical model development; '
                       'results are not independent external validation.',
        'validate': 'Unlabelled validation rows are prediction-only and are excluded from '
                    'outcome-based analysis.'
    }
    (statistics / 'analysis_notes.json').write_text(json.dumps(notes, indent=2))
