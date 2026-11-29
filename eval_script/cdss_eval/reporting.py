#!/usr/bin/env python
# Builds report.html for a finished run: one file with all figures and the main tables
# inside it, so it can be opened anywhere. The page layout is in report_template.html.
import numpy as np, pandas as pd, base64, html, json, mimetypes, re
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo
from jinja2 import Environment

TEMPLATE_PATH = Path(__file__).with_name('report_template.html')

# Columns shown in the report tables, in this order
METRIC_COLUMNS = ['model', 'split', 'threshold', 'roc_auc', 'average_precision', 'pr_auc', 'f1',
                  'sensitivity', 'specificity', 'ppv', 'npv', 'brier', 'net_benefit', 'ece',
                  'weighted_score', 'seconds_per_patient', 'timing_protocol', 'tp', 'fp', 'fn',
                  'tn']
SUBGROUP_VARIABLES = ['age', 'sex', 'muac_age_6_to_59_months', 'spo2_site1', 'lactate',
                      'glucose', 'bcs', 'missing_predictors', 'bcs_age_sensitivity',
                      'oedema_recorded', 'spo2_with_oxygen_context', 'spo2_hypoxemia_agreement']
SUBGROUP_COLUMNS = ['model', 'variable', 'group', 'n', 'deaths', 'fn', 'false_negative_rate',
                    'fnr_ci_low', 'fnr_ci_high', 'survivors', 'fp', 'false_positive_rate',
                    'fpr_ci_low', 'fpr_ci_high']
CONTINUOUS_COLUMNS = ['model', 'failure_type', 'success_type', 'variable', 'failure_n',
                      'success_n', 'failure_median', 'success_median', 'median_difference',
                      'rank_biserial', 'p_value', 'q_value_bh']
CATEGORICAL_COLUMNS = ['model', 'failure_type', 'success_type', 'variable', 'level',
                       'failure_n', 'success_n', 'failure_fraction', 'success_fraction',
                       'odds_ratio', 'p_value', 'q_value_bh']

# The four fixed topics of the written summary for LightGBM:
# title, measurement column, unit, subgroup variable, and the groups to mention
READOUT_TOPICS = [
    ('Age', 'agecalc_adm', ' months', 'age',
     [('6–<12 months', '6–<12 months'), ('12–<24 months', '12–<24 months'),
      ('24–<60 months', '24–<60 months')]),
    ('Nutrition', 'muac_mm_adm', ' mm', 'muac_age_6_to_59_months',
     [('<115 mm', 'MUAC <115 mm'), ('115–<125 mm', 'MUAC 115–<125 mm'),
      ('≥125 mm', 'MUAC ≥125 mm')]),
    ('Oxygen saturation', 'spo2site1_pc_oxi_adm', '%', 'spo2_site1',
     [('<90%', 'SpO₂ <90%'), ('90–<94%', 'SpO₂ 90–<94%'), ('≥94%', 'SpO₂ ≥94%')]),
    ('Consciousness', 'bcs_total', ' BCS points', 'bcs', [('<5', 'BCS <5'), ('5', 'BCS 5')])
]

# Text shown in the literature section when no literature review file is found
FALLBACK_LITERATURE = """
    <p>The evaluation follows transparent reporting and bias-assessment guidance from
    <a href="https://www.bmj.com/content/385/bmj-2023-078378">TRIPOD+AI (2024)</a> and
    <a href="https://www.bmj.com/content/388/bmj-2024-082505">PROBAST+AI (2025)</a>.
    Discrimination, calibration, uncertainty and clinical utility are distinct questions; the
    <a href="https://www.bmj.com/content/384/bmj-2023-074820">BMJ external-validation
    tutorial</a> provides the methodological basis for examining each.</p>
    <p>Subgroup comparisons are hypotheses about where predictions fail. An association
    between age, malnutrition, illness severity or missingness and errors does not establish
    why an individual child died or that a predictor caused the error. Small event counts
    limit precision, particularly for calibration and subgroup comparisons; see
    <a href="https://www.bmj.com/content/384/bmj-2023-074821">validation sample-size
    guidance</a>.</p>
    <p>Clinical context includes
    <a href="https://doi.org/10.1371/journal.pone.0150683">Lowlaavar et al. (2016)</a>
    on pediatric in-hospital mortality in Uganda, and
    <a href="https://doi.org/10.1371/journal.pgph.0002388">Kumwenda et al. (2024)</a>
    on adapted qSOFA in Malawi. Their populations, outcomes and measurement procedures
    must be distinguished from this course cohort.</p>
    """

# Function to read a CSV file, giving an empty table when the file is missing or empty
def _read_csv(path):
    if not path.exists() or not path.stat().st_size:
        return pd.DataFrame()
    try:
        return pd.read_csv(path)
    except pd.errors.EmptyDataError:
        return pd.DataFrame()

# Function to write a number with four decimals. Values too small for that are written in
# scientific notation, so they are not displayed as 0.0000.
def _number(value):
    if value != 0 and abs(value) < 0.001:
        return f'{value:.2e}'
    return f'{value:.4f}'

# Function to turn a table into HTML, showing at most `limit` rows
def _table(frame, limit=80):
    if frame.empty:
        return '<p class="muted">No applicable results were produced for this table.</p>'
    shown = frame.head(limit)
    table = shown.to_html(index=False, border=0, classes='results', float_format=_number,
                          na_rep='—', escape=True)
    if len(frame) > limit:
        table += (f'<p class="muted">Showing {limit} of {len(frame):,} rows. Complete tables '
                  'are in the run’s statistics directory.</p>')
    return '<div class="table-scroll">' + table + '</div>'

# Function to read a JSON file, giving an empty dictionary when the file is missing
def _json(path):
    if not path.exists():
        return {}
    return json.loads(path.read_text())

# Function to put a PNG figure into the page itself (as base64 text)
def _figure(path):
    encoded = base64.b64encode(path.read_bytes()).decode('ascii')
    return {'name': path.stem.replace('_', ' '), 'uri': 'data:image/png;base64,' + encoded}

# Function to put the files that the literature review links to (for example the reference
# list) into the page as well, so that the links keep working when the report is moved.
# Returns the changed text, and the file name behind each embedded link.
def _embed_local_links(contents, folder):
    downloads = {}

    def embed_local_link(match):
        target = match.group(1)

        # Leave web links and links inside the page alone
        if re.match(r'[A-Za-z][A-Za-z0-9+.-]*:|#', target):
            return match.group(0)
        linked = folder / target
        if not linked.is_file():
            return match.group(0)
        media = mimetypes.guess_type(linked.name)[0] or 'text/plain'
        encoded = base64.b64encode(linked.read_bytes()).decode('ascii')
        uri = f'data:{media};base64,{encoded}'
        downloads[uri] = linked.name
        return f']({uri})'

    contents = re.sub(r'\]\(([^)]+)\)', embed_local_link, contents)
    return contents, downloads

# Function to get the literature section: the project's literature review turned into HTML,
# or a short standard text when there is no review file
def _literature(project_root):
    candidates = [
        project_root / 'literature' / 'literature_review.md',
        project_root / 'literature_review.md',
        project_root / 'docs' / 'literature_review.md',
        project_root / 'reports' / 'literature_review.md',
        project_root / 'LITERATURE_REVIEW.md'
    ]
    for path in candidates:
        if path.exists():
            contents, downloads = _embed_local_links(path.read_text(), path.parent)
            try:
                import markdown
                rendered = markdown.markdown(contents, extensions=['tables', 'fenced_code'])

                # Make the embedded files download under their own names
                for uri, filename in downloads.items():
                    name = html.escape(filename, quote=True)
                    rendered = rendered.replace(f'href="{uri}"',
                                                f'href="{uri}" download="{name}"')
                return rendered
            except ImportError:
                return "<pre class='prose'>" + html.escape(contents) + '</pre>'
    return FALLBACK_LITERATURE

# Function to summarize how much each metric varies between the outer folds (mean, standard
# deviation, smallest, largest). This shows spread only. It is not a confidence interval,
# because the folds share most of their training data.
# Returns the summary, and the per-fold results it was made from.
def _fold_summaries(run_dir):
    frames = []
    for path in sorted((run_dir / 'fold_metrics').glob('*.csv')):
        frame = _read_csv(path)
        if not frame.empty:
            frame['model'] = path.stem
            frames.append(frame)
    if not frames:
        return pd.DataFrame(), pd.DataFrame()
    folds = pd.concat(frames, ignore_index=True)
    summaries = []
    summarized = ['weighted_score', 'roc_auc', 'pr_auc', 'average_precision', 'sensitivity',
                  'specificity', 'f1', 'brier']
    for model, frame in folds.groupby('model', sort=True):
        for metric in summarized:
            if metric in frame:
                values = pd.to_numeric(frame[metric], errors='coerce').dropna()
                summaries.append({
                    'model': model,
                    'metric': metric,
                    'folds': len(values),
                    'mean': values.mean(),
                    'sd': values.std(ddof=1),
                    'min': values.min(),
                    'max': values.max()
                })
    wanted = ['model', 'repeat', 'fold', 'n', 'deaths', 'threshold', 'weighted_score',
              'roc_auc', 'pr_auc', 'average_precision', 'f1', 'sensitivity', 'specificity']
    columns = [column for column in wanted if column in folds]
    return pd.DataFrame(summaries), folds[columns]

# Function to list the threshold chosen for each model and where it came from
def _selected_configurations(run_dir):
    rows = []
    for path in sorted((run_dir / 'selected_config').glob('*.json')):
        config = _json(path)
        rows.append({
            'model': config.get('model', path.stem),
            'selected_threshold': config.get('threshold'),
            'threshold_source': config.get('threshold_source', 'Not recorded'),
            'export_file': config.get('export_file'),
            'training_rows': config.get('training_rows'),
            'training_deaths': config.get('training_deaths')
        })
    return pd.DataFrame(rows)

# Function to write a number with a few decimals, or "undefined" when there is none
def _format_value(value, digits=1):
    if pd.notna(value) and np.isfinite(float(value)):
        return f'{float(value):.{digits}f}'
    return 'undefined'

# Function to write one sentence comparing a measurement between missed and detected deaths
def _measurement_sentence(comparison, column, unit):
    rows = comparison[comparison.variable == column] if not comparison.empty else pd.DataFrame()
    if rows.empty:
        return ''
    row = rows.iloc[0]
    both_measured = (pd.notna(row.failure_n) and pd.notna(row.success_n) and
                     row.failure_n > 0 and row.success_n > 0)
    if not both_measured:
        return ('The missed-death versus detected-death comparison lacks observed '
                'measurements in one group.')
    text = (f'Among test deaths, the observed median was {_format_value(row.failure_median)}'
            f'{unit} in missed cases (FN, n={int(row.failure_n)}) versus '
            f'{_format_value(row.success_median)}{unit} in detected cases '
            f'(TP, n={int(row.success_n)}).')
    if 'q_value_bh' in row and pd.notna(row.q_value_bh):
        text += (f' Exploratory Mann–Whitney p={float(row.p_value):.3g}; '
                 f'BH q={float(row.q_value_bh):.3g}.')
    return text

# Function to write how many deaths were missed in each group of one variable
def _missed_death_rates(group, variable, levels):
    selected = group[group.variable == variable] if not group.empty else pd.DataFrame()
    parts = []
    for level, label in levels:
        rows = selected[selected['group'] == level] if not selected.empty else pd.DataFrame()
        if rows.empty:
            continue
        row = rows.iloc[0]
        deaths = int(row.deaths)
        missed = int(row.fn)
        if not deaths:
            parts.append(f'{label}: no recorded deaths')
        else:
            text = f'{label}: {missed}/{deaths} deaths missed ({missed / deaths:.1%})'
            has_interval = all(key in row and pd.notna(row[key])
                               for key in ['fnr_ci_low', 'fnr_ci_high'])
            if has_interval:
                text += f', 95% CI {row.fnr_ci_low:.1%}–{row.fnr_ci_high:.1%}'
            parts.append(text)
    return '; '.join(parts) + '.' if parts else ''

# Function to write the short summary of where LightGBM (the team's submitted model) misses
# deaths in the test set. The model and the four topics are fixed in advance. They are not
# picked by looking at test performance, p-values or q-values. When a comparison is not
# available it is simply left out; the full tables still hold all the data.
def _clinical_readout(subgroups, comparisons):
    model = 'lgbm'
    if subgroups.empty and comparisons.empty:
        return []
    if not subgroups.empty:
        group = subgroups[(subgroups.model == model) & (subgroups.split == 'test')]
    else:
        group = pd.DataFrame()
    if not comparisons.empty:
        is_selected = ((comparisons.model == model) & (comparisons.split == 'test') &
                       (comparisons.failure_type == 'FN') & (comparisons.success_type == 'TP') &
                       (comparisons.level == 'continuous'))
        comparison = comparisons[is_selected]
    else:
        comparison = pd.DataFrame()
    if group.empty and comparison.empty:
        return []
    readout = []
    for title, column, unit, variable, levels in READOUT_TOPICS:
        text = _measurement_sentence(comparison, column, unit)
        group_text = _missed_death_rates(group, variable, levels)
        if text or group_text:
            readout.append({
                'title': title,
                'text': ' '.join(part for part in [text, group_text] if part)
            })
    return readout

# Function to write one sentence per model about its test result
def _test_findings(metrics):
    findings = []
    if metrics.empty or not {'model', 'split'}.issubset(metrics):
        return findings
    needed = ['fn', 'tp', 'fp', 'tn', 'sensitivity', 'specificity']
    for _, row in metrics.loc[metrics.split == 'test'].iterrows():
        if all(name in row for name in needed):
            deaths = int(row.fn + row.tp)
            survivors = int(row.fp + row.tn)
            if 'threshold' in row and pd.notna(row.threshold):
                operating_point = f'At the frozen threshold {float(row.threshold):.3f}, '
            else:
                operating_point = ''
            findings.append(
                f"{operating_point}{row['model']}: missed {int(row.fn)} of {deaths} deaths; "
                f'sensitivity {row.sensitivity:.1%}. Flagged {int(row.fp)} of {survivors} '
                f'survivors; specificity {row.specificity:.1%}.'
            )
    return findings

# Function to keep the listed columns that a table actually has
def _keep_columns(frame, wanted):
    return frame[[column for column in wanted if column in frame]]

# Function to sort the figures into the report sections they belong to
def _group_figures(figures):
    assets = {}
    for figure in figures:
        stem = figure['name']
        if stem.startswith('cohort '):
            group = 'cohort'
        elif any(token in stem for token in ['roc pr', 'calibration', 'decision curves']):
            group = 'performance'
        else:
            group = 'failures'
        assets.setdefault(group, []).append(figure)
    return assets

# Function to build report.html from the saved outputs of a run. Returns the file's path.
def build_report(run_dir, project_root):
    run_dir = Path(run_dir)
    project_root = Path(project_root)

    # Read the saved tables
    statistics = run_dir / 'statistics'
    metrics = _read_csv(run_dir / 'metrics.csv')
    overview = _read_csv(statistics / 'cohort_overview.csv')
    intervals = _read_csv(statistics / 'test_metric_intervals.csv')
    differences = _read_csv(statistics / 'paired_model_differences.csv')
    subgroups = _read_csv(statistics / 'subgroup_performance.csv')
    comparisons = _read_csv(statistics / 'failure_comparisons.csv')
    numeric = _read_csv(statistics / 'numeric_summary.csv')
    calibration = _read_csv(statistics / 'calibration_bins.csv')
    classification = _read_csv(statistics / 'classification_rate_intervals.csv')
    notes = _json(statistics / 'analysis_notes.json')
    fold_summary, fold_results = _fold_summaries(run_dir)
    selected_configuration = _selected_configurations(run_dir)
    clinical_readout = _clinical_readout(subgroups, comparisons)

    # Was the test speed measured by the isolated benchmark?
    if {'split', 'timing_protocol'}.issubset(metrics):
        test_timing = metrics.loc[metrics.split == 'test', 'timing_protocol']
    else:
        test_timing = pd.Series(dtype=str)
    isolated_timing = (not test_timing.empty and
                       test_timing.eq('isolated first call after artifact loading').all())
    findings = _test_findings(metrics)

    # Choose the rows and columns that are shown
    metric_columns = [column for column in METRIC_COLUMNS if column in metrics]
    metrics_display = metrics[metric_columns] if metric_columns else metrics
    if not subgroups.empty:
        is_shown = (subgroups.split == 'test') & subgroups.variable.isin(SUBGROUP_VARIABLES)
        subgroup_display = _keep_columns(subgroups[is_shown], SUBGROUP_COLUMNS)
    else:
        subgroup_display = subgroups
    if not comparisons.empty:
        on_test = comparisons.split == 'test'
        is_continuous = comparisons.level == 'continuous'
        continuous = _keep_columns(comparisons[on_test & is_continuous].copy(),
                                   CONTINUOUS_COLUMNS)
        categorical = _keep_columns(comparisons[on_test & ~is_continuous].copy(),
                                    CATEGORICAL_COLUMNS)
    else:
        continuous = pd.DataFrame()
        categorical = pd.DataFrame()
    if not numeric.empty:
        numeric = numeric[(numeric.split.isin(['train', 'test'])) & (numeric.outcome == 'All')]

    # Figures and the saved run information
    figures = [_figure(path) for path in sorted((run_dir / 'figures').glob('*.png'))]
    assets = _group_figures(figures)
    audit = _json(run_dir / 'data_audit.json')
    synthetic = 'synthetic' in str(audit.get('dataset', {}).get('provenance', '')).lower()
    manifest = _json(run_dir / 'manifest.json')
    config = _json(run_dir / 'config.json')

    # Say what this run really did: its own folds and repeats, and its own kind of bootstrap
    cross_validation = manifest.get('cross_validation', {})
    if cross_validation.get('folds'):
        validation_label = f"{cross_validation['folds']}-fold validation"
        if cross_validation.get('repeats', 1) > 1:
            repeat_number = cross_validation['analysed_repeat'] + 1
            validation_label += f" (repeat {repeat_number} of {cross_validation['repeats']})"
    else:
        validation_label = 'Cross-validation'
    if 'cluster' in str(notes.get('bootstrap', {}).get('method', '')):
        bootstrap_sentence = ('Paired cluster bootstrap resamples whole patient groups, the '
                              'same ones for every model.')
    else:
        bootstrap_sentence = ('Ordinary paired bootstrap resamples the same test children '
                              'across models.')

    # Fill in the page
    template = Environment(autoescape=True).from_string(TEMPLATE_PATH.read_text(encoding='utf-8'))
    generated = datetime.now(ZoneInfo('America/Vancouver')).strftime('%Y-%m-%d %H:%M %Z')
    rendered = template.render(
        validation_label=validation_label,
        bootstrap_sentence=bootstrap_sentence,
        run_name=run_dir.name,
        generated=generated,
        findings=findings,
        isolated_timing=isolated_timing,
        verification=json.dumps(_json(run_dir / 'verification.json'), indent=2),
        checkpoint=json.dumps(_json(run_dir / 'checkpoint_metadata.json'), indent=2),
        metrics_table=_table(metrics_display),
        overview_table=_table(overview),
        interval_table=_table(intervals, 150),
        classification_table=_table(classification, 150),
        selected_configuration_table=_table(selected_configuration),
        fold_summary_table=_table(fold_summary, 150),
        fold_results_table=_table(fold_results, 150),
        clinical_readout=clinical_readout,
        difference_table=_table(differences, 150),
        subgroup_table=_table(subgroup_display, 1000),
        continuous_table=_table(continuous, 1000),
        categorical_table=_table(categorical, 1000),
        numeric_table=_table(numeric),
        calibration_table=_table(calibration, 100),
        assets=assets,
        literature=_literature(project_root),
        synthetic=synthetic,
        audit=json.dumps(audit, indent=2),
        config=json.dumps(config, indent=2),
        manifest=json.dumps(manifest, indent=2),
        notes=json.dumps(notes, indent=2)
    )
    output = run_dir / 'report.html'
    output.write_text(rendered, encoding='utf-8')
    return output
