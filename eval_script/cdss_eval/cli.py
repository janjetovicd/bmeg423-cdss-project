#!/usr/bin/env python
# The command line of the evaluator: python -m cdss_eval <command>
import argparse, json
from pathlib import Path
from .data import DEFAULT_DATA_DIR, PROJECT_ROOT, DatasetSpec, compatibility_report, load_dataset
from .models import MODEL_NAMES, REQUIRED_FEATURES
from .runner import DEFAULT_MODEL_REPO, RunConfig, prepare_run, run_evaluation, write_json

DEFAULT_RUN_DIR = PROJECT_ROOT / 'outputs/course_evaluation'

# Function to rebuild the statistics, figures, HTML report and notebook of a finished run
def _report(run_dir, data_dir=None, bootstrap=2000):
    from .analysis import analyze_run
    from .reporting import build_report
    from make_notebook import create_notebook
    run_dir = Path(run_dir).resolve()
    config = json.loads((run_dir / 'config.json').read_text())

    # Check the run before reporting on it
    if (run_dir / 'status.json').exists():
        from .verification import verify_run
        verify_run(run_dir)
    analyze_run(run_dir, Path(data_dir or config['data_dir']), bootstrap=bootstrap,
                seed=config['seed'])
    report = build_report(run_dir, PROJECT_ROOT)
    notebook = create_notebook(PROJECT_ROOT, run_dir)
    print(f'Report: {report}\nNotebook: {notebook}', flush=True)

# Function to add the options shared by the "run" and "prepare" commands
def _add_run_options(parser):
    parser.add_argument('--data-dir', type=Path, default=DEFAULT_DATA_DIR)
    parser.add_argument('--model-repo', type=Path, default=DEFAULT_MODEL_REPO,
                        help='Repository where the models are trained and exported')
    parser.add_argument('--source-dir', type=Path,
                        help='Code the exports are opened with (default: the model repository)')
    parser.add_argument('--output', type=Path, default=DEFAULT_RUN_DIR)
    parser.add_argument('--models', nargs='+', choices=MODEL_NAMES,
                        help='Default: every model with saved cross-validation predictions')
    parser.add_argument('--dataset-spec', type=Path)
    parser.add_argument('--seed', type=int, default=423, help='Seed of the bootstrap')
    parser.add_argument('--cv-repeat', type=int, default=0,
                        help='Saved cross-validation repeat used for the analysis')
    parser.add_argument('--bootstrap', type=int, default=2000)
    parser.add_argument('--jobs', type=int, default=2)
    parser.add_argument('--timing-repeats', type=int, default=5)

# Function to describe every command and its options
def _build_parser():
    parser = argparse.ArgumentParser(
        description='BMEG 423 CDSS evaluator: raw-data-first nested validation and failure '
                    'analysis'
    )
    sub = parser.add_subparsers(dest='command', required=True)

    command = sub.add_parser('run', help='Evaluate the saved cross-validation predictions and '
                                         'frozen exports of the model repository')
    _add_run_options(command)
    command.add_argument('--skip-report', action='store_true')

    command = sub.add_parser('prepare', help='Audit data and bring in the model repository '
                                             'outputs, without scoring')
    _add_run_options(command)

    command = sub.add_parser('report', help='Rebuild statistics, figures, HTML and notebook '
                                            'from saved frozen predictions')
    command.add_argument('--run-dir', type=Path, default=DEFAULT_RUN_DIR)
    command.add_argument('--data-dir', type=Path)
    command.add_argument('--bootstrap', type=int, default=2000)

    command = sub.add_parser('verify', help='Verify saved record order, completeness, source '
                                            'hashes and official test scores')
    command.add_argument('--run-dir', type=Path, default=DEFAULT_RUN_DIR)

    command = sub.add_parser('benchmark', help='Time frozen artifacts sequentially and update '
                                               'the test speed penalty')
    command.add_argument('--run-dir', type=Path, default=DEFAULT_RUN_DIR)

    command = sub.add_parser('inspect', help='Check a fetched dataset against the course model '
                                             'input and endpoint')
    command.add_argument('input', type=Path)
    command.add_argument('--dataset-spec', type=Path)
    command.add_argument('--output', type=Path)
    command.add_argument('--allow-pickle', action='store_true')

    command = sub.add_parser('predict', help='Score a compatible dataset with a frozen '
                                             'evaluation artifact')
    command.add_argument('--artifact', type=Path, required=True)
    command.add_argument('--input', type=Path, required=True)
    command.add_argument('--output', type=Path, required=True)
    command.add_argument('--dataset-spec', type=Path)
    command.add_argument('--source-dir', type=Path)
    command.add_argument('--allow-pickle', action='store_true')
    return parser

# Function for the "run" and "prepare" commands
def _run_or_prepare(args):
    dataset_spec = str(args.dataset_spec.resolve()) if args.dataset_spec else None
    source_dir = str(args.source_dir.resolve()) if args.source_dir else None
    models = tuple(args.models) if args.models else None
    config = RunConfig(
        data_dir=str(args.data_dir.resolve()), model_repo=str(args.model_repo.resolve()),
        source_dir=source_dir, output_dir=str(args.output.resolve()), models=models,
        seed=args.seed, cv_repeat=args.cv_repeat, bootstrap=args.bootstrap, jobs=args.jobs,
        timing_repeats=args.timing_repeats, dataset_spec=dataset_spec
    )
    if args.command == 'prepare':
        print(prepare_run(config))
        return

    # Score the test set with the frozen exports, then time them, then write the report
    output = run_evaluation(config)
    from .benchmark import benchmark_run
    benchmark_run(output)
    if not args.skip_report:
        _report(output, bootstrap=args.bootstrap)

# Function for the "inspect" and "predict" commands, which work on one data file
def _inspect_or_predict(args):
    spec = DatasetSpec.from_json(args.dataset_spec) if args.dataset_spec else DatasetSpec()
    frame = load_dataset(args.input, spec, allow_pickle=args.allow_pickle)
    report = compatibility_report(frame, REQUIRED_FEATURES, spec=spec)
    if args.command == 'inspect':
        if args.output:
            write_json(args.output, report)
        print(json.dumps(report, indent=2))
        return

    # Predict with a saved model, but only for data that has everything the model needs
    if not report['compatible']:
        raise ValueError(f'Frozen course model input is incompatible: {report}')
    from .scoring import load_scoring_artifact
    from .runner import prediction_table
    predictor = load_scoring_artifact(args.artifact, args.source_dir)
    probability = predictor.predict_proba(frame)
    outcomes = frame[spec.target].to_numpy(dtype=float)
    result = prediction_table(frame, 'external', outcomes, probability, predictor.threshold)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    result.to_csv(args.output, index=False)
    predictor.close()
    print(args.output)

def main(argv=None):
    args = _build_parser().parse_args(argv)
    if args.command in ('run', 'prepare'):
        _run_or_prepare(args)
    elif args.command == 'report':
        _report(args.run_dir, args.data_dir, args.bootstrap)
    elif args.command == 'verify':
        from .verification import verify_run
        print(json.dumps(verify_run(args.run_dir), indent=2))
    elif args.command == 'benchmark':
        from .benchmark import benchmark_run
        benchmark_run(args.run_dir)
    elif args.command in ('inspect', 'predict'):
        _inspect_or_predict(args)

if __name__ == '__main__':
    main()
