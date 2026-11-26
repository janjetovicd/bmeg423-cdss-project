"""Measure one held-out training fold and overlay its speed on saved CV scores.

Each model runs in a fresh process. The primary measurement is its first raw
validation scoring call after fitting; warm repeats are separate diagnostics.
Saved predictions and thresholds are reused for the score overlays, without
refitting the original inner CV models or changing their probability metrics.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import subprocess
import sys


ROOT = Path(__file__).resolve().parent
MODEL_NAMES = ("lr", "lgbm", "tabpfn_1", "tabpfn_2")
TRAIN_FILENAME = "train_2026-11-11.csv"
PRE_OPTIONS = {"impute": True, "add_features": True}
TIMING_APPLICATION = (
    "One separately fitted repeat-0/fold-0 first-call benchmark, applied uniformly "
    "to every saved OOF repeat and fold; the original CV fits were not timed."
)


def _sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _write_json(path, value):
    Path(path).write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")


def _versions(name):
    names = ["numpy", "pandas", "scikit-learn"]
    names += ["torch", "tabpfn"] if name.startswith("tabpfn") else ["lightgbm"]
    result = {}
    for package in names:
        try:
            result[package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            result[package] = None
    return result


def _source_path(name):
    filename = "tabpfn_oof.csv" if name.startswith("tabpfn") else "model_oof.csv"
    return ROOT / "cv_results" / filename


def _canonical_ids(values):
    import pandas as pd

    result = []
    for value in values:
        if pd.isna(value):
            raise ValueError("Training/OOF record IDs must not be missing")
        text = str(value).strip()
        try:
            number = float(text)
            if number.is_integer():
                text = str(int(number))
        except (ValueError, OverflowError):
            pass
        result.append(text)
    if len(set(result)) != len(result):
        raise ValueError("Training/OOF record IDs must be unique within each model repeat")
    return result


def _load_training(data_dir):
    import numpy as np
    import pandas as pd

    path = Path(data_dir).expanduser().resolve() / TRAIN_FILENAME
    if not path.is_file():
        raise FileNotFoundError(
            f"Training CSV not found: {path}. Supply --data-dir or BMEG423_DATA."
        )
    raw = pd.read_csv(path)
    required = {"studyid_adm", "inhospital_mortality"}
    if not required.issubset(raw.columns):
        raise ValueError(f"Training CSV requires {sorted(required)}")
    y = pd.to_numeric(raw["inhospital_mortality"], errors="raise").to_numpy()
    if not np.isin(y, [0, 1]).all():
        raise ValueError("Training mortality labels must be nonmissing binary values")
    _canonical_ids(raw["studyid_adm"])
    return raw, y.astype(int), path


def _saved_oof(name, raw, y):
    import numpy as np
    import pandas as pd

    path = _source_path(name)
    if not path.is_file():
        return None
    frame = pd.read_csv(path)
    required = {"model", "repeat", "fold", "studyid_adm", "y", "p", "threshold"}
    if not required.issubset(frame.columns):
        raise ValueError(f"{path} is missing required OOF columns")
    frame = frame.loc[frame["model"] == name].copy()
    if frame.empty:
        return None
    ids = _canonical_ids(raw["studyid_adm"])
    labels = dict(zip(ids, y))
    for repeat, rows in frame.groupby("repeat", sort=True):
        row_ids = _canonical_ids(rows["studyid_adm"])
        if set(row_ids) != set(ids):
            raise ValueError(f"{name} repeat {repeat}: OOF IDs differ from training data")
        if not np.array_equal(rows["y"].to_numpy(), [labels[key] for key in row_ids]):
            raise ValueError(f"{name} repeat {repeat}: OOF labels differ from training data")
        probabilities = rows["p"].to_numpy(dtype=float)
        thresholds = rows["threshold"].to_numpy(dtype=float)
        if not np.isfinite(probabilities).all() or not ((probabilities >= 0) & (probabilities <= 1)).all():
            raise ValueError(f"{name}: invalid saved probabilities")
        if not np.isfinite(thresholds).all() or not ((thresholds > 0) & (thresholds < 1)).all():
            raise ValueError(f"{name}: invalid saved thresholds")
        if "inference_speed" in rows:
            speeds = rows["inference_speed"].to_numpy(dtype=float)
            if not np.isfinite(speeds).all() or (speeds < 0).any():
                raise ValueError(f"{name}: invalid saved inference speeds")
        if set(rows["fold"]) != set(range(5)):
            raise ValueError(f"{name}: saved OOF does not contain exactly five folds")
        if (rows.groupby("fold")["threshold"].nunique() != 1).any():
            raise ValueError(f"{name}: a saved fold has more than one selected threshold")
        if "prediction" in rows and not np.array_equal(
            rows["prediction"].to_numpy(), probabilities >= thresholds
        ):
            raise ValueError(f"{name}: saved decisions disagree with probabilities/thresholds")
    return frame


def _make_model(name, openmp_library=None):
    if name in {"lr", "lgbm"}:
        if openmp_library is not None:
            import ctypes

            ctypes.CDLL(str(Path(openmp_library).resolve()), mode=ctypes.RTLD_GLOBAL)
        from models import MODELS

        return MODELS[name]()
    import torch
    from tabpfn import TabPFNClassifier
    from tabpfn.constants import ModelVersion

    torch.set_num_threads(4)
    return TabPFNClassifier.create_default_for_version(
        ModelVersion.V2,
        device="cpu",
        n_estimators=int(name.rsplit("_", 1)[1]),
        random_state=0,
        ignore_pretraining_limits=True,
    )


def _worker(args):
    import platform
    import numpy as np
    from optimization import benchmark_training_fold

    name = args.worker
    raw, y, data_path = _load_training(args.data_dir)
    saved = _saved_oof(name, raw, y)
    chosen = None if saved is None else saved.loc[(saved["repeat"] == 0) & (saved["fold"] == 0)]
    if chosen is not None and chosen.empty:
        raise ValueError(f"{name}: matching OOF exists but repeat-0/fold-0 is absent")
    threshold = 0.5 if chosen is None else float(chosen["threshold"].iloc[0])
    options = {**PRE_OPTIONS, "add_risk_scores": False, "fill_risk_scores": False}
    result = benchmark_training_fold(
        _make_model(name, args.openmp_library), raw, y, pre_options=options,
        n_splits=5, seed=0, fold=0, timing_repeats=args.timing_repeats,
        threshold=threshold,
    )
    validation = np.asarray(result["validation_indices"], dtype=int)
    train_indices = np.asarray(result["train_indices"], dtype=int)
    probabilities = np.asarray(result["probabilities"], dtype=float)
    if (len(set(validation) & set(train_indices)) or
        set(validation) | set(train_indices) != set(range(len(raw))) or
        len(validation) != result["n_validation"] or
        len(train_indices) != result["n_train"]):
        raise ValueError("Benchmark helper returned invalid train/validation partitions")
    if probabilities.shape != (len(validation),) or not np.isfinite(probabilities).all():
        raise ValueError("Benchmark helper returned invalid held-out probabilities")
    verification = {"available": chosen is not None}
    if chosen is not None:
        reference_ids = _canonical_ids(chosen["studyid_adm"])
        actual_ids = _canonical_ids(raw.iloc[validation]["studyid_adm"])
        if set(reference_ids) != set(actual_ids):
            raise ValueError(f"{name}: reconstructed validation IDs differ from saved fold")
        mapping = dict(zip(reference_ids, chosen["p"].to_numpy(dtype=float)))
        reference = np.asarray([mapping[key] for key in actual_ids])
        max_delta = float(np.max(np.abs(probabilities - reference)))
        if not np.allclose(probabilities, reference, atol=1e-4, rtol=0):
            raise ValueError(f"{name}: predictions differ from saved OOF; maximum delta={max_delta:.6g}")
        verification.update(
            source=str(_source_path(name)), source_sha256=_sha256(_source_path(name)),
            n_validation=len(validation), max_probability_delta=max_delta,
            tolerance_absolute=1e-4,
            decision_agreement=float(np.mean((probabilities >= threshold) == (reference >= threshold))),
        )
    result.update(
        model=name, benchmark_repeat=0, benchmark_fold=0, threshold=threshold,
        threshold_source="saved training-selected OOF fold threshold" if chosen is not None else "fixed 0.5; matching saved OOF unavailable",
        data_file=str(data_path), data_sha256=_sha256(data_path),
        n_training_records=len(raw), training_deaths=int(y.sum()),
        pre_options=options, oof_verification=verification,
        versions=_versions(name), recorded_utc=datetime.now(timezone.utc).isoformat(),
        hardware={"platform": platform.platform(), "machine": platform.machine(), "logical_cpu_count": os.cpu_count()},
        process_isolation=True, machine_workload_isolation=False,
        thread_environment={key: os.environ.get(key) for key in (
            "OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS",
        )},
        timing_application=TIMING_APPLICATION,
        source_sha256={str(path.relative_to(ROOT)): _sha256(path) for path in [
            ROOT / "optimization.py", ROOT / "models.py",
            ROOT / "python_modelBuilding/preprocessor.py", Path(__file__).resolve(),
        ]},
    )
    _write_json(args.output / f"{name}.json", result)
    print(f"{name}: first call {result['inference_speed']:.9f}s/patient; saved-OOF verification {verification}", flush=True)


def _overlays(results, raw, y, output):
    import numpy as np
    import pandas as pd
    from optimization import weighted_score

    repeats, folds, summaries = [], [], []
    metric_keys = ("weighted", "AUC", "AUPRC", "F1", "NetBenefit", "ECE", "thresh")
    for result in results:
        name, speed = result["model"], float(result["inference_speed"])
        if not np.isfinite(speed) or speed < 0:
            raise ValueError(f"{name}: benchmark inference speed must be finite and nonnegative")
        saved = _saved_oof(name, raw, y)
        if saved is None:
            continue
        model_repeats = []
        for repeat, rows in saved.groupby("repeat", sort=True):
            def score(part):
                labels = part["y"].to_numpy(dtype=int)
                probability = part["p"].to_numpy(dtype=float)
                threshold = part["threshold"].to_numpy(dtype=float)
                original_speed = float(part["inference_speed"].mean()) if "inference_speed" in part else 0.0
                zero = weighted_score(labels, probability, threshold, inference_speed=0.0)
                original = weighted_score(labels, probability, threshold, inference_speed=original_speed)
                timed = weighted_score(labels, probability, threshold, inference_speed=speed)
                if not np.isclose(timed["weighted"], zero["weighted"] - (25 / 1.8) * speed, atol=1e-12):
                    raise ValueError("Weighted score does not match the instructor speed penalty")
                return {**timed, "weighted_without_speed": zero["weighted"],
                        "weighted_original": original["weighted"], "inference_speed_original": original_speed,
                        "inference_speed": speed, "speed_application": TIMING_APPLICATION}
            row = {"model": name, "repeat": int(repeat), **score(rows)}
            repeats.append(row)
            model_repeats.append(row)
            for fold, part in rows.groupby("fold", sort=True):
                folds.append({"model": name, "repeat": int(repeat), "fold": int(fold), **score(part)})
        summary = {"model": name, "n_repeats": len(model_repeats), "inference_speed": speed,
                   "speed_application": TIMING_APPLICATION}
        for key in (*metric_keys, "weighted_without_speed", "weighted_original", "inference_speed_original"):
            values = [row[key] for row in model_repeats]
            summary[f"{key}_mean"] = float(np.mean(values))
            summary[f"{key}_std"] = float(np.std(values, ddof=0))
        source_summary = ROOT / "cv_results" / ("tabpfn_summary.csv" if name.startswith("tabpfn") else "model_summary.csv")
        if source_summary.is_file():
            old = pd.read_csv(source_summary, index_col=0)
            if name in old.index:
                for key in metric_keys:
                    for suffix in ("mean", "std"):
                        fresh_key = f"{'weighted_original' if key == 'weighted' else key}_{suffix}"
                        if not np.isclose(summary[fresh_key], float(old.loc[name, f"{key}_{suffix}"]), atol=1e-10, rtol=0):
                            raise ValueError(f"{name}: saved summary does not match saved OOF ({key}_{suffix})")
        summaries.append(summary)
    for filename, rows in [
        ("repeat_scores_speed_included.csv", repeats),
        ("fold_scores_speed_included.csv", folds),
        ("summary_speed_included.csv", summaries),
    ]:
        pd.DataFrame(rows).to_csv(output / filename, index=False)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path(os.environ.get("BMEG423_DATA", str(ROOT / "data"))))
    parser.add_argument("--output", type=Path, default=ROOT / "cv_results/training_fold_benchmark")
    parser.add_argument("--models", nargs="+", default=list(MODEL_NAMES))
    parser.add_argument("--timing-repeats", type=int, default=5)
    parser.add_argument("--openmp-library", type=Path, help="Explicit native OpenMP library to preload for LR/LightGBM workers only")
    parser.add_argument("--worker", choices=MODEL_NAMES, help=argparse.SUPPRESS)
    args = parser.parse_args(argv)
    if args.timing_repeats < 1:
        parser.error("--timing-repeats must be positive")
    args.models = [name for item in args.models for name in item.split(",")]
    if any(name not in MODEL_NAMES for name in args.models) or len(set(args.models)) != len(args.models):
        parser.error(f"--models must contain unique names from {', '.join(MODEL_NAMES)}")
    args.data_dir = args.data_dir.expanduser().resolve()
    args.output = args.output.expanduser().resolve()
    if args.openmp_library is not None:
        args.openmp_library = args.openmp_library.expanduser().resolve()
    args.output.mkdir(parents=True, exist_ok=True)
    if args.worker:
        _worker(args)
        return
    raw, y, data_path = _load_training(args.data_dir)
    results = []
    for name in args.models:
        log_path = args.output / f"{name}.log"
        print(f"Benchmarking {name} in an isolated process", flush=True)
        with log_path.open("w") as log:
            command = [
                sys.executable, "-u", str(Path(__file__).resolve()),
                "--worker", name, "--data-dir", str(args.data_dir.resolve()),
                "--output", str(args.output), "--timing-repeats", str(args.timing_repeats),
            ]
            if args.openmp_library is not None:
                command.extend(["--openmp-library", str(args.openmp_library.resolve())])
            completed = subprocess.run(command, env=os.environ.copy(), stdout=log, stderr=subprocess.STDOUT)
        if completed.returncode:
            raise RuntimeError(f"{name} benchmark failed; see {log_path}")
        results.append(json.loads((args.output / f"{name}.json").read_text()))
    import pandas as pd

    speed_rows = [{key: result[key] for key in [
        "model", "n_train", "n_validation", "inference_speed",
        "first_call_seconds_per_patient", "median_warm_seconds_per_patient",
        "timing_scope", "timing_application",
    ]} for result in results]
    pd.DataFrame(speed_rows).to_csv(args.output / "speed.csv", index=False)
    _overlays(results, raw, y, args.output)
    _write_json(args.output / "manifest.json", {
        "training_file": str(data_path), "training_sha256": _sha256(data_path),
        "models": args.models, "timing_application": TIMING_APPLICATION,
        "primary_timing": "first held-out raw-input scoring call after fit; fit/load excluded",
        "warm_timing": "median of prespecified diagnostic repeats; not substituted into primary score",
        "permutation_tests_updated": False,
        "permutation_note": "Existing p-values describe fixed predictive OOF comparisons; latency-adjusted score differences are descriptive.",
        "original_oof_and_summary_files_modified": False,
    })
    print(f"Saved speed and timing-included score overlays to {args.output}", flush=True)


if __name__ == "__main__":
    try:
        main()
    except (ValueError, RuntimeError, FileNotFoundError, ImportError) as error:
        raise SystemExit(str(error)) from None
