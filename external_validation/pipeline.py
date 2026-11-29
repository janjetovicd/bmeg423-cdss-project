"""Reference schema, strict aligned exports, and independent artifact verification."""
from __future__ import annotations

import csv
import json
from pathlib import Path
import tempfile

import numpy as np
import pandas as pd

from acquisition import sha256, utc_now
from catalog import SOURCES
from common import Prepared

ID = "studyid_adm"
TARGET = "inhospital_mortality"


def write_json(path: Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".part")
    temporary.write_text(json.dumps(data, indent=2, allow_nan=False, default=str) + "\n")
    temporary.replace(path)


def read_reference(reference_dir: Path) -> dict:
    data_dir = reference_dir / "Data" if (reference_dir / "Data").is_dir() else reference_dir
    candidates = sorted(data_dir.glob("train*.csv"))
    if len(candidates) != 1:
        raise ValueError(f"Expected one training CSV in {data_dir}, found {len(candidates)}")
    source = candidates[0]
    frame = pd.read_csv(source)
    columns = frame.columns.tolist()
    if len(columns) != 71 or len(set(columns)) != 71 or ID not in columns or TARGET not in columns:
        raise ValueError("Reference must have 69 predictors, studyid_adm and inhospital_mortality")
    predictors = [c for c in columns if c not in (ID, TARGET)]
    numeric = [c for c in predictors if pd.api.types.is_numeric_dtype(frame[c])]
    if len(numeric) != 18:
        raise ValueError(f"Expected 18 reference numeric predictors, found {len(numeric)}")
    for other in sorted(data_dir.glob("*.csv")):
        if pd.read_csv(other, nrows=0).columns.tolist() != columns:
            raise ValueError(f"Reference split has a different column order/schema: {other}")
    categories = {c: sorted(frame[c].dropna().astype(str).unique().tolist())
                  for c in predictors if c not in numeric}
    return {"source": str(source.resolve()), "source_sha256": sha256(source),
            "columns": columns, "predictors": predictors, "numeric_predictors": numeric,
            "categorical_levels": categories,
            "numeric_training_bounds": {c: [float(frame[c].min()), float(frame[c].max())] for c in numeric},
            "notes": ["Header and raw category vocabulary only; no encoder, imputer, or model is fitted.",
                      "hematocrit_gpdl_adm means hematocrit percent, per the assignment dictionary.",
                      "The dictionary describes synthetic data; original cohort independence is unverified."]}


def export_prepared(prepared: Prepared, root: Path, schema: dict, *, raw_fingerprints: dict | None = None) -> dict:
    values = prepared.values.reset_index(drop=True).copy()
    metadata = prepared.metadata.reset_index(drop=True).copy()
    n = len(values)
    if n != len(metadata) or n == 0 or n != SOURCES[prepared.dataset]["rows"]:
        raise ValueError(f"{prepared.dataset}: inconsistent or unexpected row count")
    if values.columns.duplicated().any() or metadata.columns.duplicated().any():
        raise ValueError("Adapter produced duplicate column names")
    unknown = set(values.columns) - set(schema["predictors"]) - {TARGET}
    if unknown:
        raise ValueError(f"Non-reference predictors cannot enter aligned.csv: {sorted(unknown)}")
    if ID not in metadata or metadata[ID].isna().any() or metadata[ID].duplicated().any():
        raise ValueError("Metadata must provide unique, nonmissing study IDs")
    if not metadata[ID].astype(str).str.startswith(prepared.dataset + ":").all():
        raise ValueError("Study IDs must be prefixed with their source dataset")
    if "source_record_id" not in metadata:
        raise ValueError("Metadata must retain source_record_id")
    aligned = pd.DataFrame(index=pd.RangeIndex(n))
    aligned[ID] = metadata[ID].astype(str)
    for column in schema["predictors"]:
        series = values[column] if column in values else pd.Series(np.nan, index=aligned.index)
        if column in schema["numeric_predictors"]:
            series = pd.to_numeric(series, errors="raise").astype(float)
            if np.isinf(series.to_numpy()).any():
                raise ValueError(f"{column}: infinite mapped value")
        else:
            unexpected = series.notna() & ~series.isin(schema["categorical_levels"][column])
            if unexpected.any():
                raise ValueError(f"{column}: adapter produced non-reference categories {series[unexpected].unique()}")
        aligned[column] = series
    outcome = values[TARGET] if TARGET in values else pd.Series(np.nan, index=aligned.index)
    if not outcome.dropna().isin([0, 1]).all():
        raise ValueError("Hospital mortality must be 0, 1, or missing")
    if prepared.dataset == "uganda_24h":
        if outcome.notna().any() or "death_within_24h" not in metadata:
            raise ValueError("24-hour outcomes must not be relabeled as whole-stay mortality")
        source_outcome = metadata["death_within_24h"]
        if source_outcome.isna().any() or not source_outcome.isin([0, 1]).all() or int(source_outcome.sum()) != 16:
            raise ValueError("Expected 16 complete binary 24-hour deaths")
    elif outcome.isna().any() or int(outcome.sum()) != SOURCES[prepared.dataset]["deaths"]:
        raise ValueError("Whole-stay mortality count differs from inspected source")
    aligned[TARGET] = outcome.astype("Int64")
    aligned = aligned.loc[:, schema["columns"]]
    age = aligned["agecalc_adm"]
    metadata["age_missing"] = age.isna()
    metadata["age_outside_6_60_months"] = age.notna() & ((age < 6) | (age > 60))
    metadata["dataset"] = prepared.dataset
    metadata["profile"] = prepared.profile
    metadata["source_outcome_horizon"] = SOURCES[prepared.dataset]["outcome_horizon"]
    coverage = []
    for column in schema["predictors"]:
        rule = prepared.mappings.get(column)
        count = int(aligned[column].notna().sum())
        if count and rule is None:
            raise ValueError(f"{column}: observed predictor lacks documented source mapping")
        coverage.append({"target_feature": column, "status": "mapped" if rule else "unavailable",
                         "nonmissing_n": count, "missing_n": n - count,
                         "coverage_percent": 100 * count / n,
                         "missing_reason": "" if rule else prepared.unmapped.get(column, "Not present in the public source with verified admission definition, units and coding"),
                         **(rule or {})})
    observed = aligned[schema["predictors"]].notna()
    out_of_range = {}
    for column, (lo, hi) in schema["numeric_training_bounds"].items():
        count = int(((aligned[column] < lo) | (aligned[column] > hi)).sum())
        if count:
            out_of_range[column] = count
    summary = {"dataset": prepared.dataset, "profile": prepared.profile, "status": "processed",
               "records": n, "source_deaths": SOURCES[prepared.dataset]["deaths"],
               "source_outcome_horizon": SOURCES[prepared.dataset]["outcome_horizon"],
               "hospital_labels_available": int(outcome.notna().sum()),
               "hospital_deaths": int(outcome.sum()) if outcome.notna().any() else None,
               "observed_predictors": int(observed.any().sum()),
               "entirely_missing_predictors": int((~observed.any()).sum()),
               "median_observed_predictors_per_record": float(observed.sum(axis=1).median()),
               "age_missing": int(age.isna().sum()),
               "age_outside_6_60_months": int(metadata["age_outside_6_60_months"].sum())}
    report = {**summary, "predictor_count": 69, "aligned_column_count": 71,
              "raw_artifact_sha256": raw_fingerprints or {},
              "reference_schema_sha256": schema["source_sha256"],
              "reference_source": schema["source"],
              "source_cohort_independence": "unverified; assignment dictionary describes synthetic data",
              "issues": prepared.issues, "notes": prepared.notes,
              "outside_reference_training_range_counts": out_of_range,
              "range_policy": "Reported only; source rows and finite measurements are retained.",
              "hospital_outcome_mapping": prepared.mappings.get(TARGET),
              "generated_utc": utc_now()}
    destination = root / prepared.dataset / "processed" / prepared.profile
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".export-", dir=destination.parent) as temp:
        stage = Path(temp)
        aligned.to_csv(stage / "aligned.csv", index=False, na_rep="")
        pd.DataFrame(coverage).to_csv(stage / "feature_coverage.csv", index=False, na_rep="")
        metadata.to_csv(stage / "row_metadata.csv", index=False, na_rep="")
        write_json(stage / "quality_report.json", report)
        destination.mkdir(exist_ok=True)
        for file in stage.iterdir():
            file.replace(destination / file.name)
    summary["output_directory"] = str(destination.relative_to(root))
    summary["raw_artifact_sha256"] = raw_fingerprints or {}
    summary["artifact_sha256"] = {name: sha256(destination / name) for name in
                                ("aligned.csv", "feature_coverage.csv", "row_metadata.csv", "quality_report.json")}
    return summary


def verify_profile(root: Path, entry: dict, schema: dict) -> None:
    directory = root / entry["output_directory"]
    for name, fingerprint in entry.get("raw_artifact_sha256", {}).items():
        if sha256(root / entry["dataset"] / "raw" / name) != fingerprint:
            raise ValueError(f"{directory}: raw input {name} changed; regenerate this profile")
    for name, fingerprint in entry.get("artifact_sha256", {}).items():
        if sha256(directory / name) != fingerprint:
            raise ValueError(f"{directory}/{name}: processed artifact fingerprint changed")
    with (directory / "aligned.csv").open(newline="") as stream:
        header = next(csv.reader(stream))
    if header != schema["columns"]:
        raise ValueError(f"{directory}: aligned header mismatch")
    aligned = pd.read_csv(directory / "aligned.csv")
    metadata = pd.read_csv(directory / "row_metadata.csv")
    coverage = pd.read_csv(directory / "feature_coverage.csv")
    report = json.loads((directory / "quality_report.json").read_text())
    if len(aligned) != entry["records"] or len(metadata) != len(aligned):
        raise ValueError(f"{directory}: row count mismatch")
    if aligned[ID].duplicated().any() or aligned[ID].isna().any() or not aligned[ID].equals(metadata[ID]):
        raise ValueError(f"{directory}: IDs are not unique and aligned")
    if coverage["target_feature"].tolist() != schema["predictors"]:
        raise ValueError(f"{directory}: feature coverage does not enumerate the 69 predictors")
    actual = aligned[schema["predictors"]].notna().sum().to_numpy()
    if not np.array_equal(actual, coverage["nonmissing_n"].to_numpy()):
        raise ValueError(f"{directory}: feature coverage counts differ from aligned data")
    outcome = aligned[TARGET]
    if entry["dataset"] == "uganda_24h":
        if outcome.notna().any() or int(metadata["death_within_24h"].sum()) != 16:
            raise ValueError("24-hour endpoint separation failed")
    elif not outcome.isin([0, 1]).all() or int(outcome.sum()) != entry["hospital_deaths"]:
        raise ValueError(f"{directory}: hospital outcomes changed")
    if report["reference_schema_sha256"] != schema["source_sha256"]:
        raise ValueError(f"{directory}: source reference changed since export")
