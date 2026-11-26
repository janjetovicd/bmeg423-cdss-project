#!/usr/bin/env python3
"""Acquire, strictly align, and verify external mortality datasets."""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
from pathlib import Path
import sys

import pandas as pd

from acquisition import fetch_file, sha256, utc_now, validate_artifact
from catalog import SOURCES
from pipeline import export_prepared, read_reference, verify_profile, write_json

ROOT = Path(__file__).resolve().parent


def initialize_manifest(root: Path) -> dict:
    path = root / "manifest.json"
    manifest = json.loads(path.read_text()) if path.exists() else {"format_version": 1, "datasets": {}}
    for key, source in SOURCES.items():
        entry = manifest["datasets"].setdefault(key, {})
        entry.update({"title": source["title"], "access": source["access"], "reference": source["reference"]})
        if source["access"] != "public":
            entry.update({"status": source["access"], "access_note": source["access_note"]})
            if "repository_inspection_status" in source:
                entry["repository_inspection_status"] = source["repository_inspection_status"]
    return manifest


def save_manifest(root: Path, manifest: dict) -> None:
    manifest["last_updated_utc"] = utc_now()
    write_json(root / "manifest.json", manifest)


def download(args, manifest: dict) -> list[str]:
    errors = []
    jobs = {}
    with ThreadPoolExecutor(max_workers=4) as pool:
        for key in args.datasets:
            source = SOURCES[key]
            entry = manifest["datasets"][key]
            if source["access"] != "public":
                print(f"{key}: pending access — {source['access_note']}", flush=True)
                continue
            previous = {f["name"]: f for f in entry.get("files", [])}
            entry["download_errors"] = []
            for spec in source["files"]:
                future = pool.submit(fetch_file, spec, args.root / key / "raw", previous.get(spec["name"]),
                                     force=args.force, offline=args.offline)
                jobs[future] = (key, spec)
        results = {}
        for future in as_completed(jobs):
            key, spec = jobs[future]
            try:
                result = future.result()
                results.setdefault(key, {})[spec["name"]] = result
                print(f"{key}: {'cached' if result['cached'] else 'downloaded'} {spec['name']} ({result['bytes']:,} bytes)", flush=True)
            except Exception as exc:
                message = f"{key}/{spec['name']}: {exc}"
                manifest["datasets"][key]["download_errors"].append(message)
                errors.append(message)
                print(message, file=sys.stderr, flush=True)
        for key in args.datasets:
            if SOURCES[key]["access"] != "public":
                continue
            entry = manifest["datasets"][key]
            prior = {f["name"]: f for f in entry.get("files", [])}
            prior.update(results.get(key, {}))
            entry["files"] = [prior[spec["name"]] for spec in SOURCES[key]["files"] if spec["name"] in prior]
            entry["status"] = "download_failed" if entry["download_errors"] else "downloaded"
            current = {f["name"]: f["sha256"] for f in entry["files"]}
            for profile in entry.get("profiles", {}).values():
                if profile.get("raw_artifact_sha256") != current:
                    profile["status"] = "stale_input"
            if not entry["download_errors"] and entry.get("profiles"):
                profile_states = [p["status"] for p in entry["profiles"].values()]
                if all(status == "processed" for status in profile_states):
                    entry["status"] = "processed"
                elif any(status == "processed" for status in profile_states):
                    entry["status"] = "partially_processed"
    save_manifest(args.root, manifest)
    return errors


def filter_datasets(args, manifest: dict) -> list[str]:
    # Lazy imports allow acquisition before adapters/dependencies are needed.
    from adapters.adult import prepare_physionet, prepare_support
    from adapters.uganda import prepare_anemia, prepare_early, prepare_infection
    schema = read_reference(args.reference_dir)
    write_json(args.root / "reference_schema.json", schema)
    adapters = {"support2": prepare_support, "uganda_infection": prepare_infection,
                "uganda_anemia": prepare_anemia, "uganda_24h": prepare_early}
    errors = []
    for key in args.datasets:
        entry = manifest["datasets"][key]
        if SOURCES[key]["access"] != "public":
            print(f"{key}: {entry['status']}; authorized raw files and dictionary-backed mapping required", flush=True)
            continue
        try:
            raw = args.root / key / "raw"
            previous = {f["name"]: f for f in entry.get("files", [])}
            inspected = []
            for spec in SOURCES[key]["files"]:
                # Offline validation also admits manually downloaded, pinned public files.
                inspected.append(fetch_file(spec, raw, previous.get(spec["name"]), offline=True))
            entry["files"] = inspected
            if key == "physionet2012":
                profiles = ("admission_00h", "first_observed_48h_stress") if args.physionet_profile == "both" else (args.physionet_profile,)
                prepared = prepare_physionet(raw, profiles=profiles)
            else:
                prepared = [adapters[key](raw)]
            summaries = entry.setdefault("profiles", {})
            fingerprints = {f["name"]: f["sha256"] for f in inspected}
            for old in summaries.values():
                if old.get("raw_artifact_sha256") != fingerprints:
                    old["status"] = "stale_input"
            for result in prepared:
                summary = export_prepared(result, args.root, schema, raw_fingerprints=fingerprints)
                verify_profile(args.root, summary, schema)
                summaries[result.profile] = summary
                print(f"{key}/{result.profile}: {summary['records']:,} rows, {summary['observed_predictors']}/69 predictors observed", flush=True)
            entry["status"] = "partially_processed" if any(p["status"] != "processed" for p in summaries.values()) else "processed"
            entry.pop("filter_error", None)
        except Exception as exc:
            message = f"{key}: {type(exc).__name__}: {exc}"
            entry["status"] = "filter_failed"
            entry["filter_error"] = message
            errors.append(message)
            print(message, file=sys.stderr, flush=True)
        save_manifest(args.root, manifest)
    write_summary(args.root, manifest)
    return errors


def write_summary(root: Path, manifest: dict) -> None:
    rows = []
    for key, entry in manifest["datasets"].items():
        profiles = entry.get("profiles", {})
        if profiles:
            rows.extend({**{k: v for k, v in p.items() if k not in ("artifact_sha256", "raw_artifact_sha256")},
                         "dataset_status": entry["status"]} for p in profiles.values())
        else:
            rows.append({"dataset": key, "profile": "", "status": entry.get("status", "not_downloaded"),
                         "access_note": entry.get("access_note", "")})
    pd.DataFrame(rows).to_csv(root / "summary.csv", index=False)


def verify(args, manifest: dict) -> list[str]:
    schema = read_reference(args.reference_dir)
    errors = []
    for key in args.datasets:
        entry = manifest["datasets"][key]
        if SOURCES[key]["access"] != "public":
            print(f"{key}: expected pending status ({entry['status']})", flush=True)
            continue
        try:
            recorded = {f["name"]: f for f in entry.get("files", [])}
            for spec in SOURCES[key]["files"]:
                path = args.root / key / "raw" / spec["name"]
                validate_artifact(path, spec["kind"])
                if spec["name"] not in recorded or sha256(path) != recorded[spec["name"]]["sha256"]:
                    raise ValueError(f"Integrity fingerprint differs: {path}")
            if not entry.get("profiles") or entry.get("status") != "processed":
                raise ValueError("No successfully processed profiles; run filter first")
            for profile in entry["profiles"].values():
                verify_profile(args.root, profile, schema)
            print(f"{key}: raw integrity, schema, counts, coverage and outcomes verified", flush=True)
        except Exception as exc:
            errors.append(f"{key}: {exc}")
    return errors


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("download", "filter", "all", "verify"))
    parser.add_argument("--dataset", choices=("all", *SOURCES), default="all")
    parser.add_argument("--root", type=Path, default=ROOT.parent / "data" / "external_validation", help="Output/cache root")
    parser.add_argument("--reference-dir", type=Path, default=ROOT.parent / "data" / "BMEG423_CDSS_Assignment_2026")
    parser.add_argument("--physionet-profile", choices=("both", "admission_00h", "first_observed_48h_stress"), default="both")
    parser.add_argument("--force", action="store_true", help="Redownload public raw files")
    parser.add_argument("--offline", action="store_true", help="Use already downloaded public files only")
    args = parser.parse_args(argv)
    if args.force and args.offline:
        parser.error("--force and --offline cannot be combined")
    args.root = args.root.resolve()
    args.reference_dir = args.reference_dir.resolve()
    args.root.mkdir(parents=True, exist_ok=True)
    args.datasets = list(SOURCES) if args.dataset == "all" else [args.dataset]
    manifest = initialize_manifest(args.root)
    save_manifest(args.root, manifest)
    errors = []
    if args.command in ("download", "all"):
        errors.extend(download(args, manifest))
    if args.command in ("filter", "all"):
        errors.extend(filter_datasets(args, manifest))
    if args.command == "verify":
        errors.extend(verify(args, manifest))
    write_summary(args.root, manifest)
    for error in errors:
        print(error, file=sys.stderr)
    return 1 if errors else 0


if __name__ == "__main__":
    raise SystemExit(main())
