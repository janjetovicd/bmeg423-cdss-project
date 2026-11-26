"""Download original public artifacts without rewriting them."""
from __future__ import annotations

from datetime import datetime, timezone
import hashlib
from pathlib import Path
import time
from urllib.parse import urlparse

import requests


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def validate_artifact(path: Path, kind: str) -> None:
    with path.open("rb") as stream:
        head = stream.read(512)
    signatures = {"zip": b"PK", "xlsx": b"PK", "xls": bytes.fromhex("d0cf11e0"),
                  "tar.gz": bytes.fromhex("1f8b")}
    if kind in signatures and not head.startswith(signatures[kind]):
        raise ValueError(f"{path.name}: wrong file signature for {kind}; possible HTML/error response")
    if kind == "dta" and (len(head) < 100 or head.lstrip().lower().startswith((b"<!doctype", b"<html"))):
        raise ValueError(f"{path.name}: invalid Stata payload")
    if kind == "outcomes" and not head.startswith(b"RecordID,SAPS-I,SOFA,"):
        raise ValueError(f"{path.name}: unexpected outcome-file header")


def fetch_file(spec: dict, raw_dir: Path, previous: dict | None = None, *, force: bool = False,
               offline: bool = False) -> dict:
    raw_dir.mkdir(parents=True, exist_ok=True)
    path = raw_dir / spec["name"]
    previous = previous or {}
    if path.is_file() and not force:
        validate_artifact(path, spec["kind"])
        fingerprint = sha256(path)
        expected = spec.get("sha256") or previous.get("sha256")
        if expected and expected != fingerprint:
            raise ValueError(f"{path}: cached SHA-256 differs; inspect it or use --force to redownload")
        return {**previous, "name": spec["name"], "source_url": spec["url"],
                "bytes": path.stat().st_size, "sha256": fingerprint,
                "fingerprint_provenance": "locally computed; planning-time fingerprint checked" if spec.get("sha256") else "locally computed; no publisher checksum available",
                "last_checked_utc": utc_now(), "cached": True}
    if offline:
        raise FileNotFoundError(f"Offline cache missing: {path}")
    partial = path.with_name(path.name + ".part")
    for attempt in range(3):
        try:
            with requests.get(spec["url"], stream=True, timeout=(15, 90),
                              headers={"User-Agent": "BMEG423-external-validation/1.0 (research data preparation)"}) as response:
                response.raise_for_status()
                resolved_host = urlparse(response.url).hostname
                with partial.open("wb") as stream:
                    for chunk in response.iter_content(1024 * 1024):
                        stream.write(chunk)
            validate_artifact(partial, spec["kind"])
            fingerprint = sha256(partial)
            if spec.get("sha256") and fingerprint != spec["sha256"]:
                raise ValueError(f"{spec['name']}: source contents differ from the inspected artifact")
            partial.replace(path)
            return {"name": spec["name"], "source_url": spec["url"],
                    "resolved_host": resolved_host, "bytes": path.stat().st_size,
                    "sha256": fingerprint, "retrieved_utc": utc_now(), "cached": False,
                    "fingerprint_provenance": "locally computed; planning-time fingerprint checked" if spec.get("sha256") else "locally computed; no publisher checksum available"}
        except (requests.RequestException, OSError, ValueError):
            partial.unlink(missing_ok=True)
            if attempt == 2:
                raise
            time.sleep(attempt + 1)
    raise AssertionError("unreachable")
