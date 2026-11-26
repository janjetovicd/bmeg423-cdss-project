"""Shared, deliberately unfitted data-adaptation helpers."""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
import re

import numpy as np
import pandas as pd


@dataclass
class Prepared:
    dataset: str
    profile: str
    values: pd.DataFrame
    metadata: pd.DataFrame
    mappings: dict[str, dict]
    issues: list[dict] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)
    unmapped: dict[str, str] = field(default_factory=dict)


def parse_numeric(series: pd.Series, issues: list[dict], field: str, *,
                  sentinels: tuple = (), allow_percent_annotation: bool = False) -> pd.Series:
    """Parse exact numbers; never repair ambiguous handwriting or strip arbitrary text."""
    text = series.astype("string").str.strip()
    missing = text.isna() | text.str.lower().isin(["", "na", "nan", "unknown", "n/a", "."])
    cleaned = text.copy()
    if allow_percent_annotation:
        pattern = r"^([+-]?(?:\d+(?:\.\d*)?|\.\d+))\s*%(?:\s+off\s+oxygen)?$"
        matches = text.str.extract(pattern, flags=re.IGNORECASE, expand=False)
        annotated = matches.notna()
        cleaned = cleaned.where(~annotated, matches)
        if annotated.any():
            issues.append({"kind": "explicit_percent_annotation", "field": field,
                           "count": int(annotated.sum()),
                           "examples": text[annotated].drop_duplicates().head(5).tolist()})
    result = pd.to_numeric(cleaned, errors="coerce").astype(float)
    invalid = ~missing & (result.isna() | ~np.isfinite(result))
    if invalid.any():
        issues.append({"kind": "invalid_numeric", "field": field,
                       "count": int(invalid.sum()),
                       "examples": text[invalid].drop_duplicates().head(5).tolist()})
    result = result.mask(missing | ~np.isfinite(result))
    if sentinels:
        mask = result.isin(sentinels)
        if mask.any():
            issues.append({"kind": "missing_sentinel", "field": field,
                           "count": int(mask.sum()), "sentinels": list(sentinels)})
        result = result.mask(mask)
    return result


def parse_category(series: pd.Series, mapping: dict, issues: list[dict], field: str) -> pd.Series:
    """Only explicitly enumerated labels can become a canonical category."""
    def key(value):
        if pd.isna(value):
            return None
        if isinstance(value, (int, float, np.integer, np.floating)):
            return str(int(value)) if float(value).is_integer() else str(value)
        return str(value).strip().casefold()
    keys = series.map(key)
    lookup = {key(k): v for k, v in mapping.items()}
    missing = keys.isna() | keys.isin(["", "na", "nan", "unknown", "n/a", ".", "dk"])
    unknown = ~missing & ~keys.isin(lookup)
    if unknown.any():
        issues.append({"kind": "unmapped_category", "field": field,
                       "count": int(unknown.sum()),
                       "examples": series[unknown].astype(str).drop_duplicates().head(8).tolist()})
    return keys.map(lookup).where(~missing, np.nan)


def mapping(source_field: str, conversion: str, evidence: str, *,
            timing: str, unit: str = "", note: str = "") -> dict:
    return {"source_field": source_field, "conversion": conversion,
            "evidence_url": evidence, "timing": timing, "target_unit": unit,
            "note": note}


def require_columns(frame: pd.DataFrame, columns: list[str], source: str) -> None:
    missing = sorted(set(columns) - set(frame.columns))
    if missing:
        raise ValueError(f"{source}: required source columns missing: {missing}")


def assert_cohort(frame: pd.DataFrame, outcome: pd.Series, n: int, deaths: int, source: str) -> None:
    if len(frame) != n:
        raise ValueError(f"{source}: expected {n} records, received {len(frame)}; inspect source drift")
    if outcome.isna().any() or not outcome.isin([0, 1]).all() or int(outcome.sum()) != deaths:
        raise ValueError(f"{source}: expected complete binary outcome with {deaths} deaths")
