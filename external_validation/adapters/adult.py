"""Conservative adult stress-test adapters; these functions never fit a model."""
from __future__ import annotations

from collections import Counter
import csv
from dataclasses import dataclass
import io
import math
from pathlib import Path
import re
import tarfile
from typing import TextIO
import zipfile

import numpy as np
import pandas as pd

from common import Prepared, assert_cohort, mapping, parse_category, parse_numeric


SUPPORT_EVIDENCE = "https://hbiostat.org/data/repo/csupport2"
PHYSIO_EVIDENCE = "https://physionet.org/content/challenge-2012/1.0.0/"
SUPPORT_COHORT = (9105, 2360)
SUPPORT_HEADER = (
    "age,death,sex,hospdead,slos,d.time,dzgroup,dzclass,num.co,edu,income,scoma,"
    "charges,totcst,totmcst,avtisst,race,sps,aps,surv2m,surv6m,hday,diabetes,"
    "dementia,ca,prg2m,prg6m,dnr,dnrday,meanbp,wblc,hrt,resp,temp,pafi,alb,"
    "bili,crea,sod,ph,glucose,bun,urine,adlp,adls,sfdm2,adlsc"
).split(",")

# No temperature-site, saturation-method, coma-scale, or BP-modality proxies.
PHYSIO_FIELDS = {
    "Age": ("agecalc_adm", 12.0, "months"),
    "Gender": ("sex_adm", 1.0, ""),
    "Height": ("height_cm_adm", 1.0, "cm"),
    "Weight": ("weight_kg_adm", 1.0, "kg"),
    "HR": ("hr_bpm_adm", 1.0, "beats/min"),
    "RespRate": ("rr_brpm_app_adm", 1.0, "breaths/min"),
    "NISysABP": ("sysbp_mmhg_adm", 1.0, "mmHg"),
    "NIDiasABP": ("diasbp_mmhg_adm", 1.0, "mmHg"),
    "HCT": ("hematocrit_gpdl_adm", 1.0, "%"),
    "Glucose": ("glucose_mmolpl_adm", 1.0 / 18.0182, "mmol/L"),
    "Lactate": ("lactate_mmolpl_adm", 1.0, "mmol/L"),
}
PHYSIO_KNOWN_PARAMETERS = set(PHYSIO_FIELDS) | set(
    "RecordID ICUType Albumin ALP ALT AST Bilirubin BUN Cholesterol Creatinine "
    "DiasABP FiO2 GCS HCO3 K Mg MAP MechVent Na NIMAP PaCO2 PaO2 pH Platelets "
    "SaO2 SysABP Temp TropI TropT TroponinI TroponinT Urine WBC".split()
)
PHYSIO_PROFILES = ("admission_00h", "first_observed_48h_stress")
PHYSIO_COHORTS = {"a": (4000, 554), "b": (4000, 568), "c": (4000, 585)}
_TIMESTAMP = re.compile(r"^(\d+):([0-5]\d)$")


def _read_support(raw_dir: Path) -> pd.DataFrame:
    """Account explicitly for the upstream CSV's omitted leading ID header."""
    with zipfile.ZipFile(raw_dir / "support2csv.zip") as archive:
        if "support2.csv" not in archive.namelist():
            raise ValueError("SUPPORT2: support2.csv missing from archive")
        with archive.open("support2.csv") as binary:
            reader = csv.reader(io.TextIOWrapper(binary, encoding="utf-8-sig", newline=""))
            header = next(reader, None)
            if header != SUPPORT_HEADER:
                raise ValueError("SUPPORT2: unexpected 47-field source header; inspect source drift")
            rows = []
            for line, row in enumerate(reader, start=2):
                if len(row) != len(SUPPORT_HEADER) + 1:
                    raise ValueError(f"SUPPORT2: expected 48 cells at CSV line {line}, got {len(row)}")
                rows.append([value.strip() for value in row])
    frame = pd.DataFrame(rows, columns=["source_row_id", *SUPPORT_HEADER])
    ids = frame["source_row_id"]
    if not ids.str.fullmatch(r"\d+").all() or ids.duplicated().any():
        raise ValueError("SUPPORT2: leading source IDs must be nonmissing unique integers")
    # Integer normalization must not introduce collisions such as 01 versus 1.
    normalized = ids.map(int)
    if normalized.duplicated().any():
        raise ValueError("SUPPORT2: leading source IDs collide after integer normalization")
    frame["source_row_id"] = normalized.astype(str)
    return frame


def prepare_support(raw_dir: Path) -> Prepared:
    frame = _read_support(Path(raw_dir))
    issues = [{"kind": "upstream_header_repaired", "count": int(len(frame)),
               "detail": "Prepended source_row_id to the original 47-field header; rows have 48 cells."}]
    outcome = parse_numeric(frame["hospdead"], issues, "hospdead")
    assert_cohort(frame, outcome, *SUPPORT_COHORT, "SUPPORT2")
    values = pd.DataFrame({
        "agecalc_adm": parse_numeric(frame["age"], issues, "age") * 12.0,
        "sex_adm": parse_category(frame["sex"], {"male": "Male", "female": "Female"}, issues, "sex"),
        "hr_bpm_adm": parse_numeric(frame["hrt"], issues, "hrt"),
        "rr_brpm_app_adm": parse_numeric(frame["resp"], issues, "resp"),
        "inhospital_mortality": outcome.astype(int),
    }).reset_index(drop=True)
    metadata = pd.DataFrame({
        "studyid_adm": "support2:" + frame["source_row_id"],
        "source_record_id": frame["source_row_id"],
        "source_study_entry_hospital_day": parse_numeric(frame["hday"], issues, "hday"),
        "source_physiology_study_day": 3,
    }).reset_index(drop=True)
    maps = {
        "agecalc_adm": mapping("age", "years * 12", SUPPORT_EVIDENCE,
                               timing="study enrollment", unit="months"),
        "sex_adm": mapping("sex", "male -> Male; female -> Female", SUPPORT_EVIDENCE,
                           timing="study enrollment"),
        "hr_bpm_adm": mapping("hrt", "identity", SUPPORT_EVIDENCE,
                              timing="study day 3", unit="beats/min"),
        "rr_brpm_app_adm": mapping("resp", "identity", SUPPORT_EVIDENCE,
                                   timing="study day 3", unit="breaths/min"),
        "inhospital_mortality": mapping("hospdead", "0=survived; 1=died in hospital", SUPPORT_EVIDENCE,
                                        timing="hospital outcome"),
    }
    return Prepared(
        "support2", "day3_adult_stress", values, metadata, maps, issues,
        notes=[
            "Adult US seriously ill cohort; use only as a population/measurement-timing stress test.",
            "Physiology was measured on study day 3, which is not necessarily hospital day 3.",
            "No imputation, clipping, fitting, resampling, patient filtering, or scoring is performed.",
        ],
        unmapped={
            "temp_c_adm": "Source temperature is Celsius, but an axillary measurement site is not documented.",
            "glucose_mmolpl_adm": "Source glucose unit is not documented in the verified official dictionary.",
            "sysbp_mmhg_adm": "Only mean arterial pressure is supplied; it is not systolic pressure.",
            "diasbp_mmhg_adm": "Only mean arterial pressure is supplied; it is not diastolic pressure.",
            "spo2site1_pc_oxi_adm": "PaO2/FiO2 is not a pulse oximetry saturation measurement.",
            "spo2site2_pc_oxi_adm": "PaO2/FiO2 is not a second pulse oximetry saturation measurement.",
            **{field: "SUPPORT coma score cannot supply separate Blantyre coma-scale components."
               for field in ("bcseye_adm", "bcsmotor_adm", "bcsverbal_adm")},
        },
    )


class _Diagnostics:
    """Bounded, JSON-safe diagnostics even for millions of source observations."""
    def __init__(self):
        self.counts: Counter = Counter()
        self.examples: dict[tuple, list[str]] = {}

    def add(self, kind: str, field: str, example: str) -> None:
        key = (kind, field)
        self.counts[key] += 1
        examples = self.examples.setdefault(key, [])
        if len(examples) < 5 and example not in examples:
            examples.append(str(example))

    def issues(self) -> list[dict]:
        return [{"kind": kind, "field": field, "count": int(count),
                 "examples": self.examples[(kind, field)]}
                for (kind, field), count in sorted(self.counts.items())]


@dataclass
class _Selected:
    minute: int
    value: float
    conflict: bool = False


def _select_record(stream: TextIO, expected_id: str,
                   diagnostics: _Diagnostics) -> dict[str, _Selected]:
    """Retain the earliest eligible timestamp and identify conflicting ties."""
    reader = csv.reader(stream)
    if next(reader, None) != ["Time", "Parameter", "Value"]:
        raise ValueError(f"PhysioNet {expected_id}: unexpected patient CSV header")
    selected: dict[str, _Selected] = {}
    record_ids = set()
    for row in reader:
        if len(row) != 3:
            diagnostics.add("malformed_source_row", "row", expected_id)
            continue
        raw_time, parameter, raw_value = (cell.strip() for cell in row)
        if not parameter:
            diagnostics.add("blank_source_parameter", "Parameter", expected_id)
            continue
        if parameter not in PHYSIO_KNOWN_PARAMETERS:
            diagnostics.add("unknown_source_parameter", parameter, expected_id)
            continue
        if parameter not in PHYSIO_FIELDS and parameter != "RecordID":
            continue
        match = _TIMESTAMP.fullmatch(raw_time)
        if not match:
            diagnostics.add("invalid_timestamp", parameter, f"{expected_id}: {raw_time}")
            continue
        minute = int(match[1]) * 60 + int(match[2])
        if minute > 48 * 60:
            diagnostics.add("outside_48h_window", parameter, expected_id)
            continue
        try:
            number = float(raw_value)
        except ValueError:
            diagnostics.add("invalid_numeric", parameter, f"{expected_id}: {raw_value}")
            continue
        if number == -1:
            diagnostics.add("missing_sentinel", parameter, expected_id)
            continue
        if not math.isfinite(number) or number < 0:
            diagnostics.add("invalid_numeric", parameter, f"{expected_id}: {raw_value}")
            continue
        if parameter == "RecordID":
            if minute != 0 or not number.is_integer():
                raise ValueError(f"PhysioNet {expected_id}: invalid admission RecordID descriptor")
            record_ids.add(str(int(number)))
            continue
        # These three descriptors have a documented admission-only timestamp.
        if parameter in {"Age", "Gender", "Height"} and minute != 0:
            diagnostics.add("descriptor_outside_admission", parameter, expected_id)
            continue
        current = selected.get(parameter)
        if current is None or minute < current.minute:
            selected[parameter] = _Selected(minute, number)
        elif minute == current.minute:
            if number != current.value:
                current.conflict = True
            else:
                diagnostics.add("identical_earliest_duplicate", parameter, expected_id)
    if record_ids != {expected_id}:
        raise ValueError(f"PhysioNet {expected_id}: RecordID descriptor does not match patient filename")
    return selected


def _read_outcomes(path: Path) -> pd.DataFrame:
    frame = pd.read_csv(path, dtype=str, keep_default_na=False)
    required = ["RecordID", "In-hospital_death"]
    if not set(required) <= set(frame.columns):
        raise ValueError(f"{path.name}: missing outcome columns")
    frame["RecordID"] = frame["RecordID"].str.strip()
    if not frame["RecordID"].str.fullmatch(r"\d+").all():
        raise ValueError(f"{path.name}: invalid outcome RecordID")
    frame["RecordID"] = frame["RecordID"].map(lambda value: str(int(value)))
    if frame["RecordID"].duplicated().any():
        raise ValueError(f"{path.name}: duplicate outcome RecordID")
    return frame


def _load_physionet(raw_dir: Path):
    records = []
    diagnostics = _Diagnostics()
    global_ids = set()
    for split, (expected_n, expected_deaths) in PHYSIO_COHORTS.items():
        outcomes = _read_outcomes(raw_dir / f"Outcomes-{split}.txt")
        outcome_issues = []
        labels = parse_numeric(outcomes["In-hospital_death"], outcome_issues, "In-hospital_death")
        assert_cohort(outcomes, labels, expected_n, expected_deaths, f"PhysioNet set {split}")
        labels_by_id = dict(zip(outcomes["RecordID"], labels.astype(int)))
        seen = set()
        with tarfile.open(raw_dir / f"set-{split}.tar.gz", "r:gz") as archive:
            for member in archive:
                if not member.isfile():
                    continue
                match = re.fullmatch(rf"set-{split}/(\d+)\.txt", member.name)
                if not match:
                    raise ValueError(f"PhysioNet set {split}: unexpected archive file {member.name!r}")
                record_id = str(int(match[1]))
                if record_id in seen or record_id in global_ids:
                    raise ValueError(f"PhysioNet: duplicate patient RecordID {record_id}")
                if record_id not in labels_by_id:
                    raise ValueError(f"PhysioNet {record_id}: no matching outcome")
                seen.add(record_id)
                binary = archive.extractfile(member)
                if binary is None:
                    raise ValueError(f"PhysioNet: could not read {member.name}")
                with io.TextIOWrapper(binary, encoding="utf-8-sig", newline="") as stream:
                    selected = _select_record(stream, record_id, diagnostics)
                records.append((split, record_id, labels_by_id[record_id], selected))
        if seen != set(labels_by_id):
            raise ValueError(f"PhysioNet set {split}: patient files and outcome IDs do not match exactly")
        global_ids.update(seen)
    records.sort(key=lambda record: (record[0], int(record[1])))
    return records, diagnostics


def prepare_physionet(raw_dir: Path, profiles=PHYSIO_PROFILES) -> list[Prepared]:
    profiles = tuple(profiles)
    if not profiles or len(set(profiles)) != len(profiles) or set(profiles) - set(PHYSIO_PROFILES):
        raise ValueError(f"PhysioNet profiles must be a nonempty unique subset of {PHYSIO_PROFILES}")
    records, source_diagnostics = _load_physionet(Path(raw_dir))
    prepared = []
    for profile in profiles:
        issues = source_diagnostics.issues()
        conflicts = _Diagnostics()
        rows, metadata_rows = [], []
        for split, record_id, label, selected in records:
            row = {"inhospital_mortality": label}
            metadata = {"studyid_adm": f"physionet2012:{record_id}",
                        "source_record_id": record_id, "source_split": split}
            for parameter, (target, scale, _) in PHYSIO_FIELDS.items():
                observation = selected.get(parameter)
                eligible = observation is not None and (profile != "admission_00h" or observation.minute == 0)
                row[target] = np.nan
                metadata[f"source_time_minutes__{target}"] = observation.minute if eligible else np.nan
                if eligible:
                    if observation.conflict:
                        conflicts.add("conflicting_earliest_timestamp", parameter, record_id)
                    else:
                        row[target] = observation.value * scale
            rows.append(row)
            metadata_rows.append(metadata)
        values = pd.DataFrame(rows).reset_index(drop=True)
        values["sex_adm"] = parse_category(values["sex_adm"], {0: "Female", 1: "Male"}, issues, "Gender")
        metadata = pd.DataFrame(metadata_rows).reset_index(drop=True)
        issues.extend(conflicts.issues())
        timing = ("exactly 00:00 since ICU admission" if profile == "admission_00h"
                  else "earliest valid observation at 00:00–48:00 since ICU admission")
        maps = {}
        for parameter, (target, scale, unit) in PHYSIO_FIELDS.items():
            conversion = ("years * 12" if parameter == "Age" else
                          "0 -> Female; 1 -> Male" if parameter == "Gender" else
                          "mg/dL / 18.0182" if parameter == "Glucose" else "identity")
            maps[target] = mapping(parameter, conversion, PHYSIO_EVIDENCE, timing=timing, unit=unit,
                                   note=("Noninvasive measurement only; no invasive fallback."
                                         if parameter in {"NISysABP", "NIDiasABP"} else
                                         "Target name contains gpdl, but reference dictionary defines percent."
                                         if parameter == "HCT" else ""))
        maps["inhospital_mortality"] = mapping("In-hospital_death", "0=survived; 1=died in hospital",
                                                PHYSIO_EVIDENCE, timing="hospital outcome")
        prepared.append(Prepared(
            "physionet2012", profile, values, metadata, maps, issues,
            notes=[
                "Adult ICU stress-test cohort; ICU stays shorter than 48 hours were excluded upstream.",
                "All three currently public outcome files are used; historical text about withheld B/C labels is obsolete.",
                "Identical earliest-time duplicates collapse; conflicting values at that time become missing without later fallback.",
                "Blood pressure components are selected independently from noninvasive measurements only.",
                "Per-feature timestamps are retained in metadata; first-observed-48h values are not admission measurements.",
                "No imputation, clipping, fitting, patient filtering, or model scoring is performed.",
            ],
            unmapped={
                "temp_c_adm": "Source temperature site is unspecified; reference requires axillary measurement.",
                "spo2site1_pc_oxi_adm": "SaO2 is arterial hemoglobin saturation, not documented pulse oximetry SpO2.",
                "spo2site2_pc_oxi_adm": "No second pulse oximetry site measurement; a single saturation is not duplicated.",
                **{field: "Glasgow Coma Score cannot supply separate Blantyre coma-scale components."
                   for field in ("bcseye_adm", "bcsmotor_adm", "bcsverbal_adm")},
            },
        ))
    return prepared
