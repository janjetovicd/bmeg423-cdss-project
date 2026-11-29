"""Conservative adapters for three independent Ugandan pediatric cohorts.

Only documented admission concepts and units enter ``values``. Other useful
source information stays in metadata, without becoming model input.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from common import (
    Prepared, assert_cohort, mapping, parse_category, parse_numeric,
    require_columns,
)


INFECTION_URL = "https://journals.plos.org/plosone/article?id=10.1371/journal.pone.0150683"
ANEMIA_URL = "https://journals.plos.org/plosone/article?id=10.1371/journal.pone.0210982"
ANEMIA_CODEBOOK = "https://journals.plos.org/plosone/article/file?id=10.1371/journal.pone.0210982.s002&type=supplementary"
EARLY_URL = "https://journals.plos.org/plosone/article?id=10.1371/journal.pone.0312316"
EARLY_DATA = "https://journals.plos.org/plosone/article/file?id=10.1371/journal.pone.0312316.s001&type=supplementary"


def _metadata(frame: pd.DataFrame, dataset: str, source_id: str | None = None) -> pd.DataFrame:
    """Stable identifiers identify admissions/source rows, never inferred people."""
    if source_id is None:
        rows = pd.Series(np.arange(1, len(frame) + 1), index=frame.index).astype("string")
        identifiers = dataset + ":row:" + rows
        study_ids = identifiers
    else:
        identifiers = frame[source_id].astype("string")
        if identifiers.isna().any() or identifiers.duplicated().any():
            raise ValueError(f"{dataset}: missing or duplicate source record identifiers")
        study_ids = dataset + ":" + identifiers
    return pd.DataFrame({
        "studyid_adm": study_ids,
        "source_record_id": identifiers,
        "source_row_number": np.arange(1, len(frame) + 1),
    }).reset_index(drop=True)


def prepare_infection(raw_dir: Path) -> Prepared:
    frame = pd.read_excel(raw_dir / "data_1307.xls", engine="xlrd").reset_index(drop=True)
    require_columns(frame, ["age_in_month", "muac", "rr", "Admission.SpO2", "sex",
                            "hivFinal", "Positive.Malaria.Smear", "inhospital_death"],
                    "uganda_infection")
    issues: list[dict] = []
    values = pd.DataFrame(index=frame.index)
    mappings: dict[str, dict] = {}
    for source, target, unit, evidence_note in [
        ("age_in_month", "agecalc_adm", "months", "Source header and published age in months."),
        ("muac", "muac_mm_adm", "mm", "Primary manuscript Tables 1 and 4 explicitly report MUAC in mm."),
        ("rr", "rr_brpm_app_adm", "breaths/min", "Methods specify a one-minute respiratory count."),
        ("Admission.SpO2", "spo2site1_pc_oxi_adm", "%", "One pulse-ox saturation measurement; second target measurement remains missing."),
    ]:
        values[target] = parse_numeric(frame[source], issues, source)
        mappings[target] = mapping(source, "identity", INFECTION_URL, timing="admission",
                                   unit=unit, note=evidence_note)
    for source, target, categories in [
        ("sex", "sex_adm", {0: "Female", 1: "Male"}),
        ("hivFinal", "hivstatus_adm", {"Positive": "Yes", "Negative": "No"}),
        ("Positive.Malaria.Smear", "malariastatuspos_adm", {"Yes": "Yes", "No": "No"}),
    ]:
        values[target] = parse_category(frame[source], categories, issues, source)
        mappings[target] = mapping(source, str(categories), INFECTION_URL, timing="admission")
    outcome = parse_category(frame["inhospital_death"], {"No": 0, "Yes": 1}, issues,
                             "inhospital_death")
    assert_cohort(frame, outcome, 1307, 65, "uganda_infection")
    values["inhospital_mortality"] = outcome.astype("Int64")
    mappings["inhospital_mortality"] = mapping("inhospital_death", "No=0; Yes=1", INFECTION_URL,
                                              timing="whole hospital stay")
    metadata = _metadata(frame, "uganda_infection")
    for source in ["weight", "height", "hr", "sbp", "dbp", "temperature", "BlanComaScore",
                   "Distance.from.Health.Facility.New"]:
        if source in frame:
            metadata["source_" + source] = frame[source]
    return Prepared(
        dataset="uganda_infection", profile="admission", values=values, metadata=metadata,
        mappings=mappings, issues=issues,
        notes=["Published enrollment ages were 6–60 months; retain all source records and flag age departures.",
               "The public file contains 25 columns, fewer variables than described in the paper.",
               "Source-row identifiers do not identify unique people across datasets."],
        unmapped={
            "height_cm_adm": "Source height has no explicitly documented unit in the public artifact.",
            "weight_kg_adm": "Source weight has no explicitly documented unit in the public artifact.",
            "hr_bpm_adm": "Source hr has no explicitly documented bpm unit.",
            "sysbp_mmhg_adm": "Source sbp has no explicitly documented mmHg unit.",
            "diasbp_mmhg_adm": "Source dbp has no explicitly documented mmHg unit.",
            "temp_c_adm": "Axillary route is documented, but the source does not explicitly state Celsius units.",
            "spo2site2_pc_oxi_adm": "Only one pulse-ox measurement is supplied.",
            "bcseye_adm": "Source BlanComaScore is only 5 or <5; individual components cannot be recovered.",
            "bcsmotor_adm": "Source has no individual Blantyre motor component.",
            "bcsverbal_adm": "Source has no individual Blantyre verbal component.",
        },
    )


def prepare_anemia(raw_dir: Path) -> Prepared:
    frame = pd.read_stata(raw_dir / "severe_anemia.dta", convert_categoricals=False).reset_index(drop=True)
    require_columns(frame, ["age", "sex", "outcome"], "uganda_anemia")
    issues: list[dict] = []
    values = pd.DataFrame(index=frame.index)
    values["agecalc_adm"] = parse_numeric(frame["age"], issues, "age") * 12
    values["sex_adm"] = parse_category(frame["sex"], {1: "Male", 2: "Female"}, issues, "sex")
    outcome = parse_category(frame["outcome"], {1: 0, 2: 1}, issues, "outcome")
    assert_cohort(frame, outcome, 1131, 77, "uganda_anemia")
    values["inhospital_mortality"] = outcome.astype("Int64")
    metadata = _metadata(frame, "uganda_anemia")
    for source in ["site", "age", "weight", "hb_value", "intervention"]:
        if source in frame:
            metadata["source_" + source] = frame[source]
    return Prepared(
        dataset="uganda_anemia", profile="admission_demographics_only", values=values,
        metadata=metadata, issues=issues,
        mappings={
            "agecalc_adm": mapping("age", "years * 12", ANEMIA_CODEBOOK,
                                    timing="admission demographics", unit="months"),
            "sex_adm": mapping("sex", "1=Male; 2=Female", ANEMIA_CODEBOOK,
                                timing="admission demographics"),
            "inhospital_mortality": mapping("outcome", "1=discharged=0; 2=died=1", ANEMIA_CODEBOOK,
                                             timing="whole hospital stay"),
        },
        notes=["Data were abstracted at discharge/death, including final diagnoses and inpatient treatments.",
               "Only age and sex are accepted as admission predictors in this strict adapter.",
               "The archived codebook is XLSX; source-row identifiers are not unique-person identifiers."],
        unmapped={
            "weight_kg_adm": "Codebook states weight without documenting kg units.",
            "hematocrit_gpdl_adm": "hb_value is hemoglobin, not hematocrit; no Hb-to-Hct proxy is used.",
            "hivstatus_adm": "HIV/AIDS is a final diagnosis with unverified admission timing.",
            "malariastatuspos_adm": "Malaria testing has unverified admission timing.",
            "priorweekabx_adm": "Source antibiotics describes inpatient treatment, not prior-week use.",
            "priorweekantimal_adm": "Source antimals describes inpatient treatment, not prior-week use.",
            "hctpretransfusion_adm": "Pre-transfusion Hb testing does not establish a hematocrit measurement.",
        },
    )


def prepare_early(raw_dir: Path) -> Prepared:
    # Duplicate Stata category labels prevent the default categorical conversion.
    frame = pd.read_stata(raw_dir / "early_mortality.dta", convert_categoricals=False).reset_index(drop=True)
    numeric = [
        ("weight_kg", "weight_kg_adm", "kg", 1),
        ("height_length_cm", "height_cm_adm", "cm", 1),
        ("muac_cm", "muac_mm_adm", "mm", 10),
        ("pulse_rate", "hr_bpm_adm", "beats/min", 1),
        ("respiratory_rate", "rr_brpm_app_adm", "breaths/min", 1),
        ("historic", "sysbp_mmhg_adm", "mmHg", 1),
        ("diastolic", "diasbp_mmhg_adm", "mmHg", 1),
        ("temp", "temp_c_adm", "Celsius", 1),
        ("oxygen_sats", "spo2site1_pc_oxi_adm", "%", 1),
    ]
    require_columns(frame, [source for source, *_ in numeric] +
                    ["id", "doa", "date_of_birth", "sex", "hiv_test", "blood_malaria", "outcome_2"],
                    "uganda_24h")
    issues: list[dict] = []
    values = pd.DataFrame(index=frame.index)
    mappings: dict[str, dict] = {}
    timing = "after emergency treatment and stabilization"
    for source, target, unit, factor in numeric:
        values[target] = parse_numeric(frame[source], issues, source,
                                       allow_percent_annotation=(source == "oxygen_sats")) * factor
        conversion = "cm * 10" if factor == 10 else "identity"
        note = ("Systolic source field is named historic; adjacent questionnaire explicitly states mmHg."
                if source == "historic" else
                "Source label documents Celsius; article methods document axillary route."
                if source == "temp" else
                "One saturation reading; second target measurement remains missing."
                if source == "oxygen_sats" else "Units documented in Stata source labels.")
        mappings[target] = mapping(source, conversion, EARLY_DATA, timing=timing,
                                   unit=unit, note=note)
    admission = pd.to_datetime(frame["doa"], errors="coerce")
    birth = pd.to_datetime(frame["date_of_birth"], errors="coerce")
    age_days = (admission - birth).dt.total_seconds() / 86400
    invalid_age = age_days.lt(0)
    values["agecalc_adm"] = (age_days * 12 / 365.25).mask(invalid_age)
    if invalid_age.any():
        issues.append({"kind": "birth_after_admission", "field": "agecalc_adm",
                       "count": int(invalid_age.sum())})
    missing_dates = admission.isna() | birth.isna()
    if missing_dates.any():
        issues.append({"kind": "missing_age_dates", "field": "agecalc_adm",
                       "count": int(missing_dates.sum())})
    mappings["agecalc_adm"] = mapping("doa; date_of_birth", "(admission - birth).days * 12 / 365.25",
                                       EARLY_DATA, timing="hospital admission", unit="months",
                                       note="Source age_m measures enrollment age and includes two unsupported 36-month replacements.")
    for source, target, categories in [
        ("sex", "sex_adm", {0: "Female", 1: "Male"}),
        ("hiv_test", "hivstatus_adm", {"Positive": "Yes", "Postive": "Yes", "Negative": "No"}),
        ("blood_malaria", "malariastatuspos_adm", {
            "Positive": "Yes", "Postive": "Yes", "+ MPS seen": "Yes",
            "+++malaria parasites": "Yes", "Negative": "No", "No mps": "No",
        }),
    ]:
        values[target] = parse_category(frame[source], categories, issues, source)
        mappings[target] = mapping(source, str(categories), EARLY_DATA, timing=timing)
    death24 = parse_category(frame["outcome_2"], {1: 0, 2: 1}, issues, "outcome_2")
    assert_cohort(frame, death24, 208, 16, "uganda_24h")
    values["inhospital_mortality"] = pd.Series(pd.NA, index=frame.index, dtype="Int64")
    metadata = _metadata(frame, "uganda_24h", "id")
    metadata["death_within_24h"] = death24.astype("Int64")
    metadata["outcome_source_field"] = "outcome_2"
    metadata["outcome_definition"] = "death within 24 hours after hospital admission"
    metadata["predictor_timing"] = timing
    metadata["age_derived_from_admission_dates"] = values["agecalc_adm"].notna()
    for source in ["age", "age_m", "doa", "date_of_birth", "date_of_enrolment"]:
        if source in frame:
            metadata["source_" + source] = frame[source]
    if "age_m" in frame:
        enrollment_age = parse_numeric(frame["age_m"], issues, "age_m")
        metadata["source_age_m_without_birth_date"] = enrollment_age.notna() & birth.isna()
        metadata["source_age_m_minus_admission_months"] = enrollment_age - values["agecalc_adm"]
    return Prepared(
        dataset="uganda_24h", profile="post_stabilization_24h", values=values, metadata=metadata,
        mappings=mappings, issues=issues,
        notes=["Published outcome is 24-hour death; canonical whole-stay mortality is intentionally missing.",
               "Admission measurements followed emergency care and stabilization.",
               "Source age_m uses enrollment date; admission age is independently derived from admission and birth dates.",
               "Two records have source age_m=36 despite missing birth dates; no age fallback is applied.",
               "Readmissions were retained as separate admission events in the source study."],
        unmapped={
            "inhospital_mortality": "Only 24-hour mortality is verified; death_within_24h is metadata only.",
            "glucose_mmolpl_adm": "random_b_s has no documented unit; plausible scale does not verify mmol/L.",
            "hematocrit_gpdl_adm": "hb_g_dl is hemoglobin, not hematocrit.",
            "spo2site2_pc_oxi_adm": "Only one pulse-ox saturation measurement is supplied.",
            "bcseye_adm": "AVPU/GCS cannot supply a Blantyre eye component.",
            "bcsmotor_adm": "AVPU/GCS cannot supply a Blantyre motor component.",
            "bcsverbal_adm": "AVPU/GCS cannot supply a Blantyre verbal component.",
            "bcgscar_adm": "Recorded BCG vaccination does not establish a visible BCG scar.",
            "respdistress_adm": "Grunting/chest-indrawing fields do not establish the target severe-distress definition.",
            "caprefill_adm": "Free-text >2 seconds/delayed is not an exact documented >=3-second measurement.",
            "priorhosp_adm": "Previous-month hospitalization does not encode time since last hospitalization.",
        },
    )
