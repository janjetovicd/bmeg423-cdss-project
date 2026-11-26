# SUPPORT2: adult study-day-3 stress test

Sources: [HBiostat repository description](https://hbiostat.org/data/repo/supportdesc), [UCI SUPPORT2 entry](https://archive.ics.uci.edu/dataset/880/support2), and [raw CSV ZIP](https://hbiostat.org/data/repo/support2csv.zip).

Expected raw cohort: **9,105 adults**, with **2,360 hospital deaths** in `hospdead`. The population and measurement timing differ substantially from pediatric admission prediction: many physiological measurements describe study day 3. Treat the generated `day3_adult_stress` profile as a failure-analysis cohort. [Repository documentation](https://hbiostat.org/data/repo/supportdesc)

## Preparation

Run from the repository root after the setup in the parent README. Downloads and prepared files are generated locally under `data/external_validation/support2/`; they are not included here.

```bash
external_validation/.venv/bin/python external_validation/prepare_external.py all --dataset support2
```

The downloaded CSV has 47 header fields but 48 fields in each patient record because of an extra leading row identifier. The reader explicitly retains that field as `source_row_id`; it does not silently shift the feature columns.

| Source field | Reference field | Transformation |
| --- | --- | --- |
| `age` | `agecalc_adm` | Years × 12 to months |
| `sex` | `sex_adm` | Explicit male/female labels to reference labels |
| `hrt` | `hr_bpm_adm` | Documented heart rate |
| `resp` | `rr_brpm_app_adm` | Documented respiratory rate |
| `hospdead` | `inhospital_mortality` | Binary hospital outcome; label only |

Temperature is withheld because the measurement site does not establish axillary temperature. Glucose units are not sufficiently documented for this adapter. Mean arterial pressure, PaO2/FiO2, and Glasgow coma score do not substitute for systolic/diastolic blood pressure, pulse oximetry, or Blantyre components. Survival times, death indicators other than the selected label, discharge information, treatment decisions, and existing prognosis scores remain outside model inputs.

All rows are retained, including adults outside the reference age range. The generated coverage and quality reports describe actual missingness and parsing results. Matching the output schema does not make this an admission-only pediatric validation cohort.

## Attribution and reuse

Retain the [HBiostat repository acknowledgment](https://hbiostat.org/data/) and cite the original SUPPORT study identified by the repository. An explicit license covering this particular ZIP was not independently verified; do not assume a Creative Commons license or unrestricted redistribution from public download access.
