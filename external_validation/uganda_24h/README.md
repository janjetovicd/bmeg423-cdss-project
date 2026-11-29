# Early pediatric mortality, Uganda

Source: [original PLOS ONE study](https://journals.plos.org/plosone/article?id=10.1371/journal.pone.0312316) and [Stata supporting dataset](https://journals.plos.org/plosone/article/file?id=10.1371/journal.pone.0312316.s001&type=supplementary).

Expected raw cohort: **208 children**, 482 columns, and **16 deaths within 24 hours**. Measurements follow emergency stabilization. The generated profile is `post_stabilization_24h`, and its timing and endpoint differences must be retained in any interpretation. [Study methods and outcome](https://journals.plos.org/plosone/article?id=10.1371/journal.pone.0312316)

## Preparation

Run from the repository root after the setup in the parent README. Downloads and prepared files are generated locally under `data/external_validation/uganda_24h/`; they are not included here.

```bash
external_validation/.venv/bin/python external_validation/prepare_external.py all --dataset uganda_24h
```

The downloader saves the original Stata file as `raw/early_mortality.dta` within that output directory. The adapter maps documented weight in kg, height/length in cm, MUAC from cm to mm, pulse and respiratory rates, systolic/diastolic blood pressure, axillary temperature in Celsius, one oxygen-saturation measurement, sex, HIV, and malaria status. It does not duplicate one saturation into two reference sites.

Admission age is derived as `(admission date − birth date).days × 12 / 365.25`. The supplied `age_m` uses enrollment timing and is not substituted. Two records lack sufficient dates; derived ages remain missing rather than accepting their inconsistent stored age values. All 208 rows are preserved.

**The canonical `inhospital_mortality` column is entirely missing.** The source establishes a 24-hour outcome, not survival through the rest of the hospital stay. `row_metadata.csv` separately retains `death_within_24h` from `outcome_2` (1 alive, 2 dead). This supports explicit short-horizon analysis without silently changing the assignment's target.

Glucose units were not verified. Hemoglobin is not hematocrit, and coma observations do not supply the reference Blantyre components. Invalid numeric text becomes missing and is flagged, rather than guessed or repaired. Later treatments and outcomes remain outside predictor columns. Use generated coverage and quality reports to inspect these limits.

## Attribution and reuse

Cite the source study and retain the supplement attribution. A separate dataset license was not independently verified here; do not infer one solely from the article's open-access status.
