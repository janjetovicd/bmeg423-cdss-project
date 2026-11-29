# Severe anemia, Uganda

Source: [original PLOS ONE study](https://journals.plos.org/plosone/article?id=10.1371/journal.pone.0210982), [Stata dataset S1](https://journals.plos.org/plosone/article/file?id=10.1371/journal.pone.0210982.s001&type=supplementary), and [Excel codebook S2](https://journals.plos.org/plosone/article/file?id=10.1371/journal.pone.0210982.s002&type=supplementary).

Expected raw cohort: **1,131 children**, 79 columns, and **77 inpatient deaths**. This severe-anemia cohort represents a disease-specific stress test rather than the assignment's full case mix. The downloader saves S1 as `raw/severe_anemia.dta` and S2 as `raw/codebook.xlsx` within the local output directory.

## Preparation

Run from the repository root after the setup in the parent README. Downloads and prepared files are generated locally under `data/external_validation/uganda_anemia/`; they are not included here.

```bash
external_validation/.venv/bin/python external_validation/prepare_external.py all --dataset uganda_anemia
```

Output profile: `admission_demographics_only`. The adapter maps **only age and sex** as predictors. Source age is in years and is multiplied by 12; sex codes 1 male and 2 female become the reference labels. Hospital outcome codes 1 discharged and 2 died map to 0 and 1 in `inhospital_mortality`. The generated reports identify the exact source fields and evidence.

Weight units and several clinical variable definitions cannot be established sufficiently to map them safely. Hemoglobin cannot substitute for hematocrit; broad respiratory/coma categories cannot supply detailed reference measurements or Blantyre components. Discharge diagnoses, inpatient treatments, transfusions, and guideline-adherence information must not become admission predictors. [Study procedures and supplement codebook](https://journals.plos.org/plosone/article?id=10.1371/journal.pone.0210982)

All source rows are preserved with reference-age flags. The many missing predictors are intentional compatibility gaps, not zeros or measurements of absence. This table may be useful primarily for checking missing-feature failure behavior; schema compatibility alone does not establish that the existing model can be evaluated meaningfully.

## Attribution and reuse

Cite the source study and retain its supporting-information attribution. A separate dataset license was not independently verified here; do not infer one solely from the article's open-access status.
