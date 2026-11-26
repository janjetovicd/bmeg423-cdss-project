# External validation and failure-analysis datasets

This directory contains preparation code and documentation. It prepares locally obtained datasets against the schema in `data/BMEG423_CDSS_Assignment_2026`, aligns defensible feature mappings, and reports missing features and differences in population, timing, and outcome. Downloads and generated tables are not included in the repository. It does not train, recalibrate, tune thresholds, or score any model.

## Dataset guide

| Key | Population and outcome | Intended use and limitation |
| --- | --- | --- |
| [`uganda_infection`](uganda_infection/README.md) | Pediatric infectious illness; in-hospital death | Closest setting in this collection; published units are insufficient for several otherwise similar features. |
| [`uganda_anemia`](uganda_anemia/README.md) | Pediatric severe anemia; in-hospital death | Restricted disease population; conservative adapter currently maps age and sex only. |
| [`uganda_24h`](uganda_24h/README.md) | Young children; death within 24 hours | Short-horizon stress test; whole-stay mortality target remains missing. |
| [`support2`](support2/README.md) | Seriously ill adults; hospital death | Adult and study-day-3 stress test. |
| [`physionet2012`](physionet2012/README.md) | Adult ICU patients; hospital death | Separate time-zero and first-observed-within-48-hour views. |
| [`picdb`](picdb/README.md) | Pediatric critical care, China | Access requires credentialing, training, and a DUA; preparation remains pending. |
| [`chain`](chain/README.md) | Acutely ill children aged 2–23 months, multiple countries | Publications describe an access request; current file access and exact schema remain unverified. |

The five public-source adapters are implemented. Running them writes downloads, `manifest.json`, `summary.csv`, and processed profiles under the ignored `data/external_validation/` directory. The manifest records the actual download outcome, source URL, and integrity information; the summary records successful preparation and coverage. Restricted or failed sources are recorded explicitly rather than represented as downloaded patient data.

## Run from the repository root

Supply the course training CSV locally in `data/BMEG423_CDSS_Assignment_2026/Data/`, or pass its directory with `--reference-dir`. The reference file is needed for filtering and verification; acquisition alone does not require it.

```bash
python3 -m venv external_validation/.venv
external_validation/.venv/bin/python -m pip install -r external_validation/requirements.txt

# Download and prepare all available sources; record unavailable sources.
external_validation/.venv/bin/python external_validation/prepare_external.py all --dataset all

# Recreate outputs from cached downloads without network access.
external_validation/.venv/bin/python external_validation/prepare_external.py all --dataset all --offline

# Download, filter, or verify one source independently.
external_validation/.venv/bin/python external_validation/prepare_external.py download --dataset uganda_infection
external_validation/.venv/bin/python external_validation/prepare_external.py filter --dataset uganda_infection
external_validation/.venv/bin/python external_validation/prepare_external.py verify --dataset all
```

Runtime dependencies are `pandas`, `requests`, `xlrd`, and `openpyxl`; use the supplied requirements file. `download --force` refreshes cached downloads. `--root` defaults to `data/external_validation`, and `--reference-dir` defaults to `data/BMEG423_CDSS_Assignment_2026`, both relative to the repository location. For PhysioNet, `--physionet-profile` accepts `both` (default), `admission_00h`, or `first_observed_48h_stress`.

Processed profiles are bound to their raw-file fingerprints; refreshing a changed source marks retained profiles stale until they are rebuilt. Existing cached downloads are needed for `--offline`.

## Files produced

Running preparation creates `<output-root>/<source>/raw/` and, when preparation is possible, `<output-root>/<source>/processed/<profile>/` containing:

| File | Meaning |
| --- | --- |
| `aligned.csv` | The exact 71 reference columns in reference order: ID, 69 predictors, and `inhospital_mortality`. Unsupported values are missing. |
| `feature_coverage.csv` | One row per reference predictor, including source mapping/evidence where available and the reason for each gap. |
| `row_metadata.csv` | Source identifiers, profile/timing information, cohort flags, and outcome details that must remain outside model inputs. |
| `quality_report.json` | Parse issues, unsupported mappings, missingness, outcome counts, and other preparation limitations. |

`manifest.json` records acquisition status and provenance. `summary.csv` compares generated profiles and their coverage; it is not a table of model performance. Expected source cohort counts are documented in the individual READMEs; generated reports are the execution evidence. Profiles from the same source contain overlapping patients and must never be counted as independent datasets.

## Feature-matching rules

- Match clinical meaning, units, category labels, and measurement timing. Similar names alone are insufficient. Missing columns and unknown category values remain missing; the filter does not fit an imputer or learn encodings from external data.
- Preserve all source rows and report whether known ages fall within 6–60 months. Adult datasets remain available as population-shift stress tests. Unknown ages remain unknown, rather than being assumed eligible.
- Reference age is in months, MUAC in millimeters, glucose/lactate in mmol/L, and hematocrit in percent despite the misleading `hematocrit_gpdl_adm` name. The temperature target is axillary. Do not substitute hemoglobin for hematocrit, mean arterial pressure for systolic/diastolic pressure, or Glasgow coma score for Blantyre components.
- A single saturation measurement does not establish two independently observed SpO2 sites. Oxygen treatment, vaccination history, social factors, and clinical signs require their own verified source measurements.
- Exclude post-admission treatment, discharge information, survival summaries, and existing risk scores from predictors. Hospital outcomes are retained only as labels or metadata. A 24-hour outcome does not establish survival through the rest of a hospitalization.

The assignment describes synthetic data, but the provenance of its underlying clinical cohort has not been established here. These files therefore support candidate external checks; they do not establish true cohort independence. Before reporting validation, verify provenance, freeze the existing model and training-fitted preprocessing, and state each dataset's feature coverage and population/timing/outcome differences. Empty columns can make an existing preprocessing pipeline unsuitable even when the CSV schema matches.

No evaluation or model files elsewhere in the workspace are changed by these tools. See each dataset README for source links, access conditions, and specific exclusions. Source availability does not by itself grant unrestricted redistribution; use the stated dataset license where verified and do not infer a data license from a paper's open-access status.
