# Pediatric infectious illness, Uganda

Sources: [original PLOS ONE study](https://journals.plos.org/plosone/article?id=10.1371/journal.pone.0150683), [Figshare deposit](https://doi.org/10.6084/m9.figshare.2640835), and [downloadable data file](https://ndownloader.figshare.com/files/4355407).

Expected source table: **1,307 children**, 25 columns, and **65 in-hospital deaths**. This is a clinically close candidate but does not reproduce the full assignment feature set. Its independence from the clinical data underlying the synthetic assignment remains unverified.

## Preparation

Run from the repository root after the setup in the parent README. Downloads and prepared files are generated locally under `data/external_validation/uganda_infection/`; they are not included here.

```bash
external_validation/.venv/bin/python external_validation/prepare_external.py all --dataset uganda_infection
```

The downloader saves the source spreadsheet as `raw/data_1307.xls` within that output directory. Output profile: `admission`.

| Source field | Reference field | Interpretation |
| --- | --- | --- |
| `age_in_month` | `agecalc_adm` | Age in months |
| `muac` | `muac_mm_adm` | MUAC in mm, supported by the manuscript |
| `rr` | `rr_brpm_app_adm` | Respiratory count over one minute |
| `Admission.SpO2` | `spo2site1_pc_oxi_adm` | One admission saturation; site 2 remains missing |
| `sex` | `sex_adm` | 1 male, 0 female |
| `hivFinal` | `hivstatus_adm` | Positive/negative to reference yes/no; unknown remains missing |
| `Positive.Malaria.Smear` | `malariastatuspos_adm` | Explicit yes/no |
| `inhospital_death` | `inhospital_mortality` | Yes/no to 1/0; label only |

Height, weight, heart rate, blood pressure, and temperature are withheld because explicit units or a complete measurement definition were not verified in the release documentation. Axillary measurement is described, but Celsius cannot be established from a column name alone. No unverified unit is inferred from the apparent value distribution. A total coma score does not establish the three Blantyre components. Other unsupported clinical and social fields remain missing. [Measurement description](https://journals.plos.org/plosone/article?id=10.1371/journal.pone.0150683)

All rows remain in the aligned table with age-range and source metadata. Consult the generated `feature_coverage.csv` and `quality_report.json` before using the table with frozen training preprocessing.

## License

The Figshare release identifies **CC BY 4.0**. Retain the dataset citation and attribution. [Figshare source](https://doi.org/10.6084/m9.figshare.2640835)
