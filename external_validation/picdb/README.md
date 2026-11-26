# Paediatric Intensive Care database (PICDB 1.1.0)

Source: [PhysioNet PICDB 1.1.0](https://physionet.org/content/picdb/1.1.0/), DOI [10.13026/32x9-wv38](https://doi.org/10.13026/32x9-wv38).

This pediatric critical-care database from China is a candidate setting-shift validation source. It comprises linked tables and measurements across hospital stays, rather than an admission-only patient-level CSV.

## Access and current status

PhysioNet requires a credentialed account, completion of **CITI Data or Specimens Only Research**, and a signed project data-use agreement. Its current access page lists the **PhysioNet Credentialed Health Data License 1.5.0**. Patient files have not been acquired, no access request has been submitted, and no feature adapter or processed patient table is claimed. [Official requirements](https://physionet.org/content/picdb/1.1.0/)

The pipeline records the access restriction. Keep any subsequently authorized export private and retain its original dictionary and version. Credentials and agreements must be handled through PhysioNet; they do not belong in this directory or in source control.

## Requirements for a future adapter

The official description identifies `ADMISSIONS`, `PATIENTS`, `ICUSTAYS`, `CHARTEVENTS`, `LABEVENTS`, and dictionary tables. Integration requires patient/admission keys, a verified mortality definition, admission timestamps, measurement units, and string-valued item identifiers. Restrict measurements to a prespecified admission window. Surgery measurements and symptoms extracted from progress or discharge notes cannot automatically be treated as admission predictors. The public schema website was unavailable during inspection; exact feature and outcome mappings remain unverified. [Official database description](https://physionet.org/content/picdb/1.1.0/)

After access is approved, inspect the authorized tables and extend the adapter using dictionary-backed mappings. Merely placing files in `raw/` does not enable filtering in the current implementation.
