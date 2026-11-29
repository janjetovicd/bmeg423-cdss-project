# Childhood Acute Illness and Nutrition (CHAIN) cohort

Sources: [CHAIN Dataverse collection](https://dataverse.harvard.edu/dataverse/chain), [full-cohort dataset DOI 10.7910/DVN/5H5X0P](https://doi.org/10.7910/DVN/5H5X0P), and [published external-validation study](https://jogh.org/2024/jogh-14-04235).

CHAIN enrolled 3,101 acutely ill children aged 2–23 months across nine hospitals in six countries. Its admission assessments and inpatient outcome make it a relevant candidate, subject to cohort-independence checks. [Study population and procedures](https://jogh.org/2024/jogh-14-04235)

## Access and current status

Publications state that the cohort data and analysis code may be requested through Harvard Dataverse. The collection and anonymous metadata endpoints returned a bot challenge/HTTP 403 during inspection. A 403 is an observed fetch failure; it does not establish the current access permission of every individual file. Exact file names, schema, outcome field, and data license have not been verified. [Published access statement](https://jogh.org/2024/jogh-14-04235), [publication linking the full-cohort DOI](https://pmc.ncbi.nlm.nih.gov/articles/PMC11613948/)

No patient data have been acquired, no request has been submitted, and there is no implemented feature adapter. The pipeline records this pending status rather than producing a placeholder patient table. If authorized data become available, retain the export and dictionary together; an adapter still requires schema inspection.

## Known compatibility gaps

The validation paper reports that blood pressure and weak pulse were not collected. Capillary refill categories are `<2 seconds`, `2–3 seconds`, and `>3 seconds`; these need an explicit comparison with the assignment's categories. CHAIN deliberately oversampled malnutrition. Preserve site, nutrition stratum, and any verified population weights as metadata for an eventual analysis; they are not additional inputs to the frozen assignment model. [Methods and limitations](https://jogh.org/2024/jogh-14-04235)

Only children aged 6–23 months overlap the reference age range. Do not infer missing clinical measurements, silently merge category definitions, or report population-level performance without addressing the sampling design. A future adapter must distinguish admission observations from discharge and later follow-up data.
