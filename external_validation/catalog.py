"""Pinned primary-source download locations and independently checked cohort totals."""

SOURCES = {
    "support2": {
        "title": "SUPPORT2", "rows": 9105, "deaths": 2360,
        "outcome_horizon": "whole hospital stay", "access": "public",
        "reference": "https://hbiostat.org/data/repo/csupport2",
        "files": [{"name": "support2csv.zip", "kind": "zip",
                   "url": "https://hbiostat.org/data/repo/support2csv.zip"}],
    },
    "uganda_infection": {
        "title": "Pediatric infectious disease, Uganda", "rows": 1307, "deaths": 65,
        "outcome_horizon": "whole hospital stay", "access": "public",
        "reference": "https://journals.plos.org/plosone/article?id=10.1371/journal.pone.0150683",
        "files": [{"name": "data_1307.xls", "kind": "xls",
                   "url": "https://ndownloader.figshare.com/files/4355407",
                   "sha256": "62026233b9cbf77150e5a5940defb90bbf0abf696ef246eb0984f77b32b7da49"}],
    },
    "uganda_anemia": {
        "title": "Severe anemia, Uganda", "rows": 1131, "deaths": 77,
        "outcome_horizon": "whole hospital stay", "access": "public",
        "reference": "https://journals.plos.org/plosone/article?id=10.1371/journal.pone.0210982",
        "files": [
            {"name": "severe_anemia.dta", "kind": "dta",
             "url": "https://journals.plos.org/plosone/article/file?id=10.1371/journal.pone.0210982.s001&type=supplementary",
             "sha256": "05ec290d06c32d3e9b5a79aec50df492dfd98992bf12f4b51a8ea52049c08131"},
            {"name": "codebook.xlsx", "kind": "xlsx",
             "url": "https://journals.plos.org/plosone/article/file?id=10.1371/journal.pone.0210982.s002&type=supplementary",
             "sha256": "44686705cf909eb5adad9419f07e8f9a1c857c5183864f3223e3cce161c5c03d"},
        ],
    },
    "uganda_24h": {
        "title": "Early pediatric mortality, Uganda", "rows": 208, "deaths": 16,
        "outcome_horizon": "first 24 hours", "access": "public",
        "reference": "https://journals.plos.org/plosone/article?id=10.1371/journal.pone.0312316",
        "files": [{"name": "early_mortality.dta", "kind": "dta",
                   "url": "https://journals.plos.org/plosone/article/file?id=10.1371/journal.pone.0312316.s001&type=supplementary",
                   "sha256": "ebd2c387d4b562242e4a1ecb635557bc999122d86a5a3511f27b12c026aeef89"}],
    },
    "physionet2012": {
        "title": "PhysioNet Mortality Challenge 2012", "rows": 12000, "deaths": 1707,
        "outcome_horizon": "whole hospital stay", "access": "public",
        "reference": "https://physionet.org/content/challenge-2012/1.0.0/",
        "files": [
            {"name": name, "kind": kind,
             "url": f"https://physionet.org/files/challenge-2012/1.0.0/{name}"}
            for split in "abc"
            for name, kind in [(f"set-{split}.tar.gz", "tar.gz"), (f"Outcomes-{split}.txt", "outcomes")]
        ],
    },
    "picdb": {
        "title": "Paediatric Intensive Care database 1.1.0", "access": "requires_credentials",
        "reference": "https://physionet.org/content/picdb/1.1.0/", "files": [],
        "access_note": "PhysioNet credentialing, CITI training, and a signed project data-use agreement are required. See README.md.",
    },
    "chain": {
        "title": "CHAIN cohort", "access": "requires_access_request",
        "reference": "https://doi.org/10.7910/DVN/5H5X0P", "files": [],
        "access_note": "Publications describe request-based access. Repository inspection returned HTTP 403/bot challenge; individual file access was not verified. See README.md.",
        "repository_inspection_status": "HTTP 403/bot challenge; file-level access unverified",
    },
}
