# Data sources

Raw data is not committed to this repository. Download it yourself and record
below exactly what you downloaded and when. Provenance notes like these are
the difference between a reproducible project and a folder of mystery CSVs.

## Phase 1 — antibody developability

**Jain et al. (2017), "Biophysical properties of the clinical-stage antibody
landscape", PNAS 114(5):944-949, doi:10.1073/pnas.1616408114**

137 antibodies in advanced clinical stages, 48 of them FDA-approved,
expressed as isotype-matched IgG1 and measured across 12 biophysical assays
(self-association, non-specificity, thermostability, expression titre,
hydrophobicity).

Download the supplementary tables from the PNAS article page or from PubMed
Central (PMC5293111) into `data/raw/`. Check the exact column names against
`ASSAY_GROUPS` in `src/ppp/data.py` and correct them there once.

Pick **one** assay as your primary target and say in the README why you chose
it. Running every assay and reporting the one that worked best is multiple
testing in disguise, and a careful reader will notice.

Published comparison: Hebditch & Warwicker (2019), PeerJ 7:e8199, built ML
models on this dataset. Read it before you start — knowing what has been tried
is how you avoid re-deriving someone else's result and calling it new.

| Downloaded | File | Source URL | Notes |
| --- | --- | --- | --- |
| | | | |

## Phase 2 — thermostability

**FLIP benchmark**, https://benchmark.protein.properties and
github.com/J-SNACKKB/FLIP

Thermostability measurements across multiple protein families, with curated
train/test splits designed to probe generalisation in low-resource and
extrapolative settings. Use FLIP's own splits as the primary evaluation, and
your own clustering as a cross-check that should agree.

See also FLIP2 (ICML 2026), which extends the benchmark and reports that
simpler models often match or beat fine-tuned protein language models.

| Downloaded | File | Source URL | Notes |
| --- | --- | --- | --- |
| | | | |

## Licensing

Check the licence on each dataset before redistributing anything. When in
doubt, commit the download script rather than the data.
