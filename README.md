# Protein property prediction from sequence

Predicting biophysical properties of proteins from sequence, with evaluation
designed so the numbers mean something.

**Phase 1 — antibody developability.** Can we predict the biophysical
properties that decide whether an antibody is manufacturable, from sequence
alone? Built on Jain et al. (2017), 137 clinical-stage antibodies measured
across 12 biophysical assays.

**Phase 2 — protein thermostability.** The same pipeline on the FLIP
thermostability benchmark, extended with fine-tuned protein language models.

## Why this project exists

Antibodies that bind well often fail later for reasons unrelated to binding:
aggregation, poor expression, low thermostability, non-specific binding.
Catching those failures *in silico*, before a molecule consumes months of
wet-lab time, is one of the standing problems in biologics discovery.

## The result that matters

Here is the pipeline on synthetic data with realistic family structure
(30 families of 5 near-identical sequences, which is roughly how antibody
datasets are shaped):

| Model | Clustered split Spearman | Random split Spearman | Optimism |
| --- | --- | --- | --- |
| trivial (train mean) | 0.000 | 0.000 | +0.000 |
| composition + ridge | 0.745 | 0.783 | +0.037 |
| composition + forest | 0.325 | 0.740 | **+0.415** |

Near-duplicate leakage into the test fold: 0.0% (clustered) vs 100.0% (random).

The random forest looks like the better model under a random split and is
dramatically worse under an honest one. Published results on small protein
datasets are routinely reported the first way. Every headline number in this
repository comes from the clustered split, with the random-split figure shown
beside it so the size of the gap is visible.

## Layout

```
src/ppp/
  data.py        loading, validation, synthetic data for testing
  splits.py      similarity clustering and leakage-free folds
  embed.py       ESM-2 embeddings with a disk cache
  models.py      composition baselines and frozen-embedding heads
  evaluate.py    metrics, bootstrap intervals, paired model comparison
  experiment.py  the comparison loop that produces the results table
tests/           unit tests, run them before you trust a result
scripts/         smoke test and analysis entry points
notebooks/       Colab quickstart; exploration only, not the source of truth
```

## Quick start

```bash
conda env create -f environment.yml
conda activate ppp
pip install -e .
pytest                                  # 26 tests, no downloads needed
python scripts/smoke_test.py            # end-to-end run on synthetic data
```

The smoke test needs no GPU, no network and no torch. If it prints a results
table, the pipeline works and any later failure is a data problem rather than
a code problem.

## Method

1. **Baselines first.** Amino acid composition plus biophysical descriptors
   with ridge regression. On datasets this small, interpretable baselines are
   often hard to beat, and knowing that is part of the result.
2. **Frozen ESM-2 embeddings** with a regularised linear head. With 137
   examples and 1280 dimensions, this is the right amount of capacity.
3. **Fine-tuning** (phase 2 only, where the data supports it). The FLIP2
   benchmark found simpler models frequently match or beat fine-tuned protein
   language models, so this is treated as a hypothesis to test rather than an
   expected improvement.
4. **Evaluation** under sequence-identity clustering at 90%, with the random
   split reported alongside, bootstrap confidence intervals on every number,
   a trivial baseline in every table, and paired bootstrap tests before any
   claim that one model beats another.

## Data

Raw data is not committed. See `data/README.md` for sources and download
instructions.

## References

- Jain et al. (2017) Biophysical properties of the clinical-stage antibody
  landscape. *PNAS* 114(5):944-949. doi:10.1073/pnas.1616408114
- Hebditch & Warwicker (2019) Models for predicting the biophysical properties
  of clinical-stage antibodies. *PeerJ* 7:e8199
- Dallago et al. (2021) FLIP: Benchmark tasks in fitness landscape inference
  for proteins. https://benchmark.protein.properties
- Lin et al. (2023) Evolutionary-scale prediction of atomic-level protein
  structure with a language model. *Science* 379:1123-1130
