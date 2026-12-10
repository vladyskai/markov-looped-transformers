# One Block, Two Passes: Looped Transformers on Markov Chains

Code, logged results and manuscript for the paper

> **One Block, Two Passes: Looped Transformers Escape the Single-Layer Unigram Solution on Markov Chains**
> Vladyslav Korenyak Kamyshan

The paper is [`paper/main.pdf`](paper/main.pdf), archived on Zenodo with the DOI
[10.5281/zenodo.25042828](https://doi.org/10.5281/zenodo.25042828).

## What the study asks

A single-layer transformer trained on Markov-chain data can get stuck in a poor solution that ignores the
order of the symbols (Makkuva et al., arXiv:2402.04161). This study tests whether a *looped* transformer, one
block with shared weights applied several times, avoids that, and whether it behaves like an ordinary
transformer with the same number of separate layers.

## What it finds

- One layer stays in the poor solution in the main setting.
- The same layer applied twice leaves it and performs about as well as a two-layer model with half the
  parameters.
- The same attention head does a different job on each pass (first "look at the previous symbol", then "find
  earlier occurrences of the current symbol").
- Limits: applying more passes at test time than during training does not help; without positional
  information the looped model learns more slowly than the unrolled one; and on the fixed sparse-lag chain one
  layer is already enough, so that task says nothing about the single-layer limitation.

All numbers, with seeds, statistics and limitations, are in the paper. The milestone log with every pass/fail
gate and the incident log is [`PROGRESS.md`](PROGRESS.md).

## Repository layout

| Path | Content |
| --- | --- |
| `src/` | data generators, models, training, analysis |
| `configs/` | one YAML file per sweep |
| `results/` | logged metrics of every training run (JSON / Parquet) |
| `figures/` | generated figures |
| `paper/` | LaTeX source, generated numbers and tables, compiled PDF |
| `tests/` | unit tests |
| `run_all.sh` | reproduces everything end to end |

## Reproducing

Requirements: Python 3.11 with the packages in `requirements.lock.txt`, a CUDA GPU (the study used one
RTX 5080 with 16 GB), and `pdflatex` + `bibtex`.

```bash
bash run_all.sh                 # trains only runs whose result file is missing, then analysis, paper, audit
FORCE=1 bash run_all.sh         # retrains everything (roughly 12 to 15 GPU-hours on one RTX 5080)
SKIP_TRAIN=1 bash run_all.sh    # analysis, figures, paper and audit from the logged results
```

Model checkpoints are not stored in the repository because of their size (about 14 GB). The analysis steps
that need them (extrapolation to more passes, the mechanistic analysis, early stopping on the fixed chain) are
skipped when the checkpoints are absent and their logged outputs in `results/` are used instead; a full
retraining recreates the checkpoints. Training is bitwise deterministic for a fixed GPU model, driver and
PyTorch build.

Every number in the paper is generated from `results/` by `src/analysis/make_numbers.py`, and
`python -m src.analysis.audit` checks the manuscript against the results.

Each result file records the commit it was trained at. Those identifiers come from the private development
history; [`COMMIT_MAP.txt`](COMMIT_MAP.txt) maps them to the commits of this repository, which have the same
content.

## Use of AI tools

This study was carried out by an AI coding agent (Claude, by Anthropic, run through Claude Code) working
autonomously: it wrote the code, ran the experiments, performed the analysis and wrote the manuscript. The
author specified the research question, the experimental protocol and the acceptance criteria, and takes
responsibility for the content.

## Licence

Code: MIT, see [`LICENSE`](LICENSE).
