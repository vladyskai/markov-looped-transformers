#!/usr/bin/env bash
# Reproduce the whole study from an empty results/ directory: tests, Milestone-0 verification, every
# training sweep, all analyses, figures, the generated numbers/tables, the paper PDF and the final audit.
#
#   bash run_all.sh            # trains only jobs whose results/<sweep>/<job>/final.json is missing
#   FORCE=1 bash run_all.sh    # retrains everything (about 12 GPU-hours on one RTX 5080)
#   SKIP_TRAIN=1 bash run_all.sh   # analysis, figures, paper and audit only (needs checkpoints for the
#                                  # extrapolation / mechanism steps; they are skipped if absent)
#
# Training is bitwise deterministic for a fixed GPU model, driver and PyTorch build, so a rerun
# reproduces every number in paper/numbers.tex exactly (python -m src.analysis.repro_check verifies
# a sample of jobs). Requires: Python 3.11 with requirements.lock.txt installed, pdflatex + bibtex.
# results/replication/ is a record and is not regenerated: it holds the first, not bitwise deterministic run of
# the main sweep (kept for the replication comparison in the paper) and must stay in place.
set -euo pipefail
cd "$(dirname "$0")"

if [ -x .venv/Scripts/python.exe ]; then PY=.venv/Scripts/python.exe
elif [ -x .venv/bin/python ]; then PY=.venv/bin/python
else PY=${PYTHON:-python}; fi
FORCE_FLAG=""; [ "${FORCE:-0}" = "1" ] && FORCE_FLAG="--force"
mkdir -p logs

echo "== unit tests";              $PY -m pytest tests -q

if [ "${SKIP_TRAIN:-0}" != "1" ]; then
  echo "== Milestone 0: oracles, data generators, throughput (run on an idle GPU)"
  $PY -m src.analysis.verify_m0
  # Regime B (in-context chains): main sweep, robustness sweeps, diagnostics
  # Regime 0 (binary chain of arXiv:2402.04161): short and long budget
  # Regime A (fixed sparse-lag chain): V = 16, V = 32, grokking check, one-head diagnostic
  for sweep in B_main B_sparse B_sparse_pe B_T256_a10 B_T256_a02 B_heads B_postln B_nope_diag \
               R0_fig1 R0_long A_V16 A_V32 A_grok A_heads; do
    echo "== sweep $sweep"
    $PY -m src.train configs/$sweep.yaml $FORCE_FLAG
  done
fi

echo "== aggregation and statistics"
$PY -m src.analysis.aggregate > logs/aggregate.txt
$PY -m src.analysis.stats > logs/stats.txt

if ls results/B_main/*/ckpt.pt > /dev/null 2>&1; then
  echo "== extrapolation, mechanistic analysis, information-theoretic floor (need checkpoints / GPU)"
  $PY -m src.analysis.extrapolate B_main
  $PY -m src.analysis.mech_run B_main
  $PY -m src.analysis.mech_run B_heads
  $PY -m src.analysis.histogram_oracle
  # Regime A: evaluate every parameter snapshot on the test set (early stopping selects the step on
  # the validation curve), then refresh the summary tables and measure attention by relative offset
  for sweep in A_V16 A_V32 A_heads; do $PY -m src.analysis.early_stop $sweep; done
  $PY -m src.analysis.aggregate > logs/aggregate.txt
  $PY -m src.analysis.stats > logs/stats.txt
  $PY -m src.analysis.lag_profile A_V16
  $PY -m src.analysis.lag_profile A_heads
fi
$PY -m src.analysis.mech_summary > logs/mech_summary.txt

echo "== figures, numbers, tables, milestone report"
$PY -W error -m src.analysis.make_figures
$PY -W error -m src.analysis.make_numbers
$PY -m src.analysis.progress_md          # milestone sections of PROGRESS.md, with PASS/FAIL gates

echo "== paper"
( cd paper && pdflatex -interaction=nonstopmode -halt-on-error main > build.stdout \
  && bibtex main >> build.stdout \
  && pdflatex -interaction=nonstopmode -halt-on-error main >> build.stdout \
  && pdflatex -interaction=nonstopmode -halt-on-error main >> build.stdout )

echo "== audit"
$PY -m src.analysis.audit ${AUDIT_FLAGS:-}
