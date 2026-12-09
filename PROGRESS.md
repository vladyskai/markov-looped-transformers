# PROGRESS

Running log of the study "Looped Transformers on Markov Chains". One section per milestone with the
commands that were run, the measured numbers and an explicit verdict. Numbers are copied from
files under `results/`; nothing here is typed from memory.

Hardware: NVIDIA GeForce RTX 5080 (16 GB), Ryzen 7 9800X3D, Windows 11. Software: Python 3.11.9,
PyTorch 2.11.0+cu128 (float32 models, float64 metrics), MiKTeX 25.12 (pdfTeX 4.23, BibTeX 4.2).

## Design decisions fixed before any sweep

* **Ensemble training.** A job trains all (learning rate x seed) members of one architecture at
  once through `torch.func.vmap`; `tests/test_core.py::test_ensemble_member_equals_standalone_training`
  checks that a member follows the same trajectory as a stand-alone `torch.optim.AdamW` run.
  Member `(lr, seed)` always gets the same initialisation (`torch.manual_seed(seed)`) and the same
  data stream (`numpy.random.default_rng([seed, 1])`), so comparisons across architectures and
  learning rates are paired by seed. Three concurrent processes gave no extra throughput (GPU at
  95 %), so sweeps run as a single sequential queue.
* **Regime B initial state.** `x_0 ~ Uniform(V)` instead of the stationary law, because only then
  is the Dirichlet-multinomial update the *exact* Bayes predictor (a stationary start makes the
  likelihood depend on `pi(P)` and breaks conjugacy).
* **Attribution.** arXiv:2402.04161 studies a *fixed* binary first-order chain (our "Regime 0",
  reproduced faithfully). The random-kernel-per-sequence setting ("Regime B") is the in-context
  Markov setup of Edelman et al. (arXiv:2402.11004); the directive attributes it to 2402.04161 and
  the paper states the provenance correctly.
* **Loop variant L2** follows Yang et al. (2024): `y_k = Block(y_{k-1} + h_0)` with `y_0 = 0`,
  i.e. the first iteration sees the input once (the literal `h_k = Block(h_{k-1} + h_0)` with
  `h_0` as initial state would feed `2 h_0` to the first iteration).
* **Collapse criterion** (fixed in `src/analysis/aggregate.py` before the sweeps): a run has
  *escaped* iff its excess KL is below half the excess KL of the unigram-type oracle.

## Milestone 0 - Environment, analytical oracles, data verification: **PASS**

Commands: `python -m pytest tests -q` (24 passed) and `python -m src.analysis.verify_m0`
(output in `logs/q1.log`, numbers in `results/m0/verification.json`).

| Criterion | Evidence | Verdict |
|---|---|---|
| 1. Empirical frequencies match stationary laws and kernels within 1e-3; analytical entropy / KL formulas match Monte Carlo within 1e-3; no NaN/Inf with zero counts | 60 checks, 0 failed, largest discrepancy 5.15e-4 (Regime A, V=32 kernel entry) | PASS |
| 2. Exact Bayes predictor strictly beats plug-in bigram and unigram baselines on held-out sequences, p < 1e-6 | 12 paired tests (4 configs x 3 baselines, 8192 sequences each): all gaps positive, smallest t = 108, every p (t-test and Wilcoxon) below floating-point resolution | PASS |
| 3. GPU micro-benchmark | 546 member-steps/s (4.5 M tokens/s) on the 2-layer ensemble, 18.3x the CPU | PASS |

What the checks cover (each on 10^6 independent sequences unless noted):

* Regime 0 / fixed kernels (binary (0.5, 0.8), binary (0.2, 0.3), one Dirichlet(1.0) and one
  Dirichlet(0.2) 3-state kernel): stationary distribution, transition kernel, entropy rate
  `sum_a pi_a H(P_a)` vs Monte-Carlo cross-entropy, unigram loss `H(pi)`.
* Regime B (V=3; T in {128, 256}; alpha in {1.0, 0.2}): next-token frequencies vs the per-sequence
  kernel, `E[H(P_a)] = psi(V alpha + 1) - psi(alpha + 1)`, and the risk identities
  `CE(q) - CE(Bayes) = E KL(Bayes || q)` for q in {plug-in, in-context unigram, global unigram} and
  `CE(Bayes) - CE(kernel) = E KL(kernel || Bayes)`. One-sample-per-sequence statistics (law of x_0,
  Dirichlet moments, cross-entropy at input positions 0 and 1 vs closed forms) use 10^8 sequences.
* Regime A (V=16 lags (1,5); V=32 lags (1,4)): exact stationary law over all V^m = 1,048,576
  states by power iteration vs simulation (2.6e9 and 8.0e9 transitions), all V^3 kernel entries,
  entropy rate.
* Scan sampler == sequential sampler (exact equality), brute-force transition counts, finite and
  normalised oracle outputs on constant / periodic sequences (unit tests).

Oracle cross-entropies (nats/token, 10^6 sequences):

| Regime B config | true kernel | Bayes | plug-in | in-context unigram | global unigram |
|---|---|---|---|---|---|
| T=128, alpha=1.0 | 0.8195 | 0.8770 | 1.1024 | 1.0038 | 1.0986 |
| T=128, alpha=0.2 | 0.3656 | 0.4224 | 0.4966 | 0.6994 | 1.0986 |
| T=256, alpha=1.0 | 0.8190 | 0.8552 | 0.9721 | 0.9936 | 1.0986 |
| T=256, alpha=0.2 | 0.3636 | 0.3974 | 0.4374 | 0.6809 | 1.0986 |

Regime A entropy rates: 1.8429 nats (V=16; unigram entropy 2.7680) and 2.4859 nats (V=32;
unigram entropy 3.4642).

GPU micro-benchmark (15-member ensembles, batch 64 x 128 tokens, float32):

| Model | params | FLOPs/token | member-steps/s | tokens/s | peak VRAM |
|---|---|---|---|---|---|
| 1 layer | 50,499 | 131,456 | 942 | 7.72 M | 0.9 GB |
| 2 layers | 100,483 | 262,528 | 546 | 4.48 M | 1.6 GB |
| 4 layers | 200,451 | 524,672 | 286 | 2.34 M | 2.9 GB |
| looped K=2 | 50,499 | 262,528 | 554 | 4.54 M | 1.6 GB |
| looped K=6 | 50,499 | 786,816 | 199 | 1.63 M | 4.2 GB |

**Failures encountered and fixed (root causes).** The first run failed 3 of 72 checks. All three
were Monte-Carlo checks whose sample size made the 1e-3 tolerance only 1-2 standard errors: a
kernel row of a sparse fixed kernel whose state is visited rarely (|d| = 4.6e-3), and two
statistics that receive one sample per sequence (law of x_0: 1.1e-3; cross-entropy at position 0:
1.1e-3). Fix: sample sizes are now set *before* sampling so that 1e-3 is at least 5 standard
errors (chain length chosen from the analytic stationary law so the rarest state gets >= 6.25e6
visits; 10^8 short sequences for per-sequence statistics). The tolerance itself was not changed.
A second run "failed" only the throughput criterion because a pilot job was sharing the GPU; it
was repeated on an idle GPU. One reported z-score (13.8 for a Regime A kernel cell) came from
cells with p ~ 1e-9 where the normal approximation is meaningless; the z-score is now restricted
to cells with >= 20 expected successes and failures (absolute discrepancies were never affected).

## Interim status (2026-12-08, 13:00) - to be replaced by the final milestone sections

*Run 1 of the main Regime B sweep* (`configs/B_main.yaml`, 48 jobs x 15 members = 720 runs, code hash
`f60b06787e87f593`, commit a86a583) is complete and analysed (aggregate, stats, extrapolation,
mechanistic analysis). Headline numbers of run 1 (excess KL to Bayes, nats/token, mean over 5 seeds at
the selected learning rate; in-context unigram = 0.1271):

| PE | 1-layer | unrolled L=2 | looped L1, K=2 | 1-layer runs escaped | looped runs escaped |
|---|---|---|---|---|---|
| RoPE | 0.0962 | 0.0046 | 0.0049 | 0/15 | 180/180 |
| learned | 0.0957 | 0.0018 | 0.0021 | 0/15 | 180/180 |
| NoPE | 0.1181 | 0.0686 | 0.0702 | 0/15 | (K>=4 only) |

**Reproducibility defect found and fixed (root cause).** `python -m src.analysis.repro_check
B_main/L1__rope` retrained a stored job and found run-to-run differences of up to 1.2e-4 nats in a
final metric (2.5e-5 in excess KL): the pipeline was seeded but not bitwise deterministic. Root cause:
the CUDA backward pass of embedding / `gather` accumulates gradients with a nondeterministic
scatter-add. `CUBLAS_WORKSPACE_CONFIG` alone does not remove it; `torch.use_deterministic_algorithms(True)`
does (two identical runs: max |difference| = 0.0 in every metric, same wall-clock, no unsupported-op
errors in any task type: icl_markov, binary_markov, sparse_lag, looped/unrolled, post-LN, T=256).
Fix committed in d223cc7 (code hash `4d26fd553f5bc3f5`). Consequences, handled as follows:
* every sweep is (re-)run with the deterministic code; results produced by intermediate code versions
  (R0_fig1, A_V16, two B_sparse jobs) were deleted, not reused;
* run 1 of B_main is kept as `results/replication/B_main_run1.parquet` and is compared run-by-run with
  the deterministic re-run (an independent replication of all 720 runs up to floating-point chaos);
* the M0 verification is repeated at the end on an idle GPU (an intermediate repetition "failed" only the
  throughput criterion, 197 member-steps/s, because analysis jobs were sharing the GPU; its 60
  statistical checks passed with max discrepancy 5.15e-4).

Queue `q11` (started 13:12, replacing `q6` so that new sweeps come before the replication of the main
sweep) runs, in order: R0_fig1, A_V16, A_grok, R0_long, B_heads, mech_run B_heads, A_heads,
lag_profile A_heads / A_V16, B_sparse, B_postln, B_nope_diag, B_T256_a10, B_sparse_pe, B_T256_a02,
A_V32, histogram_oracle, B_main (--force), extrapolate B_main, mech_run B_main, verify_m0.

**Regime A debugged (14:30).** The first deterministic A_V16 run (fixed training set of 2048 sequences,
12 000 steps = 375 passes) ended with *deeper models and larger learning rates worse than the unigram
baseline* (e.g. 4 layers, RoPE, lr 1e-3: excess KL 6.0 on test vs 0.92 for unigram; training loss 0.31,
far below the entropy rate 1.84). Root cause: memorisation of the fixed training set, not an
optimisation failure - every model first learns the rule (minimum of the unseen-context KL between
step 600 and 9400 depending on lr and depth) and then becomes over-confident. End-of-training
numbers therefore measured memorisation speed. Fix (protocol, not task): early stopping with three
disjoint sets - the stopping step and learning rate are selected on the curve (validation) set and the
reported number is taken on the final (test) set at that step. Training code unchanged (same code
hash): the configs of A_V16 / A_V32 / A_heads now save a parameter snapshot at every evaluation
step and `src/analysis/early_stop.py` evaluates the snapshots on the final sets
(`final_curves.parquet`); `aggregate.py` adds the `es_*` columns and `best_es.parquet`. A_V16 is being
re-run with snapshots (queue `q12`, in parallel with `q11`). End-of-training numbers are kept and
reported next to the early-stopped ones.

**Paused at 17:00 (2026-12-08) at the user's request; to be resumed at night.** State on disk:
* complete with the final code (hash `4d26fd553f5bc3f5`): R0_fig1 (48 jobs), A_V16 (21 jobs, with snapshots), A_grok
  (9 jobs), R0_long 6 of 8 jobs (missing: loopL1_K4 x {gpt2, simple}); B_main still run 1 (old hash).
* `python -m src.analysis.rerun_check A_V16 255dc92`: the A_V16 re-run reproduces the first run bitwise
  (19 jobs with an earlier run in git, 285 runs, 8835 metrics, max |difference| = 0.0), although the GPU was shared
  with a second training process (`results/replication/A_V16_rerun.json`).
* early-stopping evaluation (`early_stop A_V16`): 13 of 21 jobs have `final_curves.parquet`; the rest is pending.
* Grokking check finished: 0 of 90 runs show delayed generalisation (all memorise; Figure 6).
* A_heads was redesigned before it ran: parents at lags (2, 5) and H in {1, 2}. Reason: with lags (1, 5) the
  nearer parent is the current token, so the 1-layer model needs a single attention lookup (measured on the
  early-stopped A_V16 models: both heads put 0.7-0.96 of their attention on offset 4) and a one-head run would
  not have tested a head budget.
* still to run (GPU, about 9-10 h): R0_long (2 jobs), B_heads, mech_run B_heads, A_heads, early_stop A_V16 (rest) /
  A_heads / A_V32, lag_profile A_V16 / A_heads, B_sparse, B_postln, B_nope_diag, B_T256_a10, B_sparse_pe,
  B_T256_a02, A_V32, histogram_oracle, B_main --force, extrapolate B_main, mech_run B_main, verify_m0 (idle GPU).

**Night run 2026-12-09.** Queue `q13` started 00:09. Finished: R0_long (8/8 jobs; every one of the 320 long-budget
runs leaves the unigram solution), `early_stop A_V16` (21/21), `lag_profile A_V16`, A_heads (16 jobs, 00:54-01:27).
At 01:29 Windows Update (`TrustedInstaller.exe`, event 1074) restarted the machine: `early_stop A_heads` was killed
(exit code 0x40010004) and every later queue entry failed immediately with 0xC000026B (DLL initialisation failed:
logoff in progress). No result file was damaged (all 16 A_heads jobs had finished; the 5 `final_curves.parquet`
written before the restart load correctly). Seven hours of GPU time were lost. The queue was restarted at 08:22 as
`q15`; the re-run of the main sweep now goes through `scripts/retrain_stale.py`, which retrains job by job and skips
jobs that already carry the current code hash, so a second interruption cannot discard finished work.

**Regime A head-budget diagnostic (A_heads, lags (2, 5)), early-stopped excess KL on the test set:** RoPE, one head:
1 layer 0.826 (the one-parent predictor scores 0.846), looped K=2 0.069, 2 layers 0.079; RoPE, two heads: 1 layer
0.052. Attention by offset: the one-head 1-layer model reads only the nearer parent; the one-head looped block
attends 3 positions back at iteration 1 and 1 position back at iteration 2 in 5/5 seeds (a relay: the far parent
reaches the query through the position of the near parent). With learned positions the one-head 1-layer model
splits its attention 0.68 / 0.29 over the two parents and reaches 0.117.
