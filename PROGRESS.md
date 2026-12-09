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

## Incident log: failures, root causes, fixes

Kept in the order in which they happened. Each entry names the root cause and what was done; none was worked
around by changing a threshold or dropping runs.

**1. Training was seeded but not bitwise deterministic (2026-12-08).** `python -m src.analysis.repro_check
B_main/L1__rope` retrained a stored job and found run-to-run differences of up to 1.2e-4 nats in a final metric
(2.5e-5 in excess KL). Root cause: the CUDA backward pass of embedding / `gather` accumulates gradients with a
nondeterministic scatter-add. `CUBLAS_WORKSPACE_CONFIG` alone does not remove it;
`torch.use_deterministic_algorithms(True)` does (two identical runs: max |difference| = 0.0 in every metric, same
wall-clock, no unsupported-op errors in any task type). Fix committed in d223cc7 (code hash `4d26fd553f5bc3f5`).
Consequences:
* every sweep was run or re-run with the deterministic code; results produced by intermediate code versions
  (R0_fig1, A_V16, two B_sparse jobs) were deleted, not reused;
* run 1 of the main sweep (code hash `f60b06787e87f593`) is kept as `results/replication/B_main_run1.parquet` and
  compared run by run with the deterministic re-run (section "Determinism and replication" below);
* `python -m src.analysis.rerun_check A_V16 255dc92`: a second training of A_V16 with the final code reproduces the
  first bitwise (19 jobs, 285 runs, 8835 metrics, max |difference| = 0.0), although the GPU was shared with a second
  training process (`results/replication/A_V16_rerun.json`).

**2. Regime A: deeper models worse than the unigram baseline at the end of training (2026-12-08).** The first A_V16
run (fixed training set of 2048 sequences, 12 000 steps = 375 passes) ended with deeper models and larger learning
rates worse than the unigram baseline (4 layers, RoPE, lr 1e-3: excess KL 6.0 on test against 0.92 for unigram;
training loss 0.31, far below the entropy rate 1.84). Root cause: memorisation of the fixed training set, not an
optimisation failure. Every model first learns the rule (minimum of the unseen-context KL between step 600 and
9400 depending on learning rate and depth) and then becomes over-confident, so end-of-training numbers measured
memorisation speed. Fix (protocol, not task): early stopping with three disjoint sets. The stopping step and
learning rate are selected on the validation set and the reported number is taken on the test set at that step.
Training code unchanged (same code hash): the Regime A configs save a parameter snapshot at every evaluation step,
`src/analysis/early_stop.py` evaluates the snapshots on the final sets, and `aggregate.py` adds the `es_*`
columns. End-of-training numbers are kept and reported next to the early-stopped ones.

**3. Head-budget diagnostic redesigned before it ran (2026-12-08).** With parents at lags (1, 5) the nearer parent
is the current token, so a 1-layer model needs a single attention lookup (measured on the early-stopped A_V16
models: both heads put 0.7 to 0.96 of their attention on offset 4) and a one-head run would not have tested a head
budget. A_heads uses lags (2, 5) and H in {1, 2}. The diagnostic was designed after seeing the A_V16 result; the
paper says so.

**4. Machine restarted by Windows Update during the night run (2026-12-09, 01:29).** Queue `q13` had started at
00:09 and finished R0_long, `early_stop A_V16`, `lag_profile A_V16` and A_heads (00:54 to 01:27). At 01:29 Windows
Update (`TrustedInstaller.exe`, event 1074) restarted the machine: `early_stop A_heads` was killed (exit code
0x40010004) and every later queue entry failed immediately with 0xC000026B (DLL initialisation failed: logoff in
progress). No result file was damaged. About seven hours of GPU time were lost. The queue was restarted at 08:22;
the re-run of the main sweep goes through `scripts/retrain_stale.py`, which retrains job by job and skips jobs that
already carry the current code hash, so a second interruption cannot discard finished work.

**5. T = 256 sweep ten times slower than expected (2026-12-09, 10:30 to 11:18).** The 1-layer job of B_T256_a10
took 1720 s and the 2-layer job ran at 2.9 iterations/s. Root cause: evaluation with 512 sequences per forward
pass at T = 256 committed 21 GB (14.8 GB dedicated plus 6.2 GB shared GPU memory, i.e. system RAM behind the
driver), and every evaluation then ran from shared memory. Fix: `eval_chunk: 128` in the two T = 256 configs (a
train-config option that only sets how many evaluation sequences go through one forward pass). The queue was
restarted (`q16`); the 1-layer job then ran at 43 iterations/s and finished in 221 s. The chunk size does not
change results: the job that had finished with chunk 512 and its repetition with chunk 128 agree to 4.4e-16 in all
124 stored metrics; the chunk-512 copy was deleted.

**6. M0 verification "failed" twice for reasons outside the statistics.** The first run failed 3 of 72 Monte-Carlo
checks because the sample size made the tolerance one to two standard errors (fixed by setting sample sizes before
sampling, see Milestone 0 above). A later repetition failed only the throughput criterion because analysis jobs
were sharing the GPU. The final repetition runs on an idle GPU as the last queue entry and is reported below.

<!-- BEGIN GENERATED MILESTONES -->
*This part of the file is generated by `python -m src.analysis.progress_md` from `paper/numbers.json`, which
`python -m src.analysis.make_numbers` builds from `results/`. Verdicts are computed from the criteria listed in
each table (`gates()` in `src/analysis/progress_md.py`). Excess KL is KL(reference || model) in nats per token on
the final evaluation set (Regime B: reference = Bayes predictor; 4096 sequences), mean over
5 seeds at the learning rate selected on a separate evaluation set, unless stated otherwise.*

## Milestone 0, final repetition on an idle GPU: **PASS**

Command: `python -m src.analysis.verify_m0` (numbers in `results/m0/verification.json`).

| Criterion | Verdict |
|---|---|
| all statistical checks pass | PASS |
| largest discrepancy below 1e-3 | PASS |
| verification script reports PASS (includes the throughput criterion) | PASS |

64 statistical checks, 0 failed, largest discrepancy 5.15e-04
(tolerance 1e-3); Bayes beats each baseline in 12 paired tests, smallest t statistic
108.4. Throughput: 514 member-steps/s for the 2-layer ensemble,
18.0 times the CPU.

## Milestone 1 - single-layer collapse against two layers: **PASS**

Commands: `python -m src.train configs/B_main.yaml` (final code: `python -m scripts.retrain_stale configs/B_main.yaml`),
`python -m src.train configs/R0_fig1.yaml`, `python -m src.train configs/R0_long.yaml`, then
`python -m src.analysis.aggregate` and `python -m src.analysis.stats`.

| Criterion | Verdict |
|---|---|
| Regime B: no 1-layer run escapes the in-context unigram solution | PASS |
| Regime B: the 2-layer model escapes in every run with positional encodings | PASS |
| Regime B: 2-layer excess KL below 0.01 nats with positional encodings | PASS |
| Regime 0: the 1-layer tied model without normalisation stays at the unigram loss at the smaller learning rate | PASS |

Regime B main sweep (48 jobs, 720 runs, 0 diverged; V = 3,
T = 128, Dirichlet(1); in-context unigram predictor 0.1271, escape threshold
0.0635):

| positions | 1 layer | 2 layers | looped L1, K = 2 | 1-layer runs escaped | 2-layer runs escaped | looped K = 2 runs escaped |
|---|---|---|---|---|---|---|
| RoPE | 0.0962 +- 0.0019 | 0.0046 +- 0.0006 | 0.0049 +- 0.0005 | 0/15 | 15/15 | 15/15 |
| learned | 0.0957 +- 0.0039 | 0.0018 +- 0.0004 | 0.0021 +- 0.0003 | 0/15 | 15/15 | 15/15 |
| none | 0.1181 +- 0.0006 | 0.0685 +- 0.0026 | 0.0702 +- 0.0009 | 0/15 | 0/15 | 0/15 |

* No 1-layer run escapes (0/45 over all positional schemes, learning rates and seeds); the best
  single run reaches 0.0886.
* Without positions the 1-layer model sits 0.007 nats above the proved floor for
  functions of unigram frequencies (0.1105 to 0.1111), so its failure is one of the
  function class and not of optimisation.
* Without positions neither the 2-layer nor the looped K = 2 model passes the escape threshold. Both pass the
  1-layer floor. This is reported as a negative result for the no-position setting, not smoothed over.
* Escape is fast where it happens: median escape step 200 (2 layers) and
  300 (looped K = 2), RoPE.

Regime 0 (the fixed binary chain of arXiv:2402.04161, p = 0.5, q = 0.8, 20 seeds,
500 steps): the 1-layer model with tied embeddings and no normalisation stays at the unigram loss at
learning rate 0.001 (0/20 seeds escape; median excess KL
0.0473, unigram 0.0473) and in
4/20 seeds at 0.002. In every other 1-layer configuration of the main
chain all runs escape (120/120), and on the control chain (p + q < 1) every run of every model
escapes (960/960). In the collapsing configuration the escaped fractions are
4/40 (1 layer), 34/40 (2 layers),
21/40 (looped K = 2, Fisher exact p = 3.6e-05
against 1 layer) and 36/40 (looped K = 4). With 8000 steps every
run leaves the unigram solution (40/40 for the 1-layer model, median escape step
760): on this chain the unigram solution is a plateau, not an end point.

## Milestone 2 - looped sweeps, efficiency, extrapolation: **PASS**

Commands: `python -m src.train configs/B_main.yaml`, `python -m src.analysis.extrapolate B_main`, the robustness
sweeps `configs/{B_heads,B_postln,B_sparse,B_sparse_pe,B_nope_diag,B_T256_a10,B_T256_a02}.yaml`,
`python -m src.analysis.histogram_oracle`, then `aggregate` and `stats`.

| Criterion | Verdict |
|---|---|
| at least one looped variant beats the 1-layer model, paired over seeds, p < 0.01 | PASS |
| every looped run with positional encodings escapes | PASS |
| looped-unrolled gap reported as mean and standard deviation over seeds | PASS |
| no diverged run; gradient norms finite for K >= 4 | PASS |
| loop extrapolation K_train = 3 evaluated at K_test in {1, 2, 3, 4, 6, 8} | PASS |
| length extrapolation T = 128 -> 512 evaluated | PASS |

**Looped against 1 layer.** All 36 of 36 looped configurations (three
variants, K in {2, 3, 4, 6}, three positional schemes) beat the 1-layer model of the same positional scheme, paired
over seeds: largest paired t-test p = 1.5e-06; exact permutation p =
0.0312 (its minimum with 5 seeds). At each learning rate separately,
108 of 108 tests give p <= 3.0e-04.
Escape fraction with positional encodings: 360/360 looped runs; worst run
0.0078.

**Looped against unrolled at equal depth** (looped minus unrolled, paired over seeds):

| positions | L1, K = 2: mean +- std (p) | largest absolute gap over variants and K in {2, 3, 4} | significant at 0.01 | of which looped worse |
|---|---|---|---|---|
| RoPE | +0.0003 +- 0.0002 (0.011) | 0.0007 | 1 of 9 | 1 |
| learned | +0.0003 +- 0.0005 (0.234) | 0.0003 | 0 of 9 | 0 |
| none | +0.0017 +- 0.0023 (0.175) | 0.0159 | 3 of 9 | 3 |

**Parameters and compute.** Looped K = 2: 50,499 parameters and
262,528 forward FLOPs per token; 2 layers: 100,483 parameters and
262,528 FLOPs per token. A K-looped block costs the compute of K layers at the parameters of one.

**Gradient stability.** 0 diverged runs. Largest pre-clipping gradient norm (mean over an
evaluation interval): 3.59 looped (up to K = 6), 1.93
unrolled.

**Loop extrapolation** (trained with K = 3, evaluated with K_test iterations; RoPE; excess KL):

| variant | K_test = 1 | 2 | 3 (training) | 4 | 6 | 8 |
|---|---|---|---|---|---|---|
| L1 (tied) | 0.2108 | 0.0243 | 0.0045 | 0.0084 | 0.0393 | 0.0866 |
| L2 (input injection) | 0.2092 | 0.0230 | 0.0047 | 0.0084 | 0.0287 | 0.0550 |
| L3 (step embedding) | 0.2302 | 0.0195 | 0.0045 | 0.0098 | 0.0514 | 0.1188 |

Looped models do not extrapolate in the number of iterations: they are calibrated to the training depth and get
worse with fewer and with more iterations. Reported as a negative result.

**Length extrapolation** (trained at T = 128, evaluated at T = 512; RoPE; excess KL by position range):

| model | 32-128 | 128-256 | 256-512 |
|---|---|---|---|
| 1 layer | 0.1055 | 0.1433 | 0.1664 |
| 2 layers | 0.0034 | 0.0058 | 0.0295 |
| looped L1, K = 2 | 0.0035 | 0.0064 | 0.0202 |
| 4 layers | 0.0025 | 0.0038 | 0.0107 |
| looped L1, K = 4 | 0.0028 | 0.0041 | 0.0124 |
| in-context unigram | 0.1369 | 0.1507 | 0.1531 |

**Robustness sweeps** (RoPE unless stated; excess KL at the selected learning rate; escaped runs over all learning rates):

| setting | in-context unigram | 1 layer | 2 layers | looped L1, K = 2 | gap K = 2 (p) | 1-layer runs escaped | looped runs escaped |
|---|---|---|---|---|---|---|---|
| alpha = 0.2 | 0.2799 | 0.1207 | 0.0169 | 0.0173 | +0.0004 (0.270) | 11/15 | 180/180 |
| alpha = 0.2, learned | 0.2799 | 0.1019 | 0.0033 | 0.0030 | -0.0002 (0.416) | 15/15 | 15/15 |
| alpha = 0.2, no positions | 0.2799 | 0.2156 | 0.0783 | 0.0851 | +0.0067 (0.021) | 0/15 | 15/15 |
| T = 256 | 0.1385 | 0.1083 | 0.0030 | 0.0034 | +0.0004 (0.047) | 0/15 | 60/60 |
| T = 256, alpha = 0.2 | 0.2832 | 0.1209 | 0.0109 | 0.0113 | +0.0005 (0.083) | 11/15 | 60/60 |
| one head | 0.1271 | 0.1147 | 0.0064 | 0.0073 | +0.0009 (0.014) | 0/15 | 15/15 |
| four heads | 0.1271 | 0.0907 | 0.0040 | 0.0042 | +0.0002 (0.119) | 0/15 | 15/15 |
| post-LayerNorm | 0.1271 | not run | 0.0042 | 0.0049 | +0.0007 (0.028) | not run | 40/45 |

Findings that qualify the headline, kept in the paper as they are:

* Post-LayerNorm: the looped K = 2 block has not escaped at the smallest learning rate after 10000 steps
  (0/5 seeds, excess KL 0.0814); the 2-layer model escapes
  there in 5/5. Not trained longer; slow or stuck is undecided.
* Sparse prior: the 1-layer model passes the escape threshold fixed in advance (0.1400) in
  11/15 runs with RoPE and 15/15 with learned positions, while
  staying 31 times (learned) further from Bayes than depth 2; at
  T = 256 with RoPE it passes in 11/15 runs and stays
  11 times further. The threshold
  was not changed after the fact. Without positions no 1-layer run escapes (0/15) and
  the model sits 0.015 above the frequency floor (0.1983 to
  0.2002).
* No positions, depth 4: looped 0.0360 against unrolled 0.0201 (gap
  +0.0159, p = 0.015). With 4 heads
  the gap stays (+0.0095, p = 0.002); with
  40000 steps it shrinks to +0.0035 +-
  0.0047 (p = 0.167).

**Regime A** (fixed sparse-lag chain, V = 16, parents at lags (1, 5), 2048
training sequences; excess KL to the true kernel, early-stopped on a validation set because every model memorises
the training set; 81.6 % of test contexts are unseen in training):

| model (RoPE) | early-stopped excess KL | unseen minus seen contexts | end of training, unseen contexts |
|---|---|---|---|
| 1 layer | 0.0388 | +0.0006 | 0.0419 |
| 2 layers | 0.0685 | n/a | 0.1885 |
| looped L1, K = 2 | 0.0679 | +0.0013 | 0.1021 |

On this chain a single layer with positional encodings is the best model: at matched learning rate every deeper or
looped configuration is worse (36 of 36 configurations,
180/180 seeds). Regime A as specified therefore does not show a single-layer
limitation; this is stated in the paper. Models with positions pass the one-parent level in 210/210 runs,
models without positions in 0/105.

With V = 32 (same 8192 training sequences, 56.6 % of test contexts unseen)
models with positions pass the one-parent level in 150/150 runs and models without positions in
0/75; early-stopped excess KL with RoPE: 1 layer 0.1545 +-
0.0743, 2 layers 0.1161, looped K = 2 0.1251
(one-parent predictor 0.9356). The advantage of the 1-layer model does not repeat here (a deeper or
looped model is worse in 8 of 24 matched comparisons;
2 layers against 1 layer p = 0.309). Most models are still improving when training
stops and single RoPE seeds are slow, so this sweep is less conclusive than V = 16.

## Milestone 3 - mechanism and causal ablations: **PASS**

Commands: `python -m src.analysis.mech_run B_main`, `python -m src.analysis.mech_run B_heads`,
`python -m src.analysis.mech_summary`, `python -m src.analysis.lag_profile A_V16`, `python -m src.analysis.lag_profile A_heads`,
`python -m src.train configs/A_grok.yaml`, `python -m src.train configs/A_heads.yaml`,
`python -m src.analysis.early_stop A_heads`.

| Criterion | Verdict |
|---|---|
| previous-token and induction scores above 0.85 in 2-layer and looped models (RoPE) | PASS |
| ablating either head raises the excess KL above the in-context unigram level | PASS |
| role switch across iterations measured (the looped previous-token head is an induction head at iteration 2) | PASS |
| grokking check run on Regime A | PASS |
| one-head tests of head-budget contention run in both regimes | PASS |

Role scores and causal ablations (Regime B main setting, RoPE, mean over 5 seeds; score of uniform
attention: previous-token 0.0349, induction 0.3946):

| quantity | 2 layers | looped L1, K = 2 |
|---|---|---|
| previous-token score of the previous-token head (layer / iteration 1) | 0.9750 | 0.9427 |
| induction score of the induction head (layer / iteration 2) | 0.9357 | 0.9108 |
| excess KL, intact | 0.0039 | 0.0042 |
| increase when the previous-token head is zeroed | 0.1525 | 0.1421 |
| increase when the induction head is zeroed | 0.1702 | 0.1677 |
| induction score after replacing the first attention pattern by uniform attention | 0.4471 | 0.4464 |
| excess KL after that replacement | 0.1960 | 0.1606 |
| increase when the first MLP is zeroed | 0.1404 | 0.2810 |

* **Role switching across iterations.** In the looped block the head that is the previous-token head at iteration 1
  (score 0.9427) has previous-token score
  0.0409 and induction score
  0.8712 at iteration 2. The strongest induction head of iteration 2
  is that same head in 2/5 seeds.
* **Head-budget contention, tested directly.** With one head the looped block still escapes in
  15/15 runs (0.0073 against 0.0064 for two layers
  with one head each and 0.1147 for one layer). Its single head has previous-token score
  0.5707 at iteration 1 and induction score
  0.8535 at iteration 2. Weight tying does not force the block to divide heads
  between roles; the roles are separated in time. The small looped-unrolled gap with positions is therefore not
  explained by head contention.
* **Regime A head budget** (parents at lags (2, 5), early-stopped excess KL): one head, 1 layer
  0.8262 (one-parent predictor 0.8462); one head, looped K = 2
  0.0687 (p = 2.6e-07 against 1 layer); one
  head, 2 layers 0.0791; two heads, 1 layer 0.0522. The one-head
  looped block reads offset 3 at iteration 1 and offset 1 at
  iteration 2 in 5/5 seeds (a relay through the position of the nearer
  parent).
* **Grokking check** (Regime A, 256 training sequences, 20000 steps, weight decay in
  {0, 0.1, 1}): 0 of 90 runs show delayed generalisation; 90
  memorise. Reported as a negative result.
* **Without positions** no previous-token head forms (score 0.0399); a weaker
  induction-like pattern does (0.6826 looped,
  0.7083 unrolled). Not reverse-engineered further.

## Determinism and replication

The first run of the main sweep was seeded but not bitwise deterministic (CUDA scatter-add in the backward pass of
embedding lookups). After the fix every sweep was run with the deterministic code. Final code used for the main
sweep everywhere: yes. Run-by-run comparison of the first run with the deterministic re-run
(720 runs): largest absolute difference in excess KL 6.57e-03, median
2.96e-09, with positional encodings 6.57e-03; escape verdicts that changed:
0. Exact re-run of a sweep with the final code (A_V16, 285 runs,
8835 metrics): largest difference 0.

Compute: 14 sweeps, 220 jobs, 4655 training runs,
14.6 GPU-hours of training in the final results.
<!-- END GENERATED MILESTONES -->

## Milestone 4 - figures: **PASS**

Command (part of `run_all.sh`, final run of 2026-12-09 23:32-23:46): `python -W error -m src.analysis.make_figures`

```
wrote figures/fig1_architectures.pdf
wrote figures/fig2_dynamics.pdf
wrote figures/fig3_efficiency.pdf
wrote figures/fig4_mechanism.pdf
wrote figures/fig5_generalisation.pdf
wrote figures/fig6_head_budget.pdf
wrote figures/fig7_grokking.pdf
```

| criterion | result |
|---|---|
| `make_figures.py` reads only from `results/` | PASS: no number is typed into the script; audit check "figures identical to regeneration from results/" |
| Figures 1-5 as specified, plus head budget (6) and grokking check (7) | PASS: 7 figure files, each included in the paper (audit) |
| vector PDF, no bitmaps | PASS (audit check "figures are one-page vector PDFs without bitmaps") |
| colour-blind-safe palette, seed variance shown | PASS: Okabe-Ito colours; bands or whiskers over 5 seeds in every panel with seeds |
| no overlapping text or legends | PASS: every figure rendered to an image and inspected after the last data change; runs with `-W error`, so a layout warning stops the build |

## Milestone 5 - manuscript and audit: **PASS**

Final end-to-end run with the single script, `AUDIT_FLAGS=--skip-git bash run_all.sh` (the git check is run after
the commit, see below). Wall clock 14 minutes with all training results present; exit code 0.

```
== unit tests
37 passed in 4.76s
== Milestone 0: oracles, data generators, throughput (run on an idle GPU)
 "n_checks": 64, "n_failed": 0, "PASS": true
== sweep ... (14 sweeps, every job skipped because its result exists)
== aggregation and statistics
== extrapolation, mechanistic analysis, information-theoretic floor (need checkpoints / GPU)
== figures, numbers, tables, milestone report
wrote 6890 numbers to paper/numbers.tex
M0 PASS []
M1 PASS []
M2 PASS []
M3 PASS []
== paper
== audit
[PASS] numbers.tex identical to regeneration from results/: 6890 values
[PASS] tables identical to regeneration: 7 tables
[PASS] qualitative claims hold: 72 claims
[PASS] every \res key is defined: 429 distinct keys used
[PASS] no unlisted numeric literal in the paper source: 19 allow-listed literals
[PASS] allow-listed code constants match the code: initialisation std 0.02 / sqrt(2 D)
[PASS] every figure file is included in the paper and vice versa: 7 figures
[PASS] figures are one-page vector PDFs without bitmaps
[PASS] figures identical to regeneration from results/ (no warnings)
[PASS] LaTeX log free of undefined / multiply-defined references and citations
[PASS] LaTeX log free of errors
[PASS] BibTeX ran without warnings
[PASS] PDF contains no '??': 27 pages
[PASS] main.pdf is newer than all of its sources
[PASS] every citation key exists in references.bib: []
[PASS] every bibliography entry is cited: []
[PASS] every run's code hash is the training code of a commit in this repository: 220 jobs, 1 code versions: 4d26fd553f5bc3f5@46be3ca (14 sweeps)
[PASS] diverged runs are reported, not hidden: 0 diverged members in total (counted in results/summary/runs.parquet)
[PASS] every job of every sweep in configs/ has a result: 0 missing
[PASS] all results were produced by the current training code: code hash 4d26fd553f5bc3f5
[PASS] PROGRESS.md milestone sections identical to regeneration
[PASS] milestone gates M0-M3 pass

AUDIT PASS: 22/22 checks passed
```

What the run changed in the repository, compared with the commit before it: the PDF (build date), the throughput
measurements of the Milestone-0 verification (867 against 869 member-steps/s and similar; they are timings), and one
added oracle (frequency floor for alpha = 0.2 at T = 256). Every number derived from training or analysis results was
reproduced exactly.

| criterion | result |
|---|---|
| LaTeX manuscript `paper/main.tex`, compiled `paper/main.pdf` | PASS: 27 pages, pdflatex + bibtex |
| every number verified programmatically | PASS: every number in the text is a generated key; 6890 values and 7 tables identical to a regeneration; 72 qualitative claims asserted at build time; no unlisted numeric literal |
| clean compile, no `??` | PASS: no errors, no undefined references or citations, no BibTeX warnings |
| citations are real | PASS: 35 entries, each with a "verified:" line naming the page it was checked against; every entry cited and every key defined |
| all results from one code version | PASS: 220 jobs, code hash 4d26fd553f5bc3f5 |
| `git status` clean | PASS after the final commit (`python -m src.analysis.audit`, 23 checks including git) |
