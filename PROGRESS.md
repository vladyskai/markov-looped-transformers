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
