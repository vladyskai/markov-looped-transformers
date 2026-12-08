"""Information-theoretic limits of predictors that only see unigram statistics of the context.

A one-layer transformer without positional information outputs, at position t, a function of the
current token x_t and of the *frequencies* of the tokens x_0..x_t (attention weights are
normalised, so counts are only available up to scale; see the paper, Proposition 2). The best
predictor in a class of the form q(. | S) with S a statistic of the prefix is the conditional
expectation E[p_Bayes(. | x_0..x_t) | S], and its excess risk over the Bayes predictor,

    E KL(p_Bayes || E[p_Bayes | S]),

lower-bounds the excess KL of *every* model whose output depends on the prefix through S only.
We estimate it by Monte Carlo for two statistics:

  freq    S = (x_t, n_t / (t+1))      exact function class of 1-layer NoPE transformers
  count   S = (x_t, n_t)              additionally knows the position t (a larger class)

with n_t the vector of token counts of x_0..x_t. The conditional expectation is a table over the
cells of S, filled with the Bayes predictive of N_TRAIN fresh sequences. Two estimates bracket
the true value: evaluating the table on the sequences that built it is biased *down* (the table
overfits), evaluating it on held-out sequences is biased *up* (the table is noisy).

    python -m src.analysis.histogram_oracle            # all Regime B tasks found in results/

Output: results/summary/histogram_oracle.json
"""
from __future__ import annotations

import json
import sys
import time

import numpy as np
import torch

from ..data.markov import ICLMarkovTask
from ..data.oracles import bayes_bigram, kl, make_eval_set, token_counts
from ..train import EVAL_SEED, ROOT

N_TRAIN, BATCH, N_HELD_OUT, SEED = 2 ** 25, 2 ** 15, 4096, 777


def cell_ids(x: torch.Tensor, V: int):
    """Cell index of every input position for the two statistics. x [N,T+1] -> two long [N,T]."""
    assert V == 3, "the cell tables are written for V = 3"
    T = x.shape[1] - 1
    n = token_counts(x, V).long()                       # [N,T,V], counts of x_0..x_t
    cur = x[:, :-1]
    m = T + 1
    count_id = ((cur * m + n[..., 0]) * m + n[..., 1]) * m + n[..., 2]   # (x_t, n_t); t + 1 = sum(n_t)
    g = torch.gcd(torch.gcd(n[..., 0], n[..., 1]), n[..., 2])
    r = n // g[..., None]                               # reduced counts <=> frequency vector
    freq_id = ((cur * m + r[..., 0]) * m + r[..., 1]) * m + r[..., 2]
    return count_id, freq_id


def run(alpha: float, T: int, device="cuda", N_TRAIN=N_TRAIN):
    V = 3
    task = ICLMarkovTask(V, T, alpha)
    m = T + 1
    sizes = {"count": V * m * m * m, "freq": V * m * m * m}
    S = {k: torch.zeros(s, V, dtype=torch.float64, device=device) for k, s in sizes.items()}
    C = {k: torch.zeros(s, dtype=torch.float64, device=device) for k, s in sizes.items()}
    neg_ent, n_pos = 0.0, 0
    rng = np.random.default_rng([SEED, int(round(alpha * 1000)), T])
    ones = torch.ones(BATCH * T, dtype=torch.float64, device=device)
    t0 = time.perf_counter()
    for _ in range(N_TRAIN // BATCH):
        x, _ = task.sample([rng], BATCH, device)
        p = bayes_bigram(x, V, alpha)                   # [N,T,V] float64
        neg_ent += float((p * p.log()).sum())
        n_pos += p.shape[0] * p.shape[1]
        ids = dict(zip(("count", "freq"), cell_ids(x, V)))
        for k in S:
            S[k].index_add_(0, ids[k].reshape(-1), p.reshape(-1, V))
            C[k].index_add_(0, ids[k].reshape(-1), ones)
    es = make_eval_set(task, N_HELD_OUT, EVAL_SEED + 1, device)   # the sweeps' final evaluation set
    held_ids = dict(zip(("count", "freq"), cell_ids(es.x, V)))
    out = {"alpha": alpha, "T": T, "V": V, "n_train_sequences": N_TRAIN, "n_held_out_sequences": N_HELD_OUT,
           "seconds": None, "bayes_ce_held_out": es.oracle_ce()["bayes/all"]}
    for k in S:
        q = S[k] / C[k].clamp(min=1.0)[:, None]                    # conditional mean of the Bayes predictive
        occupied = C[k] > 0
        in_sample = (neg_ent - float((S[k][occupied] * q[occupied].log()).sum())) / n_pos
        qs = (S[k] + 1.0 / V) / (C[k][:, None] + 1.0)              # one pseudo-observation of the uniform law
        held = kl(es.refs["bayes"], qs[held_ids[k]].log())
        unseen = float((C[k][held_ids[k]] == 0).double().mean())
        out[k] = {"excess_kl_in_sample": in_sample, "excess_kl_held_out": float(held.mean()),
                  "n_cells_occupied": int(occupied.sum()), "held_out_fraction_in_unseen_cells": unseen,
                  "median_samples_per_cell": float(C[k][occupied].median())}
    out["seconds"] = time.perf_counter() - t0
    return out


def main():
    tasks = set()
    for fj in (ROOT / "results").glob("*/*/final.json"):
        t = json.loads(fj.read_text())["job"]["task"]
        if t["type"] == "icl_markov":
            tasks.add((float(t["alpha"]), int(t["T"])))
    if len(sys.argv) > 1:
        tasks = {(a, T) for a, T in tasks if T <= int(sys.argv[1])}
    path = ROOT / "results" / "summary" / "histogram_oracle.json"
    res = json.loads(path.read_text()) if path.exists() else {}
    for alpha, T in sorted(tasks):
        key = f"alpha={alpha:g},T={T}"
        if key in res and res[key]["n_train_sequences"] == N_TRAIN:
            continue
        res[key] = run(alpha, T)
        r = res[key]
        print(f"{key}: freq oracle {r['freq']['excess_kl_in_sample']:.5f} <= . <= {r['freq']['excess_kl_held_out']:.5f}   "
              f"count oracle {r['count']['excess_kl_in_sample']:.5f} <= . <= {r['count']['excess_kl_held_out']:.5f}   "
              f"({r['seconds']:.0f}s)", flush=True)
        path.write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
