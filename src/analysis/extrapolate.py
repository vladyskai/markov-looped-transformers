"""Post-hoc evaluation of trained checkpoints outside their training configuration.

  loops    looped models evaluated with K_test iterations in {1, 2, 3, 4, 6, 8}
  length   every model evaluated at context length T_test in {128, 256, 512} (learned absolute
           positions cannot be evaluated beyond their table and are recorded as NaN)

Writes results/extrap/<sweep>.parquet with one row per (job, lr, seed, K_test, T_test, bucket),
where ``bucket`` is a range of input positions (the excess KL is position-resolved because the
Bayes predictor itself improves with context).

    python -m src.analysis.extrapolate B_main [--only SUBSTR]
"""
from __future__ import annotations

import argparse

import numpy as np
import pandas as pd
import torch

from ..data.oracles import make_eval_set, make_task
from ..train import EVAL_SEED, ROOT, evaluate, load_ensemble

K_TESTS = (1, 2, 3, 4, 6, 8)
T_TESTS = (128, 256, 512)
BUCKETS = ((0, 32), (32, 128), (128, 256), (256, 512))
N_EVAL = 1024  # held-out sequences per evaluation


def bucketed_eval_set(task, T, n, device):
    es = make_eval_set(task, n, EVAL_SEED + 2, device, T=T)
    pos = torch.arange(T, device=device)
    for lo, hi in BUCKETS:
        if lo < T:
            es.masks[f"{lo}-{min(hi, T)}"] = es.masks["all"] & ((pos >= lo) & (pos < hi))[None, :]
    return es


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("sweep")
    ap.add_argument("--only", default=None)
    ap.add_argument("--n", type=int, default=N_EVAL)
    args = ap.parse_args()
    rows, sets = [], {}
    for jd in sorted((ROOT / "results" / args.sweep).iterdir()):
        if not (jd / "final.json").exists() or (args.only and args.only not in jd.name):
            continue
        ens, members, final = load_ensemble(jd)
        job, cfg, prim = final["job"], ens.cfg, final["primary_ref"]
        task = make_task(job["task"])
        Ks = K_TESTS if cfg.loop_variant != "none" else (cfg.n_loops,)
        for T in T_TESTS:
            if T < task.T:
                continue
            for K in Ks:
                if K != cfg.n_loops and T != task.T:
                    continue  # loop and length extrapolation are varied one at a time
                if cfg.pos_enc == "learned" and T > cfg.max_len:
                    res = None
                else:
                    if (job["task"]["alpha"], T) not in sets:
                        sets[(job["task"]["alpha"], T)] = bucketed_eval_set(task, T, args.n, "cuda")
                    res = evaluate(ens, sets[(job["task"]["alpha"], T)], chunk=256 if T <= 256 else 64, n_loops=K)
                for i, (lr, seed) in enumerate(members):
                    buckets = ["all"] + [f"{lo}-{min(hi, T)}" for lo, hi in BUCKETS if lo < T]
                    for b in buckets:
                        rows.append({"sweep": args.sweep, "job": jd.name, "lr": lr, "seed": seed, "K_train": cfg.n_loops,
                                     "K_test": K, "T_train": task.T, "T_test": T, "bucket": b,
                                     "excess_kl": float(res[f"kl_{prim}/{b}"][i]) if res else np.nan,
                                     "kl_ic_unigram_ref": np.nan})
        print(f"{jd.name}: done", flush=True)
        del ens
        torch.cuda.empty_cache()
    out = ROOT / "results" / "extrap"
    out.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(rows).drop(columns=["kl_ic_unigram_ref"])
    # reference oracles on the same sets (constants per (alpha, T, bucket))
    ref_rows = []
    for (alpha, T), es in sets.items():
        ok = es.oracle_kl(es.primary)
        for k, v in ok.items():
            ref, b = k.split("/")
            ref_rows.append({"alpha": alpha, "T_test": T, "bucket": b, "oracle": ref, "excess_kl": v})
    suffix = f"_{args.only}" if args.only else ""
    df.to_parquet(out / f"{args.sweep}{suffix}.parquet", index=False)
    pd.DataFrame(ref_rows).to_parquet(out / f"{args.sweep}{suffix}_oracles.parquet", index=False)
    print(f"wrote {len(df)} rows")


if __name__ == "__main__":
    main()
