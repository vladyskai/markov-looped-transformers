"""Regime A mechanism: which lag does each head attend to at each block application?

For every job of a sparse-lag sweep, at its selected learning rate and for every seed, with the parameters of the
early-stopped step (selected on the validation set; the end-of-training parameters are a memorised state):
  * the mean attention as a function of the relative offset d = i - j (key j, query i) per site and head,
  * the excess KL (to the true kernel, unseen contexts) after zeroing a head's output at one site.
The chain's parents sit at offsets (lag - 1) from the query, because input position i predicts x_{i+1}.

Output: results/mech/lag_<sweep>.parquet (rows: job, seed, site, head, offset, attention) and
results/mech/lag_<sweep>_ablation.parquet (rows: job, seed, site, head, baseline_kl, kl_zero).

    python -m src.analysis.lag_profile A_heads
"""
from __future__ import annotations

import sys

import pandas as pd
import torch

from ..data.oracles import make_eval_set, make_task
from ..train import EVAL_SEED, ROOT, load_ensemble
from .mech import excess_kl
from .mech_run import MAX_OFFSET, offset_profile

N_EVAL, N_ATTN = 1024, 256


def main():
    sweep = sys.argv[1]
    job_dirs = sorted(p.parent for p in (ROOT / "results" / sweep).glob("*/final.json"))
    if not all((jd / "final_curves.parquet").exists() for jd in job_dirs):
        from .early_stop import run_job
        for jd in job_dirs:
            if not (jd / "final_curves.parquet").exists():
                run_job(jd)
    from .aggregate import main as refresh_summary
    refresh_summary()
    best = pd.read_parquet(ROOT / "results" / "summary" / "best_es.parquet")
    runs = pd.read_parquet(ROOT / "results" / "summary" / "runs.parquet")
    rows, abl = [], []
    for jd in job_dirs:
        job = jd.name
        lr = float(best[(best.sweep == sweep) & (best.job == job)].lr.iloc[0])
        sel = runs[(runs.sweep == sweep) & (runs.job == job) & ((runs.lr - lr).abs() < 1e-12)]
        stop = {int(r.seed): int(r.es_step) for r in sel.itertuples()}      # early-stopping step of every seed
        for step in sorted(set(stop.values())):
            ens, members, final = load_ensemble(jd, snapshot=step)
            task = make_task(final["job"]["task"])
            es = make_eval_set(task, N_EVAL, EVAL_SEED + 3, "cuda")
            x_in = es.x[:N_ATTN, :-1]
            cfg = ens.cfg
            for idx, (mlr, seed) in enumerate(members):
                if abs(mlr - lr) > 1e-12 or stop[int(seed)] != step:
                    continue
                model = ens.member(idx)
                prof, _ = offset_profile(model, x_in)           # [sites, heads, MAX_OFFSET + 1]
                base = excess_kl(model, es, mask="unseen")
                for s in range(prof.shape[0]):
                    for h in range(prof.shape[1]):
                        for d in range(MAX_OFFSET + 1):
                            rows.append({"sweep": sweep, "job": job, "seed": seed, "step": step, "site": s, "head": h, "offset": d,
                                         "attention": float(prof[s, h, d])})
                        abl.append({"sweep": sweep, "job": job, "seed": seed, "step": step, "site": s, "head": h, "baseline_kl": base,
                                    "kl_zero": excess_kl(model, es, mask="unseen", ablate={(s, h): "zero"})})
        print(f"{job}: done ({cfg.n_sites} sites, {cfg.n_heads} heads)", flush=True)
    d = ROOT / "results" / "mech"
    d.mkdir(parents=True, exist_ok=True)
    df, da = pd.DataFrame(rows), pd.DataFrame(abl)
    df.to_parquet(d / f"lag_{sweep}.parquet", index=False)
    da.to_parquet(d / f"lag_{sweep}_ablation.parquet", index=False)
    lags = [int(l) - 1 for l in final["job"]["task"]["lags"]]
    piv = df[df.offset.isin(lags)].groupby(["job", "site", "head", "offset"]).attention.mean().unstack("offset")
    pd.set_option("display.width", 200); pd.set_option("display.max_rows", 500)
    print(piv.round(2).to_string())
    print(da.groupby(["job", "site", "head"])[["baseline_kl", "kl_zero"]].mean().round(4).to_string())


if __name__ == "__main__":
    torch.set_grad_enabled(False)
    main()
