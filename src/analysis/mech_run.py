"""Milestone 3 runner: per-site attention roles, causal ablations and composition tests.

For every selected job the best learning rate (results/summary/best.parquet) is analysed for all
seeds. Output: results/mech/<sweep>__<job>.json (+ .npz with example attention maps).

    python -m src.analysis.mech_run B_main L2__rope loopL1_K2__rope ...
"""
from __future__ import annotations

import json
import sys

import numpy as np
import pandas as pd
import torch

from ..data.oracles import make_eval_set, make_task
from ..train import EVAL_SEED, ROOT, load_ensemble
from .mech import ablation_table, attention_scores, excess_kl

N_EVAL, N_ATTN, MAX_OFFSET, MAP_T = 1024, 256, 12, 40


@torch.no_grad()
def offset_profile(model, x_in, **fw):
    """Mean attention as a function of the relative offset d = i - j (d = 0..MAX_OFFSET), per
    site and head, averaged over queries i >= MAX_OFFSET. Shape [sites, heads, MAX_OFFSET + 1]."""
    tap = {}
    model(x_in, tap=tap, **fw)
    T = x_in.shape[1]
    i = torch.arange(MAX_OFFSET, T, device=x_in.device)
    out = []
    for s in sorted(tap["attn"]):
        A = tap["attn"][s]
        out.append(torch.stack([A[:, :, i, i - d].mean((0, 2)) for d in range(MAX_OFFSET + 1)], -1).cpu())
    return torch.stack(out), {s: tap["attn"][s][0, :, :MAP_T, :MAP_T].cpu().numpy() for s in sorted(tap["attn"])}


def tolist(scores):
    return {k: (v.tolist() if torch.is_tensor(v) else v) for k, v in scores.items()}


def analyse(sweep: str, job: str):
    best = pd.read_parquet(ROOT / "results" / "summary" / "best.parquet")
    lr = float(best[(best.sweep == sweep) & (best.job == job)].lr.iloc[0])
    ens, members, final = load_ensemble(ROOT / "results" / sweep / job)
    task = make_task(final["job"]["task"])
    es = make_eval_set(task, N_EVAL, EVAL_SEED + 3, "cuda")
    x_in = es.x[:N_ATTN, :-1]
    cfg = ens.cfg
    out = {"sweep": sweep, "job": job, "lr": lr, "model_cfg": cfg.to_dict(), "n_eval": N_EVAL,
           "oracle_kl": es.oracle_kl(es.primary), "seeds": {}}
    maps = {}
    for idx, (mlr, seed) in enumerate(members):
        if abs(mlr - lr) > 1e-12:
            continue
        model = ens.member(idx)
        prof, ex = offset_profile(model, x_in)
        rec = {"scores": tolist(attention_scores(model, x_in)), "offset_profile": prof.tolist(),
               "ablations": ablation_table(model, es), "composition": []}
        # composition: knock out one head at an early site and re-measure the roles of later sites
        for s0 in range(cfg.n_sites - 1):
            for h in range(cfg.n_heads):
                for mode in ("zero", "uniform"):
                    sc = attention_scores(model, x_in, ablate={(s0, h): mode})
                    rec["composition"].append({"site": s0, "head": h, "mode": mode, "scores": tolist(sc),
                                               "kl": excess_kl(model, es, ablate={(s0, h): mode})})
        # looped models: excess KL when the loop is stopped after k iterations
        if cfg.loop_variant != "none":
            rec["truncate"] = {str(k): excess_kl(model, es, n_loops=k) for k in range(1, cfg.n_loops + 1)}
        out["seeds"][str(seed)] = rec
        for s, a in ex.items():
            maps[f"seed{seed}_site{s}"] = a
    maps["tokens"] = es.x[0, :MAP_T].cpu().numpy()
    d = ROOT / "results" / "mech"
    d.mkdir(parents=True, exist_ok=True)
    (d / f"{sweep}__{job}.json").write_text(json.dumps(out))
    np.savez_compressed(d / f"{sweep}__{job}.npz", **maps)
    # console summary (seed-averaged)
    S = [r["scores"] for r in out["seeds"].values()]
    for role in ("prev", "induction", "same", "self"):
        m = np.mean([s[role] for s in S], 0)
        print(f"  {role:<9} chance={S[0]['chance'][role]:.3f}  " + "  ".join("site%d:[%s]" % (i, " ".join(f"{v:.2f}" for v in row)) for i, row in enumerate(m)))
    A = pd.DataFrame([dict(r, seed=k) for k, v in out["seeds"].items() for r in v["ablations"]])
    base = A[A.kind == "baseline"].kl.mean()
    print(f"  baseline excess KL {base:.4f}")
    g = A[A.kind != "baseline"].groupby(["kind", "site", "head", "mode"], dropna=False).delta.agg(["mean", "std"]).reset_index()
    print(g.round(4).to_string(index=False))


def main():
    sweep, jobs = sys.argv[1], sys.argv[2:]
    from .aggregate import main as refresh_summary
    refresh_summary()  # the selected learning rates (best.parquet) must reflect the results currently on disk
    for j in jobs or sorted(p.parent.name for p in (ROOT / "results" / sweep).glob("*/final.json")):  # default: every job
        print(f"== {sweep}/{j}", flush=True)
        analyse(sweep, j)


if __name__ == "__main__":
    main()
