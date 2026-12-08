"""Collect every trained job into tidy tables and run the pre-registered statistical comparisons.

Outputs (results/summary/):
  runs.parquet      one row per (sweep, job, lr, seed): final metrics, params, FLOPs, flags
  configs.parquet   one row per (sweep, job, lr): mean/std over seeds, escape fraction
  best.parquet      one row per (sweep, job): the learning rate with the lowest mean excess KL on
                    the *curve* evaluation set (disjoint from the final set used for reporting)
  oracles.parquet   reference predictors (Bayes, kernel, unigram, ...) on the curve and final sets
  configs_es.parquet, best_es.parquet   the same with early stopping, for sweeps trained on a fixed training set
                    (Regime A): per run the stopping step is the minimum of the curve-set (validation) excess KL
                    and the reported value is the final-set excess KL at that step (columns es_* of runs.parquet)

Definitions
  excess KL   KL(reference || model) for the task's primary reference (exact Bayes in Regime B,
              the true kernel in Regimes 0 and A), nats/token on the final evaluation set.
  escaped     excess KL < 1/2 * excess KL of the task's unigram-type oracle (in-context unigram
              in Regime B, stationary unigram in Regime 0, lag-1 oracle in Regime A).
  escape_step first evaluation step from which the excess KL on the curve set stays below that
              threshold until the end of training (NaN if it never does).

    python -m src.analysis.aggregate
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

from ..train import ROOT

COLLAPSE_REF = {"icl_markov": "ic_unigram", "binary_markov": "unigram", "sparse_lag": "lag1"}


def collect(results: Path = ROOT / "results") -> pd.DataFrame:
    rows = []
    for fj in sorted(results.glob("*/*/final.json")):
        r = json.loads(fj.read_text())
        job, mc, prim = r["job"], r["model_cfg"], r["primary_ref"]
        cref = COLLAPSE_REF[job["task"]["type"]]
        curves = pd.read_parquet(fj.parent / "curves.parquet")
        last = curves[curves.step == curves.step.max()].set_index(["lr", "seed"])
        key = f"test/kl_{prim}/all"
        thr = 0.5 * r["oracle_kl"]["test"][f"{cref}/all"]
        arch = job["name"].split("__")[0]
        fc_path = fj.parent / "final_curves.parquet"   # final-set metrics of every snapshot (src/analysis/early_stop.py)
        fcurves = pd.read_parquet(fc_path) if fc_path.exists() else None
        for m in r["members"]:
            c = curves[(curves.lr == m["lr"]) & (curves.seed == m["seed"])]
            es = {}
            if fcurves is not None:
                f = fcurves[(fcurves.lr == m["lr"]) & (fcurves.seed == m["seed"])].set_index("step")
                val = c[c.step.isin(f.index)].set_index("step")[key]      # validation curve at the snapshot steps
                s_star = int(val.idxmin())                                 # early stopping: selected on the curve set ...
                es = {"es_step": s_star, "es_select_kl": float(val.loc[s_star]),
                      "es_kl": float(f.loc[s_star, key])}                  # ... reported on the final set
                es.update({"es_" + k.replace("test/", ""): float(v) for k, v in f.loc[s_star].items()
                           if k.startswith("test/kl_") and k != key})
                es.update({"es_" + k: float(v) for k, v in f.loc[s_star].items() if k.startswith("train/kl_")})
            above = c[c[key] >= thr]   # escape step: first evaluation after which the curve stays below the threshold
            later = c[c.step > above.step.max()] if len(above) else c
            rows.append({
                "sweep": job["sweep"], "job": job["name"], "arch": arch,
                "task": job["task"]["type"], "T": job["task"]["T"], "alpha": job["task"].get("alpha", np.nan),
                "n_layers": mc["n_layers"], "n_loops": mc["n_loops"], "variant": mc["loop_variant"],
                "depth": mc["n_layers"] * mc["n_loops"], "pos_enc": mc["pos_enc"], "n_heads": mc["n_heads"],
                "d_model": mc["d_model"], "norm": mc["norm"], "tie": mc["tie_embeddings"],
                "weight_decay": job["train"].get("weight_decay", 0.0),
                "lr": m["lr"], "seed": m["seed"], "n_params": r["n_params"], "flops_per_token": r["flops_per_token"],
                "excess_kl": m[key], "ce": m["test/ce/all"], "select_kl": float(last.loc[(m["lr"], m["seed"]), key]),
                "collapse_threshold": thr, "escaped": bool(m[key] < thr), "diverged": m["diverged"],
                "escape_step": float(later.step.min()) if len(later) else np.nan,
                "final_grad_norm": float(c.grad_norm.iloc[-1]), "max_grad_norm": float(c.grad_norm.max()),
                "member_wall_s": r["wall_time_s"] / r["ensemble_size"],
                **{k.replace("test/", ""): v for k, v in m.items() if k.startswith("test/kl_") and k != key},
                **{k: v for k, v in m.items() if k.startswith("train/")},
                **es,
            })
    return pd.DataFrame(rows)


def oracle_table(results: Path = ROOT / "results") -> pd.DataFrame:
    """Cross-entropy and excess KL of every reference predictor on the evaluation sets of each job:
    the *final* set (copied from final.json) and the *curve* set used for learning curves (recomputed
    here from the job's task config; the sets are deterministic functions of the config and seed)."""
    from ..data.markov import SparseLagTask
    from ..data.oracles import make_eval_set, make_task, sparse_lag_eval
    from ..train import EVAL_SEED
    rows, cache = [], {}
    for fj in sorted(results.glob("*/*/final.json")):
        r = json.loads(fj.read_text())
        job = r["job"]
        n = job["train"].get("n_eval_curve", 512)
        ck = json.dumps([job["task"], n], sort_keys=True)
        if ck not in cache:
            task = make_task(job["task"])
            sets = {"test": make_eval_set(task, n, EVAL_SEED, "cpu")}
            if isinstance(task, SparseLagTask):
                sets["train"] = sparse_lag_eval(task, task.train_x[:n])
            cache[ck] = {sn: (es.oracle_ce(), es.oracle_kl(es.primary)) for sn, es in sets.items()}
        both = {"curve": cache[ck], "final": {sn: (r["oracle_ce"][sn], r["oracle_kl"][sn]) for sn in r["oracle_ce"]}}
        for which, d in both.items():
            for split, (ce, kl) in d.items():
                for k, v in ce.items():
                    ref, mask = k.split("/")
                    rows.append({"sweep": job["sweep"], "job": job["name"], "set": which, "split": split, "oracle": ref,
                                 "mask": mask, "ce": v, "excess_kl": kl.get(k, 0.0 if ref == r["primary_ref"] else np.nan)})
    return pd.DataFrame(rows)


def summarise(runs: pd.DataFrame):
    g = runs.groupby(["sweep", "job", "lr"], sort=False)
    cfg = g.agg(arch=("arch", "first"), pos_enc=("pos_enc", "first"), variant=("variant", "first"),
                n_layers=("n_layers", "first"), n_loops=("n_loops", "first"), depth=("depth", "first"),
                n_heads=("n_heads", "first"), n_params=("n_params", "first"), flops_per_token=("flops_per_token", "first"),
                kl_mean=("excess_kl", "mean"), kl_std=("excess_kl", "std"), kl_min=("excess_kl", "min"),
                kl_max=("excess_kl", "max"), select_kl=("select_kl", "mean"), escape_frac=("escaped", "mean"),
                escape_step=("escape_step", "median"), n_seeds=("seed", "count"), n_diverged=("diverged", "sum"),
                max_grad_norm=("max_grad_norm", "max")).reset_index()
    best = cfg.loc[cfg.groupby(["sweep", "job"], sort=False).select_kl.idxmin()].reset_index(drop=True)
    return cfg, best


def summarise_early_stopping(runs: pd.DataFrame):
    """Per (sweep, job, lr): mean/std over seeds of the early-stopped final-set excess KL, and per (sweep, job) the
    learning rate with the lowest mean *validation* KL at the stopping step. Empty if no sweep has snapshots."""
    if "es_kl" not in runs or runs.es_kl.isna().all():
        return pd.DataFrame(), pd.DataFrame()
    r = runs[runs.es_kl.notna()]
    cfg = r.groupby(["sweep", "job", "lr"], sort=False).agg(
        arch=("arch", "first"), pos_enc=("pos_enc", "first"), n_params=("n_params", "first"),
        es_kl_mean=("es_kl", "mean"), es_kl_std=("es_kl", "std"), es_select_kl=("es_select_kl", "mean"),
        es_step=("es_step", "median"), end_kl_mean=("excess_kl", "mean"), n_seeds=("seed", "count")).reset_index()
    best = cfg.loc[cfg.groupby(["sweep", "job"], sort=False).es_select_kl.idxmin()].reset_index(drop=True)
    return cfg, best


def paired_test(runs: pd.DataFrame, a: pd.Series, b: pd.Series, metric="excess_kl") -> dict:
    """Paired comparison of two (sweep, job, lr) configurations across their common seeds.
    One-sided alternative: configuration ``a`` has the lower metric. Returns t-test and exact
    sign-flip permutation p-values (the latter is bounded below by 2^-n)."""
    ra = runs[(runs.sweep == a.sweep) & (runs.job == a.job) & (runs.lr == a.lr)].set_index("seed")[metric]
    rb = runs[(runs.sweep == b.sweep) & (runs.job == b.job) & (runs.lr == b.lr)].set_index("seed")[metric]
    seeds = sorted(set(ra.index) & set(rb.index))
    d = (rb.loc[seeds] - ra.loc[seeds]).to_numpy()
    t = stats.ttest_1samp(d, 0.0, alternative="greater")
    signs = np.array(np.meshgrid(*[[-1, 1]] * len(d))).reshape(len(d), -1).T
    perm_p = float(((signs * d).mean(1) >= d.mean() - 1e-15).mean())
    return {"n": len(d), "mean_diff": float(d.mean()), "std_diff": float(d.std(ddof=1)), "t": float(t.statistic),
            "p_t": float(t.pvalue), "p_perm": perm_p, "a_mean": float(ra.loc[seeds].mean()), "b_mean": float(rb.loc[seeds].mean())}


def main():
    out = ROOT / "results" / "summary"
    out.mkdir(parents=True, exist_ok=True)
    runs = collect()
    cfg, best = summarise(runs)
    runs.to_parquet(out / "runs.parquet", index=False)
    cfg.to_parquet(out / "configs.parquet", index=False)
    best.to_parquet(out / "best.parquet", index=False)
    oracle_table().to_parquet(out / "oracles.parquet", index=False)
    es_cfg, es_best = summarise_early_stopping(runs)
    if len(es_best):
        es_cfg.to_parquet(out / "configs_es.parquet", index=False)
        es_best.to_parquet(out / "best_es.parquet", index=False)
    pd.set_option("display.width", 250); pd.set_option("display.max_rows", 500)
    print(best[["sweep", "job", "lr", "n_params", "kl_mean", "kl_std", "escape_frac", "escape_step", "n_diverged"]].to_string(index=False))


if __name__ == "__main__":
    main()
