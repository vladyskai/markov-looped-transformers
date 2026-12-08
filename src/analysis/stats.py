"""Statistical comparisons for Milestones 1-2 (reads results/summary/*.parquet from aggregate.py).

For every sweep and every "group" (jobs that differ only in architecture, e.g. all RoPE jobs of
B_main) it reports, at each architecture's selected learning rate:
  * mean +- std excess KL over seeds and the fraction of seeds that escaped the unigram collapse,
  * a paired one-sided test against the 1-layer model of the same group (H1: lower excess KL),
  * for a looped model with K iterations, the paired gap to the unrolled model with L = K layers.
Seeds are paired because member (lr, seed) shares its initialisation seed and data stream across
architectures. Output: results/summary/stats.json and results/summary/table_main.parquet.

    python -m src.analysis.stats
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd
from scipy import stats as st

from ..train import ROOT
from .aggregate import paired_test

OUT = ROOT / "results" / "summary"


def split_job(job: str):
    arch, _, group = job.partition("__")
    return arch, group or "default"


def two_sided_gap(runs, a, b):
    """Paired difference (a - b) across common seeds with a two-sided t-test."""
    ra = runs[(runs.sweep == a.sweep) & (runs.job == a.job) & (runs.lr == a.lr)].set_index("seed").excess_kl
    rb = runs[(runs.sweep == b.sweep) & (runs.job == b.job) & (runs.lr == b.lr)].set_index("seed").excess_kl
    seeds = sorted(set(ra.index) & set(rb.index))
    d = (ra.loc[seeds] - rb.loc[seeds]).to_numpy()
    t = st.ttest_1samp(d, 0.0)
    return {"n": len(d), "gap_mean": float(d.mean()), "gap_std": float(d.std(ddof=1)), "t": float(t.statistic),
            "p_two_sided": float(t.pvalue), "ratio_of_means": float(ra.loc[seeds].mean() / rb.loc[seeds].mean())}


def main():
    runs = pd.read_parquet(OUT / "runs.parquet")
    best = pd.read_parquet(OUT / "best.parquet")
    cfgs = pd.read_parquet(OUT / "configs.parquet")
    best[["arch", "group"]] = best.job.apply(lambda j: pd.Series(split_job(j)))
    rows, out = [], {}
    for (sweep, group), g in best.groupby(["sweep", "group"], sort=False):
        g = g.set_index("arch")
        thr = float(runs[(runs.sweep == sweep) & runs.job.isin(g.job)].collapse_threshold.iloc[0])  # per group: tasks may differ
        out.setdefault(sweep, {})[group] = {"collapse_threshold": thr, "archs": {}}
        base = g.loc["L1"] if "L1" in g.index else None
        for arch, r in g.iterrows():
            rec = {"lr": float(r.lr), "n_params": int(r.n_params), "flops_per_token": int(r.flops_per_token),
                   "depth": int(r.depth), "kl_mean": float(r.kl_mean), "kl_std": float(r.kl_std), "kl_min": float(r.kl_min),
                   "kl_max": float(r.kl_max), "escape_frac": float(r.escape_frac), "n_seeds": int(r.n_seeds),
                   "n_diverged": int(r.n_diverged),
                   "escape_step_median": None if np.isnan(r.escape_step) else float(r.escape_step)}
            # escape fraction over *all* learning rates and seeds of this job
            allr = runs[(runs.sweep == sweep) & (runs.job == r.job)]
            rec["escape_frac_all_lr"] = float(allr.escaped.mean())
            rec["n_runs_all_lr"] = int(len(allr))
            if base is not None and arch != "L1":
                rec["vs_L1"] = paired_test(runs, r, base)
                # the same comparison at every matched learning rate (no selection)
                per_lr = {}
                for lr in sorted(allr.lr.unique()):
                    a = cfgs[(cfgs.sweep == sweep) & (cfgs.job == r.job) & (cfgs.lr == lr)].iloc[0]
                    b = cfgs[(cfgs.sweep == sweep) & (cfgs.job == base.job) & (cfgs.lr == lr)]
                    if len(b):
                        per_lr[f"{lr:g}"] = paired_test(runs, a, b.iloc[0])
                rec["vs_L1_matched_lr"] = per_lr
            if arch.startswith("loop"):
                K = int(arch.split("_K")[1])
                if f"L{K}" in g.index:
                    rec["vs_unrolled"] = two_sided_gap(runs, r, g.loc[f"L{K}"])
            out[sweep][group]["archs"][arch] = rec
            flat = {"sweep": sweep, "group": group, "arch": arch, **{k: v for k, v in rec.items() if not isinstance(v, dict)}}
            if "vs_L1" in rec:
                flat.update({"vsL1_diff": rec["vs_L1"]["mean_diff"], "vsL1_p_t": rec["vs_L1"]["p_t"], "vsL1_p_perm": rec["vs_L1"]["p_perm"]})
            if "vs_unrolled" in rec:
                flat.update({"gap_unrolled": rec["vs_unrolled"]["gap_mean"], "gap_unrolled_std": rec["vs_unrolled"]["gap_std"],
                             "gap_unrolled_p": rec["vs_unrolled"]["p_two_sided"]})
            rows.append(flat)
    (OUT / "stats.json").write_text(json.dumps(out, indent=1))
    tab = pd.DataFrame(rows)
    tab.to_parquet(OUT / "table_main.parquet", index=False)
    pd.set_option("display.width", 260); pd.set_option("display.max_rows", 500); pd.set_option("display.max_columns", 30)
    cols = [c for c in ["sweep", "group", "arch", "lr", "n_params", "kl_mean", "kl_std", "escape_frac", "escape_frac_all_lr",
                        "vsL1_diff", "vsL1_p_t", "gap_unrolled", "gap_unrolled_std", "gap_unrolled_p"] if c in tab.columns]
    print(tab[cols].to_string(index=False, float_format=lambda v: f"{v:.4g}"))


if __name__ == "__main__":
    main()
