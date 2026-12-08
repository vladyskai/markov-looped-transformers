"""Markdown tables for PROGRESS.md, printed from results/summary (nothing typed by hand).

    python -m src.analysis.progress_tables > logs/progress_tables.md
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd

from ..train import ROOT

SUM = ROOT / "results" / "summary"


def md(df: pd.DataFrame, fmt=None) -> str:
    fmt = fmt or {}
    cols = list(df.columns)
    lines = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for _, r in df.iterrows():
        cells = []
        for c in cols:
            v = r[c]
            if c in fmt:
                cells.append(fmt[c](v))
            elif isinstance(v, (float, np.floating)):
                cells.append("" if np.isnan(v) else f"{v:.4f}")
            else:
                cells.append(str(v))
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def pm(m, s):
    return f"{m:.4f} +- {s:.4f}"


def esc(frac, n):
    return f"{int(round(frac * n))}/{int(n)}"


def depth_table(cfgs, sweep, archs=("L1", "L2")):
    """One row per (group, lr): mean +- std excess KL and escaped seeds of the given architectures."""
    c = cfgs[cfgs.sweep == sweep].copy()
    c["group"] = c.job.str.partition("__")[2].replace("", "default")
    rows = []
    for (group, lr), g in c.groupby(["group", "lr"], sort=False):
        row = {"group": group, "lr": f"{lr:g}"}
        for a in archs:
            r = g[g.arch == a]
            if len(r):
                r = r.iloc[0]
                row[f"{a} KL"] = pm(r.kl_mean, r.kl_std); row[f"{a} escaped"] = esc(r.escape_frac, r.n_seeds)
        rows.append(row)
    return md(pd.DataFrame(rows).astype(object).fillna("-"))


def main():
    runs, cfgs, best = (pd.read_parquet(SUM / f"{n}.parquet") for n in ("runs", "configs", "best"))
    tab = pd.read_parquet(SUM / "table_main.parquet")
    orc = pd.read_parquet(SUM / "oracles.parquet")
    sweeps = list(dict.fromkeys(runs.sweep))
    print("### Sweeps on disk\n")
    info = []
    for s in sweeps:
        r = runs[runs.sweep == s]
        hashes = sorted({json.loads((ROOT / "results" / s / j / "final.json").read_text())["provenance"]["code_hash"] for j in r.job.unique()})
        info.append({"sweep": s, "jobs": r.job.nunique(), "runs": len(r), "diverged": int(r.diverged.sum()), "code hash": ", ".join(hashes),
                     "max grad norm": f"{r.max_grad_norm.max():.2f}"})
    print(md(pd.DataFrame(info)))

    print("\n### Reference predictors on the final evaluation sets (excess KL to the primary reference, nats/token)\n")
    o = orc[(orc.set == "final") & (orc.split == "test")].drop_duplicates(["sweep", "oracle", "mask", "excess_kl"])
    o = o.groupby(["sweep", "oracle", "mask"], sort=False).excess_kl.agg(["min", "max"]).reset_index()
    o["excess KL"] = [f"{a:.4f}" if abs(a - b) < 1e-12 else f"{a:.4f} .. {b:.4f}" for a, b in zip(o["min"], o["max"])]
    print(md(o[["sweep", "oracle", "mask", "excess KL"]]))

    print("\n### Milestone 1: 1-layer vs 2-layer at every learning rate (mean +- std over seeds; escaped seeds)\n")
    for s in sweeps:
        if (runs[runs.sweep == s].arch == "L1").any():
            print(f"\n**{s}**\n")
            print(depth_table(cfgs, s))

    print("\n### Milestone 2: all architectures at the selected learning rate\n")
    t = tab.copy()
    t["KL"] = [pm(a, b) for a, b in zip(t.kl_mean, t.kl_std)]
    t["escaped"] = [esc(f, n) for f, n in zip(t.escape_frac, t.n_seeds)]
    t["escaped (all lr)"] = [esc(f, n) for f, n in zip(t.escape_frac_all_lr, t.n_runs_all_lr)]
    for c in ("vsL1_diff", "vsL1_p_t", "vsL1_p_perm", "gap_unrolled", "gap_unrolled_std", "gap_unrolled_p"):
        if c not in t:
            t[c] = np.nan
    t["gap to unrolled"] = ["" if np.isnan(a) else f"{a:+.4f} +- {b:.4f} (p={p:.2g})" for a, b, p in zip(t.gap_unrolled, t.gap_unrolled_std, t.gap_unrolled_p)]
    t["p vs 1-layer (t / perm)"] = ["" if np.isnan(a) else f"{a:.1e} / {b:.3f}" for a, b in zip(t.vsL1_p_t, t.vsL1_p_perm)]
    for s in sweeps:
        g = t[t.sweep == s]
        print(f"\n**{s}**\n")
        print(md(g[["group", "arch", "lr", "n_params", "flops_per_token", "KL", "escaped", "escaped (all lr)", "p vs 1-layer (t / perm)", "gap to unrolled"]],
                 fmt={"lr": lambda v: f"{v:g}"}))

    a = runs[runs.task == "sparse_lag"]
    if len(a):
        print("\n### Regime A: seen vs unseen contexts at the selected learning rate (excess KL to the true kernel)\n")
        rows = []
        for _, b in best[best.sweep.isin(a.sweep.unique())].iterrows():
            g = a[(a.sweep == b.sweep) & (a.job == b.job) & np.isclose(a.lr, b.lr)]
            rows.append({"sweep": b.sweep, "job": b.job, "lr": f"{b.lr:g}", "train": pm(g["train/kl_kernel/all"].mean(), g["train/kl_kernel/all"].std()),
                         "test seen": pm(g["kl_kernel/seen"].mean(), g["kl_kernel/seen"].std()),
                         "test unseen": pm(g["kl_kernel/unseen"].mean(), g["kl_kernel/unseen"].std())})
        print(md(pd.DataFrame(rows)))

    r0 = runs[runs.task == "binary_markov"]
    if len(r0):
        print("\n### Regime 0: escaped seeds per learning rate (median escape step of the escaped runs)\n")
        g = r0.groupby(["sweep", "job", "lr"], sort=False).agg(escaped=("escaped", "sum"), n=("escaped", "count"), kl_median=("excess_kl", "median"),
                                                               escape_step=("escape_step", "median")).reset_index()
        g["escaped"] = [f"{a}/{b}" for a, b in zip(g.escaped, g.n)]
        print(md(g[["sweep", "job", "lr", "escaped", "kl_median", "escape_step"]], fmt={"lr": lambda v: f"{v:g}", "kl_median": lambda v: f"{v:.5f}",
                                                                                          "escape_step": lambda v: "" if np.isnan(v) else f"{v:.0f}"}))

    if (SUM / "mech.parquet").exists():
        print("\n### Milestone 3: role-aligned mechanistic summary (mean over seeds)\n")
        m = pd.read_parquet(SUM / "mech.parquet")
        cols = ["baseline_kl", "prev_score_P", "induction_score_I", "dkl_zero_P", "dkl_zero_I", "induction_score_I_without_P", "kl_without_P_pattern"]
        g = m.groupby(["sweep", "job"], sort=False)[[c for c in cols if c in m]].mean().reset_index()
        if "same_head" in m:
            g["I is the former P head"] = m.groupby(["sweep", "job"], sort=False).same_head.apply(lambda s: "" if s.isna().all() else f"{int(s.sum())}/{len(s)}").to_numpy()
        print(md(g, fmt={c: (lambda v: "" if np.isnan(v) else f"{v:.3f}") for c in cols}))


if __name__ == "__main__":
    main()
