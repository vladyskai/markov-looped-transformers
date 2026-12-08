"""Tidy per-seed summary of the mechanistic analyses in results/mech/*.json.

Heads are not aligned across seeds (which of the two heads becomes the previous-token head is
decided by the initialisation), so each seed's heads are first assigned roles:

  P   the head with the highest previous-token score at site 0 (first layer / first iteration)
  I   the (site >= 1, head) pair whose zero-ablation raises the excess KL the most (a causal
      definition; its induction score is then *reported*, not used for the selection)

and every quantity below refers to these role-aligned heads. For 1-layer models only P exists.

Output: results/summary/mech.parquet (one row per sweep, job, seed) and mech_sites.parquet (one
row per sweep, job, seed, site: best previous-token / induction score, truncation KL).

    python -m src.analysis.mech_summary
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd

from ..train import ROOT


def find(rows, **kw):
    for r in rows:
        if all((r.get(k) == v) or (v is None and (r.get(k) is None or r.get(k) != r.get(k))) for k, v in kw.items()):
            return r
    raise KeyError(kw)


def main():
    rows, site_rows = [], []
    for f in sorted((ROOT / "results" / "mech").glob("*.json")):
        r = json.loads(f.read_text())
        cfg = r["model_cfg"]
        n_sites = cfg["n_layers"] * cfg["n_loops"]
        for seed, rec in r["seeds"].items():
            sc = rec["scores"]
            prev, ind = np.array(sc["prev"]), np.array(sc["induction"])
            ab = rec["ablations"]
            P = int(prev[0].argmax())
            row = {"sweep": r["sweep"], "job": r["job"], "seed": int(seed), "n_sites": n_sites,
                   "baseline_kl": find(ab, kind="baseline")["kl"], "chance_prev": sc["chance"]["prev"],
                   "chance_induction": sc["chance"]["induction"], "P_head": P, "prev_score_P": float(prev[0, P]),
                   "induction_score_site0": float(ind[0].max()),
                   "dkl_zero_P": find(ab, kind="head", site=0, head=P, mode="zero")["delta"],
                   "dkl_uniform_P": find(ab, kind="head", site=0, head=P, mode="uniform")["delta"],
                   "dkl_zero_mlp0": find(ab, kind="mlp", site=0)["delta"]}
            if n_sites > 1:
                later = [a for a in ab if a["kind"] == "head" and a["mode"] == "zero" and a["site"] >= 1]
                top = max(later, key=lambda a: a["delta"])
                s_I, h_I = int(top["site"]), int(top["head"])
                comp = find(rec["composition"], site=0, head=P, mode="uniform")
                row.update({
                    "I_site": s_I, "I_head": h_I, "induction_score_I": float(ind[s_I, h_I]),
                    "same_head": bool(h_I == P), "induction_score_later_max": float(ind[1:].max()),
                    "induction_score_P_site1": float(ind[1, P]),
                    "dkl_zero_I": find(ab, kind="head", site=s_I, head=h_I, mode="zero")["delta"],
                    "dkl_uniform_I": find(ab, kind="head", site=s_I, head=h_I, mode="uniform")["delta"],
                    # composition: knock out the *pattern* of P at site 0 and re-measure head I
                    "induction_score_I_without_P": float(np.array(comp["scores"]["induction"])[s_I, h_I]),
                    "kl_without_P_pattern": comp["kl"],
                    "dkl_zero_other_site0": find(ab, kind="head", site=0, head=1 - P, mode="zero")["delta"]
                    if cfg["n_heads"] == 2 else np.nan,
                })
            rows.append(row)
            for s in range(n_sites):
                site_rows.append({"sweep": r["sweep"], "job": r["job"], "seed": int(seed), "site": s,
                                  "prev_score_max": float(prev[s].max()), "induction_score_max": float(ind[s].max()),
                                  "prev_score_P": float(prev[s, P]), "induction_score_P": float(ind[s, P]),
                                  "truncate_kl": rec.get("truncate", {}).get(str(s + 1), np.nan)})
    out = ROOT / "results" / "summary"
    df, ds = pd.DataFrame(rows), pd.DataFrame(site_rows)
    df.to_parquet(out / "mech.parquet", index=False)
    ds.to_parquet(out / "mech_sites.parquet", index=False)
    pd.set_option("display.width", 250); pd.set_option("display.max_rows", 500)
    cols = ["baseline_kl", "prev_score_P", "induction_score_site0", "induction_score_I", "dkl_zero_P", "dkl_zero_I",
            "induction_score_I_without_P", "kl_without_P_pattern", "same_head"]
    print(df.groupby(["sweep", "job"])[[c for c in cols if c in df]].mean().round(3).to_string())


if __name__ == "__main__":
    main()
