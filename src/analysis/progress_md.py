"""Milestone sections of PROGRESS.md, rendered from paper/numbers.json (nothing typed by hand).

    python -m src.analysis.progress_md            # rewrite the generated region of PROGRESS.md
    python -m src.analysis.progress_md --check    # exit 1 if PROGRESS.md differs from a regeneration

The text lives in src/analysis/progress_template.md. A placeholder [[key]] is replaced by the value of that
key in paper/numbers.json ([[key:.2e]] sets the format; floats default to four decimals) and [[gate:M1]] by
PASS or FAIL, computed below from the same numbers. A missing key is an error.
"""
from __future__ import annotations

import json
import re
import sys

from ..train import ROOT

BEGIN, END = "<!-- BEGIN GENERATED MILESTONES -->", "<!-- END GENERATED MILESTONES -->"


def frac_all(s: str) -> bool:
    a, b = s.split("/")
    return a == b and int(b) > 0


def frac_none(s: str) -> bool:
    return s.split("/")[0] == "0"


def gates(R: dict) -> dict:
    """Milestone gates. Each entry: list of (criterion, bool)."""
    pe = ("rope", "learned")
    g = {}
    g["M0"] = [
        ("all statistical checks pass", R["m0.n_failed"] == 0),
        ("largest discrepancy below 1e-3", R["m0.max_discrepancy"] < 1e-3),
        ("verification script reports PASS (includes the throughput criterion)", bool(R["m0.pass"])),
    ]
    g["M1"] = [
        ("Regime B: no 1-layer run escapes the in-context unigram solution", frac_none(R["B_main.L1.esc_all"])),
        ("Regime B: the 2-layer model escapes in every run with positional encodings",
         all(frac_all(R[f"B_main.L2__{p}.esc_all"]) for p in pe)),
        ("Regime B: 2-layer excess KL below 0.01 nats with positional encodings",
         all(R[f"B_main.L2__{p}.kl"] < 0.01 for p in pe)),
        ("Regime 0: the 1-layer tied model without normalisation stays at the unigram loss at the smaller learning rate",
         frac_none(R["R0_fig1.L1__simple__tied__pq1.3.lr1.esc"])
         and abs(R["R0_fig1.L1__simple__tied__pq1.3.lr1.kl_median"] - R["R0.main.unigram_kl"]) < 1e-3),
    ]
    g["M2"] = [
        ("at least one looped variant beats the 1-layer model, paired over seeds, p < 0.01",
         R["B_main.n_looped_sig"] >= 1 and R["B_main.max_p_looped_vs_L1"] < 0.01),
        ("every looped run with positional encodings escapes", frac_all(R["B_main.loop_pe.esc_all"])),
        ("looped-unrolled gap reported as mean and standard deviation over seeds",
         "B_main.loopL1_K2__rope.gap" in R and "B_main.loopL1_K2__rope.gap_sd" in R),
        ("no diverged run; gradient norms finite for K >= 4", R["B_main.n_diverged"] == 0 and R["B_main.max_grad_norm_loop"] < 100),
        ("loop extrapolation K_train = 3 evaluated at K_test in {1, 2, 3, 4, 6, 8}",
         all(f"extrap.B_main.loopL1_K3__rope.K{k}" in R for k in (1, 2, 3, 4, 6, 8))),
        ("length extrapolation T = 128 -> 512 evaluated", "extrap.B_main.loopL1_K2__rope.T512.256-512" in R),
    ]
    g["M3"] = [
        ("previous-token and induction scores above 0.85 in 2-layer and looped models (RoPE)",
         min(R[f"mech.B_main.{j}__rope.{s}"] for j in ("L2", "loopL1_K2") for s in ("prev_score_P", "induction_score_I")) > 0.85),
        ("ablating either head raises the excess KL above the in-context unigram level",
         min(R[f"mech.B_main.{j}__rope.dkl_zero_{h}"] for j in ("L2", "loopL1_K2") for h in ("P", "I")) > R["B_main.oracle.ic_unigram"]),
        ("role switch across iterations measured (the looped previous-token head is an induction head at iteration 2)",
         R["mech.B_main.loopL1_K2__rope.induction_score_P_site1"] > 0.8 and R["mech.B_main.loopL1_K2__rope.site2.prev"] < 0.1),
        ("grokking check run on Regime A", R["grok.n_runs"] > 0 and "grok.n_delayed" in R),
        ("one-head tests of head-budget contention run in both regimes",
         "B_heads.loopL1_K2__H1.kl" in R and "A_heads.loopL1_K2__H1__rope.es.all" in R),
    ]
    return g


def render(R: dict) -> str:
    G = gates(R)
    tpl = (ROOT / "src" / "analysis" / "progress_template.md").read_text(encoding="utf-8")

    def sub(m):
        key, _, fmt = m.group(1).partition(":")
        if key.startswith("gate"):
            name = fmt
            return "PASS" if all(ok for _, ok in G[name]) else "FAIL"
        if key.startswith("criteria"):
            return "\n".join(f"| {c} | {'PASS' if ok else 'FAIL'} |" for c, ok in G[fmt])
        if key not in R:
            raise KeyError(f"progress_template.md: unknown key {key}")
        v = R[key]
        if fmt == "milli":
            return f"{1e3 * v:.1f}"
        if fmt:
            return format(v, fmt)
        if isinstance(v, bool):
            return "yes" if v else "no"
        if isinstance(v, float):
            return f"{v:.4f}"
        if isinstance(v, list):
            return ", ".join(f"{x:g}" for x in v)
        return str(v)

    return re.sub(r"\[\[([^\]]+)\]\]", sub, tpl).rstrip() + "\n"


def main():
    R = json.loads((ROOT / "paper" / "numbers.json").read_text(encoding="utf-8"))
    p = ROOT / "PROGRESS.md"
    s = p.read_text(encoding="utf-8")
    a, b = s.index(BEGIN) + len(BEGIN), s.index(END)
    new = s[:a] + "\n" + render(R) + s[b:]
    if "--check" in sys.argv:
        if new != s:
            print("PROGRESS.md differs from regeneration")
            sys.exit(1)
        print("PROGRESS.md generated region is up to date")
        return
    p.write_text(new, encoding="utf-8", newline="\n")
    G = gates(R)
    for name, crit in G.items():
        print(name, "PASS" if all(ok for _, ok in crit) else "FAIL", [c for c, ok in crit if not ok])


if __name__ == "__main__":
    main()
