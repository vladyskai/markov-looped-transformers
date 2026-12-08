"""Reproducibility spot check: retrain stored jobs from their recorded configuration with the
*current* code and compare every member's final metrics with the stored final.json.

This verifies (i) determinism of the pipeline (same seeds -> same numbers) and (ii) that later
edits of the training code, which changed the code hash between sweeps, did not change results.

    python -m src.analysis.repro_check [sweep/job ...]

Output: results/summary/repro_check.json
"""
from __future__ import annotations

import json
import sys

from ..train import ROOT, provenance, train_job

DEFAULT = ["B_main/loopL1_K2__rope", "B_main/L1__rope"]
TOL = 1e-4  # nats/token; the largest tolerated difference in any final metric of any member


def main():
    jobs = sys.argv[1:] or DEFAULT
    out = {"tolerance": TOL, "current_code_hash": provenance()["code_hash"], "jobs": {}}
    for name in jobs:
        stored = json.loads((ROOT / "results" / name / "final.json").read_text())
        new = train_job(stored["job"], None, "cuda", verbose=False)
        worst, where = 0.0, None
        for a, b in zip(stored["members"], new["members"]):
            assert (a["lr"], a["seed"]) == (b["lr"], b["seed"])
            for k, v in a.items():
                if k.startswith("test/") or k.startswith("train/"):
                    d = abs(v - b[k])
                    if d > worst:
                        worst, where = d, (a["lr"], a["seed"], k)
        out["jobs"][name] = {"stored_code_hash": stored["provenance"]["code_hash"], "max_abs_difference": worst, "where": where,
                             "n_members": len(stored["members"]), "bitwise_identical": worst == 0.0, "pass": worst <= TOL}
        print(f"{name}: stored code {stored['provenance']['code_hash']} vs current {out['current_code_hash']}: "
              f"max |difference| = {worst:.3e} ({'bitwise identical' if worst == 0 else where})  "
              f"[{'PASS' if worst <= TOL else 'FAIL'}]", flush=True)
    out["pass"] = all(j["pass"] for j in out["jobs"].values())
    (ROOT / "results" / "summary" / "repro_check.json").write_text(json.dumps(out, indent=1))
    sys.exit(0 if out["pass"] else 1)


if __name__ == "__main__":
    main()
