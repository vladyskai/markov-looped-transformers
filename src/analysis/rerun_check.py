"""Bitwise-reproducibility record: compare the final metrics of a sweep on disk with the metrics of an earlier,
independent training run of the same sweep that is stored in the git history.

The Regime A sweep A_V16 was trained twice with the same training code (same code hash): once without and once
with parameter snapshots (the second run shared the GPU with another training process). Training is deterministic,
so every final metric of every member must be identical.

    python -m src.analysis.rerun_check A_V16 255dc92

Output: results/replication/<sweep>_rerun.json
"""
from __future__ import annotations

import json
import subprocess
import sys

from ..train import ROOT


def main():
    sweep, commit = sys.argv[1], sys.argv[2]
    worst, n_metrics, n_members, n_jobs, n_same_run, hashes = 0.0, 0, 0, 0, 0, set()
    for fj in sorted((ROOT / "results" / sweep).glob("*/final.json")):
        rel = fj.relative_to(ROOT).as_posix()
        old = subprocess.run(["git", "show", f"{commit}:{rel}"], cwd=ROOT, capture_output=True, text=True, encoding="utf-8")
        if old.returncode != 0:
            continue
        old, new = json.loads(old.stdout), json.loads(fj.read_text())
        assert old["provenance"]["code_hash"] == new["provenance"]["code_hash"], f"{rel}: different training code"
        if old["wall_time_s"] == new["wall_time_s"]:      # the committed file already is the run on disk: nothing to compare
            n_same_run += 1
            continue
        hashes.add(new["provenance"]["code_hash"])
        n_jobs += 1
        for a, b in zip(old["members"], new["members"]):
            assert (a["lr"], a["seed"]) == (b["lr"], b["seed"])
            n_members += 1
            for k, v in a.items():
                if isinstance(v, float) and v == v and not k.endswith("wall_s"):
                    worst = max(worst, abs(v - b[k]))
                    n_metrics += 1
    out = {"sweep": sweep, "reference_commit": commit, "code_hash": sorted(hashes), "n_jobs": n_jobs, "n_jobs_without_earlier_run": n_same_run, "n_runs": n_members,
           "n_metrics": n_metrics, "max_abs_diff": worst}
    d = ROOT / "results" / "replication"
    d.mkdir(parents=True, exist_ok=True)
    (d / f"{sweep}_rerun.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out))


if __name__ == "__main__":
    main()
