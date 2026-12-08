"""Evaluate every saved parameter snapshot of a sweep on the held-out *final* evaluation sets.

Regime A trains on a fixed, small training set, so models memorise it when trained long enough and
the end-of-training numbers measure memorisation, not what the architecture can learn. The fair
protocol is early stopping with three disjoint data sets:

  training set     fixed training sequences
  curve set        validation: the stopping step (and the learning rate) are selected on it
  final set        test: the reported numbers, taken at the selected step

Training logs the curve set at every evaluation step and saves the parameters at the same steps
(``snapshot_steps`` in the config). This script evaluates each snapshot on the final sets and writes
results/<sweep>/<job>/final_curves.parquet (one row per step, lr, seed; same columns as
curves.parquet). The selection itself is done in aggregate.py, from files only.

    python -m src.analysis.early_stop A_V16
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd
import torch

from ..data.markov import SparseLagTask
from ..data.oracles import make_eval_set, make_task, sparse_lag_eval
from ..models.transformer import ModelConfig
from ..train import EVAL_SEED, ROOT, Ensemble, evaluate, set_determinism


@torch.no_grad()
def run_job(job_dir: Path, device="cuda"):
    ck = torch.load(job_dir / "ckpt.pt", map_location="cpu", weights_only=False)
    if not ck.get("snapshots"):
        print(f"{job_dir.name}: no snapshots, skipped", flush=True)
        return
    final = json.loads((job_dir / "final.json").read_text())
    tcfg = final["job"]["train"]
    task = make_task(final["job"]["task"])
    sets = {"test": make_eval_set(task, tcfg.get("n_eval_final", 4096), EVAL_SEED + 1, device)}
    if isinstance(task, SparseLagTask):
        sets["train"] = sparse_lag_eval(task, task.train_x[: tcfg.get("n_eval_final", 4096)].to(device))
    cfg = ModelConfig(**ck["model_cfg"])
    members = [tuple(m) for m in ck["members"]]
    rows = []
    for step in sorted(ck["snapshots"]):
        ens = Ensemble(cfg, [], device, flat=ck["snapshots"][step])
        ens.flat.requires_grad_(False)
        ms = {}
        for sn, es in sets.items():
            for k, v in evaluate(ens, es, tcfg.get("eval_chunk", 512)).items():
                ms[f"{sn}/{k}"] = v
        for i, (lr, seed) in enumerate(members):
            rows.append({"step": int(step), "lr": lr, "seed": seed, **{k: float(v[i]) for k, v in ms.items()}})
    df = pd.DataFrame(rows)
    # consistency: the snapshot of the last step must reproduce the final metrics stored by the training run
    last = df[df.step == tcfg["steps"]]
    if len(last):
        worst = max(abs(float(last[(last.lr == m["lr"]) & (last.seed == m["seed"])][k].iloc[0]) - v)
                    for m in final["members"] for k, v in m.items() if k.startswith(("test/", "train/")) and v == v)
        assert worst < 1e-9, f"{job_dir.name}: snapshot of the last step does not reproduce final.json (max diff {worst:.2e})"
    df.to_parquet(job_dir / "final_curves.parquet", index=False)
    print(f"{job_dir.name}: {df.step.nunique()} snapshots x {len(members)} members evaluated on the final sets", flush=True)


def main():
    set_determinism()
    sweep, force = sys.argv[1], "--force" in sys.argv[2:]
    for jd in sorted(p.parent for p in (ROOT / "results" / sweep).glob("*/final.json")):
        out = jd / "final_curves.parquet"
        # an evaluation newer than the training run it belongs to is up to date
        if not force and out.exists() and out.stat().st_mtime > (jd / "final.json").stat().st_mtime:
            print(f"{jd.name}: up to date, skipped", flush=True)
            continue
        run_job(jd)


if __name__ == "__main__":
    main()
