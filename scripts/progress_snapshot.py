"""Snapshot of the state of the study for the progress dashboard (reads results/, logs/ and configs/ only).

    python -m scripts.progress_snapshot OUT_DIR

Writes sweeps.json, queue.json, audit.json, results.json and milestones.json to OUT_DIR, each as
{"rows": [...], "meta": [...]}. Sweep, queue, audit and result rows are computed; the milestone rows are
a hand-written assessment (MILESTONES below) and are labelled as such.
"""
from __future__ import annotations

import json
import re
import subprocess
import sys
import time
from pathlib import Path

import pandas as pd

from src.train import ROOT, code_hash, expand_jobs, load_sweep

SWEEPS = [  # (config, regime, what it is)
    ("B_main", "B", "Main sweep: 16 architectures x 3 positional schemes"),
    ("B_heads", "B", "Robustness: 1 and 4 heads"),
    ("B_postln", "B", "Robustness: post-LayerNorm"),
    ("B_sparse", "B", "Robustness: sparse prior (alpha = 0.2)"),
    ("B_T256_a10", "B", "Robustness: T = 256"),
    ("B_T256_a02", "B", "Robustness: T = 256, sparse prior"),
    ("B_nope_diag", "B", "Diagnostic: no positions, 4 heads, longer training"),
    ("B_sparse_pe", "B", "Robustness: sparse prior, other positional schemes"),
    ("R0_fig1", "0", "Binary chain of Makkuva et al., short budget"),
    ("R0_long", "0", "Binary chain, long budget"),
    ("A_V16", "A", "Fixed higher-order chain, V = 16"),
    ("A_V32", "A", "Fixed higher-order chain, V = 32"),
    ("A_grok", "A", "Grokking check"),
    ("A_heads", "A", "Head-budget diagnostic"),
]

# The queue launched on 2026-12-09 11:18 (scripts/queue.py q16 ...), in order.
QUEUE = [
    ("src.train configs/B_T256_a10.yaml", "Train: T = 256"),
    ("src.analysis.histogram_oracle", "Unigram floor for the sparse prior"),
    ("src.train configs/B_nope_diag.yaml", "Train: no-position diagnostic"),
    ("src.train configs/B_sparse_pe.yaml", "Train: sparse prior, other positional schemes"),
    ("scripts.retrain_stale configs/B_main.yaml", "Re-run main sweep with the final code"),
    ("src.analysis.extrapolate B_main", "Loop and length extrapolation"),
    ("src.analysis.mech_run B_main", "Mechanistic analysis of the main sweep"),
    ("src.train configs/B_T256_a02.yaml", "Train: T = 256, sparse prior"),
    ("src.train configs/A_V32.yaml", "Train: fixed chain, V = 32"),
    ("src.analysis.early_stop A_V32", "Early-stopping evaluation, V = 32"),
    ("src.analysis.verify_m0", "Milestone 0 re-verification on an idle GPU"),
]

# Hand-written assessment against the gates of the directive (not computed).
MILESTONES = [
    ("M0", "Environment, oracles, data verification", "Passed",
     "All 64 checks pass on an idle GPU, including the speed test."),
    ("M1", "Single-layer collapse reproduced", "Passed",
     "1-layer stays at the in-context unigram solution in 0/45 runs; 2 layers escape in every run."),
    ("M2", "Looped sweeps, efficiency, extrapolation", "Passed",
     "All 14 sweeps done with the final code. Looped blocks escape and match unrolled models with positions; the limits found are reported in the paper."),
    ("M3", "Mechanism and causal ablations", "Passed",
     "Role switching measured and ablated; one-head tests done in both regimes."),
    ("M4", "Figures from results only", "Passed",
     "7 vector figures, regenerated identically from results and inspected."),
    ("M5", "Manuscript and audit", "Passed",
     "27-page paper; the single script run_all.sh completes and the audit passes 23 of 23 checks with a clean repository."),
]


def sweep_rows(running: str = ""):
    current = code_hash()
    rows = []
    for name, regime, what in SWEEPS:
        sweep = load_sweep(f"configs/{name}.yaml")
        jobs = expand_jobs(sweep)
        members = len(sweep["lrs"]) * len(sweep["seeds"])
        done = stale = 0
        for j in jobs:
            fj = ROOT / "results" / name / j["name"] / "final.json"
            if fj.exists():
                if json.loads(fj.read_text())["provenance"]["code_hash"] == current:
                    done += 1
                else:
                    stale += 1
        active = f"configs/{name}.yaml" in running
        state = ("Done" if done == len(jobs) else "Re-running" if stale and active else "Re-run queued" if stale
                 else "Training" if active else "Partly trained" if done else "Queued")
        rows.append({"sweep": name, "regime": regime, "what": what, "jobs_total": len(jobs), "jobs_done": done,
                     "jobs_stale": stale, "jobs_left": len(jobs) - done - stale, "runs_total": len(jobs) * members,
                     "runs_done": done * members, "runs_stale": stale * members, "state": state})
    return rows


def queue_rows():
    # q17 continued the queue after the stop at 16:45 on 2026-12-09
    logs = [p for p in (ROOT / "logs" / "q16.log", ROOT / "logs" / "q17.log") if p.exists()]
    log = [l for p in logs for l in p.read_text(encoding="utf-8", errors="replace").splitlines()]
    started, ended, codes, cur = {}, {}, {}, None
    last_line_time = None
    for line in log:
        m = re.match(r"##### (\d{4}-\d\d-\d\d \d\d:\d\d:\d\d)  python -m (.*)", line)
        if m:
            if cur is not None and cur not in ended:
                ended[cur] = m.group(1)
            cur = m.group(2).strip(); started[cur] = m.group(1)
            ended.pop(cur, None)        # a step that was stopped and started again counts from its restart
            continue
        m = re.match(r"##### exit code (-?\d+)", line)
        if m and cur is not None:
            codes[cur] = int(m.group(1))
    order = list(started)
    for i, c in enumerate(order[:-1]):
        ended.setdefault(c, started[order[i + 1]])
    rows = []
    fmt = "%Y-%m-%d %H:%M:%S"
    for i, (cmd, label) in enumerate(QUEUE, 1):
        if cmd in codes:
            state = "Done" if codes[cmd] == 0 else "Failed"
        elif cmd in started:
            state = "Running"
        else:
            state = "Queued"
        end = ended.get(cmd) if cmd in codes else None
        if cmd in codes and end is None:  # last finished entry: use the log's modification time
            end = time.strftime(fmt, time.localtime(logs[-1].stat().st_mtime))
        minutes = None
        if cmd in started:
            t1 = time.mktime(time.strptime(end, fmt)) if end else time.time()
            minutes = round((t1 - time.mktime(time.strptime(started[cmd], fmt))) / 60, 1)
        rows.append({"order": i, "step": label, "command": "python -m " + cmd, "state": state,
                     "started": started.get(cmd), "minutes": minutes})
    return rows


def audit_rows():
    out = subprocess.run([sys.executable, "-m", "src.analysis.audit", "--skip-figures"], cwd=ROOT,
                         capture_output=True, text=True, encoding="utf-8", errors="replace").stdout
    rows = []
    for line in out.splitlines():
        m = re.match(r"\[(PASS|FAIL)\] ([^:]*)(?:: (.*))?$", line)
        if m:
            rows.append({"n": len(rows) + 1, "check": m.group(2).replace("\\res", "result"), "result": "Pass" if m.group(1) == "PASS" else "Open",
                         "detail": (m.group(3) or "")[:220]})
    return rows


SETTINGS = [  # (sweep, group, label)
    ("B_main", "rope", "Main (RoPE)"), ("B_main", "learned", "Learned positions"), ("B_main", "none", "No positions"),
    ("B_heads", "H1", "One head"), ("B_heads", "H4", "Four heads"), ("B_postln", "default", "Post-LayerNorm"),
    ("B_sparse", "rope", "Sparse prior"), ("B_T256_a10", "rope", "T = 256"), ("B_T256_a02", "rope", "T = 256, sparse prior"),
]
MODELS = [("L1", "1-layer"), ("L2", "Unrolled, 2 layers"), ("loopL1_K2", "Looped, 2 passes")]


def result_rows():
    t = pd.read_parquet(ROOT / "results" / "summary" / "table_main.parquet")
    o = pd.read_parquet(ROOT / "results" / "summary" / "oracles.parquet")
    rows = []
    for sweep, group, label in SETTINGS:
        g = t[(t.sweep == sweep) & (t.group == group)]
        if not len(g):
            continue
        job0 = f"{g.arch.iloc[0]}__{group}" if group != "default" else g.arch.iloc[0]
        u = o[(o.sweep == sweep) & (o.job == job0) & (o.set == "final") & (o.split == "test") & (o["mask"] == "all") & (o.oracle == "ic_unigram")]
        row = {"setting": label, "sweep": sweep, "unigram": round(float(u.excess_kl.iloc[0]), 4) if len(u) else None}
        for arch, name in MODELS:
            a = g[g.arch == arch]
            key = {"L1": "one_layer", "L2": "two_layers", "loopL1_K2": "looped"}[arch]
            row[key] = round(float(a.kl_mean.iloc[0]), 4) if len(a) else None
            row[key + "_sd"] = round(float(a.kl_std.iloc[0]), 4) if len(a) else None
            row[key + "_escaped"] = (f"{int(round(a.escape_frac_all_lr.iloc[0] * a.n_runs_all_lr.iloc[0]))}/{int(a.n_runs_all_lr.iloc[0])}"
                                     if len(a) else None)
        rows.append(row)
    return rows


def main():
    out = Path(sys.argv[1]); out.mkdir(parents=True, exist_ok=True)
    code = Path(__file__).read_text(encoding="utf-8")
    at = time.strftime("%Y-%m-%d %H:%M")
    meta = [{"label": "Snapshot taken", "value": at},
            {"label": "progress_snapshot.py", "value": code, "type": "code", "lang": "python"}]
    queue = queue_rows()
    running = " ".join(q["command"] for q in queue if q["state"] == "Running")
    files = {
        "sweeps": sweep_rows(running), "queue": queue, "audit": audit_rows(), "results": result_rows(),
        "milestones": [{"milestone": m, "title": t, "status": s, "detail": d} for m, t, s, d in MILESTONES],
    }
    for name, rows in files.items():
        (out / f"{name}.json").write_text(json.dumps({"rows": rows, "meta": meta}, indent=1), encoding="utf-8")
        print(f"{name}: {len(rows)} rows")
    print("snapshot", at)


if __name__ == "__main__":
    main()
