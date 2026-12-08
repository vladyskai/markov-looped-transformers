"""Deterministic ensemble training and evaluation.

One *job* = (task, architecture) trained for every (learning rate, seed) pair at once. The E
members are independent models whose parameters live in one [E, P] tensor and are evaluated with
``torch.func.vmap``; member (lr, seed) receives exactly the initialisation and data stream it would
receive if trained alone (see tests/test_ensemble.py), so batching is purely a throughput device.

    python -m src.train configs/B_main.yaml [--shard i/n] [--only SUBSTR] [--force]
"""
from __future__ import annotations

import os

# Required by torch.use_deterministic_algorithms(True) for cuBLAS; set before torch is imported.
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import argparse  # noqa: E402
import copy  # noqa: E402
import functools  # noqa: E402
import hashlib  # noqa: E402
import itertools  # noqa: E402
import json  # noqa: E402
import math  # noqa: E402
import platform  # noqa: E402
import subprocess  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from pathlib import Path  # noqa: E402

CUBLAS_SET_BEFORE_TORCH = "torch" not in sys.modules or os.environ.get("_CUBLAS_SET_BEFORE_TORCH") == "1"

import numpy as np  # noqa: E402
import pandas as pd
import torch
import torch.nn.functional as F
import yaml
from torch.func import functional_call, vmap

from .data.oracles import EvalSet, kl, make_eval_set, make_task, sparse_lag_eval
from .data.markov import SparseLagTask
from .models.transformer import ModelConfig, Transformer, count_parameters, flops_per_token

ROOT = Path(__file__).resolve().parent.parent
EVAL_SEED = 10_000


# --------------------------------------------------------------------------- provenance
def code_hash() -> str:
    """Hash of the files that determine a training run (trainer, data, models); analysis scripts
    are excluded so that post-hoc tooling can evolve without invalidating recorded runs."""
    h = hashlib.sha256()
    files = [ROOT / "src" / "train.py", *sorted((ROOT / "src" / "data").glob("*.py")),
             *sorted((ROOT / "src" / "models").glob("*.py"))]
    for f in files:
        h.update(f.relative_to(ROOT).as_posix().encode())
        h.update(f.read_bytes().replace(b"\r\n", b"\n"))
    return h.hexdigest()[:16]


def git_state() -> dict:
    def run(*a):
        try:
            return subprocess.run(["git", *a], cwd=ROOT, capture_output=True, text=True).stdout.strip()
        except OSError:
            return ""
    return {"commit": run("rev-parse", "HEAD"),
            "dirty": bool(run("status", "--porcelain", "--", "src/train.py", "src/data", "src/models", "configs"))}


@functools.lru_cache(maxsize=1)
def provenance() -> dict:
    """Captured once per process (first call), i.e. for the code that is actually loaded."""
    return {
        "code_hash": code_hash(), "git": git_state(), "torch": torch.__version__,
        "cuda": torch.version.cuda, "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
        "python": platform.python_version(), "platform": platform.platform(),
        "cublas_workspace_config": os.environ.get("CUBLAS_WORKSPACE_CONFIG"),
        "cublas_set_before_torch": CUBLAS_SET_BEFORE_TORCH,
        "deterministic_algorithms": torch.are_deterministic_algorithms_enabled(),
    }


def set_determinism():
    """Bitwise run-to-run reproducibility on one machine. ``use_deterministic_algorithms`` is the
    part that matters: without it the CUDA backward of embedding / gather accumulates gradients in
    a non-deterministic order and two runs of the same job drift apart (~1e-5 nats after 1e4 steps)."""
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


# --------------------------------------------------------------------------- ensemble
def build_model(cfg: ModelConfig, seed: int) -> Transformer:
    torch.manual_seed(seed)
    return Transformer(cfg)


class Ensemble:
    """E independent copies of one architecture with parameters stored as a single [E, P] leaf."""

    def __init__(self, cfg: ModelConfig, seeds, device, flat: torch.Tensor | None = None):
        self.cfg, self.device = cfg, device
        self.base = build_model(cfg, 0).to(device)
        self.layout, off = [], 0
        for name, p in self.base.named_parameters():
            self.layout.append((name, tuple(p.shape), off, p.numel()))
            off += p.numel()
        self.P = off
        if flat is None:
            rows = [torch.cat([p.detach().flatten() for p in build_model(cfg, s).parameters()]) for s in seeds]
            flat = torch.stack(rows)
        self.flat = flat.to(device).clone().requires_grad_(True)
        self.E = self.flat.shape[0]
        decay = torch.zeros(self.P)
        for name, shape, o, n in self.layout:
            if len(shape) >= 2:
                decay[o:o + n] = 1.0
        self.decay_mask = decay.to(device)

    def params(self) -> dict:
        return {name: self.flat[:, o:o + n].view(self.E, *shape) for name, shape, o, n in self.layout}

    def forward(self, idx: torch.Tensor, **kw) -> torch.Tensor:
        """idx [E,B,T] -> logits [E,B,T,V]."""
        return vmap(lambda p, x: functional_call(self.base, p, (x,), kw))(self.params(), idx)

    def member(self, i: int) -> Transformer:
        m = Transformer(self.cfg)
        sd = {name: self.flat[i, o:o + n].detach().view(shape).clone() for name, shape, o, n in self.layout}
        m.load_state_dict(sd)
        return m.to(self.device).eval()


class EnsembleAdamW:
    """AdamW (decoupled weight decay) on the [E, P] tensor with a per-member learning rate.
    Identical update rule to ``torch.optim.AdamW``; decay applies to matrices only."""

    def __init__(self, ens: Ensemble, lr: torch.Tensor, betas=(0.9, 0.999), eps=1e-8, weight_decay=0.0):
        self.ens, self.lr, self.betas, self.eps, self.wd = ens, lr.to(ens.device), betas, eps, weight_decay
        self.m = torch.zeros_like(ens.flat)
        self.v = torch.zeros_like(ens.flat)
        self.t = 0

    @torch.no_grad()
    def step(self, lr_scale: float, grad_clip: float | None):
        p, g = self.ens.flat, self.ens.flat.grad
        gnorm = g.norm(dim=1)
        if grad_clip:
            g = g * (grad_clip / (gnorm + 1e-6)).clamp(max=1.0)[:, None]
        b1, b2 = self.betas
        self.t += 1
        lr = (self.lr * lr_scale)[:, None]
        self.m.mul_(b1).add_(g, alpha=1 - b1)
        self.v.mul_(b2).addcmul_(g, g, value=1 - b2)
        if self.wd:
            p.mul_(1 - lr * self.wd * self.decay_mask_row())
        denom = (self.v / (1 - b2 ** self.t)).sqrt_().add_(self.eps)
        p.sub_(lr * (self.m / (1 - b1 ** self.t)) / denom)
        self.ens.flat.grad = None
        return gnorm

    def decay_mask_row(self):
        return self.ens.decay_mask[None, :]


# --------------------------------------------------------------------------- evaluation
@torch.no_grad()
def evaluate(ens: Ensemble, es: EvalSet, chunk: int = 512, **fw) -> dict:
    """Cross-entropy and KL(ref || model) for every reference and mask -> {metric: tensor[E]}."""
    E, N = ens.E, es.x.shape[0]
    sums, counts = {}, {}
    for s in range(0, N, chunk):
        x = es.x[s:s + chunk]
        logq = F.log_softmax(ens.forward(x[None, :, :-1].expand(E, -1, -1), **fw).double(), -1)
        ce = -torch.gather(logq, -1, x[None, :, 1:, None].expand(E, -1, -1, 1)).squeeze(-1)
        vals = {"ce": ce}
        for rn, p in es.refs.items():
            vals[f"kl_{rn}"] = kl(p[None, s:s + chunk], logq)
        for mn, m in es.masks.items():
            mm = m[None, s:s + chunk].to(torch.float64)
            counts[mn] = counts.get(mn, 0.0) + float(mm.sum())
            for vn, v in vals.items():
                key = f"{vn}/{mn}"
                sums[key] = sums.get(key, 0.0) + (v * mm).sum((1, 2))
    return {k: (v / max(counts[k.split("/")[1]], 1.0)).cpu() for k, v in sums.items()}


# --------------------------------------------------------------------------- training
def lr_factor(step: int, steps: int, warmup: int, schedule: str, min_frac: float = 0.0) -> float:
    """Linear warm-up, then constant or cosine decay from 1 to ``min_frac``."""
    if step < warmup:
        return (step + 1) / warmup
    if schedule == "cosine":
        c = 0.5 * (1 + math.cos(math.pi * (step - warmup) / max(1, steps - warmup)))
        return min_frac + (1 - min_frac) * c
    return 1.0


def train_job(job: dict, out_dir: Path | None, device="cuda", verbose=True) -> dict:
    set_determinism()
    tcfg = job["train"]
    task = make_task(job["task"])
    mcfg = ModelConfig(vocab_size=task.V, max_len=task.T, **job["model"])
    members = [(float(lr), int(seed)) for lr in job["lrs"] for seed in job["seeds"]]
    E, B, T = len(members), tcfg["batch_size"], task.T
    ens = Ensemble(mcfg, [s for _, s in members], device)
    opt = EnsembleAdamW(ens, torch.tensor([lr for lr, _ in members]), betas=tuple(tcfg.get("betas", (0.9, 0.999))),
                        weight_decay=tcfg.get("weight_decay", 0.0))
    rngs = [np.random.default_rng([seed, 1]) for _, seed in members]

    curve_sets = {"test": make_eval_set(task, tcfg.get("n_eval_curve", 512), EVAL_SEED, device)}
    final_sets = {"test": make_eval_set(task, tcfg.get("n_eval_final", 4096), EVAL_SEED + 1, device)}
    if isinstance(task, SparseLagTask):
        tr = sparse_lag_eval(task, task.train_x[: tcfg.get("n_eval_curve", 512)].to(device))
        curve_sets["train"] = tr
        final_sets["train"] = sparse_lag_eval(task, task.train_x[: tcfg.get("n_eval_final", 4096)].to(device))
    loss_mask = curve_sets["test"].masks["all"][0]

    steps, eval_every = tcfg["steps"], tcfg["eval_every"]
    eval_chunk = tcfg.get("eval_chunk", 512)  # evaluation sequences per forward pass (memory: E * chunk * T^2 * H)
    snap_steps = set(tcfg.get("snapshot_steps", []))
    rows, snaps = [], {}
    acc_loss = torch.zeros(E, device=device)
    acc_gn = torch.zeros(E, device=device)
    acc_n, train_time = 0, 0.0

    def log(step):
        nonlocal acc_loss, acc_gn, acc_n
        ms = {}
        for sn, es in curve_sets.items():
            for k, v in evaluate(ens, es, eval_chunk).items():
                ms[f"{sn}/{k}"] = v
        tl = (acc_loss / max(acc_n, 1)).cpu()
        gn = (acc_gn / max(acc_n, 1)).cpu()
        for i, (lr, seed) in enumerate(members):
            row = {"step": step, "lr": lr, "seed": seed, "train_loss": float(tl[i]) if acc_n else float("nan"),
                   "grad_norm": float(gn[i]) if acc_n else float("nan")}
            row.update({k: float(v[i]) for k, v in ms.items()})
            rows.append(row)
        acc_loss.zero_(); acc_gn.zero_(); acc_n = 0
        return ms

    log(0)
    t_start = time.perf_counter()
    for step in range(steps):
        t0 = time.perf_counter()
        x, _ = task.sample(rngs, B, device)
        x = x.view(E, B, T + 1)
        logits = ens.forward(x[:, :, :-1])
        lg = logits[:, :, loss_mask]
        tg = x[:, :, 1:][:, :, loss_mask]
        loss = F.cross_entropy(lg.reshape(-1, task.V), tg.reshape(-1), reduction="none").view(E, -1).mean(1)
        loss.sum().backward()
        gn = opt.step(lr_factor(step, steps, tcfg.get("warmup", 0), tcfg.get("schedule", "constant"),
                                tcfg.get("lr_min_frac", 0.0)), tcfg.get("grad_clip"))
        acc_loss += loss.detach(); acc_gn += gn; acc_n += 1
        if (step + 1) % 50 == 0:
            torch.cuda.synchronize() if device == "cuda" else None
        train_time += time.perf_counter() - t0
        if (step + 1) % eval_every == 0 or step + 1 == steps:
            ms = log(step + 1)
            if verbose and ((step + 1) % (eval_every * 10) == 0 or step + 1 == steps):
                key = f"test/kl_{curve_sets['test'].primary}/all"
                print(f"  step {step + 1:>7d}  excess-KL min/med/max = {ms[key].min():.4f}/{ms[key].median():.4f}/"
                      f"{ms[key].max():.4f}  ({(step + 1) / (time.perf_counter() - t_start):.1f} it/s)", flush=True)
        if step + 1 in snap_steps:
            snaps[step + 1] = ens.flat.detach().cpu().clone()
    if device == "cuda":
        torch.cuda.synchronize()
    wall = time.perf_counter() - t_start

    final = {}
    for sn, es in final_sets.items():
        for k, v in evaluate(ens, es, eval_chunk).items():
            final[f"{sn}/{k}"] = v
    n_params = count_parameters(ens.base)
    result = {
        "job": job, "model_cfg": mcfg.to_dict(), "n_params": n_params,
        "flops_per_token": flops_per_token(mcfg, T), "ensemble_size": E,
        "wall_time_s": wall, "train_time_s": train_time, "steps_per_s": steps / max(train_time, 1e-9),
        "member_steps_per_s": E * steps / max(train_time, 1e-9),
        "oracle_ce": {sn: es.oracle_ce() for sn, es in final_sets.items()},
        "oracle_kl": {sn: es.oracle_kl(es.primary) for sn, es in final_sets.items()},
        "primary_ref": final_sets["test"].primary,
        "provenance": provenance(),
        "members": [dict(lr=lr, seed=seed, diverged=bool(not all(math.isfinite(float(v[i])) for v in final.values())),
                         **{k: float(v[i]) for k, v in final.items()}) for i, (lr, seed) in enumerate(members)],
    }
    if out_dir is not None:
        out_dir.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(rows).to_parquet(out_dir / "curves.parquet", index=False)
        torch.save({"flat": ens.flat.detach().cpu(), "layout": ens.layout, "model_cfg": mcfg.to_dict(),
                    "members": members, "snapshots": snaps}, out_dir / "ckpt.pt")
        (out_dir / "final.json").write_text(json.dumps(result, indent=1))
    result["curves"] = rows
    return result


def load_ensemble(job_dir: Path, device="cuda", snapshot: int | None = None):
    """Rebuild a trained job. Returns (Ensemble, members list [(lr, seed)], final.json dict)."""
    ck = torch.load(Path(job_dir) / "ckpt.pt", map_location="cpu", weights_only=False)
    cfg = ModelConfig(**ck["model_cfg"])
    flat = ck["flat"] if snapshot is None else ck["snapshots"][snapshot]
    ens = Ensemble(cfg, [], device, flat=flat)
    ens.flat.requires_grad_(False)
    final = json.loads((Path(job_dir) / "final.json").read_text())
    return ens, [tuple(m) for m in ck["members"]], final


# --------------------------------------------------------------------------- sweeps
def deep_update(base: dict, upd: dict) -> dict:
    for k, v in upd.items():
        if isinstance(v, dict) and isinstance(base.get(k), dict):
            deep_update(base[k], v)
        else:
            base[k] = copy.deepcopy(v)
    return base


def expand_jobs(sweep: dict) -> list[dict]:
    """Cartesian product of ``axes``; each axis entry is {name, <overrides of task/model/train>}."""
    base = {k: copy.deepcopy(sweep[k]) for k in ("task", "model", "train", "lrs", "seeds")}
    axes = sweep.get("axes", {})
    jobs = []
    for combo in itertools.product(*axes.values()) if axes else [()]:
        job = copy.deepcopy(base)
        names = []
        for entry in combo:
            entry = copy.deepcopy(entry)
            names.append(entry.pop("name"))
            deep_update(job, entry)
        job["name"] = "__".join(names) if names else "default"
        job["sweep"] = sweep["name"]
        jobs.append(job)
    return jobs


def load_sweep(path) -> dict:
    return yaml.safe_load(Path(path).read_text())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("config")
    ap.add_argument("--shard", default="0/1")
    ap.add_argument("--only", default=None)
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()
    sweep = load_sweep(args.config)
    provenance()  # pin code hash / commit before any training starts
    jobs = expand_jobs(sweep)
    i, n = map(int, args.shard.split("/"))
    todo = [j for idx, j in enumerate(jobs) if idx % n == i and (args.only is None or args.only in j["name"])]
    print(f"[{sweep['name']}] shard {i}/{n}: {len(todo)} of {len(jobs)} jobs", flush=True)
    for j in todo:
        out = ROOT / "results" / sweep["name"] / j["name"]
        if (out / "final.json").exists() and not args.force:
            print(f"skip {j['name']} (done)", flush=True)
            continue
        print(f"== {sweep['name']}/{j['name']}  ({len(j['lrs']) * len(j['seeds'])} members)", flush=True)
        r = train_job(j, out)
        print(f"   done in {r['wall_time_s']:.0f}s, {r['member_steps_per_s']:.0f} member-steps/s, "
              f"{r['n_params']} params", flush=True)


if __name__ == "__main__":
    main()
