"""Small exploratory runs used to choose the step budget / batch size before a sweep (not a result).

    python -m src.analysis.pilot '{"model": {"n_layers": 2}, "train": {"steps": 4000}}' ...
Each JSON argument overrides the default Regime-B job; one line per member is printed.
"""
from __future__ import annotations

import json
import sys

import pandas as pd

from ..train import deep_update, train_job

DEFAULT = {
    "task": {"type": "icl_markov", "V": 3, "T": 128, "alpha": 1.0},
    "model": {"d_model": 64, "n_heads": 2, "pos_enc": "rope"},
    "train": {"steps": 6000, "batch_size": 64, "eval_every": 250, "warmup": 200, "grad_clip": 1.0,
              "n_eval_curve": 256, "n_eval_final": 1024},
    "lrs": [1e-4, 3e-4, 1e-3], "seeds": [0, 1, 2],
}


def main():
    for arg in sys.argv[1:]:
        over = json.loads(arg)
        job = json.loads(json.dumps(DEFAULT))
        if "type" in over.get("task", {}):
            job["task"] = over.pop("task")
        job = deep_update(job, over)
        r = train_job(job, None, verbose=False)
        prim = r["primary_ref"]
        df = pd.DataFrame(r["curves"])
        key = f"test/kl_{prim}/all"
        print(f"\n### {arg}\n    params={r['n_params']}  {r['member_steps_per_s']:.0f} member-steps/s  wall={r['wall_time_s']:.0f}s")
        print("    oracle KL to primary:", {k: round(v, 4) for k, v in r["oracle_kl"]["test"].items() if k.endswith("/all")})
        for m in r["members"]:
            c = df[(df.lr == m["lr"]) & (df.seed == m["seed"])]
            traj = " ".join(f"{v:.3f}" for v in c[key].iloc[:: max(1, len(c) // 12)])
            extra = "".join(f" {k.split('/')[-1]}={v:.4f}" for k, v in m.items()
                            if (k.startswith(f"test/kl_{prim}/") or k.startswith(f"train/kl_{prim}/")) and not k.endswith("/all"))
            extra += f" train={m[f'train/kl_{prim}/all']:.4f}" if f"train/kl_{prim}/all" in m else ""
            print(f"    lr={m['lr']:.0e} seed={m['seed']} final KL={m[f'test/kl_{prim}/all']:.4f}{extra} gn={c.grad_norm.iloc[-1]:.2f} | {traj}")


if __name__ == "__main__":
    main()
