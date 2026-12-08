"""Mechanistic measurements: attention-role scores per site/head and causal ablations.

Definitions (input position i holds token x_i and predicts x_{i+1}; A = attention pattern [N,T,T]):
  prev-token score   mean_i A[i, i-1]                                  (i >= 1)
  induction score    mean_i sum_{1 <= j <= i, x_{j-1} = x_i} A[i, j]   mass on tokens that *followed*
                     earlier occurrences of the current token: exactly the sufficient statistics of
                     the in-context bigram estimator. Position j = i counts when x_{i-1} = x_i.
  same-token score   mean_i sum_{j < i, x_j = x_i} A[i, j]
  self score         mean_i A[i, i]
Each score comes with the value a uniform causal pattern would obtain ("chance").
"""
from __future__ import annotations

import torch
import torch.nn.functional as F

from ..data.oracles import EvalSet, kl


def role_targets(x_in: torch.Tensor) -> dict:
    """Boolean target sets [N,T,T] (query i, key j) for every role, already causal."""
    N, T = x_in.shape
    dev = x_in.device
    i = torch.arange(T, device=dev)
    causal = (i[None, :] <= i[:, None])[None]
    same = (x_in[:, :, None] == x_in[:, None, :])                       # x_j == x_i
    prev_tok = torch.cat([torch.full((N, 1), -1, device=dev), x_in[:, :-1]], 1)  # x_{j-1}
    ind = (prev_tok[:, None, :] == x_in[:, :, None]) & causal           # x_{j-1} == x_i, j <= i
    return {
        "prev": (i[None, :] == i[:, None] - 1)[None].expand(N, -1, -1),
        "induction": ind,
        "same": same & causal & (i[None, :] < i[:, None])[None],
        "self": (i[None, :] == i[:, None])[None].expand(N, -1, -1),
    }


@torch.no_grad()
def attention_scores(model, x_in: torch.Tensor, **fw) -> dict:
    """{role: tensor[n_sites, n_heads]} plus {"chance": {role: float}} on a batch of inputs."""
    tap = {}
    model(x_in, tap=tap, **fw)
    targets = role_targets(x_in)
    N, T = x_in.shape
    i = torch.arange(T, device=x_in.device)
    unif = ((i[None, :] <= i[:, None]).float() / (i[:, None] + 1).float())[None]
    valid = {"prev": i >= 1, "induction": i >= 1, "same": i >= 1, "self": i >= 0}
    sites = sorted(tap["attn"])
    out, chance = {}, {}
    for role, tg in targets.items():
        v = valid[role]
        chance[role] = float((unif * tg).sum(-1)[:, v].mean())
        out[role] = torch.stack([(tap["attn"][s] * tg[:, None]).sum(-1)[:, :, v].mean((0, 2)) for s in sites]).cpu()
    out["chance"] = chance
    return out


@torch.no_grad()
def excess_kl(model, es: EvalSet, ref: str | None = None, mask: str = "all", chunk: int = 512, **fw) -> float:
    """mean KL(ref || model) on an evaluation set for a single model."""
    ref = ref or es.primary
    tot, cnt = 0.0, 0.0
    for s in range(0, es.x.shape[0], chunk):
        x = es.x[s:s + chunk]
        logq = F.log_softmax(model(x[:, :-1], **fw).double(), -1)
        m = es.masks[mask][s:s + chunk]
        tot += float((kl(es.refs[ref][s:s + chunk], logq) * m).sum())
        cnt += float(m.sum())
    return tot / cnt


@torch.no_grad()
def ablation_table(model, es: EvalSet, modes=("zero", "mean", "uniform")) -> list[dict]:
    """Delta excess-KL for every (site, head, mode), every skipped site and every zeroed MLP."""
    cfg = model.cfg
    n_sites = cfg.n_sites
    base = excess_kl(model, es)
    rows = [{"kind": "baseline", "kl": base, "delta": 0.0}]
    for s in range(n_sites):
        for h in range(cfg.n_heads):
            for mode in modes:
                v = excess_kl(model, es, ablate={(s, h): mode})
                rows.append({"kind": "head", "site": s, "head": h, "mode": mode, "kl": v, "delta": v - base})
        v = excess_kl(model, es, ablate={(s, "mlp"): "zero"})
        rows.append({"kind": "mlp", "site": s, "mode": "zero", "kl": v, "delta": v - base})
        v = excess_kl(model, es, skip_sites=(s,))
        rows.append({"kind": "skip", "site": s, "kl": v, "delta": v - base})
    # the same head ablated at *every* site (the natural unit in a weight-tied model)
    for h in range(cfg.n_heads):
        for mode in modes:
            v = excess_kl(model, es, ablate={(s, h): mode for s in range(n_sites)})
            rows.append({"kind": "head_all_sites", "head": h, "mode": mode, "kl": v, "delta": v - base})
    return rows
