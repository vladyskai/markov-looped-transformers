"""Exact analytical baselines ("oracles") and evaluation sets.

Convention: a sample x has T+1 tokens. Input position i in [0, T) sees x_0..x_i and predicts
x_{i+1}. Every predictor is returned as a probability tensor [N, T, V] in float64.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import torch
from scipy.special import digamma

from .markov import F64, FixedFirstOrderTask, ICLMarkovTask, SparseLagTask, stationary_distribution


# --------------------------------------------------------------------------- closed forms
def entropy(p: torch.Tensor) -> torch.Tensor:
    """Shannon entropy (nats) along the last dim, with 0 log 0 = 0."""
    return -torch.xlogy(p, p).sum(-1)


def kl(p: torch.Tensor, logq: torch.Tensor) -> torch.Tensor:
    """KL(p || q) along the last dim from probabilities p and log-probabilities logq."""
    return (torch.xlogy(p, p) - p * logq).sum(-1)


def entropy_rate(P: torch.Tensor) -> torch.Tensor:
    """H(P) = sum_a pi_a H(P[a]) for a fixed kernel: the Bayes risk of next-token prediction."""
    return (stationary_distribution(P) * entropy(P)).sum(-1)


def unigram_entropy(P: torch.Tensor) -> torch.Tensor:
    """H(pi): cross-entropy of the best context-free predictor on a stationary chain."""
    return entropy(stationary_distribution(P))


def expected_dirichlet_row_entropy(V: int, alpha: float) -> float:
    """E[H(p)] for p ~ Dirichlet(alpha 1_V):  psi(V alpha + 1) - psi(alpha + 1)."""
    return float(digamma(V * alpha + 1) - digamma(alpha + 1))


def bayes_ce_position1(V: int, alpha: float) -> float:
    """Exact expected Bayes cross-entropy at input position i=1 in Regime B (one observed
    transition, uniform x_0). With prob. 1/V the transition is a self-loop and the predictive is
    [(1+alpha), alpha, ...]/(1 + V alpha); otherwise the current row is unobserved (uniform)."""
    pred = np.full(V, alpha / (1 + V * alpha))
    pred[0] = (1 + alpha) / (1 + V * alpha)
    h = float(-(pred * np.log(pred)).sum())
    return h / V + (1 - 1 / V) * float(np.log(V))


# --------------------------------------------------------------------------- in-context estimators
def transition_counts(x: torch.Tensor, V: int) -> torch.Tensor:
    """C[n,i,b] = #{j < i : x_j = x_i, x_{j+1} = b}: transitions out of the current token that
    are visible at input position i. Returns float64 [N,T,V]."""
    N, T = x.shape[0], x.shape[1] - 1
    pair = torch.nn.functional.one_hot(x[:, :-1] * V + x[:, 1:], V * V).to(F64)  # pair j: (x_j,x_{j+1})
    cum = torch.cat([torch.zeros(N, 1, V * V, dtype=F64, device=x.device), pair.cumsum(1)[:, :-1]], 1)
    cum = cum.view(N, T, V, V)  # cum[:, i] counts pairs j <= i-1
    cur = x[:, :-1]
    return torch.gather(cum, 2, cur[:, :, None, None].expand(-1, -1, 1, V)).squeeze(2)


def token_counts(x: torch.Tensor, V: int) -> torch.Tensor:
    """c[n,i,b] = #{j <= i : x_j = b} -> float64 [N,T,V]."""
    return torch.nn.functional.one_hot(x[:, :-1], V).to(F64).cumsum(1)


def bayes_bigram(x: torch.Tensor, V: int, alpha: float) -> torch.Tensor:
    """Exact posterior predictive under P[a] ~ Dirichlet(alpha 1_V) i.i.d. and x_0 independent of P:
    q(b) = (C[b] + alpha) / (sum_b C[b] + V alpha). Zero counts give the uniform prior mean."""
    C = transition_counts(x, V)
    return (C + alpha) / (C.sum(-1, keepdim=True) + V * alpha)


def plugin_bigram(x: torch.Tensor, V: int, delta: float = 1e-3) -> torch.Tensor:
    """Empirical (maximum-likelihood) bigram, made finite by mixing with delta * uniform; rows with
    no observations fall back to uniform."""
    C = transition_counts(x, V)
    n = C.sum(-1, keepdim=True)
    mle = torch.where(n > 0, C / n.clamp(min=1), torch.full_like(C, 1.0 / V))
    return (1 - delta) * mle + delta / V


def incontext_unigram(x: torch.Tensor, V: int, alpha: float = 1.0) -> torch.Tensor:
    """In-context unigram frequency with add-alpha smoothing (ignores the current token's identity
    as a conditioning variable)."""
    c = token_counts(x, V)
    return (c + alpha) / (c.sum(-1, keepdim=True) + V * alpha)


def global_unigram(x: torch.Tensor, V: int) -> torch.Tensor:
    """Marginal next-token law under the symmetric prior: uniform."""
    N, T = x.shape[0], x.shape[1] - 1
    return torch.full((N, T, V), 1.0 / V, dtype=F64, device=x.device)


# --------------------------------------------------------------------------- evaluation sets
@dataclass
class EvalSet:
    """Fixed held-out data with reference predictors and position masks (all on one device)."""
    x: torch.Tensor                                   # [N, T+1] long
    refs: dict = field(default_factory=dict)          # name -> probs [N,T,V] float64
    masks: dict = field(default_factory=dict)         # name -> bool [N,T]; "all" is the loss mask
    primary: str = "bayes"                            # reference used for the headline excess KL

    def oracle_ce(self) -> dict:
        """Cross-entropy of every reference predictor on every mask (nats/token)."""
        tgt = self.x[:, 1:, None]
        out = {}
        for rn, p in self.refs.items():
            nll = -torch.log(torch.gather(p, -1, tgt).squeeze(-1))
            for mn, m in self.masks.items():
                out[f"{rn}/{mn}"] = float(nll[m].mean())
        return out

    def oracle_kl(self, target: str) -> dict:
        """KL(target || ref) for every other reference, on every mask."""
        out = {}
        for rn, p in self.refs.items():
            if rn == target:
                continue
            d = kl(self.refs[target], torch.log(p))
            for mn, m in self.masks.items():
                out[f"{rn}/{mn}"] = float(d[m].mean())
        return out


def make_eval_set(task, n: int, seed: int, device, T: int | None = None) -> EvalSet:
    rng = np.random.default_rng([seed, 9001])
    if isinstance(task, ICLMarkovTask):
        x, P = task.sample([rng], n, device, T)
        V = task.V
        kern = torch.gather(P, 1, x[:, :-1, None].expand(-1, -1, V))  # P[n, x_i, :]
        refs = {
            "kernel": kern,
            "bayes": bayes_bigram(x, V, task.alpha),
            "plugin": plugin_bigram(x, V),
            "ic_unigram": incontext_unigram(x, V),
            "unigram": global_unigram(x, V),
        }
        masks = {"all": torch.ones(x.shape[0], x.shape[1] - 1, dtype=torch.bool, device=device)}
        return EvalSet(x, refs, masks, primary="bayes")
    if isinstance(task, FixedFirstOrderTask):
        x, P = task.sample([rng], n, device, T)
        V = task.V
        kern = torch.gather(P, 1, x[:, :-1, None].expand(-1, -1, V))
        pi = task.pi.to(device).expand(x.shape[0], x.shape[1] - 1, V)
        refs = {"kernel": kern, "unigram": pi.clone(), "ic_bigram": bayes_bigram(x, V, 1.0)}
        masks = {"all": torch.ones(x.shape[0], x.shape[1] - 1, dtype=torch.bool, device=device)}
        return EvalSet(x, refs, masks, primary="kernel")
    if isinstance(task, SparseLagTask):
        x = task.generate(rng, n, T).to(device)
        return sparse_lag_eval(task, x)
    raise TypeError(task)


def sparse_lag_eval(task: SparseLagTask, x: torch.Tensor) -> EvalSet:
    """Regime A references. ``struct_bayes`` knows the two parent lags and estimates the V^2 rows
    from the training set (Dirichlet posterior mean): the best achievable from finite data.
    ``lag1`` conditions on x_{t-l1} only; ``unigram`` on nothing (both fit on the training set)."""
    V, m, (l1, l2) = task.V, task.m, task.lags
    dev = x.device
    N, T = x.shape[0], x.shape[1] - 1
    tx = task.train_x
    t = torch.arange(m, tx.shape[1])
    a, b, c = tx[:, t - l1].reshape(-1), tx[:, t - l2].reshape(-1), tx[:, t].reshape(-1)
    cnt = torch.zeros(V, V, V, dtype=F64).index_put_((a, b, c), torch.ones(a.numel(), dtype=F64), accumulate=True)
    struct = (cnt + task.kernel_alpha) / (cnt.sum(-1, keepdim=True) + V * task.kernel_alpha)
    lag1 = (cnt.sum(1) + 1.0) / (cnt.sum((1, 2))[:, None] + V)
    uni = (cnt.sum((0, 1)) + 1.0) / (cnt.sum() + V)
    i = torch.arange(T, device=dev)
    pa, pb = x[:, (i + 1 - l1).clamp(min=0)], x[:, (i + 1 - l2).clamp(min=0)]
    refs = {
        "kernel": task.true_probs(x),
        "struct_bayes": struct.to(dev)[pa, pb],
        "lag1": lag1.to(dev)[pa],
        "unigram": uni.to(dev).expand(N, T, V).clone(),
    }
    valid = (i >= m - 1)[None, :].expand(N, T)
    seen = torch.isin(task.context_ids(x)[:, 1:], task.train_ctx.to(dev))
    masks = {"all": valid.clone(), "seen": valid & seen, "unseen": valid & ~seen}
    return EvalSet(x, refs, masks, primary="kernel")


def make_task(cfg: dict):
    cfg = dict(cfg)
    kind = cfg.pop("type")
    if kind == "icl_markov":
        return ICLMarkovTask(**cfg)
    if kind == "binary_markov":
        return FixedFirstOrderTask.binary(cfg["p"], cfg["q"], cfg["T"])
    if kind == "sparse_lag":
        cfg["lags"] = tuple(cfg["lags"])
        return SparseLagTask(**cfg)
    raise ValueError(kind)
