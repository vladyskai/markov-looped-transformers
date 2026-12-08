"""Markov-chain generators for the three data regimes.

Regime 0  fixed binary first-order chain (the setting of arXiv:2402.04161).
Regime A  fixed sparse-lag high-order chain: x_t ~ K(. | x_{t-l1}, x_{t-l2}), order m = max(lags).
Regime B  in-context chains: a fresh first-order kernel P ~ Dirichlet(alpha)^V per sequence.

Every sampler is a deterministic function of explicit random variates drawn from a seeded
``numpy.random.Generator``; the GPU is only used to push those variates through the chain.
"""
from __future__ import annotations

import numpy as np
import torch

F64 = torch.float64


# --------------------------------------------------------------------------- first order
def inverse_cdf_maps(P: torch.Tensor, u: torch.Tensor) -> torch.Tensor:
    """Random transition maps. P [N,V,V] row-stochastic, u [N,S] uniforms in [0,1).

    Returns F [N,S,V] (long) with F[n,s,a] = inverse-CDF sample from row P[n,a] at u[n,s], i.e. the
    state reached from ``a`` at step ``s``. Entries are always in [0, V-1].
    """
    cdf = P.cumsum(-1)[..., :-1]  # [N,V,V-1]; the last threshold (==1) is implicit
    return (u[:, :, None, None] >= cdf[:, None, :, :]).sum(-1)


def compose_prefix(Fm: torch.Tensor) -> torch.Tensor:
    """Parallel prefix composition (Hillis-Steele scan) of transition maps.

    Fm [N,S,V] -> G [N,S,V] with G[:,s] = F_s o F_{s-1} o ... o F_0, in ceil(log2 S) gather steps.
    """
    G, S, w = Fm, Fm.shape[1], 1
    while w < S:
        G = torch.cat([G[:, :w], torch.gather(G[:, w:], -1, G[:, :-w])], dim=1)
        w *= 2
    return G


def sample_first_order(P: torch.Tensor, x0: torch.Tensor, u: torch.Tensor) -> torch.Tensor:
    """Sample N chains. P [N,V,V], x0 [N] long, u [N,S]. Returns x [N,S+1] with x[:,0] = x0.

    Exactly equal to the sequential recursion x_{s+1} = invcdf(P[x_s], u_s) (see tests).
    """
    G = compose_prefix(inverse_cdf_maps(P, u))
    xs = torch.gather(G, -1, x0[:, None, None].expand(-1, G.shape[1], 1)).squeeze(-1)
    return torch.cat([x0[:, None], xs], dim=1)


def sample_first_order_sequential(P: torch.Tensor, x0: torch.Tensor, u: torch.Tensor) -> torch.Tensor:
    """Reference implementation (one step at a time) used to validate the scan sampler."""
    cdf = P.cumsum(-1)[..., :-1]
    x, out = x0, [x0]
    for s in range(u.shape[1]):
        row = torch.gather(cdf, 1, x[:, None, None].expand(-1, 1, cdf.shape[-1])).squeeze(1)
        x = (u[:, s, None] >= row).sum(-1)
        out.append(x)
    return torch.stack(out, dim=1)


def stationary_distribution(P: torch.Tensor) -> torch.Tensor:
    """Stationary distribution of row-stochastic P [...,V,V] (float64): pi P = pi, sum(pi) = 1."""
    V = P.shape[-1]
    A = P.transpose(-1, -2) - torch.eye(V, dtype=P.dtype, device=P.device)
    A = torch.cat([A[..., :-1, :], torch.ones_like(A[..., :1, :])], dim=-2)
    b = torch.zeros(*P.shape[:-1], dtype=P.dtype, device=P.device)
    b[..., -1] = 1.0
    return torch.linalg.solve(A, b)


def dirichlet_kernels(rng: np.random.Generator, n: int, V: int, alpha: float) -> np.ndarray:
    """n kernels with i.i.d. Dirichlet(alpha * 1_V) rows, float64 [n,V,V], strictly positive."""
    g = np.maximum(rng.standard_gamma(alpha, size=(n, V, V)), 1e-300)
    return g / g.sum(-1, keepdims=True)


class ICLMarkovTask:
    """Regime B. x_0 ~ Uniform(V) (independent of P, which keeps the Dirichlet-multinomial update
    the *exact* Bayes predictor), then x_{t+1} ~ P[x_t]. A sample has T+1 tokens (T predictions)."""

    name = "icl_markov"

    def __init__(self, V: int, T: int, alpha: float):
        self.V, self.T, self.alpha = V, T, alpha

    def variates(self, rng: np.random.Generator, n: int, T: int | None = None):
        T = self.T if T is None else T
        P = dirichlet_kernels(rng, n, self.V, self.alpha)
        x0 = rng.integers(0, self.V, size=n)
        u = rng.random((n, T))
        return P, x0, u

    def sample(self, rngs, n: int, device, T: int | None = None):
        """One call per ensemble member rng; chains are simulated jointly on ``device``.
        Returns x [E*n, T+1] long and P [E*n, V, V] float64 (members concatenated in order)."""
        vs = [self.variates(r, n, T) for r in rngs]
        P = torch.from_numpy(np.concatenate([v[0] for v in vs])).to(device)
        x0 = torch.from_numpy(np.concatenate([v[1] for v in vs])).to(device)
        u = torch.from_numpy(np.concatenate([v[2] for v in vs])).to(device)
        return sample_first_order(P, x0, u), P


class FixedFirstOrderTask:
    """Regime 0. One fixed kernel P [V,V]; x_0 ~ stationary distribution (as in arXiv:2402.04161)."""

    name = "fixed_first_order"

    def __init__(self, P, T: int):
        self.P = torch.as_tensor(P, dtype=F64)
        self.V, self.T = self.P.shape[0], T
        self.pi = stationary_distribution(self.P)

    @classmethod
    def binary(cls, p: float, q: float, T: int):
        return cls([[1 - p, p], [q, 1 - q]], T)

    def sample(self, rngs, n: int, device, T: int | None = None):
        T = self.T if T is None else T
        u = torch.from_numpy(np.concatenate([r.random((n, T + 1)) for r in rngs])).to(device)
        N = u.shape[0]
        pi_cdf = self.pi.to(device).cumsum(-1)[:-1]
        x0 = (u[:, :1] >= pi_cdf[None, :]).sum(-1)
        P = self.P.to(device).expand(N, -1, -1)
        return sample_first_order(P, x0, u[:, 1:]), P


# --------------------------------------------------------------------------- sparse lags
class SparseLagTask:
    """Regime A. Fixed kernel K[a, b, :] = p(x_t = . | x_{t-l1} = a, x_{t-l2} = b), rows ~ Dirichlet.

    The chain has order m = max(lags) but only V^2 of its V^m contexts carry distinct rules. The
    training set is a *finite* list of sequences; a held-out position is "seen" iff its full
    order-m context (x_{t-m}, ..., x_{t-1}) occurs somewhere in the training set.
    """

    name = "sparse_lag"

    def __init__(self, V: int, T: int, lags=(1, 5), kernel_alpha: float = 0.3, kernel_seed: int = 0,
                 n_train: int = 2048, data_seed: int = 0):
        assert len(lags) == 2 and lags[0] < lags[1]
        self.V, self.T, self.lags, self.m = V, T, tuple(lags), max(lags)
        self.kernel_alpha, self.n_train = kernel_alpha, n_train
        krng = np.random.default_rng([kernel_seed, 7001])
        g = np.maximum(krng.standard_gamma(kernel_alpha, size=(V, V, V)), 1e-300)
        self.K = torch.from_numpy(g / g.sum(-1, keepdims=True))  # [V,V,V] float64
        self.train_x = self.generate(np.random.default_rng([data_seed, 7002]), n_train)  # cpu long
        self.train_ctx = torch.unique(self.context_ids(self.train_x)[:, self.m:])

    def generate(self, rng: np.random.Generator, n: int, T: int | None = None) -> torch.Tensor:
        """n sequences of T+1 tokens; the first m tokens are i.i.d. uniform (burn-in context)."""
        T = self.T if T is None else T
        l1, l2 = self.lags
        x = torch.empty((n, T + 1), dtype=torch.long)
        x[:, : self.m] = torch.from_numpy(rng.integers(0, self.V, size=(n, self.m)))
        u = torch.from_numpy(rng.random((n, T + 1)))
        for t in range(self.m, T + 1):
            x[:, t] = self.step(x[:, t - l1], x[:, t - l2], u[:, t])
        return x

    def step(self, a: torch.Tensor, b: torch.Tensor, u: torch.Tensor) -> torch.Tensor:
        """Next token given the two parents (a = x_{t-l1}, b = x_{t-l2}) and uniforms u (inverse CDF)."""
        cdf = self.K.to(a.device).cumsum(-1)[..., :-1]
        return (u[:, None] >= cdf[a, b]).sum(-1)

    def context_ids(self, x: torch.Tensor) -> torch.Tensor:
        """id[n,t] = base-V code of (x_{t-m}, ..., x_{t-1}) for t >= m (entries with t < m are -1)."""
        n, L = x.shape
        ids = torch.full((n, L), -1, dtype=torch.long, device=x.device)
        code = torch.zeros(n, L - self.m, dtype=torch.long, device=x.device)
        for j in range(self.m):
            code = code * self.V + x[:, j: L - self.m + j]
        ids[:, self.m:] = code
        return ids

    def true_probs(self, x: torch.Tensor) -> torch.Tensor:
        """p(x_{i+1} = . | history) for input positions i = 0..T-1 -> [N,T,V]; valid for i >= m-1."""
        l1, l2 = self.lags
        N, L = x.shape
        T = L - 1
        i = torch.arange(T, device=x.device)
        a = x[:, (i + 1 - l1).clamp(min=0)]
        b = x[:, (i + 1 - l2).clamp(min=0)]
        return self.K.to(x.device)[a, b]

    def sample(self, rngs, n: int, device, T: int | None = None):
        """Mini-batches are drawn with replacement from the fixed training set."""
        idx = np.concatenate([r.integers(0, self.n_train, size=n) for r in rngs])
        return self.train_x[idx].to(device), None
