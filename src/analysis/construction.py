"""Explicit weights for a looped block that computes in-context transition frequencies
(Proposition 3 of the paper), and a direct numerical check of the claim.

Simplified block (no normalisation, relative positional attention bias, ReLU MLP of width V):

    residual stream  h_t = [cur | prev | out] in R^{3V},   h_t^0 = [e(x_t) | 0 | 0]
    head A  score(t, j) = beta * 1{t - j = 1}                    OV: cur -> prev
    head B  score(t, j) = beta * <prev_j, cur_t>                 OV: cur -> out
    MLP     out <- out - ReLU(out - C * (sum(prev) - 1))         with C = 1

All heads use causal softmax attention and read the block input (parallel heads); the MLP reads
the residual stream after attention. One and the same block is applied K >= 2 times.

Claim. With the convention x_{-1} := x_0 let M_t = {0 <= j <= t : x_{j-1} = x_t}. After K
iterations out_t / (K - 1) is within O(T beta exp(-beta)) of the transition-frequency vector
f_t = |M_t|^{-1} sum_{j in M_t} e(x_j), uniformly over sequences and positions with M_t non-empty
(if M_t is empty, head B attends uniformly and out_t / (K - 1) is the unigram frequency vector).

    python -m src.analysis.construction      # prints the worst-case error for a few beta
"""
from __future__ import annotations

import numpy as np


def looped_block(h: np.ndarray, V: int, beta: float, C: float = 1.0) -> np.ndarray:
    """One application of the block to h [T, 3V]."""
    T = h.shape[0]
    cur, prev = h[:, :V], h[:, V:2 * V]
    causal = np.tril(np.ones((T, T), dtype=bool))

    def attend(score):
        score = np.where(causal, score, -np.inf)
        w = np.exp(score - score.max(1, keepdims=True))
        return w / w.sum(1, keepdims=True)

    t, j = np.indices((T, T))
    a = attend(beta * (t - j == 1))             # head A: previous token
    b = attend(beta * (cur @ prev.T))           # head B: keys whose `prev` slot matches the query's token
    h = h.copy()
    h[:, V:2 * V] += a @ cur
    h[:, 2 * V:] += b @ cur
    gate = C * (h[:, V:2 * V].sum(1, keepdims=True) - 1.0)
    h[:, 2 * V:] -= np.maximum(h[:, 2 * V:] - gate, 0.0)
    return h


def looped_forward(x: np.ndarray, V: int, beta: float, K: int = 2) -> np.ndarray:
    """out slot after K iterations, divided by K - 1. x [T] ints -> [T, V]."""
    h = np.zeros((len(x), 3 * V))
    h[np.arange(len(x)), x] = 1.0
    for _ in range(K):
        h = looped_block(h, V, beta)
    return h[:, 2 * V:] / (K - 1)


def transition_frequencies(x: np.ndarray, V: int) -> np.ndarray:
    """f_t = mean of e(x_j) over j in M_t = {0 <= j <= t : x_{j-1} = x_t}, with x_{-1} := x_0."""
    T = len(x)
    xp = np.concatenate([x[:1], x[:-1]])
    f = np.zeros((T, V))
    for t in range(T):
        js = [j for j in range(t + 1) if xp[j] == x[t]]
        for j in js:
            f[t, x[j]] += 1.0 / len(js)
    return f


def worst_case_error(V=3, T=64, beta=30.0, K=2, n=200, seed=0) -> float:
    rng = np.random.default_rng(seed)
    err = 0.0
    for _ in range(n):
        P = rng.dirichlet(np.full(V, rng.choice([0.2, 1.0])), size=V)
        x = [int(rng.integers(V))]
        for _ in range(T - 1):
            x.append(int(rng.choice(V, p=P[x[-1]])))
        x = np.array(x)
        f = transition_frequencies(x, V)
        seen = f.sum(1) > 0                      # positions with M_t non-empty
        err = max(err, float(np.abs(looped_forward(x, V, beta, K) - f)[seen].max()))
    return err


if __name__ == "__main__":
    for beta in (5.0, 10.0, 20.0, 30.0):
        print(f"beta = {beta:>4}:  K=2 max error {worst_case_error(beta=beta, K=2, n=50):.2e}   "
              f"K=4 max error {worst_case_error(beta=beta, K=4, n=50):.2e}")
