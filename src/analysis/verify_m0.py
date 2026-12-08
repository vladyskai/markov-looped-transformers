"""Milestone 0: Monte-Carlo verification of generators and analytical oracles + GPU micro-benchmark.

Writes results/m0/verification.json. Every check records the measured discrepancy, the tolerance
and a boolean verdict; nothing is tuned to pass.

    python -m src.analysis.verify_m0
"""
from __future__ import annotations

import json
import math
import time

import numpy as np
import torch
from scipy import stats

from ..data import markov as mk
from ..data import oracles as orc
from ..train import ROOT, provenance, train_job

DEV = "cuda"
TOL = 1e-3
N_SEQ = 1_000_000  # "10^6 generated samples" = 10^6 independent sequences per check
MIN_VISITS = 6.25e6  # visits at which 1e-3 equals 5 standard errors of a frequency (worst case p = 1/2)
N_EARLY = 100_000_000  # sequences for statistics that get one sample per sequence (positions 0 and 1)


def check(out, name, value, tol=TOL, extra=None):
    ok = bool(math.isfinite(value) and abs(value) <= tol)
    out["checks"].append({"name": name, "abs_discrepancy": float(abs(value)), "tolerance": tol, "pass": ok, **(extra or {})})
    print(f"  [{'PASS' if ok else 'FAIL'}] {name}: |d| = {abs(value):.2e} (tol {tol:.0e})", flush=True)


def normal_z(p_hat, p, n):
    """max |z| of binomial frequencies, restricted to cells where the normal approximation holds
    (expected successes and failures both >= 20); cells with p ~ 1e-9 have near-zero variance and
    a single observation would otherwise produce a meaningless z-score."""
    ok = (n * p >= 20) & (n * (1 - p) >= 20)
    z = (p_hat - p).abs() / torch.sqrt((p * (1 - p)).clamp(min=1e-300) / n)
    return z[ok].max() if ok.any() else torch.tensor(0.0)


# --------------------------------------------------------------------------- first-order kernels
def verify_fixed_kernel(out, label, P, seed=0):
    """10^6 stationary chains from one kernel: frequencies, entropy rate and unigram loss.
    The chain length is fixed *before* sampling so that the rarest state is visited >= MIN_VISITS
    times in expectation, i.e. the 1e-3 tolerance is >= 5 standard errors for every kernel row."""
    pi_min = float(mk.stationary_distribution(torch.as_tensor(P, dtype=torch.float64)).min())
    T = int(min(max(math.ceil(MIN_VISITS / (pi_min * N_SEQ)), 64), 8192))
    task = mk.FixedFirstOrderTask(P, T)
    V = task.V
    rng = np.random.default_rng([seed, 11])
    tok = torch.zeros(V, dtype=torch.float64, device=DEV)
    trans = torch.zeros(V * V, dtype=torch.float64, device=DEV)
    chunk = max(1000, min(100_000, 6_400_000 // T))
    for _ in range(N_SEQ // chunk):
        x, _ = task.sample([rng], chunk, DEV)
        tok += torch.bincount(x.flatten(), minlength=V)
        trans += torch.bincount((x[:, :-1] * V + x[:, 1:]).flatten(), minlength=V * V)
    trans = trans.view(V, V).cpu()
    Phat = trans / trans.sum(-1, keepdim=True)
    pihat = (tok / tok.sum()).cpu()
    Pt, pi = task.P, task.pi
    n = trans.sum()
    mc_rate = float(-(trans * torch.log(Pt)).sum() / n)            # MC cross-entropy of the true kernel
    mc_uni = float(-(tok.cpu() * torch.log(pi)).sum() / tok.sum())  # MC cross-entropy of the unigram
    z = normal_z(Phat, Pt, trans.sum(-1, keepdim=True))
    check(out, f"{label}: stationary distribution", float((pihat - pi).abs().max()))
    check(out, f"{label}: transition kernel", float((Phat - Pt).abs().max()),
          extra={"max_abs_z": float(z), "chain_length": T, "min_state_visits": float(trans.sum(-1).min())})
    check(out, f"{label}: entropy rate H(P) vs MC", mc_rate - float(orc.entropy_rate(Pt)))
    check(out, f"{label}: unigram loss H(pi) vs MC", mc_uni - float(orc.unigram_entropy(Pt)))


# --------------------------------------------------------------------------- Regime B
def verify_icl(out, V, T, alpha, seed=0):
    task = mk.ICLMarkovTask(V, T, alpha)
    label = f"B(V={V},T={T},alpha={alpha})"
    rng = np.random.default_rng([seed, 12])
    acc = {}
    def add(k, v):
        acc[k] = acc.get(k, 0.0) + v
    paired = {k: [] for k in ("bayes", "plugin", "ic_unigram", "unigram")}
    chunk = 25_000 if T <= 128 else 12_500
    for c in range(N_SEQ // chunk):
        x, P = task.sample([rng], chunk, DEV)
        tgt = x[:, 1:, None]
        refs = {
            "kernel": torch.gather(P, 1, x[:, :-1, None].expand(-1, -1, V)),
            "bayes": orc.bayes_bigram(x, V, alpha), "plugin": orc.plugin_bigram(x, V),
            "ic_unigram": orc.incontext_unigram(x, V), "unigram": orc.global_unigram(x, V),
        }
        for p in refs.values():
            assert torch.isfinite(p).all() and (p > 0).all(), "non-finite / zero-probability oracle output"
        nll = {k: -torch.log(torch.gather(p, -1, tgt).squeeze(-1)) for k, p in refs.items()}
        for k, v in nll.items():
            add(f"ce_{k}", float(v.sum()))
            if k in paired and len(paired[k]) * chunk < 8192:
                paired[k].append(v.mean(1).cpu())
        for k in ("plugin", "ic_unigram", "unigram"):
            add(f"kl_bayes_{k}", float(orc.kl(refs["bayes"], torch.log(refs[k])).sum()))
        add("kl_kernel_bayes", float(orc.kl(refs["kernel"], torch.log(refs["bayes"])).sum()))
        add("row_entropy", float(orc.entropy(P).sum()))
        # empirical next-token frequency vs mean true-kernel probability, per current token
        oh = torch.nn.functional.one_hot(x[:, 1:], V).double()
        cur = torch.nn.functional.one_hot(x[:, :-1], V).double()
        add("resid", torch.einsum("nta,ntb->ab", cur, oh - refs["kernel"]).cpu())
        add("visits", cur.sum((0, 1)).cpu())
    n_tok, n_seq = N_SEQ * T, N_SEQ
    ce = {k[3:]: v / n_tok for k, v in acc.items() if k.startswith("ce_") and "pos" not in k}
    check(out, f"{label}: next-token freq vs kernel (per current token)", float((acc["resid"] / acc["visits"][:, None]).abs().max()))
    check(out, f"{label}: E[H(P_a)] = psi(V a+1)-psi(a+1) vs MC kernel entropy", acc["row_entropy"] / (n_seq * V) - orc.expected_dirichlet_row_entropy(V, alpha))
    check(out, f"{label}: CE(Bayes)-CE(kernel) = E KL(kernel||Bayes)", (ce["bayes"] - ce["kernel"]) - acc["kl_kernel_bayes"] / n_tok)
    for k in ("plugin", "ic_unigram", "unigram"):
        check(out, f"{label}: CE({k})-CE(Bayes) = E KL(Bayes||{k})", (ce[k] - ce["bayes"]) - acc[f"kl_bayes_{k}"] / n_tok)
    # Bayes strictly beats plug-in / unigram baselines on held-out sequences (paired over 8192 seqs)
    pb = {k: torch.cat(v)[:8192].numpy() for k, v in paired.items()}
    tests = {}
    for k in ("plugin", "ic_unigram", "unigram"):
        d = pb[k] - pb["bayes"]
        t = stats.ttest_1samp(d, 0.0, alternative="greater")
        w = stats.wilcoxon(d, alternative="greater")
        tests[k] = {"mean_gap_nats": float(d.mean()), "t": float(t.statistic), "p_t": float(t.pvalue), "p_wilcoxon": float(w.pvalue),
                    "pass": bool(d.mean() > 0 and t.pvalue < 1e-6 and w.pvalue < 1e-6)}
        print(f"  [{'PASS' if tests[k]['pass'] else 'FAIL'}] {label}: Bayes < {k}: gap {d.mean():.4f} nats, "
              f"t = {t.statistic:.1f}, p_t = {t.pvalue:.1e}, p_wilcoxon = {w.pvalue:.1e}", flush=True)
    out["regime_B"][label] = {"oracle_ce_nats": ce, "bayes_vs_baselines": tests,
                              "E_KL_kernel_bayes": acc["kl_kernel_bayes"] / n_tok,
                              "E_KL_bayes_ic_unigram": acc["kl_bayes_ic_unigram"] / n_tok}


def verify_icl_early(out, V, alpha, seed=0):
    """Statistics with one sample per sequence (x_0 law, cross-entropies at input positions 0, 1).
    -log P has standard deviation up to ~2 nats for alpha = 0.2, so N_EARLY = 1e8 sequences are
    used: 5 standard errors = 1e-3. Sequences are short (3 tokens); the sampler is unchanged."""
    task = mk.ICLMarkovTask(V, 2, alpha)
    label = f"B(V={V},alpha={alpha}) early positions"
    rng = np.random.default_rng([seed, 14])
    x0 = torch.zeros(V, dtype=torch.float64, device=DEV)
    s = {"k0": 0.0, "k0sq": 0.0, "b0": 0.0, "b1": 0.0, "b1sq": 0.0}
    P_sum = torch.zeros(V, V, dtype=torch.float64, device=DEV)
    P_sq = torch.zeros(V, V, dtype=torch.float64, device=DEV)
    chunk = 5_000_000
    for _ in range(N_EARLY // chunk):
        x, P = task.sample([rng], chunk, DEV)
        kern = torch.gather(P, 1, x[:, :-1, None].expand(-1, -1, V))
        bay = orc.bayes_bigram(x, V, alpha)
        nk = -torch.log(torch.gather(kern, -1, x[:, 1:, None]).squeeze(-1))
        nb = -torch.log(torch.gather(bay, -1, x[:, 1:, None]).squeeze(-1))
        x0 += torch.bincount(x[:, 0], minlength=V)
        P_sum += P.sum(0); P_sq += (P ** 2).sum(0)
        s["k0"] += float(nk[:, 0].sum()); s["k0sq"] += float((nk[:, 0] ** 2).sum())
        s["b0"] += float(nb[:, 0].sum()); s["b1"] += float(nb[:, 1].sum()); s["b1sq"] += float((nb[:, 1] ** 2).sum())
    n = N_EARLY
    se_k0 = math.sqrt(max(s["k0sq"] / n - (s["k0"] / n) ** 2, 0) / n)
    se_b1 = math.sqrt(max(s["b1sq"] / n - (s["b1"] / n) ** 2, 0) / n)
    check(out, f"{label}: x_0 uniform", float((x0.cpu() / n - 1 / V).abs().max()), extra={"std_error": math.sqrt((1 / V) * (1 - 1 / V) / n)})
    var_th = (1 / V) * (1 - 1 / V) / (V * alpha + 1)
    mean_P = (P_sum / n).cpu()
    check(out, f"{label}: E[P_ab] = 1/V", float((mean_P - 1 / V).abs().max()), extra={"std_error": math.sqrt(var_th / n)})
    check(out, f"{label}: Var[P_ab] Dirichlet formula", float(((P_sq / n).cpu() - mean_P ** 2 - var_th).abs().max()))
    check(out, f"{label}: kernel CE at position 0 vs psi formula", s["k0"] / n - orc.expected_dirichlet_row_entropy(V, alpha), extra={"std_error": se_k0})
    check(out, f"{label}: Bayes CE at position 0 = log V", s["b0"] / n - math.log(V))
    check(out, f"{label}: Bayes CE at position 1 closed form", s["b1"] / n - orc.bayes_ce_position1(V, alpha), extra={"std_error": se_b1})


# --------------------------------------------------------------------------- Regime A
def sparse_stationary(task: mk.SparseLagTask, iters=5000, tol=1e-14):
    """Exact stationary law of the order-m chain over V^m states by power iteration.
    State tensor axes: (x_{t-1}, ..., x_{t-m})."""
    V, m, (l1, l2) = task.V, task.m, task.lags
    K = task.K.to(DEV)
    letters = "abcdefgh"[:m]
    eq = f"{letters},{letters[l1 - 1]}{letters[l2 - 1]}z->z{letters[:-1]}"
    pi = torch.full([V] * m, 1.0 / V ** m, dtype=torch.float64, device=DEV)
    for it in range(iters):
        new = torch.einsum(eq, pi, K)
        delta = float((new - pi).abs().sum())
        pi = new / new.sum()
        if delta < tol:
            break
    dims = [d for d in range(m) if d not in (l1 - 1, l2 - 1)]
    return pi, pi.sum(dims), it + 1


def verify_sparse(out, V, lags, seed=0, n_chains=N_SEQ):
    task = mk.SparseLagTask(V=V, T=64, lags=lags, n_train=64)
    label = f"A(V={V},lags={lags})"
    l1, l2 = lags
    m = task.m
    pi, pair, iters = sparse_stationary(task)
    K = task.K.to(DEV)
    rate = float((pair * orc.entropy(K)).sum())
    tok_th = pair.sum(1)
    # run long enough that the rarest (a, b) context is visited >= 6.25e6 times (1e-3 = 5 sigma at p=1/2)
    steps = int(min(max(6.25e6 / (float(pair.min()) * n_chains), 2000), 60_000))
    g = torch.Generator(device=DEV).manual_seed(seed + 13)
    hist = torch.randint(0, V, (n_chains, m), generator=g, device=DEV)  # hist[:, j] = x_{t-1-j}
    counts = torch.zeros(V ** 3, dtype=torch.float64, device=DEV)
    burn = 500
    for s in range(burn + steps):
        a, b = hist[:, l1 - 1], hist[:, l2 - 1]
        c = task.step(a, b, torch.rand(n_chains, generator=g, device=DEV, dtype=torch.float64))
        if s >= burn:
            counts += torch.bincount((a * V + b) * V + c, minlength=V ** 3)
        hist = torch.cat([c[:, None], hist[:, :-1]], dim=1)
    counts = counts.view(V, V, V)
    n_ctx = counts.sum(-1)
    Khat = counts / n_ctx[..., None]
    z = normal_z(Khat, K, n_ctx[..., None])
    mc_rate = float(-(counts * torch.log(K)).sum() / counts.sum())
    check(out, f"{label}: token stationary distribution (power iteration)", float((counts.sum((0, 1)) / counts.sum() - tok_th).abs().max()))
    check(out, f"{label}: parent-pair stationary distribution", float((n_ctx / counts.sum() - pair).abs().max()))
    check(out, f"{label}: transition kernel K[a,b,.]", float((Khat - K).abs().max()),
          extra={"max_abs_z": float(z), "min_context_visits": float(n_ctx.min()), "transitions": float(counts.sum())})
    check(out, f"{label}: entropy rate vs MC", mc_rate - rate)
    out["regime_A"][label] = {"entropy_rate_nats": rate, "unigram_entropy_nats": float(orc.entropy(tok_th)),
                              "power_iterations": iters, "n_states": V ** m, "min_pair_prob": float(pair.min()),
                              "transitions_simulated": float(counts.sum())}


# --------------------------------------------------------------------------- throughput
BENCH = {"batch_size": 64, "T": 128, "steps": 300, "lrs": [1e-4, 3e-4, 1e-3], "seeds": [0, 1, 2, 3, 4]}  # micro-benchmark setting


def benchmark(out):
    base = {"task": {"type": "icl_markov", "V": 3, "T": BENCH["T"], "alpha": 1.0},
            "train": {"steps": BENCH["steps"], "batch_size": BENCH["batch_size"], "eval_every": BENCH["steps"], "warmup": 50, "grad_clip": 1.0,
                      "n_eval_curve": 64, "n_eval_final": 64},
            "lrs": BENCH["lrs"], "seeds": BENCH["seeds"]}
    archs = {"L1": {"n_layers": 1}, "L2": {"n_layers": 2}, "L4": {"n_layers": 4},
             "loop_L1_K2": {"n_loops": 2, "loop_variant": "L1"}, "loop_L1_K6": {"n_loops": 6, "loop_variant": "L1"}}
    rows = {}
    for name, mc in archs.items():
        torch.cuda.reset_peak_memory_stats()
        r = train_job({**base, "model": {"d_model": 64, "n_heads": 2, **mc}}, None, DEV, verbose=False)
        rows[name] = {"ensemble_steps_per_s": r["steps_per_s"], "member_steps_per_s": r["member_steps_per_s"],
                      "tokens_per_s": r["member_steps_per_s"] * BENCH["batch_size"] * BENCH["T"], "n_params": r["n_params"],
                      "flops_per_token": r["flops_per_token"], "peak_vram_mb": torch.cuda.max_memory_allocated() / 2 ** 20}
        print(f"  {name}: {r['steps_per_s']:.1f} ensemble-steps/s x 15 members = {r['member_steps_per_s']:.0f} member-steps/s "
              f"({rows[name]['tokens_per_s'] / 1e6:.1f}M tok/s), peak VRAM {rows[name]['peak_vram_mb']:.0f} MB", flush=True)
    cpu = dict(base); cpu["train"] = {**base["train"], "steps": 12}
    rc = train_job({**cpu, "model": {"d_model": 64, "n_heads": 2, "n_layers": 2}}, None, "cpu", verbose=False)
    speedup = rows["L2"]["member_steps_per_s"] / rc["member_steps_per_s"]
    ok = bool(speedup > 5 and rows["L2"]["member_steps_per_s"] > 300)
    print(f"  [{'PASS' if ok else 'FAIL'}] GPU/CPU speed-up on the 2-layer ensemble: {speedup:.1f}x "
          f"(CPU {rc['member_steps_per_s']:.0f} member-steps/s)", flush=True)
    out["benchmark"] = {"gpu": rows, "cpu_L2_member_steps_per_s": rc["member_steps_per_s"], "gpu_cpu_speedup_L2": speedup,
                        "criterion": "speed-up > 5x and > 300 member-steps/s on the 2-layer ensemble", "pass": ok}


def main():
    t0 = time.time()
    out = {"checks": [], "regime_A": {}, "regime_B": {}, "provenance": provenance(), "n_sequences_per_check": N_SEQ, "n_sequences_early_position_checks": N_EARLY,
           "sample_size_rule": "sample sizes are fixed before sampling so that the 1e-3 tolerance is >= 5 standard errors"}
    print("Regime 0 / fixed first-order kernels", flush=True)
    verify_fixed_kernel(out, "binary p=0.5 q=0.8", [[0.5, 0.5], [0.8, 0.2]])
    verify_fixed_kernel(out, "binary p=0.2 q=0.3", [[0.8, 0.2], [0.3, 0.7]])
    rng = np.random.default_rng(5)
    for a in (1.0, 0.2):
        verify_fixed_kernel(out, f"fixed Dirichlet({a}) kernel V=3", mk.dirichlet_kernels(rng, 1, 3, a)[0])
    print("Regime B / in-context chains", flush=True)
    for T in (128, 256):
        for a in (1.0, 0.2):
            verify_icl(out, 3, T, a)
    for a in (1.0, 0.2):
        verify_icl_early(out, 3, a)
    print("Regime A / sparse-lag chains", flush=True)
    verify_sparse(out, 16, (1, 5))
    verify_sparse(out, 32, (1, 4))
    verify_sparse(out, 16, (2, 5))     # the head-budget diagnostic (configs/A_heads.yaml)
    print("GPU micro-benchmark", flush=True)
    benchmark(out)
    stat_ok = all(t["pass"] for b in out["regime_B"].values() for t in b["bayes_vs_baselines"].values())
    out["summary"] = {"n_checks": len(out["checks"]), "n_failed": sum(not c["pass"] for c in out["checks"]),
                      "max_discrepancy": max(c["abs_discrepancy"] for c in out["checks"]),
                      "criterion_1_frequencies_and_formulas": all(c["pass"] for c in out["checks"]),
                      "criterion_2_bayes_beats_baselines": stat_ok, "criterion_3_throughput": out["benchmark"]["pass"],
                      "seconds": time.time() - t0}
    out["summary"]["PASS"] = bool(out["summary"]["criterion_1_frequencies_and_formulas"] and stat_ok and out["benchmark"]["pass"])
    (ROOT / "results" / "m0").mkdir(parents=True, exist_ok=True)
    (ROOT / "results" / "m0" / "verification.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out["summary"], indent=1))


if __name__ == "__main__":
    main()
