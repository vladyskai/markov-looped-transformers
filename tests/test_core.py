"""Fast unit tests (CPU unless noted). Heavy Monte-Carlo verification lives in src/analysis/verify_m0.py."""
import math

import numpy as np
import pytest
import torch
import torch.nn.functional as F

from src.data import markov as mk
from src.data import oracles as orc
from src.models.transformer import ModelConfig, Transformer, count_parameters, flops_per_token
from src.train import Ensemble, EnsembleAdamW, build_model, evaluate

DEV = "cuda" if torch.cuda.is_available() else "cpu"


def test_scan_sampler_equals_sequential():
    rng = np.random.default_rng(0)
    for V, alpha in [(2, 1.0), (3, 0.2), (7, 1.0)]:
        P = torch.from_numpy(mk.dirichlet_kernels(rng, 257, V, alpha))
        x0 = torch.from_numpy(rng.integers(0, V, 257))
        u = torch.from_numpy(rng.random((257, 131)))
        assert torch.equal(mk.sample_first_order(P, x0, u), mk.sample_first_order_sequential(P, x0, u))


def test_stationary_distribution():
    P = torch.from_numpy(mk.dirichlet_kernels(np.random.default_rng(1), 50, 5, 0.5))
    pi = mk.stationary_distribution(P)
    assert torch.allclose(torch.einsum("na,nab->nb", pi, P), pi, atol=1e-12)
    assert torch.allclose(pi.sum(-1), torch.ones(50, dtype=torch.float64), atol=1e-12)
    b = mk.FixedFirstOrderTask.binary(0.5, 0.8, 16)
    assert torch.allclose(b.pi, torch.tensor([0.8, 0.5], dtype=torch.float64) / 1.3)


def test_transition_counts_bruteforce():
    V, rng = 4, np.random.default_rng(2)
    x = torch.from_numpy(rng.integers(0, V, (6, 40)))
    C = orc.transition_counts(x, V)
    for n in range(6):
        for i in range(39):
            ref = [sum(1 for j in range(i) if x[n, j] == x[n, i] and x[n, j + 1] == b) for b in range(V)]
            assert C[n, i].tolist() == ref


def test_oracles_are_finite_distributions_in_edge_cases():
    V = 3
    x = torch.tensor([[0] * 33, [0, 1, 2] * 11, [2] + [1] * 32])  # constant / periodic: many zero counts
    for p in (orc.bayes_bigram(x, V, 0.2), orc.bayes_bigram(x, V, 1.0), orc.plugin_bigram(x, V),
              orc.incontext_unigram(x, V), orc.global_unigram(x, V)):
        assert torch.isfinite(p).all() and (p > 0).all()
        assert torch.allclose(p.sum(-1), torch.ones_like(p.sum(-1)), atol=1e-12)
    assert torch.allclose(orc.bayes_bigram(x, V, 1.0)[:, 0], torch.full((3, V), 1 / V, dtype=torch.float64))
    one_hot = torch.tensor([[1.0, 0.0, 0.0]], dtype=torch.float64)
    assert orc.entropy(one_hot).item() == 0.0 and math.isfinite(orc.kl(one_hot, torch.log(torch.full((1, 3), 1 / 3))).item())


def test_sparse_lag_contexts_and_kernel():
    t = mk.SparseLagTask(V=4, T=32, lags=(1, 3), n_train=64)
    x = t.generate(np.random.default_rng(3), 5)
    ids, p = t.context_ids(x), t.true_probs(x)
    for i in range(t.m - 1, 32):
        tgt = i + 1
        assert ids[0, tgt].item() == int(x[0, tgt - 3]) * 16 + int(x[0, tgt - 2]) * 4 + int(x[0, tgt - 1])
        assert torch.equal(p[0, i], t.K[x[0, tgt - 1], x[0, tgt - 3]])
    es = orc.sparse_lag_eval(t, t.train_x[:8])
    assert not es.masks["unseen"].any() and es.masks["seen"].sum() == 8 * (32 - t.m + 1)


@pytest.mark.parametrize("variant,L,K", [("none", 1, 1), ("none", 3, 1), ("L1", 1, 3), ("L2", 1, 3), ("L3", 1, 3)])
@pytest.mark.parametrize("pe", ["rope", "learned", "none"])
def test_model_shapes_causality_and_loops(variant, L, K, pe):
    cfg = ModelConfig(vocab_size=5, d_model=32, n_heads=2, n_layers=L, n_loops=K, loop_variant=variant, pos_enc=pe, max_len=24)
    m = build_model(cfg, 0)
    x = torch.randint(0, 5, (3, 24))
    y = m(x)
    assert y.shape == (3, 24, 5)
    x2 = x.clone(); x2[:, 12:] = (x2[:, 12:] + 1) % 5
    assert torch.allclose(m(x2)[:, :12], y[:, :12], atol=1e-6), "future tokens leaked"
    tap = {}
    m(x, tap=tap)
    assert sorted(tap["attn"]) == list(range(L * K)) and tap["attn"][0].shape == (3, 2, 24, 24)
    assert torch.allclose(tap["attn"][L * K - 1].sum(-1), torch.ones(3, 2, 24), atol=1e-5)


def test_weight_tying_parameter_matching():
    base = dict(vocab_size=3, d_model=64, n_heads=2, max_len=128)
    n1 = count_parameters(Transformer(ModelConfig(**base)))
    for K in (2, 4, 6):
        assert count_parameters(Transformer(ModelConfig(**base, n_loops=K, loop_variant="L1"))) == n1
        assert count_parameters(Transformer(ModelConfig(**base, n_loops=K, loop_variant="L2"))) == n1
        assert count_parameters(Transformer(ModelConfig(**base, n_loops=K, loop_variant="L3"))) == n1 + K * 64
        assert flops_per_token(ModelConfig(**base, n_loops=K, loop_variant="L1"), 128) == \
               flops_per_token(ModelConfig(**base, n_layers=K), 128)


def test_ablation_hooks():
    cfg = ModelConfig(vocab_size=3, d_model=32, n_heads=2, n_loops=2, loop_variant="L1", max_len=16)
    m = build_model(cfg, 1)
    x = torch.randint(0, 3, (4, 16))
    y = m(x)
    assert not torch.allclose(m(x, ablate={(1, 0): "zero"}), y)
    assert not torch.allclose(m(x, skip_sites=(1,)), y)
    assert torch.allclose(m(x, skip_sites=(1,)), m(x, n_loops=1), atol=1e-6)
    tap = {}
    m(x, ablate={(0, 1): "uniform"}, tap=tap)
    assert torch.allclose(tap["attn"][0][0, 1, 7, :8], torch.full((8,), 1 / 8), atol=1e-6)


def test_ensemble_member_equals_standalone_training():
    """A member of a vmapped ensemble follows the same trajectory as torch.optim.AdamW on one model."""
    torch.manual_seed(0)
    cfg = ModelConfig(vocab_size=3, d_model=32, n_heads=2, n_loops=2, loop_variant="L3", max_len=32)
    seeds, lrs, wd = [3, 4, 5], [1e-3, 3e-4, 1e-3], 0.1
    ens = Ensemble(cfg, seeds, "cpu")
    opt = EnsembleAdamW(ens, torch.tensor(lrs), weight_decay=wd)
    solo = build_model(cfg, seeds[1])
    decay = [p for p in solo.parameters() if p.ndim >= 2]
    no_decay = [p for p in solo.parameters() if p.ndim < 2]
    sopt = torch.optim.AdamW([{"params": decay, "weight_decay": wd}, {"params": no_decay, "weight_decay": 0.0}], lr=lrs[1])
    g = torch.Generator().manual_seed(0)
    for _ in range(25):
        x = torch.randint(0, 3, (3, 8, 33), generator=g)
        logits = ens.forward(x[:, :, :-1])
        F.cross_entropy(logits.reshape(-1, 3), x[:, :, 1:].reshape(-1), reduction="none").view(3, -1).mean(1).sum().backward()
        opt.step(1.0, 1.0)
        sopt.zero_grad()
        F.cross_entropy(solo(x[1, :, :-1]).reshape(-1, 3), x[1, :, 1:].reshape(-1)).backward()
        torch.nn.utils.clip_grad_norm_(solo.parameters(), 1.0)
        sopt.step()
    a = torch.cat([p.detach().flatten() for p in solo.parameters()])
    assert torch.allclose(ens.flat[1].detach(), a, atol=2e-5), (ens.flat[1].detach() - a).abs().max()
    sd = ens.member(1).state_dict()
    assert all(torch.allclose(sd[k], v, atol=2e-5) for k, v in solo.state_dict().items())


def test_evaluate_matches_direct_computation():
    task = mk.ICLMarkovTask(V=3, T=24, alpha=1.0)
    es = orc.make_eval_set(task, 40, 0, "cpu")
    cfg = ModelConfig(vocab_size=3, d_model=32, n_heads=2, max_len=24)
    ens = Ensemble(cfg, [0, 1], "cpu")
    out = evaluate(ens, es, chunk=16)
    logq = F.log_softmax(ens.member(1)(es.x[:, :-1]).double(), -1)
    ce = -torch.gather(logq, -1, es.x[:, 1:, None]).mean()
    assert abs(out["ce/all"][1].item() - ce.item()) < 1e-6
    assert abs(out["kl_bayes/all"][1].item() - orc.kl(es.refs["bayes"], logq).mean().item()) < 1e-6
