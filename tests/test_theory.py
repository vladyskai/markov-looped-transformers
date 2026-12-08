"""Numerical checks of the statements of the paper's theory section on the real model code."""
import pytest
import torch

from src.models.transformer import ModelConfig
from src.train import build_model


def randomise(model, seed):
    """Replace the initialisation by generic random weights (the zero-mean 0.02 init makes all effects tiny)."""
    g = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for p in model.parameters():
            p.copy_(torch.randn(p.shape, generator=g) * 0.5)
    return model.double()


@pytest.mark.parametrize("norm", ["pre", "post", "none"])
@pytest.mark.parametrize("heads", [1, 4])
def test_one_layer_nope_output_depends_only_on_current_token_and_frequencies(norm, heads):
    """Proposition 2: for a 1-layer transformer without positional encodings the output at position t is a
    function of (x_t, n_t / (t + 1)): invariant to permutations of the prefix and to repeating the histogram."""
    V, t = 4, 11
    cfg = ModelConfig(vocab_size=V, d_model=32, n_heads=heads, n_layers=1, pos_enc="none", max_len=64, norm=norm)
    m = randomise(build_model(cfg, 0), 1)
    g = torch.Generator().manual_seed(2)
    x = torch.randint(0, V, (1, t + 1), generator=g)
    perm = torch.cat([torch.randperm(t, generator=g), torch.tensor([t])])
    out = m(x)[0, -1]
    assert torch.allclose(m(x[:, perm])[0, -1], out, atol=1e-10), "prefix order leaked into a 1-layer NoPE model"
    # same frequencies, different length: repeat the sequence three times (the last token is unchanged)
    assert torch.allclose(m(x.repeat(1, 3))[0, -1], out, atol=1e-10), "output depends on counts, not only on frequencies"
    # a sequence with the same last token but a different histogram does change the output
    y = x.clone(); y[0, 0] = (y[0, 0] + 1) % V
    assert not torch.allclose(m(y)[0, -1], out, atol=1e-6)


@pytest.mark.parametrize("kind", ["two_layers", "looped", "rope", "learned"])
def test_invariance_is_broken_by_depth_looping_or_positions(kind):
    """The invariance of Proposition 2 is specific to one layer without positions."""
    V, t = 4, 11
    kw = {"two_layers": dict(n_layers=2, pos_enc="none"), "looped": dict(n_loops=2, loop_variant="L1", pos_enc="none"),
          "rope": dict(pos_enc="rope"), "learned": dict(pos_enc="learned")}[kind]
    m = randomise(build_model(ModelConfig(vocab_size=V, d_model=32, n_heads=2, max_len=64, **kw), 0), 1)
    g = torch.Generator().manual_seed(2)
    x = torch.randint(0, V, (1, t + 1), generator=g)
    perm = torch.cat([torch.randperm(t, generator=g), torch.tensor([t])])
    assert not torch.allclose(m(x[:, perm])[0, -1], m(x)[0, -1], atol=1e-6)
