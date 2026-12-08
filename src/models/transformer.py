"""Causal transformers: 1-layer, unrolled L-layer, and weight-tied looped (variants L1/L2/L3).

A model applies a *group* of ``n_layers`` distinct blocks ``n_loops`` times. Unrolled models have
n_loops = 1; looped models have n_layers = 1 and n_loops = K. A "site" is one block application,
indexed s = k * n_layers + l (iteration k, layer l); sites are the unit of attention recording
and causal ablation.

Loop variants (h0 = embedded input, K iterations):
  L1  pure weight tying       h_k = Block(h_{k-1}),                 h_0 = h0
  L2  input injection         y_k = Block(y_{k-1} + h0),            y_0 = 0   (Yang et al., 2024)
  L3  step conditioning       h_k = Block(h_{k-1} + e_k),           h_0 = h0, e_k learned
"""
from __future__ import annotations

import math
from dataclasses import asdict, dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class ModelConfig:
    vocab_size: int
    d_model: int = 64
    n_heads: int = 2
    n_layers: int = 1
    n_loops: int = 1
    loop_variant: str = "none"      # none | L1 | L2 | L3
    pos_enc: str = "rope"           # rope | learned | none
    max_len: int = 128
    mlp_ratio: int = 4
    tie_embeddings: bool = False
    norm: str = "pre"               # pre | post | none (no LayerNorm anywhere)
    bias: bool = True               # False: no biases in LayerNorm / attention / MLP (output head keeps its bias)
    act: str = "gelu"               # gelu | relu
    max_loops: int = 0              # number of L3 step embeddings (defaults to n_loops)

    def __post_init__(self):
        assert self.loop_variant in ("none", "L1", "L2", "L3")
        assert self.pos_enc in ("rope", "learned", "none")
        assert self.d_model % self.n_heads == 0
        assert self.norm in ("pre", "post", "none") and self.act in ("gelu", "relu")
        if self.loop_variant == "none":
            assert self.n_loops == 1, "unrolled models use n_loops = 1"
        if self.max_loops == 0:
            self.max_loops = self.n_loops

    @property
    def n_sites(self) -> int:
        return self.n_layers * self.n_loops

    def to_dict(self):
        return asdict(self)


def rope_tables(T: int, dh: int, device, dtype):
    inv = 1.0 / (10000 ** (torch.arange(0, dh, 2, device=device, dtype=torch.float64) / dh))
    ang = torch.arange(T, device=device, dtype=torch.float64)[:, None] * inv[None, :]
    return ang.cos().to(dtype), ang.sin().to(dtype)


def apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """Rotate consecutive coordinate pairs of x [..., T, dh] by position-dependent angles."""
    x1, x2 = x[..., 0::2], x[..., 1::2]
    return torch.stack([x1 * cos - x2 * sin, x1 * sin + x2 * cos], dim=-1).flatten(-2)


def make_norm(cfg: ModelConfig) -> nn.Module:
    return nn.Identity() if cfg.norm == "none" else nn.LayerNorm(cfg.d_model, bias=cfg.bias)


class Block(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        d = cfg.d_model
        self.cfg = cfg
        self.ln1, self.ln2 = make_norm(cfg), make_norm(cfg)
        self.qkv = nn.Linear(d, 3 * d, bias=cfg.bias)
        self.proj = nn.Linear(d, d, bias=cfg.bias)
        self.fc = nn.Linear(d, cfg.mlp_ratio * d, bias=cfg.bias)
        self.fc_out = nn.Linear(cfg.mlp_ratio * d, d, bias=cfg.bias)

    def attn(self, x, site, tap, ablate):
        B, T, d = x.shape
        H = self.cfg.n_heads
        q, k, v = self.qkv(x).view(B, T, 3, H, d // H).permute(2, 0, 3, 1, 4)  # each [B,H,T,dh]
        if self.cfg.pos_enc == "rope":
            cos, sin = rope_tables(T, d // H, x.device, x.dtype)
            q, k = apply_rope(q, cos, sin), apply_rope(k, cos, sin)
        att = (q @ k.transpose(-2, -1)) / math.sqrt(d // H)
        causal = torch.ones(T, T, dtype=torch.bool, device=x.device).tril()
        att = att.masked_fill(~causal, float("-inf")).softmax(-1)
        if ablate:
            for h in range(H):
                if ablate.get((site, h)) == "uniform":  # knock out the pattern, keep the OV circuit
                    att = att.clone()
                    att[:, h] = causal / causal.sum(-1, keepdim=True)
        if tap is not None:
            tap.setdefault("attn", {})[site] = att.detach()
        z = att @ v  # per-head outputs [B,H,T,dh]
        if ablate:
            for h in range(H):
                mode = ablate.get((site, h))
                if mode == "zero":
                    z = z.clone()
                    z[:, h] = 0.0
                elif mode == "mean":  # mean over batch and positions
                    z = z.clone()
                    z[:, h] = z[:, h].mean(dim=(0, 1), keepdim=True)
        return self.proj(z.transpose(1, 2).reshape(B, T, d))

    def mlp(self, x):
        h = self.fc(x)
        return self.fc_out(F.gelu(h) if self.cfg.act == "gelu" else F.relu(h))

    def forward(self, x, site=0, tap=None, ablate=None):
        zero_mlp = bool(ablate) and ablate.get((site, "mlp")) == "zero"
        if self.cfg.norm in ("pre", "none"):  # with norm == "none" ln1/ln2 are identities
            x = x + self.attn(self.ln1(x), site, tap, ablate)
            if not zero_mlp:
                x = x + self.mlp(self.ln2(x))
        else:
            x = self.ln1(x + self.attn(x, site, tap, ablate))
            x = self.ln2(x + (0.0 if zero_mlp else self.mlp(x)))
        return x


class Transformer(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.cfg = cfg
        d = cfg.d_model
        self.tok_emb = nn.Embedding(cfg.vocab_size, d)
        if cfg.pos_enc == "learned":
            self.pos_emb = nn.Embedding(cfg.max_len, d)
        if cfg.loop_variant == "L3":
            self.step_emb = nn.Parameter(torch.zeros(cfg.max_loops, d))
        self.blocks = nn.ModuleList([Block(cfg) for _ in range(cfg.n_layers)])
        self.ln_f = make_norm(cfg)
        if cfg.tie_embeddings:
            self.unembed_bias = nn.Parameter(torch.zeros(cfg.vocab_size))
        else:
            self.unembed = nn.Linear(d, cfg.vocab_size)
        self.reset_parameters()

    def reset_parameters(self):
        """GPT-2 initialisation; residual output projections are scaled by the *effective* depth
        n_layers * n_loops so a K-looped block and a K-layer stack start from the same law."""
        for name, p in self.named_parameters():
            if p.ndim >= 2:
                std = 0.02
                if name.endswith("proj.weight") or name.endswith("fc_out.weight"):
                    std = 0.02 / math.sqrt(2 * self.cfg.n_sites)
                nn.init.normal_(p, mean=0.0, std=std)
            elif "ln" in name and name.endswith("weight"):
                nn.init.ones_(p)
            else:
                nn.init.zeros_(p)
        if self.cfg.loop_variant == "L3":
            nn.init.normal_(self.step_emb, std=0.02)

    def embed(self, idx):
        h = self.tok_emb(idx)
        if self.cfg.pos_enc == "learned":
            T = idx.shape[-1]
            assert T <= self.cfg.max_len, "learned absolute positions cannot extrapolate in length"
            h = h + self.pos_emb.weight[:T]
        return h

    def forward(self, idx, n_loops=None, tap=None, ablate=None, skip_sites=()):
        """idx [B,T] -> logits [B,T,V].

        n_loops    override the number of loop iterations at test time (looped models only)
        tap        dict filled with attention patterns {"attn": {site: [B,H,T,T]}} and the
                   residual stream after each site {"resid": {site: [B,T,d]}}
        ablate     {(site, head): "zero" | "mean" | "uniform", (site, "mlp"): "zero"}
        skip_sites block applications replaced by the identity
        """
        cfg = self.cfg
        K = cfg.n_loops if n_loops is None else n_loops
        h0 = self.embed(idx)
        h = torch.zeros_like(h0) if cfg.loop_variant == "L2" else h0
        for k in range(K):
            if cfg.loop_variant == "L2":
                h = h + h0
            elif cfg.loop_variant == "L3":
                h = h + self.step_emb[min(k, cfg.max_loops - 1)]
            for l, block in enumerate(self.blocks):
                site = k * cfg.n_layers + l
                if site in skip_sites:
                    continue
                h = block(h, site, tap, ablate)
                if tap is not None:
                    tap.setdefault("resid", {})[site] = h.detach()
        h = self.ln_f(h)
        if cfg.tie_embeddings:
            return F.linear(h, self.tok_emb.weight, self.unembed_bias)
        return self.unembed(h)


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())


def flops_per_token(cfg: ModelConfig, T: int, n_loops: int | None = None) -> int:
    """Analytic forward FLOPs per predicted token at context length T (1 multiply-add = 2 FLOPs).

    Per block application: QKV + output projections 4 d^2, MLP 2 * r * d^2, attention scores and
    value mixing 2 * T * d (each query scores T keys of total width d and mixes T values).
    Normalisation, biases, activations and positional rotations are O(d) and omitted.
    """
    d, r = cfg.d_model, cfg.mlp_ratio
    K = cfg.n_loops if n_loops is None else n_loops
    per_site = 4 * d * d + 2 * r * d * d + 2 * T * d
    macs = cfg.n_layers * K * per_site + d * cfg.vocab_size
    return 2 * macs
