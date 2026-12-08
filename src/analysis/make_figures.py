"""Publication figures. Every plotted number is read from results/ (no constants typed here).

    python -m src.analysis.make_figures [fig1 fig2 ...]
"""
from __future__ import annotations

import json
import sys

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

from ..train import ROOT
from .figstyle import FAMILY, OI, ORACLE, family_of, setup

RES, FIG = ROOT / "results", ROOT / "figures"
W2 = 6.75  # two-column text width (inches)


def save(fig, name):
    FIG.mkdir(exist_ok=True)
    fig.savefig(FIG / f"{name}.pdf")
    plt.close(fig)
    print(f"wrote figures/{name}.pdf")


# --------------------------------------------------------------------------- Figure 1 (schematic)
def box(ax, x, y, w, h, text, fc, ec="black", fs=7, lw=0.7, **kw):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.0,rounding_size=0.06", fc=fc, ec=ec, lw=lw, **kw))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs)


def arrow(ax, p, q, rad=0.0, color="black", lw=0.7, style="-|>"):
    ax.add_patch(FancyArrowPatch(p, q, arrowstyle=style, mutation_scale=6, lw=lw, color=color,
                                 connectionstyle=f"arc3,rad={rad}", shrinkA=0, shrinkB=0))


def fig1():
    """Architectures compared: 1-layer, unrolled K-layer, looped (one block, K iterations)."""
    fig, axes = plt.subplots(1, 4, figsize=(W2, 2.55), gridspec_kw={"width_ratios": [1.25, 0.8, 0.8, 1.25]})
    for ax in axes:
        ax.set_xlim(0, 4); ax.set_ylim(0, 6.4); ax.axis("off"); ax.grid(False)
    tint = lambda c: c + "55"
    # (a) the task
    ax = axes[0]
    ax.set_title("(a) In-context Markov chain", loc="left")
    toks = ["2", "0", "1", "0", "2", "0"]
    for i, t in enumerate(toks):
        hl = i in (1, 3, 5)
        box(ax, 0.1 + i * 0.63, 4.9, 0.5, 0.6, t, tint(OI["yellow"]) if hl else "white")
    box(ax, 0.1 + 6 * 0.63 - 0.04, 4.9, 0.14, 0.6, "", "white", ec="white")
    ax.text(3.93, 5.2, "?", ha="center", va="center", fontsize=8, color=OI["vermillion"], fontweight="bold")
    ax.text(2.0, 5.95, r"$P\sim\mathrm{Dir}(\alpha)^{V}$ per sequence,  $x_{t+1}\sim P(x_t,\cdot)$", ha="center", fontsize=6.5)
    arrow(ax, (0.98 + 0.25, 4.85), (1.61 + 0.1, 4.85), rad=0.9, color=OI["blue"])
    arrow(ax, (2.24 + 0.25, 4.85), (2.87 + 0.1, 4.85), rad=0.9, color=OI["blue"])
    ax.text(2.0, 3.72, "Bayes-optimal predictor", ha="center", fontsize=6.5)
    ax.text(2.0, 3.0, r"$\frac{N_t(x_t,\,b)+\alpha}{N_t(x_t)+V\alpha}$", ha="center", fontsize=10)
    ax.text(2.0, 1.7, "needs counts of pairs\n" r"$(x_{j-1}=x_t,\;x_j=b)$:" "\na two-hop lookup", ha="center", va="center", fontsize=6.5)
    ax.text(2.0, 0.45, "(prev-token head $\\to$ induction head)", ha="center", fontsize=6, color=OI["blue"])

    def column(ax, title, blocks, colors, note):
        ax.set_title(title, loc="left")
        box(ax, 0.9, 0.25, 2.2, 0.55, "embed", "white")
        y = 1.15
        for name, c in zip(blocks, colors):
            arrow(ax, (2.0, y - 0.35), (2.0, y))
            box(ax, 0.9, y, 2.2, 0.72, name, tint(c))
            y += 1.07
        arrow(ax, (2.0, y - 0.35), (2.0, y))
        box(ax, 0.9, y, 2.2, 0.55, "unembed", "white")
        ax.text(2.0, 6.1, note, ha="center", va="center", fontsize=6.5)
        return y

    column(axes[1], "(b) 1-layer", ["Block $\\theta$"], [OI["vermillion"]], "$|\\theta|$ params\n1 block of compute")
    column(axes[2], "(c) Unrolled", ["Block $\\theta_1$", "Block $\\theta_2$", "Block $\\theta_3$"],
           [OI["blue"], OI["sky"], OI["purple"]], "$K|\\theta|$ params\n$K$ blocks of compute")
    # (d) looped
    ax = axes[3]
    ax.set_title("(d) Looped (weight-tied)", loc="left")
    box(ax, 0.3, 0.25, 2.2, 0.55, "embed  $h_0$", "white")
    arrow(ax, (1.4, 0.8), (1.4, 1.5))
    box(ax, 0.3, 1.5, 2.2, 0.8, r"Block $\theta$", tint(OI["green"]))
    arrow(ax, (1.4, 2.3), (1.4, 3.0))
    box(ax, 0.3, 3.0, 2.2, 0.55, "unembed", "white")
    arrow(ax, (2.5, 2.18), (2.5, 1.62), rad=-2.2, color=OI["green"], lw=1.0)
    ax.text(3.5, 1.9, r"$\times K$", ha="center", va="center", fontsize=8, color=OI["green"])
    ax.text(2.0, 6.1, "$|\\theta|$ params\n$K$ blocks of compute", ha="center", va="center", fontsize=6.5)
    ax.text(0.3, 4.55, "L1:  $h_k=B_\\theta(h_{k-1})$\nL2:  $y_k=B_\\theta(y_{k-1}+h_0)$\nL3:  $h_k=B_\\theta(h_{k-1}+e_k)$",
            fontsize=6.5, va="center", linespacing=1.5)
    save(fig, "fig1_architectures")


FIGS = {"fig1": fig1}


def main():
    setup()
    for name in (sys.argv[1:] or list(FIGS)):
        FIGS[name]()


if __name__ == "__main__":
    main()
