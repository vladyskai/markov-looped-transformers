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


# --------------------------------------------------------------------------- data access helpers
_cache = {}


def table(name):
    if name not in _cache:
        _cache[name] = pd.read_parquet(RES / "summary" / f"{name}.parquet")
    return _cache[name]


def best_row(sweep, job):
    b = table("best")
    return b[(b.sweep == sweep) & (b.job == job)].iloc[0]


def curve(sweep, job, key, lr=None):
    """Learning curves of one job at its selected learning rate: (steps, [seeds, steps] values)."""
    lr = best_row(sweep, job).lr if lr is None else lr
    c = pd.read_parquet(RES / sweep / job / "curves.parquet")
    c = c[np.isclose(c.lr, lr)].pivot(index="step", columns="seed", values=key)
    return c.index.to_numpy(), c.to_numpy().T


def oracle_value(sweep, job, oracle, which="curve", split="test", mask="all", col="excess_kl"):
    o = table("oracles")
    return float(o[(o.sweep == sweep) & (o.job == job) & (o.set == which) & (o.split == split) & (o.oracle == oracle)
                   & (o["mask"] == mask)][col].iloc[0])


def seed_band(ax, x, Y, style, label=None, lw=1.2, alpha=0.2):
    """Median over seeds with a min-max band (every seed lies inside the band)."""
    ax.fill_between(x, Y.min(0), Y.max(0), color=style["color"], alpha=alpha, lw=0)
    ax.plot(x, np.median(Y, 0), color=style["color"], ls=style["ls"], lw=lw, label=label)


def hline(ax, y, style, label=None):
    ax.axhline(y, color=style["color"], ls=style["ls"], lw=0.8, label=label, zorder=1)


PE_NAME = {"rope": "RoPE", "learned": "learned absolute PE", "none": "no PE"}


# --------------------------------------------------------------------------- Figure 2 (dynamics)
def dynamics_panel(ax, sweep, jobs, key, oracles, skip0=True):
    for job, fam, label in jobs:
        x, Y = curve(sweep, job, key)
        if skip0:
            x, Y = x[1:], Y[:, 1:]
        seed_band(ax, x, Y, FAMILY[fam], label)
    for name in oracles:
        hline(ax, oracle_value(sweep, jobs[0][0], name), ORACLE[name], ORACLE[name]["label"])
    ax.set_xscale("log"); ax.set_yscale("log")


def fig2():
    """Training dynamics in Regime B (T = 128, alpha = 1): excess KL to the Bayes predictor."""
    fig, axes = plt.subplots(1, 3, figsize=(W2, 2.25), sharey=True)
    for ax, pe, tag in zip(axes, ("rope", "learned", "none"), "abc"):
        jobs = [(f"L1__{pe}", "L1", "1-layer"), (f"L2__{pe}", "unrolled", "Unrolled, $L=2$"),
                (f"loopL1_K2__{pe}", "loopL1", "Looped L1, $K=2$")]
        dynamics_panel(ax, "B_main", jobs, "test/kl_bayes/all", ("ic_unigram", "unigram"))
        ax.set_title(f"({tag}) {PE_NAME[pe]}", loc="left")
        ax.set_xlabel("training step")
    axes[0].set_ylabel(r"excess KL to Bayes (nats/token)")
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="outside lower center", ncol=5, columnspacing=1.2, handlelength=2.2)
    save(fig, "fig2_dynamics")


# --------------------------------------------------------------------------- Figure 3 (efficiency)
def fig3():
    """Excess KL against parameter count (top) and forward FLOPs per token (bottom), Regime B."""
    from matplotlib.ticker import FuncFormatter
    tab = table("table_main")
    tab = tab[tab.sweep == "B_main"].copy()
    tab["family"] = tab.arch.map(family_of)
    offs = {"L1": 0.0, "unrolled": 0.0, "loopL1": -1.0, "loopL2": 0.0, "loopL3": 1.0}  # looped variants share x: spread
    fig, axes = plt.subplots(2, 3, figsize=(W2, 3.9), sharey="col")
    for j, pe in enumerate(("rope", "learned", "none")):
        g = tab[tab.group == pe]
        for i, xcol in enumerate(("n_params", "flops_per_token")):
            ax = axes[i, j]
            unit = g[xcol].min()
            for fam in ("unrolled", "loopL1", "loopL2", "loopL3", "L1"):
                d = g[g.family == fam].sort_values("depth")
                if fam == "unrolled":  # draw the unrolled curve through the 1-layer model
                    d = pd.concat([g[g.family == "L1"], d]).sort_values("depth")
                st = FAMILY[fam]
                x = d[xcol].to_numpy() + offs[fam] * unit * (0.09 if xcol == "n_params" else 0.07)
                ax.errorbar(x, d.kl_mean, yerr=d.kl_std, color=st["color"], marker=st["marker"],
                            ls=st["ls"] if len(d) > 1 and xcol != "n_params" or fam == "unrolled" else "none",
                            lw=0.9, capsize=1.5, elinewidth=0.7, label=st["label"], zorder=3 if fam == "L1" else 2)
            ax.set_yscale("log")
            if xcol == "n_params":
                ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v / 1e3:.0f}k"))
                ax.set_xlabel("parameters")
                dl = g[g.family == "loopL3"].sort_values("depth")
                x0 = dl.n_params.max() + 0.09 * unit
                if dl.kl_mean.max() / dl.kl_mean.min() > 2.0:  # loop counts are visibly separated: label each
                    for _, r in dl.iterrows():
                        ax.annotate(f"$K{{=}}{int(r.depth)}$", (x0, r.kl_mean), xytext=(5, 0), textcoords="offset points",
                                    fontsize=6, va="center", color=OI["grey"])
                else:
                    ks = ",".join(str(int(k)) for k in dl.depth)
                    ax.text(0.97, 0.93, rf"looped points: $K\in\{{{ks}\}}$", transform=ax.transAxes, ha="right", va="top",
                            fontsize=6, color=OI["grey"])
            else:
                ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v / 1e6:.1f}M"))
                ax.set_xlabel("forward FLOPs / token")
            if i == 0:
                ax.set_title(f"({'abc'[j]}) {PE_NAME[pe]}", loc="left")
            if j == 0:
                ax.set_ylabel("excess KL to Bayes (nats/token)")
    h, l = axes[0, 0].get_legend_handles_labels()
    order = [l.index(FAMILY[f]["label"]) for f in ("L1", "unrolled", "loopL1", "loopL2", "loopL3")]
    fig.legend([h[k] for k in order], [l[k] for k in order], loc="outside lower center", ncol=5, columnspacing=1.2)
    save(fig, "fig3_efficiency")


FIGS = {"fig1": fig1, "fig2": fig2, "fig3": fig3}


def main():
    setup()
    for name in (sys.argv[1:] or list(FIGS)):
        FIGS[name]()


if __name__ == "__main__":
    main()
