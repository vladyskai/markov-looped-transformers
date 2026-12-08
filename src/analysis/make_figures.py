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
W2 = 5.5  # text width of the paper (inches)


def save(fig, name):
    FIG.mkdir(exist_ok=True)
    fig.savefig(FIG / f"{name}.pdf", metadata={"CreationDate": None})  # no timestamp: byte-reproducible output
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


# --------------------------------------------------------------------------- Figure 4 (mechanism)
def attention_map(ax, sweep, job, seed, site, head, n=24):
    z = np.load(RES / "mech" / f"{sweep}__{job}.npz")
    A = z[f"seed{seed}_site{site}"][head, :n, :n]
    toks = z["tokens"][:n]
    # pcolormesh keeps the figure fully vector (no embedded bitmap)
    ax.pcolormesh(np.arange(n + 1) - 0.5, np.arange(n + 1) - 0.5, np.ma.masked_where(np.triu(np.ones_like(A), 1) > 0, A),
                  cmap="Blues", vmin=0, vmax=1, edgecolors="face", linewidth=0.1)
    ax.set_xlim(-0.5, n - 0.5); ax.set_ylim(n - 0.5, -0.5); ax.set_aspect("equal")
    ax.set_xticks(range(n)); ax.set_yticks([])
    ax.set_xticklabels(toks, fontsize=4)
    ax.tick_params(length=0, pad=1)
    ax.grid(False)
    for sp in ax.spines.values():
        sp.set_visible(True); sp.set_linewidth(0.4)


def fig4():
    """Mechanism (Regime B, RoPE): attention maps, role scores per site, causal ablations."""
    mech, sites = table("mech"), table("mech_sites")
    sw, seed = "B_main", int(mech.seed.min())
    fig = plt.figure(figsize=(W2, 3.3))
    gs = fig.add_gridspec(2, 4, width_ratios=[1, 1, 1.25, 1.45])
    # (a) attention maps of the role-aligned heads, one seed
    for i, (job, name) in enumerate((("L2__rope", "Unrolled"), ("loopL1_K2__rope", "Looped"))):
        r = mech[(mech.sweep == sw) & (mech.job == job) & (mech.seed == seed)].iloc[0]
        unit = "layer" if job.startswith("L") else "iteration"
        for j, (site, head, role) in enumerate(((0, int(r.P_head), "previous-token"), (int(r.I_site), int(r.I_head), "induction"))):
            ax = fig.add_subplot(gs[i, j])
            attention_map(ax, sw, job, seed, site, head)
            ax.set_title(f"{'(a) ' if i == j == 0 else ''}{name}, {unit} {site + 1}\n{role} head", fontsize=6, loc="left", pad=2)
            if j == 0:
                ax.set_ylabel("query token", fontsize=6, labelpad=1)
            if i == 1:
                ax.set_xlabel("key token", fontsize=6, labelpad=1)
    # (b) role scores along depth for the 4-site models
    for i, (K, jobs) in enumerate(((2, ("L2__rope", "loopL1_K2__rope")), (4, ("L4__rope", "loopL1_K4__rope")))):
        ax = fig.add_subplot(gs[i, 2])
        for job in jobs:
            st = FAMILY[family_of(job.split("__")[0])]
            g = sites[(sites.sweep == sw) & (sites.job == job)]
            for col, ls, mfc in (("prev_score_max", ":", "none"), ("induction_score_max", "-", st["color"])):
                piv = g.pivot(index="site", columns="seed", values=col)
                ax.errorbar(piv.index + 1 + (0.06 if "loop" in job else -0.06), piv.mean(axis=1), yerr=piv.std(axis=1), color=st["color"], ls=ls,
                            marker=st["marker"], mfc=mfc, lw=0.9, capsize=1.5, elinewidth=0.6)
        ch = mech[(mech.sweep == sw) & (mech.job == jobs[0])].iloc[0]
        ax.axhline(ch.chance_induction, color=OI["grey"], lw=0.6, ls="--")
        ax.set_ylim(0, 1.05); ax.set_xticks(range(1, K + 1)); ax.set_xlim(0.6, K + 0.4)
        ax.set_ylabel("attention score", labelpad=1)
        if i == 0:
            ax.set_title("(b) Roles along depth", loc="left")
        else:
            ax.set_xlabel("layer / iteration")
    from matplotlib.lines import Line2D
    hb = [Line2D([], [], color="k", ls="-", marker="o", ms=3, lw=0.9, label="induction"),
          Line2D([], [], color="k", ls=":", marker="o", mfc="none", ms=3, lw=0.9, label="previous-token"),
          Line2D([], [], color=FAMILY["unrolled"]["color"], marker="s", ms=3, lw=0.9, label="unrolled"),
          Line2D([], [], color=FAMILY["loopL1"]["color"], marker="^", ms=3, lw=0.9, label="looped L1")]
    fig.axes[-1].legend(handles=hb, fontsize=5.5, loc="upper center", bbox_to_anchor=(0.45, -0.3), ncol=2, handlelength=1.8,
                        columnspacing=0.8, borderaxespad=0.1)
    # (c) causal ablations in the 2-site models
    ax = fig.add_subplot(gs[:, 3])
    cats = [("dkl_zero_P", "head P output\n(site 1)"), ("dkl_uniform_P", "head P pattern\n(site 1)"),
            ("dkl_zero_I", "head I output\n(site 2)"), ("dkl_uniform_I", "head I pattern\n(site 2)"),
            ("dkl_zero_mlp0", "MLP\n(site 1)")]
    jobs = [j for j in ("L2__rope", "loopL1_K2__rope", "loopL2_K2__rope", "loopL3_K2__rope") if ((mech.sweep == sw) & (mech.job == j)).any()]
    h = 0.8 / len(jobs)
    for k, job in enumerate(jobs):
        st = FAMILY[family_of(job.split("__")[0])]
        g = mech[(mech.sweep == sw) & (mech.job == job)]
        y = np.arange(len(cats)) + (k - (len(jobs) - 1) / 2) * h
        ax.barh(y, [g[c].mean() for c, _ in cats], xerr=[g[c].std() for c, _ in cats], height=h * 0.9, color=st["color"],
                error_kw=dict(lw=0.6, capsize=1.2), label=st["label"].split(" (")[0])
    hline_x = oracle_value(sw, jobs[0], "ic_unigram", which="final")
    ax.axvline(hline_x, color=OI["grey"], ls="--", lw=0.8)
    ax.text(hline_x, -0.55, " in-context unigram", fontsize=5.5, color=OI["grey"], va="bottom", ha="left")
    ax.set_yticks(range(len(cats))); ax.set_yticklabels([n for _, n in cats], fontsize=6)
    ax.set_ylim(len(cats) - 0.5, -0.95); ax.grid(axis="y", visible=False)
    ax.set_xlabel(r"$\Delta$ excess KL when ablated")
    ax.set_title("(c) Ablations", loc="left")
    ax.legend(fontsize=5.5, loc="upper right", bbox_to_anchor=(1.0, 0.9), handlelength=1.0)
    save(fig, "fig4_mechanism")


# --------------------------------------------------------------------------- Figure 5 (generalisation)
KTRAIN_STYLE = {2: (OI["sky"], "o"), 3: (OI["green"], "s"), 4: (OI["orange"], "D"), 6: (OI["purple"], "^")}


def extrap_table(sweep):
    """Extrapolation results restricted to each job's selected learning rate."""
    e = pd.read_parquet(RES / "extrap" / f"{sweep}.parquet")
    b = table("best")
    e = e.merge(b[["sweep", "job", "lr"]].rename(columns={"lr": "best_lr"}), on=["sweep", "job"])
    return e[np.isclose(e.lr, e.best_lr)]


def loop_extrap_panel(ax, sweep, variant, pe):
    e = extrap_table(sweep)
    e = e[(e.T_test == e.T_train) & (e.bucket == "all") & e.job.str.startswith(f"loop{variant}_") & e.job.str.endswith(f"__{pe}")]
    for K, g in e.groupby("K_train"):
        col, mk = KTRAIN_STYLE[int(K)]
        piv = g.pivot(index="K_test", columns="seed", values="excess_kl")
        x, Y = piv.index.to_numpy(), piv.to_numpy().T
        ax.fill_between(x, Y.min(0), Y.max(0), color=col, alpha=0.2, lw=0)
        ax.plot(x, np.median(Y, 0), color=col, marker=mk, ms=2.5, lw=1.0, label=rf"$K_{{\mathrm{{train}}}}={int(K)}$")
        ax.plot([K], [np.median(Y, 0)[list(x).index(K)]], marker=mk, ms=6, mfc="none", mec=col, mew=1.0, ls="none")
    job = e.job.iloc[0]
    hline(ax, oracle_value(sweep, job, "ic_unigram", which="final"), ORACLE["ic_unigram"], ORACLE["ic_unigram"]["label"])
    ax.set_yscale("log")
    ax.set_xticks(sorted(e.K_test.unique()))
    ax.set_xlabel(r"test iterations $K_{\mathrm{test}}$")


def length_extrap_panel(ax, sweep, jobs, T_test):
    e = extrap_table(sweep)
    e = e[(e.T_test == T_test) & (e.K_test == e.K_train) & (e.bucket != "all")]
    buckets = sorted(e.bucket.unique(), key=lambda b: int(b.split("-")[0]))
    xs = np.arange(len(buckets))
    for job, fam, label, ls in jobs:
        piv = e[e.job == job].pivot(index="bucket", columns="seed", values="excess_kl").loc[buckets]
        Y = piv.to_numpy().T
        st = FAMILY[fam]
        ax.fill_between(xs, Y.min(0), Y.max(0), color=st["color"], alpha=0.2, lw=0)
        ax.plot(xs, np.median(Y, 0), color=st["color"], marker=st["marker"], ls=ls, lw=1.0, label=label)
    o = pd.read_parquet(RES / "extrap" / f"{sweep}_oracles.parquet")
    o = o[(o.T_test == T_test) & (o.bucket != "all")]
    for name, st, label in (("ic_unigram", ORACLE["ic_unigram"], ORACLE["ic_unigram"]["label"]),
                            ("plugin", dict(color=OI["black"], ls=":"), "Plug-in bigram")):
        y = o[o.oracle == name].set_index("bucket").excess_kl.loc[buckets].to_numpy()
        ax.plot(xs, y, color=st["color"], ls=st["ls"], lw=0.8, label=label)
    T_train = int(e.T_train.iloc[0])
    edge = [i for i, b in enumerate(buckets) if int(b.split("-")[0]) >= T_train][0] - 0.5
    ax.axvline(edge, color=OI["grey"], lw=0.6, ls="-")
    ax.text(edge + 0.06, 0.97, r"unseen positions $\rightarrow$", transform=ax.get_xaxis_transform(), fontsize=6, va="top", color=OI["grey"])
    ax.set_xticks(xs)
    ax.set_xticklabels([b.replace("-", chr(0x2013)) for b in buckets])
    ax.set_yscale("log")
    ax.set_xlabel("input position")


def fig5():
    """Generalisation: unseen contexts (Regime A), more loop iterations, longer sequences."""
    fig, axes = plt.subplots(1, 3, figsize=(W2, 2.3))
    regime_a_panel(axes[0])
    axes[0].set_title("(a) Regime A: unseen contexts", loc="left")
    loop_extrap_panel(axes[1], "B_main", "L1", "rope")
    axes[1].set_title("(b) Loop extrapolation", loc="left")
    axes[1].set_ylabel("excess KL to Bayes")
    axes[1].legend(ncol=1, handlelength=1.6, loc="upper center", fontsize=6)
    jobs = [("L1__rope", "L1", "1-layer", "-"), ("L2__rope", "unrolled", "Unrolled $L=2$", "-"),
            ("loopL1_K2__rope", "loopL1", "Looped L1 $K=2$", "-"), ("L4__rope", "unrolled", "Unrolled $L=4$", "--"),
            ("loopL1_K4__rope", "loopL1", "Looped L1 $K=4$", "--")]
    length_extrap_panel(axes[2], "B_main", jobs, max(extrap_table("B_main").T_test))
    axes[2].set_title("(c) Length extrapolation", loc="left")
    axes[2].legend(ncol=1, handlelength=2.0, fontsize=5.5, loc="center left", bbox_to_anchor=(1.0, 0.5))
    save(fig, "fig5_generalisation")


FIGS = {"fig1": fig1, "fig2": fig2, "fig3": fig3, "fig4": fig4, "fig5": fig5}


def main():
    setup()
    for name in (sys.argv[1:] or list(FIGS)):
        FIGS[name]()


if __name__ == "__main__":
    main()
