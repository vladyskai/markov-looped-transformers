"""Shared matplotlib style: vector PDF output, Okabe-Ito colour-blind-safe palette."""
import matplotlib as mpl

OI = {"black": "#000000", "orange": "#E69F00", "sky": "#56B4E9", "green": "#009E73", "yellow": "#F0E442",
      "blue": "#0072B2", "vermillion": "#D55E00", "purple": "#CC79A7", "grey": "#7F7F7F"}

# one colour / marker / linestyle per model family, used consistently in every figure
FAMILY = {
    "L1": dict(color=OI["vermillion"], marker="o", ls="-", label="1-layer"),
    "unrolled": dict(color=OI["blue"], marker="s", ls="-", label="Unrolled ($L$ layers)"),
    "loopL1": dict(color=OI["green"], marker="^", ls="-", label="Looped L1 (tied)"),
    "loopL2": dict(color=OI["orange"], marker="D", ls="--", label="Looped L2 (input inj.)"),
    "loopL3": dict(color=OI["purple"], marker="v", ls="-.", label="Looped L3 (step emb.)"),
}
ORACLE = {
    "bayes": dict(color=OI["black"], ls="-", label="Bayes-optimal"),
    "ic_unigram": dict(color=OI["grey"], ls="--", label="In-context unigram"),
    "unigram": dict(color=OI["grey"], ls=":", label="Global unigram"),
    "kernel": dict(color=OI["black"], ls="-", label="True kernel"),
}


def setup():
    mpl.use("Agg")
    mpl.rcParams.update({
        "font.family": "serif", "font.serif": ["Times New Roman", "Times", "DejaVu Serif"], "mathtext.fontset": "stix",
        "font.size": 8, "axes.labelsize": 8, "axes.titlesize": 8.5, "legend.fontsize": 7, "xtick.labelsize": 7,
        "ytick.labelsize": 7, "axes.linewidth": 0.6, "lines.linewidth": 1.2, "lines.markersize": 3.5,
        "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False,
        "pdf.fonttype": 42, "ps.fonttype": 42, "savefig.dpi": 600, "savefig.bbox": "tight", "savefig.pad_inches": 0.02,
        "figure.constrained_layout.use": True, "axes.grid": True, "grid.linewidth": 0.3, "grid.alpha": 0.5,
    })


def family_of(arch: str) -> str:
    if arch == "L1":
        return "L1"
    if arch.startswith("loop"):
        return arch.split("_")[0]
    return "unrolled"
