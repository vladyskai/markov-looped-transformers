"""Build the arXiv upload: a flat copy of the LaTeX sources, the figures and the compiled bibliography.

    python -m scripts.make_arxiv

Writes arxiv/src/ (what arXiv compiles), arxiv/arxiv_submission.zip (the file to upload) and
arxiv/metadata.txt (title and plain-text abstract for the submission form). Needs an up-to-date
paper/main.bbl, i.e. run after the paper has been built.
"""
from __future__ import annotations

import re
import shutil
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PAPER = ROOT / "paper"
OUT = ROOT / "arxiv"
SRC = OUT / "src"
BS = chr(92)  # backslash


def main() -> None:
    if SRC.exists():
        shutil.rmtree(SRC)
    (SRC / "tables").mkdir(parents=True)
    (SRC / "figures").mkdir()

    used_figs = set()
    for tex in sorted(PAPER.glob("*.tex")):
        text = tex.read_text(encoding="utf-8")
        used_figs.update(re.findall(r"\{\.\./figures/([^}]+)\}", text))
        text = text.replace("{../figures/", "{figures/")
        if tex.name == "main.tex":
            # arXiv: force pdflatex
            text = BS + "pdfoutput=1" + "\n" + text
        (SRC / tex.name).write_text(text, encoding="utf-8", newline="\n")
    for tab in sorted((PAPER / "tables").glob("*.tex")):
        (SRC / "tables" / tab.name).write_text(tab.read_text(encoding="utf-8"), encoding="utf-8", newline="\n")
    for fig in sorted(used_figs):
        shutil.copy2(ROOT / "figures" / fig, SRC / "figures" / fig)
    (SRC / "main.bbl").write_text((PAPER / "main.bbl").read_text(encoding="utf-8"), encoding="utf-8", newline="\n")

    zpath = OUT / "arxiv_submission.zip"
    with zipfile.ZipFile(zpath, "w", zipfile.ZIP_DEFLATED) as z:
        for f in sorted(SRC.rglob("*")):
            if f.is_file():
                z.write(f, f.relative_to(SRC).as_posix())

    # ---- metadata for the submission form
    numbers = dict(re.findall(r"(?m)^.defres[{]([^}]+)[}][{](.*)[}]$", (PAPER / "numbers.tex").read_text(encoding="utf-8")))
    main_tex = (PAPER / "main.tex").read_text(encoding="utf-8")
    title = re.search(r"\\title\{(.*?)\}\s*\\author", main_tex, re.S).group(1)
    title = re.sub(r"\\vspace\{[^}]*\}|\\Large|\\bfseries|\\\\", " ", title)
    title = " ".join(title.split())
    author = re.search(r"\\author\{(.*?)\}", main_tex).group(1)

    intro = (PAPER / "sec_abstract_intro.tex").read_text(encoding="utf-8")
    abstract = re.search(r"\\begin\{abstract\}(.*?)\\end\{abstract\}", intro, re.S).group(1)
    abstract = re.sub(r"\\res\{([^}]+)\}", lambda m: str(numbers[m.group(1)]), abstract)
    abstract = abstract.replace(BS + "noindent", "")
    abstract = re.sub(r"\s*\\citep\{makkuva2025attention\}", " (Makkuva et al., 2025)", abstract)
    abstract = re.sub(r"\\citet\{makkuva2025attention\}", "Makkuva et al. (2025)", abstract)
    abstract = re.sub(r"\\emph\{([^}]*)\}", lambda m: m.group(1), abstract)
    abstract = abstract.replace("``", '"').replace("''", '"')
    abstract = " ".join(abstract.split())
    # the form allows 1920 characters: drop three subordinate clauses (the PDF keeps the full abstract)
    for cut in (r"with the exact Bayes predictor as reference, ",
                r" [(]paired over seeds, .*? looped configurations[)]",
                r" after the same number of training steps"):
        abstract, n = re.subn(cut, "", abstract)
        if n != 1:
            raise SystemExit(f"abstract changed, clause not found: {cut}")
    if len(abstract) > 1920:
        raise SystemExit(f"abstract too long for arXiv: {len(abstract)} characters")
    leftovers = re.findall(r"\\[a-zA-Z]+", re.sub(r"\$[^$]*\$", "", abstract))
    if leftovers:
        raise SystemExit(f"unrendered LaTeX in the abstract: {leftovers}")

    log = (PAPER / "main.log").read_text(encoding="utf-8", errors="replace")
    pages = re.search("Output written on main.pdf [(]([0-9]+) pages", log).group(1)
    meta = [
        "Title:", title, "",
        "Authors:", author, "",
        "Primary category: cs.LG (Machine Learning)",
        "Cross-list (optional): stat.ML", "",
        "Comments:", f"{pages} pages, {len(used_figs)} figures. Code and logged results: https://github.com/vladyskai/markov-looped-transformers", "",
        "License (suggested): CC BY 4.0", "",
        f"Abstract ({len(abstract)} characters; arXiv allows 1920; three subordinate clauses of the PDF abstract are left out):", abstract, "",
    ]
    (OUT / "metadata.txt").write_text("\n".join(meta), encoding="utf-8", newline="\n")
    n_files = sum(1 for f in SRC.rglob("*") if f.is_file())
    print(f"{n_files} files -> {zpath.relative_to(ROOT)} ({zpath.stat().st_size / 1e6:.2f} MB)")
    print(f"abstract: {len(abstract)} characters")


if __name__ == "__main__":
    main()
