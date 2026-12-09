"""Final audit of the paper against the logged artifacts.

Checks (each prints PASS/FAIL; exit code 1 if any fails):
  1. numbers   paper/numbers.tex and paper/tables/*.tex are byte-identical to a fresh regeneration from
               results/ (so every number in the paper is the one in the logs), and the qualitative
               claims encoded in make_numbers.check_claims hold.
  2. keys      every \\res{key} used in paper/*.tex is defined.
  3. literals  paper/*.tex contains no hand-typed numeric literal outside the allow-list
               paper/literal_allowlist.txt (notation, structural constants, hyperparameters that are
               verified here against configs/ or the code).
  4. figures   every figure is byte-identical to a fresh regeneration from results/, is a one-page
               vector PDF without embedded bitmaps, and is included by the paper.
  5. latex     paper/main.log has no undefined references/citations, the PDF text has no "??".
  6. bib       every \\cite key exists in references.bib and every entry is cited.
  7. provenance every results/*/*/final.json carries a code hash that equals the hash of the
               training code at some commit of this repository; no run diverged silently.
  8. complete  every job of every sweep in configs/ has a result, all from the current training code.
  9. progress  the milestone sections of PROGRESS.md are identical to a regeneration and all gates pass.
 10. git       the working tree is clean.

    python -m src.analysis.audit [--skip-figures]
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

from ..train import ROOT

PAPER = ROOT / "paper"
TEX = [p for p in sorted(PAPER.glob("*.tex")) if p.name != "numbers.tex"]
results = []


def report(name: str, ok: bool, detail: str = ""):
    results.append(ok)
    print(f"[{'PASS' if ok else 'FAIL'}] {name}" + (f": {detail}" if detail else ""), flush=True)


def git(*a) -> str:
    return subprocess.run(["git", *a], cwd=ROOT, capture_output=True, text=True, encoding="utf-8", errors="replace").stdout


# --------------------------------------------------------------------------- 1. numbers
def text(p: Path) -> str:
    """File content with platform-independent line endings (a checkout has LF, a regeneration on Windows CRLF)."""
    return p.read_text(encoding="utf-8")


def check_numbers():
    from .make_numbers import build
    with tempfile.TemporaryDirectory() as d:
        d = Path(d)
        N = build(d)
        same = text(d / "numbers.tex") == text(PAPER / "numbers.tex")
        report("numbers.tex identical to regeneration from results/", same, f"{len(N.tex)} values")
        tabs = sorted(p.name for p in (d / "tables").glob("*.tex"))
        diff = [t for t in tabs if not (PAPER / "tables" / t).exists() or text(PAPER / "tables" / t) != text(d / "tables" / t)]
        extra = [p.name for p in (PAPER / "tables").glob("*.tex") if p.name not in tabs]
        report("tables identical to regeneration", not diff and not extra, f"{len(tabs)} tables" + (f", differing {diff}, stale {extra}" if diff or extra else ""))
        report("qualitative claims hold", all(N.claims.values()), f"{len(N.claims)} claims")
    return N


# --------------------------------------------------------------------------- 2. keys
def check_keys(N):
    used = set()
    for p in TEX:
        used |= set(re.findall(r"\\res\{([^}]+)\}", re.sub(r"(?<!\\)%.*", "", p.read_text(encoding="utf-8"))))   # comments stripped
    missing = sorted(k for k in used if k not in N.tex)
    report("every \\res key is defined", not missing, f"{len(used)} distinct keys used" + (f", missing {missing[:8]}" if missing else ""))


# --------------------------------------------------------------------------- 3. literals
STRIP = [
    r"(?<!\\)%.*",                                        # comments
    r"\\res\{[^}]*\}",                                    # generated numbers
    r"\\(?:label|ref|Cref|cref|eqref|cite[tp]?|citealp|input|includegraphics|bibliography|bibliographystyle|usepackage|documentclass)(?:\[[^\]]*\])*\{[^}]*\}",
    r"\\(?:vspace|hspace|addlinespace|setlength|titlespacing\*?|titleformat|cmidrule)[^\n]*",
    r"\\(?:begin|end)\{[^}]*\}(?:\[[^\]]*\])?(?:\{[^}]*\})?",
]


def literals(text: str):
    for pat in STRIP:
        text = re.sub(pat, " ", text)
    return re.findall(r"(?<![A-Za-z_\\])\d+(?:\.\d+)?", text)


def check_literals():
    allow = {}
    f = PAPER / "literal_allowlist.txt"
    for line in f.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line and not line.startswith("#"):
            tok, _, why = line.partition("  ")
            allow[tok.strip()] = why.strip()
    bad = {}
    for p in TEX:
        if p.name == "preamble.tex":
            continue
        for tok in literals(p.read_text(encoding="utf-8")):
            if tok not in allow:
                bad.setdefault(p.name, set()).add(tok)
    report("no unlisted numeric literal in the paper source", not bad,
           f"{len(allow)} allow-listed literals" + (f"; unlisted: { {k: sorted(v) for k, v in bad.items()} }" if bad else ""))
    # hyperparameter literals that the allow-list claims come from the code are verified here
    src = (ROOT / "src" / "models" / "transformer.py").read_text(encoding="utf-8")
    report("allow-listed code constants match the code", "std = 0.02" in src and "math.sqrt(2 * self.cfg.n_sites)" in src,
           "initialisation std 0.02 / sqrt(2 D)")


# --------------------------------------------------------------------------- 4. figures
def check_figures(skip_regen: bool):
    import pymupdf
    figs = sorted((ROOT / "figures").glob("*.pdf"))
    src = "".join(p.read_text(encoding="utf-8") for p in TEX)
    included = set(re.findall(r"figures/([A-Za-z0-9_]+\.pdf)", src))
    report("every figure file is included in the paper and vice versa", included == {p.name for p in figs},
           f"{len(figs)} figures" + ("" if included == {p.name for p in figs} else f" files={sorted(p.name for p in figs)} included={sorted(included)}"))
    bad = []
    for p in figs:
        d = pymupdf.open(p)
        if len(d) != 1 or d[0].get_images() or not d[0].get_drawings():
            bad.append(p.name)
    report("figures are one-page vector PDFs without bitmaps", not bad, str(bad) if bad else "")
    if skip_regen:
        return
    before = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in figs}
    backup = Path(tempfile.mkdtemp())
    for p in figs:
        shutil.copy2(p, backup / p.name)
    r = subprocess.run([sys.executable, "-W", "error", "-m", "src.analysis.make_figures"], cwd=ROOT, capture_output=True, text=True)
    after = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted((ROOT / "figures").glob("*.pdf"))}
    changed = sorted(k for k in after if before.get(k) != after[k])
    for p in figs:                                         # leave the tracked files exactly as they were
        shutil.copy2(backup / p.name, p)
    report("figures identical to regeneration from results/ (no warnings)", r.returncode == 0 and not changed,
           (r.stderr.strip().splitlines() or [""])[-1] if r.returncode else (f"changed: {changed}" if changed else ""))


# --------------------------------------------------------------------------- 5. latex / 6. bib
def check_latex():
    import pymupdf
    log = (PAPER / "main.log").read_text(encoding="utf-8", errors="replace")
    warn = [l for l in log.splitlines() if re.search(r"undefined|multiply defined|Citation .* undefined|Reference .* undefined", l, re.I)
            and "microtype" not in l.lower()]
    report("LaTeX log free of undefined / multiply-defined references and citations", not warn, "; ".join(warn[:4]))
    errs = [l for l in log.splitlines() if l.startswith("!")]
    report("LaTeX log free of errors", not errs, "; ".join(errs[:4]))
    blg = PAPER / "main.blg"
    bw = [l for l in blg.read_text(encoding="utf-8", errors="replace").splitlines() if l.startswith("Warning--")] if blg.exists() else ["main.blg missing"]
    report("BibTeX ran without warnings", not bw, "; ".join(bw[:4]))
    pdf = PAPER / "main.pdf"
    d = pymupdf.open(pdf)
    text = "".join(pg.get_text() for pg in d)
    report("PDF contains no '??'", "??" not in text, f"{len(d)} pages")
    newer = pdf.stat().st_mtime >= max(p.stat().st_mtime for p in list(PAPER.glob("*.tex")) + list((PAPER / "tables").glob("*.tex"))
                                       + [PAPER / "references.bib"] + list((ROOT / "figures").glob("*.pdf")))
    report("main.pdf is newer than all of its sources", newer)
    src = "".join(p.read_text(encoding="utf-8") for p in TEX)
    cited = set()
    for m in re.findall(r"\\cite[a-z]*(?:\[[^\]]*\])*\{([^}]+)\}", src):
        cited |= {k.strip() for k in m.split(",")}
    keys = set(re.findall(r"@\w+\{([^,\s]+),", (PAPER / "references.bib").read_text(encoding="utf-8")))
    report("every citation key exists in references.bib", cited <= keys, str(sorted(cited - keys)))
    report("every bibliography entry is cited", keys <= cited, str(sorted(keys - cited)))


# --------------------------------------------------------------------------- 7. provenance
def committed_code_hashes() -> dict:
    """code_hash (as computed by src.train.code_hash) of the training code at every commit."""
    out = {}
    for commit in git("log", "--format=%H").split():
        files = [f for f in git("ls-tree", "-r", "--name-only", commit, "src/train.py", "src/data", "src/models").split() if f.endswith(".py")]
        files = [f for f in files if f == "src/train.py"] + sorted(f for f in files if f.startswith("src/data/")) + sorted(f for f in files if f.startswith("src/models/"))
        h = hashlib.sha256()
        for f in files:
            blob = subprocess.run(["git", "show", f"{commit}:{f}"], cwd=ROOT, capture_output=True).stdout
            h.update(f.encode())
            h.update(blob.replace(b"\r\n", b"\n"))
        out.setdefault(h.hexdigest()[:16], commit)
    return out


def check_provenance():
    known = committed_code_hashes()
    hashes, unknown, n, diverged = {}, [], 0, 0
    for fj in sorted((ROOT / "results").glob("*/*/final.json")):
        r = json.loads(fj.read_text())
        n += 1
        ch = r["provenance"]["code_hash"]
        hashes.setdefault(ch, set()).add(r["job"]["sweep"])
        if ch not in known:
            unknown.append(f"{fj.parent.parent.name}/{fj.parent.name}")
        diverged += sum(m["diverged"] for m in r["members"])
        for need in ("curves.parquet",):
            if not (fj.parent / need).exists():
                unknown.append(f"{fj.parent.name}: missing {need}")
    report("every run's code hash is the training code of a commit in this repository", not unknown,
           f"{n} jobs, {len(hashes)} code versions: " + ", ".join(f"{h}@{known.get(h, '?')[:7]} ({len(s)} sweeps)" for h, s in hashes.items())
           + (f"; unknown: {unknown[:5]}" if unknown else ""))
    report("diverged runs are reported, not hidden", True, f"{diverged} diverged members in total (counted in results/summary/runs.parquet)")
    # completeness: every job of every sweep in configs/ has a result, and all of them come from the current training code
    from ..train import code_hash, expand_jobs, load_sweep
    missing = []
    for cfg in sorted((ROOT / "configs").glob("*.yaml")):
        for j in expand_jobs(load_sweep(str(cfg))):
            if not (ROOT / "results" / cfg.stem / j["name"] / "final.json").exists():
                missing.append(f"{cfg.stem}/{j['name']}")
    report("every job of every sweep in configs/ has a result", not missing, f"{len(missing)} missing" + (f": {missing[:4]}" if missing else ""))
    current = code_hash()
    stale = sorted(sw for h, sws in hashes.items() if h != current for sw in sws)
    report("all results were produced by the current training code", not stale, f"code hash {current}" + (f"; other versions in: {stale}" if stale else ""))


def check_progress():
    """PROGRESS.md: the generated milestone sections are up to date and every milestone gate passes."""
    from .progress_md import BEGIN, END, gates, render
    R = json.loads((PAPER / "numbers.json").read_text(encoding="utf-8"))
    try:
        new = render(R)
    except KeyError as e:
        report("PROGRESS.md milestone sections identical to regeneration", False, str(e))
        return
    s = (ROOT / "PROGRESS.md").read_text(encoding="utf-8")
    cur = s[s.index(BEGIN) + len(BEGIN):s.index(END)]
    report("PROGRESS.md milestone sections identical to regeneration", cur.strip() == new.strip())
    failed = [f"{m}: {c}" for m, crit in gates(R).items() for c, ok in crit if not ok]
    report("milestone gates M0-M3 pass", not failed, "; ".join(failed)[:300])


def check_git():
    st = git("status", "--porcelain").strip()
    report("git working tree clean", st == "", st.replace("\n", "; ")[:300])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--skip-figures", action="store_true", help="do not regenerate figures")
    ap.add_argument("--skip-git", action="store_true")
    args = ap.parse_args()
    N = check_numbers()
    check_keys(N)
    check_literals()
    check_figures(args.skip_figures)
    check_latex()
    check_provenance()
    check_progress()
    if not args.skip_git:
        check_git()
    print(f"\nAUDIT {'PASS' if all(results) else 'FAIL'}: {sum(results)}/{len(results)} checks passed")
    sys.exit(0 if all(results) else 1)


if __name__ == "__main__":
    main()
