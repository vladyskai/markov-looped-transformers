"""Retrain the jobs of a sweep whose stored results were produced by an older version of the training code.

    python -m scripts.retrain_stale configs/B_main.yaml

`python -m src.train CONFIG --force` retrains every job of a sweep and starts from the beginning when it is
interrupted. This script is resumable: it retrains one job at a time (`--only NAME --force`) and skips jobs whose
final.json already carries the hash of the current training code, so after an interruption (the first night run was
killed by an operating-system restart) it continues where it stopped.
"""
import json
import subprocess
import sys

from src.train import ROOT, code_hash, expand_jobs, load_sweep


def main():
    config = sys.argv[1]
    sweep = load_sweep(config)
    names = [j["name"] for j in expand_jobs(sweep)]
    current = code_hash()
    for name in names:
        assert sum(name in other for other in names) == 1, f"job name {name} is a substring of another job name"
        fj = ROOT / "results" / sweep["name"] / name / "final.json"
        if fj.exists() and json.loads(fj.read_text())["provenance"]["code_hash"] == current:
            print(f"up to date: {name}", flush=True)
            continue
        code = subprocess.run([sys.executable, "-u", "-m", "src.train", config, "--only", name, "--force"], cwd=ROOT).returncode
        if code != 0:
            sys.exit(code)


if __name__ == "__main__":
    main()
