"""Run python-module commands one after another, detached from any terminal.

    python scripts/queue.py TAG[:AFTER] "src.train configs/B_main.yaml" "src.analysis.extrapolate B_main" ...

With TAG:AFTER the queue first waits for logs/<AFTER>.done (a previous queue) to appear.

Each command's output is appended to logs/<TAG>.log; logs/<TAG>.done is written when all finish
(contains the exit codes). Used to keep the single GPU busy with one job at a time.
"""
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
tag, cmds = sys.argv[1], sys.argv[2:]
tag, _, after = tag.partition(":")
while after and not (ROOT / "logs" / f"{after}.done").exists():
    time.sleep(10)
log = ROOT / "logs" / f"{tag}.log"
done = ROOT / "logs" / f"{tag}.done"
done.unlink(missing_ok=True)
codes = []
with open(log, "a", encoding="utf-8") as f:
    for c in cmds:
        f.write(f"\n##### {time.strftime('%Y-%m-%d %H:%M:%S')}  python -m {c}\n"); f.flush()
        codes.append(subprocess.run([sys.executable, "-u", "-m", *c.split()], cwd=ROOT, stdout=f, stderr=subprocess.STDOUT).returncode)
        f.write(f"##### exit code {codes[-1]}\n"); f.flush()
done.write_text(" ".join(map(str, codes)))
