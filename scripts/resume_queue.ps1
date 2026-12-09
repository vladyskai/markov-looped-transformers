# Restart the remaining GPU work after the stop on 2026-12-09 16:45.
# Every step skips jobs that already have a result, so this is safe to run again.
# Run from the repository root:  powershell -File scripts\resume_queue.ps1
$a = @(
    "scripts\queue.py", "q17",
    '"src.train configs/B_T256_a02.yaml"',
    '"src.train configs/A_V32.yaml"',
    '"src.analysis.early_stop A_V32"',
    '"src.analysis.verify_m0"'
)
Start-Process -FilePath .venv\Scripts\python.exe -ArgumentList $a -WindowStyle Hidden
