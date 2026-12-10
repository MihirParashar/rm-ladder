"""Precision checks for the camera-ready (fp32 and NF4 re-scores of MultiPref subsets).

Waits for the scoring driver (pid given as argv[1]) to exit so the GPU is free, then runs
followup/score_subset.py jobs in order. Resumable. Progress -> results/driver_precision.log.
"""
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
LOG = ROOT / "results/driver_precision.log"
JOBS = [
    # (repo, precision, strata, batch_tokens)
    ("Skywork/Skywork-Reward-V2-Qwen3-0.6B", "fp32", "2v2,3v1,u4", "8192"),
    ("Skywork/Skywork-Reward-V2-Qwen3-0.6B", "nf4", "2v2,3v1,u4", "8192"),
    ("Skywork/Skywork-Reward-V2-Qwen3-1.7B", "fp32", "2v2,3v1,u4", "4096"),
    ("Skywork/Skywork-Reward-V2-Qwen3-4B", "nf4", "2v2,3v1,u4", "4096"),
]


def log(msg):
    with open(LOG, "a", encoding="utf-8") as f:
        f.write(f"{time.strftime('%m-%d %H:%M:%S')} {msg}\n")


def alive(pid):
    r = subprocess.run(["tasklist", "/FI", f"PID eq {pid}", "/NH"], capture_output=True, text=True)
    return str(pid) in r.stdout


def main():
    wait_pid = int(sys.argv[1]) if len(sys.argv) > 1 else None
    log(f"=== precision driver start pid={os.getpid()} waiting_for={wait_pid} ===")
    while wait_pid and alive(wait_pid):
        time.sleep(300)
    log("GPU free, starting")
    for repo, prec, strata, bt in JOBS:
        from huggingface_hub import snapshot_download
        for attempt in range(10):
            try:
                snapshot_download(repo)
                break
            except Exception as e:
                log(f"{repo}: download attempt {attempt} failed: {e!r:.200}")
                time.sleep(120)
        cmd = [sys.executable, str(ROOT / "followup/score_subset.py"), "--model", repo,
               "--precision", prec, "--strata", strata, "--batch-tokens", bt]
        for attempt in range(3):
            r = subprocess.run(cmd, capture_output=True, text=True,
                               env=dict(os.environ, HF_HUB_OFFLINE="1", PYTHONUNBUFFERED="1"))
            log(f"{repo} {prec}: exit={r.returncode} attempt={attempt} | {(r.stdout or '')[-300:]!r}")
            if r.returncode == 0:
                break
            log(f"stderr tail: {(r.stderr or '')[-600:]}")
            time.sleep(60)
    log("=== precision driver done ===")


if __name__ == "__main__":
    main()
