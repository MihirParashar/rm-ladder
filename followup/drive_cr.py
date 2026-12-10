"""Camera-ready scoring pass: finish Qwen3-4B MultiPref, then PRISM for 4B and both 8B rungs.

Same download -> score -> delete pattern as src/drive_all.py. Resumable: score.py skips
finished shards. Progress -> results/driver_cr.log.
"""
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("PYTHONUNBUFFERED", "1")

ROOT = Path(__file__).resolve().parents[1]
LOG = ROOT / "results/driver_cr.log"
HUB = Path.home() / ".cache/huggingface/hub"

# (repo, nf4, datasets)
JOBS = [
    ("Skywork/Skywork-Reward-V2-Qwen3-4B", False, ("multipref", "prism")),
    ("Skywork/Skywork-Reward-V2-Qwen3-8B", True, ("prism",)),
    ("Skywork/Skywork-Reward-V2-Llama-3.1-8B", True, ("prism",)),
]
BATCH_TOKENS = "4096"


def log(msg):
    with open(LOG, "a", encoding="utf-8") as f:
        f.write(f"{time.strftime('%m-%d %H:%M:%S')} {msg}\n")


def shards_done(tag, ds):
    d = ROOT / "results/scores" / tag
    return len(list(d.glob(f"{ds}_*.parquet"))) if d.exists() else 0


def expected(ds):
    return 11 if ds == "multipref" else 15


def main():
    log(f"=== cr driver start pid={os.getpid()} ===")
    for repo, nf4, datasets in JOBS:
        name = repo.split("/")[-1]
        tag = name + ("-nf4" if nf4 else "")
        if all(shards_done(tag, ds) >= expected(ds) for ds in datasets):
            log(f"{tag}: done, skipping")
            continue
        for attempt in range(20):
            try:
                from huggingface_hub import snapshot_download
                snapshot_download(repo)
                break
            except Exception as e:
                log(f"{name}: download attempt {attempt} failed: {e!r:.200}")
                time.sleep(min(60 * (attempt + 1), 300))
        else:
            log(f"{name}: DOWNLOAD FAILED, skipping")
            continue
        log(f"{name}: download complete")
        for ds in datasets:
            if shards_done(tag, ds) >= expected(ds):
                continue
            cmd = [sys.executable, str(ROOT / "src/score.py"), "--model", repo,
                   "--dataset", ds, "--batch-tokens", BATCH_TOKENS]
            if nf4:
                cmd.append("--nf4")
            env = dict(os.environ, HF_HUB_OFFLINE="1")
            for attempt in range(4):
                r = subprocess.run(cmd, capture_output=True, text=True, env=env)
                log(f"{tag}/{ds}: exit={r.returncode} shards={shards_done(tag, ds)} attempt={attempt}")
                if r.returncode == 0 and shards_done(tag, ds) >= expected(ds):
                    break
                log(f"{tag}/{ds}: stderr tail: {(r.stderr or '')[-600:]}")
                time.sleep(120)
        if all(shards_done(tag, ds) >= expected(ds) for ds in datasets):
            shutil.rmtree(HUB / f"models--{repo.replace('/', '--')}", ignore_errors=True)
            log(f"{name}: cache deleted")
        else:
            log(f"{tag}: INCOMPLETE")
    log("=== cr driver done ===")


if __name__ == "__main__":
    main()
