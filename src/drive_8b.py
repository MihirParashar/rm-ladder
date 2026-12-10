"""Detached driver for the 8B rungs only, bypassing the stuck 4B shard.

The full driver runs 4B before 8B and stalled on 4B's longest MultiPref shard.
8B is an independent model, so we score it directly. 8B in NF4 (~5.5GB weights)
leaves more GPU headroom than 4B in fp16 (~8GB), and --batch-tokens 4096 keeps
the longest shard within 12GB. download -> score -> delete for disk.

Progress -> results/driver_8b.log. Resumable (skips existing shards).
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
LOG = ROOT / "results/driver_8b.log"
HUB = Path.home() / ".cache/huggingface/hub"

# The two base 8B rungs that complete each ladder. NF4, small token batches.
MODELS = [
    "Skywork/Skywork-Reward-V2-Qwen3-8B",
    "Skywork/Skywork-Reward-V2-Llama-3.1-8B",
]
BATCH_TOKENS = "4096"


def log(msg: str) -> None:
    line = f"{time.strftime('%H:%M:%S')} {msg}"
    with open(LOG, "a", encoding="utf-8") as f:
        f.write(line + "\n")


def shards_done(tag: str, dataset: str) -> int:
    d = ROOT / "results/scores" / tag
    return len(list(d.glob(f"{dataset}_*.parquet"))) if d.exists() else 0


def expected_shards(dataset: str) -> int:
    return 11 if dataset == "multipref" else 15


def main() -> None:
    log(f"=== 8B driver start pid={os.getpid()} ===")
    # MultiPref-only pass: it carries the headline concentration/calibration
    # metrics, so scoring MultiPref for BOTH 8B rungs beats scoring one rung's
    # PRISM (15 slow shards) before the deadline. PRISM is a later pass.
    datasets = ("multipref",)
    for repo in MODELS:
        name = repo.split("/")[-1]
        tag = name + "-nf4"
        if all(shards_done(tag, ds) >= expected_shards(ds) for ds in datasets):
            log(f"{tag}: multipref already scored, skipping")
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
            log(f"{name}: DOWNLOAD FAILED PERMANENTLY, skipping model")
            continue
        log(f"{name}: download complete")
        for ds in datasets:
            if shards_done(tag, ds) >= expected_shards(ds):
                log(f"{tag}/{ds}: already complete, skipping")
                continue
            cmd = [sys.executable, str(ROOT / "src/score.py"),
                   "--model", repo, "--dataset", ds, "--nf4",
                   "--batch-tokens", BATCH_TOKENS]
            env = dict(os.environ, HF_HUB_OFFLINE="1")
            for attempt in range(4):
                r = subprocess.run(cmd, capture_output=True, text=True, env=env)
                log(f"{tag}/{ds}: score.py exit={r.returncode} "
                    f"shards={shards_done(tag, ds)}/{expected_shards(ds)} "
                    f"attempt={attempt}")
                if r.returncode == 0:
                    break
                log(f"{tag}/{ds}: STDERR tail: {r.stderr[-600:]}")
                time.sleep(60)
        ok = all(shards_done(tag, ds) >= expected_shards(ds) for ds in datasets)
        if ok:
            shutil.rmtree(HUB / f"models--{repo.replace('/', '--')}",
                          ignore_errors=True)
            log(f"{name}: multipref done, cache deleted")
        else:
            log(f"{tag}: INCOMPLETE multipref after scoring pass")
    log("=== 8B driver done ===")


if __name__ == "__main__":
    main()
