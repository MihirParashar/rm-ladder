"""Detached driver: download -> score -> delete for all remaining models.

Runs outside the harness so it survives background-job kills. Progress goes
to results/driver.log; per-stage state is implicit in score shards and cache
dirs. Safe to re-run at any time.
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
LOG = ROOT / "results/driver.log"
HUB = Path.home() / ".cache/huggingface/hub"

# (repo, nf4, keep_cache)
MODELS = [
    ("Skywork/Skywork-Reward-V2-Llama-3.2-1B", False, False),
    ("Skywork/Skywork-Reward-V2-Qwen3-1.7B", False, False),
    ("Skywork/Skywork-Reward-V2-Llama-3.2-3B", False, False),
    ("Skywork/Skywork-Reward-V2-Qwen3-4B", False, False),
    ("Skywork/Skywork-Reward-V2-Qwen3-8B", True, False),
    ("Skywork/Skywork-Reward-V2-Llama-3.1-8B", True, False),
    ("Skywork/Skywork-Reward-V2-Llama-3.1-8B-40M", True, False),
]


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
    log(f"=== driver start pid={os.getpid()} ===")
    for repo, nf4, keep in MODELS:
        name = repo.split("/")[-1]
        tag = name + ("-nf4" if nf4 else "")
        if all(shards_done(tag, ds) >= expected_shards(ds)
               for ds in ("multipref", "prism")):
            log(f"{tag}: already fully scored, skipping")
            continue
        # download with retry loop (resumable)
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
        for ds in ("multipref", "prism"):
            if shards_done(tag, ds) >= expected_shards(ds):
                continue
            cmd = [sys.executable, str(ROOT / "src/score.py"),
                   "--model", repo, "--dataset", ds]
            if nf4:
                cmd.append("--nf4")
            env = dict(os.environ, HF_HUB_OFFLINE="1")
            # Retry: os error 1455 (paging file) hits when Windows has not
            # yet released the previous process's memory commit.
            for attempt in range(4):
                r = subprocess.run(cmd, capture_output=True, text=True, env=env)
                log(f"{tag}/{ds}: score.py exit={r.returncode} "
                    f"shards={shards_done(tag, ds)} attempt={attempt}")
                if r.returncode == 0:
                    break
                log(f"{tag}/{ds}: STDERR tail: {r.stderr[-500:]}")
                time.sleep(120)
        ok = all(shards_done(tag, ds) >= expected_shards(ds)
                 for ds in ("multipref", "prism"))
        if ok and not keep:
            shutil.rmtree(HUB / f"models--{repo.replace('/', '--')}",
                          ignore_errors=True)
            log(f"{name}: cache deleted")
        elif not ok:
            log(f"{tag}: INCOMPLETE after scoring pass")
    log("=== driver done ===")


if __name__ == "__main__":
    main()
