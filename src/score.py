"""Score (prompt, response) items with a reward model. Resumable via shards.

Usage:
  python src/score.py --model Skywork/Skywork-Reward-V2-Qwen3-0.6B \
      --dataset multipref [--nf4] [--budget 500] [--max-shards N]

Items are scored in fixed shards of SHARD_SIZE; each shard is written to
results/scores/<model_tag>/<dataset>_<shard>.parquet and skipped on re-run.
--budget SECONDS refuses to start a shard when the remaining budget is less
than the last shard's duration * 1.5 (never straddle a kill deadline).
"""
import argparse
import os
import time

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
# transformers 5.x threaded weight loading hangs on this machine for fp16 loads
os.environ.setdefault("HF_DEACTIVATE_ASYNC_LOAD", "1")

from pathlib import Path

import pandas as pd
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

ROOT = Path(__file__).resolve().parents[1]
SHARD_SIZE = 2000
MAX_LEN = 2048


def load_items(dataset: str) -> pd.DataFrame:
    """Return DataFrame with columns item_id, prompt, response."""
    if dataset == "multipref":
        df = pd.read_parquet(ROOT / "data/pairs_multipref.parquet")
        a = df[["comparison_id", "prompt", "completion_a"]].rename(
            columns={"completion_a": "response"})
        a["item_id"] = a["comparison_id"] + "_A"
        b = df[["comparison_id", "prompt", "completion_b"]].rename(
            columns={"completion_b": "response"})
        b["item_id"] = b["comparison_id"] + "_B"
        out = pd.concat([a, b], ignore_index=True)[["item_id", "prompt", "response"]]
    elif dataset == "prism":
        df = pd.read_parquet(ROOT / "data/pairs_prism.parquet")
        # utterance-level dedupe: pair_id = inter_utA_utB
        rows = []
        for _, r in df.iterrows():
            inter, ut_hi, ut_lo = r["pair_id"].split("_")
            rows.append((f"{ut_hi}", r["prompt"], r["completion_chosen"]))
            rows.append((f"{ut_lo}", r["prompt"], r["completion_rejected"]))
        out = pd.DataFrame(rows, columns=["item_id", "prompt", "response"])
        out = out.drop_duplicates(subset="item_id")
    else:
        raise ValueError(dataset)
    # Sort by response length for efficient batching; stable order = resumable.
    out = out.assign(_len=out["prompt"].str.len() + out["response"].str.len())
    out = out.sort_values(["_len", "item_id"], kind="stable").drop(columns="_len")
    return out.reset_index(drop=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--dataset", required=True, choices=["multipref", "prism"])
    ap.add_argument("--nf4", action="store_true")
    ap.add_argument("--batch-tokens", type=int, default=16384)
    ap.add_argument("--budget", type=float, default=None)
    ap.add_argument("--max-shards", type=int, default=None)
    args = ap.parse_args()

    tag = args.model.split("/")[-1] + ("-nf4" if args.nf4 else "")
    outdir = ROOT / "results/scores" / tag
    outdir.mkdir(parents=True, exist_ok=True)

    items = load_items(args.dataset)
    n_shards = (len(items) + SHARD_SIZE - 1) // SHARD_SIZE
    todo = [s for s in range(n_shards)
            if not (outdir / f"{args.dataset}_{s:03d}.parquet").exists()]
    if not todo:
        print(f"[{tag}/{args.dataset}] all {n_shards} shards done")
        return
    print(f"[{tag}/{args.dataset}] {len(todo)}/{n_shards} shards to do")

    tok = AutoTokenizer.from_pretrained(args.model)
    kwargs = dict(dtype=torch.float16, device_map="cuda", num_labels=1)
    if args.nf4:
        from transformers import BitsAndBytesConfig
        kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.float16)
        del kwargs["dtype"], kwargs["device_map"]
        kwargs["device_map"] = "cuda"
    model = AutoModelForSequenceClassification.from_pretrained(args.model, **kwargs)
    model.eval()

    t_start = time.time()
    last_shard_dur = 0.0
    done_count = 0
    for shard in todo:
        if args.budget is not None:
            remaining = args.budget - (time.time() - t_start)
            if remaining < max(60.0, last_shard_dur * 1.5):
                print(f"budget: stopping before shard {shard} "
                      f"({remaining:.0f}s left)")
                break
        if args.max_shards is not None and done_count >= args.max_shards:
            break
        t0 = time.time()
        chunk = items.iloc[shard * SHARD_SIZE:(shard + 1) * SHARD_SIZE]
        ids, scores, trunc = [], [], []
        batch_texts, batch_ids, batch_max = [], [], 0

        def flush():
            nonlocal batch_texts, batch_ids, batch_max
            if not batch_texts:
                return
            enc = tok(batch_texts, return_tensors="pt", padding=True,
                      truncation=True, max_length=MAX_LEN).to("cuda")
            with torch.no_grad():
                logits = model(**enc).logits[:, 0].float().cpu().tolist()
            ids.extend(batch_ids)
            scores.extend(logits)
            batch_texts, batch_ids, batch_max = [], [], 0

        for _, r in chunk.iterrows():
            conv = [{"role": "user", "content": r["prompt"]},
                    {"role": "assistant", "content": r["response"]}]
            text = tok.apply_chat_template(conv, tokenize=False)
            tl = min(len(tok(text)["input_ids"]), MAX_LEN)
            trunc.append(tl >= MAX_LEN)
            if (len(batch_texts) + 1) * max(batch_max, tl) > args.batch_tokens:
                flush()
            batch_texts.append(text)
            batch_ids.append(r["item_id"])
            batch_max = max(batch_max, tl)
        flush()
        pd.DataFrame({"item_id": ids, "score": scores}).to_parquet(
            outdir / f"{args.dataset}_{shard:03d}.parquet", index=False)
        last_shard_dur = time.time() - t0
        done_count += 1
        print(f"shard {shard}: {len(ids)} items in {last_shard_dur:.0f}s "
              f"({len(ids)/last_shard_dur:.1f}/s)", flush=True)
    print(f"done {done_count} shards this run")


if __name__ == "__main__":
    main()
