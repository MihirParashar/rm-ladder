"""Re-score a stratified MultiPref subset at a chosen precision.

Same item construction, chat template, MAX_LEN and truncation as src/score.py
(the paper's scorer); only the weight/compute precision changes.

Usage:
  python src/score_subset.py --model Skywork/Skywork-Reward-V2-Qwen3-0.6B \
      --precision fp32 --strata 2v2,3v1,u4
Writes results/scores_<precision>/<tag>/multipref_subset_<k>.parquet in
chunks of CHUNK items (resumable: existing chunks are skipped).
"""
import argparse
import os
import time
from pathlib import Path

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
# transformers 5.x threaded weight loading hangs on this machine for fp16 loads
os.environ.setdefault("HF_DEACTIVATE_ASYNC_LOAD", "1")

import numpy as np
import pandas as pd
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

ROOT = Path(__file__).resolve().parents[1]
MAX_LEN = 2048
CHUNK = 1000


def subset_items(strata):
    mp = pd.read_parquet(ROOT / "data/pairs_multipref.parquet")
    av, bv = mp["overall_a_votes"].to_numpy(), mp["overall_b_votes"].to_numpy()
    st = mp["overall_stratum"].to_numpy()
    masks = {
        "2v2": (av == 2) & (bv == 2),
        "3v1": ((av == 3) & (bv == 1)) | ((av == 1) & (bv == 3)),
        "u4": st == "unanimous_4",
    }
    sel = np.zeros(len(mp), bool)
    for s in strata:
        sel |= masks[s]
    df = mp[sel]
    a = df[["comparison_id", "prompt", "completion_a"]].rename(columns={"completion_a": "response"})
    a["item_id"] = a["comparison_id"] + "_A"
    b = df[["comparison_id", "prompt", "completion_b"]].rename(columns={"completion_b": "response"})
    b["item_id"] = b["comparison_id"] + "_B"
    out = pd.concat([a, b], ignore_index=True)[["item_id", "prompt", "response"]]
    out = out.assign(_len=out["prompt"].str.len() + out["response"].str.len())
    out = out.sort_values(["_len", "item_id"], kind="stable").drop(columns="_len")
    return out.reset_index(drop=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--precision", required=True, choices=["fp32", "fp16", "nf4"])
    ap.add_argument("--strata", default="2v2,3v1,u4")
    ap.add_argument("--batch-tokens", type=int, default=8192)
    ap.add_argument("--max-items", type=int, default=None)
    args = ap.parse_args()

    tag = args.model.split("/")[-1]
    outdir = ROOT / f"results/scores_{args.precision}" / tag
    outdir.mkdir(parents=True, exist_ok=True)
    items = subset_items(args.strata.split(","))
    if args.max_items:
        items = items.iloc[: args.max_items]
    n_chunks = (len(items) + CHUNK - 1) // CHUNK
    todo = [k for k in range(n_chunks) if not (outdir / f"multipref_subset_{k:03d}.parquet").exists()]
    print(f"[{tag} {args.precision}] {len(items)} items, {len(todo)}/{n_chunks} chunks to do", flush=True)
    if not todo:
        return

    tok = AutoTokenizer.from_pretrained(args.model)
    if args.precision == "fp32":
        kw = dict(dtype=torch.float32, device_map="cuda", num_labels=1)
    elif args.precision == "fp16":
        kw = dict(dtype=torch.float16, device_map="cuda", num_labels=1)
    else:
        from transformers import BitsAndBytesConfig
        kw = dict(device_map="cuda", num_labels=1, quantization_config=BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=torch.float16))
    model = AutoModelForSequenceClassification.from_pretrained(args.model, **kw)
    model.eval()

    for k in todo:
        t0 = time.time()
        chunk = items.iloc[k * CHUNK:(k + 1) * CHUNK]
        ids, scores = [], []
        bt, bi, bmax = [], [], 0

        def flush():
            nonlocal bt, bi, bmax
            if not bt:
                return
            enc = tok(bt, return_tensors="pt", padding=True, truncation=True, max_length=MAX_LEN).to("cuda")
            with torch.no_grad():
                logits = model(**enc).logits[:, 0].float().cpu().tolist()
            ids.extend(bi)
            scores.extend(logits)
            bt, bi, bmax = [], [], 0

        for _, r in chunk.iterrows():
            conv = [{"role": "user", "content": r["prompt"]}, {"role": "assistant", "content": r["response"]}]
            text = tok.apply_chat_template(conv, tokenize=False)
            tl = min(len(tok(text)["input_ids"]), MAX_LEN)
            if (len(bt) + 1) * max(bmax, tl) > args.batch_tokens:
                flush()
            bt.append(text)
            bi.append(r["item_id"])
            bmax = max(bmax, tl)
        flush()
        pd.DataFrame({"item_id": ids, "score": scores}).to_parquet(outdir / f"multipref_subset_{k:03d}.parquet", index=False)
        dt = time.time() - t0
        print(f"chunk {k}: {len(ids)} items in {dt:.0f}s ({len(ids)/dt:.1f}/s)", flush=True)
    print("done", flush=True)


if __name__ == "__main__":
    main()
