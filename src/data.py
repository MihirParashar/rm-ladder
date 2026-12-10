"""Build canonical preference-pair tables from MultiPref and PRISM.

Outputs (data/):
  pairs_multipref.parquet : one row per comparison with per-annotator votes,
                            vote-share strata, expert/crowd split, aspects.
  pairs_prism.parquet     : within-user, same-turn response pairs with the
                            author's score gap and joined demographics.

Deterministic; safe to re-run (overwrites).
"""
import os

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")

import itertools
import json
from pathlib import Path

import pandas as pd
from datasets import load_dataset

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
DATA.mkdir(exist_ok=True)

PREF_TO_SIGNED = {
    "A-is-clearly-better": -2,
    "A-is-slightly-better": -1,
    "Tie": 0,
    "B-is-slightly-better": 1,
    "B-is-clearly-better": 2,
}
ASPECTS = ["overall", "helpful", "truthful", "harmless"]


def build_multipref() -> pd.DataFrame:
    ds = load_dataset("allenai/multipref", split="train")
    rows = []
    for r in ds:
        anns = [("crowd", a) for a in r["normal_worker_annotations"]] + [
            ("expert", a) for a in r["expert_worker_annotations"]
        ]
        row = {
            "comparison_id": r["comparison_id"],
            "prompt": r["text"],
            "completion_a": r["completion_a"],
            "completion_b": r["completion_b"],
            "model_a": r["model_a"],
            "model_b": r["model_b"],
            "category": r["category"],
        }
        for aspect in ASPECTS:
            votes = [PREF_TO_SIGNED[a[f"{aspect}_pref"]] for _, a in anns]
            row[f"{aspect}_votes"] = json.dumps(votes)
            b_votes = sum(1 for v in votes if v > 0)
            a_votes = sum(1 for v in votes if v < 0)
            ties = sum(1 for v in votes if v == 0)
            decisive = a_votes + b_votes
            row[f"{aspect}_a_votes"] = a_votes
            row[f"{aspect}_b_votes"] = b_votes
            row[f"{aspect}_ties"] = ties
            # Vote share for B among decisive votes; None if all ties.
            row[f"{aspect}_b_share"] = b_votes / decisive if decisive else None
            row[f"{aspect}_mean_signed"] = sum(votes) / len(votes)
            # Stratum over the 4 votes (decisive-vote pattern).
            if decisive == 0:
                stratum = "all_tie"
            elif a_votes == 0 or b_votes == 0:
                stratum = f"unanimous_{decisive}"
            else:
                stratum = "contested"
            row[f"{aspect}_stratum"] = stratum
        for grp in ("crowd", "expert"):
            votes = [
                PREF_TO_SIGNED[a["overall_pref"]] for g, a in anns if g == grp
            ]
            row[f"{grp}_mean_signed"] = sum(votes) / len(votes)
        row["evaluators"] = json.dumps([a["evaluator"] for _, a in anns])
        # Expert-vs-crowd conflict: mean signed prefs point in opposite
        # directions with both groups decisive.
        row["expert_crowd_conflict"] = (
            row["crowd_mean_signed"] * row["expert_mean_signed"] < 0
        )
        rows.append(row)
    df = pd.DataFrame(rows)
    df.to_parquet(DATA / "pairs_multipref.parquet", index=False)
    return df


def build_prism(min_gap: int = 5) -> pd.DataFrame:
    ut = load_dataset("HannahRoseKirk/prism-alignment", "utterances", split="train")
    sv = load_dataset("HannahRoseKirk/prism-alignment", "survey", split="train")
    demo_cols = [
        "user_id", "age", "gender", "education", "employment_status",
        "religion", "ethnicity", "location", "english_proficiency",
        "lm_frequency_use", "study_locale",
    ]
    demo = pd.DataFrame(sv)[demo_cols]

    udf = pd.DataFrame(ut)
    # Opening turn only: identical context (just the user prompt), 2-4
    # first-turn responses from different models rated by the same user.
    t0 = udf[udf["turn"] == 0]
    rows = []
    for (conv, inter), g in t0.groupby(["conversation_id", "interaction_id"]):
        g = g.sort_values("score", ascending=False)
        recs = g.to_dict("records")
        for hi, lo in itertools.combinations(recs, 2):
            gap = hi["score"] - lo["score"]
            if gap < min_gap:
                continue
            rows.append({
                "pair_id": f"{inter}_{hi['utterance_id']}_{lo['utterance_id']}",
                "conversation_id": conv,
                "user_id": hi["user_id"],
                "conversation_type": hi["conversation_type"],
                "prompt": hi["user_prompt"],
                "completion_chosen": hi["model_response"],
                "completion_rejected": lo["model_response"],
                "model_chosen": hi["model_name"],
                "model_rejected": lo["model_name"],
                "score_chosen": hi["score"],
                "score_rejected": lo["score"],
                "score_gap": gap,
                "chosen_flag": hi["if_chosen"],
            })
    df = pd.DataFrame(rows).merge(demo, on="user_id", how="left")
    df.to_parquet(DATA / "pairs_prism.parquet", index=False)
    return df


if __name__ == "__main__":
    mp = build_multipref()
    print(f"multipref: {len(mp)} comparisons")
    print(mp["overall_stratum"].value_counts().to_dict())
    print("expert_crowd_conflict:", int(mp["expert_crowd_conflict"].sum()))
    pr = build_prism()
    print(f"prism: {len(pr)} pairs from {pr['user_id'].nunique()} users")
    print(pr["conversation_type"].value_counts().to_dict())
    print(pr["score_gap"].describe().round(1).to_dict())
