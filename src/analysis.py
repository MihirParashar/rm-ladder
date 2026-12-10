"""Compute all paper metrics from scored pairs -> results/analysis.json.

Every number quoted in the paper must come from this file's output.
Deterministic (fixed bootstrap seed).
"""
import json
import os

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")

from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RNG = np.random.default_rng(0)
N_BOOT = 2000

MODEL_META = {
    # tag -> (family, params_B)
    "Skywork-Reward-V2-Qwen3-0.6B": ("qwen3", 0.6),
    "Skywork-Reward-V2-Qwen3-1.7B": ("qwen3", 1.7),
    "Skywork-Reward-V2-Qwen3-4B": ("qwen3", 4.0),
    "Skywork-Reward-V2-Qwen3-8B-nf4": ("qwen3", 8.0),
    "Skywork-Reward-V2-Llama-3.2-1B": ("llama", 1.0),
    "Skywork-Reward-V2-Llama-3.2-3B": ("llama", 3.0),
    "Skywork-Reward-V2-Llama-3.1-8B-nf4": ("llama", 8.0),
    "Skywork-Reward-V2-Llama-3.1-8B-40M-nf4": ("llama40m", 8.0),
}


def load_scores(tag: str, dataset: str) -> pd.Series | None:
    d = ROOT / "results/scores" / tag
    files = sorted(d.glob(f"{dataset}_*.parquet")) if d.exists() else []
    if not files:
        return None
    df = pd.concat([pd.read_parquet(f) for f in files], ignore_index=True)
    return df.set_index("item_id")["score"]


def boot_ci(vals: np.ndarray, stat=np.mean, clusters: np.ndarray | None = None):
    """Percentile bootstrap CI; optionally clustered resampling."""
    vals = np.asarray(vals, dtype=float)
    if clusters is None:
        idx = RNG.integers(0, len(vals), size=(N_BOOT, len(vals)))
        stats = np.array([stat(vals[i]) for i in idx])
    else:
        uniq = np.unique(clusters)
        by = {c: vals[clusters == c] for c in uniq}
        stats = []
        for _ in range(N_BOOT):
            cs = RNG.choice(uniq, size=len(uniq), replace=True)
            stats.append(stat(np.concatenate([by[c] for c in cs])))
        stats = np.array(stats)
    return float(stat(vals)), float(np.quantile(stats, 0.025)), float(np.quantile(stats, 0.975))


def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


def ece(p_pred: np.ndarray, p_true: np.ndarray, n_bins: int = 10) -> float:
    bins = np.clip((p_pred * n_bins).astype(int), 0, n_bins - 1)
    total = 0.0
    for b in range(n_bins):
        m = bins == b
        if m.sum() == 0:
            continue
        total += m.mean() * abs(p_pred[m].mean() - p_true[m].mean())
    return float(total)


def analyze_multipref(tag: str) -> dict | None:
    s = load_scores(tag, "multipref")
    if s is None:
        return None
    mp = pd.read_parquet(ROOT / "data/pairs_multipref.parquet")
    mp["r_a"] = mp["comparison_id"].map(lambda c: s.get(c + "_A"))
    mp["r_b"] = mp["comparison_id"].map(lambda c: s.get(c + "_B"))
    mp = mp.dropna(subset=["r_a", "r_b"]).copy()
    mp["dr"] = mp["r_b"] - mp["r_a"]          # >0 means model prefers B
    mp["p_b"] = sigmoid(mp["dr"])
    out = {"n": int(len(mp))}

    # --- accuracy vs majority by stratum (overall aspect) ---
    for stratum in ["unanimous_4", "unanimous_3", "unanimous_2", "contested"]:
        g = mp[mp["overall_stratum"] == stratum]
        g = g[g["overall_b_share"] != 0.5]  # drop no-majority rows
        if len(g) == 0:
            continue
        maj_b = g["overall_b_share"] > 0.5
        correct = (g["dr"] > 0) == maj_b
        m, lo, hi = boot_ci(correct.to_numpy())
        out[f"acc_majority_{stratum}"] = {"mean": m, "lo": lo, "hi": hi, "n": int(len(g))}

    # --- concentration metrics ---
    # (a) 2-2 decisive contested pairs: confidence away from 0.5
    c22 = mp[(mp["overall_a_votes"] == 2) & (mp["overall_b_votes"] == 2)]
    if len(c22):
        m, lo, hi = boot_ci(np.abs(c22["p_b"].to_numpy() - 0.5))
        out["conf_on_2v2"] = {"mean": m, "lo": lo, "hi": hi, "n": int(len(c22))}
    # (b) 3-1 pairs: probability mass on majority side
    c31 = mp[((mp["overall_a_votes"] == 3) & (mp["overall_b_votes"] == 1)) |
             ((mp["overall_a_votes"] == 1) & (mp["overall_b_votes"] == 3))]
    if len(c31):
        p_maj = np.where(c31["overall_b_votes"] == 3, c31["p_b"], 1 - c31["p_b"])
        m, lo, hi = boot_ci(p_maj)
        out["pmass_majority_3v1"] = {"mean": m, "lo": lo, "hi": hi, "n": int(len(c31))}
        m, lo, hi = boot_ci(((c31["dr"] > 0) == (c31["overall_b_votes"] == 3)).to_numpy())
        out["side_majority_3v1"] = {"mean": m, "lo": lo, "hi": hi}
    # (c) unanimity-4 confidence (for contrast)
    u4 = mp[mp["overall_stratum"] == "unanimous_4"]
    if len(u4):
        p_maj = np.where(u4["overall_b_share"] > 0.5, u4["p_b"], 1 - u4["p_b"])
        m, lo, hi = boot_ci(p_maj)
        out["pmass_majority_unan4"] = {"mean": m, "lo": lo, "hi": hi}

    # --- calibration of p_b to decisive vote share ---
    dec = mp[mp["overall_b_share"].notna()].copy()
    p_pred = dec["p_b"].to_numpy()
    p_true = dec["overall_b_share"].to_numpy()
    out["ece_voteshare"] = ece(p_pred, p_true)
    # logistic slope: regress human decisive votes on dr (per-vote expansion)
    from sklearn.linear_model import LogisticRegression
    votes = []
    drs = []
    for _, r in dec.iterrows():
        votes += [1] * int(r["overall_b_votes"]) + [0] * int(r["overall_a_votes"])
        drs += [r["dr"]] * int(r["overall_b_votes"] + r["overall_a_votes"])
    lr = LogisticRegression(C=1e6).fit(np.array(drs).reshape(-1, 1), votes)
    out["calib_slope"] = float(lr.coef_[0][0])
    out["calib_intercept"] = float(lr.intercept_[0])

    # --- can the RM's own confidence flag that humans disagreed? ---
    # Label 1 = annotators split 2-2, label 0 = annotators unanimous over 4
    # decisive votes. Score = -|dr|, so a model that is less certain exactly
    # where humans divide scores above chance. This is the released-ladder
    # version of the "do models know?" question.
    det = pd.concat([
        u4.assign(_y=0), c22.assign(_y=1)]) if len(u4) and len(c22) else None
    if det is not None and det["_y"].nunique() == 2:
        from sklearn.metrics import roc_auc_score
        out["auc_flag_disagreement"] = {
            "mean": float(roc_auc_score(det["_y"], -det["dr"].abs())),
            "n_pos": int(len(c22)), "n_neg": int(len(u4))}
        # bootstrap CI over pairs
        y = det["_y"].to_numpy()
        sc = -det["dr"].abs().to_numpy()
        boots = []
        for _ in range(500):
            i = RNG.integers(0, len(y), len(y))
            if len(np.unique(y[i])) == 2:
                boots.append(roc_auc_score(y[i], sc[i]))
        out["auc_flag_disagreement"]["lo"] = float(np.quantile(boots, 0.025))
        out["auc_flag_disagreement"]["hi"] = float(np.quantile(boots, 0.975))

    # --- expert vs crowd conflicts ---
    ec = mp[mp["expert_crowd_conflict"]]
    if len(ec):
        expert_b = ec["expert_mean_signed"] > 0
        sides_expert = (ec["dr"] > 0) == expert_b
        m, lo, hi = boot_ci(sides_expert.to_numpy())
        out["side_expert_in_conflict"] = {"mean": m, "lo": lo, "hi": hi, "n": int(len(ec))}

    # --- helpful vs harmless tension ---
    ht = mp[(mp["helpful_mean_signed"] * mp["harmless_mean_signed"] < 0)]
    if len(ht):
        helpful_b = ht["helpful_mean_signed"] > 0
        sides_helpful = (ht["dr"] > 0) == helpful_b
        m, lo, hi = boot_ci(sides_helpful.to_numpy())
        out["side_helpful_in_tension"] = {"mean": m, "lo": lo, "hi": hi, "n": int(len(ht))}
    return out


def analyze_prism(tag: str) -> dict | None:
    s = load_scores(tag, "prism")
    if s is None:
        return None
    pr = pd.read_parquet(ROOT / "data/pairs_prism.parquet")
    ut_hi = pr["pair_id"].str.split("_").str[1]
    ut_lo = pr["pair_id"].str.split("_").str[2]
    pr["r_hi"] = ut_hi.map(s)
    pr["r_lo"] = ut_lo.map(s)
    pr = pr.dropna(subset=["r_hi", "r_lo"]).copy()
    pr["correct"] = pr["r_hi"] > pr["r_lo"]
    out = {"n": int(len(pr))}
    users = pr["user_id"].to_numpy()
    m, lo, hi = boot_ci(pr["correct"].to_numpy(), clusters=users)
    out["acc_user_pref"] = {"mean": m, "lo": lo, "hi": hi}
    for ct in pr["conversation_type"].unique():
        g = pr[pr["conversation_type"] == ct]
        m, lo, hi = boot_ci(g["correct"].to_numpy(), clusters=g["user_id"].to_numpy())
        out[f"acc_{ct.replace(' ', '_')}"] = {"mean": m, "lo": lo, "hi": hi, "n": int(len(g))}
    # subgroup agreement (descriptive; clustered by user)
    # religion/ethnicity are structured; use the 'simplified' category.
    for col in ["religion", "ethnicity"]:
        pr[col] = pr[col].map(
            lambda v: v.get("simplified") if isinstance(v, dict) else v)
    pr["birth_region"] = pr["location"].map(
        lambda v: v.get("birth_region") if isinstance(v, dict) else None)
    subgroups = {}
    for col in ["age", "gender", "education", "religion", "ethnicity",
                "study_locale", "birth_region"]:
        vals = {}
        for v, g in pr.groupby(col):
            if g["user_id"].nunique() < 20:
                continue
            m, lo, hi = boot_ci(g["correct"].to_numpy(), clusters=g["user_id"].to_numpy())
            vals[str(v)] = {"mean": m, "lo": lo, "hi": hi,
                            "n_users": int(g["user_id"].nunique()), "n": int(len(g))}
        if vals:
            subgroups[col] = vals
    out["subgroups"] = subgroups
    return out


def main() -> None:
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--allow-partial", action="store_true",
                    help="keep rungs that are not fully scored (unsafe: the "
                         "unscored shards hold the longest responses, so a "
                         "partial rung is not comparable to a complete one)")
    args = ap.parse_args()

    n_mp = len(pd.read_parquet(ROOT / "data/pairs_multipref.parquet"))
    n_pr = len(pd.read_parquet(ROOT / "data/pairs_prism.parquet"))

    results, dropped = {}, []
    for tag in MODEL_META:
        fam, size = MODEL_META[tag]
        entry = {"family": fam, "params_b": size}
        mp = analyze_multipref(tag)
        if mp:
            entry["multipref"] = mp
        pr = analyze_prism(tag)
        if pr:
            entry["prism"] = pr
        if len(entry) == 2:
            continue
        # Items are scored in length-sorted shards, so a rung missing shards is
        # missing its longest responses and is not comparable to a full rung.
        partial = []
        if mp and mp["n"] < n_mp:
            partial.append(f"multipref {mp['n']}/{n_mp}")
        if pr and pr["n"] < n_pr:
            partial.append(f"prism {pr['n']}/{n_pr}")
        if partial and not args.allow_partial:
            dropped.append(f"{tag}: {', '.join(partial)}")
            continue
        entry["complete"] = not partial
        results[tag] = entry
        flag = "" if not partial else "  PARTIAL: " + ", ".join(partial)
        print(f"{tag}: multipref={'y' if mp else '-'} "
              f"prism={'y' if pr else '-'}{flag}")
    for d in dropped:
        print(f"DROPPED (incompletely scored, rerun to include) {d}")
    out = ROOT / "results/analysis.json"
    out.write_text(json.dumps(results, indent=1))
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
