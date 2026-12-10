"""Policy-level normalization check (reviewers Qpug W3/Q2 and 5XZv post-rebuttal point 4).

Question: larger rungs emit a larger global reward gain. Does that gain reach the
policy once the reward goes through the normalizations RLHF pipelines actually use,
and is anything contested-specific left?

Setup. MultiPref has 5,138 prompts with 3-4 distinct candidate responses (from six
different models), all already scored by every rung. For each prompt we compute the
KL-regularized optimum over that candidate set,
    pi*(y) ∝ pi_ref(y) * exp(r~(y) / beta),   pi_ref uniform over the candidates,
under four reward treatments r~:
    raw      r                                  (fixed beta, no normalization)
    temp     r / T_k, T_k fit on unanimous votes (the paper's temperature control)
    whiten   (r - mean) / std over the whole corpus, per rung (PPO-style reward norm)
    group    per-prompt z-score over the candidates (GRPO-style advantage norm)

Metrics (per rung, per treatment):
    pair_2v2  mean |pi*(b)/(pi*(a)+pi*(b)) - 0.5| on comparisons split 2-2
    pair_u4   same on unanimous 4-0 comparisons
    kl_contested / kl_unanimous   mean KL(pi* || pi_ref) over prompts with any 2-2
              comparison / prompts whose comparisons are all unanimous_4
    excess    kl_contested / kl_unanimous (relative commitment on contested prompts)
Ladder steps (adjacent rungs in a family) get prompt-clustered paired bootstrap CIs.

Uses only results/scores and data/; writes followup/policy_check.json.
Run from the repo root: python followup/policy_check.py
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from temperature import fit_temperature  # noqa: E402

RUNGS = [
    ("qwen3", 0.6, "Skywork-Reward-V2-Qwen3-0.6B"),
    ("qwen3", 1.7, "Skywork-Reward-V2-Qwen3-1.7B"),
    ("qwen3", 4.0, "Skywork-Reward-V2-Qwen3-4B"),
    ("qwen3", 8.0, "Skywork-Reward-V2-Qwen3-8B-nf4"),
    ("llama", 1.0, "Skywork-Reward-V2-Llama-3.2-1B"),
    ("llama", 3.0, "Skywork-Reward-V2-Llama-3.2-3B"),
    ("llama", 8.0, "Skywork-Reward-V2-Llama-3.1-8B-nf4"),
]
BETAS = [0.5, 1.0, 2.0]
N_BOOT = 1000
RNG = np.random.default_rng(0)


def load_scores(tag):
    files = sorted((ROOT / "results/scores" / tag).glob("multipref_*.parquet"))
    df = pd.concat([pd.read_parquet(f) for f in files], ignore_index=True)
    return df.set_index("item_id")["score"]


def main():
    mp = pd.read_parquet(ROOT / "data/pairs_multipref.parquet")
    # candidate index: one id per distinct (prompt, completion text)
    cand = pd.concat([
        mp[["prompt", "completion_a"]].rename(columns={"completion_a": "text"}).assign(item=mp.comparison_id + "_A"),
        mp[["prompt", "completion_b"]].rename(columns={"completion_b": "text"}).assign(item=mp.comparison_id + "_B"),
    ], ignore_index=True)
    cand["cid"] = cand.groupby(["prompt", "text"], sort=False).ngroup()
    cand["pid"] = cand.groupby("prompt", sort=False).ngroup()
    cmap = dict(zip(cand.item, cand.cid))
    mp["ca"] = (mp.comparison_id + "_A").map(cmap)
    mp["cb"] = (mp.comparison_id + "_B").map(cmap)
    mp["pid"] = mp.prompt.map(dict(zip(cand.prompt, cand.pid)))
    cpid = cand.drop_duplicates("cid").set_index("cid")["pid"].sort_index().to_numpy()
    ncand = np.bincount(cpid)
    keep_p = ncand >= 3                          # prompts with a real candidate set

    # Qwen3-4B is missing its longest shard; keep only prompts every rung scored in full,
    # so all rungs are compared on the same candidates.
    scores = {tag: load_scores(tag) for _, _, tag in RUNGS}
    have = np.ones(len(mp), bool)
    for s in scores.values():
        have &= (mp.comparison_id + "_A").isin(s.index).to_numpy() & (mp.comparison_id + "_B").isin(s.index).to_numpy()
    full_p = np.ones(len(ncand), bool)
    np.logical_and.at(full_p, mp.pid.to_numpy(), have)
    keep_p &= full_p

    m22 = ((mp.overall_a_votes == 2) & (mp.overall_b_votes == 2)).to_numpy()
    u4 = (mp.overall_stratum == "unanimous_4").to_numpy()
    unan = mp.overall_stratum.str.startswith("unanimous").to_numpy() & keep_p[mp.pid.to_numpy()]
    av, bv = mp.overall_a_votes.to_numpy(float), mp.overall_b_votes.to_numpy(float)
    ppid = mp.pid.to_numpy()
    P = len(ncand)
    contested_p = np.zeros(P, bool); contested_p[ppid[m22]] = True
    allu4_p = np.ones(P, bool)
    np.logical_and.at(allu4_p, ppid, u4)
    contested_p &= keep_p; allu4_p &= keep_p
    pair_ok = keep_p[ppid]

    out = {"n_prompts": int(keep_p.sum()), "n_contested_prompts": int(contested_p.sum()),
           "n_unanimous_prompts": int(allu4_p.sum()), "n_pairs_2v2": int((m22 & pair_ok).sum()),
           "n_pairs_u4": int((u4 & pair_ok).sum()), "rungs": {}, "steps": {}}
    per = {}
    for fam, size, tag in RUNGS:
        s = scores[tag]
        ra = (mp.comparison_id + "_A").map(s).to_numpy(float)
        rb = (mp.comparison_id + "_B").map(s).to_numpy(float)
        assert not np.isnan(ra[pair_ok]).any() and not np.isnan(rb[pair_ok]).any(), tag
        ra, rb = np.nan_to_num(ra), np.nan_to_num(rb)    # dropped prompts only; never enter a metric
        r = np.zeros(cand.cid.max() + 1)
        r[mp.ca.to_numpy()] = ra; r[mp.cb.to_numpy()] = rb   # identical text -> identical input; last write wins
        T = fit_temperature((rb - ra)[unan], av[unan], bv[unan])
        mu_p = np.bincount(cpid, r) / ncand
        sd_p = np.sqrt(np.maximum(np.bincount(cpid, r ** 2) / ncand - mu_p ** 2, 1e-12))
        kc = keep_p[cpid]
        treat = {
            "raw": r,
            "temp": r / T,
            "whiten": (r - r[kc].mean()) / r[kc].std(),
            "group": (r - mu_p[cpid]) / sd_p[cpid],
        }
        per[tag] = {}
        out["rungs"][tag] = {"family": fam, "params_b": size, "T": T, "reward_std": float(r[kc].std())}
        for name, rt in treat.items():
            for beta in BETAS:
                z = rt / beta
                zmax = np.maximum.reduceat(z[np.argsort(cpid, kind="stable")], np.r_[0, np.cumsum(ncand)[:-1]])
                e = np.exp(z - zmax[cpid])
                Z = np.bincount(cpid, e)
                pi = e / Z[cpid]
                kl = np.bincount(cpid, pi * np.log(np.maximum(pi * ncand[cpid], 1e-300)))   # KL to uniform
                dz = z[mp.cb.to_numpy()] - z[mp.ca.to_numpy()]
                pair = np.abs(1 / (1 + np.exp(-dz)) - 0.5)
                per[tag][(name, beta)] = (pair, kl)
                out["rungs"][tag][f"{name}_b{beta}"] = {
                    "pair_2v2": float(pair[m22 & pair_ok].mean()),
                    "pair_u4": float(pair[u4 & pair_ok].mean()),
                    "kl_contested": float(kl[contested_p].mean()),
                    "kl_unanimous": float(kl[allu4_p].mean()),
                    "excess": float(kl[contested_p].mean() / kl[allu4_p].mean()),
                }

    # prompt-clustered paired bootstrap for adjacent ladder steps
    pids = np.flatnonzero(keep_p)
    boot = RNG.choice(pids, size=(N_BOOT, len(pids)), replace=True)
    wP = np.stack([np.bincount(b, minlength=P) for b in boot])        # (N_BOOT, P) multiplicities
    w22 = wP[:, ppid] * (m22 & pair_ok)                                 # per-pair weights
    wc = wP * contested_p; wu = wP * allu4_p
    for fam in ("qwen3", "llama"):
        tags = [t for f, _, t in RUNGS if f == fam]
        for lo, hi in list(zip(tags[:-1], tags[1:])) + [(tags[0], tags[-1])]:
            key = f"{lo.split('V2-')[1]}->{hi.split('V2-')[1]}"
            out["steps"][key] = {}
            for name in ("raw", "temp", "whiten", "group"):
                for beta in BETAS:
                    (p0, k0), (p1, k1) = per[lo][(name, beta)], per[hi][(name, beta)]
                    d_pair = (w22 @ (p1 - p0)) / w22.sum(1)
                    ex0 = (wc @ k0 / wc.sum(1)) / (wu @ k0 / wu.sum(1))
                    ex1 = (wc @ k1 / wc.sum(1)) / (wu @ k1 / wu.sum(1))
                    pt_pair = float((p1 - p0)[m22 & pair_ok].mean())
                    pt_ex = out["rungs"][hi][f"{name}_b{beta}"]["excess"] - out["rungs"][lo][f"{name}_b{beta}"]["excess"]
                    out["steps"][key][f"{name}_b{beta}"] = {
                        "d_pair_2v2": [pt_pair, *np.quantile(d_pair, [0.025, 0.975]).tolist()],
                        "d_excess": [float(pt_ex), *np.quantile(ex1 - ex0, [0.025, 0.975]).tolist()],
                    }

    (ROOT / "followup").mkdir(exist_ok=True)
    (ROOT / "followup/policy_check.json").write_text(json.dumps(out, indent=1))
    print({k: v for k, v in out.items() if k.startswith("n_")})
    print("\nbeta=1 per rung: pair_2v2 | KL contested / unanimous | excess")
    for _, _, tag in RUNGS:
        row = out["rungs"][tag]
        cells = []
        for name in ("raw", "temp", "whiten", "group"):
            m = row[f"{name}_b1.0"]
            cells.append(f"{name}: {m['pair_2v2']:.3f} | {m['kl_contested']:.3f}/{m['kl_unanimous']:.3f} | {m['excess']:.3f}")
        print(tag.split("V2-")[1].ljust(16), "  ".join(cells))
    print("\nbeta=1 ladder steps: d pair_2v2 [CI]   d excess [CI]")
    for key, d in out["steps"].items():
        print(key)
        for name in ("raw", "temp", "whiten", "group"):
            a, b = d[f"{name}_b1.0"]["d_pair_2v2"], d[f"{name}_b1.0"]["d_excess"]
            print(f"   {name:7s} {a[0]:+.4f} [{a[1]:+.4f}, {a[2]:+.4f}]   {b[0]:+.4f} [{b[1]:+.4f}, {b[2]:+.4f}]")


if __name__ == "__main__":
    main()
