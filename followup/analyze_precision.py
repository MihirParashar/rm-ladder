"""Compare fp16 (paper) scores with fp32 / NF4 re-scores on the stratified subset.

Reads paper fp16 scores read-only from the rm-ladder repo; alt-precision scores
from this experiment root. Metrics follow rebuttal_numbers.py definitions:
conf_2v2 = mean |sigma(dr) - 0.5| on 2-2 pairs; mass_3v1 = majority-side mass on
3-1 pairs; T fitted on unanimous four-vote pairs (both precisions alike);
conf_2v2_T = tempered 2-2 confidence. Paired bootstrap (2000) over comparisons.
Usage: python src/analyze_precision.py <rm-ladder root> <precision> [<precision> ...]
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar

ROOT = Path(__file__).resolve().parents[1]
REPO = Path(sys.argv[1])
PRECS = sys.argv[2:]
RNG = np.random.default_rng(0)
NB = 2000
TAGS = {"Q0.6": "Skywork-Reward-V2-Qwen3-0.6B", "Q1.7": "Skywork-Reward-V2-Qwen3-1.7B",
        "L1": "Skywork-Reward-V2-Llama-3.2-1B", "L3": "Skywork-Reward-V2-Llama-3.2-3B",
        "Q4": "Skywork-Reward-V2-Qwen3-4B"}


def conf22_of(d, i):
    return float(np.mean(np.abs(sig(d[i]) - 0.5)))


def sig(x):
    return 1 / (1 + np.exp(-x))


mp = pd.read_parquet(REPO / "data/pairs_multipref.parquet")
av, bv = mp["overall_a_votes"].to_numpy(), mp["overall_b_votes"].to_numpy()
st = mp["overall_stratum"].to_numpy()
m22 = (av == 2) & (bv == 2)
m31 = ((av == 3) & (bv == 1)) | ((av == 1) & (bv == 3))
u4 = st == "unanimous_4"
sub = m22 | m31 | u4
cid = mp["comparison_id"].to_numpy()


def load(d):
    fs = sorted(Path(d).glob("*.parquet"))
    if not fs:
        return None
    return pd.concat([pd.read_parquet(f) for f in fs]).set_index("item_id")["score"]


def dr_of(s):
    ra = pd.Series(cid).map(lambda c: s.get(c + "_A"))
    rb = pd.Series(cid).map(lambda c: s.get(c + "_B"))
    return (rb - ra).to_numpy(dtype=float)


def fitT(d, idx):
    sel = idx[u4[idx]]
    def nll(lt):
        z = d[sel] / np.exp(lt)
        return -float(np.sum(bv[sel] * -np.logaddexp(0, -z) + av[sel] * -np.logaddexp(0, z)))
    return float(np.exp(minimize_scalar(nll, bounds=(-4, 6), method="bounded").x))


def metrics(d, idx, T=None):
    s22, s31 = idx[m22[idx]], idx[m31[idx]]
    p31 = sig(d[s31])
    T = fitT(d, idx) if T is None else T
    return {"conf_2v2": float(np.mean(np.abs(sig(d[s22]) - 0.5))),
            "mass_3v1": float(np.mean(np.where(bv[s31] == 3, p31, 1 - p31))),
            "T_u4": T,
            "conf_2v2_T": float(np.mean(np.abs(sig(d[s22] / T) - 0.5)))}


out = {}
fp16 = {k: dr_of(load(REPO / "results/scores" / t)) for k, t in TAGS.items()}
for prec in PRECS:
    res = {"per_rung": {}, "paired": {}}
    alt = {}
    for k, t in TAGS.items():
        s_alt = load(ROOT / f"results/scores_{prec}" / t)
        if s_alt is None:
            continue
        s16 = load(REPO / "results/scores" / t)
        common = s_alt.index.intersection(s16.index)
        x, y = s16.loc[common].to_numpy(), s_alt.loc[common].to_numpy()
        d_alt = dr_of(s_alt)
        idx = np.flatnonzero(sub & ~np.isnan(d_alt) & ~np.isnan(fp16[k]))
        alt[k] = d_alt
        a16, aal = fp16[k][idx], d_alt[idx]
        res["per_rung"][k] = {
            "n_items": int(len(common)), "n_comparisons": int(len(idx)),
            "item_pearson_r": float(np.corrcoef(x, y)[0, 1]),
            "item_abs_diff_median": float(np.median(np.abs(x - y))),
            "item_abs_diff_max": float(np.max(np.abs(x - y))),
            "dr_abs_diff_median": float(np.median(np.abs(a16 - aal))),
            "dr_sign_flip_frac": float(np.mean(np.sign(a16) != np.sign(aal))),
            "dr_sign_flip_max_absdr_fp16": float(np.max(np.abs(a16[np.sign(a16) != np.sign(aal)]))) if np.any(np.sign(a16) != np.sign(aal)) else 0.0,
            "fp16": metrics(fp16[k], idx), prec: metrics(d_alt, idx)}
        i22 = idx[m22[idx]]
        bs = [conf22_of(d_alt, b) - conf22_of(fp16[k], b)
              for b in (i22[RNG.integers(0, len(i22), len(i22))] for _ in range(NB))]
        res["per_rung"][k]["shift_ci"] = [float(np.quantile(bs, .025)), float(np.quantile(bs, .975))]
        res["per_rung"][k]["n_2v2"] = int(len(i22))
    for lo, hi in [("Q0.6", "Q1.7"), ("L1", "L3")]:
        if lo not in alt or hi not in alt:
            continue
        idx = np.flatnonzero(sub & ~np.isnan(alt[lo]) & ~np.isnan(alt[hi]) & ~np.isnan(fp16[lo]) & ~np.isnan(fp16[hi]))
        T = {(k, p): fitT(src[k], idx) for k in (lo, hi) for p, src in (("fp16", fp16), (prec, alt))}
        def deltas(i):
            r = {}
            for p, src in (("fp16", fp16), (prec, alt)):
                mlo, mhi = metrics(src[lo], i, T[(lo, p)]), metrics(src[hi], i, T[(hi, p)])
                for m in ("conf_2v2", "mass_3v1", "conf_2v2_T"):
                    r[(p, m)] = mhi[m] - mlo[m]
            return r
        obs = deltas(idx)
        boots = [deltas(idx[RNG.integers(0, len(idx), len(idx))]) for _ in range(NB)]
        pr = {}
        for m in ("conf_2v2", "mass_3v1", "conf_2v2_T"):
            e = {}
            for p in ("fp16", prec):
                b = np.array([bb[(p, m)] for bb in boots])
                e[p] = {"delta": obs[(p, m)], "lo": float(np.quantile(b, .025)), "hi": float(np.quantile(b, .975))}
            dd = np.array([bb[(prec, m)] - bb[("fp16", m)] for bb in boots])
            e["alt_minus_fp16"] = {"delta": obs[(prec, m)] - obs[("fp16", m)],
                                   "lo": float(np.quantile(dd, .025)), "hi": float(np.quantile(dd, .975))}
            pr[m] = e
        res["paired"][f"{lo}->{hi}"] = {"n_comparisons": int(len(idx)), **pr}
    if prec == "nf4" and "Q4" in alt:
        s8 = load(REPO / "results/scores/Skywork-Reward-V2-Qwen3-8B-nf4")
        d8 = dr_of(s8)
        i22 = np.flatnonzero(m22 & ~np.isnan(alt["Q4"]) & ~np.isnan(d8))
        bs = [conf22_of(d8, b) - conf22_of(alt["Q4"], b)
              for b in (i22[RNG.integers(0, len(i22), len(i22))] for _ in range(NB))]
        res["nf4_4to8"] = {"n_2v2": int(len(i22)),
                           "delta": conf22_of(d8, i22) - conf22_of(alt["Q4"], i22),
                           "lo": float(np.quantile(bs, .025)), "hi": float(np.quantile(bs, .975))}
    out[prec] = res

(ROOT / "results").mkdir(exist_ok=True)
(ROOT / "results/precision_check.json").write_text(json.dumps(out, indent=1))
for prec, res in out.items():
    print(f"===== {prec} vs fp16 =====")
    for k, e in res["per_rung"].items():
        print(f"{k}: items={e['n_items']} r={e['item_pearson_r']:.6f} |d|med={e['item_abs_diff_median']:.4f} max={e['item_abs_diff_max']:.3f} "
              f"flips={e['dr_sign_flip_frac']*100:.2f}% (max|dr16|={e['dr_sign_flip_max_absdr_fp16']:.3f})")
        print(f"     fp16 {json.dumps({m: round(v, 4) for m, v in e['fp16'].items()})}")
        print(f"     {prec} {json.dumps({m: round(v, 4) for m, v in e[prec].items()})}")
    for pk, e in res["paired"].items():
        print(f"paired {pk} (n={e['n_comparisons']}):")
        for m in ("conf_2v2", "mass_3v1", "conf_2v2_T"):
            f, a, d = e[m]["fp16"], e[m][prec], e[m]["alt_minus_fp16"]
            print(f"   {m:11s} fp16 {f['delta']:+.4f} [{f['lo']:+.4f},{f['hi']:+.4f}]  {prec} {a['delta']:+.4f} [{a['lo']:+.4f},{a['hi']:+.4f}]  diff {d['delta']:+.4f} [{d['lo']:+.4f},{d['hi']:+.4f}]")
