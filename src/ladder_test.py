"""Paired bootstrap over ladder rungs -> results/ladder.json.

The per-rung intervals in analysis.py are computed independently, so they
overstate the uncertainty of a *difference* between two rungs: every rung is
scored on the same comparisons, and much of the sampling noise is shared. Here
we resample comparisons once and recompute the metric for every rung on that
same resample, which is the paired comparison the scaling claim actually needs.

Two quantities per family and metric:
  delta   the largest rung minus the smallest, with a paired percentile CI
  p_mono  the fraction of resamples in which every consecutive step moves in
          the observed direction, i.e. how fragile the monotone pattern is
"""
import json
import os

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")

from pathlib import Path

import numpy as np
import pandas as pd

import analysis as A

ROOT = Path(__file__).resolve().parents[1]
RNG = np.random.default_rng(0)
N_BOOT = 2000


def load_dr(tag, mp):
    s = A.load_scores(tag, "multipref")
    if s is None:
        return None
    ra = mp["comparison_id"].map(lambda c: s.get(c + "_A"))
    rb = mp["comparison_id"].map(lambda c: s.get(c + "_B"))
    return (rb - ra).to_numpy(dtype=float)


def main():
    mp = pd.read_parquet(ROOT / "data/pairs_multipref.parquet")
    res = json.loads((ROOT / "results/analysis.json").read_text())
    rungs = sorted(res, key=lambda t: (res[t]["family"], res[t]["params_b"]))

    dr = {}
    for t in rungs:
        d = load_dr(t, mp)
        if d is not None and not np.isnan(d).any():
            dr[t] = d
    fams = {}
    for t in dr:
        fams.setdefault(res[t]["family"], []).append(t)
    fams = {f: sorted(v, key=lambda t: res[t]["params_b"])
            for f, v in fams.items() if len(v) >= 2}

    m22 = ((mp["overall_a_votes"] == 2) & (mp["overall_b_votes"] == 2)).to_numpy()
    b3 = (mp["overall_b_votes"] == 3).to_numpy()
    m31 = (((mp["overall_a_votes"] == 3) & (mp["overall_b_votes"] == 1)) |
           ((mp["overall_a_votes"] == 1) & (mp["overall_b_votes"] == 3))).to_numpy()

    def conf22(d, idx):
        v = d[idx][m22[idx]]
        return float(np.mean(np.abs(1 / (1 + np.exp(-v)) - 0.5)))

    def mass31(d, idx):
        sel = idx[m31[idx]]
        p = 1 / (1 + np.exp(-d[sel]))
        return float(np.mean(np.where(b3[sel], p, 1 - p)))

    METRICS = {"conf_on_2v2": conf22, "pmass_majority_3v1": mass31}

    out = {"n_boot": N_BOOT, "families": {}}
    n = len(mp)
    draws = [RNG.integers(0, n, n) for _ in range(N_BOOT)]
    full = np.arange(n)

    for fam, tags in fams.items():
        entry = {"rungs": [{"tag": t, "params_b": res[t]["params_b"]}
                           for t in tags]}
        for name, fn in METRICS.items():
            obs = np.array([fn(dr[t], full) for t in tags])
            step_sign = np.sign(np.diff(obs))
            boots = np.array([[fn(dr[t], idx) for t in tags] for idx in draws])
            deltas = boots[:, -1] - boots[:, 0]
            steps = np.diff(boots, axis=1)
            mono = np.mean(np.all(np.sign(steps) == step_sign, axis=1))
            entry[name] = {
                "obs": [float(x) for x in obs],
                "delta": float(obs[-1] - obs[0]),
                "delta_lo": float(np.quantile(deltas, 0.025)),
                "delta_hi": float(np.quantile(deltas, 0.975)),
                "p_delta_wrong_sign": float(
                    np.mean(deltas <= 0) if obs[-1] > obs[0]
                    else np.mean(deltas >= 0)),
                "frac_monotone": float(mono),
                # paired interval for every consecutive step (camera-ready)
                "steps": [{
                    "from_b": res[tags[i]]["params_b"],
                    "to_b": res[tags[i + 1]]["params_b"],
                    "delta": float(obs[i + 1] - obs[i]),
                    "lo": float(np.quantile(steps[:, i], 0.025)),
                    "hi": float(np.quantile(steps[:, i], 0.975)),
                } for i in range(len(tags) - 1)],
            }
        out["families"][fam] = entry

    path = ROOT / "results/ladder.json"
    path.write_text(json.dumps(out, indent=1))
    for fam, e in out["families"].items():
        sizes = "/".join(str(r["params_b"]) for r in e["rungs"])
        for name in METRICS:
            d = e[name]
            print(f"{fam:9s} {sizes:14s} {name:20s} "
                  f"delta={d['delta']:+.4f} "
                  f"[{d['delta_lo']:+.4f},{d['delta_hi']:+.4f}] "
                  f"p_wrong_sign={d['p_delta_wrong_sign']:.4f} "
                  f"monotone_frac={d['frac_monotone']:.3f}")
    print(f"wrote {path}")


if __name__ == "__main__":
    main()
