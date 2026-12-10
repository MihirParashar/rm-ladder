"""Temperature control for the concentration result -> results/temperature.json.

The obvious alternative explanation for rising confidence on contested
comparisons is trivial: a larger reward model might simply emit larger reward
gaps everywhere, in which case |p - 0.5| rises without anything changing about
*which* comparisons the model is confident on.

We rule that out by removing the global scale. For each rung we fit a single
temperature T on the UNANIMOUS comparisons only, by maximum likelihood over the
individual human votes, so T absorbs whatever overall gain that rung happens to
use. We then recompute concentration on the CONTESTED comparisons using
sigmoid(dr / T). The fit and the evaluation therefore use disjoint subsets.

If the effect were a scale artifact, temperature-corrected concentration would
be flat across rungs. If it survives, the model is specifically more confident
where the annotators divided.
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


def fit_temperature(dr, a_votes, b_votes):
    """Scalar T maximizing the vote likelihood under sigmoid(dr / T)."""
    from scipy.optimize import minimize_scalar

    def nll(log_t):
        z = dr / np.exp(log_t)
        # stable log sigmoid
        lp = -np.logaddexp(0.0, -z)
        lq = -np.logaddexp(0.0, z)
        return -float(np.sum(b_votes * lp + a_votes * lq))

    r = minimize_scalar(nll, bounds=(-4.0, 6.0), method="bounded")
    return float(np.exp(r.x))


def main():
    mp = pd.read_parquet(ROOT / "data/pairs_multipref.parquet")
    res = json.loads((ROOT / "results/analysis.json").read_text())
    rungs = sorted(res, key=lambda t: (res[t]["family"], res[t]["params_b"]))

    unan = mp["overall_stratum"].str.startswith("unanimous").to_numpy()
    m22 = ((mp["overall_a_votes"] == 2) & (mp["overall_b_votes"] == 2)).to_numpy()
    av = mp["overall_a_votes"].to_numpy(float)
    bv = mp["overall_b_votes"].to_numpy(float)

    out = {}
    for tag in rungs:
        s = A.load_scores(tag, "multipref")
        if s is None:
            continue
        ra = mp["comparison_id"].map(lambda c: s.get(c + "_A"))
        rb = mp["comparison_id"].map(lambda c: s.get(c + "_B"))
        dr = (rb - ra).to_numpy(dtype=float)
        if np.isnan(dr).any():
            continue

        T = fit_temperature(dr[unan], av[unan], bv[unan])
        raw = float(np.mean(np.abs(1 / (1 + np.exp(-dr[m22])) - 0.5)))
        adj = float(np.mean(np.abs(1 / (1 + np.exp(-dr[m22] / T)) - 0.5)))

        v = np.abs(1 / (1 + np.exp(-dr[m22] / T)) - 0.5)
        idx = RNG.integers(0, len(v), size=(N_BOOT, len(v)))
        b = v[idx].mean(axis=1)
        out[tag] = {
            "family": res[tag]["family"], "params_b": res[tag]["params_b"],
            "temperature": T,
            "mean_abs_dr": float(np.mean(np.abs(dr))),
            "conf_2v2_raw": raw,
            "conf_2v2_tempered": adj,
            "lo": float(np.quantile(b, 0.025)),
            "hi": float(np.quantile(b, 0.975)),
        }
        print(f"{tag:32s} T={T:6.3f}  mean|dr|={out[tag]['mean_abs_dr']:6.3f}  "
              f"conf raw={raw:.4f}  tempered={adj:.4f} "
              f"[{out[tag]['lo']:.4f},{out[tag]['hi']:.4f}]")

    # Does the tempered effect still rise within each family? Use the same
    # paired bootstrap as ladder_test.py: resample the contested comparisons
    # once and re-evaluate every rung on that resample, so the shared sampling
    # noise cancels. Temperatures are held at their point estimates because
    # they are fitted on a disjoint and much larger subset.
    fams = {}
    for t, e in out.items():
        fams.setdefault(e["family"], []).append((t, e))
    n22 = int(m22.sum())
    draws = [RNG.integers(0, n22, n22) for _ in range(N_BOOT)]
    verdict = {}
    for f, items in fams.items():
        items.sort(key=lambda te: te[1]["params_b"])
        if len(items) < 2:
            continue
        seq = [e["conf_2v2_tempered"] for _, e in items]
        cols = []
        for tag, e in items:
            s = A.load_scores(tag, "multipref")
            ra = mp["comparison_id"].map(lambda c: s.get(c + "_A"))
            rb = mp["comparison_id"].map(lambda c: s.get(c + "_B"))
            d = (rb - ra).to_numpy(dtype=float)[m22] / e["temperature"]
            cols.append(np.abs(1 / (1 + np.exp(-d)) - 0.5))
        boots = np.array([[c[i].mean() for c in cols] for i in draws])
        deltas = boots[:, -1] - boots[:, 0]
        st = np.diff(boots, axis=1)
        steps = [{"from_b": items[i][1]["params_b"], "to_b": items[i + 1][1]["params_b"],
                  "delta": seq[i + 1] - seq[i],
                  "lo": float(np.quantile(st[:, i], 0.025)),
                  "hi": float(np.quantile(st[:, i], 0.975))}
                 for i in range(len(items) - 1)]
        verdict[f] = {
            "steps": steps,
            "rungs": [e["params_b"] for _, e in items],
            "tempered": seq,
            "delta": seq[-1] - seq[0],
            "delta_lo": float(np.quantile(deltas, 0.025)),
            "delta_hi": float(np.quantile(deltas, 0.975)),
            "frac_positive": float(np.mean(deltas > 0)),
            "monotone_up": all(b > a for a, b in zip(seq, seq[1:])),
            "temperatures": [e["temperature"] for _, e in items],
        }
        v = verdict[f]
        print(f"{f}: tempered delta={v['delta']:+.4f} "
              f"[{v['delta_lo']:+.4f},{v['delta_hi']:+.4f}] "
              f"frac_positive={v['frac_positive']:.3f} "
              f"monotone_up={v['monotone_up']}")

    path = ROOT / "results/temperature.json"
    path.write_text(json.dumps({"rungs": out, "verdict": verdict}, indent=1))
    print(f"wrote {path}")


if __name__ == "__main__":
    main()
