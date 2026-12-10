"""Oracle reference for confidence on balanced panels (reviewer Qpug, 2-2 splits).

A 2-2 panel is a balanced observed vote, not a known population preference q = 0.5.
Fit a symmetric beta-binomial (four decisive votes, q ~ Beta(a, a)) to the observed
frequencies of 4-0, 3-1 and 2-2 splits, then compute what a model that knew each
comparison's q would score on 2-2 panels: E[|q - 0.5| | 2-2] under Beta(a + 2, a + 2).

Writes followup/oracle_bound.json. Run from the repo root.
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import integrate, optimize, stats
from scipy.special import betaln, comb

ROOT = Path(__file__).resolve().parents[1]


def main():
    mp = pd.read_parquet(ROOT / "data/pairs_multipref.parquet")
    av, bv = mp["overall_a_votes"].to_numpy(), mp["overall_b_votes"].to_numpy()
    four = (av + bv) == 4
    k = np.minimum(av[four], bv[four])           # folded: 0 = 4-0, 1 = 3-1, 2 = 2-2
    counts = np.bincount(k, minlength=3)

    def folded_pmf(a):
        pk = np.array([comb(4, j) * np.exp(betaln(j + a, 4 - j + a) - betaln(a, a)) for j in range(5)])
        return np.array([pk[0] + pk[4], pk[1] + pk[3], pk[2]])

    def nll(log_a):
        return -float(np.sum(counts * np.log(folded_pmf(np.exp(log_a)))))

    r = optimize.minimize_scalar(nll, bounds=(-8, 8), method="bounded")
    a = float(np.exp(r.x))
    post = stats.beta(a + 2, a + 2)
    oracle = integrate.quad(lambda q: abs(q - 0.5) * post.pdf(q), 0, 1)[0]
    out = {"n_four_vote": int(four.sum()), "counts_40_31_22": counts.tolist(),
           "observed_freq": (counts / counts.sum()).tolist(),
           "fitted_freq": folded_pmf(a).tolist(), "alpha": a,
           "oracle_conf_2v2": float(oracle)}
    (ROOT / "followup/oracle_bound.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
