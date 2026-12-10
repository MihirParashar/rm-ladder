"""Extra inline numbers for the camera-ready -> paper/numbers_cr.tex.

Complements src/maketable.py (paper/numbers.tex, which defines \\val). Reads
results/analysis.json, results/ladder.json, results/temperature.json,
followup/policy_check.json, followup/oracle_bound.json and
results/precision_check.json. A missing input leaves its macros undefined, which
prints a visible ??name?? in the PDF.
Run from the repo root: python followup/cr_numbers.py
"""
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
v = {}


def load(p):
    p = ROOT / p
    return json.loads(p.read_text()) if p.exists() else None


def f3(x):
    return f"{x:.3f}"


def s3(x):
    return f"{x:+.3f}"


def _c(x):
    # values that round to zero keep their sign at 4 decimals (e.g. -0.0004), never "-0.000"
    return f"{x:+.4f}" if 0 < abs(x) < 0.0005 else f"{x:+.3f}"


def ci(lo, hi):
    return f"[{_c(lo)}, {_c(hi)}]"


A = load("results/analysis.json")
mp_rungs = {t: e for t, e in A.items() if e.get("multipref")}


def rng(path, digits=2, src=None):
    vals = []
    for t, e in (src or mp_rungs).items():
        x = e
        for k in path:
            x = x.get(k) if isinstance(x, dict) else None
        if x is None:
            continue
        vals.append(x["mean"] if isinstance(x, dict) else x)
    return (f"{min(vals):.{digits}f}", f"{max(vals):.{digits}f}") if vals else ("--", "--")


for key, path in [("unan", ["multipref", "acc_majority_unanimous_4"]),
                  ("acc", ["multipref", "acc_majority_contested"]),
                  ("expert", ["multipref", "side_expert_in_conflict"]),
                  ("helpful", ["multipref", "side_helpful_in_tension"]),
                  ("intercept", ["multipref", "calib_intercept"]),
                  ("auc", ["multipref", "auc_flag_disagreement"]),
                  ("conf", ["multipref", "conf_on_2v2"])]:
    v[f"{key}min"], v[f"{key}max"] = rng(path)
v["prismmin"], v["prismmax"] = rng(["prism", "acc_user_pref"])
v["nprismrungs"] = str(sum(1 for e in A.values() if e.get("prism")))
# every rung's expert-siding interval covers 0.5?
cov = [e["multipref"]["side_expert_in_conflict"] for e in mp_rungs.values()]
v["expertallcover"] = "yes" if all(c["lo"] <= 0.5 <= c["hi"] for c in cov) else "NO"

L = load("results/ladder.json")
if L:
    for fam, short in [("qwen3", "Q"), ("llama", "L")]:
        e = L["families"].get(fam)
        if not e or "steps" not in e["conf_on_2v2"]:
            continue
        for i, st in enumerate(e["conf_on_2v2"]["steps"]):
            n = "ABC"[i]
            v[f"{short}s{n}"] = s3(st["delta"])
            v[f"{short}s{n}ci"] = ci(st["lo"], st["hi"])
        v[f"{short}nrung"] = str(len(e["rungs"]))

T = load("results/temperature.json")
if T:
    tc = [e["conf_2v2_tempered"] for e in T["rungs"].values()]
    v["tconfmin"], v["tconfmax"] = f"{min(tc):.2f}", f"{max(tc):.2f}"
    for fam, short in [("qwen3", "Q"), ("llama", "L")]:
        w = T["verdict"].get(fam)
        if not w or "steps" not in w:
            continue
        for i, st in enumerate(w["steps"]):
            n = "ABC"[i]
            v[f"{short}ts{n}"] = s3(st["delta"])
            v[f"{short}ts{n}ci"] = ci(st["lo"], st["hi"])

P = load("followup/policy_check.json")
if P:
    v["polprompts"] = f"{P['n_prompts']:,}"
    for key, short in [("Qwen3-0.6B->Qwen3-8B-nf4", "PQ"), ("Llama-3.2-1B->Llama-3.1-8B-nf4", "PL"),
                       ("Qwen3-0.6B->Qwen3-1.7B", "PQa")]:
        st = P["steps"].get(key)
        if not st:
            continue
        for tr in ("raw", "temp", "whiten", "group"):
            d = st[f"{tr}_b1.0"]["d_pair_2v2"]
            v[f"{short}{tr}"] = s3(d[0])
            v[f"{short}{tr}ci"] = ci(d[1], d[2])

O = load("followup/oracle_bound.json")
if O:
    v["oracle"] = f"{O['oracle_conf_2v2']:.2f}"
    v["nfourvote"] = f"{O['n_four_vote']:,}"

PC = load("results/precision_check.json")
if PC:
    if "fp32" in PC:
        r = PC["fp32"]["per_rung"]
        # truncate, so 0.999998 prints as 0.99999 rather than rounding up to 1.00000
        v["fpminr"] = f"{int(min(e['item_pearson_r'] for e in r.values()) * 1e5) / 1e5:.5f}"
        v["fpflip"] = f"{100 * max(e['dr_sign_flip_frac'] for e in r.values()):.2f}"
        v["fpflipdr"] = f"{max(e['dr_sign_flip_max_absdr_fp16'] for e in r.values()):.2f}"
        v["fpconfdiff"] = f"{max(abs(e['fp32']['conf_2v2'] - e['fp16']['conf_2v2']) for e in r.values()):.4f}"
        st = PC["fp32"]["paired"].get("Q0.6->Q1.7")
        if st:
            d = st["conf_2v2"]["alt_minus_fp16"]
            v["fpstep"] = f"{d['delta']:+.4f}"
            v["fpstepci"] = f"[{d['lo']:+.4f}, {d['hi']:+.4f}]".replace("-0.0000", "0.0000")
    if "nf4" in PC:
        r = PC["nf4"]["per_rung"]
        for k, short in [("Q0.6", "nfQa"), ("Q4", "nfQc")]:
            if k in r:
                d = r[k]
                v[short] = s3(d["nf4"]["conf_2v2"] - d["fp16"]["conf_2v2"])
                if "shift_ci" in d:
                    v[short + "ci"] = ci(*d["shift_ci"])
        st = PC["nf4"].get("nf4_4to8")
        if st:
            v["nfstep"] = s3(st["delta"])
            v["nfstepci"] = ci(st["lo"], st["hi"])

# typeset negatives with a math minus (a text hyphen is too short and allows a break after "[-")
body = "\n".join(r"\expandafter\def\csname VAL@%s\endcsname{%s}" % (k, re.sub(r"-(?=\d)", "$-$", s))
                 for k, s in v.items())
(ROOT / "paper/numbers_cr.tex").write_text("%% Auto-generated by followup/cr_numbers.py. Do not edit.\n" + body + "\n")
for k in sorted(v):
    print(f"  {k:14s} {v[k]}")
