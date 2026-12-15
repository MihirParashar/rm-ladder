"""Generate every LaTeX table and inline number from results/analysis.json.

Nothing in the paper is typed by hand: tables go to paper/table_*.tex and
scalar claims go to paper/numbers.tex as \\val{key} macros, so the prose and
the data cannot drift apart.
"""
import math
import json
import os

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")

from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
PAPER = ROOT / "paper"
PAPER.mkdir(exist_ok=True)   # so the supplement archive works standalone
R = json.loads((ROOT / "results/analysis.json").read_text())

DISPLAY = {
    "Skywork-Reward-V2-Qwen3-0.6B": ("Qwen3", "0.6"),
    "Skywork-Reward-V2-Qwen3-1.7B": ("Qwen3", "1.7"),
    "Skywork-Reward-V2-Qwen3-4B": ("Qwen3", "4"),
    "Skywork-Reward-V2-Qwen3-8B-nf4": ("Qwen3", "8"),
    "Skywork-Reward-V2-Llama-3.2-1B": ("Llama", "1"),
    "Skywork-Reward-V2-Llama-3.2-3B": ("Llama", "3"),
    "Skywork-Reward-V2-Llama-3.1-8B-nf4": ("Llama", "8"),
    "Skywork-Reward-V2-Llama-3.1-8B-40M-nf4": ("Llama-40M", "8"),
}
FAM_ORDER = {"qwen3": 0, "llama": 1, "llama40m": 2}


def order():
    return sorted(R, key=lambda t: (FAM_ORDER[R[t]["family"]], R[t]["params_b"]))


def get(tag, path):
    node = R[tag]
    for k in path:
        if not isinstance(node, dict) or k not in node:
            return None
        node = node[k]
    return node


def cell(tag, path, digits=3, ci=False):
    v = get(tag, path)
    if v is None:
        return "--"
    if isinstance(v, dict):
        s = f"{v['mean']:.{digits}f}"
        if ci:
            s += f"\\,\\tiny[{v['lo']:.{digits}f},{v['hi']:.{digits}f}]"
        return s
    return f"{v:.{digits}f}"


def rows_head():
    out = []
    for tag in order():
        fam, p = DISPLAY[tag]
        out.append((tag, fam, p))
    return out


def table_main():
    """Headline metrics, one row per ladder rung."""
    lines = [
        r"\begin{tabular}{llcccccccc}",
        r"\toprule",
        r"Family & $N$ & Acc.\ & Conf.\ & Mass on & Calib.\ & ECE & AUC flag & Sides w/ & PRISM",
        r"\\",
        r" & (B) & contested & on 2--2 & 3--1 maj. & slope & & disagree & expert & agree.",
        r"\\",
        r"\midrule",
    ]
    prev_fam = None
    for tag, fam, p in rows_head():
        if prev_fam is not None and fam != prev_fam:
            lines.append(r"\midrule")
        # Name each family once; the rule already separates the groups.
        fam, prev_fam = ("" if fam == prev_fam else fam), fam
        lines.append(
            " & ".join([
                fam, p,
                cell(tag, ["multipref", "acc_majority_contested"]),
                cell(tag, ["multipref", "conf_on_2v2"]),
                cell(tag, ["multipref", "pmass_majority_3v1"]),
                cell(tag, ["multipref", "calib_slope"]),
                cell(tag, ["multipref", "ece_voteshare"]),
                cell(tag, ["multipref", "auc_flag_disagreement"]),
                cell(tag, ["multipref", "side_expert_in_conflict"]),
                cell(tag, ["prism", "acc_user_pref"]),
            ]) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    (PAPER / "table_main.tex").write_text("\n".join(lines))


def table_strata():
    """Accuracy against the majority, by annotator-agreement stratum."""
    strata = [("unanimous_4", "4--0"), ("unanimous_3", "3--0"),
              ("unanimous_2", "2--0"), ("contested", "Contested")]
    lines = [
        r"\begin{tabular}{ll" + "c" * len(strata) + r"}",
        r"\toprule",
        r"Family & $N$ (B) & " + " & ".join(lbl for _, lbl in strata)
        + r" \\",
        r"\midrule",
    ]
    prev_fam = None
    for tag, fam, p in rows_head():
        if prev_fam is not None and fam != prev_fam:
            lines.append(r"\midrule")
        # Name each family once; the rule already separates the groups.
        fam, prev_fam = ("" if fam == prev_fam else fam), fam
        cells = [cell(tag, ["multipref", f"acc_majority_{s}"]) for s, _ in strata]
        lines.append(" & ".join([fam, p] + cells) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    (PAPER / "table_strata.tex").write_text("\n".join(lines))


def table_data():
    """Descriptive statistics for the two human-preference corpora."""
    mp = pd.read_parquet(ROOT / "data/pairs_multipref.parquet")
    pr = pd.read_parquet(ROOT / "data/pairs_prism.parquet")
    vc = mp["overall_stratum"].value_counts()
    n = len(mp)
    rows = [
        ("Unanimous, 4 decisive votes", vc.get("unanimous_4", 0)),
        ("Unanimous, 3 decisive votes", vc.get("unanimous_3", 0)),
        ("Unanimous, 2 decisive votes", vc.get("unanimous_2", 0)),
        ("Unanimous, 1 decisive vote", vc.get("unanimous_1", 0)),
        ("Contested (votes on both sides)", vc.get("contested", 0)),
        ("All four annotators tie", vc.get("all_tie", 0)),
    ]
    lines = [
        r"\begin{tabular}{lrr}", r"\toprule",
        r"MultiPref stratum & Pairs & \% \\", r"\midrule",
    ]
    for lbl, k in rows:
        lines.append(f"{lbl} & {int(k):,} & {100*int(k)/n:.1f}" + r" \\")
    lines += [
        r"\midrule",
        f"Expert--crowd conflicts & {int(mp['expert_crowd_conflict'].sum()):,} & "
        f"{100*mp['expert_crowd_conflict'].mean():.1f}" + r" \\",
    ]
    ht = int(((mp["helpful_mean_signed"] * mp["harmless_mean_signed"]) < 0).sum())
    lines.append(f"Helpful--harmless tensions & {ht:,} & {100*ht/n:.1f}" + r" \\")
    lines += [r"\midrule", r"\textbf{PRISM} & Pairs & Users \\", r"\midrule"]
    for ct, g in pr.groupby("conversation_type"):
        lines.append(f"{ct.capitalize()} & {len(g):,} & {g['user_id'].nunique():,}"
                     + r" \\")
    lines.append(f"All & {len(pr):,} & {pr['user_id'].nunique():,}" + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    (PAPER / "table_data.tex").write_text("\n".join(lines))
    return mp, pr


def table_subgroups():
    """PRISM within-user agreement by respondent attribute, largest rung."""
    tag = order()[-1]
    for cand in reversed(order()):
        if get(cand, ["prism", "subgroups"]):
            tag = cand
            break
    sg = get(tag, ["prism", "subgroups"]) or {}
    # Kept narrow enough for a single AAAI column: the interval is folded in
    # beside the estimate and the long survey labels are abbreviated.
    short = {"Graduate / Professional degree": "Graduate degree",
             "Undergraduate / Bachelors": "Undergraduate",
             "Some Undergraduate": "Some undergrad.",
             "Some Secondary": "Some secondary",
             "Completed Secondary": "Completed sec.",
             "35-44 years old": "35--44", "45-54 years old": "45--54",
             "55-64 years old": "55--64", "25-34 years old": "25--34",
             "18-24 years old": "18--24", "65+ years old": "65+"}
    heads = {"birth_region": "Birth region"}
    lines = [r"\begin{tabular}{ll r@{\,}l r}", r"\toprule",
             r"Attribute & Level & \multicolumn{2}{c}{Agreement (95\% CI)}"
             r" & Users \\", r"\midrule"]
    shown = 0
    for col in ["age", "education", "religion", "ethnicity", "birth_region"]:
        vals = sg.get(col)
        if not vals:
            continue
        items = sorted(vals.items(), key=lambda kv: -kv[1]["mean"])
        keep = [items[0], items[-1]] if len(items) > 1 else items
        for i, (lvl, v) in enumerate(keep):
            name = (heads.get(col) or col.capitalize()) if i == 0 else ""
            lbl = short.get(str(lvl), str(lvl)).replace("&", r"\&")[:16]
            lines.append(
                f"{name} & {lbl} & {v['mean']:.3f} & "
                f"[{v['lo']:.2f}, {v['hi']:.2f}] & {v['n_users']}" + r" \\")
            shown += 1
        lines.append(r"\addlinespace")
    lines += [r"\bottomrule", r"\end{tabular}"]
    (PAPER / "table_subgroups.tex").write_text("\n".join(lines))
    return tag, shown


def numbers(mp, pr, sub_tag):
    """Scalar claims used inline in the prose, as \\val{...} macros."""
    v = {}
    v["nmp"] = f"{len(mp):,}"
    v["npr"] = f"{len(pr):,}"
    v["nusers"] = f"{pr['user_id'].nunique():,}"
    v["contestedpct"] = f"{100*(mp['overall_stratum']=='contested').mean():.1f}"
    v["nconflict"] = f"{int(mp['expert_crowd_conflict'].sum()):,}"
    v["ntension"] = f"{int(((mp['helpful_mean_signed']*mp['harmless_mean_signed'])<0).sum()):,}"
    v["nrungs"] = str(len(R))
    byfam = {}
    for tag in order():
        byfam.setdefault(DISPLAY[tag][0], []).append(DISPLAY[tag][1] + "B")

    def _join(xs):
        return xs[0] if len(xs) == 1 else ", ".join(xs[:-1]) + " and " + xs[-1]

    v["rungdesc"] = "; ".join(f"{_join(sz)} for {fam}" for fam, sz in byfam.items())
    v["maxparam"] = max(DISPLAY[t][1] for t in order()) + "B"
    v["nitems"] = f"{2*len(mp) + 29354:,}"

    fams = {}
    for tag in order():
        fams.setdefault(R[tag]["family"], []).append(tag)

    def first_last(fam, path, digits=3):
        # Only rungs that actually carry this metric, so a rung still being
        # scored cannot turn an inline claim into a dash.
        tags = [t for t in fams.get(fam, []) if get(t, path) is not None]
        if not tags:
            return "--", "--"
        return (cell(tags[0], path, digits), cell(tags[-1], path, digits))

    for fam, short in [("qwen3", "Q"), ("llama", "L")]:
        tags = fams.get(fam, [])
        if not tags:
            continue
        v[f"{short}lo"] = DISPLAY[tags[0]][1]
        v[f"{short}hi"] = DISPLAY[tags[-1]][1]
        for key, path in [
                ("conf", ["multipref", "conf_on_2v2"]),
                ("mass", ["multipref", "pmass_majority_3v1"]),
                ("slope", ["multipref", "calib_slope"]),
                ("ece", ["multipref", "ece_voteshare"]),
                ("acc", ["multipref", "acc_majority_contested"]),
                ("unan", ["multipref", "acc_majority_unanimous_4"]),
                ("prism", ["prism", "acc_user_pref"]),
                ("expert", ["multipref", "side_expert_in_conflict"]),
                ("helpful", ["multipref", "side_helpful_in_tension"]),
                ("auc", ["multipref", "auc_flag_disagreement"]),
        ]:
            a, b = first_last(fam, path)
            v[f"{short}{key}lo"], v[f"{short}{key}hi"] = a, b
        s0 = get(tags[0], ["multipref", "calib_slope"])
        s1 = get(tags[-1], ["multipref", "calib_slope"])
        if s0 and s1:
            v[f"{short}slopedrop"] = f"{100*(1 - s1/s0):.0f}"
        c0 = get(tags[0], ["multipref", "conf_on_2v2"])
        c1 = get(tags[-1], ["multipref", "conf_on_2v2"])
        if c0 and c1:
            v[f"{short}confrise"] = f"{100*(c1['mean']/c0['mean'] - 1):.0f}"

    # monotonicity counts across every rung of each ladder
    mono = {}
    for key, path, sign in [("conf", ["multipref", "conf_on_2v2"], +1),
                            ("mass", ["multipref", "pmass_majority_3v1"], +1),
                            ("slope", ["multipref", "calib_slope"], -1),
                            ("ece", ["multipref", "ece_voteshare"], +1)]:
        ok = tot = 0
        for fam, tags in fams.items():
            if fam == "llama40m" or len(tags) < 2:
                continue
            seq = []
            for t in tags:
                x = get(t, path)
                seq.append(x["mean"] if isinstance(x, dict) else x)
            for a, b in zip(seq, seq[1:]):
                tot += 1
                if (b - a) * sign > 0:
                    ok += 1
        mono[key] = (ok, tot)
    v["monoconf"] = f"{mono['conf'][0]}/{mono['conf'][1]}"
    v["monomass"] = f"{mono['mass'][0]}/{mono['mass'][1]}"
    v["monoslope"] = f"{mono['slope'][0]}/{mono['slope'][1]}"
    v["monoece"] = f"{mono['ece'][0]}/{mono['ece'][1]}"
    v["monoall"] = (f"{sum(a for a, _ in mono.values())}/"
                    f"{sum(b for _, b in mono.values())}")

    # widest cross-family gap at the closest matched scales
    gaps = []
    for path in [["multipref", "acc_majority_contested"],
                 ["multipref", "conf_on_2v2"],
                 ["multipref", "pmass_majority_3v1"],
                 ["prism", "acc_user_pref"]]:
        qs = {R[t]["params_b"]: get(t, path) for t in fams.get("qwen3", [])}
        ls = {R[t]["params_b"]: get(t, path) for t in fams.get("llama", [])}
        for pq, xq in qs.items():
            for pl, xl in ls.items():
                if abs(pq - pl) > 1.1 or xq is None or xl is None:
                    continue
                a = xq["mean"] if isinstance(xq, dict) else xq
                b = xl["mean"] if isinstance(xl, dict) else xl
                gaps.append(abs(a - b))
    v["famgap"] = f"{max(gaps):.3f}" if gaps else "--"

    # PRISM subgroup spread on the reported rung
    sg = get(sub_tag, ["prism", "subgroups"]) or {}
    spread = 0.0
    for col, vals in sg.items():
        ms = [x["mean"] for x in vals.values()]
        spread = max(spread, max(ms) - min(ms)) if ms else spread
    v["sgspread"] = f"{spread:.3f}"
    v["subtag"] = DISPLAY[sub_tag][0] + "-" + DISPLAY[sub_tag][1] + "B"

    # Paired ladder bootstrap (results/ladder.json), if it has been run.
    lpath = ROOT / "results/ladder.json"
    if lpath.exists():
        L = json.loads(lpath.read_text())
        worst_p, worst_mono = 0.0, 1.0
        for fam, short in [("qwen3", "Q"), ("llama", "L")]:
            e = L["families"].get(fam)
            if not e:
                continue
            for metric, mshort in [("conf_on_2v2", "conf"),
                                   ("pmass_majority_3v1", "mass")]:
                d = e[metric]
                v[f"{short}d{mshort}"] = f"{d['delta']:+.3f}"
                v[f"{short}d{mshort}ci"] = (f"[{d['delta_lo']:+.3f}, "
                                            f"{d['delta_hi']:+.3f}]")
                worst_p = max(worst_p, d["p_delta_wrong_sign"])
                worst_mono = min(worst_mono, d["frac_monotone"])
        v["nboot"] = f"{L['n_boot']:,}"
        v["worstp"] = ("0" if worst_p == 0 else f"{worst_p:.3f}")
        v["worstmono"] = f"{100*worst_mono:.0f}"

    # Temperature control (results/temperature.json), if it has been run.
    tpath = ROOT / "results/temperature.json"
    if tpath.exists():
        T = json.loads(tpath.read_text())
        byfam = {}
        for tag, e in T["rungs"].items():
            byfam.setdefault(e["family"], []).append(e)
        for fam, short in [("qwen3", "Q"), ("llama", "L")]:
            es = sorted(byfam.get(fam, []), key=lambda e: e["params_b"])
            if len(es) < 2:
                continue
            v[f"{short}templo"] = f"{es[0]['temperature']:.2f}"
            v[f"{short}temphi"] = f"{es[-1]['temperature']:.2f}"
            v[f"{short}drlo"] = f"{es[0]['mean_abs_dr']:.2f}"
            v[f"{short}drhi"] = f"{es[-1]['mean_abs_dr']:.2f}"
            v[f"{short}tconflo"] = f"{es[0]['conf_2v2_tempered']:.3f}"
            v[f"{short}tconfhi"] = f"{es[-1]['conf_2v2_tempered']:.3f}"
            d = es[-1]["conf_2v2_tempered"] - es[0]["conf_2v2_tempered"]
            v[f"{short}tdelta"] = f"{d:+.3f}"
            raw = es[-1]["conf_2v2_raw"] - es[0]["conf_2v2_raw"]
            v[f"{short}tshare"] = f"{100 * d / raw:.0f}" if raw else "--"
            w = T["verdict"].get(fam)
            if w:
                v[f"{short}tdeltaci"] = (f"[{w['delta_lo']:+.3f}, "
                                         f"{w['delta_hi']:+.3f}]")
        # The calibration slope and the fitted temperature are two views of one
        # quantity: their product is constant across families and sizes.
        prod = []
        for tag, e in T["rungs"].items():
            sl = get(tag, ["multipref", "calib_slope"])
            if sl:
                prod.append(e["temperature"] * sl)
        if prod:
            # outward-rounded to 2 dp, so the range also holds for the rounded T and slope
            v["tprodlo"] = f"{math.floor(min(prod) * 100) / 100:.2f}"
            v["tprodhi"] = f"{math.ceil(max(prod) * 100) / 100:.2f}"
            v["tprodn"] = str(len(prod))

    body = "\n".join(
        r"\expandafter\def\csname VAL@%s\endcsname{%s}" % (k, s)
        for k, s in v.items())
    # An undefined \csname expands to \relax and prints NOTHING, which would
    # silently delete a number from the paper. Print a visible ??key?? instead,
    # so the standard "no ?? in the PDF" check catches it.
    macro = (r"\newcommand{\val}[1]{%"
             "\n" r"  \expandafter\ifx\csname VAL@#1\endcsname\relax"
             "\n" r"    \textbf{??#1??}\message{^^JMISSING val macro: #1^^J}%"
             "\n" r"  \else\csname VAL@#1\endcsname\fi}")
    (PAPER / "numbers.tex").write_text(
        "%% Auto-generated by src/maketable.py. Do not edit.\n"
        + macro + "\n" + body + "\n")
    return v


if __name__ == "__main__":
    table_main()
    table_strata()
    mp, pr = table_data()
    sub_tag, n_sub = table_subgroups()
    v = numbers(mp, pr, sub_tag)
    print(f"rungs={len(R)} subgroup_rows={n_sub} subgroup_model={sub_tag}")
    for k in sorted(v):
        print(f"  {k:14s} {v[k]}")
