"""Generate paper figures from results/analysis.json -> paper/fig_*.pdf.

AAAI forbids Type 3 fonts and CID/Identity-H encodings anywhere in the PDF,
including inside figures. matplotlib writes Type 3 by default, and setting
pdf.fonttype=42 only swaps it for the equally forbidden Identity-H, so the
compliant route is to convert the figure text to outlines and leave no fonts
in the file at all. Ghostscript's -dNoOutputFonts does exactly that.
"""
import json
import os
import subprocess

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
R = json.loads((ROOT / "results/analysis.json").read_text())

FAM_STYLE = {
    "qwen3": dict(color="#8250c4", marker="o", label="Qwen3 ladder"),
    "llama": dict(color="#2c7fb8", marker="s", label="Llama ladder"),
    "llama40m": dict(color="#e66101", marker="D", label="Llama 8B (40M data)"),
}
GS = ["mgs", "gs", "gswin64c"]
# AAAI: text inside figures must print at >= 9 pt and lines at >= 0.5 pt. Figures are
# saved at exactly \textwidth (7.0 in) and included at that width, so sizes print 1:1.
plt.rcParams.update({"font.size": 9, "axes.titlesize": 9, "axes.labelsize": 9,
                     "xtick.labelsize": 9, "ytick.labelsize": 9, "legend.fontsize": 9,
                     "figure.dpi": 150})


def outline(path: Path) -> None:
    tmp = str(path) + ".outlined"
    for exe in GS:
        try:
            r = subprocess.run([exe, "-q", "-sDEVICE=pdfwrite", "-dNoOutputFonts",
                                "-dBATCH", "-dNOPAUSE", "-o", tmp, str(path)],
                               capture_output=True)
        except (FileNotFoundError, OSError):
            continue
        if r.returncode == 0 and os.path.exists(tmp):
            os.replace(tmp, path)
            return
    print(f"WARNING: Ghostscript not found; {path.name} may still contain "
          f"Type 3 fonts, which AAAI rejects. Verify with pdffonts.")


def save(fig, name: str) -> None:
    path = ROOT / "paper" / name
    fig.savefig(path)  # no bbox_inches="tight": keep the 7.0 in width so nothing is rescaled
    plt.close(fig)
    outline(path)


def series(metric_path):
    """Return {family: [(params, mean, lo, hi), ...]} for a nested metric."""
    out = {}
    for tag, d in R.items():
        node = d
        for k in metric_path:
            if not isinstance(node, dict) or k not in node:
                node = None
                break
            node = node[k]
        if node is None:
            continue
        if isinstance(node, dict):
            m, lo, hi = node["mean"], node["lo"], node["hi"]
        else:
            m = lo = hi = node
        out.setdefault(d["family"], []).append((d["params_b"], m, lo, hi))
    return {f: sorted(v) for f, v in out.items()}


def panel(ax, metric_path, title, ylabel, hline=None, hlabel=None):
    for fam, pts in series(metric_path).items():
        xs = [p for p, *_ in pts]
        ms = [m for _, m, _, _ in pts]
        los = [m - lo for _, m, lo, _ in pts]
        his = [hi - m for _, m, _, hi in pts]
        st = FAM_STYLE[fam]
        ls = "none" if fam == "llama40m" else "-"
        ax.errorbar(xs, ms, yerr=[los, his], ls=ls, ms=4, capsize=2, lw=1.2, **st)
    if hline is not None:
        ax.axhline(hline, color="gray", lw=0.7, ls="--")
        # reference lines are explained in the caption, so no text sits on the data
    ax.set_xscale("log")
    ticks = sorted({d["params_b"] for d in R.values()})
    ax.set_xticks(ticks)
    ax.set_xticklabels([("%g" % t) for t in ticks])
    # 3B and 4B sit close on a log axis: left-align the 4 so the pair does not read as "34"
    for t, lab in zip(ticks, ax.get_xticklabels()):
        if t == 4:
            lab.set_horizontalalignment("left")
    ax.minorticks_off()
    ax.set_xlabel("parameters (B)")
    ax.set_ylabel(ylabel)
    ax.set_title(title, pad=4)
    ax.spines[["top", "right"]].set_visible(False)


def fig_concentration():
    fig, axes = plt.subplots(1, 3, figsize=(7.0, 2.85), layout="constrained")
    panel(axes[0], ["multipref", "acc_majority_contested"],
          "Accuracy on contested\ncomparisons is flat",
          "accuracy")
    panel(axes[1], ["multipref", "conf_on_2v2"],
          "Confidence on balanced\npanels rises with size",
          r"$|p-0.5|$", hline=0.0, hlabel="indifference")
    panel(axes[2], ["multipref", "pmass_majority_3v1"],
          "Mass on the 3–1 majority\nrises with size",
          r"$\mathbb{E}[p_{\mathrm{maj}}]$", hline=0.75, hlabel="human vote share")
    # one legend above the panels, so it never covers data
    fig.legend(*axes[0].get_legend_handles_labels(), frameon=False, ncol=2,
               loc="outside upper center", handlelength=1.4)
    save(fig, "fig_concentration.pdf")


def fig_calibration():
    fig, axes = plt.subplots(1, 4, figsize=(7.0, 2.85), layout="constrained")
    panel(axes[0], ["multipref", "calib_slope"],
          "Calibration\nslope falls", "slope")
    panel(axes[1], ["multipref", "ece_voteshare"],
          "Calibration\nerror grows", "ECE")
    panel(axes[2], ["multipref", "side_expert_in_conflict"],
          "Expert side in\nconflicts: flat", "P(expert side)",
          hline=0.5, hlabel="chance")
    panel(axes[3], ["multipref", "side_helpful_in_tension"],
          "Helpful side wins\nat every size",
          "P(helpful side)", hline=0.5, hlabel="chance")
    # one legend above the panels, so it never covers data
    fig.legend(*axes[0].get_legend_handles_labels(), frameon=False, ncol=2,
               loc="outside upper center", handlelength=1.4)
    save(fig, "fig_calibration.pdf")


if __name__ == "__main__":
    fig_concentration()
    fig_calibration()
    for f in sorted((ROOT / "paper").glob("fig_*.pdf")):
        print("wrote", f.name)
