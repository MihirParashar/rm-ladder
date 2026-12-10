"""Build the camera-ready: analysis -> numbers -> copy into camera_ready/ -> LaTeX -> checks -> flat source zip.

    python followup/cr_build.py            # full rebuild from score shards
    python followup/cr_build.py --tex      # only copy + compile (reuse existing results)
"""
import os
import re
import shutil
import subprocess
import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PAPER, CR = ROOT / "paper", ROOT / "camera_ready"
MIKTEX = Path.home() / "AppData/Local/Programs/MiKTeX/miktex/bin/x64"
ENV = dict(os.environ, PATH=os.environ["PATH"] + os.pathsep + str(MIKTEX),
           OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1")
GEN = ["numbers.tex", "numbers_cr.tex", "table_data.tex", "table_main.tex", "table_strata.tex",
       "table_subgroups.tex", "fig_concentration.pdf", "fig_calibration.pdf"]


def run(cmd, cwd=ROOT):
    r = subprocess.run(cmd, cwd=cwd, capture_output=True, text=True, env=ENV)
    return r


def analysis():
    steps = [["src/analysis.py"], ["src/ladder_test.py"], ["src/temperature.py"], ["src/maketable.py"],
             ["src/figures.py"], ["followup/policy_check.py"], ["followup/oracle_bound.py"]]
    if list((ROOT / "results").glob("scores_fp32/*/*.parquet")):
        steps.append(["followup/analyze_precision.py", str(ROOT), "fp32", "nf4"])
    steps.append(["followup/cr_numbers.py"])
    for s in steps:
        r = run([sys.executable] + s)
        print(f"--- {s[0]} --- exit {r.returncode}")
        print((r.stdout or "")[-600:] + (r.stderr or "")[-600:] if r.returncode else (r.stdout or "")[-300:])
        if r.returncode:
            sys.exit(1)


def compile_tex(d, name="main"):
    for f in (f"{name}.aux", f"{name}.bbl", f"{name}.blg", f"{name}.log"):
        (d / f).unlink(missing_ok=True)
    run(["pdflatex", "-interaction=nonstopmode", name], d)
    run(["bibtex", name], d)
    run(["pdflatex", "-interaction=nonstopmode", name], d)
    run(["pdflatex", "-interaction=nonstopmode", name], d)
    log = (d / f"{name}.log").read_text(errors="ignore")
    pages = re.search(r"Output written.*?\((\d+) pages", log)
    missing = sorted(set(re.findall(r"MISSING val macro: (\S+)", log)))
    print(f"pages={pages.group(1) if pages else '?'} overfull={log.count('Overfull')} "
          f"undefined={len(re.findall('undefined', log, re.I))} errors={len(re.findall('(?m)^! ', log))}")
    if missing:
        print("MISSING macros:", " ".join(missing))
    fonts = run(["pdffonts", str(d / f"{name}.pdf")]).stdout.splitlines()[2:]
    bad = [l for l in fonts if "Type 3" in l or re.search(r"\s+no\s+", l)]
    print(f"fonts: {len(fonts)} {'OK' if not bad else 'BAD ' + str(bad)}")


def flatten():
    """AAAI source upload: one .tex (no \\input) named after the first author's family
    name, plus its .bib and .bbl and the figures it uses. Style files are not shipped
    (the AuthorKit says not to send them); the clean-directory test borrows them."""
    stem = "Parashar"
    tex = (CR / "main.tex").read_text(encoding="utf-8")

    def inline(m):
        f = m.group(1) if m.group(1).endswith(".tex") else m.group(1) + ".tex"
        return (CR / f).read_text(encoding="utf-8").rstrip("\n")
    flat = re.sub(r"\\input\{([^}]+)\}", inline, tex)
    assert "\\input{" not in flat and "\\bibliography{refs}" in flat
    out = CR / "source"
    shutil.rmtree(out, ignore_errors=True)
    out.mkdir()
    (out / f"{stem}.tex").write_text(flat, encoding="utf-8")
    shutil.copy(CR / "main.bbl", out / f"{stem}.bbl")
    ship = [f"{stem}.tex", f"{stem}.bbl", "refs.bib", "fig_concentration.pdf", "fig_calibration.pdf"]
    for f in ship[2:]:
        shutil.copy(CR / f, out / f)
    print("flattened; recompiling from clean dir (with the kit's style files borrowed):")
    test = CR / "source_test"
    shutil.rmtree(test, ignore_errors=True)
    shutil.copytree(out, test)
    for f in ["aaai2027.sty", "aaai2027.bst"]:
        shutil.copy(CR / f, test / f)
    for cmd in (["pdflatex", "-interaction=nonstopmode", stem], ["bibtex", stem],
                ["pdflatex", "-interaction=nonstopmode", stem], ["pdflatex", "-interaction=nonstopmode", stem]):
        run(cmd, test)
    log = (test / f"{stem}.log").read_text(errors="ignore")
    print("  clean-dir errors:", len(re.findall("(?m)^! ", log)),
          "undefined:", len(re.findall("undefined", log, re.I)))
    z = CR / "source_upload.zip"
    with zipfile.ZipFile(z, "w", zipfile.ZIP_DEFLATED) as zf:
        for f in ship:
            zf.write(out / f, f)
    print("wrote", z, ship)


if __name__ == "__main__":
    if "--tex" not in sys.argv:
        analysis()
    for f in GEN:
        shutil.copy(PAPER / f, CR / f)
    compile_tex(CR)
    flatten()
