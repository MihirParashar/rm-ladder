"""Rebuild everything downstream of the score shards, in order.

    python src/build_paper.py

Runs analysis -> tables + inline numbers -> figures -> LaTeX, then reports the
compliance signals that matter for an AAAI submission. Safe to re-run at any
time; picking up a newly finished ladder rung is exactly this one command.
"""
import os
import re
import subprocess
import sys

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PAPER = ROOT / "paper"
MIKTEX = Path.home() / "AppData/Local/Programs/MiKTeX/miktex/bin/x64"


def run(cmd, cwd=None):
    r = subprocess.run(cmd, cwd=cwd, capture_output=True, text=True,
                       env=dict(os.environ, PATH=os.environ["PATH"]
                                + os.pathsep + str(MIKTEX)))
    return r


def main():
    for step in (["analysis.py"], ["ladder_test.py"], ["temperature.py"], ["maketable.py"], ["figures.py"]):
        r = run([sys.executable, str(ROOT / "src" / step[0])])
        print(f"--- {step[0]} ---")
        print((r.stdout or r.stderr).strip()[-1500:])
        if r.returncode != 0:
            print(f"FAILED: {step[0]}")
            return 1

    for f in ("main.aux", "main.bbl", "main.blg", "main.log"):
        (PAPER / f).unlink(missing_ok=True)
    run(["pdflatex", "-interaction=nonstopmode", "main"], cwd=PAPER)
    run(["bibtex", "main"], cwd=PAPER)
    run(["pdflatex", "-interaction=nonstopmode", "main"], cwd=PAPER)
    run(["pdflatex", "-interaction=nonstopmode", "main"], cwd=PAPER)

    log = (PAPER / "main.log").read_text(errors="ignore")
    blg = (PAPER / "main.blg").read_text(errors="ignore")
    pages = re.search(r"Output written.*?\((\d+) pages", log)
    ents = re.search(r"used (\d+) entries", blg)
    print("--- build ---")
    print(f"pages={pages.group(1) if pages else '?'}"
          f"  overfull={len(re.findall('Overfull', log))}"
          f"  undefined={len(re.findall('undefined', log, re.I))}"
          f"  errors={len(re.findall('(?m)^! ', log))}"
          f"  bib_entries={ents.group(1) if ents else '?'}")

    fonts = run(["pdffonts", str(PAPER / "main.pdf")]).stdout
    bad = [l for l in fonts.splitlines()[2:]
           if "Type 3" in l or "Identity-H" in l or re.search(r"\bno\b", l)]
    print(f"fonts: {len(fonts.splitlines()) - 2} embedded, "
          f"{'OK' if not bad else 'VIOLATIONS: ' + str(bad)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
