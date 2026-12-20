"""Check the release manifest, then optionally rerun the paper analyses separately."""
import argparse
import hashlib
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
ANALYSIS = ROOT / "analysis"


def verify_files():
    manifest = ROOT / "SHA256SUMS.txt"
    entries = manifest.read_text(encoding="utf-8").splitlines()
    errors = []
    for entry in entries:
        expected, name = entry.split("  ", 1)
        path = ROOT / name
        if not path.is_file():
            errors.append(f"Missing file {name}")
        elif hashlib.sha256(path.read_bytes()).hexdigest() != expected:
            errors.append(f"Changed file {name}")
    if errors:
        raise SystemExit("\n".join(errors))
    print(f"Verified {len(entries)} files against SHA256SUMS.txt.", flush=True)


def run_analysis():
    import pandas as pd

    env = dict(os.environ, OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1",
               MKL_NUM_THREADS="1", MPLBACKEND="Agg", PYTHONDONTWRITEBYTECODE="1",
               PYTHONUTF8="1")
    env.pop("PYTHONOPTIMIZE", None)
    output = ROOT / "reproduction"
    output.mkdir(exist_ok=True)
    work = Path(tempfile.mkdtemp(prefix="paper-", dir=output))
    folder = work / "analysis"
    folder.mkdir()
    (work / "figures").mkdir()
    print("Rebuilding paper outputs in", work, flush=True)
    for name in ("diagnostics", "extended", "iqr_refit", "tables", "figures",
                 "supp_tables", "supp_figures"):
        script = name + ".py"
        shutil.copyfile(ANALYSIS / script, folder / script)
        arguments = [] if name.startswith("supp_") else [str(ROOT)]
        print("Running", script, flush=True)
        with (work / (name + ".log")).open("wb") as log:
            subprocess.run([sys.executable, "-u", script, *arguments],
                           cwd=folder, env=env, stdout=log, check=True)
    expected = sorted(f.name for f in ANALYSIS.glob("*.csv"))
    generated = sorted(f.name for f in folder.glob("*.csv"))
    if expected != generated or len(expected) != 19:
        raise SystemExit(f"Unexpected CSV file set in {folder}")
    for name in expected:
        pd.testing.assert_frame_equal(pd.read_csv(ANALYSIS / name),
                                      pd.read_csv(folder / name),
                                      check_exact=False, rtol=1e-8, atol=1e-8,
                                      obj=name)
    graphics = ["Fig1", "Fig2", "Fig3", "FigS1", "FigS2"]
    tables = [2, 3, 4, 5, 6, 7, 8, 10, 11, 12, 13]
    products = [work / "tables.tex"]
    products.extend(work / "figures" / (g + ".pdf") for g in graphics)
    products.extend(work / "supp" / f"S{i}.tex" for i in tables)
    for path in products:
        if not path.is_file() or not path.stat().st_size:
            raise SystemExit(f"Missing or empty output {path}")
    print("Matched 19 analysis CSVs. Generated the table fragments and five figures.")
    print("Outputs and logs are in", work)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--analysis", action="store_true",
                     help="Rebuild the analyses from the archived core outputs.")
    options = cli.parse_args()
    verify_files()
    if options.analysis:
        run_analysis()
