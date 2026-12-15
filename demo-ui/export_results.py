"""Turn the output of main_logged.py into demo-ui/results.json.

Usage:
  python demo-ui/export_results.py --run              # runs main_logged.py (about 35 s), then exports
  python demo-ui/export_results.py --log run_log.txt  # exports from a saved stdout log

Reads the per-fold AUPRC lines and the OOF line from the log, and the per-student
predictions from submission_logged_run.csv (written by main_logged.py).
"""
import argparse
import csv
import json
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUT = Path(__file__).resolve().parent / "results.json"


def parse_log(text):
    folds = {k: {} for k in ("LightGBM", "XGBoost", "CatBoost", "Blend")}
    for m in re.finditer(r"Fold (\d+) AUPRC(?: (\w+))?: ([\d.]+)", text):
        folds[m.group(2) or "Blend"][int(m.group(1))] = float(m.group(3))
    oof = re.search(r"OOF AUPRC: ([\d.]+)", text)
    if not oof or not all(folds.values()):
        sys.exit("Log has no per-fold / OOF AUPRC lines (use main_logged.py output).")
    n = len(folds["Blend"])
    return {
        "folds": list(range(1, n + 1)),
        "auprc": {k: [v[i] for i in range(1, n + 1)] for k, v in folds.items()},
        "oof_blend_auprc": float(oof.group(1)),
    }


def read_predictions(path):
    with open(path, newline="") as f:
        rows = [{"id": r["student_id"], "p": float(r["Pass"])} for r in csv.DictReader(f)]
    # main_logged.py fills the one student without lab reports with the mean prediction.
    mean = sum(r["p"] for r in rows) / len(rows)
    for r in rows:
        r["imputed"] = abs(r["p"] - mean) < 1e-9
    return rows


def main():
    ap = argparse.ArgumentParser()
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--run", action="store_true", help="run main_logged.py first")
    g.add_argument("--log", help="stdout log of an earlier main_logged.py run")
    a = ap.parse_args()
    if a.run:
        res = subprocess.run([sys.executable, "main_logged.py"], cwd=ROOT, capture_output=True, text=True, check=True)
        text = res.stdout
    else:
        text = Path(a.log).read_text()
    data = parse_log(text)
    data["students"] = read_predictions(ROOT / "submission_logged_run.csv")
    OUT.write_text(json.dumps(data))
    print(f"wrote {OUT} ({len(data['students'])} students)")


if __name__ == "__main__":
    main()
