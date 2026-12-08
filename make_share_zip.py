"""
Build a zip of the project that anyone can unzip anywhere, then browse in MLflow or re-run.

    python make_share_zip.py           # -> dist/Retail-Demand-Forecasting.zip
    python make_share_zip.py --full    # -> dist/Retail-Demand-Forecasting_full.zip (everything)

Included: code, notebooks, reports, data/raw, cleaned data, the MLflow store (mlflow.db + mlruns/,
with every run and the registered models, champion included) and features_test.csv, so the
champion can be tried right away. Left out by default, like the team's original zip, because
`python run_pipeline.py` recreates them: features_train.csv, features_val.csv and
models/ensemble_model.joblib (~0.6 GB). Never included: caches, temp folders, dist/,
mlflow_legacy_backup/.

On the other machine:  pip install -r requirements.txt  ->  python mlflow_ui.py
(the paths inside mlflow.db are moved to the new folder automatically).
"""
import argparse
import os
import sqlite3
import time
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent
TOP = ROOT.name                     # folder name inside the zip
SKIP_DIRS = {"__pycache__", ".ipynb_checkpoints", ".tmp", "dist", "mlflow_legacy_backup",
             ".git", ".venv", "venv", ".claude"}
SKIP_SUFFIXES = (".pyc", "-journal", "-wal", "-shm")
REGENERATED = {"data/processed/features_train.csv", "data/processed/features_val.csv",
               "models/ensemble_model.joblib"}


def files_to_ship(full):
    for dirpath, dirnames, filenames in os.walk(ROOT):
        dirnames[:] = sorted(d for d in dirnames if d not in SKIP_DIRS)
        for name in sorted(filenames):
            path = Path(dirpath) / name
            rel = path.relative_to(ROOT).as_posix()
            if name.endswith(SKIP_SUFFIXES) or (not full and rel in REGENERATED):
                continue
            yield path, rel


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--full", action="store_true", help="also include the files the pipeline regenerates")
    args = p.parse_args()

    out = ROOT / "dist" / f"{TOP}{'_full' if args.full else ''}.zip"
    out.parent.mkdir(exist_ok=True)
    partial = out.with_name(out.name + ".partial")
    snapshot = out.with_name("mlflow.db.snapshot")
    t0, count, raw = time.time(), 0, 0
    try:
        with zipfile.ZipFile(partial, "w", zipfile.ZIP_DEFLATED, compresslevel=6) as z:
            for path, rel in files_to_ship(args.full):
                if rel == "mlflow.db":       # consistent copy even while the MLflow UI is open
                    src, dst = sqlite3.connect(path), sqlite3.connect(snapshot)
                    with dst:
                        src.backup(dst)
                    src.close()
                    dst.close()
                    path = snapshot
                z.write(path, f"{TOP}/{rel}")
                count += 1
                raw += path.stat().st_size
        partial.replace(out)
    finally:
        partial.unlink(missing_ok=True)
        snapshot.unlink(missing_ok=True)
    print(f"{out.relative_to(ROOT)}: {count} files, {raw / 1e6:.0f} MB -> "
          f"{out.stat().st_size / 1e6:.0f} MB zipped in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
