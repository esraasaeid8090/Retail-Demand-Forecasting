"""
Open the MLflow UI for this project, from any folder on any machine.

    python mlflow_ui.py                 # opens http://127.0.0.1:5000 in the browser
    python mlflow_ui.py --port 5001     # if 5000 is taken
    python mlflow_ui.py --no-browser

If the project was copied or unzipped somewhere else, the paths saved in mlflow.db are first
moved to this folder (src/model_utils.relocate_mlflow_store), so every run's artifacts and
the registered models show up. The browser opens on the experiment's runs table
(the "Model training" view, not MLflow 3's default GenAI view).
Stop the UI with Ctrl+C.
"""
import argparse
import os
import subprocess
import sys
import threading
import webbrowser
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from src import model_utils as mu  # noqa: E402


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--port", type=int, default=5000)
    p.add_argument("--no-browser", action="store_true", help="do not open the browser")
    args = p.parse_args()

    mlflow = mu.setup_mlflow()                     # also fixes paths if the folder moved
    exp_id = mlflow.get_experiment_by_name(mu.MLFLOW_EXPERIMENT).experiment_id
    # MLflow 3 opens in its GenAI (traces) view by default: go straight to the runs table
    url = (f"http://127.0.0.1:{args.port}/#/experiments/{exp_id}/runs"
           "?workflowType=machine_learning")
    env = {**os.environ, "PYTHONUTF8": "1", "PYTHONIOENCODING": "utf-8",
           "MLFLOW_DISABLE_AGENT_HINT": "1",
           "OPENBLAS_NUM_THREADS": os.environ.get("OPENBLAS_NUM_THREADS", "1")}  # UI needs no BLAS
    cmd = [sys.executable, "-m", "mlflow", "ui", "--backend-store-uri", mu.MLFLOW_TRACKING_URI,
           "--host", "127.0.0.1", "--port", str(args.port), "--workers", "1"]
    print(f"MLflow UI -> {url}   (Ctrl+C to stop)", flush=True)
    if not args.no_browser:
        threading.Timer(5, webbrowser.open, [url]).start()
    try:
        subprocess.run(cmd, cwd=ROOT, env=env)
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
