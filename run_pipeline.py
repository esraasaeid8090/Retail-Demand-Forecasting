"""
End-to-end MLflow pipeline: data -> features -> preprocessing -> models -> evaluation -> prediction.

    python run_pipeline.py                          # every step
    python run_pipeline.py --steps linear,evaluate  # only these steps
    python run_pipeline.py --from ensemble          # this step and everything after it
    mlflow run . --env-manager local --experiment-name Retail-Demand-Forecasting   # same, as an MLflow Project

One parent MLflow run ("pipeline_<date>") holds every run the steps create (nested in the UI),
the duration of each step, and which model ended up as the registry `champion`.
Each step runs in its own Python process, so memory is released between the heavy models.

    python mlflow_ui.py      # opens http://127.0.0.1:5000 (works from any folder / machine)
"""
import argparse
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

# OpenBLAS reserves a memory buffer per thread, and numpy and scipy each ship their own copy:
# on a 16-core machine that is ~1.1 GB per process before any data is loaded, enough to make
# the degree-3 polynomial step run out of memory on a 16 GB laptop. 4 threads cost ~0.35 GB
# and the results are the same. Set OPENBLAS_NUM_THREADS yourself to override.
os.environ.setdefault("OPENBLAS_NUM_THREADS", "4")

from src import model_utils as mu  # noqa: E402  (also adopts MLFLOW_RUN_ID from `mlflow run`)

CHAMPION_URI = f"models:/{mu.REGISTERED_MODEL}@{mu.CHAMPION_ALIAS}"
# name -> (command, description)
STEPS = {
    "data":       (["src/data_processing.py"], "cleaning + time split (Member 2)"),
    "features":   (["src/feature_engineering.py"], "lag / rolling / calendar features (Member 3)"),
    "preprocess": (["src/preprocessing.py"], "fit & save the preprocessing pipelines (Member 2)"),
    "linear":     (["src/linear_model.py"], "Linear + Ridge regression (Member 4)"),
    "polynomial": (["src/polynomial_model.py"], "Polynomial regression (Member 4)"),
    "ensemble":   (["src/ensemble_models.py"], "Random Forest + HistGradientBoosting (Member 5)"),
    "evaluate":   (["src/evaluate.py"], "compare all models, promote the champion (Member 6)"),
    "predict":    (["src/predict.py", "--model-uri", CHAMPION_URI],
                   "batch prediction with the registry champion (Member 6)"),
}
# files worth keeping next to the pipeline run once the step that writes them has finished
STEP_ARTIFACTS = {
    "features": ["reports/feature_list.txt", "reports/feature_documentation.md"],
    "evaluate": ["reports/results/model_comparison.csv", "reports/results/evaluation_summary.csv",
                 "models/best_model_meta.json"],
}


def select_steps(steps_arg, from_step):
    names = list(STEPS)
    if from_step:
        if from_step not in STEPS:
            raise SystemExit(f"unknown step '{from_step}'. Steps: {', '.join(names)}")
        return names[names.index(from_step):]
    if steps_arg in (None, "", "all"):
        return names
    chosen = [s.strip() for s in steps_arg.split(",") if s.strip()]
    unknown = [s for s in chosen if s not in STEPS]
    if unknown:
        raise SystemExit(f"unknown step(s) {unknown}. Steps: {', '.join(names)}")
    return [s for s in names if s in chosen]          # always in pipeline order


def step_env(parent_run_id, tmp_dir):
    env = dict(os.environ)
    env.pop("MLFLOW_RUN_ID", None)
    env.update({
        mu.PARENT_RUN_ENV: parent_run_id,
        "MLFLOW_TRACKING_URI": mu.MLFLOW_TRACKING_URI,
        "PYTHONUTF8": "1", "PYTHONIOENCODING": "utf-8",   # paths may contain non-ASCII characters
        "MLFLOW_DISABLE_AGENT_HINT": "1", "MLFLOW_ENABLE_ARTIFACTS_PROGRESS_BAR": "false",
        # model logging writes a full copy of the model to the temp folder first
        # (~0.5 GB for the Random Forest): keep it on the project's drive
        "TMP": str(tmp_dir), "TEMP": str(tmp_dir), "TMPDIR": str(tmp_dir),
    })
    return env


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--steps", default="all", help=f"comma-separated subset of: {', '.join(STEPS)}")
    p.add_argument("--from", dest="from_step", default=None, help="start at this step")
    args = p.parse_args()
    steps = select_steps(args.steps, args.from_step)

    mlflow = mu.setup_mlflow()
    tmp_dir = ROOT / ".tmp"
    tmp_dir.mkdir(exist_ok=True)
    parent_id = os.environ.get(mu.PARENT_RUN_ENV)          # set when launched by `mlflow run`
    run_name = None if parent_id else f"pipeline_{time.strftime('%Y-%m-%d_%H%M')}"
    t_start = time.time()
    with mlflow.start_run(run_id=parent_id, run_name=run_name) as run:
        mlflow.set_tags({"stage": "pipeline", "model_family": "pipeline",
                         "steps": ",".join(steps),
                         "mlflow.note.content": "Parent run of one pipeline execution: "
                         + " -> ".join(steps) + ". Expand it to see every experiment run."})
        # not "steps": `mlflow run -P steps=...` already logs that param, possibly in another order
        mlflow.log_params({"pipeline_steps": ",".join(steps), "python": sys.version.split()[0],
                           "train_end": "2014-10-22", "val_end": "2015-03-12",
                           "selection_metric": "val_RMSE"})
        env = step_env(run.info.run_id, tmp_dir)
        for i, name in enumerate(steps, 1):
            cmd, desc = STEPS[name]
            print(f"\n{'=' * 70}\n[{i}/{len(steps)}] {name}: {desc}\n{'=' * 70}", flush=True)
            t0 = time.time()
            code = subprocess.run([sys.executable, *cmd], cwd=ROOT, env=env).returncode
            seconds = time.time() - t0
            mlflow.log_metric(f"step_seconds/{name}", seconds)
            if code != 0:
                mlflow.set_tag("failed_step", name)
                print(f"\nstep '{name}' failed (exit code {code}) after {seconds:.0f}s", flush=True)
                raise SystemExit(code)                      # marks the pipeline run FAILED
            print(f"[{name}] done in {seconds:.0f}s", flush=True)
            for rel in STEP_ARTIFACTS.get(name, []):
                if (ROOT / rel).exists():
                    mlflow.log_artifact(str(ROOT / rel), name)
        mlflow.log_metric("pipeline_seconds", time.time() - t_start)
        champion = _champion()
        if champion is not None:
            mlflow.set_tags({"champion_version": champion.version,
                             "champion_family": champion.tags.get("model_family", ""),
                             "champion_uri": CHAMPION_URI})
    shutil.rmtree(tmp_dir, ignore_errors=True)
    print(f"\nPipeline finished in {(time.time() - t_start) / 60:.1f} min. MLflow run: {run.info.run_id}")
    if champion is not None:
        print(f"Champion: {CHAMPION_URI} -> v{champion.version} ({champion.tags.get('model_family')}, "
              f"val RMSE {champion.tags.get('val_RMSE')})")
    print("View: python mlflow_ui.py   ->  http://127.0.0.1:5000")


def _champion():
    from mlflow import MlflowClient
    from mlflow.exceptions import MlflowException
    try:
        return MlflowClient().get_model_version_by_alias(mu.REGISTERED_MODEL, mu.CHAMPION_ALIAS)
    except MlflowException:
        return None


if __name__ == "__main__":
    main()
