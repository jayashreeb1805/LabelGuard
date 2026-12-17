"""Log LabelGuard YOLOv8n training runs and ablation summaries to MLflow."""

from __future__ import annotations

import argparse
import csv
import json
import os
from pathlib import Path

import mlflow
from mlflow.tracking import MlflowClient

PROJECT_ROOT = Path(__file__).resolve().parent.parent
EXPERIMENT_NAME = "labelguard-detector"
REGISTERED_MODEL_NAME = "labelguard-yolov8n"
DEFAULT_TRACKING_URI = "sqlite:///mlflow.db"

CSV_METRIC_MAP = {
    "metrics/mAP50(B)": "mAP50",
    "metrics/mAP50-95(B)": "mAP50-95",
    "metrics/precision(B)": "precision",
    "metrics/recall(B)": "recall",
    "train/box_loss": "train/box_loss",
    "train/cls_loss": "train/cls_loss",
    "train/dfl_loss": "train/dfl_loss",
    "val/box_loss": "val/box_loss",
    "val/cls_loss": "val/cls_loss",
    "val/dfl_loss": "val/dfl_loss",
}

TRAINING_RUNS = [
    {
        "run_name": "yolov8n-30ep",
        "results_csv": PROJECT_ROOT / "docs" / "evidence" / "training_30ep_results.csv",
        "model_card": PROJECT_ROOT / "models" / "model_card_best_30ep.json",
        "weights": PROJECT_ROOT / "models" / "best_30ep.pt",
    },
    {
        "run_name": "yolov8n-100ep",
        "results_csv": PROJECT_ROOT / "docs" / "evidence" / "training_100ep_results.csv",
        "model_card": PROJECT_ROOT / "models" / "model_card_best.json",
        "weights": PROJECT_ROOT / "models" / "best.pt",
    },
]


def _log_training_run(
    client: MlflowClient,
    experiment_id: str,
    run_name: str,
    results_csv: Path,
    model_card_path: Path,
    weights_path: Path,
) -> tuple[str, str]:
    """Log one training run and register its weights in the Model Registry."""
    card = json.loads(model_card_path.read_text(encoding="utf-8"))

    with mlflow.start_run(run_name=run_name, experiment_id=experiment_id) as run:
        run_id = run.info.run_id

        mlflow.log_params(
            {
                "epochs": card["epochs"],
                "batch": card["batch"],
                "imgsz": card["imgsz"],
                "base_model": card["base_model"],
                "dataset": card["dataset"],
                "trained_on": card["trained_on"],
                "weights_sha256": card["weights_sha256"],
            }
        )

        with results_csv.open("r", encoding="utf-8", newline="") as f:
            reader = csv.DictReader(f)
            for row in reader:
                cleaned = {k.strip(): v.strip() for k, v in row.items() if k is not None}
                step = int(float(cleaned["epoch"]))
                step_metrics = {
                    metric_name: float(cleaned[col_name])
                    for col_name, metric_name in CSV_METRIC_MAP.items()
                    if col_name in cleaned and cleaned[col_name] != ""
                }
                if step_metrics:
                    mlflow.log_metrics(step_metrics, step=step)

        mlflow.log_metrics(
            {
                "test_map50": float(card["test_map50"]),
                "test_map50_95": float(card["test_map50_95"]),
                "test_precision": float(card["precision"]),
                "test_recall": float(card["recall"]),
            }
        )

        mlflow.log_artifact(str(model_card_path), artifact_path="model_card")
        mlflow.log_artifact(str(results_csv), artifact_path="results")
        mlflow.log_artifact(str(weights_path), artifact_path="weights")

    model_uri = f"runs:/{run_id}/weights/{weights_path.name}"
    try:
        client.get_registered_model(REGISTERED_MODEL_NAME)
    except mlflow.exceptions.MlflowException:
        client.create_registered_model(REGISTERED_MODEL_NAME)
    mv = client.create_model_version(
        name=REGISTERED_MODEL_NAME,
        source=model_uri,
        run_id=run_id,
    )
    return run_id, mv.version


def _log_ablation_run(experiment_id: str) -> str:
    """Log ablation summary files from docs/evidence as artifacts."""
    evidence_dir = PROJECT_ROOT / "docs" / "evidence"
    summary_files = sorted(evidence_dir.glob("ablation_*_summary.md"))

    with mlflow.start_run(run_name="ablation-real-photos", experiment_id=experiment_id) as run:
        for path in summary_files:
            mlflow.log_artifact(str(path), artifact_path="ablation_summaries")
        return run.info.run_id


def log_all(
    tracking_uri: str | None = None,
    artifact_location: str | None = None,
) -> dict[str, object]:
    """Log training runs, register models, and log ablation summaries."""
    uri = tracking_uri or os.environ.get("MLFLOW_TRACKING_URI") or DEFAULT_TRACKING_URI
    mlflow.set_tracking_uri(uri)
    client = MlflowClient(tracking_uri=uri)

    experiment = client.get_experiment_by_name(EXPERIMENT_NAME)
    if experiment is None:
        experiment_id = client.create_experiment(
            EXPERIMENT_NAME,
            artifact_location=artifact_location,
        )
    else:
        experiment_id = experiment.experiment_id
    mlflow.set_experiment(EXPERIMENT_NAME)

    run_ids: dict[str, str] = {}
    versions: dict[str, str] = {}
    for cfg in TRAINING_RUNS:
        run_id, version = _log_training_run(
            client=client,
            experiment_id=experiment_id,
            run_name=cfg["run_name"],
            results_csv=cfg["results_csv"],
            model_card_path=cfg["model_card"],
            weights_path=cfg["weights"],
        )
        run_ids[cfg["run_name"]] = run_id
        versions[cfg["run_name"]] = version

    prod_version = versions["yolov8n-100ep"]
    client.set_registered_model_alias(
        name=REGISTERED_MODEL_NAME,
        alias="production",
        version=prod_version,
    )

    ablation_run_id = _log_ablation_run(experiment_id=experiment_id)
    run_ids["ablation-real-photos"] = ablation_run_id

    return {
        "tracking_uri": uri,
        "experiment_id": experiment_id,
        "run_ids": run_ids,
        "versions": versions,
        "production_version": prod_version,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Log LabelGuard runs to MLflow.")
    parser.add_argument(
        "--tracking-uri",
        default=None,
        help="MLflow tracking URI (defaults to MLFLOW_TRACKING_URI or sqlite:///mlflow.db).",
    )
    parser.add_argument(
        "--artifact-location",
        default=None,
        help="Optional artifact location when creating the experiment.",
    )
    args = parser.parse_args()
    result = log_all(
        tracking_uri=args.tracking_uri,
        artifact_location=args.artifact_location,
    )
    print(f"Logged experiment {EXPERIMENT_NAME} ({result['tracking_uri']}):")
    for name, run_id in result["run_ids"].items():
        print(f"  - {name}: {run_id}")
    print(
        f"Registered {REGISTERED_MODEL_NAME} versions {result['versions']}, "
        f"alias 'production' -> v{result['production_version']}"
    )


if __name__ == "__main__":
    main()
