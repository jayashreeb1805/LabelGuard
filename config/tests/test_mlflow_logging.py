import sys
import tempfile
from pathlib import Path

from mlflow.tracking import MlflowClient

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.log_to_mlflow import (
    EXPERIMENT_NAME,
    REGISTERED_MODEL_NAME,
    log_all,
)


def test_log_to_mlflow_creates_runs_and_registry():
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmpdir:
        tmp = Path(tmpdir)
        db_path = tmp / "mlflow.db"
        tracking_uri = f"sqlite:///{db_path.as_posix()}"
        artifact_location = (tmp / "mlartifacts").as_uri()

        result = log_all(
            tracking_uri=tracking_uri,
            artifact_location=artifact_location,
        )

        client = MlflowClient(tracking_uri=tracking_uri)
        exp = client.get_experiment_by_name(EXPERIMENT_NAME)
        assert exp is not None
        assert exp.experiment_id == result["experiment_id"]

        runs = client.search_runs(experiment_ids=[exp.experiment_id])
        runs_by_name = {r.info.run_name: r for r in runs}

        assert "yolov8n-30ep" in runs_by_name
        assert "yolov8n-100ep" in runs_by_name
        assert "ablation-real-photos" in runs_by_name

        run_30 = runs_by_name["yolov8n-30ep"]
        assert run_30.data.params["epochs"] == "30"
        assert run_30.data.params["batch"] == "4"
        assert run_30.data.params["imgsz"] == "640"
        assert run_30.data.metrics["test_map50"] == 0.172
        assert len(client.get_metric_history(run_30.info.run_id, "mAP50")) == 30

        run_100 = runs_by_name["yolov8n-100ep"]
        assert run_100.data.params["epochs"] == "100"
        assert run_100.data.params["batch"] == "16"
        assert run_100.data.params["imgsz"] == "512"
        assert run_100.data.metrics["test_map50"] == 0.326
        assert len(client.get_metric_history(run_100.info.run_id, "mAP50")) == 100

        prod_mv = client.get_model_version_by_alias(REGISTERED_MODEL_NAME, "production")
        assert str(prod_mv.version) == str(result["versions"]["yolov8n-100ep"])
        assert str(prod_mv.version) == "2"
        v1 = client.get_model_version(REGISTERED_MODEL_NAME, "1")
        assert v1.run_id == run_30.info.run_id
        assert prod_mv.run_id == run_100.info.run_id

        ablation_run = runs_by_name["ablation-real-photos"]
        ablation_artifacts = client.list_artifacts(
            ablation_run.info.run_id, path="ablation_summaries"
        )
        assert len(ablation_artifacts) >= 1


if __name__ == "__main__":
    test_log_to_mlflow_creates_runs_and_registry()
    print("Passed 1/1 mlflow logging tests.")
