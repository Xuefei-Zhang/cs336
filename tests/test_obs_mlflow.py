import os
from importlib.util import find_spec
from types import SimpleNamespace

import mlflow
import pytest
from mlflow.tracking import MlflowClient

from aiinfra_e2e.obs import mlflow as obs_mlflow


def test_obs_mlflow_module_exists() -> None:
    spec = find_spec("aiinfra_e2e.obs.mlflow")

    assert spec is not None


def test_configure_tracking_sets_uri_and_experiment(monkeypatch) -> None:
    calls: list[tuple[str, str]] = []

    def _set_tracking_uri(uri: str) -> None:
        calls.append(("tracking_uri", uri))

    def _set_experiment(name: str) -> str:
        calls.append(("experiment", name))
        return name

    monkeypatch.setattr(
        obs_mlflow,
        "mlflow",
        SimpleNamespace(set_tracking_uri=_set_tracking_uri, set_experiment=_set_experiment),
        raising=False,
    )

    obs_mlflow.configure_tracking(tracking_uri="file:///tmp/mlruns", experiment_name="demo-exp")

    assert calls == [("tracking_uri", "file:///tmp/mlruns"), ("experiment", "demo-exp")]


@pytest.mark.parametrize("use_uri", [True, False])
def test_start_run_keeps_file_path_and_restores_settings(tmp_path, monkeypatch, use_uri):
    monkeypatch.delenv("MLFLOW_ALLOW_FILE_STORE", raising=False)
    monkeypatch.setenv("MLFLOW_RUN_ID", "unrelated-run")
    monkeypatch.setenv("MLFLOW_EXPERIMENT_ID", "42")
    before = mlflow.get_tracking_uri(), os.environ.get("MLFLOW_TRACKING_URI")
    root = tmp_path / "mlruns"
    uri = root.as_uri() if use_uri else str(root)

    with obs_mlflow.start_run(
        tracking_uri=uri, experiment_name="demo-exp", run_name="demo-run"
    ) as run:
        assert mlflow.active_run() is run
        assert mlflow.get_tracking_uri() == uri
        assert os.environ["MLFLOW_ALLOW_FILE_STORE"] == "true"
        mlflow.log_metric("loss", 0.125)

    assert root.is_dir()
    assert (mlflow.get_tracking_uri(), os.environ.get("MLFLOW_TRACKING_URI")) == before
    assert os.environ["MLFLOW_RUN_ID"] == "unrelated-run"
    assert os.environ["MLFLOW_EXPERIMENT_ID"] == "42"
    assert "MLFLOW_ALLOW_FILE_STORE" not in os.environ
    assert mlflow.active_run() is None
    monkeypatch.setenv("MLFLOW_ALLOW_FILE_STORE", "true")
    client = MlflowClient(tracking_uri=uri)
    stored_run = client.get_run(run.info.run_id)
    assert stored_run.info.status == "FINISHED"
    assert stored_run.data.metrics["loss"] == 0.125


def test_failed_run_restores_tracking_settings(tmp_path, monkeypatch):
    monkeypatch.delenv("MLFLOW_ALLOW_FILE_STORE", raising=False)
    before = mlflow.get_tracking_uri(), os.environ.get("MLFLOW_TRACKING_URI")
    with pytest.raises(RuntimeError, match="failed to log"), obs_mlflow.start_run(
        tracking_uri=str(tmp_path / "tracking"), experiment_name="error", run_name="error"
    ):
        raise RuntimeError("failed to log")
    assert "MLFLOW_ALLOW_FILE_STORE" not in os.environ
    assert (mlflow.get_tracking_uri(), os.environ.get("MLFLOW_TRACKING_URI")) == before
    assert mlflow.active_run() is None


@pytest.mark.parametrize("uri", ["sqlite:///db", "https://example.invalid", "databricks"])
def test_non_file_backends_do_not_enable_file_store(monkeypatch, uri):
    monkeypatch.delenv("MLFLOW_ALLOW_FILE_STORE", raising=False)
    with obs_mlflow._allow_local_store(uri):
        assert "MLFLOW_ALLOW_FILE_STORE" not in os.environ


def test_local_store_respects_explicit_opt_out(monkeypatch):
    monkeypatch.setenv("MLFLOW_ALLOW_FILE_STORE", "false")
    with obs_mlflow._allow_local_store("mlruns"):
        assert os.environ["MLFLOW_ALLOW_FILE_STORE"] == "false"
    assert os.environ["MLFLOW_ALLOW_FILE_STORE"] == "false"


def test_sqlite_backend_round_trips_metrics_without_file_store_flag(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("MLFLOW_ALLOW_FILE_STORE", raising=False)
    uri = f"sqlite:///{tmp_path / 'tracking.db'}"
    with obs_mlflow.start_run(tracking_uri=uri, experiment_name="sqlite", run_name="eval") as run:
        assert "MLFLOW_ALLOW_FILE_STORE" not in os.environ
        mlflow.log_metric("golden_passed", 1)
    client = MlflowClient(tracking_uri=uri)
    assert client.get_run(run.info.run_id).data.metrics["golden_passed"] == 1
    assert (tmp_path / "tracking.db").is_file()


def test_temporary_run_does_not_pin_an_environment_default(tmp_path, monkeypatch):
    monkeypatch.setenv("MLFLOW_TRACKING_URI", str(tmp_path / "first"))
    with obs_mlflow.start_run(
        tracking_uri=str(tmp_path / "target"), experiment_name="smoke", run_name="first"
    ):
        pass
    monkeypatch.setenv("MLFLOW_TRACKING_URI", str(tmp_path / "next"))
    assert mlflow.get_tracking_uri() == str(tmp_path / "next")
    assert not (tmp_path / "first").exists()
    assert not (tmp_path / "next").exists()
