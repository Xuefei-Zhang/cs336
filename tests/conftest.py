"""Shared assertions for tests that inspect temporary MLflow file stores."""

from pathlib import Path

import pytest


@pytest.fixture
def read_mlflow_run(monkeypatch):
    def read(uri: str | Path, experiment_name: str):
        from mlflow.tracking import MlflowClient

        # Enable the client only after the code under test has written its run.
        monkeypatch.setenv("MLFLOW_ALLOW_FILE_STORE", "true")
        client = MlflowClient(tracking_uri=str(uri))
        experiment = client.get_experiment_by_name(experiment_name)
        assert experiment is not None
        runs = client.search_runs(experiment_ids=[experiment.experiment_id])
        assert len(runs) == 1
        return client, runs[0]

    return read
