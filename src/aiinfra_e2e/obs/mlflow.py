"""Shared MLflow setup helpers."""

from __future__ import annotations

import os
from collections.abc import Iterator
from contextlib import contextmanager
from threading import RLock
from urllib.parse import urlsplit

import mlflow
from mlflow.exceptions import MlflowException

# MLflow's fluent tracking URI and file-store opt-in are process-wide.
_tracking_lock = RLock()


@contextmanager
def _allow_local_store(tracking_uri: str) -> Iterator[None]:
    """Honor configured file paths on MLflow 3.19+ without changing other backends."""

    is_file = urlsplit(tracking_uri).scheme in {"", "file"} and tracking_uri != "databricks"
    key = "MLFLOW_ALLOW_FILE_STORE"
    if not is_file or key in os.environ:
        yield
        return

    os.environ[key] = "true"
    try:
        yield
    finally:
        os.environ.pop(key, None)


def configure_tracking(*, tracking_uri: str, experiment_name: str) -> None:
    """Explicitly configure the process-wide MLflow destination and active experiment."""

    with _tracking_lock, _allow_local_store(tracking_uri):
        mlflow.set_tracking_uri(tracking_uri)
        mlflow.set_experiment(experiment_name)


def _experiment_id(name: str) -> str:
    # Pass the ID to start_run rather than replacing the caller's active experiment.
    experiment = mlflow.get_experiment_by_name(name)
    if experiment is None:
        try:
            return mlflow.create_experiment(name)
        except MlflowException as exc:
            if exc.error_code != "RESOURCE_ALREADY_EXISTS":
                raise
            # Another process created it between lookup and creation.
            experiment = mlflow.get_experiment_by_name(name)
            if experiment is None:
                raise
    return experiment.experiment_id


@contextmanager
def _suspend_tracking_env() -> Iterator[None]:
    # An ambient run ID silently resumes an unrelated run. Temporarily removing the
    # URI also distinguishes an environment default from a programmatic override.
    keys = ("MLFLOW_TRACKING_URI", "MLFLOW_RUN_ID")
    previous = {key: os.environ.pop(key, None) for key in keys}
    try:
        yield
    finally:
        for key, value in previous.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value


@contextmanager
def start_run(*, tracking_uri: str, experiment_name: str, run_name: str) -> Iterator[object]:
    """Open a fresh run and restore the caller's tracking settings on every exit."""

    with _tracking_lock, _allow_local_store(tracking_uri), _suspend_tracking_env():
        previous_uri = mlflow.get_tracking_uri() if mlflow.is_tracking_uri_set() else None
        try:
            mlflow.set_tracking_uri(tracking_uri)
            experiment_id = _experiment_id(experiment_name)
            with mlflow.start_run(run_name=run_name, experiment_id=experiment_id) as active_run:
                yield active_run
        finally:
            mlflow.set_tracking_uri(previous_uri)
