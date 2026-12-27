"""Helpers for OpenAI-compatible Locust load tests."""

from __future__ import annotations

import json
import subprocess
import sys
from collections.abc import Mapping
from contextlib import ExitStack
from dataclasses import dataclass, replace
from pathlib import Path
from tempfile import TemporaryDirectory

import mlflow

from aiinfra_e2e.config import LoadTestConfig
from aiinfra_e2e.obs.mlflow import start_run as start_mlflow_run

CHAT_COMPLETIONS_ENDPOINT = "/v1/chat/completions"


@dataclass(frozen=True)
class LoadTestArtifacts:
    run_id: str
    run_dir: Path
    html_report_path: Path
    json_report_path: Path


def resolve_loadtest_run_id(config: LoadTestConfig) -> str:
    if config.run_name:
        return config.run_name
    return f"loadtest-{config.users}u"


def resolve_loadtest_artifacts(config: LoadTestConfig) -> LoadTestArtifacts:
    run_id = resolve_loadtest_run_id(config)
    run_dir = Path(config.output_dir) / run_id
    return LoadTestArtifacts(
        run_id=run_id,
        run_dir=run_dir,
        html_report_path=run_dir / "locust_report.html",
        json_report_path=run_dir / "locust_report.json",
    )


def build_chat_completions_payload(config: LoadTestConfig) -> dict[str, object]:
    model = config.serve.served_model_name or config.serve.model_id
    if model is None:
        raise ValueError("Load test config must define serve.served_model_name or serve.model_id")
    return {
        "model": model,
        "messages": [{"role": "user", "content": config.prompt}],
        "max_tokens": config.max_tokens,
    }


def log_loadtest_reports(
    *,
    config: LoadTestConfig,
    artifacts: LoadTestArtifacts,
    target_host: str | None = None,
    sources: tuple[Path, Path] | None = None,
) -> None:
    with start_mlflow_run(
        tracking_uri=config.obs.tracking_uri,
        experiment_name=config.obs.experiment_name,
        run_name=artifacts.run_id,
    ):
        _ = mlflow.log_params(
            {
                "endpoint": CHAT_COMPLETIONS_ENDPOINT,
                "html_report": str(artifacts.html_report_path),
                "json_report": str(artifacts.json_report_path),
                "target_host": target_host or config.serve.base_url,
                "users": str(config.users),
                "spawn_rate": str(config.spawn_rate),
                "run_time": config.run_time,
            }
        )
        reports = sources or (artifacts.html_report_path, artifacts.json_report_path)
        same_name = reports[0].name == reports[1].name
        for kind, source in zip(("html", "json"), reports, strict=True):
            if source.is_file():
                mlflow.log_artifact(str(source), artifact_path=kind if same_name else None)


def run_loadtest(
    config: LoadTestConfig,
    *,
    locustfile: Path,
    overrides: Mapping[str, str] | None = None,
) -> LoadTestArtifacts:
    """Run Locust and track the effective settings and reports from this invocation."""

    options = overrides or {}
    fields = config.model_dump()
    for field in ("users", "spawn_rate", "run_time", "prompt", "max_tokens"):
        if value := options.get(f"LOADTEST_{field.upper()}"):
            fields[field] = value
    if model := options.get("LOADTEST_MODEL"):
        fields["serve"]["served_model_name"] = model
    effective = LoadTestConfig.model_validate(fields)
    target_host = options.get("LOADTEST_HOST") or effective.serve.base_url
    payload = build_chat_completions_payload(effective)
    defaults = resolve_loadtest_artifacts(effective)
    artifacts = replace(
        defaults,
        html_report_path=Path(options.get("LOADTEST_HTML_REPORT") or defaults.html_report_path),
        json_report_path=Path(options.get("LOADTEST_JSON_REPORT") or defaults.json_report_path),
    )
    reports = (artifacts.html_report_path, artifacts.json_report_path)
    if reports[0].resolve() == reports[1].resolve():
        raise ValueError("HTML and JSON reports must have distinct paths")
    for report in reports:
        if report.is_dir():
            raise IsADirectoryError(report)
        report.parent.mkdir(parents=True, exist_ok=True)

    command = [
        sys.executable,
        "-m",
        "locust",
        "-f",
        str(locustfile),
        "--headless",
        "--host",
        target_host,
        "-u",
        str(effective.users),
        "-r",
        str(effective.spawn_rate),
        "-t",
        effective.run_time,
        "--model",
        str(payload["model"]),
        "--prompt",
        effective.prompt,
        "--max-tokens",
        str(effective.max_tokens),
    ]

    # A run name may be reused. Isolate both outputs so a missing report
    # cannot silently reuse a previous result, even on concurrent runs.
    with ExitStack() as stack:

        def stage(path: Path) -> Path:
            directory = stack.enter_context(TemporaryDirectory(prefix=".locust-", dir=path.parent))
            return Path(directory) / path.name

        html, summary = (stage(path) for path in reports)
        command.extend(["--html", str(html), "--json-report", str(summary)])
        subprocess.run(command, check=True)
        for source in (html, summary):
            if not source.is_file():
                raise FileNotFoundError(f"Locust did not write the expected report: {source}")
            if not source.stat().st_size:
                raise ValueError(f"Locust wrote an empty report: {source}")
        if not isinstance(json.loads(summary.read_text(encoding="utf-8")), dict):
            raise TypeError("Locust summary must be a JSON object")
        try:
            log_loadtest_reports(
                config=effective,
                artifacts=artifacts,
                target_host=target_host,
                sources=(html, summary),
            )
        finally:
            # Retain this run locally even when the tracking service is down.
            html.replace(artifacts.html_report_path)
            summary.replace(artifacts.json_report_path)
    return artifacts
