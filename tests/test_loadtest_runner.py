import json
import runpy
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from aiinfra_e2e.config import LoadTestConfig, ObsConfig, ServeConfig
from aiinfra_e2e.loadtest import run_loadtest

ROOT = Path(__file__).resolve().parents[1]


def _config(tmp_path: Path) -> LoadTestConfig:
    return LoadTestConfig(
        output_dir=str(tmp_path / "runs"),
        serve=ServeConfig(host="127.0.0.1", port=8701, model_id="base"),
        obs=ObsConfig(tracking_uri=str(tmp_path / "tracking"), experiment_name="benchmark"),
    )


@pytest.mark.parametrize("same_filename", [False, True])
def test_loadtest_logs_the_effective_command_and_both_override_paths(
    tmp_path, monkeypatch, read_mlflow_run, same_filename
):
    config = _config(tmp_path)
    locustfile = ROOT / "scripts/loadtest_locust.py"
    html = tmp_path / "reports A" / ("report" if same_filename else "run.html")
    summary = tmp_path / "reports B" / ("report" if same_filename else "run.json")
    overrides = {
        "LOADTEST_HOST": "http://example.invalid:8080",
        "LOADTEST_USERS": "5",
        "LOADTEST_SPAWN_RATE": "2.5",
        "LOADTEST_RUN_TIME": "3s",
        "LOADTEST_MODEL": "adapter",
        "LOADTEST_PROMPT": 'multi word "prompt"',
        "LOADTEST_MAX_TOKENS": "7",
        "LOADTEST_HTML_REPORT": str(html),
        "LOADTEST_JSON_REPORT": str(summary),
    }
    commands = []

    def record_invocation(command, *, check):
        assert check
        commands.append(command)
        Path(command[command.index("--html") + 1]).write_text("<html></html>")
        Path(command[command.index("--json-report") + 1]).write_text("{}")

    monkeypatch.setattr("aiinfra_e2e.loadtest.subprocess", SimpleNamespace(run=record_invocation))
    artifacts = run_loadtest(config, locustfile=locustfile, overrides=overrides)
    (command,) = commands
    html_temp, summary_temp = Path(command[-3]), Path(command[-1])
    for staged, final in ((html_temp, html), (summary_temp, summary)):
        assert staged.name == final.name
        assert staged.parent.parent == final.parent
        assert list(final.parent.iterdir()) == [final]
    assert html.read_text() == "<html></html>"
    assert summary.read_text() == "{}"
    assert commands == [
        [
            sys.executable,
            "-m",
            "locust",
            "-f",
            str(locustfile),
            "--headless",
            "--host",
            overrides["LOADTEST_HOST"],
            "-u",
            "5",
            "-r",
            "2.5",
            "-t",
            "3s",
            "--model",
            "adapter",
            "--prompt",
            overrides["LOADTEST_PROMPT"],
            "--max-tokens",
            "7",
            "--html",
            str(html_temp),
            "--json-report",
            str(summary_temp),
        ]
    ]
    assert config.users == 1
    assert artifacts.html_report_path == html
    assert artifacts.json_report_path == summary

    client, run = read_mlflow_run(config.obs.tracking_uri, "benchmark")
    assert run.data.params["target_host"] == overrides["LOADTEST_HOST"]
    assert run.data.params["users"] == "5"
    assert run.data.params["spawn_rate"] == "2.5"
    assert run.data.params["run_time"] == "3s"
    assert run.data.params["html_report"] == str(html)
    assert run.data.params["json_report"] == str(summary)
    for kind, source in (("html", html), ("json", summary)):
        directory = kind if same_filename else None
        expected = f"{kind}/{source.name}" if same_filename else source.name
        assert expected in {f.path for f in client.list_artifacts(run.info.run_id, path=directory)}
        saved = client.download_artifacts(run.info.run_id, expected)
        assert Path(saved).read_bytes() == source.read_bytes()


def test_gpu_launcher_uses_config_and_propagates_locust_failure(tmp_path, monkeypatch):
    config = _config(tmp_path)
    monkeypatch.setenv("LOADTEST_HOST", "do-not-use-this-host")

    def fail_locust(command, *, check):
        assert check
        assert command[command.index("--host") + 1] == config.serve.base_url
        assert command[command.index("--model") + 1] == config.serve.model_id
        raise subprocess.CalledProcessError(1, command)

    monkeypatch.setattr("aiinfra_e2e.loadtest.subprocess", SimpleNamespace(run=fail_locust))
    with pytest.raises(subprocess.CalledProcessError):
        run_loadtest(config, locustfile=ROOT / "scripts/loadtest_locust.py")
    assert not Path(config.obs.tracking_uri).exists()


@pytest.mark.parametrize("has_locust", [True, False])
def test_make_loadtest_skips_before_touching_configs_or_servers(tmp_path, monkeypatch, has_locust):
    # Run only the guard in a Python interpreter without third-party packages.
    python = tmp_path / "python"
    python.write_text(f'#!/bin/sh\nexec "{sys.executable}" -S "$@"\n', encoding="utf-8")
    python.chmod(0o755)
    monkeypatch.setenv("PYTHONPATH", str(tmp_path))
    if has_locust:
        (tmp_path / "locust.py").write_text("raise AssertionError()", encoding="utf-8")
    result = subprocess.run(
        [
            "make",
            "loadtest",
            f"PYTHON={python}",
            "LOADTEST_CONFIG=does-not-exist.yaml",
            "LOADTEST_HOST=" if has_locust else "LOADTEST_HOST=http://example.invalid",
        ],
        cwd=ROOT,
        text=True,
        capture_output=True,
        check=True,
    )
    assert "Skipping loadtest" in result.stdout
    assert ("set LOADTEST_HOST" if has_locust else "locust is not installed") in result.stdout


@pytest.mark.parametrize(
    ("status", "payload", "failure"),
    [
        (500, {}, "HTTP 500"),
        (200, json.JSONDecodeError("invalid", "!", 0), "not valid JSON"),
        (200, [], "did not include choices"),
        (200, {"choices": []}, "did not include choices"),
        (200, {"choices": [{"message": "ok"}]}, None),
    ],
)
def test_locust_task_scores_responses_inside_context(monkeypatch, status, payload, failure):
    monkeypatch.setitem(sys.modules, "locust", None)
    script = runpy.run_path(str(ROOT / "scripts/loadtest_locust.py"))
    options = SimpleNamespace(prompt="hi", model="demo", max_tokens=3)
    client = MagicMock()
    user = SimpleNamespace(environment=SimpleNamespace(parsed_options=options), client=client)
    response = client.post.return_value.__enter__.return_value
    response.status_code = status
    if isinstance(payload, Exception):
        response.json.side_effect = payload
    else:
        response.json.return_value = payload

    script["OpenAIChatUser"].chat_completion(user)
    assert client.post.call_args.kwargs["catch_response"] is True
    client.post.return_value.__exit__.assert_called_once()
    if failure is None:
        response.failure.assert_not_called()
    else:
        response.failure.assert_called_once()
        assert failure in response.failure.call_args.args[0]


def test_missing_reports_are_not_logged_as_a_successful_benchmark(tmp_path, monkeypatch):
    config = _config(tmp_path)
    monkeypatch.setattr(
        "aiinfra_e2e.loadtest.subprocess", SimpleNamespace(run=lambda *args, **kwargs: None)
    )
    with pytest.raises(FileNotFoundError, match="locust_report.html"):
        run_loadtest(config, locustfile=ROOT / "scripts/loadtest_locust.py")
    assert not Path(config.obs.tracking_uri).exists()


@pytest.mark.parametrize(
    ("new_json", "error"),
    [
        (None, FileNotFoundError),
        ("", ValueError),
        ("{bad json", json.JSONDecodeError),
        ("[]", TypeError),
    ],
)
def test_repeat_loadtest_cannot_reuse_or_overwrite_previous_reports(
    tmp_path, monkeypatch, new_json, error
):
    config = _config(tmp_path)
    directory = Path(config.output_dir) / "loadtest-1u"
    directory.mkdir(parents=True)
    html, summary = directory / "locust_report.html", directory / "locust_report.json"
    html.write_text("<p>previous</p>")
    summary.write_text('{"requests": 89}')

    def partial_reports(command, *, check):
        Path(command[command.index("--html") + 1]).write_text("<p>new</p>")
        if new_json is not None:
            Path(command[command.index("--json-report") + 1]).write_text(new_json)

    monkeypatch.setattr("aiinfra_e2e.loadtest.subprocess", SimpleNamespace(run=partial_reports))
    with pytest.raises(error):
        run_loadtest(config, locustfile=ROOT / "scripts/loadtest_locust.py")
    assert html.read_text() == "<p>previous</p>"
    assert summary.read_text() == '{"requests": 89}'
    assert set(directory.iterdir()) == {html, summary}
    assert not Path(config.obs.tracking_uri).exists()


def test_reports_survive_a_tracking_error(tmp_path, monkeypatch):
    config = _config(tmp_path)
    directory = Path(config.output_dir) / "loadtest-1u"
    directory.mkdir(parents=True)
    (directory / "locust_report.html").write_text("old")
    (directory / "locust_report.json").write_text("{}")

    def complete(command, *, check):
        Path(command[command.index("--html") + 1]).write_text("<p>new</p>")
        Path(command[command.index("--json-report") + 1]).write_text('{"requests": 2}')

    def offline(**kwargs):
        raise ConnectionError("offline")

    monkeypatch.setattr("aiinfra_e2e.loadtest.subprocess", SimpleNamespace(run=complete))
    monkeypatch.setattr("aiinfra_e2e.loadtest.log_loadtest_reports", offline)
    with pytest.raises(ConnectionError, match="offline"):
        run_loadtest(config, locustfile=ROOT / "scripts/loadtest_locust.py")
    assert (directory / "locust_report.html").read_text() == "<p>new</p>"
    assert (directory / "locust_report.json").read_text() == '{"requests": 2}'


def test_reject_colliding_artifact_paths(tmp_path, monkeypatch):
    def should_not_start(*args, **kwargs):
        pytest.fail("invalid report destinations must fail before a load test")

    monkeypatch.setattr("aiinfra_e2e.loadtest.subprocess", SimpleNamespace(run=should_not_start))
    with pytest.raises(ValueError, match="distinct paths"):
        run_loadtest(
            _config(tmp_path),
            locustfile=ROOT / "scripts/loadtest_locust.py",
            overrides={
                "LOADTEST_HTML_REPORT": str(tmp_path / "report"),
                "LOADTEST_JSON_REPORT": str(tmp_path / "report"),
            },
        )
