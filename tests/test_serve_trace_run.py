from __future__ import annotations

import json
import socket
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

import pytest

from aiinfra_e2e.config import ServeConfig, load_yaml
from aiinfra_e2e.serve.trace_run import probe_models, render_effective_serve_config, scrape_metrics


def _bind_listener() -> tuple[socket.socket, int]:
    sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    sock.bind(("127.0.0.1", 0))
    sock.listen(1)
    return sock, int(sock.getsockname()[1])


def test_render_effective_serve_config_picks_free_ports_and_writes_yaml(tmp_path: Path) -> None:
    port_sock, busy_port = _bind_listener()
    metrics_sock, busy_metrics_port = _bind_listener()
    source_config = tmp_path / "serve.yaml"
    output_config = tmp_path / "serve.effective.yaml"
    _ = source_config.write_text(
        (
            f"host: 0.0.0.0\n"
            f"port: {busy_port}\n"
            f"model_id: /models/qwen\n"
            f"served_model_name: qwen-trace\n"
            f"metrics_host: 127.0.0.1\n"
            f"metrics_port: {busy_metrics_port}\n"
            f"tensor_parallel_size: 2\n"
            f"gpu_memory_utilization: 0.9\n"
            "extra_args:\n"
            "  - --max-model-len\n"
            '  - "131072"\n'
        ),
        encoding="utf-8",
    )

    try:
        config = render_effective_serve_config(source_config, output_config)
    finally:
        port_sock.close()
        metrics_sock.close()

    written = load_yaml(output_config, ServeConfig)

    assert output_config.exists()
    assert config.port != busy_port
    assert config.metrics_port != busy_metrics_port
    assert config.metrics_port != config.port
    assert config.model_id == "/models/qwen"
    assert config.tensor_parallel_size == 2
    assert written == config


def test_probe_models_writes_models_json(tmp_path: Path, monkeypatch) -> None:
    output_path = tmp_path / "models.json"
    expected_payload = {"data": [{"id": "qwen-trace"}]}

    def _fake_openai_request(base_url: str, path: str, *, timeout: float = 5.0):
        assert base_url == "http://127.0.0.1:8001"
        assert path == "/v1/models"
        assert timeout == 7.5
        return expected_payload

    monkeypatch.setattr("aiinfra_e2e.serve.trace_run.openai_request", _fake_openai_request)

    payload = probe_models("http://127.0.0.1:8001", output_path, timeout=7.5)

    assert payload == expected_payload
    assert json.loads(output_path.read_text(encoding="utf-8")) == expected_payload


def test_scrape_metrics_writes_prometheus_text(tmp_path: Path) -> None:
    output_path = tmp_path / "metrics.prom"
    expected_text = "# HELP wrapper_gpu_memory_bytes demo\nwrapper_gpu_memory_bytes 0.0\n"

    class _Handler(BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            if self.path != "/metrics":
                self.send_response(404)
                self.end_headers()
                return
            encoded = expected_text.encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "text/plain; version=0.0.4")
            self.send_header("Content-Length", str(len(encoded)))
            self.end_headers()
            self.wfile.write(encoded)

        def log_message(self, format: str, *args: object) -> None:  # pragma: no cover
            return

    server = HTTPServer(("127.0.0.1", 0), _Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()

    try:
        body = scrape_metrics(
            f"http://127.0.0.1:{server.server_address[1]}/metrics",
            output_path,
            timeout=5.0,
        )
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5.0)

    assert body == expected_text
    assert output_path.read_text(encoding="utf-8") == expected_text


@pytest.mark.parametrize(
    "poll", ["missing", "failed", "diagnostic", "partial", "malformed", "recorded"]
)
def test_trace_shell_exports_artifact_paths_redacts_env_and_reaps_its_wrapper(tmp_path, poll):
    """Exercise Bash, file writes and signal handling with no GPU or network service."""
    import shutil
    import subprocess
    import sys
    from textwrap import dedent

    root = Path(__file__).resolve().parents[1]
    script = root / "scripts/serve_trace_gpu23.sh"
    tools = tmp_path / "tools"
    tools.mkdir()
    # Explicit PATH excludes all GPU tools, including a host's nvidia-smi.
    for name in ("cat", "dirname", "mkdir", "mktemp", "rm", "tee"):
        (tools / name).symlink_to(shutil.which(name))
    if poll != "missing":
        for name in ("date", "sleep"):
            (tools / name).symlink_to(shutil.which(name))
        fake = tools / "nvidia-smi"
        sample = {
            "recorded": (
                "echo '0,Fixture,20,24,8000,30'; "
                "echo '1, Fixture 2, [N/A], 124, 12345, 95.36'"
            ),
            "failed": "echo broken >&2; exit 1",
            "diagnostic": "echo 'No devices were found'; exit 1",
            "partial": "echo '0,Fixture,20,24,8000,30'; exit 1",
            "malformed": (
                "echo 'No devices were found'; echo '0,Only two columns'; "
                "echo '3,Fixture,broken,24,8000,20'"
            ),
        }[poll]
        fake.write_text(f"#!/bin/sh\n{sample}\n")
        fake.chmod(0o755)
    source = tmp_path / "serve.yaml"
    source.write_text(
        "model_id: test-only\nhost: 127.0.0.1\nstartup_timeout_seconds: 5\n", encoding="utf-8"
    )
    output = tmp_path / "trace"
    python = tools / "trace-python"
    python.write_text(
        f"#!{sys.executable}\n"
        + dedent(
            """
            from io import BytesIO
            import os
            from pathlib import Path
            import signal
            import sys
            from types import SimpleNamespace

            from aiinfra_e2e.serve import trace_run, vllm_server

            output = Path(os.environ["TRACE_RUN_DIR"])
            if sys.argv[1] == "-":
                def fixture_response(url, timeout):
                    body = BytesIO(b"fixture")
                    body.status = 200
                    return body

                def fixture_request(base_url, path, **kwargs):
                    if not (output / "started").exists():
                        raise ConnectionError("test wrapper starting")
                    return {"path": path}

                trace_run._open_url = fixture_response
                trace_run.openai_request = fixture_request
                exec(sys.stdin.read())
            elif sys.argv[3] == "serve":
                signal.alarm(10)
                server = SimpleNamespace(
                    start=lambda: (output / "started").touch(),
                    stop=lambda: (output / "stopped").touch(),
                    metrics=SimpleNamespace(update_gpu_memory=lambda: None),
                )
                vllm_server.ManagedVLLMServer = lambda config: server
                before = signal.getsignal(signal.SIGTERM)
                print("fixture wrapper", flush=True)
                vllm_server.run_vllm_server_from_config(None)
                assert signal.getsignal(signal.SIGTERM) == before
                (output / "restored").touch()
            else:
                assert sys.argv[3:5] == ["env", "report"]
            """
        ),
        encoding="utf-8",
    )
    python.chmod(0o755)
    completed = subprocess.run(
        [
            "/usr/bin/env",
            "-i",
            f"PATH={tools}",
            f"PYTHON_BIN={python}",
            f"PYTHONPATH={root / 'src'}",
            "PYTHONDONTWRITEBYTECODE=1",
            f"HOME={tmp_path}",
            f"TMPDIR={tmp_path}",
            f"SOURCE_SERVE_CONFIG={source}",
            f"HF_HOME={tmp_path / 'hf'}",
            f"HF_HUB_CACHE={tmp_path / 'hub'}",
            f"HF_DATASETS_CACHE={tmp_path / 'datasets'}",
            f"TRANSFORMERS_CACHE={tmp_path / 'transformers'}",
            f"TRACE_ROOT_BASE={tmp_path}",
            f"TRACE_RUN_DIR={output}",
            "TRACE_RUN_NAME=fixture",
            "HF_TOKEN=synthetic-credential",
            "SERVE_PROMPT=fixture-private-text",
            "/bin/bash",
            str(script),
        ],
        cwd=tmp_path,
        env={},
        text=True,
        capture_output=True,
        check=False,  # Include the wrapper stderr in the assertion below.
        timeout=16,
    )
    assert completed.returncode == 0, completed.stderr
    assert (output / "stopped").exists()
    assert (output / "restored").exists()
    assert (output / "serve.log").read_text().strip() == "fixture wrapper"
    assert json.loads((output / "health.json").read_text())["status"] == 200
    assert json.loads((output / "models.json").read_text())["path"] == "/v1/models"
    assert json.loads((output / "smoke_chat.json").read_text())["path"] == "/v1/chat/completions"
    assert (output / "metrics.prom").read_text() == "fixture"
    snapshot = (output / "env.txt").read_text()
    assert "CUDA_VISIBLE_DEVICES=2,3" in snapshot
    assert "synthetic-credential" not in snapshot
    assert "fixture-private-text" not in snapshot
    assert not list(tmp_path.glob("aiinfra-e2e-serve-trace.*"))
    summary = (output / "summary.txt").read_text()
    gpu_log = output / "gpu.csv"
    if poll == "recorded":
        assert "gpu_polling=recorded" in summary
        assert f"gpu_log={gpu_log}" in summary
        assert "0,Fixture,20,24,8000,30" in gpu_log.read_text()
        assert "1, Fixture 2, [N/A], 124, 12345, 95.36" in gpu_log.read_text()
    else:
        assert "gpu_log=" not in summary
        if poll == "missing":
            assert "gpu_polling=skipped (nvidia-smi not found)" in summary
            assert not gpu_log.exists()
        else:
            assert "gpu_polling=no samples" in summary
            assert len(gpu_log.read_text().splitlines()) == 1
