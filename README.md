# aiinfra-e2e

Minimal scaffold for the AIInfra E2E LLM LoRA/QLoRA project.

## Setup

Use Python 3.11 or newer and run these commands from the repository root.
The CPU demo needs network access for package installation only.

```bash
python3 -m venv .venv
make setup-cpu
make smoke
```

For the GPU demo, create a separate project environment on a CUDA host and run
`make setup`. This installs the full `.[gpu]` extra including bitsandbytes, vLLM,
Locust and MLflow. The base editable install (`python -m pip install -e .`)
includes the training stack, the MLflow client with SQLite support and CPU tests.
`make setup-cpu` installs PyTorch from the CPU wheel index first.

See [WIKI.md](WIKI.md) for the Chinese walkthrough and troubleshooting guide.

## Lint

```bash
make lint
```

## Tests

```bash
make test
```

## Interview Demo

### Prerequisites

- Run the setup target for the intended environment first. When invoking scripts directly, set `PYTHON_BIN` to that environment’s interpreter or activate it.
- `scripts/smoke_cpu.sh` is CPU-only and self-contained. It validates the checked-in configs, writes an environment report, trains a seeded local GPT-2 model with LoRA for one CPU step and reloads the adapter for offline evaluation. It downloads no model or dataset.
- `scripts/e2e_gpu.sh` is for a GPU host with CUDA, an NVIDIA runtime, `vllm`, and `locust` available in the active Python environment.
- The default GPU configs point at real Hugging Face assets. If you are using gated weights, export the required Hugging Face credentials first; if you want different paths, override the config env vars shown below instead of editing the script.

### CPU smoke demo

```bash
PYTHON_BIN="$PWD/.venv/bin/python" bash scripts/smoke_cpu.sh
```

The default reports are `artifacts/env/env.json`,
`artifacts/runs/cpu-smoke-script/train.log` and
`artifacts/runs/offline-eval-smoke-script/eval_report.json`.
The random model may fail the golden prompts. Success means the training,
adapter reload, generation, scoring and MLflow logging completed.

### GPU end-to-end demo

Optional: start the observability stack first so MLflow, Prometheus, and Grafana are live during the demo.

```bash
make obs-up
```

Run the full GPU playbook with env-overridable config paths:

```bash
DATA_CONFIG=configs/data/alpaca_zh_51k.yaml \
TRAIN_CONFIG=configs/train/qwen2p5_7b_qlora_ddp4.yaml \
EVAL_CONFIG=configs/eval/offline.yaml \
SERVE_CONFIG=configs/serve/vllm_openai_lora.yaml \
LOADTEST_CONFIG=configs/serve/loadtest.yaml \
OBS_TRACKING_URI=mlruns \
OBS_EXPERIMENT_NAME=interview-demo \
bash scripts/e2e_gpu.sh
```

`e2e_gpu.sh` runs the stages in order: data sync, preprocess sample, train, offline eval, `serve --config`, and a headless Locust load test that writes HTML/JSON reports under the configured `output_dir`.

### Hugging Face host configuration notes

On the current GPU host, the verified Hugging Face environment looked like this:

- `HF_ENDPOINT=https://hf-mirror.com`
- `HF_HOME=/mnt/vtg_dataset/LLM`
- `hf auth whoami` reported `Not logged in`

`make e2e` still completed successfully in that setup because the checked-in scripts do not rely on a pre-existing local login for these public assets:

- model: `Qwen/Qwen2.5-7B-Instruct`
- dataset: `hfl/alpaca_zh_51k`

At runtime, `scripts/e2e_gpu.sh` preserves `HF_HOME` if it is already set, but it pins the actual cache directories used by the run to project-owned paths unless you override them explicitly:

- `HF_HUB_CACHE=artifacts/hf-cache/hub`
- `HF_DATASETS_CACHE=artifacts/hf-cache/datasets`
- `TRANSFORMERS_CACHE=artifacts/hf-cache/transformers`

That split is intentional: it lets the host keep its existing Hugging Face home directory while making the repo's downloads and dataset cache locations predictable and writable for the demo run.

If you need to use gated assets, export a valid Hugging Face token before running `make e2e`. If you want a different cache layout, override `HF_HOME`, `HF_HUB_CACHE`, `HF_DATASETS_CACHE`, and `TRANSFORMERS_CACHE` in the shell before invoking the script.

## Observability

Start the wrapper metrics endpoint first so Prometheus has something to scrape, then bring up the observability stack:

```bash
make obs-up
```

Stop it with:

```bash
make obs-down
```

Ports:

- MLflow: http://localhost:5000
- Prometheus: http://localhost:9090
- Grafana: http://localhost:3000 (default login: `admin` / `admin`)

Prometheus scrapes the wrapper metrics target from `WRAPPER_METRICS_TARGET`, which defaults to `host.docker.internal:9100` to match the serve wrapper's default Prometheus port.

On Linux, Docker may need host-gateway support for `host.docker.internal`; this compose file includes `extra_hosts: host.docker.internal:host-gateway`, but if your Docker setup does not support that alias you can set `WRAPPER_METRICS_TARGET` to another reachable host:port before running `make obs-up`.
