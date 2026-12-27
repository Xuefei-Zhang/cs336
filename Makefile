PYTHON := .venv/bin/python
TORCH_CPU_INDEX ?= https://download.pytorch.org/whl/cpu
SERVE_CONFIG ?= configs/serve/vllm_openai_lora.yaml
LOADTEST_CONFIG ?= configs/serve/loadtest.yaml
LOADTEST_HOST ?=
LOADTEST_USERS ?=
LOADTEST_SPAWN_RATE ?=
LOADTEST_RUN_TIME ?=
LOADTEST_PROMPT ?=
LOADTEST_MAX_TOKENS ?=
LOADTEST_MODEL ?=
LOADTEST_HTML_REPORT ?=
LOADTEST_JSON_REPORT ?=

.PHONY: ensure-venv setup setup-cpu lint test smoke e2e obs-up obs-down serve loadtest

ensure-venv:
	@if [ ! -x "$(PYTHON)" ]; then \
		printf 'Missing project virtualenv Python: %s\n' "$(PYTHON)"; \
		printf 'Create it first, for example:\n'; \
		printf '  python3 -m venv .venv\n'; \
		printf '  .venv/bin/python -m pip install -U pip\n'; \
		exit 1; \
	fi

# Keep the full GPU demo available via the original setup target.
setup: ensure-venv
	$(PYTHON) -m pip install -e '.[gpu]'

setup-cpu: ensure-venv
	$(PYTHON) -m pip install --index-url "$(TORCH_CPU_INDEX)" torch
	$(PYTHON) -m pip install -e .

lint: ensure-venv
	$(PYTHON) -m ruff check .

test: ensure-venv
	$(PYTHON) -m pytest -q

# CI installs the package in the active Python environment without creating .venv.
# Prefer the project interpreter when available. A command-line PYTHON still wins.
smoke: PYTHON := $(or $(wildcard .venv/bin/python),$(shell command -v python))
smoke: ensure-venv
	PYTHON_BIN="$(PYTHON)" bash scripts/smoke_cpu.sh

e2e: ensure-venv
	PYTHON_BIN="$(PYTHON)" bash scripts/e2e_gpu.sh

obs-up:
	docker compose -f docker/compose.yaml up -d

obs-down:
	docker compose -f docker/compose.yaml down

serve: ensure-venv
	$(PYTHON) -m aiinfra_e2e.cli serve --config $(SERVE_CONFIG)

# Command-line and inherited LOADTEST_* overrides reach the launcher as environment
# variables, so prompts and paths never need interpolation into a shell command.
loadtest: export LOADTEST_CONFIG := $(LOADTEST_CONFIG)
loadtest: ensure-venv
	@"$(PYTHON)" scripts/run_loadtest.py
