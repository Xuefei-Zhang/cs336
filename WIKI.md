# aiinfra-e2e 使用指南

这个仓库把指令微调、离线评估、推理服务和压测串成一套可检查的演示。第一次使用建议先跑 CPU 路径，检查训练步数、LoRA 权重、生成结果和 MLflow 记录，再决定是否准备 GPU 环境。

## 1. 在 CPU 上跑通一次

在仓库根目录使用 Python 3.11 或更高版本、Bash 和 GNU Make。安装时需要能访问 Python 包仓库和 PyTorch 的 CPU wheel 索引。安装好以后，CPU 演示可以断网运行。

```bash
python3 -m venv .venv
make setup-cpu
make lint
make test
make smoke
```

`make setup-cpu` 先从 CPU 索引安装 PyTorch，再执行 `pip install -e .`。已有合适 PyTorch 的环境也可以直接安装基础包。完整 GPU 依赖保留在 `make setup`，对应 `pip install -e '.[gpu]'`。两套环境分开建立，可以避免已有 CUDA 运行时和 CPU wheel 相互影响。

Make 目标默认使用 `.venv/bin/python`。`make smoke` 在项目没有 `.venv` 时使用当前路径里的 `python`，适合 CI 的可编辑安装。可用 `make PYTHON=/path/to/venv/bin/python smoke` 显式指定解释器。直接运行脚本时使用 `PYTHON_BIN`。

```bash
PYTHON_BIN="$PWD/.venv/bin/python" bash scripts/smoke_cpu.sh
```

### 读懂结果

脚本检查随仓库提交的 YAML，屏蔽 CUDA 和 Hugging Face 联网访问，再用固定种子 13 构造一层 GPT-2 和按词切分的词表。模型、分词器、三条本地 JSONL 样本都保留在训练目录。训练仍经过正常的 Dataset 加载、确定性划分、助手标签掩码、TRL SFTTrainer 和 PEFT LoRA。

训练结束后，脚本检查 `checkpoint-1` 的步数和损失值，从磁盘重载基础模型及适配器，按 `configs/eval/offline.yaml` 贪心生成，每条最多 8 个新 token。评估只对生成的续写计分。报告的 `generator.kind` 为 `local_random_gpt2_lora`，同时记录模型位置、适配器位置和种子。

| 默认位置 | 检查内容 |
| --- | --- |
| `artifacts/env/env.json` | Python、Torch 版本以及当前进程看到的 CUDA 状态 |
| `artifacts/runs/cpu-smoke-script/manifest.json` | 实际模型和数据目录、种子、配置散列、Git 版本和环境信息 |
| 同目录 `train.log` | JSON 格式的最终损失、训练行数、是否使用 QLoRA、恢复点和重试记录 |
| 同目录 `tiny-random-gpt2/`、`smoke-data/` | 可重新加载的随机基础模型、分词器和训练样本 |
| 同目录 `checkpoint-1/`、`lora_adapter/` | 一步训练状态和可单独加载的 LoRA 权重 |
| `artifacts/runs/offline-eval-smoke-script/eval_report.json` | 每条提示的真实输出、失败约束、长度和相邻重复率 |
| `mlruns/` | 默认的本地 MLflow 记录，训练和评估分别属于 `cpu-smoke-train` 和 `cpu-smoke-eval` |

```bash
cat artifacts/runs/cpu-smoke-script/train.log
cat artifacts/runs/offline-eval-smoke-script/eval_report.json
```

**脚本成功表示流程完成。** 随机模型只训练一步，不能据此推断问答质量。一次实际 CPU 运行中，三条样本有两条进入训练集，损失约 3.3556。两条评估输出都重复了 `assistant:`，分别触发缺少必含词和重复率过高，最终通过 0/2。请以本机报告为准，不同依赖版本可能产生不同数值。

### 换输出位置或跟踪后端

同名运行会复用磁盘目录。如果要保留多次实验，请为每次实验取不同的训练名和评估名。临时 YAML 在脚本退出时清理，清单中的临时路径主要用于核对散列。训练配置另存为 MLflow 的 `train.yaml`。

```bash
mkdir -p artifacts/demo
CPU_SMOKE_RUN_ROOT="$PWD/artifacts/demo/runs" \
CPU_SMOKE_RUN_NAME=trial-01 \
CPU_SMOKE_EVAL_RUN_NAME=eval-01 \
CPU_SMOKE_EVAL_EXPERIMENT=local-eval \
CPU_SMOKE_ENV_OUT="$PWD/artifacts/demo/env" \
CPU_SMOKE_TRACKING_URI="sqlite:///$PWD/artifacts/demo/tracking.db" \
make smoke
```

本地目录和 `file://` URI 会保留既有存储路径。对要求显式许可文件存储的 MLflow 版本，项目在本地记录期间临时设置 `MLFLOW_ALLOW_FILE_STORE=true`，退出或报错时恢复原设置。已有的显式设置优先。SQLite 和 HTTP URI 不会启用该开关。SQLite 数据库保存跟踪元数据，报告文件仍按 MLflow 的 artifact 路径保存。选择外部跟踪 URI 会主动连接相应服务，纯离线演示请使用默认目录或本地 SQLite。

## 2. 从配置追到实现

| 入口 | 职责与主要代码 |
| --- | --- |
| `Makefile`、`scripts/` | 选择解释器，准备临时配置，串起各阶段，清理本次启动的进程 |
| `src/aiinfra_e2e/cli.py`、`config.py` | Typer 命令分发和 Pydantic YAML 校验。具体配置模型拒绝未知字段 |
| `data/hf_sync.py`、`data/split.py` | 加载 Dataset，对连接或超时错误有限重试，按选定字段与行号的稳定散列分配训练、验证、测试样本 |
| `data/prompt_format.py`、`data/preprocess.py` | 构造 system、user、assistant 消息。优先用已配置的聊天模板，统一分词后将系统和用户前缀的标签设成 `-100` |
| `train/sft.py`、`train/qlora.py` | 加载模型、整理批次、执行 SFT、保存适配器。CPU 使用 LoRA，正常 CUDA 路径使用 4 位 NF4 QLoRA |
| `train/checkpointing.py`、`train/accelerate.py` | 选择恢复点，按配置限制显存不足时的重试次数，读取分布式进程信息 |
| `eval/offline.py`、`eval/golden.py` | 调用传入的生成函数，按长度、必含词、禁用词和相邻重复率评分，写 JSON |
| `obs/mlflow.py`、`manifest.py` | 管理训练、评估、压测的跟踪记录，写入训练清单 |
| `serve/vllm_server.py`、`serve/trace_run.py` | 组装 vLLM 子进程参数，探测就绪状态，渲染运行配置并采集文件 |
| `loadtest.py`、`scripts/loadtest_locust.py` | 构建 Locust 命令，校验 HTTP 和响应内容，将 HTML、JSON 报告记录到 MLflow |

表中的 Python 子目录均相对于 `src/aiinfra_e2e/`。命令入口按需加载训练依赖，因此可以先做轻量配置校验。

```bash
.venv/bin/python -m aiinfra_e2e.cli --help
.venv/bin/python -m aiinfra_e2e.cli env report --out artifacts/env
.venv/bin/python -m aiinfra_e2e.cli data --config configs/data/alpaca_zh_51k.yaml
.venv/bin/python -m aiinfra_e2e.cli train --config configs/train/qwen2p5_7b_qlora_ddp4.yaml
.venv/bin/python -m aiinfra_e2e.cli eval --config configs/eval/offline.yaml
.venv/bin/python -m aiinfra_e2e.cli loadtest --config configs/serve/loadtest.yaml
```

以上 `data`、顶层 `train`、`eval` 和 `loadtest` 命令只检查配置。需要训练时使用 `train sft`，启动服务时使用 `serve --config`。两者会实际加载资源。自定义训练需要分别传入 `--data-config`、`--train-config` 和 `--obs-config`。观测配置支持 `tracking_uri` 和 `experiment_name`。

数据配置可用 `prompt_field`、`response_field`、`text_field` 指定字段。划分哈希含原始行号，重排数据会改变分组。`resume_from_checkpoint: true` 选择步数最大的 `checkpoint-N`，字符串值指定路径。`oom_retries` 默认为 0。启用重试时优先缩小每卡批量，批量已为 1 时再缩小已配置的序列上限。

## 3. GPU 演示与服务边界

只在准备好 NVIDIA 运行时、兼容的 CUDA 环境、模型访问权限和足够显存后执行。新建 GPU 环境并完成 `make setup` 后，从仓库根目录运行。

```bash
make e2e
```

1. `scripts/e2e_gpu.sh` 优先保留已设置的非空 `CUDA_VISIBLE_DEVICES`。否则根据 `nvidia-smi` 选择空闲显存最多的一张卡。配置文件名中的 `ddp4` 不会自动拉起四个进程。
2. 脚本渲染临时服务和压测配置。若服务或指标端口被占用，则改选空闲端口，压测跟随最终服务端口。检查脚本打印的实际地址。
3. 默认访问 `hfl/alpaca_zh_51k` 和 `Qwen/Qwen2.5-7B-Instruct`，执行样本预处理和训练。缓存默认在 `artifacts/hf-cache/` 下，可覆盖 `HF_HUB_CACHE`、`HF_DATASETS_CACHE` 和 `TRANSFORMERS_CACHE`。
4. GPU 脚本保留现有的离线评估示例生成器，报告标记为 `prompt_echo`。它将提示文本加前缀后送入评分器，结果只用于检查评分和记录流程。要评估实际模型，请在 `run_offline_eval` 中提供真实生成函数。
5. 包装器启动 vLLM，通过 `/v1/models` 等待就绪，再由 Locust 请求 `/v1/chat/completions`。训练输出的适配器不会自动加载到本次服务，压测默认使用配置中的服务模型名。

各阶段可通过 `DATA_CONFIG`、`TRAIN_CONFIG`、`EVAL_CONFIG`、`SERVE_CONFIG`、`LOADTEST_CONFIG` 和 `OBS_CONFIG` 覆盖。未提供 `OBS_CONFIG` 时，训练和评估读取 `OBS_TRACKING_URI` 与 `OBS_EXPERIMENT_NAME`，压测使用自身配置中的 `obs`。

### 单独启动服务和压测

```bash
make serve SERVE_CONFIG=configs/serve/vllm_openai_lora.yaml
```

在另一个终端核对服务地址和模型名后，再向自己有权测试的实例发送请求。

```bash
make loadtest LOADTEST_HOST=http://127.0.0.1:8000 LOADTEST_USERS=1 LOADTEST_RUN_TIME=10s
```

单独执行 `make loadtest` 时，缺少 Locust 或未设置目标地址都会明确跳过。参数可用 `LOADTEST_SPAWN_RATE`、`LOADTEST_MODEL`、`LOADTEST_PROMPT`、`LOADTEST_MAX_TOKENS` 覆盖。报告默认在 `artifacts/runs/serve-loadtest/`，也可单独指定 `LOADTEST_HTML_REPORT` 和 `LOADTEST_JSON_REPORT`。HTML 和 JSON 的目标路径必须不同。文件名相同但目录不同时，MLflow 会分别存到 `html/` 和 `json/` 子目录。文件名不同时保留原来的附件路径。每次压测先在目标目录下单独写临时文件，确认两个文件均非空、JSON 为对象，再上传和替换目标文件。若子进程失败或产出不完整，旧报告保留，不会当成本轮结果。跟踪服务出错时保留本轮完整报告，并返回错误。多个任务需同时保留本地结果时，请各自指定不同的路径。

### 观测与追踪

`make obs-up` 和 `make obs-down` 管理 Docker Compose 中的 MLflow、Prometheus 和 Grafana。默认端口依次为 5000、9090 和 3000，包装器指标端口为 9100。启动观测栈不会把既有本地 `mlruns/` 自动同步到服务端。需要集中跟踪时在相应的运行配置中显式指定跟踪 URI。

`scripts/serve_trace_gpu23.sh` 默认使用 GPU 2、3 和主机特定的 Qwen3.5 本地权重配置。执行前核对 `SOURCE_SERVE_CONFIG`、设备和模型路径。`ENABLE_NSYS=1` 额外要求 NVIDIA Nsight Systems。追踪目录在 `artifacts/trace/<run-id>/`，包含生效配置、包装器日志、健康检查、模型列表、请求结果、指标和经过筛选的环境信息。在 `summary.txt` 中核对 `gpu_polling`。工具缺失时会说明跳过原因，没有数据时显示 `no samples`。只有 `nvidia-smi` 成功退出且返回格式正确的 GPU 记录，才列出 `gpu.csv` 路径。驱动的报错文字和失败命令留下的半截输出都会被忽略。分享追踪目录前应检查日志和请求内容。

## 4. 验证与排错

| 现象 | 核对方法 |
| --- | --- |
| Make 报缺少虚拟环境 | 在仓库根目录建立 `.venv` 后运行对应的安装目标，或通过 `PYTHON` 指定已有解释器 |
| CPU 上仍在访问 Hugging Face | 确认运行的是 `make smoke`。常规 `train sft` 传入远程模型 ID 时仍保留 CPU 微型 Hub 模型回退，数据集也取决于数据配置 |
| PEFT 导入 `LinearActivationQuantizedTensor` 失败 | 检查旧 PEFT 和 torchao 是否混装。建议在干净环境按项目依赖重新安装，已在 PEFT 0.19.1 上复跑 |
| 文件跟踪后端处于维护模式 | 检查是否显式设置了 `MLFLOW_ALLOW_FILE_STORE=false`。外部工具单独读取本地目录也可能需要显式许可。新实验可选择本地 SQLite |
| 训练集为空 | 先核对数据行数和 `train_ratio`。很小的样本集按散列划分后可能没有训练样本 |
| 评估成功但质量得分低 | 检查 `generator.kind`、每条输出和失败约束。随机模型和回显示例都不能代表真实业务模型质量 |
| 服务迟迟未就绪 | 检查服务子进程日志、显存、实际端口、模型访问权限和 `startup_timeout_seconds`，并核对 `/v1/models` 返回的模型名 |
| Grafana 无包装器指标 | 核对实际指标端口、绑定地址及容器对 `WRAPPER_METRICS_TARGET` 的可达性 |

可用以下命令单独复核主要回归用例。

```bash
.venv/bin/python -m pytest -q tests/test_train_smoke_cpu.py tests/test_label_masking.py tests/test_resume_checkpoint.py
.venv/bin/python -m pytest -q tests/test_obs_mlflow.py tests/test_golden_eval.py
.venv/bin/python -m pytest -q tests/test_loadtest_config.py tests/test_loadtest_runner.py tests/test_serve_trace_run.py
```

CPU 测试使用本地跟踪存储。压测和追踪测试使用隔离夹具，未发起真实 GPU 压测。真实 vLLM 测试要求 CUDA、vLLM、NVIDIA 运行时和显式的 `AIINFRA_E2E_VLLM_MODEL`，条件不齐时会跳过。历史 GPU 运行证据见 `docs/evidence/gpu-e2e-2026-04-16.md`，更多代码导读见 `docs/reviews/README.md`，单独的追踪入口说明见 `new_cmd.md`。

### 本次复验记录

下表列出能直接检查的运行证据。依赖升级、随机初始化和机器环境会影响具体数值。

| 场景 | 观察结果 |
| --- | --- |
| Python 3.11、CPU 版 PyTorch 2.16.0 | 使用与 CI 一致的安装入口，包依赖检查与 Ruff 通过。112 项测试通过，真实 vLLM 测试跳过 |
| Python 3.12 | Ruff 通过，同样是 112 项通过、1 项跳过 |
| 离线训练和复载 | 两个环境均得到第 1 步检查点，适配器的 LoRA B 矩阵有 1,152 个非零元素。两次复载后，生成结果都未通过两条质量约束 |
| 临时回环接口 | 用 Locust 2.48.0 复验时发送 3 次合成请求。核对模型名、含中文的提示、生成上限、HTML 与 JSON 文件、MLflow 附件。这个结果只验证参数和报告传递，不能代表推理吞吐量 |
