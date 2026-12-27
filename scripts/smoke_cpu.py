"""Local inputs and one-step CPU LoRA demo for scripts/smoke_cpu.sh."""

from __future__ import annotations

import json
import math
import os
from pathlib import Path

import torch
import yaml
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import WhitespaceSplit

from aiinfra_e2e.config import EvalConfig, ServeConfig, load_yaml
from aiinfra_e2e.data.prompt_format import build_messages, render_prompt
from aiinfra_e2e.eval.offline import Generator, run_offline_eval
from aiinfra_e2e.train.sft import CPU_SMOKE_MAX_LENGTH, run_sft_from_paths
from aiinfra_e2e.train.trl_compat import disable_torchvision_if_broken

REPO_ROOT = Path(__file__).resolve().parents[1]
SEED = 13
ROWS = [
    {"instruction": "Say hi", "input": "", "output": "hi"},
    {"instruction": "Say bye", "input": "", "output": "bye"},
    {"instruction": "Count", "input": "1 2", "output": "3"},
]


def _prompt(instruction: str) -> str:
    return render_prompt(build_messages(instruction=instruction)) + "\nassistant:"


def _save_tiny_model(model_dir: Path, eval_config: EvalConfig) -> None:
    """Create and persist a seeded random GPT-2 and matching word-level tokenizer."""

    from transformers import GPT2Config, GPT2LMHeadModel, PreTrainedTokenizerFast

    texts = [
        render_prompt(
            build_messages(
                instruction=row["instruction"], output=row["output"], input_text=row["input"]
            )
        )
        for row in ROWS
    ]
    texts.extend(_prompt(case.prompt) for case in eval_config.golden_prompts)
    vocabulary = ["<pad>", "<unk>", "<eos>"] + sorted(set(" ".join(texts).split()))
    backend = Tokenizer(WordLevel(dict(zip(vocabulary, range(len(vocabulary)))), unk_token="<unk>"))
    backend.pre_tokenizer = WhitespaceSplit()
    tokenizer = PreTrainedTokenizerFast(
        tokenizer_object=backend,
        pad_token="<pad>",
        unk_token="<unk>",
        eos_token="<eos>",
        bos_token="<eos>",
        model_max_length=CPU_SMOKE_MAX_LENGTH,
    )
    config = GPT2Config(
        vocab_size=len(tokenizer),
        n_positions=CPU_SMOKE_MAX_LENGTH,
        n_embd=32,
        n_layer=1,
        n_head=2,
        pad_token_id=tokenizer.pad_token_id,
        eos_token_id=tokenizer.eos_token_id,
        bos_token_id=tokenizer.eos_token_id,
    )
    torch.manual_seed(SEED)
    GPT2LMHeadModel(config).save_pretrained(model_dir)
    tokenizer.save_pretrained(model_dir)


def _load_generator(model_dir: Path, adapter_dir: Path) -> Generator:
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(model_dir, local_files_only=True)
    base = AutoModelForCausalLM.from_pretrained(model_dir, local_files_only=True)
    model = PeftModel.from_pretrained(base, str(adapter_dir), local_files_only=True).eval()

    @torch.inference_mode()
    def generate(prompt: str) -> str:
        inputs = tokenizer(_prompt(prompt), return_tensors="pt", return_token_type_ids=False)
        tokens = model.generate(**inputs, do_sample=False, max_new_tokens=8)
        return tokenizer.decode(tokens[0, inputs.input_ids.shape[1] :], skip_special_tokens=True)

    return generate


def main() -> None:
    load_yaml(REPO_ROOT / "configs/serve/vllm_openai_lora.yaml", ServeConfig)
    eval_config = load_yaml(REPO_ROOT / "configs/eval/offline.yaml", EvalConfig)
    root = Path(os.environ["RUN_ROOT"]).resolve()
    train_name = os.environ["TRAIN_RUN_NAME"]
    eval_config.output_dir = str(root)
    eval_config.run_name = os.environ["EVAL_RUN_NAME"]
    tracking_uri = os.environ["TRACKING_URI"]
    tmp = Path(os.environ["TMP_DIR"])

    # Keep the local base model so the saved adapter remains usable after cleanup.
    model_dir = root / train_name / "tiny-random-gpt2"
    data_dir = root / train_name / "smoke-data"
    data_dir.mkdir(parents=True, exist_ok=True)
    (data_dir / "train.jsonl").write_text(
        "".join(json.dumps(row) + "\n" for row in ROWS), encoding="utf-8"
    )
    disable_torchvision_if_broken()
    _save_tiny_model(model_dir, eval_config)

    configs = {
        "data": {
            "dataset_id": str(data_dir),
            "train_ratio": 0.8,
            "val_ratio": 0.1,
            "split_key_fields": ["instruction", "output"],
        },
        "train": {
            "model_id": str(model_dir),
            "output_dir": str(root),
            "run_name": train_name,
            "seed": SEED,
            "max_steps": 1,
            "save_steps": 1,
            "learning_rate": 0.0005,
            "lora_r": 4,
            "lora_alpha": 8,
            "lora_dropout": 0.0,
            "gradient_checkpointing": False,
        },
        "obs": {"tracking_uri": tracking_uri, "experiment_name": "cpu-smoke-train"},
    }
    for name, config in configs.items():
        (tmp / f"{name}.yaml").write_text(yaml.safe_dump(config), encoding="utf-8")
    run_dir = run_sft_from_paths(
        data_config_path=tmp / "data.yaml",
        train_config_path=tmp / "train.yaml",
        obs_config_path=tmp / "obs.yaml",
    )
    summary = json.loads((run_dir / "train.log").read_text(encoding="utf-8"))
    state_path = run_dir / "checkpoint-1" / "trainer_state.json"
    state = json.loads(state_path.read_text(encoding="utf-8"))
    if state["global_step"] != 1 or not math.isfinite(summary["final_loss"]):
        raise RuntimeError("Expected one CPU training step with a finite loss.")
    adapter_dir = run_dir / "lora_adapter"
    result = run_offline_eval(
        eval_config=eval_config,
        obs_tracking_uri=tracking_uri,
        obs_experiment_name=os.environ["EVAL_EXPERIMENT"],
        generator=_load_generator(model_dir, adapter_dir),
        generation_info={
            "kind": "local_random_gpt2_lora",
            "base_model": str(model_dir),
            "adapter": str(adapter_dir),
            "seed": str(SEED),
        },
    )
    print(f"CPU smoke train run: {run_dir}")
    print(f"CPU smoke eval report: {result.report_path}")
    passed = sum(case.passed for case in result.golden_results)
    print(f"Random tiny GPT-2 + LoRA: {passed}/{len(result.golden_results)} golden prompts passed.")


if __name__ == "__main__":
    main()
