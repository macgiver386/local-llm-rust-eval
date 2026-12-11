#!/usr/bin/env python3
"""RL / GRPO training of thinkingmachines/Inkling-2-Mini with local Rust cargo/clippy/test grader
using Thinking Machines Lab's Tinker (tinker-cookbook).

Usage:
  export TINKER_API_KEY="..."
  .venv/bin/python scripts/train_rl_rust.py
  # Optionally start from an SFT checkpoint on Tinker:
  .venv/bin/python scripts/train_rl_rust.py load_checkpoint_path="tinker://<run-id>/weights/final"
"""
from __future__ import annotations

import asyncio
import pathlib
import sys

import chz

from tinker_cookbook import cli_utils, model_info
from tinker_cookbook.rl import train
from tinker_cookbook.utils.session_naming import default_cookbook_session_name

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from rust_rl_env import RustRLDatasetBuilder  # noqa: E402

ROOT = pathlib.Path(__file__).resolve().parent.parent
DEFAULT_MODEL_NAME = "thinkingmachines/Inkling-2-Mini:peft:65536:free"
DEFAULT_RL_TASKS = ROOT / "data" / "rl_tasks.jsonl"
DEFAULT_LOG_DIR = ROOT / "out" / "rl_inkling2_mini"


def build_config_blueprint(model_name: str = DEFAULT_MODEL_NAME) -> chz.Blueprint[train.Config]:
    renderer_name = model_info.get_recommended_renderer_name(model_name)
    tokenizer_model = model_name.split(":", 1)[0]
    return chz.Blueprint(train.Config).apply(
        {
            "model_name": model_name,
            "recipe_name": "rust_rl",
            "renderer_name": renderer_name,
            "log_path": str(DEFAULT_LOG_DIR),
            "dataset_builder": RustRLDatasetBuilder,
            "dataset_builder.tasks_path": str(DEFAULT_RL_TASKS),
            "dataset_builder.model_name_for_tokenizer": tokenizer_model,
            "dataset_builder.renderer_name": renderer_name,
            "dataset_builder.batch_size": 6,
            "dataset_builder.group_size": 8,
            "dataset_builder.num_steps": 10,
            "learning_rate": 2e-5,
            "max_tokens": 16384,
            "eval_every": 0,
            "save_every": 5,
        }
    )


def main(config: train.Config) -> None:
    if not DEFAULT_RL_TASKS.exists():
        raise FileNotFoundError(
            f"Missing {DEFAULT_RL_TASKS}. Run scripts/build_dataset.py first."
        )
    if config.session_name is None:
        config = chz.replace(
            config,
            session_name=default_cookbook_session_name("rust-rl", wandb_name=config.wandb_name),
        )
    cli_utils.check_log_dir(config.log_path, behavior_if_exists="ask")
    asyncio.run(train.main(config))


if __name__ == "__main__":
    model_name = cli_utils.model_name_from_argv(sys.argv[1:], default=DEFAULT_MODEL_NAME)
    blueprint = build_config_blueprint(model_name)
    blueprint.make_from_argv(sys.argv[1:])
    main(blueprint.make())
