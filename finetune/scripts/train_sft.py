#!/usr/bin/env python3
"""Supervised Fine-Tuning (SFT) of thinkingmachines/Inkling-2-Mini on Rust + agent-procedure data
using Thinking Machines Lab's Tinker (tinker-cookbook).

Usage:
  export TINKER_API_KEY="..."
  .venv/bin/python scripts/train_sft.py
  # Optional overrides via chz:
  .venv/bin/python scripts/train_sft.py num_epochs=2 learning_rate=1e-4 batch_size=16
"""
from __future__ import annotations

import asyncio
import pathlib
import sys

import chz

from tinker_cookbook import cli_utils, model_info
from tinker_cookbook.renderers import TrainOnWhat
from tinker_cookbook.supervised import train
from tinker_cookbook.supervised.data import FromConversationFileBuilder
from tinker_cookbook.supervised.types import ChatDatasetBuilderCommonConfig
from tinker_cookbook.utils.session_naming import default_cookbook_session_name

ROOT = pathlib.Path(__file__).resolve().parent.parent
DEFAULT_MODEL_NAME = "thinkingmachines/Inkling-2-Mini:peft:65536:free"
DEFAULT_TRAIN_JSONL = ROOT / "data" / "sft_train.jsonl"
DEFAULT_LOG_DIR = ROOT / "out" / "sft_inkling2_mini"


def build_config_blueprint(model_name: str = DEFAULT_MODEL_NAME) -> chz.Blueprint[train.Config]:
    renderer_name = model_info.get_recommended_renderer_name(model_name)
    tokenizer_model = model_name.split(":", 1)[0]
    return chz.Blueprint(train.Config).apply(
        {
            "log_path": str(DEFAULT_LOG_DIR),
            "model_name": model_name,
            "recipe_name": "rust_sft",
            "renderer_name": renderer_name,
            "dataset_builder": FromConversationFileBuilder,
            "dataset_builder.file_path": str(DEFAULT_TRAIN_JSONL),
            "dataset_builder.common_config": ChatDatasetBuilderCommonConfig,
            "dataset_builder.common_config.model_name_for_tokenizer": tokenizer_model,
            "dataset_builder.common_config.renderer_name": renderer_name,
            "dataset_builder.common_config.max_length": 32768,
            "dataset_builder.common_config.batch_size": 16,
            "dataset_builder.common_config.train_on_what": TrainOnWhat.ALL_ASSISTANT_MESSAGES,
            "learning_rate": 1e-4,
            "lr_schedule": "cosine",
            "num_epochs": 2,
            "eval_every": 0,
            "save_every": 10,
        }
    )


def main(config: train.Config) -> None:
    fp = getattr(config.dataset_builder, "file_path", None)
    if fp and not pathlib.Path(fp).exists():
        raise FileNotFoundError(
            f"Missing {fp}. Run scripts/compile_curriculum.py or scripts/build_dataset.py first."
        )
    if config.session_name is None:
        config = chz.replace(
            config,
            session_name=default_cookbook_session_name("rust-sft", wandb_name=config.wandb_name),
        )
    cli_utils.check_log_dir(config.log_path, behavior_if_exists="ask")
    asyncio.run(train.main(config))


if __name__ == "__main__":
    model_name = cli_utils.model_name_from_argv(sys.argv[1:], default=DEFAULT_MODEL_NAME)
    blueprint = build_config_blueprint(model_name)
    blueprint.make_from_argv(sys.argv[1:])
    main(blueprint.make())
