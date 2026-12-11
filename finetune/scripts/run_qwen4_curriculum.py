#!/usr/bin/env python3
"""Run 3-stage Curriculum RL/GRPO on Qwen/Qwen4-35B-A3B via Tinker:
  Stage 1: Strict parsing & panic-free idioms   (c1_01..c1_06, 8 steps, max_tokens=16384, lr=5e-6)
  Stage 2: Stateful, rate-limiting, sync/rayon  (c2_01..c2_06, 8 steps, max_tokens=24576, lr=5e-6)
  Stage 3: Tokio async & cancellation safety    (c3_01..c3_06, 10 steps, max_tokens=32768, lr=4e-6)

Both t1..t5 and h1..h5 remain 100% blind holdouts.
"""
from __future__ import annotations

import json
import pathlib
import subprocess
import sys

ROOT = pathlib.Path(__file__).resolve().parent.parent
PY = str(ROOT / ".venv" / "bin" / "python")
TRAIN = str(ROOT / "scripts" / "train_rl_rust.py")

STAGES = [
    {
        "name": "stage1",
        "tasks": str(ROOT / "data" / "curriculum_stage1.jsonl"),
        "steps": 8,
        "max_tokens": 16384,
        "lr": "5e-6",
        "log_dir": ROOT / "out" / "qwen4_curr_stage1",
    },
    {
        "name": "stage2",
        "tasks": str(ROOT / "data" / "curriculum_stage2.jsonl"),
        "steps": 8,
        "max_tokens": 24576,
        "lr": "5e-6",
        "log_dir": ROOT / "out" / "qwen4_curr_stage2",
    },
    {
        "name": "stage3",
        "tasks": str(ROOT / "data" / "curriculum_stage3.jsonl"),
        "steps": 10,
        "max_tokens": 32768,
        "lr": "4e-6",
        "log_dir": ROOT / "out" / "qwen4_curr_stage3",
    },
]


def last_checkpoint(log_dir: pathlib.Path, key: str = "state_path") -> str:
    ckpts = [
        json.loads(l)
        for l in (log_dir / "checkpoints.jsonl").read_text(encoding="utf-8").splitlines()
        if l.strip()
    ]
    return ckpts[-1][key]


def main() -> None:
    prev_state: str | None = None
    summary = []
    for st in STAGES:
        print(f"\n==================== {st['name'].upper()} ====================", flush=True)
        cmd = [
            PY,
            TRAIN,
            "model_name=Qwen/Qwen4-35B-A3B",
            f"dataset_builder.tasks_path={st['tasks']}",
            "dataset_builder.batch_size=6",
            "dataset_builder.group_size=8",
            f"dataset_builder.num_steps={st['steps']}",
            f"max_tokens={st['max_tokens']}",
            f"learning_rate={st['lr']}",
            "save_every=4",
            f"log_path={st['log_dir']}",
        ]
        if prev_state is not None:
            cmd.append(f"load_checkpoint_path={prev_state}")
        print("CMD:", " ".join(cmd), flush=True)
        res = subprocess.run(cmd, check=False)
        if res.returncode != 0:
            print(f"STAGE {st['name']} FAILED with code {res.returncode}", file=sys.stderr)
            sys.exit(res.returncode)
        prev_state = last_checkpoint(st["log_dir"], "state_path")
        sampler_path = last_checkpoint(st["log_dir"], "sampler_path")
        summary.append({"stage": st["name"], "state_path": prev_state, "sampler_path": sampler_path})
        print(f"STAGE {st['name']} DONE -> {sampler_path}", flush=True)

    out = ROOT / "out" / "qwen4_curriculum_summary.json"
    out.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print("\nALL_3_CURRICULUM_STAGES_DONE:", out, flush=True)


if __name__ == "__main__":
    main()
