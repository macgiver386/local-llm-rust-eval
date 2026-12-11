"""Local Rust compiler + Clippy + hidden-test RL environment for Tinker (tinker-cookbook).

Sampling runs remotely on Tinker's cluster; grading runs locally via cargo/clippy/test
with CARGO_NET_OFFLINE=true and unsafe_code=forbid, returning deterministic rewards.
"""
import asyncio
import json
import os
import pathlib
import re
import shutil
import subprocess
import tempfile
from collections.abc import Sequence
from functools import partial

import chz
import tinker

from tinker_cookbook import renderers
from tinker_cookbook.completers import StopCondition
from tinker_cookbook.rl.problem_env import ProblemGroupBuilder
from tinker_cookbook.rl.types import (
    Action,
    ActionExtra,
    Env,
    EnvGroupBuilder,
    Observation,
    RLDataset,
    RLDatasetBuilder,
    StepResult,
)
from tinker_cookbook.tokenizer_utils import get_tokenizer

CARGO_TOML_HEADER = """[package]
name = "evalcrate"
version = "0.1.0"
edition = "2021"

[lints.rust]
unsafe_code = "forbid"

[lints.clippy]
all = "deny"
"""

DEFAULT_TARGET_DIR = pathlib.Path("/tmp/rusteval/target")


def extract_rust_block(text: str) -> str | None:
    blocks = re.findall(r"```rust\s*\n(.*?)```", text, re.S)
    return max(blocks, key=len) if blocks else None


def grade_rust_sync(
    code: str,
    hidden_tests: str,
    cargo_deps: str,
    target_dir: pathlib.Path = DEFAULT_TARGET_DIR,
    test_timeout_s: int = 120,
) -> dict:
    """Compile, clippy-check, and run hidden tests on a Rust src/lib.rs snippet."""
    tmp = pathlib.Path(tempfile.mkdtemp(prefix="tinker_rust_"))
    env = dict(
        os.environ,
        CARGO_TARGET_DIR=str(target_dir),
        CARGO_NET_OFFLINE="true",
    )
    try:
        (tmp / "src").mkdir(parents=True, exist_ok=True)
        toml = CARGO_TOML_HEADER + (f"\n[dependencies]\n{cargo_deps}" if cargo_deps else "")
        (tmp / "Cargo.toml").write_text(toml, encoding="utf-8")
        (tmp / "src" / "lib.rs").write_text(
            code + "\n#[cfg(test)]\nmod hidden_tests;\n", encoding="utf-8"
        )
        (tmp / "src" / "hidden_tests.rs").write_text(hidden_tests, encoding="utf-8")

        inline_tests = bool(re.search(r"#\[cfg\(test\)\]\s*mod\s+\w+\s*\{", code))

        b = subprocess.run(
            ["cargo", "build", "--lib", "-q", "--manifest-path", str(tmp / "Cargo.toml")],
            capture_output=True,
            text=True,
            env=env,
            timeout=120,
        )
        compiles = b.returncode == 0
        if not compiles:
            return {
                "compiles": False,
                "clippy_ok": False,
                "passed": 0,
                "total": 1,
                "panic_paths": 0,
                "inline_tests": inline_tests,
            }

        c = subprocess.run(
            [
                "cargo",
                "clippy",
                "--lib",
                "--message-format=short",
                "--manifest-path",
                str(tmp / "Cargo.toml"),
                "--",
                "-W",
                "clippy::unwrap_used",
                "-W",
                "clippy::expect_used",
                "-W",
                "clippy::panic",
                "-W",
                "clippy::indexing_slicing",
            ],
            capture_output=True,
            text=True,
            env=env,
            timeout=120,
        )
        clippy_ok = c.returncode == 0
        panic_paths = len(
            re.findall(
                r"warning: .*(used `unwrap|used `expect|`panic`|indexing may panic|slicing may panic)",
                c.stderr,
            )
        )

        p = subprocess.Popen(
            ["cargo", "test", "--lib", "-q", "--manifest-path", str(tmp / "Cargo.toml")],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            env=env,
            start_new_session=True,
        )
        try:
            out, _err = p.communicate(timeout=test_timeout_s)
        except subprocess.TimeoutExpired:
            os.killpg(p.pid, 9)
            p.communicate()
            return {
                "compiles": True,
                "clippy_ok": clippy_ok,
                "passed": 0,
                "total": 1,
                "panic_paths": panic_paths,
                "inline_tests": inline_tests,
                "timed_out": True,
            }

        m = re.search(r"test result: \w+\. (\d+) passed; (\d+) failed", out)
        passed = int(m[1]) if m else 0
        failed = int(m[2]) if m else 1
        total = max(1, passed + failed)
        return {
            "compiles": True,
            "clippy_ok": clippy_ok,
            "passed": passed,
            "total": total,
            "panic_paths": panic_paths,
            "inline_tests": inline_tests,
        }
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def compute_rust_reward(grade: dict | None) -> float:
    if grade is None:
        return -1.0  # no ```rust block found
    reward = 0.5  # valid rust block
    if grade["compiles"]:
        reward += 1.0
    if grade["clippy_ok"]:
        reward += 1.0
    reward += 2.0 * (grade["passed"] / grade["total"])
    reward -= 0.25 * min(grade["panic_paths"], 4)
    if grade["inline_tests"]:
        reward -= 0.5
    return reward


class RustCargoEnv(Env):
    """Single-turn Rust coding environment graded locally by cargo/clippy/test."""

    def __init__(
        self,
        task: dict,
        renderer: renderers.Renderer,
        target_dir: pathlib.Path = DEFAULT_TARGET_DIR,
    ):
        self.task = task
        self.renderer = renderer
        self.target_dir = target_dir

    @property
    def stop_condition(self) -> StopCondition:
        return self.renderer.get_stop_sequences()

    async def initial_observation(self) -> tuple[Observation, StopCondition]:
        convo: list[renderers.Message] = [
            {"role": "system", "content": self.task["system"]},
            {"role": "user", "content": self.task["prompt"]},
        ]
        return self.renderer.build_generation_prompt(convo), self.stop_condition

    async def step(self, action: Action, *, extra: ActionExtra | None = None) -> StepResult:
        message, _termination = self.renderer.parse_response(action)
        content = renderers.get_text_content(message)
        code = extract_rust_block(content)

        if code is None:
            grade = None
        else:
            grade = await asyncio.to_thread(
                grade_rust_sync,
                code,
                self.task["hidden_tests"],
                self.task.get("cargo_deps", ""),
                self.target_dir,
            )

        reward = compute_rust_reward(grade)
        metrics = {
            "has_code": float(grade is not None),
            "compiles": float(bool(grade and grade["compiles"])),
            "clippy_ok": float(bool(grade and grade["clippy_ok"])),
            "pass_rate": float(grade["passed"] / grade["total"]) if grade else 0.0,
            "all_passed": float(bool(grade and grade["compiles"] and grade["passed"] == grade["total"])),
            "panic_paths": float(grade["panic_paths"]) if grade else 0.0,
        }
        return StepResult(
            reward=reward,
            episode_done=True,
            next_observation=tinker.ModelInput.empty(),
            next_stop_condition=self.stop_condition,
            metrics=metrics,
        )


class RustRLDataset(RLDataset):
    def __init__(
        self,
        tasks: list[dict],
        renderer: renderers.Renderer,
        batch_size: int,
        group_size: int,
        num_steps: int,
        target_dir: pathlib.Path,
    ):
        self.tasks = tasks
        self.renderer = renderer
        self.batch_size = batch_size
        self.group_size = group_size
        self.num_steps = num_steps
        self.target_dir = target_dir

    def get_batch(self, index: int) -> Sequence[EnvGroupBuilder]:
        builders: list[EnvGroupBuilder] = []
        for i in range(self.batch_size):
            task = self.tasks[(index * self.batch_size + i) % len(self.tasks)]
            builders.append(
                ProblemGroupBuilder(
                    env_thunk=partial(
                        RustCargoEnv,
                        task=task,
                        renderer=self.renderer,
                        target_dir=self.target_dir,
                    ),
                    num_envs=self.group_size,
                    dataset_name=f"rust_{task['task_id']}",
                )
            )
        return builders

    def __len__(self) -> int:
        return self.num_steps


@chz.chz
class RustRLDatasetBuilder(RLDatasetBuilder):
    tasks_path: str
    model_name_for_tokenizer: str
    renderer_name: str
    batch_size: int = 6
    group_size: int = 8
    num_steps: int = 40
    target_dir: str = str(DEFAULT_TARGET_DIR)

    async def __call__(self) -> tuple[RLDataset, RLDataset | None]:
        tokenizer = get_tokenizer(self.model_name_for_tokenizer)
        renderer = renderers.get_renderer(self.renderer_name, tokenizer=tokenizer)
        raw_lines = pathlib.Path(self.tasks_path).read_text(encoding="utf-8").splitlines()
        tasks = [json.loads(line) for line in raw_lines if line.strip()]
        if not tasks:
            raise ValueError(f"No RL tasks found in {self.tasks_path}")
        ds = RustRLDataset(
            tasks=tasks,
            renderer=renderer,
            batch_size=self.batch_size,
            group_size=self.group_size,
            num_steps=self.num_steps,
            target_dir=pathlib.Path(self.target_dir),
        )
        return ds, None
