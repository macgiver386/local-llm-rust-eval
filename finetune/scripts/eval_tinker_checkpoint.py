#!/usr/bin/env python3
"""Evaluate a Tinker sampler checkpoint directly via Tinker SamplingClient on holdout tasks
(h1..h5) and/or t5 using the exact local cargo/clippy/test grader (3-round repair loop).

Usage:
  .venv/bin/python scripts/eval_tinker_checkpoint.py \
      --model-path "tinker://.../sampler_weights/000005" \
      --base-model "Qwen/Qwen4-35B-A3B" \
      --tasks t5,h1,h2,h3,h4,h5
"""
from __future__ import annotations

import argparse
import json
import pathlib
import sys
import time

import tinker
from tinker_cookbook import model_info, renderers
from tinker_cookbook.tokenizer_utils import get_tokenizer

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "holdout_eval"))
import run_holdout  # noqa: E402


def load_task(task_id: str) -> tuple[str, str, str]:
    """Return (prompt_with_suffix, hidden_tests_rs, cargo_deps_toml)."""
    if task_id.startswith("h"):
        spec = (ROOT / "holdout_eval" / "specs" / f"{task_id}.txt").read_text(encoding="utf-8")
        suffix = (
            run_holdout.COMMON.replace("std only (no external crates)", run_holdout.DEPS[task_id][1])
            if task_id in run_holdout.DEPS
            else run_holdout.COMMON
        )
        tests = (ROOT / "holdout_eval" / "tests" / f"{task_id}.rs").read_text(encoding="utf-8")
        deps = run_holdout.DEPS[task_id][0] if task_id in run_holdout.DEPS else ""
        return spec + suffix, tests, deps
    else:
        # Load from data/rl_tasks.jsonl (generalized t1..t5)
        for line in (ROOT / "data" / "rl_tasks.jsonl").read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            d = json.loads(line)
            if d["task_id"] == task_id:
                return d["prompt"], d["hidden_tests"], d.get("cargo_deps", "")
        raise KeyError(f"Unknown task_id: {task_id}")


def grade_any(tag: str, task_id: str, code: str, tests: str, deps: str) -> dict:
    w = ROOT / "holdout_eval" / "work" / f"tinker_{tag}_{task_id}"
    (w / "src").mkdir(parents=True, exist_ok=True)
    (w / "Cargo.toml").write_text(run_holdout.CARGO + ("[dependencies]\n" + deps if deps else ""))
    (w / "src" / "lib.rs").write_text(code + "\n#[cfg(test)]\nmod hidden_tests;\n")
    (w / "src" / "hidden_tests.rs").write_text(tests)
    # Reuse exact grading logic from run_holdout
    import os, re, subprocess

    res: dict = {}
    b = subprocess.run(
        ["cargo", "build", "--lib", "-q", "--manifest-path", str(w / "Cargo.toml")],
        capture_output=True,
        text=True,
        env=run_holdout.ENV,
    )
    res["compiles"] = b.returncode == 0
    if not res["compiles"]:
        res["build_err"] = "\n".join(l for l in b.stderr.splitlines() if l.startswith("error"))[:600]
    p = subprocess.Popen(
        ["cargo", "test", "--lib", "-q", "--manifest-path", str(w / "Cargo.toml")],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        env=run_holdout.ENV,
        start_new_session=True,
    )
    try:
        out, err = p.communicate(timeout=300)
    except subprocess.TimeoutExpired:
        os.killpg(p.pid, 9)
        p.communicate()
        out, err = "", "error: test run timed out after 300 s"
    m = re.search(r"test result: \w+\. (\d+) passed; (\d+) failed", out)
    res["passed"], res["failed"] = (int(m[1]), int(m[2])) if m else (0, -1)
    res["failing"] = re.findall(r"^test hidden_tests::(\w+) \.\.\. FAILED", out, re.M)
    c = subprocess.run(
        [
            "cargo",
            "clippy",
            "--lib",
            "--message-format=short",
            "--manifest-path",
            str(w / "Cargo.toml"),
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
        env=run_holdout.ENV,
    )
    res["clippy_all_ok"] = c.returncode == 0
    res["_feedback"] = (b.stderr if b.returncode else "") + "\n" + "\n".join(
        l for l in c.stderr.splitlines() if not l.startswith(("warning: used", "warning: indexing", "warning: slicing"))
    )
    res["panic_paths"] = len(
        re.findall(r"warning: .*(used `unwrap|used `expect|`panic`|indexing may panic|slicing may panic)", c.stderr)
    )
    return res


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-path", required=True)
    ap.add_argument("--base-model", default="Qwen/Qwen4-35B-A3B")
    ap.add_argument("--tasks", default="t5,h1,h2,h3,h4,h5")
    ap.add_argument("--max-tokens", type=int, default=32768)
    ap.add_argument("--tag", default="qwen4_rl5")
    args = ap.parse_args()

    renderer_name = model_info.get_recommended_renderer_name(args.base_model)
    tokenizer = get_tokenizer(args.base_model)
    renderer = renderers.get_renderer(renderer_name, tokenizer=tokenizer)
    stops = renderer.get_stop_sequences()

    client = tinker.ServiceClient()
    sampler = client.create_sampling_client(model_path=args.model_path).result()
    print(f"Connected to {args.model_path} (renderer={renderer_name})", flush=True)

    out_path = ROOT / "holdout_eval" / "out" / f"results_{args.tag}.jsonl"
    out_path.parent.mkdir(parents=True, exist_ok=True)

    for task_id in args.tasks.split(","):
        prompt_text, tests, deps = load_task(task_id)
        convo: list[renderers.Message] = [
            {"role": "system", "content": run_holdout.SYSTEM},
            {"role": "user", "content": prompt_text},
        ]
        rec: dict = {"model": args.tag, "model_path": args.model_path, "task": task_id, "rounds": []}
        for rnd in range(3):
            t0 = time.time()
            model_input = renderer.build_generation_prompt(convo)
            resp = sampler.sample(
                prompt=model_input,
                num_samples=1,
                sampling_params=tinker.SamplingParams(
                    max_tokens=args.max_tokens,
                    temperature=1.0,
                    top_p=0.95,
                    top_k=20,
                    stop=stops,
                ),
            ).result()
            secs = round(time.time() - t0)
            seq = resp.sequences[0]
            msg, _term = renderer.parse_response(seq.tokens)
            content = renderers.get_text_content(msg)
            code = run_holdout.extract(content)
            g = (
                grade_any(args.tag, task_id, code, tests, deps)
                if code
                else {"compiles": False, "passed": 0, "failed": -1, "no_code": True, "clippy_all_ok": False, "panic_paths": 0, "_feedback": "No ```rust block found."}
            )
            fb = g.pop("_feedback", "")
            g.update(secs=secs, gen_tokens=len(seq.tokens))
            rec["rounds"].append(g)
            if g.get("compiles") and g.get("clippy_all_ok"):
                break
            convo.append({"role": "assistant", "content": content})
            convo.append(
                {
                    "role": "user",
                    "content": f"cargo build / cargo clippy -- -D clippy::all reported:\n```\n{fb[-6000:]}\n```\nFix every problem and deliver the complete corrected src/lib.rs in one ```rust block.",
                }
            )
        print(json.dumps(rec), flush=True)
        with out_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(rec) + "\n")


if __name__ == "__main__":
    main()
