#!/usr/bin/env python3
"""Holdout Rust evaluation runner (h1-h5) for A/B testing base vs fine-tuned local LLMs
on a local llama-server endpoint.

Usage:
  MAX_TOKENS=64000 MIN_TPS=25 python3 holdout_eval/run_holdout.py inkling-2-mini h1,h2,h3,h4,h5
"""
from __future__ import annotations

import json
import os
import pathlib
import re
import subprocess
import sys
import time
import urllib.request

BASE = pathlib.Path(__file__).resolve().parent
API = os.environ.get("LLM_API", "http://localhost:8080/v1/chat/completions")
PUB_SYS = BASE.parent.parent / "harness" / "system_prompt.md"
SYSTEM = "\n".join(
    l for l in PUB_SYS.read_text(encoding="utf-8").splitlines() if not l.lstrip().startswith(">")
).strip()

COMMON = (
    "\n\nDeliver the complete contents of src/lib.rs in ONE ```rust code block. "
    "Rust edition 2021, std only (no external crates). Do not write tests and do not "
    "declare test modules: hidden tests are appended as `#[cfg(test)] mod hidden_tests;` "
    "loading a separate file with `use super::*;`. The crate compiles with "
    "unsafe_code = forbid and `cargo clippy -- -D clippy::all`. Untrusted input must "
    "never reach a panic path."
)

DEPS = {
    "h5": (
        'tokio = { version = "=1.53.1", default-features = false, features = ["rt-multi-thread", "macros", "sync", "time"] }\n',
        "std and the tokio crate (1.53, features rt-multi-thread, macros, sync, time) only",
    ),
}

CARGO = (
    '[package]\nname = "holdoutcrate"\nversion = "0.1.0"\nedition = "2021"\n'
    '[lints.rust]\nunsafe_code = "forbid"\n[lints.clippy]\nall = "deny"\n'
)

TARGET_DIR = pathlib.Path(os.environ.get("CARGO_TARGET_DIR", "/tmp/rusteval/target"))
ENV = dict(os.environ, CARGO_TARGET_DIR=str(TARGET_DIR), CARGO_NET_OFFLINE="true")
MAX_TOKENS = int(os.environ.get("MAX_TOKENS", "64000"))
MIN_TPS = float(os.environ.get("MIN_TPS", "25"))
GATE_AFTER = int(os.environ.get("GATE_AFTER", "1500"))
RESULTS = BASE / "out" / "results_holdout.jsonl"


class TooSlow(Exception):
    def __init__(self, tps: float, tokens: int):
        super().__init__(f"decode {tps:.1f} t/s < {MIN_TPS:g} t/s after {tokens} tokens")
        self.tps = tps


def ask(model: str, msgs: list[dict]) -> tuple[dict, float]:
    body = {
        "model": model,
        "messages": msgs,
        "max_tokens": MAX_TOKENS,
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    t0 = time.time()
    req = urllib.request.Request(API, json.dumps(body).encode(), {"Content-Type": "application/json"})
    content, reasoning, n, t_first, finish, usage, timings = [], [], 0, None, None, {}, {}
    with urllib.request.urlopen(req, timeout=max(1500, MAX_TOKENS // 3)) as r:
        for raw in r:
            line = raw.decode("utf-8", "replace").strip()
            if not line.startswith("data:"):
                continue
            data = line[5:].strip()
            if data == "[DONE]":
                break
            c = json.loads(data)
            usage = c.get("usage") or usage
            timings = c.get("timings") or timings
            for ch in c.get("choices") or []:
                delta = ch.get("delta") or {}
                piece = False
                if delta.get("content"):
                    content.append(delta["content"])
                    piece = True
                if delta.get("reasoning_content"):
                    reasoning.append(delta["reasoning_content"])
                    piece = True
                if piece:
                    n += 1
                    if t_first is None:
                        t_first = time.time()
                    elif MIN_TPS > 0 and n >= GATE_AFTER and n % 250 == 0:
                        tps = (n - 1) / (time.time() - t_first)
                        if tps < MIN_TPS:
                            raise TooSlow(tps, n)
                finish = ch.get("finish_reason") or finish
    if not timings and t_first and n > 1:
        timings = {"predicted_per_second": (n - 1) / (time.time() - t_first)}
    d = {
        "choices": [
            {
                "message": {"content": "".join(content), "reasoning_content": "".join(reasoning)},
                "finish_reason": finish,
            }
        ],
        "usage": {"completion_tokens": usage.get("completion_tokens", n)},
        "timings": timings,
    }
    return d, time.time() - t0


def extract(text: str) -> str | None:
    blocks = re.findall(r"```rust\s*\n(.*?)```", text, re.S)
    return max(blocks, key=len) if blocks else None


def grade(model: str, task: str, code: str) -> dict:
    w = BASE / "work" / f"{model.replace(':', '-')}_{task}"
    (w / "src").mkdir(parents=True, exist_ok=True)
    (w / "Cargo.toml").write_text(CARGO + ("[dependencies]\n" + DEPS[task][0] if task in DEPS else ""))
    (w / "src" / "lib.rs").write_text(code + "\n#[cfg(test)]\nmod hidden_tests;\n")
    (w / "src" / "hidden_tests.rs").write_text((BASE / "tests" / f"{task}.rs").read_text())
    res: dict = {}
    b = subprocess.run(
        ["cargo", "build", "--lib", "-q", "--manifest-path", str(w / "Cargo.toml")],
        capture_output=True,
        text=True,
        env=ENV,
    )
    res["compiles"] = b.returncode == 0
    if not res["compiles"]:
        res["build_err"] = "\n".join(l for l in b.stderr.splitlines() if l.startswith("error"))[:600]
    p = subprocess.Popen(
        ["cargo", "test", "--lib", "-q", "--manifest-path", str(w / "Cargo.toml")],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        env=ENV,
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
    if not m:
        res["test_err"] = "\n".join(l for l in err.splitlines() if l.startswith("error"))[:600]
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
        env=ENV,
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
    if len(sys.argv) < 2:
        print("Usage: run_holdout.py <model1,model2> [h1,h2,h3,h4,h5]", file=sys.stderr)
        sys.exit(2)
    models = sys.argv[1].split(",")
    tasks = sys.argv[2].split(",") if len(sys.argv) > 2 else ["h1", "h2", "h3", "h4", "h5"]
    RESULTS.parent.mkdir(parents=True, exist_ok=True)
    for model in models:
        slow = None
        for task in tasks:
            rec: dict = {"model": model, "task": task, "max_tokens": MAX_TOKENS, "rounds": []}
            if slow:
                rec.update(unusable=True, reason=slow)
                print(json.dumps(rec), flush=True)
                with RESULTS.open("a") as f:
                    f.write(json.dumps(rec) + "\n")
                continue
            spec = (BASE / "specs" / f"{task}.txt").read_text(encoding="utf-8")
            suffix = COMMON.replace("std only (no external crates)", DEPS[task][1]) if task in DEPS else COMMON
            msgs = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": spec + suffix}]
            try:
                for rnd in range(3):
                    d, secs = ask(model, msgs)
                    msg = d["choices"][0]["message"]
                    tm = d.get("timings", {})
                    content = msg.get("content") or ""
                    (BASE / "out" / f"{model.replace(':', '-')}_{task}_r{rnd}.md").write_text(
                        (msg.get("reasoning_content") or "") + "\n=====\n" + content
                    )
                    code = extract(content)
                    g = (
                        grade(model, task, code)
                        if code
                        else {"compiles": False, "passed": 0, "failed": -1, "no_code": True, "clippy_all_ok": False, "_feedback": "No ```rust block found."}
                    )
                    fb = g.pop("_feedback", "")
                    g.update(
                        secs=round(secs),
                        gen_tokens=d.get("usage", {}).get("completion_tokens"),
                        tps=round(tm.get("predicted_per_second", 0), 1),
                        finish=d["choices"][0].get("finish_reason"),
                    )
                    rec["rounds"].append(g)
                    if g.get("compiles") and g.get("clippy_all_ok"):
                        break
                    msgs += [
                        {"role": "assistant", "content": content},
                        {
                            "role": "user",
                            "content": f"cargo build / cargo clippy -- -D clippy::all reported:\n```\n{fb[-6000:]}\n```\nFix every problem and deliver the complete corrected src/lib.rs in one ```rust block.",
                        },
                    ]
            except TooSlow as e:
                slow = f"unusable on this hardware: {e}"
                rec.update(unusable=True, reason=slow, tps=round(e.tps, 1))
            except Exception as e:
                rec["error"] = repr(e)[:300]
            print(json.dumps(rec), flush=True)
            with RESULTS.open("a") as f:
                f.write(json.dumps(rec) + "\n")


if __name__ == "__main__":
    main()
