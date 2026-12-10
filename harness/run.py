#!/usr/bin/env python3
"""Rust coding eval for local LLMs served by an OpenAI-compatible endpoint (llama.cpp llama-server).

Usage:
    LLM_API=http://localhost:8080/v1/chat/completions MAX_TOKENS=64000 \
        python3 harness/run.py MODEL[,MODEL...] [t1,t2,t3,t4,t4r,t5]

Each task gets up to 3 rounds. Round 1 is the task; if the code does not compile or fails
`cargo clippy -- -D clippy::all`, the compiler/clippy output is sent back and the model must
deliver a corrected file. Hidden tests are then run; the record keeps every round.

Local models are streamed and speed-gated: below MIN_TPS (default 25 t/s, measured after the first
GATE_AFTER=1500 generated tokens) the request is cancelled and the model's remaining tasks are recorded
as `"unusable": true`. Set MIN_TPS=0 to disable.

Models prefixed with `zai:` (e.g. `zai:glm-5.4`) are sent to the z.ai Anthropic-compatible API,
with the key read from the ZAI_API_KEY environment variable.

Requirements: python3, a Rust toolchain with clippy. t4r/t5 need the rayon 1.12.0 and tokio 1.53.1
crates in the local cargo cache (run once with network, or set CARGO_NET_OFFLINE=false).
"""
import json, os, re, subprocess, sys, time, urllib.error, urllib.request, pathlib

ROOT = pathlib.Path(__file__).resolve().parent
WORK = pathlib.Path(os.environ.get("EVAL_WORKDIR", ROOT.parent / "work"))
OUT = pathlib.Path(os.environ.get("EVAL_OUTDIR", ROOT.parent / "results" / "raw"))
API = os.environ.get("LLM_API", "http://localhost:8080/v1/chat/completions")
SYSTEM_FILE = pathlib.Path(os.environ.get("EVAL_SYSTEM_PROMPT", ROOT / "system_prompt.md"))
SYSTEM = SYSTEM_FILE.read_text()

COMMON = ("\n\nDeliver the complete contents of src/lib.rs in ONE ```rust code block. Rust edition 2021, std only "
          "(no external crates). Do not write tests and do not declare test modules: hidden tests are appended as "
          "`#[cfg(test)] mod hidden_tests;` loading a separate file with `use super::*;`. The crate compiles with "
          "unsafe_code = forbid and `cargo clippy -- -D clippy::all`. Untrusted input must never reach a panic path.")
TASKS = {p.stem: p.read_text() for p in sorted((ROOT / "tasks").glob("*.txt"))}
# Per-task crate dependencies (pinned versions).
DEPS = {
    "t4r": ('rayon = "=1.12.0"\n', "std and the rayon crate (1.12) only"),
    "t5": ('tokio = { version = "=1.53.1", default-features = false, features = ["rt-multi-thread", "macros", "sync", "time"] }\n',
           "std and the tokio crate (1.53, features rt-multi-thread, macros, sync, time) only"),
}
CARGO = """[package]\nname = "evalcrate"\nversion = "0.1.0"\nedition = "2021"\n[lints.rust]\nunsafe_code = "forbid"\n[lints.clippy]\nall = "deny"\n"""
ENV = dict(os.environ, CARGO_TARGET_DIR=str(WORK / "target"))
ENV.setdefault("CARGO_NET_OFFLINE", "true")
MAX_TOKENS = int(os.environ.get("MAX_TOKENS", "64000"))
TAG = f"_{MAX_TOKENS // 1000}k"
RESULTS = OUT / f"results{TAG}.jsonl"
TIMEOUT = max(1500, MAX_TOKENS // 3)
# Speed gate: a local model whose average decode speed (prefill excluded) is below MIN_TPS once it has
# streamed GATE_AFTER tokens is stopped, and all its remaining tasks are recorded as unusable on this
# hardware. MIN_TPS=0 disables the gate. Cloud models are never gated.
MIN_TPS = float(os.environ.get("MIN_TPS", "25"))
GATE_AFTER = int(os.environ.get("GATE_AFTER", "1500"))

ZAI_URL = "https://api.z.ai/api/anthropic/v1/messages"


def common(task):
    return COMMON.replace("std only (no external crates)", DEPS[task][1]) if task in DEPS else COMMON


def ask_zai(model, msgs):
    key = os.environ.get("ZAI_API_KEY")
    if not key:
        raise RuntimeError("ZAI_API_KEY is not set")
    system = "\n\n".join(m["content"] for m in msgs if m["role"] == "system")
    body = {"model": model, "max_tokens": MAX_TOKENS, "system": system,
            "thinking": {"type": "enabled", "budget_tokens": MAX_TOKENS - 8000},
            "messages": [m for m in msgs if m["role"] != "system"]}
    hdr = {"Content-Type": "application/json", "x-api-key": key, "anthropic-version": "2023-06-01"}
    for attempt in range(4):
        t = time.time()
        req = urllib.request.Request(ZAI_URL, json.dumps(body).encode(), hdr)
        try:
            with urllib.request.urlopen(req, timeout=TIMEOUT) as r:
                a = json.load(r)
            break
        except urllib.error.HTTPError as e:
            if e.code not in (429, 500, 502, 503, 504, 529) or attempt == 3:
                raise RuntimeError(f"z.ai HTTP {e.code}") from None
            time.sleep(30 * (attempt + 1))
    secs = time.time() - t
    text = "".join(b.get("text", "") for b in a["content"] if b["type"] == "text")
    think = "".join(b.get("thinking", "") for b in a["content"] if b["type"] == "thinking")
    out = a.get("usage", {}).get("output_tokens", 0)
    d = {"choices": [{"message": {"content": text, "reasoning_content": think},
                      "finish_reason": "length" if a.get("stop_reason") == "max_tokens" else "stop"}],
         "usage": {"completion_tokens": out}, "timings": {"predicted_per_second": out / secs if secs else 0}}
    return d, secs


class TooSlow(Exception):
    """Raised when a local model's decode speed stays below MIN_TPS."""

    def __init__(self, tps, tokens):
        super().__init__(f"decode {tps:.1f} t/s < {MIN_TPS:g} t/s after {tokens} tokens")
        self.tps, self.tokens = tps, tokens


def ask(model, msgs):
    """Stream one chat completion; enforce the MIN_TPS speed gate on local models."""
    if model.startswith("zai:"):
        return ask_zai(model[4:], msgs)
    body = {"model": model, "messages": msgs, "max_tokens": MAX_TOKENS, "stream": True,
            "stream_options": {"include_usage": True}}
    t = time.time()
    req = urllib.request.Request(API, json.dumps(body).encode(), {"Content-Type": "application/json"})
    content, reasoning, n, t_first, finish, usage, timings = [], [], 0, None, None, {}, {}
    with urllib.request.urlopen(req, timeout=TIMEOUT) as r:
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
                            # Leaving the `with` closes the stream; llama-server then cancels the generation.
                            raise TooSlow(tps, n)
                finish = ch.get("finish_reason") or finish
    if not timings and t_first and n > 1:
        timings = {"predicted_per_second": (n - 1) / (time.time() - t_first)}
    d = {"choices": [{"message": {"content": "".join(content), "reasoning_content": "".join(reasoning)},
                      "finish_reason": finish}],
         "usage": {"completion_tokens": usage.get("completion_tokens", n)}, "timings": timings}
    return d, time.time() - t


def extract(text):
    blocks = re.findall(r"```rust\s*\n(.*?)```", text, re.S)
    return max(blocks, key=len) if blocks else None


def grade(model, task, code):
    w = WORK / f"{model.replace(':', '-')}_{task}{TAG}"
    (w / "src").mkdir(parents=True, exist_ok=True)
    (w / "Cargo.toml").write_text(CARGO + ("[dependencies]\n" + DEPS[task][0] if task in DEPS else ""))
    (w / "src/lib.rs").write_text(code + "\n#[cfg(test)]\nmod hidden_tests;\n")
    (w / "src/hidden_tests.rs").write_text((ROOT / "tests" / f"{task}.rs").read_text())
    res = {}
    b = subprocess.run(["cargo", "build", "--lib", "-q", "--manifest-path", str(w / "Cargo.toml")],
                       capture_output=True, text=True, env=ENV)
    res["compiles"] = b.returncode == 0
    if not res["compiles"]:
        res["build_err"] = "\n".join(l for l in b.stderr.splitlines() if l.startswith("error"))[:600]
    # Own process group, so a hung test binary is killed together with cargo.
    p = subprocess.Popen(["cargo", "test", "--lib", "-q", "--manifest-path", str(w / "Cargo.toml")],
                         stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, env=ENV, start_new_session=True)
    try:
        out, err = p.communicate(timeout=300)
    except subprocess.TimeoutExpired:
        os.killpg(p.pid, 9)
        p.communicate()
        out, err = "", "error: test run timed out after 300 s (hang counts as failure)"
    m = re.search(r"test result: \w+\. (\d+) passed; (\d+) failed", out)
    res["passed"], res["failed"] = (int(m[1]), int(m[2])) if m else (0, -1)
    if not m:
        res["test_err"] = "\n".join(l for l in err.splitlines() if l.startswith("error"))[:600]
    res["failing"] = (re.findall(r"^test hidden_tests::(\w+) \.\.\. FAILED", out, re.M)
                      or re.findall(r"---- hidden_tests::(\w+) stdout", out))
    c = subprocess.run(["cargo", "clippy", "--lib", "--message-format=short", "--manifest-path", str(w / "Cargo.toml"), "--",
                        "-W", "clippy::unwrap_used", "-W", "clippy::expect_used", "-W", "clippy::panic",
                        "-W", "clippy::indexing_slicing"],
                       capture_output=True, text=True, env=ENV)
    res["clippy_all_ok"] = c.returncode == 0
    res["_feedback"] = (b.stderr if b.returncode else "") + "\n" + "\n".join(
        l for l in c.stderr.splitlines() if not l.startswith(("warning: used", "warning: indexing", "warning: slicing")))
    res["clippy_errors"] = sorted(set(re.findall(r"error: .*?\[?(clippy::\w+)", c.stderr))
                                  | set(re.findall(r"#\[deny\((clippy::\w+)\)\]", c.stderr)))
    # Informational only: unwrap/expect/panic/indexing sites reported by the extra clippy warnings.
    res["panic_paths"] = len(re.findall(
        r"warning: .*(used `unwrap|used `expect|`panic`|indexing may panic|slicing may panic)", c.stderr))
    res["inline_tests"] = bool(re.search(r"#\[cfg\(test\)\]\s*mod\s+\w+\s*\{", code))
    res["lines"] = code.count("\n") + 1
    return res


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    models = sys.argv[1].split(",")
    tasks = sys.argv[2].split(",") if len(sys.argv) > 2 else list(TASKS)
    for model in models:
        slow = None
        for task in tasks:
            rec = {"model": model, "task": task, "max_tokens": MAX_TOKENS, "rounds": []}
            if slow:
                rec.update(unusable=True, reason=slow)
                print(json.dumps(rec), flush=True)
                with open(RESULTS, "a") as f:
                    f.write(json.dumps(rec) + "\n")
                continue
            msgs = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": TASKS[task] + common(task)}]
            try:
                for rnd in range(3):
                    d, secs = ask(model, msgs)
                    msg = d["choices"][0]["message"]
                    tm = d.get("timings", {})
                    content = msg.get("content") or ""
                    (OUT / f"{model.replace(':', '-')}_{task}{TAG}_r{rnd}.md").write_text(
                        (msg.get("reasoning_content") or "") + "\n=====\n" + content)
                    code = extract(content)
                    g = grade(model, task, code) if code else {
                        "compiles": False, "passed": 0, "failed": -1, "no_code": True, "clippy_all_ok": False,
                        "_feedback": "No ```rust block found in your answer."}
                    fb = g.pop("_feedback", "")
                    g.update(secs=round(secs), gen_tokens=d.get("usage", {}).get("completion_tokens"),
                             tps=round(tm.get("predicted_per_second", 0), 1), finish=d["choices"][0].get("finish_reason"))
                    rec["rounds"].append(g)
                    if g.get("compiles") and g.get("clippy_all_ok"):
                        break
                    msgs += [{"role": "assistant", "content": content},
                             {"role": "user", "content": "cargo build / cargo clippy -- -D clippy::all reported:\n```\n"
                              + fb[-6000:] + "\n```\nFix every problem and deliver the complete corrected src/lib.rs in one ```rust block."}]
            except TooSlow as e:
                slow = f"unusable on this hardware: {e}"
                rec.update(unusable=True, reason=slow, tps=round(e.tps, 1))
            except Exception as e:
                rec["error"] = repr(e)[:300]
            print(json.dumps(rec), flush=True)
            with open(RESULTS, "a") as f:
                f.write(json.dumps(rec) + "\n")


if __name__ == "__main__":
    main()
