#!/usr/bin/env python3
"""Compile curated How-To curriculum YAML cards into verified Tinker SFT JSONL datasets.

Features:
  1. Preserves native reasoning (`ThinkingPart` + `TextPart`) so Tinker renderers
     (`tml_v0` for Inkling-2-Mini, `qwen4_high_reasoning` for Qwen4-35B-A3B) reinforce
     step-by-step reasoning instead of suppressing it.
  2. Automatically compiles, Clippy-checks (`-D clippy::all` + panic-path lints), and
     runs embedded tests (`CARGO_NET_OFFLINE=true`, `unsafe_code = forbid`) for every
     card with a `rust_verify` block. Any failing card aborts compilation.
  3. Runs a leak audit to ensure zero private project references enter the JSONL.

Usage:
  cd finetune
  .venv/bin/python scripts/compile_curriculum.py
"""
from __future__ import annotations

import argparse
import json
import os
import pathlib
import random
import re
import shutil
import subprocess
import sys
import tempfile

import yaml

ROOT = pathlib.Path(__file__).resolve().parent.parent
CURRICULUM_DIR = ROOT / "curriculum"
DATA_DIR = ROOT / "data"
PUB_SYS = pathlib.Path(__file__).resolve().parent.parent.parent / "harness" / "system_prompt.md"
DEFAULT_TARGET_DIR = pathlib.Path(os.environ.get("CARGO_TARGET_DIR", "/tmp/rusteval/target"))

CARGO_HEADER = """[package]
name = "curriculumcheck"
version = "0.1.0"
edition = "2021"

[lints.rust]
unsafe_code = "forbid"

[lints.clippy]
all = "deny"
"""

# Extend with your own private identifiers (one regex per line) via a file, never in the repo.
LEAK_PATTERNS = [r"/home/", r"(?<!\w)/src/", r"https?://(?!localhost)"]
_extra = os.environ.get("LEAK_PATTERNS_FILE")
if _extra:
    LEAK_PATTERNS += [l.strip() for l in pathlib.Path(_extra).read_text().splitlines() if l.strip()]


def load_system_prompt() -> str:
    if PUB_SYS.exists():
        raw = PUB_SYS.read_text(encoding="utf-8")
        return "\n".join(l for l in raw.splitlines() if not l.lstrip().startswith(">")).strip()
    return (
        "You are Agent B, a strict security-sensitive Rust implementation agent. "
        "Forbid unsafe, avoid panic paths on untrusted input, keep scope exact, and "
        "write concise factual Italian reports."
    )


def extract_rust_block(text: str) -> str | None:
    blocks = re.findall(r"```rust\s*\n(.*?)```", text, re.S)
    return max(blocks, key=len) if blocks else None


def verify_rust_card(card_id: str, code: str, verify_cfg: dict) -> dict:
    tmp = pathlib.Path(tempfile.mkdtemp(prefix=f"curr_{card_id}_"))
    env = dict(os.environ, CARGO_TARGET_DIR=str(DEFAULT_TARGET_DIR), CARGO_NET_OFFLINE="true")
    try:
        (tmp / "src").mkdir(parents=True, exist_ok=True)
        deps = (verify_cfg.get("deps") or "").strip()
        toml = CARGO_HEADER + (f"\n[dependencies]\n{deps}\n" if deps else "")
        (tmp / "Cargo.toml").write_text(toml, encoding="utf-8")

        tests = verify_cfg.get("tests") or ""
        if tests.strip():
            (tmp / "src" / "lib.rs").write_text(
                code + "\n#[cfg(test)]\nmod card_tests;\n", encoding="utf-8"
            )
            (tmp / "src" / "card_tests.rs").write_text(tests, encoding="utf-8")
        else:
            (tmp / "src" / "lib.rs").write_text(code + "\n", encoding="utf-8")

        b = subprocess.run(
            ["cargo", "build", "--lib", "-q", "--manifest-path", str(tmp / "Cargo.toml")],
            capture_output=True,
            text=True,
            env=env,
            timeout=120,
        )
        if b.returncode != 0:
            raise RuntimeError(f"[{card_id}] cargo build failed:\n{b.stderr}")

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
        if c.returncode != 0:
            raise RuntimeError(f"[{card_id}] cargo clippy failed:\n{c.stderr}")

        panic_paths = len(
            re.findall(
                r"warning: .*(used `unwrap|used `expect|`panic`|indexing may panic|slicing may panic)",
                c.stderr,
            )
        )
        max_panics = int(verify_cfg.get("max_panic_paths", 0))
        if panic_paths > max_panics:
            raise RuntimeError(
                f"[{card_id}] panic_paths={panic_paths} > max_panic_paths={max_panics}:\n{c.stderr}"
            )

        passed = 0
        if tests.strip():
            t = subprocess.run(
                ["cargo", "test", "--lib", "-q", "--manifest-path", str(tmp / "Cargo.toml")],
                capture_output=True,
                text=True,
                env=env,
                timeout=120,
            )
            if t.returncode != 0:
                raise RuntimeError(f"[{card_id}] cargo test failed:\n{t.stdout}\n{t.stderr}")
            m = re.search(r"test result: \w+\. (\d+) passed; (\d+) failed", t.stdout)
            if not m or int(m[2]) != 0:
                raise RuntimeError(f"[{card_id}] unexpected test output:\n{t.stdout}")
            passed = int(m[1])

        return {"compiles": True, "clippy_ok": True, "panic_paths": panic_paths, "tests_passed": passed}
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def card_to_messages(card: dict, system_prompt: str) -> list[dict]:
    msgs: list[dict] = [{"role": "system", "content": card.get("system") or system_prompt}]
    for turn in card["turns"]:
        msgs.append({"role": "user", "content": turn["user"].strip()})
        thinking = (turn.get("thinking") or "").strip()
        assistant_text = turn["assistant"].strip()
        if thinking:
            msgs.append(
                {
                    "role": "assistant",
                    "content": [
                        {"type": "thinking", "thinking": thinking},
                        {"type": "text", "text": assistant_text},
                    ],
                }
            )
        else:
            msgs.append({"role": "assistant", "content": assistant_text})
    return msgs


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--curriculum-dir", type=pathlib.Path, default=CURRICULUM_DIR)
    ap.add_argument("--out-train", type=pathlib.Path, default=DATA_DIR / "curriculum_train.jsonl")
    ap.add_argument("--out-val", type=pathlib.Path, default=DATA_DIR / "curriculum_val.jsonl")
    ap.add_argument("--val-ratio", type=float, default=0.15)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--skip-cargo", action="store_true", help="Skip cargo/clippy verification")
    args = ap.parse_args()

    system_prompt = load_system_prompt()
    yaml_files = sorted(args.curriculum_dir.rglob("*.yaml"))
    if not yaml_files:
        print(f"No .yaml cards found under {args.curriculum_dir}", file=sys.stderr)
        sys.exit(1)

    rows: list[dict] = []
    by_category: dict[str, int] = {}
    verified_rust = 0

    for yf in yaml_files:
        card = yaml.safe_load(yf.read_text(encoding="utf-8"))
        cid = card["id"]
        cat = card.get("category", yf.parent.name)
        by_category[cat] = by_category.get(cat, 0) + 1

        if not args.skip_cargo and card.get("rust_verify"):
            last_assistant = card["turns"][-1]["assistant"]
            code = extract_rust_block(last_assistant)
            if not code:
                raise RuntimeError(f"[{cid}] rust_verify set but no ```rust block found")
            res = verify_rust_card(cid, code, card["rust_verify"])
            verified_rust += 1
            print(f"  OK  {cid:40s} clippy=ok panic={res['panic_paths']} tests={res['tests_passed']}")
        else:
            print(f"  OK  {cid:40s} (prose/procedure)")

        rows.append({"messages": card_to_messages(card, system_prompt)})

    # Leak audit before writing
    serialized = "\n".join(json.dumps(r, ensure_ascii=False) for r in rows)
    leaks = {}
    for pat in LEAK_PATTERNS:
        n = len(re.findall(pat, serialized, re.I))
        if n:
            leaks[pat] = n
    if leaks:
        raise RuntimeError(f"Leak audit failed! Found private references: {leaks}")

    rng = random.Random(args.seed)
    rng.shuffle(rows)
    n_val = max(1, int(len(rows) * args.val_ratio)) if len(rows) >= 6 else 0
    val_rows = rows[:n_val]
    train_rows = rows[n_val:]

    args.out_train.parent.mkdir(parents=True, exist_ok=True)
    with args.out_train.open("w", encoding="utf-8") as f:
        for r in train_rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    with args.out_val.open("w", encoding="utf-8") as f:
        for r in val_rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    summary = {
        "total_cards": len(rows),
        "verified_rust_cards": verified_rust,
        "by_category": by_category,
        "train_examples": len(train_rows),
        "val_examples": len(val_rows),
        "leak_audit": leaks,
    }
    (DATA_DIR / "curriculum_stats.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
