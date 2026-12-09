"""Edit-style speed benchmark: ask the model to add comments to an existing Rust file (input-heavy, copy-friendly).
Usage: LLM_API=... python3 bench/bench_edit.py results/solutions/inkling-2-mini/t4.rs MODEL [MODEL...]"""
import json, os, re, sys, time, urllib.request
API = os.environ.get("LLM_API", "http://localhost:8080/v1/chat/completions")
md = open(sys.argv[1]).read()
code = md if sys.argv[1].endswith(".rs") else max(re.findall(r"```rust\n(.*?)```", md, re.S), key=len)
PROMPT = "Add a /// doc comment to every public item and a short // comment above each non-trivial block in this Rust module. Do not change any code. Return the complete file in one ```rust block.\n\n```rust\n" + code + "```"
for model in sys.argv[2:]:
    for rep in range(2):
        body = {"model": model, "messages": [{"role": "user", "content": PROMPT}], "max_tokens": 4000, "seed": 1}
        t = time.time()
        with urllib.request.urlopen(urllib.request.Request(API, json.dumps(body).encode(), {"Content-Type": "application/json"}), timeout=3600) as r:
            d = json.load(r)
        tm = d.get("timings", {})
        print(f"EDIT {model:30} rep{rep} gen={d['usage']['completion_tokens']:5} tps={tm.get('predicted_per_second', 0):6.1f} draft_n={tm.get('draft_n', '-')} accepted={tm.get('draft_n_accepted', '-')} wall={time.time()-t:6.1f}s", flush=True)
