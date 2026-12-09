"""Generation speed benchmark: 3000-token Rust prompt, 2 repetitions, reports t/s and draft acceptance.
Usage: LLM_API=... python3 bench/bench_gen.py MODEL [MODEL...]"""
import json, os, sys, time, urllib.request
API = os.environ.get("LLM_API", "http://localhost:8080/v1/chat/completions")
PROMPT = "Write a complete Rust module implementing a generic LRU cache with O(1) get/put using a HashMap and an index-based doubly linked list in a Vec, with doc comments and unit tests."
for model in sys.argv[1:]:
    for rep in range(2):
        body = {"model": model, "messages": [{"role": "user", "content": PROMPT}], "max_tokens": 3000, "seed": 1}
        t = time.time()
        with urllib.request.urlopen(urllib.request.Request(API, json.dumps(body).encode(), {"Content-Type": "application/json"}), timeout=3600) as r:
            d = json.load(r)
        tm = d.get("timings", {})
        print(f"{model:22} rep{rep} gen={d['usage']['completion_tokens']:5} tps={tm.get('predicted_per_second', 0):6.1f} "
              f"draft_n={tm.get('draft_n', '-')} accepted={tm.get('draft_n_accepted', '-')} wall={time.time()-t:6.1f}s", flush=True)
