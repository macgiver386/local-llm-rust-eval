#!/usr/bin/env python3
"""Build results/summary.csv and the markdown results table from results/raw/results_64k.jsonl.

A task counts as PASSED when the final round compiles and every hidden test passes.
When a model/task pair was run more than once (transport errors, reruns), the last complete
record is used; records that ended in a transport error are listed but never scored.
"""
import csv, json, pathlib, sys

HERE = pathlib.Path(__file__).resolve().parent
RAW = HERE / "raw" / "results_64k.jsonl"
TASKS = ["t1", "t2", "t3", "t4", "t4r", "t5"]

# Display name -> (server model id per task). Qwen4 "default" t4r/t5 ran on the MTP preset
# (same weights and sampling; MTP is lossless speculative decoding).
LINEUP = [
    ("GLM-5.4 (cloud, z.ai)", {t: "zai:glm-5.4" for t in TASKS}),
    ("Inkling-2-Mini Q8_0", {t: "inkling-2-mini" for t in TASKS}),
    ("Qwen4-35B-A3B UD-Q4_K_XL (Rust-FT + MTP)", {t: "qwen4-35b-a3b-fasti" for t in TASKS}),
    ("Ornith-1.5-122B-A10B UD-Q4_K_XL", {t: "ornith-1.5-122b-a10b" for t in TASKS}),
    ("Qwen4-35B-A3B UD-Q4_K_XL (default effort)",
     {**{t: "qwen4-35b-a3b" for t in TASKS[:4]}, "t4r": "qwen4-35b-a3b-mtp", "t5": "qwen4-35b-a3b-mtp"}),
    ("Qwen4-35B-A3B UD-Q4_K_XL (low effort + MTP)", {t: "qwen4-35b-a3b-low" for t in TASKS}),
    ("Qwen3.8-27B UD-Q4_K_XL (high effort)", {t: "qwen3.8-27b-high" for t in TASKS}),
    ("Raon-1-mini Q8_0", {t: "raon-1-mini" for t in TASKS}),
    ("Qwen3.6-35B-A3B UD-Q4_K_XL", {t: "qwen3.6-35b-a3b" for t in TASKS}),
    ("Qwen3-Coder-30B-A3B-Instruct UD-Q4_K_XL", {t: "qwen3-coder-30b-a3b-instruct" for t in TASKS}),
    ("GLM-4.7-Flash UD-Q4_K_XL", {t: "glm-4.7-flash" for t in TASKS}),
    ("Nanbeige4.3-33B Q4_K_M", {t: "nanbeige4.3-33b" for t in TASKS}),
]


def load():
    last = {}
    for line in RAW.read_text().splitlines():
        d = json.loads(line)
        if d.get("rounds") or d.get("unusable"):
            last[(d["model"], d["task"])] = d
    return last


def score(rec):
    if not rec.get("rounds"):  # speed gate: model recorded as unusable on this hardware
        return {"passed": False, "tests": "unusable", "rounds": 0, "minutes": 0.0, "gen_tokens": 0,
                "tps": 0.0, "panic_paths": 0, "build_err": ""}
    r = rec["rounds"][-1]
    total = r["passed"] + max(r["failed"], 0)
    ok = bool(r["compiles"]) and r["failed"] == 0 and r["passed"] > 0
    return {
        "passed": ok,
        "tests": ("test build error" if r["failed"] < 0 else f"{r['passed']}/{total}") if r["compiles"] else "build error",
        "rounds": len(rec["rounds"]),
        "minutes": round(sum(x["secs"] for x in rec["rounds"]) / 60, 1),
        "gen_tokens": sum(x.get("gen_tokens") or 0 for x in rec["rounds"]),
        "tps": round(sum(x["tps"] for x in rec["rounds"]) / len(rec["rounds"]), 1),
        "panic_paths": r.get("panic_paths", 0),
        "build_err": ((r.get("build_err") or "").splitlines() or [""])[0][:80] if not r["compiles"] else "",
    }


def main():
    last = load()
    rows, md = [], []
    md.append("| Model | " + " | ".join(TASKS) + " | Passed | Total time |")
    md.append("|---|" + "---|" * len(TASKS) + "---|---|")
    for name, ids in LINEUP:
        cells, n_ok, mins = [], 0, 0.0
        for t in TASKS:
            rec = last.get((ids[t], t))
            if rec is None:
                if ids[t] == "nanbeige4.3-33b":  # remaining tasks skipped after the speed gate tripped
                    rec = {"unusable": True}
                else:
                    cells.append("–")
                    continue
            s = score(rec)
            rows.append({"model": name, "server_id": ids[t], "task": t, **s})
            n_ok += s["passed"]
            mins += s["minutes"]
            if s["passed"]:
                cells.append(f"✅ {s['minutes']}")
            else:
                cells.append(f"❌ {s['tests']}")
        md.append(f"| {name} | " + " | ".join(cells) + f" | **{n_ok}/6** | {round(mins)} min |")
    with open(HERE / "summary.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    out = "\n".join(md) + "\n"
    (HERE / "summary.md").write_text(out)
    sys.stdout.write(out)


if __name__ == "__main__":
    main()
