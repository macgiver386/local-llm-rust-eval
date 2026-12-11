#!/usr/bin/env python3
"""Render the README charts (light + dark SVG) from results/summary.csv and the speed benchmarks."""
import csv, pathlib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap

HERE = pathlib.Path(__file__).resolve().parent
ROWS = list(csv.DictReader(open(HERE.parent / "results" / "summary.csv")))
TASKS = ["t1", "t2", "t3", "t4", "t4r", "t5"]
SHORT = {
    "GLM-5.4 (cloud, z.ai)": "GLM-5.4 (cloud)",
    "Inkling-2-Mini Q8_0": "Inkling-2-Mini Q8",
    "Ornith-1.5-122B-A10B UD-Q4_K_XL": "Ornith-1.5-122B",
    "Qwen4-35B-A3B UD-Q4_K_XL (default effort)": "Qwen4-35B-A3B",
    "Qwen4-35B-A3B UD-Q4_K_XL (low effort + MTP)": "Qwen4-35B-A3B low",
    "Qwen3.8-27B UD-Q4_K_XL (high effort)": "Qwen3.8-27B high",
    "Raon-1-mini Q8_0": "Raon-1-mini Q8",
    "Qwen3.6-35B-A3B UD-Q4_K_XL": "Qwen3.6-35B-A3B",
    "Qwen4-35B-A3B UD-Q4_K_XL (Rust-FT + MTP)": "Qwen4 Rust-FT",
    "Qwen3-Coder-30B-A3B-Instruct UD-Q4_K_XL": "Qwen3-Coder-30B",
    "GLM-4.7-Flash UD-Q4_K_XL": "GLM-4.7-Flash",
    "Nanbeige4.3-33B Q4_K_M": "Nanbeige4.3-33B",
}
MODELS = list(dict.fromkeys(r["model"] for r in ROWS))
CELL = {(r["model"], r["task"]): r for r in ROWS}

THEMES = {
    "light": dict(surface="#fcfcfb", ink="#0b0b0b", ink2="#52514e", grid="#e4e3df", neutral="#f0efec",
                  blue="#2a78d6", red="#e34948", ramp=["#cde2fb", "#86b6ef", "#2a78d6", "#184f95", "#0d366b"]),
    "dark": dict(surface="#1a1a19", ink="#f0efec", ink2="#c3c2b7", grid="#383835", neutral="#2c2c2a",
                 blue="#3987e5", red="#e66767", ramp=["#0d366b", "#184f95", "#256abf", "#5598e7", "#9ec5f4"]),
}


def style(fig, ax, t):
    fig.patch.set_facecolor(t["surface"])
    ax.set_facecolor(t["surface"])
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.spines["bottom"].set_color(t["grid"])
    ax.tick_params(colors=t["ink2"], length=0)
    ax.xaxis.label.set_color(t["ink2"])


def title(fig, t, text, sub):
    fig.text(0.01, 0.97, text, color=t["ink"], fontsize=13, weight="bold", va="top")
    fig.text(0.01, 0.905, sub, color=t["ink2"], fontsize=9.5, va="top")


def heatmap(t, mode):
    """Minutes per task; failed tasks shown as neutral cells with the test score."""
    fig, ax = plt.subplots(figsize=(9, 6.4))
    style(fig, ax, t)
    ax.spines["bottom"].set_visible(False)
    cmap = LinearSegmentedColormap.from_list("seq", t["ramp"])
    vmax = 100.0
    for i, m in enumerate(MODELS):
        for j, task in enumerate(TASKS):
            r = CELL[(m, task)]
            ok = r["passed"] == "True"
            mins = float(r["minutes"])
            if ok:
                frac = min(mins, vmax) / vmax
                color = cmap(frac ** 0.5)
                dark_cell = (frac ** 0.5) > 0.45
                txt = f"{mins:.0f}" if mins >= 10 else f"{mins:.1f}"
                tc = "#ffffff" if (dark_cell if mode == "light" else frac ** 0.5 < 0.7) else "#0b0b0b"
            else:
                color, txt, tc = t["neutral"], "✗ " + r["tests"].replace("test build error", "tests\u2192build").replace("build error", "build"), t["ink2"]
            ax.add_patch(plt.Rectangle((j + 0.03, i + 0.05), 0.94, 0.9, color=color, lw=0))
            ax.text(j + 0.5, i + 0.5, txt, ha="center", va="center", fontsize=9.5, color=tc)
        n = sum(CELL[(m, x)]["passed"] == "True" for x in TASKS)
        ax.text(len(TASKS) + 0.15, i + 0.5, f"{n}/6", va="center", fontsize=10.5, weight="bold", color=t["ink"])
    ax.set_xlim(0, len(TASKS) + 0.7)
    ax.set_ylim(len(MODELS), -0.6)
    ax.set_yticks([i + 0.5 for i in range(len(MODELS))], [SHORT[m] for m in MODELS])
    ax.set_xticks([j + 0.5 for j in range(len(TASKS))] + [len(TASKS) + 0.35], TASKS + ["pass"])
    ax.xaxis.tick_top()
    title(fig, t, "Rust tasks: minutes to a passing solution",
          "Cell = wall-clock minutes over all rounds (stronger color = slower). ✗ = failed, with hidden tests passed / total.")
    fig.subplots_adjust(left=0.19, right=0.99, top=0.83, bottom=0.03)
    return fig


def tokens_per_second(t, mode):
    """Token-weighted mean decode speed during the eval, one bar per model."""
    speed = []
    for m in MODELS:
        rs = [CELL[(m, x)] for x in TASKS]
        w = sum(int(r["gen_tokens"]) for r in rs)
        speed.append(sum(float(r["tps"]) * int(r["gen_tokens"]) for r in rs) / w)
    order = sorted(range(len(MODELS)), key=lambda i: speed[i])
    fig, ax = plt.subplots(figsize=(9, 5.4))
    style(fig, ax, t)
    y = range(len(order))
    ax.barh(y, [speed[i] for i in order], height=0.6, color=t["blue"], edgecolor=t["surface"], linewidth=2)
    for k, i in enumerate(order):
        ax.text(speed[i] + 1, k, f"{speed[i]:.0f}", va="center", fontsize=9.5, color=t["ink"])
    ax.set_yticks(list(y), [SHORT[MODELS[i]] for i in order])
    ax.xaxis.grid(True, color=t["grid"], lw=0.8)
    ax.set_axisbelow(True)
    ax.set_xlabel("tokens / s (decode)")
    title(fig, t, "Generation speed during the eval",
          "Mean decode speed over all rounds, weighted by generated tokens. GLM-5.4 is a cloud API (end-to-end rate).")
    fig.subplots_adjust(left=0.19, right=0.97, top=0.86, bottom=0.10)
    return fig


# Speed benchmarks (bench/bench_gen.py and bench/bench_edit.py), t/s without -> with drafter.
SPEC = [
    ("Qwen3.8-27B · MTP depth 2", 17.1, 22.8),
    ("Qwen4-35B-A3B · MTP depth 2", 47.0, 57.8),
    ("Inkling-2-Mini · DSpark depth 2", 27.2, 30.3),
    ("Inkling · +ngram, editing code", 32.6, 35.7),
    ("Inkling · +ngram, new code", 30.3, 28.0),
    ("Inkling-2-Mini · DSpark depth 3", 27.2, 26.0),
    ("Raon-1-mini · DFlash2", 45.7, 28.5),
]


def speculative(t, mode):
    fig, ax = plt.subplots(figsize=(9, 4.2))
    style(fig, ax, t)
    pct = [(b / a - 1) * 100 for _, a, b in SPEC]
    y = list(range(len(SPEC)))[::-1]
    ax.barh(y, pct, height=0.6, color=[t["blue"] if p >= 0 else t["red"] for p in pct],
            edgecolor=t["surface"], linewidth=2)
    for yy, p, (_, a, b) in zip(y, pct, SPEC):
        lbl = f"{p:+.0f}%"
        ax.text(p + (1.5 if p >= 0 else -1.5), yy, lbl, va="center", ha="left" if p >= 0 else "right",
                fontsize=9, color=t["ink"])
    ax.axvline(0, color=t["ink2"], lw=1)
    ax.set_yticks(y, [f"{s[0]}  ({s[1]:g} → {s[2]:g} t/s)" for s in SPEC])
    ax.set_xlim(-50, 45)
    ax.xaxis.grid(True, color=t["grid"], lw=0.8)
    ax.set_axisbelow(True)
    ax.set_xlabel("decode speed change vs. no drafter (ngram rows: vs. DSpark alone)")
    title(fig, t, "Speculative decoding on V100 + M40",
          "3000-token Rust generation prompt; the editing row adds comments to an existing file.")
    fig.subplots_adjust(left=0.40, right=0.98, top=0.82, bottom=0.13)
    return fig


for name, fn in [("pass_heatmap", heatmap), ("speed", tokens_per_second), ("speculative", speculative)]:
    for mode, t in THEMES.items():
        fig = fn(t, mode)
        fig.savefig(HERE / f"{name}-{mode}.svg", facecolor=t["surface"])
        plt.close(fig)
print("ok")
