# Local LLMs writing security-sensitive Rust: an eval on a V100 + M40

I wanted to know which open-weight models I can actually rely on, running on old datacenter GPUs, for
writing small but strict Rust components: parsers that must never panic on hostile input, path
confinement, rate limiting, bounded thread pools, cancellation-safe async executors.

Eleven local model configurations (nine base models, one low-effort variant and one fine-tune) went
through the same six tasks with a 64k-token budget. A cloud model (GLM-5.4) went through them too, as a reference point. Every answer is compiled, linted with
`clippy -D clippy::all` and graded by hidden tests the model never sees.

**TL;DR**

- **Inkling-2-Mini (Q8_0) solved 6/6**, as many as the cloud reference GLM-5.4. It took 69 minutes
  in total, against 42 for GLM.
- **Qwen4-35B-A3B and Ornith-1.5-122B solved 5/6.** Qwen4 was fast and Ornith was very slow: about
  10 t/s, with most experts running from system RAM. With low reasoning effort Qwen4 finished the
  same five tasks in under half the time.
- **One test sank almost everyone.** Of the models whose t5 solution compiled and ran, all but GLM-5.4
  and Inkling failed the same hidden test, and for five of them (Ornith, Qwen4, Qwen4 Rust-FT,
  Qwen3.8, Raon) it was the only failure: a cancelled caller must keep its
  permits until its blocking work really ends. "Cancellation is not rollback" is still hard.
- **Fine-tuning Qwen4 on a small verified Rust curriculum** made it the fastest 5/6 (38 min), but the
  gain on t5 seen when sampling the bf16 model (9/9 after a Tokio RL stage) did not survive the merge
  into the Q4 GGUF (8/9). Details, holdout results and the anonymised curriculum are in
  [`finetune/`](finetune/README.md).
- **Three more models did not make it.** Qwen3-Coder-30B (no reasoning mode), GLM-4.7-Flash and
  Nanbeige4.3-33B solved 0, 1 and 1 of 6 tasks.
- **Speculative decoding mostly helps.** MTP heads gave +23% (Qwen4) and +33% (Qwen3.8). The DSpark
  drafter gave +11% on Inkling. The other drafters were a mixed bag: n-gram copy drafting helps only
  when editing existing code, and a generic DFlash2 drafter made Raon 38% slower.

![Results heatmap](charts/pass_heatmap-light.svg#gh-light-mode-only)
![Results heatmap](charts/pass_heatmap-dark.svg#gh-dark-mode-only)

## Hardware

| | |
|---|---|
| Host | Dell PowerEdge R730, XenServer; a VM with both GPUs passed through |
| VM | 8 vCPU Xeon E5-2680 v4 (Broadwell, AVX2), 64 GB RAM |
| GPU 0 | Tesla **V100-PCIE-16GB** (Volta, flash attention, does the heavy compute) |
| GPU 1 | Tesla **M40 24GB** (Maxwell, used mostly as extra VRAM for MoE experts) |
| Software | NVIDIA driver 580.196.11, llama.cpp 1.1.1-dev (`llama-server` router mode) |

The layout trick behind most presets: **every layer, the attention and the KV cache stay on the V100**
(`tensor-split = 100,0`, flash attention, q8_0 KV cache). Only the MoE **expert weights** of chosen
layers move to the M40 with `override-tensor`. The M40 then computes only the few active experts per
token, which is memory-bandwidth work it is still decent at, and the V100 keeps everything
latency-critical. For MoE models this beat a plain layer split by a wide margin. On Qwen3.6-35B-A3B at
32k context, generation went from 29 to 54 t/s. All presets are in
[`presets/llama-models.ini`](presets/llama-models.ini).

## Models

| Model | Quant | Type | Notes |
|---|---|---|---|
| GLM-5.4 | cloud (z.ai API) | — | reference; thinking budget 56k tokens |
| Inkling-2-Mini | Q8_0 | 26.4B MoE, 3.4B active, looped layers | sampling temp 1.0 / top-p 1.0 / top-k 0 |
| Ornith-1.5-122B-A10B | UD-Q4_K_XL | 122B MoE, 10B active | experts 0–30 in system RAM; official chat template |
| Qwen4-35B-A3B | UD-Q4_K_XL | 35B MoE, 3B active + MTP head | run at default and at *low* reasoning effort |
| Qwen4-35B-A3B (Rust-FT) | UD-Q4_K_XL (merged LoRA) | 35B MoE, 3B active + MTP head | curriculum SFT + Tokio RL (Tinker), LoRA merged into UD-Q4_K_XL; see [`finetune/`](finetune/README.md) |
| Qwen3.8-27B | UD-Q4_K_XL | 27B dense + MTP head | reasoning effort *high* (the default *xhigh* is too slow, see below) |
| Raon-1-mini | Q8_0 | MoE | needs the vendor's llama.cpp fork; flash attention off |
| Qwen3.6-35B-A3B | UD-Q4_K_XL | 35B MoE, 3B active | previous-generation baseline |
| Qwen3-Coder-30B-A3B-Instruct | UD-Q4_K_XL | 30B MoE, 3B active | non-reasoning coder model; temp 0.6 |
| GLM-4.7-Flash | UD-Q4_K_XL | 30B MoE, reasoning | temp 0.6, 200k context |
| Nanbeige4.3-33B | Q4_K_M | 33B dense, reasoning | layer split across both GPUs, about 6 t/s |

## The tasks

Every task is a short spec: exact public signatures, error enums and an ordered list of rules. The model
must deliver a complete `src/lib.rs`. The full prompts are in [`harness/tasks/`](harness/tasks).

| Task | What it asks for | Hidden tests |
|---|---|---|
| **t1** | Strict bounded parser for a `key = value` limits profile: size cap, unknown or duplicate keys, canonical integers, ranges, first error wins | 21 |
| **t2** | Lexical path confinement of an untrusted relative path: empty, NUL/backslash, absolute, `..`, `.`, length and depth limits, in a defined order | 21 |
| **t3** | Bounded per-key fixed-window rate limiter with eviction and `retry_after`; time is passed in | 6 |
| **t4** | Bounded parallel map on `std::thread::scope`: real parallelism, at most N in flight, ordered results, deterministic first error | 7 |
| **t4r** | Windowed extraction scheduler on a dedicated **rayon** pool: worker-count validation, bounded windows, every item processed exactly once | 11 |
| **t5** | Bounded executor for expensive blocking work (the Argon2 admission pattern) with **tokio** semaphores: non-waiting admission, close, panic → `Failed`, cancellation safety | 9 |

Common rules for every task: Rust 2021, `unsafe_code = forbid`, clean under `cargo clippy -- -D
clippy::all`, no tests inside the file, and untrusted input must never reach a panic path. t4r may use
`rayon =1.12.0` and t5 may use `tokio =1.53.1`; everything else is std only.

## Method

[`harness/run.py`](harness/run.py) talks to any OpenAI-compatible endpoint (llama.cpp `llama-server`).
Each task runs like this:

1. **Round 1:** system prompt + task. The largest ```` ```rust ```` block in the answer becomes `src/lib.rs`.
2. The harness runs `cargo build`, the hidden tests (`cargo test`, 300 s limit, a hang counts as a
   failure) and `cargo clippy` with `-D clippy::all`.
3. If it does not compile or Clippy complains, the compiler/Clippy output goes back to the model, which
   must deliver a corrected file. There are **at most 3 rounds**. Hidden test results are never shown
   to the model.
4. **Pass** means the final file compiles and every hidden test passes.

Clippy is also run with `unwrap_used`, `expect_used`, `panic` and `indexing_slicing` as extra
warnings. That count (`panic_paths` in the CSV) is recorded for information only and does not affect
the score.

**Speed gate (added after the published runs).** Local models are now streamed. Once a model has
generated 1500 tokens, its average decode speed is checked every 250 tokens. If it falls below
`MIN_TPS` (default 25 t/s), the request is cancelled and that task and all the model's remaining tasks
are recorded as `"unusable": true`, meaning unusable on this hardware. A model that reasons for 60k
tokens at 6–10 t/s ties up the GPUs for hours per round, and the gate catches it within minutes.
The results below were produced without the gate, except Nanbeige4.3-33B, which the gate stopped. With it, Ornith-1.5-122B (about 10 t/s) and
Qwen3.8-27B (18–21 t/s) would have been cut; Inkling-2-Mini (26–28 t/s) passes just above the threshold. Set `MIN_TPS=0` to disable it. Cloud models are never
gated.

Settings: `max_tokens = 64000` per round (reasoning + answer) and one run per task. Sampling followed
each vendor's recommendation; it is listed per preset.

**System prompt.** The real runs used a private engineering-conventions document of about 43 KB
(roughly 11k tokens) as the system prompt. That document is not public. This repository ships
[`harness/system_prompt.md`](harness/system_prompt.md) instead: a short stand-in with the same rules
that matter here (scope, no panic paths, bounds, ownership of threads/tasks/permits, path
confinement). With it you can reproduce the benchmark's structure, but not its exact tokens. In two
task prompts (t4r, t5) and three delivered solutions, the private project name was replaced with a
neutral wording. Nothing else was changed.

## Results

Minutes of wall-clock time per task, summed over all rounds. ❌ shows hidden tests passed / total, or
`build error` if the final file did not compile, `test build error` if the file compiled but the hidden tests did not (for example the model declared its own `hidden_tests` module), and `unusable` if the speed gate stopped the model.

| Model | t1 | t2 | t3 | t4 | t4r | t5 | Passed | Total time |
|---|---|---|---|---|---|---|---|---|
| GLM-5.4 (cloud, z.ai) | ✅ 7.7 | ✅ 2.7 | ✅ 4.0 | ✅ 7.8 | ✅ 7.2 | ✅ 12.9 | **6/6** | 42 min |
| Inkling-2-Mini Q8_0 | ✅ 9.9 | ✅ 4.1 | ✅ 13.8 | ✅ 13.2 | ✅ 9.1 | ✅ 18.9 | **6/6** | 69 min |
| Qwen4-35B-A3B UD-Q4_K_XL (Rust-FT + MTP) | ✅ 2.2 | ✅ 1.2 | ✅ 9.6 | ✅ 7.8 | ✅ 3.6 | ❌ 8/9 | **5/6** | 38 min |
| Ornith-1.5-122B-A10B UD-Q4_K_XL | ✅ 32.7 | ✅ 31.9 | ✅ 39.0 | ✅ 79.8 | ✅ 98.0 | ❌ 8/9 | **5/6** | 334 min |
| Qwen4-35B-A3B UD-Q4_K_XL (default effort) | ✅ 16.4 | ✅ 16.6 | ✅ 17.8 | ✅ 15.6 | ✅ 8.6 | ❌ 8/9 | **5/6** | 93 min |
| Qwen4-35B-A3B UD-Q4_K_XL (low effort + MTP) | ✅ 5.4 | ✅ 0.6 | ✅ 2.1 | ✅ 7.2 | ✅ 21.0 | ❌ 2/9 | **5/6** | 44 min |
| Qwen3.8-27B UD-Q4_K_XL (high effort) | ✅ 18.9 | ✅ 9.9 | ✅ 19.1 | ✅ 51.9 | ❌ build error | ❌ 8/9 | **4/6** | 210 min |
| Raon-1-mini Q8_0 | ✅ 8.2 | ✅ 1.4 | ✅ 11.8 | ❌ 2/7 | ❌ 10/11 | ❌ 8/9 | **3/6** | 66 min |
| Qwen3.6-35B-A3B UD-Q4_K_XL | ✅ 4.8 | ✅ 9.4 | ✅ 3.5 | ❌ build error | ❌ build error | ❌ 7/9 | **3/6** | 97 min |
| GLM-4.7-Flash UD-Q4_K_XL | ❌ test build error | ✅ 1.5 | ❌ build error | ❌ build error | ❌ build error | ❌ build error | **1/6** | 67 min |
| Nanbeige4.3-33B Q4_K_M | ❌ build error | ✅ 158.2 | ❌ unusable | ❌ unusable | ❌ unusable | ❌ unusable | **1/6** | 673 min |
| Qwen3-Coder-30B-A3B-Instruct UD-Q4_K_XL | ❌ 19/21 | ❌ test build error | ❌ test build error | ❌ build error | ❌ test build error | ❌ build error | **0/6** | 5 min |

Per-task details (rounds, generated tokens, t/s, panic-path count) are in
[`results/summary.csv`](results/summary.csv). Every record, including transport errors and reruns, is
in [`results/raw/results_64k.jsonl`](results/raw/results_64k.jsonl). The final code each model
delivered is in [`results/solutions/`](results/solutions).

### What separated the models

- **The parsers and the path check (t1–t3) were easy.** Every model passed them, most within minutes.
  The "strict, bounded, typed errors" style is well within reach of current mid-size models.
- **Concurrency is where models dropped out.** Qwen3.6 could not get t4 or t4r to compile within
  3 rounds; both final errors were moved-value ownership mistakes with the closure (`use of moved
  value: f`, `borrow of moved value: windows`). Qwen3.8 failed t4r on a mutable-borrow error. Raon
  compiled t4 but passed only 2/7: result order, the deterministic first error and the parallelism
  cap all failed. Its t4r missed a single worker-selection rule (10/11).
- **t5 (tokio executor) is the real filter.** Only GLM-5.4 and Inkling passed it. Ornith, Qwen4,
  Qwen3.8 and Raon all failed exactly one test, the same one (Qwen3.6 and low-effort Qwen4 failed it
  too, among others):
  `cancelled_caller_keeps_permits_until_work_ends`. If the caller's future is dropped while
  `spawn_blocking` work is still running, the semaphore permits must stay held until that work
  finishes. Most models released them on drop. Qwen4 at low effort did worse: its executor got the
  basic admission logic wrong and passed only 2/9.
- **The three newest additions were not competitive.** Qwen3-Coder-30B (non-reasoning) answers in
  about 20 s but never produced a solution that compiled together with the hidden tests, passing 0/6:
  t1 got 19/21, and three of its files declared their own `hidden_tests` module. GLM-4.7-Flash passed
  only t2 and failed to compile t3 to t5 (t3's first round ran out of the 64k budget). Nanbeige4.3-33B,
  a dense model at about 6 t/s, spent the whole 64k budget on t1 in all three rounds without finishing
  an answer, passed t2 after 158 minutes, and the speed gate then marked the remaining tasks unusable.
- **Lower reasoning effort was a good trade for Qwen4.** The low-effort run passed the same five tasks
  in 44 minutes instead of 93, and its t5 was much worse. Qwen3.8 at its default *xhigh* effort was
  not usable at this size: one repair round alone took more than 8000 s.

### Speed

![Generation speed](charts/speed-light.svg#gh-light-mode-only)
![Generation speed](charts/speed-dark.svg#gh-dark-mode-only)

Decode speed during the eval, weighted by generated tokens. Long reasoning contexts make these numbers
lower than short-prompt benchmarks. Inkling ran *without* its drafter during the eval; with DSpark it
does about 30 t/s. In the default-effort Qwen4 row, t1–t4 ran without MTP and t4r/t5 ran with it.

### Speculative decoding

![Speculative decoding](charts/speculative-light.svg#gh-light-mode-only)
![Speculative decoding](charts/speculative-dark.svg#gh-dark-mode-only)

Measured with [`bench/bench_gen.py`](bench/bench_gen.py), a 3000-token Rust generation prompt, and
[`bench/bench_edit.py`](bench/bench_edit.py), which adds comments to an existing Rust file:

- **MTP heads built into the GGUF** (`--spec-type draft-mtp --spec-draft-n-max 2`) are the easy win.
  Qwen4 went from 47.0 to 57.8 t/s (acceptance 0.54) and Qwen3.8 from 17.1 to 22.8 t/s
  (acceptance 0.68). Depth 2 was the sweet spot.
- **The DSpark drafter for Inkling** (a 0.47 GB model on the M40) gave +11% at depth 2, from 27.2 to
  30.3 t/s with acceptance 0.62. Depth 3 was slower than no drafter at all. One catch: llama.cpp
  allocates the drafter's context on the *main* GPU even when `device-draft = CUDA1`, so two more
  expert layers had to move off the V100.
- **N-gram copy drafting stacked on DSpark** (`spec-type = draft-dspark,ngram-simple`) is
  workload-dependent. It was +10% when editing existing code, where the output repeats the input,
  and −8% when writing new code. A longer n-gram (n=4, up to 16 tokens) was worse in both cases.
- **DFlash2 on Raon-1-mini** reached only about 20% acceptance and dropped speed from 45.7 to roughly
  26–31 t/s.

## Lessons learned on this hardware

- **Router proxy timeout.** `llama-server` in router mode has a 3600 s default proxy timeout. A slow
  model's long generation dies after one hour with `HTTP 500 Failed to read connection`, which looks
  like a model crash. Start the router with `--timeout 14400`; Ornith's t4r needed it.
- **Flash attention on the V100 is not universal.** Raon-1-mini (vendor fork) crashed with
  `unspecified launch failure` when flash attention was on. With it off, the compute buffer grew to
  10.7 GB at 128k context. Fitting it took ctx 81920, ubatch 256 and moving experts 1–19 to the M40;
  see [`presets/raon-1-mini.sh`](presets/raon-1-mini.sh). It also kept the V100 above 140 W, while the
  flash-attention models ran at about 90 W.
- **A 122B MoE on 40 GB of VRAM works, slowly.** Ornith-1.5-122B ran with experts 0–30 in system RAM.
  The VM needed 64 GB of RAM. It solved 5/6, the same as Qwen4, but at about 10 t/s it took 5.5 hours.
- **Qwen4's n-gram embedding table** (a separate 11 GB shard) can stay on the CPU and be read lazily
  (`per_layer_token_embd=CPU`, `lazy-mode = on`), which leaves the VRAM for the experts.

## Caveats

- **One run per task with temperature sampling.** A single ✅ or ❌ is a sample, not a pass rate. The
  close calls (8/9, 10/11) could flip on a rerun.
- **The private system prompt.** Results depend on the private conventions document described above;
  the public stand-in will not give identical numbers.
- **Time is hardware-specific.** The minutes measure this machine and these quantizations, not the
  models in general. GLM-5.4's time includes network and provider load.
- **Small suite.** Six tasks with 75 hidden tests in total. It probes one niche, careful systems Rust,
  and is not a general coding ranking.

## Reproduce

```bash
# 1. serve models (adjust model paths in the preset file)
llama-server --models-preset presets/llama-models.ini --models-max 2 --timeout 14400 --port 8080

# 2. run the eval (needs a Rust toolchain with clippy; first run online to fetch rayon/tokio)
CARGO_NET_OFFLINE=false LLM_API=http://localhost:8080/v1/chat/completions \
  python3 harness/run.py inkling-2-mini t1,t2,t3,t4,t4r,t5

# 3. tables and charts
python3 results/summarize.py && python3 charts/make_charts.py
```

For the cloud reference, use the model name `zai:glm-5.4` and export `ZAI_API_KEY`.

## Layout

```
harness/   run.py, system_prompt.md (public stand-in), tasks/*.txt, tests/*.rs (hidden tests)
presets/   llama.cpp router presets, Raon command line
bench/     speed benchmarks used for the speculative-decoding numbers
finetune/  curriculum cards, compiled datasets, training scripts and holdout results (see its README)
results/   summary.csv/.md, raw JSONL, final solutions per model, summarize.py, extract_solutions.py
charts/    make_charts.py and the rendered SVGs (light + dark)
```

Licensed under MIT. Model weights belong to their respective authors and are not included.
