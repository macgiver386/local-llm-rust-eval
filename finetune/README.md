# Fine-tuning on a Rust curriculum (Qwen4-35B-A3B, Inkling-2-Mini)

After the eval in the [main README](../README.md) I tried to close the gap on the hard tasks (t4, t5 and
the "cancellation is not rollback" test) by fine-tuning with [Tinker](https://thinkingmachines.ai)
(`tinker-cookbook`, LoRA rank 32) on a small, hand-written, **verified** curriculum. Everything in
this directory is anonymised: the cards use a made-up `acme-*` project and the public stand-in system
prompt from [`harness/system_prompt.md`](../harness/system_prompt.md).

## The curriculum (`curriculum/`, `data/`)

36 YAML cards (schema in [`curriculum/SCHEMA.md`](curriculum/SCHEMA.md)), each with a user request, a
`thinking` trace and a final answer. 27 of them carry a `rust_verify` block: the Rust code is compiled,
linted with `clippy -D clippy::all`, checked for panic paths and run against embedded tests before it can
enter the dataset (`scripts/compile_curriculum.py`).

| Category | Cards | Teaches |
|---|---|---|
| `01_pattern_rust` | 9 | bounded parsers, secret newtypes, cancellation-safe Tokio permits, rayon pools, explicit close |
| `02_procedura_agente` | 9 | agent procedure: scope check, `blocked` on ambiguity, handoff report (in Italian) |
| `03_diagnostica_repair` | 9 | real `rustc`/Clippy error → cause → clean fix in one round (E0382, E0599, E0502, Send futures…) |
| `04_anti_pattern` | 9 | what *not* to do: lock across `.await`, permit released on drop, swallowed errors |

Compiled outputs: `data/curriculum_train.jsonl` (31 examples) and `curriculum_val.jsonl` (5) for SFT;
`curriculum_stage1/2/3.jsonl` are RL task banks (6 tasks each, reference solutions verified by
`curriculum/build_stage*.py`): strict parsing, stateful/rayon, Tokio cancellation safety.
The eval tasks (t1–t5) and the holdout tasks (h1–h5) were never used for training.

## Recipes

| Run | Base | Method |
|---|---|---|
| **Curriculum SFT** | Qwen4-35B-A3B | `scripts/train_sft.py`, 3 epochs, lr 5e-5 cosine, batch 8, `qwen4_high_reasoning` renderer (reasoning kept) |
| **Curriculum SFT + RL** | the SFT checkpoint | `scripts/train_rl_rust.py` (GRPO), stage-3 Tokio bank, lr 4e-6, 32k tokens; reward = build + clippy + tests − panic paths, run locally (`scripts/rust_rl_env.py`). Checkpoint at batch 4 |
| RL from base (stages 1→2) | Qwen4-35B-A3B | `scripts/run_qwen4_curriculum.py`; stage 1 finished (8 steps), stage 2 was not completed, so this lineage is not evaluated |
| **Inkling-2-Mini SFT** | Inkling-2-Mini | same SFT recipe (`tml_v0` renderer), LoRA merged back with `scripts/merge_inkling_lora.py`; **no evaluation of the fine-tuned Inkling is published yet** |

The SFT+RL LoRA was converted to GGUF (`scripts/convert_qwen4_tinker_lora_to_gguf.py`) and merged into the
`UD-Q4_K_XL` weights (`scripts/merge_lora_quant.cpp`) to be served by llama.cpp with the MTP head. That is
the "Rust-FT" row in the main results table.

## Holdout evaluation (`holdout_eval/`)

Five new tasks the models never saw (h1 service-metadata parser, h2 artifact-path confiner, h3 token
bucket, h4 ordered fail-fast filter-map on `thread::scope`, h5 cancellation-safe weighted lease pool on
Tokio). Same harness rules as the main eval: 64k tokens, at most 3 rounds, hidden tests. Rounds in
brackets; ✅ = compiles and all hidden tests pass.

| Model | h1 | h2 | h3 | h4 | h5 | Passed |
|---|---|---|---|---|---|---|
| Inkling-2-Mini Q8_0 (base) | ❌ 7/8 (2) | ✅ (1) | ✅ (1) | ✅ (2) | ✅ (1) | 4/5 |
| Qwen4-35B-A3B (base) | ✅ (1) | ✅ (1) | ✅ (2) | ✅ (2) | ✅ (3) | 5/5 |
| Qwen4 Rust-FT, GGUF run 1 | ❌ 7/8 (2) | ✅ (1) | ✅ (1) | ✅ (1) | ✅ (1) | 4/5 |
| Qwen4 Rust-FT, GGUF run 2 | ✅ (2) | ✅ (2) | ✅ (1) | ✅ (3) | ✅ (1) | 5/5 |

The same fine-tune sampled directly on Tinker (bf16, before quantisation), on the five holdouts plus the
main eval's t5:

| Model (Tinker sampling) | h1 | h2 | h3 | h4 | h5 | t5 | Passed |
|---|---|---|---|---|---|---|---|
| Curriculum SFT | ❌ 7/8 | ✅ | ✅ | ✅ | ✅ | ❌ 2/9 | 4/6 |
| Curriculum SFT + RL | ❌ 7/8 | ✅ | ✅ | ✅ | ✅ | **✅ 9/9** | 5/6 |

What this shows:

- **On the holdouts the fine-tune is at best on par with the base model**, which already passes 5/5.
  The clearest gain is wall-clock time on h3 and h5 (see `out/results_holdout.jsonl`).
  Five tasks and one sample each cannot separate 4/5 from 5/5.
- **The Tokio RL stage fixed t5 where it was trained**: SFT alone failed it (2/9), SFT+RL passed 9/9,
  including `cancelled_caller_keeps_permits_until_work_ends`, the test that sank six of the nine models
  in the main table.
- **That gain did not survive the merge into Q4.** The served GGUF (`UD-Q4_K_XL` + merged LoRA) still
  failed the same t5 test (8/9). The LoRA was trained against the bf16 model; I have not isolated whether
  quantisation, the merge, or sampling noise is responsible.
- h1 is the task most often missed, always by a single test (7/8): Inkling, GGUF run 1 and both Tinker runs.

Raw records: `holdout_eval/out/*.jsonl` (the two GGUF runs are in `results_holdout.jsonl`, `run` = 1/2;
the Tinker runs have no tokens/s). Run with
`LLM_API=http://localhost:8080/v1/chat/completions python3 finetune/holdout_eval/run_holdout.py <model> h1,h2,h3,h4,h5`.

## Not included

The SFT set built from my own earlier eval runs and private work orders (163 examples) and the Tinker run
directories are not published. The Tinker training scripts need a `TINKER_API_KEY` and `tinker-cookbook==0.8.1`.
