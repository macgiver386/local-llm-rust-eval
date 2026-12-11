#!/usr/bin/env python3
"""Download trained Tinker weights for thinkingmachines/Inkling-2-Mini and prepare them
as either a standalone PEFT LoRA adapter or a merged HuggingFace model for GGUF conversion.

Usage:
  export TINKER_API_KEY="..."
  # 1) Fast path: download + build PEFT LoRA adapter
  .venv/bin/python scripts/export_weights.py \
      --tinker-path "tinker://<run-id>/sampler_weights/final" \
      --mode lora

  # 2) Full merged HF model (ready for llama.cpp convert_hf_to_gguf.py -> Q8_0)
  .venv/bin/python scripts/export_weights.py \
      --tinker-path "tinker://<run-id>/sampler_weights/final" \
      --mode merged
"""
from __future__ import annotations

import argparse
import pathlib

from tinker_cookbook import weights

ROOT = pathlib.Path(__file__).resolve().parent.parent
BASE_MODEL = "thinkingmachines/Inkling-2-Mini"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tinker-path", required=True, help="e.g. tinker://<run-id>/sampler_weights/final")
    ap.add_argument("--mode", choices=("lora", "merged"), default="lora")
    ap.add_argument("--base-model", default=BASE_MODEL)
    ap.add_argument("--out-dir", type=pathlib.Path, default=ROOT / "weights")
    args = ap.parse_args()

    raw_dir = args.out_dir / "tinker_raw"
    raw_dir.mkdir(parents=True, exist_ok=True)

    print(f"[1/2] Downloading checkpoint from {args.tinker_path} -> {raw_dir}")
    adapter_dir = weights.download(
        tinker_path=args.tinker_path,
        output_dir=str(raw_dir),
    )

    if args.mode == "lora":
        peft_dir = args.out_dir / "peft_lora"
        print(f"[2/2] Building PEFT LoRA adapter -> {peft_dir}")
        weights.build_lora_adapter(
            base_model=args.base_model,
            adapter_path=adapter_dir,
            output_path=str(peft_dir),
        )
        print("\nDone! Next steps for your llama.cpp host:")
        print(f"  1. Copy {peft_dir} to the llama.cpp host and convert with llama.cpp:")
        print("     python3 /opt/llama.cpp/convert_lora_to_gguf.py ./peft_lora --base-model-id thinkingmachines/Inkling-2-Mini --outfile /opt/models/inkling-2-mini-rust-lora.gguf")
        print("  2. Add `lora = /opt/models/inkling-2-mini-rust-lora.gguf` to a new preset in /etc/llama-models.ini.")
    else:
        merged_dir = args.out_dir / "merged_hf"
        print(f"[2/2] Merging LoRA into full HF model -> {merged_dir}")
        weights.build_hf_model(
            base_model=args.base_model,
            adapter_path=adapter_dir,
            output_path=str(merged_dir),
        )
        print("\nDone! Next steps for your llama.cpp host:")
        print("  1. Convert merged HF model to GGUF Q8_0:")
        print(f"     python3 /opt/llama.cpp/convert_hf_to_gguf.py {merged_dir} --outfile /opt/models/Inkling-2-Mini-Rust-Q8_0.gguf --outtype q8_0")
        print("  2. Point a new preset in /etc/llama-models.ini to /opt/models/Inkling-2-Mini-Rust-Q8_0.gguf.")


if __name__ == "__main__":
    main()
