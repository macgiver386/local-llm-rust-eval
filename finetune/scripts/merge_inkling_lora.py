#!/usr/bin/env python3
"""Merge a Tinker LoRA adapter (weights/tinker_raw) into thinkingmachines/Inkling-2-Mini.

Because Inkling-2-Mini stores MoE experts in NVFP4 (w13_weight with interleaved w1/w3 rows,
w2_weight) and uses `model.llm.*` keys while Tinker saves `language_model.*` LoRA keys,
this script:
  1. Dequantizes NVFP4 expert weights to float32 using the exact llama.cpp inkling2.py formula.
  2. Applies all 217 LoRA pairs (attention, w1/w2/w3 experts, lm_head -> unembed) in float32.
  3. Writes a clean BF16 HuggingFace model directory ready for `convert_hf_to_gguf.py --outtype q8_0`.
"""
from __future__ import annotations

import argparse
import json
import pathlib
import shutil

import numpy as np
import torch
from safetensors import safe_open
from safetensors.torch import save_file

ROOT = pathlib.Path(__file__).resolve().parent.parent


def _e4m3_table() -> np.ndarray:
    codes = np.arange(256, dtype=np.uint8)
    exponent = ((codes & 0x7F) >> 3).astype(np.int32)
    mantissa = (codes & 7).astype(np.float32)
    values = np.where(
        exponent == 0,
        np.ldexp(mantissa, -9),
        np.ldexp(1 + mantissa / 8, exponent - 7),
    )
    values = np.where(codes & 0x80, -values, values)
    values[(codes & 0x7F) == 0x7F] = np.nan
    return values.astype(np.float32)


_E4M3 = _e4m3_table()
_E2M1 = np.array(
    [0, 0.5, 1, 1.5, 2, 3, 4, 6, -0.0, -0.5, -1, -1.5, -2, -3, -4, -6],
    dtype=np.float32,
)


def dequant_experts(
    weight: torch.Tensor,
    scale: torch.Tensor,
    amax: torch.Tensor | None,
    denominator: torch.Tensor | None,
) -> torch.Tensor:
    """Dequantize [E, rows, ...] NVFP4 or MXFP8 expert tensor -> float32 [E, rows, cols]."""
    packed = weight.view(torch.uint8).numpy()
    scales = scale.view(torch.uint8).numpy()
    E, rows, last = packed.shape
    if amax is not None and denominator is not None:
        a = amax.float().numpy()
        d = float(denominator.float().item())
        assert np.isfinite(d) and d > 0
        out = np.empty((E, rows, last * 2), dtype=np.float32)
        for e in range(E):
            bs = _E4M3[scales[e]]
            vals = np.empty((rows, last * 2), dtype=np.float32)
            vals[:, 0::2] = _E2M1[packed[e] & 15]
            vals[:, 1::2] = _E2M1[packed[e] >> 4]
            vals.reshape(rows, -1, 16)[:] *= bs[:, :, None]
            vals *= np.float32(a[e]) / np.float32(d)
            out[e] = vals
    else:
        # MXFP8: E4M3FN values + UE8M0 block scale (block size 32)
        out = np.empty((E, rows, last), dtype=np.float32)
        for e in range(E):
            vals = _E4M3[packed[e]]
            bs = np.ldexp(np.ones(scales[e].shape, dtype=np.float32), scales[e].astype(np.int32) - 127)
            vals.reshape(rows, -1, 32)[:] *= bs[:, :, None]
            out[e] = vals
    t = torch.from_numpy(out)
    assert torch.isfinite(t).all(), "Non-finite value after expert dequantization"
    return t


def find_hf_snapshot(model_id: str) -> pathlib.Path:
    cache_dir = pathlib.Path.home() / ".cache" / "huggingface" / "hub" / f"models--{model_id.replace('/', '--')}" / "snapshots"
    snaps = sorted(p for p in cache_dir.iterdir() if p.is_dir())
    if not snaps:
        raise FileNotFoundError(f"No cached HF snapshot found under {cache_dir}")
    return snaps[-1]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-model", default="thinkingmachines/Inkling-2-Mini")
    ap.add_argument("--adapter-dir", type=pathlib.Path, default=ROOT / "weights" / "tinker_raw")
    ap.add_argument("--out-dir", type=pathlib.Path, default=ROOT / "weights" / "merged_hf")
    args = ap.parse_args()

    snap = find_hf_snapshot(args.base_model)
    print(f"Base snapshot: {snap}")

    adapter_cfg = json.loads((args.adapter_dir / "adapter_config.json").read_text(encoding="utf-8"))
    r = float(adapter_cfg["r"])
    alpha = float(adapter_cfg["lora_alpha"])
    scaling = alpha / r
    print(f"LoRA config: r={r}, alpha={alpha}, scaling={scaling}")

    # Load all LoRA A/B pairs into CPU memory (~1.5 GB total)
    lora_pairs: dict[str, tuple[torch.Tensor, torch.Tensor]] = {}
    with safe_open(str(args.adapter_dir / "adapter_model.safetensors"), framework="pt", device="cpu") as af:
        akeys = list(af.keys())
        for k in akeys:
            if not k.endswith(".lora_A.weight"):
                continue
            prefix = k[: -len(".lora_A.weight")]
            a = af.get_tensor(prefix + ".lora_A.weight").float()
            b = af.get_tensor(prefix + ".lora_B.weight").float()
            lora_pairs[prefix] = (a, b)
    print(f"Loaded {len(lora_pairs)} LoRA pairs.")

    # Map base weight keys -> adapter prefix
    standard_map: dict[str, str] = {}
    for prefix in lora_pairs:
        if prefix == "language_model.lm_head":
            standard_map["model.llm.unembed.weight"] = prefix
        elif ".mlp.experts." not in prefix:
            base_key = prefix.replace("language_model.", "model.llm.", 1) + ".weight"
            standard_map[base_key] = prefix

    if args.out_dir.exists():
        shutil.rmtree(args.out_dir)
    args.out_dir.mkdir(parents=True, exist_ok=True)

    # Copy metadata & tokenizer files (skip hf_quant_config.json and safetensors)
    for item in snap.iterdir():
        if item.name.endswith(".safetensors") or item.name in ("model.safetensors.index.json", "hf_quant_config.json"):
            continue
        if item.is_file():
            shutil.copy2(item, args.out_dir / item.name)

    idx = json.loads((snap / "model.safetensors.index.json").read_text(encoding="utf-8"))
    weight_map: dict[str, str] = idx["weight_map"]

    # Group keys by shard
    shards: dict[str, list[str]] = {}
    for k, shard_name in weight_map.items():
        shards.setdefault(shard_name, []).append(k)

    # Helper to load any companion tensor from its shard
    def load_base_tensor(key: str) -> torch.Tensor:
        with safe_open(str(snap / weight_map[key]), framework="pt", device="cpu") as sf:
            return sf.get_tensor(key)

    new_weight_map: dict[str, str] = {}
    total_size = 0
    applied: set[str] = set()
    shard_idx = 0

    # Skip vision & MTP tensors (llama.cpp inkling2.py skips them anyway) to keep output compact
    skip_substrings = ("visual.", "vision_tower.", "mtp.", "markov_head", "nextn_predict")
    companion_suffixes = ("_scale", "_amax", "_outer_scale_denominator")

    for shard_name in sorted(shards.keys()):
        keys = shards[shard_name]
        out_tensors: dict[str, torch.Tensor] = {}

        with safe_open(str(snap / shard_name), framework="pt", device="cpu") as sf:
            for k in sorted(keys):
                if any(s in k for s in skip_substrings):
                    continue
                if k.endswith(companion_suffixes):
                    continue

                t = sf.get_tensor(k)

                if k.endswith(".w13_weight"):
                    layer_prefix = k.replace("model.llm.", "language_model.", 1).replace(".w13_weight", "")
                    has_amax = (k + "_amax") in weight_map
                    w_f32 = dequant_experts(
                        t,
                        load_base_tensor(k + "_scale"),
                        load_base_tensor(k + "_amax") if has_amax else None,
                        load_base_tensor(k + "_outer_scale_denominator") if has_amax else None,
                    )
                    p1, p3 = layer_prefix + ".w1", layer_prefix + ".w3"
                    if p1 in lora_pairs:
                        a1, b1 = lora_pairs[p1]
                        # a1: (1, r, hidden), b1: (E, inter, r) -> (E, inter, hidden)
                        delta1 = torch.matmul(b1, a1) * scaling
                        w_f32[:, 0::2, :] += delta1
                        applied.add(p1)
                    if p3 in lora_pairs:
                        a3, b3 = lora_pairs[p3]
                        delta3 = torch.matmul(b3, a3) * scaling
                        w_f32[:, 1::2, :] += delta3
                        applied.add(p3)
                    t = w_f32.to(torch.bfloat16)
                    kind = "NVFP4" if has_amax else "MXFP8"
                    print(f"  Merged {kind}+LoRA {k} -> {tuple(t.shape)} bf16", flush=True)

                elif k.endswith(".w2_weight"):
                    layer_prefix = k.replace("model.llm.", "language_model.", 1).replace(".w2_weight", "")
                    has_amax = (k + "_amax") in weight_map
                    w_f32 = dequant_experts(
                        t,
                        load_base_tensor(k + "_scale"),
                        load_base_tensor(k + "_amax") if has_amax else None,
                        load_base_tensor(k + "_outer_scale_denominator") if has_amax else None,
                    )
                    p2 = layer_prefix + ".w2"
                    if p2 in lora_pairs:
                        a2, b2 = lora_pairs[p2]
                        # a2: (E, r, inter), b2: (1, hidden, r) -> (E, hidden, inter)
                        delta2 = torch.matmul(b2, a2) * scaling
                        w_f32 += delta2
                        applied.add(p2)
                    t = w_f32.to(torch.bfloat16)
                    kind = "NVFP4" if has_amax else "MXFP8"
                    print(f"  Merged {kind}+LoRA {k} -> {tuple(t.shape)} bf16", flush=True)

                elif k in standard_map:
                    prefix = standard_map[k]
                    a, b = lora_pairs[prefix]
                    orig_dtype = t.dtype
                    w_f32 = t.float() + torch.matmul(b, a) * scaling
                    t = w_f32.to(orig_dtype)
                    applied.add(prefix)

                out_tensors[k] = t.contiguous()

                # Flush shards around ~4.5 GB to keep peak memory & file sizes manageable
                cur_bytes = sum(x.numel() * x.element_size() for x in out_tensors.values())
                if cur_bytes >= 4_500_000_000:
                    shard_idx += 1
                    out_name = f"model-{shard_idx:05d}.safetensors"
                    save_file(out_tensors, str(args.out_dir / out_name))
                    for tk, tv in out_tensors.items():
                        new_weight_map[tk] = out_name
                        total_size += tv.numel() * tv.element_size()
                    print(f"Saved {out_name} ({cur_bytes / 1e9:.2f} GB)")
                    out_tensors = {}

        if out_tensors:
            shard_idx += 1
            out_name = f"model-{shard_idx:05d}.safetensors"
            save_file(out_tensors, str(args.out_dir / out_name))
            for tk, tv in out_tensors.items():
                new_weight_map[tk] = out_name
                total_size += tv.numel() * tv.element_size()
            print(f"Saved {out_name}")

    missing = set(lora_pairs.keys()) - applied
    print(f"Applied {len(applied)}/{len(lora_pairs)} LoRA pairs. Missing: {len(missing)}")
    if missing:
        raise RuntimeError(f"Unapplied LoRA keys: {sorted(missing)[:10]}")

    new_index = {
        "metadata": {"total_size": total_size},
        "weight_map": new_weight_map,
    }
    (args.out_dir / "model.safetensors.index.json").write_text(
        json.dumps(new_index, indent=2) + "\n", encoding="utf-8"
    )
    print(f"MERGE_COMPLETE: {args.out_dir} ({total_size / 1e9:.2f} GB across {shard_idx} shards)")


if __name__ == "__main__":
    main()
