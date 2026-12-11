#!/usr/bin/env python3
"""Convert a Tinker LoRA adapter for Qwen/Qwen4-35B-A3B into a llama.cpp GGUF LoRA file
compatible with Qwen4-35B-A3B-UD-Q4_K_XL (arch: qwen4exp).

Handles:
  - Standard full-attention projections (q/k/v/o_proj)
  - Linear-attention Gated DeltaNet V-head reordering (num_k=16, num_v_per_k=2, head_dim=128)
  - Exact fusion of linear_attn in_proj_{q,k,v,z} into blk.L.attn_qkv_gate.weight (block-diagonal B,
    scaled by 4.0 to compensate for effective rank 128 vs alpha 32)
  - Shared experts (ffn_{gate,up,down}_shexp)
  - 3D routed MoE experts (ffn_{gate,up,down}_exps, expanded to 256 experts)
  - Output head (unembed_tokens -> output.weight)
"""
from __future__ import annotations

import argparse
import json
import pathlib
import sys

import numpy as np
import torch
from safetensors import safe_open

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tools" / "llama_convert" / "gguf-py"))
import gguf  # noqa: E402

NUM_K_HEADS = 16
NUM_V_PER_K = 2
HEAD_DIM = 128
NUM_EXPERTS = 256


def v_head_perm() -> torch.Tensor:
    n = NUM_K_HEADS * NUM_V_PER_K * HEAD_DIM  # 4096
    return torch.arange(n).reshape(NUM_K_HEADS, NUM_V_PER_K, HEAD_DIM).permute(1, 0, 2).contiguous().reshape(n)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--adapter-dir", type=pathlib.Path, default=ROOT / "weights" / "qwen4_curr_sft_rl4_raw")
    ap.add_argument("--outfile", type=pathlib.Path, default=ROOT / "weights" / "qwen4-35b-a3b-rust-lora.gguf")
    ap.add_argument("--dtype", choices=("f16", "f32"), default="f16")
    args = ap.parse_args()

    cfg = json.loads((args.adapter_dir / "adapter_config.json").read_text(encoding="utf-8"))
    alpha = float(cfg["lora_alpha"])
    rank = int(cfg["r"])
    print(f"Adapter r={rank}, alpha={alpha}")

    np_dtype = np.float16 if args.dtype == "f16" else np.float32
    perm = v_head_perm()

    pairs: dict[str, tuple[torch.Tensor, torch.Tensor]] = {}
    with safe_open(str(args.adapter_dir / "adapter_model.safetensors"), framework="pt", device="cpu") as sf:
        for k in sf.keys():
            if not k.endswith(".lora_A.weight"):
                continue
            prefix = k[: -len(".lora_A.weight")]
            pairs[prefix] = (
                sf.get_tensor(prefix + ".lora_A.weight").float(),
                sf.get_tensor(prefix + ".lora_B.weight").float(),
            )
    print(f"Loaded {len(pairs)} LoRA pairs.")

    writer = gguf.GGUFWriter(str(args.outfile), arch="qwen4exp")
    writer.add_type(gguf.GGUFType.ADAPTER)
    writer.add_string(gguf.Keys.Adapter.TYPE, "lora")
    writer.add_float32(gguf.Keys.Adapter.LORA_ALPHA, alpha)

    def add_pair(gguf_base: str, a: torch.Tensor, b: torch.Tensor) -> None:
        # GGUF expects A shape [r, in] (or [E, r, in]) and B shape [out, r] (or [E, out, r])
        writer.add_tensor(f"{gguf_base}.lora_a", a.contiguous().numpy().astype(np_dtype))
        writer.add_tensor(f"{gguf_base}.lora_b", b.contiguous().numpy().astype(np_dtype))

    used: set[str] = set()

    # 1. Output head
    unembed = "base_model.model.model.unembed_tokens"
    if unembed in pairs:
        a, b = pairs[unembed]
        add_pair("output.weight", a, b)
        used.add(unembed)

    # 2. Per-layer tensors (0..39)
    for L in range(40):
        lp = f"base_model.model.model.layers.{L}"

        # Full attention
        for hf_sub, gguf_sub in (
            ("self_attn.q_proj", "attn_q.weight"),
            ("self_attn.k_proj", "attn_k.weight"),
            ("self_attn.v_proj", "attn_v.weight"),
            ("self_attn.o_proj", "attn_output.weight"),
        ):
            k = f"{lp}.{hf_sub}"
            if k in pairs:
                add_pair(f"blk.{L}.{gguf_sub}", *pairs[k])
                used.add(k)

        # Linear attention: fuse in_proj_{q,k,v,z} -> attn_qkv_gate.weight
        kq, kk, kv, kz = (
            f"{lp}.linear_attn.in_proj_q",
            f"{lp}.linear_attn.in_proj_k",
            f"{lp}.linear_attn.in_proj_v",
            f"{lp}.linear_attn.in_proj_z",
        )
        if kq in pairs:
            aq, bq = pairs[kq]
            ak, bk = pairs[kk]
            av, bv = pairs[kv]
            az, bz = pairs[kz]
            bv = bv[perm]
            bz = bz[perm]

            # Exact block-diagonal fusion: r_eff = 4 * r; scale B by 4.0 so (alpha / (4*r)) * (4*B) = (alpha / r) * B
            a_fused = torch.cat([aq, ak, av, az], dim=0)  # (4r, 2048)
            out_total = bq.shape[0] + bk.shape[0] + bv.shape[0] + bz.shape[0]
            b_fused = torch.zeros((out_total, 4 * rank), dtype=torch.float32)
            o = 0
            for idx_p, bp in enumerate((bq, bk, bv, bz)):
                h = bp.shape[0]
                b_fused[o : o + h, idx_p * rank : (idx_p + 1) * rank] = bp * 4.0
                o += h
            add_pair(f"blk.{L}.attn_qkv_gate.weight", a_fused, b_fused)
            used.update((kq, kk, kv, kz))

        kout = f"{lp}.linear_attn.out_proj"
        if kout in pairs:
            ao, bo = pairs[kout]
            ao = ao[:, perm]
            add_pair(f"blk.{L}.ssm_out.weight", ao, bo)
            used.add(kout)

        # Shared experts
        for hf_sub, gguf_sub in (
            ("mlp.shared_expert.gate_proj", "ffn_gate_shexp.weight"),
            ("mlp.shared_expert.up_proj", "ffn_up_shexp.weight"),
            ("mlp.shared_expert.down_proj", "ffn_down_shexp.weight"),
        ):
            k = f"{lp}.{hf_sub}"
            if k in pairs:
                add_pair(f"blk.{L}.{gguf_sub}", *pairs[k])
                used.add(k)

        # Routed 256 MoE experts
        for hf_sub, gguf_sub in (
            ("mlp.experts.w1", "ffn_gate_exps.weight"),
            ("mlp.experts.w3", "ffn_up_exps.weight"),
            ("mlp.experts.w2", "ffn_down_exps.weight"),
        ):
            k = f"{lp}.{hf_sub}"
            if k in pairs:
                ae, be = pairs[k]
                if ae.shape[0] == 1:
                    ae = ae.expand(NUM_EXPERTS, -1, -1).contiguous()
                if be.shape[0] == 1:
                    be = be.expand(NUM_EXPERTS, -1, -1).contiguous()
                add_pair(f"blk.{L}.{gguf_sub}", ae, be)
                used.add(k)

    missing = set(pairs.keys()) - used
    print(f"Mapped {len(used)}/{len(pairs)} LoRA pairs. Unmapped: {len(missing)}")
    if missing:
        raise RuntimeError(f"Unmapped keys: {sorted(missing)[:10]}")

    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()
    size_gb = args.outfile.stat().st_size / 1e9
    print(f"GGUF_LORA_DONE: {args.outfile} ({size_gb:.2f} GB)")


if __name__ == "__main__":
    main()
