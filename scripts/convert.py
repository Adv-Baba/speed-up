#!/usr/bin/env python3
"""ONE-TIME Model Converter: HuggingFace MLX MoE Checkpoint -> Custom 2+1-bit or 4+1-bit SSD Packfile.

Run this ONCE per model before chatting! Once converted, `scripts/chat.py` loads in ~0.4s
and streams only the required experts on demand from SSD into Unified Memory.

Examples:
  # Convert Qwen3-Next-80B-A3B to Custom 2+1-bit (19.5 GB SSD, 2.0 bpw):
  python3 scripts/convert.py \
      --repo mlx-community/Qwen3-Next-80B-A3B-Instruct-4bit \
      --out-dir ./models/qwen3-next-80b \
      --bits 2p1 --delete-shards

  # Convert Qwen3-Next-80B-A3B to Custom 4+1-bit (29.3 GB SSD, 3.0 bpw):
  python3 scripts/convert.py \
      --repo mlx-community/Qwen3-Next-80B-A3B-Instruct-4bit \
      --out-dir ./models/qwen3-next-80b \
      --bits 4p1 --delete-shards
"""

from __future__ import annotations

import argparse
import json
import os
import struct
import sys
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import mlx.core as mx
import numpy as np
from huggingface_hub import hf_hub_download

from nplus1_moe.q2p1 import (
    HEADER_SIZE,
    LEVELS_8_32,
    LEVELS_16_32,
    MAGIC_2P1,
    Q2P1PacketLayout,
    quantize_2p1bit_sorted,
)
from nplus1_moe.q4p1 import (
    MAGIC_4P1,
    Q4P1PacketLayout,
    quantize_4p1bit_sorted,
)


def _fetch_file(repo: str, filename: str, dest: Path) -> bool:
    if dest.exists():
        return True
    try:
        url = f"https://huggingface.co/{repo}/resolve/main/{filename}"
        req = urllib.request.Request(url, headers={"User-Agent": "curl/8.0"})
        with urllib.request.urlopen(req) as resp:
            dest.write_bytes(resp.read())
        return True
    except Exception:
        return False


def _dequant(tensors: dict[str, mx.array], prefix: str, bits: int, group_size: int) -> mx.array:
    w = tensors[f"{prefix}.weight"]
    if f"{prefix}.scales" in tensors:
        w = mx.dequantize(
            w,
            tensors[f"{prefix}.scales"],
            tensors.get(f"{prefix}.biases"),
            group_size=group_size,
            bits=bits,
        )
    return w


def main():
    parser = argparse.ArgumentParser(
        description="ONE-TIME converter: HF MLX MoE model -> Custom 2+1-bit or 4+1-bit SSD packfile"
    )
    parser.add_argument("--repo", default="mlx-community/Qwen3-Next-80B-A3B-Instruct-4bit")
    parser.add_argument("--out-dir", default="./models/qwen3-next-80b")
    parser.add_argument("--bits", default="2p1", choices=["2p1", "4p1"], help="2p1 (2.0 bpw) or 4p1 (3.0 bpw)")
    parser.add_argument("--k-active", type=int, default=16, choices=[8, 16], help="Active True weights per 32 (16 = 50% skip)")
    parser.add_argument("--max-layers", type=int, default=0, help="0 = all layers")
    parser.add_argument("--delete-shards", action="store_true", help="Delete each HF shard right after encoding")
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()

    if args.bits == "4p1" and args.k_active != 16:
        raise ValueError("4+1-bit currently supports --k-active 16 (50% skip, 3.0 bpw).")

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    assert _fetch_file(args.repo, "config.json", out_dir / "config.json"), "Failed to fetch config.json"
    assert _fetch_file(args.repo, "model.safetensors.index.json", out_dir / "model.safetensors.index.json"), "Failed to fetch index"
    for fname in ("tokenizer.json", "tokenizer_config.json", "chat_template.jinja"):
        _fetch_file(args.repo, fname, out_dir / fname)

    cfg = json.loads((out_dir / "config.json").read_text())
    tc = cfg.get("text_config", cfg)
    wm: dict[str, str] = json.loads((out_dir / "model.safetensors.index.json").read_text())["weight_map"]

    q_cfg = cfg.get("quantization", tc.get("quantization", {"bits": 4, "group_size": 64}))
    src_bits, group_size = q_cfg["bits"], q_cfg["group_size"]

    num_layers = tc["num_hidden_layers"]
    if args.max_layers > 0:
        num_layers = min(num_layers, args.max_layers)
    num_experts = tc["num_experts"]
    d_model = tc["hidden_size"]
    d_ff = tc["moe_intermediate_size"]

    sample_key = next(k for k in wm if ".layers.0." in k)
    layer_root = sample_key.split(".layers.0.")[0] + ".layers."
    total_slots = num_layers * num_experts

    if args.bits == "4p1":
        layout = Q4P1PacketLayout.build(d_model, d_ff)
        pack_path = out_dir / "experts_4p1bit_k16.bin"
        header = bytearray(HEADER_SIZE)
        header[:28] = struct.pack("<8sIIIII", MAGIC_4P1, 1, total_slots, d_model, d_ff, layout.aligned_bytes)
    else:
        layout = Q2P1PacketLayout.build(d_model, d_ff, k_active=args.k_active)
        pack_path = out_dir / f"experts_2p1bit_k{args.k_active}.bin"
        lut = (LEVELS_16_32 if args.k_active == 16 else LEVELS_8_32).astype(np.float16)
        header = bytearray(HEADER_SIZE)
        header[:32] = struct.pack("<8sIIIIII", MAGIC_2P1, 1, total_slots, d_model, d_ff, args.k_active, layout.aligned_bytes)
        header[64 : 64 + 8] = lut.tobytes()

    print(
        f"[ONE-TIME CONVERSION] {args.repo} -> {pack_path.name} ({args.bits}, {args.k_active}:32)\n"
        f"  {num_layers} layers x {num_experts} experts ({total_slots:,} total) | "
        f"{layout.aligned_bytes / 1e3:.1f} KB/expert | SSD Packfile ~{(HEADER_SIZE + total_slots * layout.aligned_bytes) / 1e9:.2f} GB"
    )

    fd = os.open(str(pack_path), os.O_CREAT | os.O_RDWR | os.O_TRUNC, 0o644)
    os.pwrite(fd, header, 0)

    layer_shards = [{sh for k, sh in wm.items() if k.startswith(f"{layer_root}{l}.")} for l in range(num_layers)]
    extra_shards = {sh for k, sh in wm.items() if not k.startswith(layer_root)}
    shard_cache: dict[str, tuple[Path, dict[str, mx.array]]] = {}
    dense_weights: dict[str, mx.array] = {}
    t_all = time.perf_counter()

    def _get_shard(sh_name: str) -> dict[str, mx.array]:
        if sh_name not in shard_cache:
            sp = Path(hf_hub_download(args.repo, sh_name))
            shard_cache[sh_name] = (sp, mx.load(str(sp)))
        return shard_cache[sh_name][1]

    def _encode_one(item):
        eid, wg_np, wu_np, wd_np = item
        if args.bits == "4p1":
            gm, gv, gsc = quantize_4p1bit_sorted(wg_np, 16)
            um, uv, usc = quantize_4p1bit_sorted(wu_np, 16)
            dm, dv, dsc = quantize_4p1bit_sorted(wd_np, 16)
        else:
            gm, gv, gsc, _ = quantize_2p1bit_sorted(wg_np, args.k_active)
            um, uv, usc, _ = quantize_2p1bit_sorted(wu_np, args.k_active)
            dm, dv, dsc, _ = quantize_2p1bit_sorted(wd_np, args.k_active)
        buf = bytearray(layout.aligned_bytes)
        tmap = {
            "gate_mask": gm, "gate_val": gv, "gate_scale": gsc,
            "up_mask": um,   "up_val": uv,   "up_scale": usc,
            "down_mask": dm, "down_val": dv, "down_scale": dsc,
        }
        for name, s, e, _sh, dt in layout.slices:
            buf[s:e] = np.ascontiguousarray(tmap[name], dtype=dt).tobytes()
        return eid, bytes(buf)

    pool = ThreadPoolExecutor(max_workers=args.workers)
    for l in range(num_layers):
        t_l = time.perf_counter()
        lp = f"{layer_root}{l}."
        layer_tensors: dict[str, mx.array] = {}
        for sh in sorted(layer_shards[l]):
            for k, v in _get_shard(sh).items():
                if k.startswith(lp):
                    if ".switch_mlp." in k or ".experts." in k:
                        layer_tensors[k] = v
                    else:
                        dense_weights[k] = v

        sw = f"{lp}mlp.switch_mlp"
        wg_all = _dequant(layer_tensors, f"{sw}.gate_proj", src_bits, group_size).astype(mx.float32)
        wu_all = _dequant(layer_tensors, f"{sw}.up_proj", src_bits, group_size).astype(mx.float32)
        wd_all = _dequant(layer_tensors, f"{sw}.down_proj", src_bits, group_size).astype(mx.float32)
        mx.eval(wg_all, wu_all, wd_all)

        wg_np, wu_np, wd_np = np.asarray(wg_all), np.asarray(wu_all), np.asarray(wd_all)
        tasks = [(eid, wg_np[eid], wu_np[eid], wd_np[eid]) for eid in range(num_experts)]
        for eid, pkt in pool.map(_encode_one, tasks):
            os.pwrite(fd, pkt, HEADER_SIZE + (l * num_experts + eid) * layout.aligned_bytes)

        print(f"  [Layer {l + 1:2d}/{num_layers}] encoded {num_experts} experts in {time.perf_counter() - t_l:.1f}s")

        future = (set().union(*layer_shards[l + 1 :]) if l + 1 < num_layers else set()) | extra_shards
        for sh in list(shard_cache.keys()):
            if sh not in future:
                sp, _ = shard_cache.pop(sh)
                if args.delete_shards:
                    try:
                        sp.resolve().unlink(missing_ok=True)
                    except OSError:
                        pass

    for sh in sorted(extra_shards):
        for k, v in _get_shard(sh).items():
            if not k.startswith(layer_root):
                dense_weights[k] = v
        sp, _ = shard_cache.pop(sh)
        if args.delete_shards:
            try:
                sp.resolve().unlink(missing_ok=True)
            except OSError:
                pass

    pool.shutdown(wait=True)
    os.fsync(fd)
    os.close(fd)

    dense_path = out_dir / "dense_weights.safetensors"
    if not dense_path.exists():
        mx.save_safetensors(str(dense_path), dense_weights)

    print(
        f"\nOne-time conversion complete in {time.perf_counter() - t_all:.1f}s!\n"
        f"  SSD Packfile:   {pack_path} ({pack_path.stat().st_size / 1e9:.2f} GB)\n"
        f"  RAM Dense Core: {dense_path} ({dense_path.stat().st_size / 1e9:.2f} GB)\n\n"
        f"Now chat anytime with:\n"
        f"  python3 scripts/chat.py --model-dir {out_dir} --bits {args.bits}"
    )


if __name__ == "__main__":
    main()
