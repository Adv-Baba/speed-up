#!/usr/bin/env python3
"""ONE-TIME Model Converter: HuggingFace MLX Safetensors OR GGUF MoE -> Custom 2+1-bit or 4+1-bit SSD Packfile.

Run this ONCE per model before chatting or serving via API! Once converted, `scripts/chat.py`,
`scripts/serve.py`, and `NPlus1Engine` load in ~0.4s and stream only the required experts from SSD.

Examples:
  # 1. HuggingFace MLX Safetensors -> Custom 2+1-bit (2.0 bpw) or 4+1-bit (3.0 bpw):
  python3 scripts/convert.py \
      --repo mlx-community/Qwen3-Next-80B-A3B-Instruct-4bit \
      --out-dir ./models/qwen3-next-80b \
      --bits 4p1 --delete-shards

  # 2. Local GGUF file (or folder of split GGUF shards) -> Custom 4+1-bit (3.0 bpw):
  python3 scripts/convert.py \
      --gguf ./path/to/model-Q4_K_M.gguf \
      --out-dir ./models/deepseek-v4-4p1 \
      --bits 4p1

  # 3. Direct HuggingFace GGUF repo -> Custom 4+1-bit (3.0 bpw):
  python3 scripts/convert.py \
      --repo huihui-ai/Huihui-DeepSeek-V4-Flash-0731-abliterated-GGUF \
      --gguf-pattern Q4_K_M \
      --out-dir ./models/deepseek-v4-4p1 \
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

from nplus1_moe.gguf_reader import GGUFReader
from nplus1_moe.q2p1 import (
    HEADER_SIZE,
    LEVELS_8_32,
    LEVELS_16_32,
    MAGIC_2P1,
    Q2P1PacketLayout,
    quantize_2p1bit_sorted,
)
from nplus1_moe.q3p1 import (
    MAGIC_3P1,
    Q3P1PacketLayout,
    quantize_3p1_dynamic_lsb,
)
from nplus1_moe.q4p1 import (
    MAGIC_4P1,
    Q4P1PacketLayout,
    quantize_4p1bit_sorted,
)
from nplus1_moe.q16p1 import (
    MAGIC_16P1,
    Q16P1PacketLayout,
    quantize_16p1bit_sorted,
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


def _list_hf_gguf_files(repo: str, pattern: str | None) -> list[str]:
    url = f"https://huggingface.co/api/models/{repo}"
    req = urllib.request.Request(url, headers={"User-Agent": "curl/8.0"})
    with urllib.request.urlopen(req) as resp:
        info = json.loads(resp.read().decode("utf-8"))
    ggufs = sorted(s["rfilename"] for s in info.get("siblings", []) if s["rfilename"].endswith(".gguf"))
    if pattern:
        matched = [f for f in ggufs if pattern.lower() in f.lower()]
        if not matched:
            raise FileNotFoundError(
                f"No GGUF files matching '{pattern}' in {repo}. Available: {ggufs[:10]}"
            )
        return matched
    if not ggufs:
        raise FileNotFoundError(f"No .gguf files found in {repo}")
    # Prefer Q4_K_M if multiple quantizations exist and no pattern specified
    q4km = [f for f in ggufs if "q4_k_m" in f.lower()]
    return q4km if q4km else [ggufs[0]]


def _list_hf_safetensors(repo: str) -> list[str]:
    url = f"https://huggingface.co/api/models/{repo}"
    req = urllib.request.Request(url, headers={"User-Agent": "curl/8.0"})
    with urllib.request.urlopen(req) as resp:
        info = json.loads(resp.read().decode("utf-8"))
    return sorted(s["rfilename"] for s in info.get("siblings", []) if s["rfilename"].endswith(".safetensors"))


def _read_remote_safetensors_keys(repo: str, filename: str) -> list[str]:
    """Read only the JSON header of a remote .safetensors shard via HTTP Range (no full download!)."""
    url = f"https://huggingface.co/{repo}/resolve/main/{filename}"
    req1 = urllib.request.Request(url, headers={"User-Agent": "curl/8.0", "Range": "bytes=0-7"})
    with urllib.request.urlopen(req1) as r1:
        hdr_len = struct.unpack("<Q", r1.read(8))[0]
    req2 = urllib.request.Request(url, headers={"User-Agent": "curl/8.0", "Range": f"bytes=8-{8 + hdr_len - 1}"})
    with urllib.request.urlopen(req2) as r2:
        hdr = json.loads(r2.read(hdr_len).decode("utf-8"))
    return [k for k in hdr if k != "__metadata__"]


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


def _build_layout_and_header(bits: str, k_active: int, total_slots: int, d_model: int, d_ff: int, out_dir: Path, lsb_rank: int = 16):
    if bits == "16p1":
        layout = Q16P1PacketLayout.build(d_model, d_ff)
        pack_path = out_dir / "experts_16p1bit_k16.bin"
        header = bytearray(HEADER_SIZE)
        header[:28] = struct.pack("<8sIIIII", MAGIC_16P1, 1, total_slots, d_model, d_ff, layout.aligned_bytes)
    elif bits == "4p1":
        layout = Q4P1PacketLayout.build(d_model, d_ff)
        pack_path = out_dir / "experts_4p1bit_k16.bin"
        header = bytearray(HEADER_SIZE)
        header[:28] = struct.pack("<8sIIIII", MAGIC_4P1, 1, total_slots, d_model, d_ff, layout.aligned_bytes)
    elif bits == "3p1":
        layout = Q3P1PacketLayout.build(d_model, d_ff, k_active=k_active, rank=lsb_rank)
        pack_path = out_dir / f"experts_3p1bit_k{k_active}_r{lsb_rank}.bin"
        lut = (LEVELS_16_32 if k_active == 16 else LEVELS_8_32).astype(np.float16)
        header = bytearray(HEADER_SIZE)
        header[:36] = struct.pack(
            "<8sIIIIIII", MAGIC_3P1, 1, total_slots, d_model, d_ff, k_active, lsb_rank, layout.aligned_bytes
        )
        header[64 : 64 + 8] = lut.tobytes()
    else:
        layout = Q2P1PacketLayout.build(d_model, d_ff, k_active=k_active)
        pack_path = out_dir / f"experts_2p1bit_k{k_active}.bin"
        lut = (LEVELS_16_32 if k_active == 16 else LEVELS_8_32).astype(np.float16)
        header = bytearray(HEADER_SIZE)
        header[:32] = struct.pack(
            "<8sIIIIII", MAGIC_2P1, 1, total_slots, d_model, d_ff, k_active, layout.aligned_bytes
        )
        header[64 : 64 + 8] = lut.tobytes()
    return layout, pack_path, header


def _encode_packet(bits: str, k_active: int, layout, wg_np: np.ndarray, wu_np: np.ndarray, wd_np: np.ndarray, lsb_rank: int = 16) -> bytes:
    if bits == "16p1":
        gm, gv = quantize_16p1bit_sorted(wg_np, 16)
        um, uv = quantize_16p1bit_sorted(wu_np, 16)
        dm, dv = quantize_16p1bit_sorted(wd_np, 16)
        tmap = {
            "gate_mask": gm, "gate_val": gv,
            "up_mask": um,   "up_val": uv,
            "down_mask": dm, "down_val": dv,
        }
    elif bits == "4p1":
        gm, gv, gsc = quantize_4p1bit_sorted(wg_np, 16)
        um, uv, usc = quantize_4p1bit_sorted(wu_np, 16)
        dm, dv, dsc = quantize_4p1bit_sorted(wd_np, 16)
        tmap = {
            "gate_mask": gm, "gate_val": gv, "gate_scale": gsc,
            "up_mask": um,   "up_val": uv,   "up_scale": usc,
            "down_mask": dm, "down_val": dv, "down_scale": dsc,
        }
    elif bits == "3p1":
        gm, gv, gsc, gu, gv_r, _ = quantize_3p1_dynamic_lsb(wg_np, k_active=k_active, rank=lsb_rank)
        um, uv, usc, uu, uv_r, _ = quantize_3p1_dynamic_lsb(wu_np, k_active=k_active, rank=lsb_rank)
        dm, dv, dsc, du, dv_r, _ = quantize_3p1_dynamic_lsb(wd_np, k_active=k_active, rank=lsb_rank)
        tmap = {
            "gate_mask": gm, "gate_val": gv, "gate_scale": gsc, "gate_u": gu, "gate_v": gv_r,
            "up_mask": um,   "up_val": uv,   "up_scale": usc,   "up_u": uu,   "up_v": uv_r,
            "down_mask": dm, "down_val": dv, "down_scale": dsc, "down_u": du, "down_v": dv_r,
        }
    else:
        gm, gv, gsc, _ = quantize_2p1bit_sorted(wg_np, k_active)
        um, uv, usc, _ = quantize_2p1bit_sorted(wu_np, k_active)
        dm, dv, dsc, _ = quantize_2p1bit_sorted(wd_np, k_active)
        tmap = {
            "gate_mask": gm, "gate_val": gv, "gate_scale": gsc,
            "up_mask": um,   "up_val": uv,   "up_scale": usc,
            "down_mask": dm, "down_val": dv, "down_scale": dsc,
        }
    buf = bytearray(layout.aligned_bytes)
    for name, s, e, _sh, dt in layout.slices:
        buf[s:e] = np.ascontiguousarray(tmap[name], dtype=dt).tobytes()
    return bytes(buf)


def convert_from_gguf(args, out_dir: Path) -> None:
    """Stream MoE experts directly from local or HuggingFace GGUF file(s) -> 2+1-bit or 4+1-bit SSD packfile."""
    downloaded_paths: list[Path] = []
    if args.gguf:
        src = Path(args.gguf)
        if src.is_dir():
            gguf_paths = sorted(src.glob("*.gguf"))
        elif src.is_file():
            gguf_paths = [src]
        else:
            gguf_paths = sorted(Path().glob(args.gguf))
        if not gguf_paths:
            raise FileNotFoundError(f"No .gguf files found at {args.gguf}")
    else:
        remote_files = _list_hf_gguf_files(args.repo, args.gguf_pattern)
        print(f"Downloading {len(remote_files)} GGUF file(s) from {args.repo}: {remote_files}")
        gguf_paths = []
        for rf in remote_files:
            sp = Path(hf_hub_download(args.repo, rf))
            gguf_paths.append(sp)
            downloaded_paths.append(sp)

    t_all = time.perf_counter()
    with GGUFReader(gguf_paths) as reader:
        moe_info = reader.detect_moe_layout()
        layers: list[int] = moe_info["layers"]
        if args.max_layers > 0:
            layers = layers[: args.max_layers]
        num_layers = len(layers)
        num_experts = moe_info["num_experts"]
        d_model = moe_info["d_model"]
        d_ff = moe_info["d_ff"]
        kind = moe_info["kind"]
        total_slots = num_layers * num_experts

        layout, pack_path, header = _build_layout_and_header(
            args.bits, args.k_active, total_slots, d_model, d_ff, out_dir, lsb_rank=args.lsb_rank
        )

        expected_size = HEADER_SIZE + total_slots * layout.aligned_bytes
        if pack_path.exists() and pack_path.stat().st_size == expected_size:
            print(f"[RESUME] Existing complete packfile found: {pack_path} ({expected_size / 1e9:.2f} GB) — skipping expert encoding!")
        else:
            print(
                f"[ONE-TIME GGUF CONVERSION] arch={moe_info['arch']} ({kind}) -> {pack_path.name} ({args.bits}, {args.k_active}:32)\n"
                f"  {num_layers} MoE layers x {num_experts} experts ({total_slots:,} total) | "
                f"d_model={d_model}, d_ff={d_ff} | {layout.aligned_bytes / 1e3:.1f} KB/expert | "
                f"SSD Packfile ~{expected_size / 1e9:.2f} GB"
            )

            fd = os.open(str(pack_path), os.O_CREAT | os.O_RDWR | os.O_TRUNC, 0o644)
            os.pwrite(fd, header, 0)

            def _encode_gguf_expert(item):
                layer_idx, eid = item
                if kind == "stacked":
                    wg = reader.read_expert_slice(f"blk.{layer_idx}.ffn_gate_exps.weight", eid)
                    wu = reader.read_expert_slice(f"blk.{layer_idx}.ffn_up_exps.weight", eid)
                    wd = reader.read_expert_slice(f"blk.{layer_idx}.ffn_down_exps.weight", eid)
                else:
                    wg = reader.read_tensor(f"blk.{layer_idx}.ffn_gate.{eid}.weight")
                    wu = reader.read_tensor(f"blk.{layer_idx}.ffn_up.{eid}.weight")
                    wd = reader.read_tensor(f"blk.{layer_idx}.ffn_down.{eid}.weight")
                pkt = _encode_packet(args.bits, args.k_active, layout, wg, wu, wd, lsb_rank=args.lsb_rank)
                return eid, pkt

            pool = ThreadPoolExecutor(max_workers=args.workers)
            for slot_l, layer_idx in enumerate(layers):
                t_l = time.perf_counter()
                tasks = [(layer_idx, eid) for eid in range(num_experts)]
                for eid, pkt in pool.map(_encode_gguf_expert, tasks):
                    os.pwrite(fd, pkt, HEADER_SIZE + (slot_l * num_experts + eid) * layout.aligned_bytes)
                print(
                    f"  [MoE Layer {slot_l + 1:2d}/{num_layers} (blk.{layer_idx})] "
                    f"encoded {num_experts} experts in {time.perf_counter() - t_l:.1f}s"
                )

            pool.shutdown(wait=True)
            os.fsync(fd)
            os.close(fd)

        # Save GGUF metadata summary alongside the packfile
        meta_out = {
            "source_format": "gguf",
            "architecture": moe_info["arch"],
            "moe_layout": kind,
            "moe_layers": layers,
            "num_experts": num_experts,
            "d_model": d_model,
            "d_ff": d_ff,
            "bits": args.bits,
            "k_active": args.k_active,
            "packfile": pack_path.name,
        }
        (out_dir / "gguf_metadata.json").write_text(json.dumps(meta_out, indent=2))

        # Optionally export non-expert dense weights to safetensors
        if not args.skip_dense:
            dense_path = out_dir / "dense_weights_gguf.safetensors"
            dense_tensors: dict[str, mx.array] = {}
            for name in reader.tensors:
                if "_exps." in name or ".ffn_gate." in name or ".ffn_up." in name or ".ffn_down." in name:
                    continue
                arr = reader.read_tensor(name).astype(np.float16)
                dense_tensors[name] = mx.array(arr)
            if dense_tensors:
                mx.save_safetensors(str(dense_path), dense_tensors)
                print(f"  Dense weights exported: {dense_path} ({dense_path.stat().st_size / 1e9:.2f} GB)")

    if args.delete_shards and downloaded_paths:
        for sp in downloaded_paths:
            try:
                sp.resolve().unlink(missing_ok=True)
            except OSError:
                pass

    print(
        f"\nOne-time GGUF conversion complete in {time.perf_counter() - t_all:.1f}s!\n"
        f"  SSD Packfile: {pack_path} ({pack_path.stat().st_size / 1e9:.2f} GB)\n"
        f"  Metadata:     {out_dir / 'gguf_metadata.json'}"
    )


def convert_from_safetensors(args, out_dir: Path) -> None:
    """Stream HuggingFace MLX Safetensors MoE shards -> 2+1-bit or 4+1-bit SSD packfile."""
    assert _fetch_file(args.repo, "config.json", out_dir / "config.json"), "Failed to fetch config.json"
    assert _fetch_file(args.repo, "model.safetensors.index.json", out_dir / "model.safetensors.index.json"), "Failed to fetch index"
    for fname in (
        "tokenizer.json",
        "tokenizer_config.json",
        "vocab.json",
        "merges.txt",
        "special_tokens_map.json",
        "added_tokens.json",
        "chat_template.jinja",
        "preprocessor_config.json",
        "video_preprocessor_config.json",
    ):
        if not _fetch_file(args.repo, fname, out_dir / fname):
            _fetch_file(args.repo, f"tokenizer-compat/{fname}", out_dir / fname)

    cfg = json.loads((out_dir / "config.json").read_text())
    tc = cfg.get("text_config", cfg)
    wm: dict[str, str] = json.loads((out_dir / "model.safetensors.index.json").read_text())["weight_map"]

    # Guard against stale upstream model.safetensors.index.json (e.g. Qwen3-VL-30B-A3B-4bit)
    actual_shards = set(_list_hf_safetensors(args.repo))
    if actual_shards and not set(wm.values()).issubset(actual_shards):
        print(f"[Index Repair] Stale index detected in {args.repo}; rebuilding weight_map from {len(actual_shards)} actual shards...")
        rebuilt_wm: dict[str, str] = {}
        for sh in sorted(actual_shards):
            for k in _read_remote_safetensors_keys(args.repo, sh):
                rebuilt_wm[k] = sh
        wm = rebuilt_wm
        (out_dir / "model.safetensors.index.json").write_text(json.dumps({"weight_map": wm}, indent=2))

    q_cfg = cfg.get("quantization", tc.get("quantization", {"bits": 4, "group_size": 64}))
    src_bits, group_size = q_cfg["bits"], q_cfg["group_size"]

    num_layers = tc["num_hidden_layers"]
    if args.max_layers > 0:
        num_layers = min(num_layers, args.max_layers)
    num_experts = tc.get("num_experts", tc.get("n_routed_experts"))
    d_model = tc["hidden_size"]
    d_ff = tc["moe_intermediate_size"]

    sample_key = next(
        k for k in wm
        if ".layers.0." in k and not k.startswith(("mtp.", "model.mtp."))
    )
    layer_root = sample_key.split(".layers.0.")[0] + ".layers."
    total_slots = num_layers * num_experts

    layout, pack_path, header = _build_layout_and_header(
        args.bits, args.k_active, total_slots, d_model, d_ff, out_dir, lsb_rank=args.lsb_rank
    )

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
        return eid, _encode_packet(args.bits, args.k_active, layout, wg_np, wu_np, wd_np, lsb_rank=args.lsb_rank)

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
        exp = f"{lp}mlp.experts"
        if f"{sw}.gate_proj.weight" in layer_tensors:
            wg_all = _dequant(layer_tensors, f"{sw}.gate_proj", src_bits, group_size).astype(mx.float32)
            wu_all = _dequant(layer_tensors, f"{sw}.up_proj", src_bits, group_size).astype(mx.float32)
            wd_all = _dequant(layer_tensors, f"{sw}.down_proj", src_bits, group_size).astype(mx.float32)
            mx.eval(wg_all, wu_all, wd_all)
            wg_np, wu_np, wd_np = np.asarray(wg_all), np.asarray(wu_all), np.asarray(wd_all)
        elif f"{exp}.gate_up_proj" in layer_tensors:
            wgu = layer_tensors[f"{exp}.gate_up_proj"].astype(mx.float32)
            wd_all = layer_tensors[f"{exp}.down_proj"].astype(mx.float32)
            mid = wgu.shape[-2] // 2
            wg_all, wu_all = wgu[:, :mid, :], wgu[:, mid:, :]
            mx.eval(wg_all, wu_all, wd_all)
            wg_np, wu_np, wd_np = np.asarray(wg_all), np.asarray(wu_all), np.asarray(wd_all)
        elif f"{exp}.0.gate_proj.weight" in layer_tensors:
            wg_list, wu_list, wd_list = [], [], []
            for eid in range(num_experts):
                ep = f"{exp}.{eid}"
                wg_list.append(_dequant(layer_tensors, f"{ep}.gate_proj", src_bits, group_size).astype(mx.float32))
                wu_list.append(_dequant(layer_tensors, f"{ep}.up_proj", src_bits, group_size).astype(mx.float32))
                wd_list.append(_dequant(layer_tensors, f"{ep}.down_proj", src_bits, group_size).astype(mx.float32))
            wg_all, wu_all, wd_all = mx.stack(wg_list), mx.stack(wu_list), mx.stack(wd_list)
            mx.eval(wg_all, wu_all, wd_all)
            wg_np, wu_np, wd_np = np.asarray(wg_all), np.asarray(wu_all), np.asarray(wd_all)
        else:
            raise KeyError(
                f"Unrecognized MoE expert tensor layout in layer {l}. Keys: {sorted(layer_tensors.keys())[:8]}"
            )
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
            if not k.startswith(layer_root) and not k.startswith(("mtp.", "model.mtp.")):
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


def main():
    parser = argparse.ArgumentParser(
        description="ONE-TIME converter: HF MLX Safetensors OR GGUF MoE -> Custom 2+1-bit or 4+1-bit SSD packfile"
    )
    parser.add_argument("--repo", default="mlx-community/Qwen3-Next-80B-A3B-Instruct-4bit", help="HuggingFace repo ID (safetensors or GGUF)")
    parser.add_argument("--gguf", default=None, help="Local .gguf file, directory of shards, or glob pattern")
    parser.add_argument("--gguf-pattern", default=None, help="Substring to select GGUF file(s) from a HF GGUF repo (e.g. Q4_K_M)")
    parser.add_argument("--out-dir", default="./models/qwen3-next-80b")
    parser.add_argument("--bits", default="2p1", choices=["2p1", "3p1", "4p1", "16p1"], help="2p1 (2.0 bpw), 3p1 (dynamic-LSB ~2.2 bpw), 4p1 (3.0 bpw), or 16p1 (9.0 bpw lossless FP16)")
    parser.add_argument("--lsb-rank", type=int, default=16, help="Context-driven dynamic LSB rank for --bits 3p1")
    parser.add_argument("--k-active", type=int, default=16, choices=[8, 16], help="Active True weights per 32 (16 = 50% skip)")
    parser.add_argument("--max-layers", type=int, default=0, help="0 = all layers")
    parser.add_argument("--delete-shards", action="store_true", help="Delete downloaded HF shards right after encoding")
    parser.add_argument("--skip-dense", action="store_true", help="(GGUF mode) Only write the 2+1/4+1/16+1 expert packfile")
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()

    if args.bits in ("4p1", "16p1") and args.k_active != 16:
        raise ValueError(f"{args.bits} currently supports --k-active 16 (50% skip).")

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    is_gguf = bool(args.gguf or args.gguf_pattern or args.repo.lower().endswith("-gguf"))
    if is_gguf:
        convert_from_gguf(args, out_dir)
    else:
        convert_from_safetensors(args, out_dir)


if __name__ == "__main__":
    main()
