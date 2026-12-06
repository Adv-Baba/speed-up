#!/usr/bin/env python3
"""Prepare a GGUF-converted DeepSeek-V4-Flash directory for 14 GB Unified Memory inference.

1. Streams `dense_weights_gguf.safetensors` (~14 GB FP16) key-by-key and 4-bit quantizes
   large 2D projections/embeddings -> `dense_weights.safetensors` (~3.6 GB!).
2. Keeps sensitive tensors (norms, HyperConnections, sinks, router biases, APE) in FP32/FP16
   and `ffn_gate_tid2eid` in INT32.
3. Fetches `tokenizer.json`, `tokenizer_config.json`, `chat_template.jinja`, and `config.json`
   from HuggingFace if not already present.
"""

from __future__ import annotations

import argparse
import json
import struct
import time
import urllib.request
from pathlib import Path

import mlx.core as mx
import numpy as np

# Keys that must NEVER be quantized (norms, hyper-connections, sinks, router, APE, tid2eid)
_KEEP_FP32_SUBSTRINGS = (
    "norm",
    "hc_",
    "sinks",
    "exp_probs_b",
    "ffn_gate_inp",
    "indexer.proj",
    "_ape",
)


def _fetch_hf(repos: list[str], filename: str, dest: Path) -> bool:
    if dest.exists():
        return True
    for repo in repos:
        try:
            url = f"https://huggingface.co/{repo}/resolve/main/{filename}"
            req = urllib.request.Request(url, headers={"User-Agent": "curl/8.0"})
            with urllib.request.urlopen(req, timeout=20) as resp:
                dest.write_bytes(resp.read())
            print(f"  Fetched {filename} from {repo}")
            return True
        except Exception:
            continue
    return False


def _should_quantize(name: str, shape: tuple[int, ...]) -> bool:
    if len(shape) != 2:
        return False
    if "tid2eid" in name:
        return False
    if any(s in name for s in _KEEP_FP32_SUBSTRINGS):
        return False
    return shape[-1] % 64 == 0 and shape[0] * shape[1] >= 65536


def main():
    parser = argparse.ArgumentParser(description="Quantize DeepSeek-V4 GGUF dense weights to 4-bit (~3.6 GB)")
    parser.add_argument("--model-dir", required=True, help="Directory containing dense_weights_gguf.safetensors")
    parser.add_argument("--bits", type=int, default=4, choices=[4, 8])
    parser.add_argument("--group-size", type=int, default=64)
    parser.add_argument("--delete-fp16-dense", action="store_true", help="Delete 14 GB dense_weights_gguf.safetensors after saving")
    args = parser.parse_args()

    model_dir = Path(args.model_dir)
    src_path = model_dir / "dense_weights_gguf.safetensors"
    dst_path = model_dir / "dense_weights.safetensors"

    # 1. Fetch tokenizer & config from HuggingFace
    hf_repos = [
        "huihui-ai/Huihui-DeepSeek-V4-Flash-0731-abliterated",
        "deepseek-ai/DeepSeek-V4-Flash-0731",
        "deepseek-ai/DeepSeek-V3.2",
        "deepseek-ai/DeepSeek-V3",
    ]
    for fname in ("config.json", "tokenizer.json", "tokenizer_config.json", "chat_template.jinja"):
        _fetch_hf(hf_repos, fname, model_dir / fname)

    if not src_path.exists():
        if dst_path.exists():
            print(f"{dst_path} already exists ({dst_path.stat().st_size / 1e9:.2f} GB) — nothing to quantize.")
            return
        raise FileNotFoundError(f"Missing {src_path}")

    t0 = time.perf_counter()
    print(f"Streaming & {args.bits}-bit quantizing {src_path.name} ({src_path.stat().st_size / 1e9:.2f} GB)...")
    out_tensors: dict[str, mx.array] = {}
    q_count = 0

    with open(src_path, "rb") as f:
        hdr_len = struct.unpack("<Q", f.read(8))[0]
        hdr = json.loads(f.read(hdr_len))
        data_start = 8 + hdr_len

        keys = [k for k in hdr if k != "__metadata__"]
        for idx, k in enumerate(keys):
            meta = hdr[k]
            shape = tuple(meta["shape"])
            off0, off1 = meta["data_offsets"]
            f.seek(data_start + off0)
            raw = f.read(off1 - off0)

            dtype_str = meta["dtype"]
            np_dt = {"F16": np.float16, "F32": np.float32, "I32": np.int32}.get(dtype_str, np.float16)
            arr_np = np.frombuffer(raw, dtype=np_dt).reshape(shape)

            if "tid2eid" in k:
                # tid2eid was exported as float16/float32; restore exact int32 expert indices
                out_tensors[k] = mx.array(np.rint(arr_np).astype(np.int32))
            elif _should_quantize(k, shape):
                w = mx.array(arr_np.astype(np.float16))
                wq, sc, bi = mx.quantize(w, group_size=args.group_size, bits=args.bits)
                mx.eval(wq, sc, bi)
                prefix = k[:-7] if k.endswith(".weight") else k
                out_tensors[f"{prefix}.weight"] = wq
                out_tensors[f"{prefix}.scales"] = sc
                out_tensors[f"{prefix}.biases"] = bi
                q_count += 1
            elif any(s in k for s in _KEEP_FP32_SUBSTRINGS):
                out_tensors[k] = mx.array(arr_np.astype(np.float32))
            else:
                out_tensors[k] = mx.array(arr_np.astype(np.float16))

            if (idx + 1) % 200 == 0 or (idx + 1) == len(keys):
                mx.clear_cache()
                print(f"  processed {idx + 1}/{len(keys)} tensors ({q_count} quantized)...")

    mx.save_safetensors(str(dst_path), out_tensors)
    dt = time.perf_counter() - t0
    print(
        f"Done in {dt:.1f}s! Saved {dst_path} ({dst_path.stat().st_size / 1e9:.2f} GB, "
        f"{q_count} tensors quantized to {args.bits}-bit)"
    )

    if args.delete_fp16_dense:
        src_path.unlink(missing_ok=True)
        print(f"Deleted 14 GB FP16 file: {src_path}")


if __name__ == "__main__":
    main()
