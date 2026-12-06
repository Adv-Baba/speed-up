#!/usr/bin/env python3
"""Vision-Language (Text + Image -> Text) CLI for nplus1-moe (2+1, 3+1 Dynamic-LSB, 4+1).

Prerequisites:
  1. pip install -U mlx-vlm
  2. One-time conversion:
     python3 scripts/convert.py \
       --repo mlx-community/Qwen3-VL-30B-A3B-Instruct-4bit \
       --out-dir ./models/qwen3-vl-30b \
       --bits 3p1 --delete-shards

Usage:
  python3 scripts/vlm_chat.py \
    --model-dir ./models/qwen3-vl-30b \
    --bits 3p1 \
    --image ./photo.png \
    --prompt "Describe this image in detail."
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import mlx.core as mx
from nplus1_moe import load_nplus1_vlm


def main():
    parser = argparse.ArgumentParser(description="Text + Image -> Text inference for nplus1-moe Vision-Language MoE models")
    parser.add_argument("--model-dir", required=True, help="Converted VLM directory from scripts/convert.py")
    parser.add_argument("--bits", default="3p1", choices=["2p1", "3p1", "4p1"])
    parser.add_argument("--image", default=None, help="Path or URL to input image (optional for text-only)")
    parser.add_argument("--prompt", required=True, help="Text prompt")
    parser.add_argument("--max-tokens", type=int, default=512)
    parser.add_argument("--max-um-gb", type=float, default=12.0)
    parser.add_argument("--top-p", type=float, default=0.85)
    parser.add_argument("--min-k", type=int, default=4)
    parser.add_argument("--skip-threshold", type=float, default=0.0, help="(3p1) Dynamic layer skip router confidence threshold (e.g. 0.05)")
    args = parser.parse_args()

    from mlx_vlm import generate as vlm_generate
    from mlx_vlm.prompt_utils import apply_chat_template

    mx.set_cache_limit(256 * 1024 * 1024)
    t0 = time.perf_counter()
    model, processor, cfg, store, moes, total_experts = load_nplus1_vlm(
        args.model_dir,
        mode=args.bits,
        max_um_gb=args.max_um_gb,
        top_p=args.top_p,
        min_k=args.min_k,
        skip_threshold=args.skip_threshold,
    )
    print(f"Loaded VLM ({args.bits}) in {time.perf_counter() - t0:.2f}s.")

    images = [args.image] if args.image else []
    formatted = apply_chat_template(processor, cfg, args.prompt, num_images=len(images))
    t_gen = time.perf_counter()
    output = vlm_generate(model, processor, formatted, image=images if images else None, max_tokens=args.max_tokens, verbose=False)
    dt = time.perf_counter() - t_gen
    text = output.text if hasattr(output, "text") else str(output)
    tps = getattr(output, "generation_tps", 0.0)
    peak_gb = getattr(output, "peak_memory", 0.0)
    print("\n" + text)
    skipped = sum(getattr(m, "layers_skipped", 0) for m in moes)
    print(f"\n[Done in {dt:.1f}s | {tps:.1f} tok/s | peak_mem={peak_gb:.2f} GB | layers_skipped={skipped}]")
    store.close()


if __name__ == "__main__":
    main()
