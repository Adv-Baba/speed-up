# speed-up (`nplus1-moe`)

[![Donate via PayPal](https://img.shields.io/badge/Donate-PayPal-00457C?logo=paypal&logoColor=white)](https://paypal.me/mrRak)

![speed-up Visual Benchmark & Vision-Language Proof](docs/benchmark_showcase.png)

**Run 30B–300B+ Mixture-of-Experts (MoE) Text & Vision-Language LLMs on Apple Silicon Macs without loading the full model into RAM.**

This repository implements the **`2+1`-bit (`2.0 bpw`)**, **`3+1` Dynamic-LSB (`~2.2 bpw`)**, **`4+1`-bit (`3.0 bpw`)**, and **`16+1`-bit (`9.0 bpw`, lossless FP16)** **True/False Sorted Sparse Quantization** design patterns combined with:

- **Apple Metal `ctz()` bit-skipping kernels** — skip 50% of weights (`0` bits in the mask) in hardware, cutting memory bandwidth and FLOPs in half.
- **2-Launch Zero-Copy Fused MoE Metal Kernels** — fuse `gate + up + SiLU` in Launch 1 and `down + router weighted sum` in Launch 2 directly from a contiguous Unified Memory slab.
- **Required-Pattern-Only SSD Streaming + Zero-RAM SSD-PLE + True O(1) LRU + Universal Memory Guard** — load only the tiny dense core (`~1.3–6.5 GB`) at startup (`~0.5–1.6s`), stream active experts from 4 KB-aligned SSD files, stream giant n-gram PLE tables (e.g., `Qwen4-35B-A3B`'s `40.96 GB` BF16 PLE) directly from SSD at **`0.00 GB` RAM** and `0.46 ms/tok`, and auto-clamp RAM to Apple Metal's safe ceiling.
- **Vision-Language (`Text + Image → Text`) & Direct GGUF Support** — supports `Qwen3-VL` MoE models via `mlx-vlm` and direct `.gguf` → `n+1`-bit conversion (including `DeepSeek-V4-Flash` with full long-context KV Compressor & Indexer).

---

## How the `N+1` Design Pattern Works

Every group of **32 weights** is magnitude-sorted into the top-16 **True** (kept) weights and bottom-16 **False** (pruned to 0) weights:

```text
32 FP16 weights (64 bytes)
        │
        ▼  Sort by |w| → keep top 16 (True), zero bottom 16 (False)
┌─────────────────────────────────┬──────────────────────────────────────┐
│  32-bit True/False Bitmask (4B) │  Packed Non-Zero Values (16 weights) │
│  1 = active, 0 = skipped        │  • 2+1-bit:  uint32  (4B)  → 16 × 2-bit  │
│                                 │  • 4+1-bit:  uint64  (8B)  → 16 × 4-bit  │
│                                 │  • 16+1-bit: float16 (32B) → 16 × FP16   │
└─────────────────────────────────┴──────────────────────────────────────┘
        + 1 × FP16 scale per 64-weight group (1B/block amortized)
```

| Format | Mask | Values (16 active) | Effective Bits/Weight | 80B MoE SSD Size | Best For |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **`16+1`-bit (`16:32`)** | `uint32` (1 bit/wt) | `float16` (16 × FP16, no scales) | **`9.0 bpw`** | **`~38 GB` (35B) / `~87 GB` (80B)** | **Zero quantization error** on kept weights (exact FP16 + 50% hardware skip) |
| **Standard 4-bit** | none | 32 × 4-bit | `4.5 bpw` | `43.5 GB` | Baseline reference |
| **`4+1`-bit (`16:32`)** | `uint32` (1 bit/wt) | `uint64` (16 × 4-bit) | **`3.0 bpw`** | **`29.3 GB`** | Near-lossless quality (`93.2%` Top-1 match) |
| **`3+1` Dynamic-LSB** | `uint32` (1 bit/wt) | `uint32` (16 × 2-bit) + rank-16 context `b0` | **`~2.2 bpw`** | **`~22 GB`** | Higher accuracy than `2+1` + dynamic layer skip (great for VLMs!) |
| **`2+1`-bit (`16:32`)** | `uint32` (1 bit/wt) | `uint32` (16 × 2-bit) | **`2.0 bpw`** | **`19.5 GB`** | Maximum speed & smallest SSD/RAM footprint |

During inference, the Apple Metal kernel loops **only 16 times** per 32-weight block using `ctz(mask)` (Count Trailing Zeros) and `mask &= mask - 1` to jump straight to active lanes — zero wasted multiplies on pruned weights.

---

## Verified Benchmarks (`Qwen3-Next-80B-A3B-Instruct`, Apple M3 Max 48 GB)

### 1. Quality & Correctness Scorecard (3-Way Comparison)

| Format | SSD Size | WikiText PPL (↓) | Python `pass@1` | Math / Logic | Top-1 Token Match vs 4-bit | Mean KL vs 4-bit (↓) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Lossless 4-bit (baseline) | 43.5 GB | `3.297` | `4 / 4` | `3 / 3` | `100.0%` | `0.0000` |
| **`4+1`-bit (`16:32`)** | **29.3 GB** | **`3.656`** | **`4 / 4`** | **`3 / 3`** | **`93.2%`** | **`0.0685`** |
| **`2+1`-bit (`16:32`)** | **19.5 GB** | **`3.781`** | **`4 / 4`** | **`3 / 3`** | **`88.8%`** | **`0.1112`** |

### 2. Multi-Turn Interactive Speed (`2+1`-bit `16:32`, Zero-Copy Slab + 2-Launch Metal)

| Metric | Cold Start (Turn 1) | Warm Slab (Turns 2–3) |
| :--- | :---: | :---: |
| **Model Load Time** | **`0.35 – 0.44 s`** (0 experts loaded at startup) | — |
| **Decode Speed** | `13.1 – 15.0 tok/s` | **`25.5 – 26.6 tok/s`** |
| **Expert Cache Reuse** | `90.4%` | **`96.9%`** |
| **SSD Read Bandwidth** | `26.3 MB/tok` | **`8.6 MB/tok`** |
| **Unified Memory (Peak)** | `~6.5 GB` | `~8.3 – 10.0 GB` (capped via `--max-um-gb`) |

### 3. Vision-Language MoE (`Qwen3-VL-30B-A3B-Instruct`, `3+1` Dynamic-LSB, Text + Image → Text)

| Metric | Measured Result (`test_desk.jpg` Vision + OCR) |
| :--- | :---: |
| **Model Load Time** | **`0.48 s`** (`~8.9 GB` SSD packfile) |
| **Decode Speed** | **`13.2 – 14.1 tok/s`** |
| **Peak Unified Memory** | **`11.45 GB`** |
| **Vision + OCR Accuracy** | **8 / 8 objects + exact handwritten OCR (`"3+1 MoE Ready!"`)** |

### 4. Lossless Sparse FP16 (`Qwen/Qwen4-35B-A3B`, `16+1`-bit `9.0 bpw` + Zero-RAM SSD-PLE)

| Metric | Measured Result (Apple M3 Max 48 GB) |
| :--- | :---: |
| **Model Load Time** | **`1.59 s`** (`36.24 GB` `16+1` SSD packfile vs `~70 GB` BF16) |
| **PLE N-Gram Tables (`40.96 GB` BF16)** | **`0.00 GB` RAM** (`0.46 ms/tok` single-sync SSD streaming, exact BF16) |
| **Dense Core in RAM** | **`6.54 GB`** (BF16) |
| **Fused `16+1` Metal Kernels (40 layers)** | **`0.41 ms/tok`** (vectorized `half4` + unrolled `ctz()` 50% skip) |
| **Warm Decode Speed** | **`23.5 – 23.7 tok/s`** (`99.2% – 99.6%` reuse, `2.8 – 6.0 MB/tok` SSD, `24.92 GB` UM) |

---

## Prerequisites

- **Apple Silicon Mac** (M1 / M2 / M3 / M4) running macOS
- **Python 3.10+**
- Install dependencies:

```bash
pip install -r requirements.txt
# Optional — for Vision-Language (Text + Image -> Text) MoE models:
pip install --no-deps mlx-vlm
```

### Quick 3-Second Sanity Checks (No Model Download Required)

Verify the **`2+1`-bit**, **`3+1` Dynamic-LSB**, **`4+1`-bit**, **`16+1`-bit**, **GGUF**, and **API** self-tests:

```bash
python3 scripts/test_kernels.py
python3 scripts/test_3p1.py
python3 scripts/test_16p1.py
python3 scripts/test_gguf.py
python3 scripts/test_api.py
```

---

## Step 1: One-Time Model Conversion (Offline Prep)

> **IMPORTANT — ONE-TIME ACTIVITY:**
> Model conversion is a **one-time offline preparation step** that you run **once** before executing chat.
> It downloads one HuggingFace `.safetensors` shard at a time, converts each MoE expert into 4 KB-aligned `2+1`-bit or `4+1`-bit SSD files, and extracts the tiny dense core (`dense_weights.safetensors`).
>
> Once converted, you **never need to run conversion again** — `scripts/chat.py` loads directly from the converted directory in **`~0.4 seconds`**.

### Option A: Convert to `2+1`-bit (`2.0 bpw` — Fastest & Smallest, ~19.5 GB for 80B)

```bash
python3 scripts/convert.py \
  --repo mlx-community/Qwen3-Next-80B-A3B-Instruct-4bit \
  --out-dir ./models/qwen80b-2p1 \
  --bits 2p1 \
  --delete-shards
```

### Option B: Convert to `4+1`-bit (`3.0 bpw` — Highest Quality, ~29.3 GB for 80B)

```bash
python3 scripts/convert.py \
  --repo mlx-community/Qwen3-Next-80B-A3B-Instruct-4bit \
  --out-dir ./models/qwen80b-4p1 \
  --bits 4p1 \
  --delete-shards
```

### Option C: Convert a Vision-Language MoE (`Text + Image → Text`) to `3+1` Dynamic-LSB (`~8.9 GB` for 30B)

```bash
python3 scripts/convert.py \
  --repo mlx-community/Qwen3-VL-30B-A3B-Instruct-4bit \
  --out-dir ./models/qwen3-vl-30b \
  --bits 3p1 --lsb-rank 16 \
  --delete-shards
```

### Option D: Convert to `16+1`-bit (`9.0 bpw` — Lossless FP16 on Kept Weights, ~36.2 GB for `Qwen4-35B-A3B`)

```bash
python3 scripts/convert.py \
  --repo Qwen/Qwen4-35B-A3B \
  --out-dir ./models/qwen4-35b-16p1 \
  --bits 16p1 \
  --delete-shards
```

### Option E: Convert Directly from GGUF (Local File, Shards, or HuggingFace GGUF Repo)

`scripts/convert.py` includes a built-in zero-dependency GGUF v2/v3 reader (`F32`, `F16`, `BF16`, `Q4_0`, `Q4_1`, `Q5_0`, `Q5_1`, `Q8_0`, `Q2_K`, `Q4_K`, `Q5_K`, `Q6_K`, `IQ2_XXS`, `MXFP4`) that streams one expert at a time directly into `16+1`-bit, `4+1`-bit, `3+1`-bit, or `2+1`-bit:

```bash
# Directly from a HuggingFace GGUF repo (e.g., DeepSeek-V4-Flash):
python3 scripts/convert.py \
  --repo huihui-ai/Huihui-DeepSeek-V4-Flash-0731-abliterated-GGUF \
  --gguf-pattern DeepSeek-V4-Flash-Q4_K-0731.gguf \
  --out-dir ./models/deepseek-v4-4p1 \
  --bits 4p1 \
  --delete-shards

# Quantize DeepSeek-V4 GGUF dense weights (14.6 GB FP16 -> 4.4 GB 4-bit) + fetch tokenizer:
python3 scripts/prepare_deepseek4.py \
  --model-dir ./models/deepseek-v4-4p1 \
  --bits 4 --delete-fp16-dense
```

> **Tip:** `--delete-shards` removes each downloaded HuggingFace `.safetensors` shard immediately after converting it, keeping your peak disk usage low (only ~5 GB temporary overhead above the final converted size). You can also point `--model` at any local directory or any `mlx-lm` MoE model on HuggingFace.

---

## Step 2: Run Interactive Chat

After your one-time conversion finishes, launch interactive chat anytime (starts in `~0.4s`):

### Chat with `2+1`-bit

```bash
python3 scripts/chat.py \
  --model-dir ./models/qwen80b-2p1 \
  --bits 2p1 \
  --max-um-gb 12
```

### Chat with `4+1`-bit

```bash
python3 scripts/chat.py \
  --model-dir ./models/qwen80b-4p1 \
  --bits 4p1 \
  --max-um-gb 16
```

### Chat with `16+1`-bit (`Qwen4-35B-A3B` with automatic Zero-RAM SSD-PLE)

```bash
python3 scripts/chat.py \
  --model-dir ./models/qwen4-35b-16p1 \
  --bits 16p1 \
  --max-um-gb 25.0 \
  --top-p 0.75 \
  --min-k 2 \
  --max-tokens 4096
```

### Vision-Language (`Text + Image → Text`) Chat with `3+1` Dynamic-LSB

```bash
# Interactive multi-turn Vision + Text chat (warm GPU slab, switch images with /image):
python3 scripts/vlm_chat.py \
  --model-dir ./models/qwen3-vl-30b \
  --bits 3p1 --max-um-gb 12.0 \
  --image ./photo.jpg

# Or one-shot image Q&A:
python3 scripts/vlm_chat.py \
  --model-dir ./models/qwen3-vl-30b \
  --bits 3p1 --max-um-gb 12.0 \
  --image ./photo.jpg \
  --prompt "Describe this image in detail."
```

### Useful Chat Flags & Commands

- `--max-um-gb 12` — Hard Unified Memory LRU cap (in GB) for cached experts (e.g., set `6`–`10` on 16–24 GB Macs, `12`–`24` on 36–64 GB Macs).
- `--top-p 0.85` — Dynamic router probability pruning (skips negligible low-weight experts per token).
- `--max-tokens 512` — Maximum generated tokens per turn.
- Interactive commands inside chat:
  - `/stats` — Show live expert cache reuse, SSD read MB, and Unified Memory footprint.
  - `/clear` — Reset conversation history.
  - `/quit` — Exit cleanly.
  - `Ctrl+C` while generating — Interrupt the current generation without exiting chat.

---

## Use in Other Projects (API — No Chat)

Once you have run the **one-time conversion** (`scripts/convert.py`), you can embed the model directly inside any Python project or serve it over HTTP without using the chat CLI.

### Option 1: Direct Python API (`NPlus1Engine`)

Install directly into your project:

```bash
pip install git+https://github.com/Adv-Baba/speed-up.git
```

Call the model directly from Python (`generate`, `stream`, `complete_messages`, `stats`):

```python
from nplus1_moe import NPlus1Engine

# Loads in ~0.4s (0 experts in RAM until needed), capped at 12 GB Unified Memory
with NPlus1Engine("./models/qwen80b-2p1", bits="2p1", max_um_gb=12.0) as engine:
    # 1. Single-shot generation
    res = engine.generate(
        "Write a Python function to merge two sorted lists.",
        system="You are a concise coding assistant.",
        max_tokens=256,
    )
    print(res.text)
    print(f"{res.tokens_per_second:.1f} tok/s | {res.reuse_pct:.1f}% reuse | {res.um_gb:.2f} GB UM")

    # 2. Token streaming (great for web apps, agents, pipelines)
    for chunk in engine.stream("Explain 2+1-bit quantization in 2 sentences.", max_tokens=128):
        print(chunk, end="", flush=True)

    # 3. OpenAI-style messages list
    res2 = engine.complete_messages(
        [
            {"role": "system", "content": "Return JSON only."},
            {"role": "user", "content": "List 3 Apple Silicon chips."},
        ],
        max_tokens=128,
    )
    print(res2.text)
```

### Option 2: OpenAI-Compatible Local HTTP API Server (`scripts/serve.py`)

Use the model from **any language** (JavaScript/TypeScript, Go, Rust, Python `openai` SDK, LangChain, `curl`) with zero extra server dependencies:

```bash
python3 scripts/serve.py \
  --model-dir ./models/qwen80b-2p1 \
  --bits 2p1 \
  --max-um-gb 12 \
  --port 8000
```

Call it with `curl` or any OpenAI-compatible client:

```bash
curl http://127.0.0.1:8000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "messages": [{"role": "user", "content": "Write a 1-line Python quicksort."}],
    "max_tokens": 128
  }'
```

Or with the standard `openai` Python SDK:

```python
from openai import OpenAI

client = OpenAI(base_url="http://127.0.0.1:8000/v1", api_key="local")
resp = client.chat.completions.create(
    model="qwen80b-2p1",
    messages=[{"role": "user", "content": "Hello!"}],
)
print(resp.choices[0].message.content)
```

Available endpoints: `GET /health`, `GET /stats`, `GET /v1/models`, `POST /v1/completions`, `POST /v1/chat/completions` (both support `"stream": true`).

---

## Repository Structure

```text
speed-up/
├── nplus1_moe/
│   ├── __init__.py          # Package exports
│   ├── api.py               # High-level NPlus1Engine Python API (generate, stream, stats)
│   ├── q2p1.py              # 2+1-bit (2.0 bpw) quantizer, 4 KB SSD store, fused Metal kernels
│   ├── q3p1.py              # 3+1 Dynamic-LSB (~2.2 bpw) quantizer, SSD store, dynamic layer skip
│   ├── q4p1.py              # 4+1-bit (3.0 bpw) quantizer, 4 KB SSD store, fused Metal kernels
│   ├── q16p1.py             # 16+1-bit (9.0 bpw lossless FP16) quantizer, SSD store, half4 Metal kernels
│   ├── ssd_ple.py           # Zero-RAM single-sync SSD-PLE streamer (40.96 GB PLE -> 0 GB RAM)
│   ├── moe_runtime.py       # Zero-copy True LRU GPU slab, dynamic N-step flush, Metal memory guard
│   ├── deepseek4.py         # Native DeepSeek-V4-Flash MLX runtime (mHC, KV Compressor + Indexer)
│   ├── vlm_runtime.py       # Vision-Language (Text + Image -> Text) MoE loader via mlx-vlm
│   └── gguf_reader.py       # Zero-dependency memory-mapped GGUF v2/v3 reader & dequantizer (incl. IQ2_XXS)
├── scripts/
│   ├── convert.py           # ONE-TIME offline Safetensors/GGUF converter (2p1 / 3p1 / 4p1 / 16p1)
│   ├── prepare_deepseek4.py # 4-bit dense quantizer + tokenizer fetcher for GGUF DeepSeek-V4
│   ├── chat.py              # Interactive terminal chat CLI with auto-context reset & memory guard
│   ├── vlm_chat.py          # Interactive & one-shot Vision-Language (Text + Image -> Text) CLI
│   ├── serve.py             # OpenAI-compatible HTTP API server (zero extra dependencies)
│   ├── test_kernels.py      # Fast (<3s) standalone 2+1 & 4+1 Metal kernel self-test
│   ├── test_3p1.py          # Fast (<3s) 3+1 Dynamic-LSB & Dynamic Layer Skip self-test
│   ├── test_16p1.py         # Fast (<3s) 16+1-bit lossless FP16 Metal kernel & SSD store self-test
│   ├── test_gguf.py         # Fast (<1s) GGUF v3 reader & dequantizer self-test
│   └── test_api.py          # Fast (<1s) NPlus1Engine & HTTP server unit test
├── pyproject.toml           # Pip-installable package config
├── requirements.txt
├── LICENSE                  # MIT License
└── README.md
```

---

## Low-Level Kernel Usage

You can also use the `2+1`-bit or `4+1`-bit quantizer and Metal kernels directly in Python:

```python
import numpy as np
import mlx.core as mx
from nplus1_moe import (
    quantize_2p1bit_sorted,
    quantize_4p1bit_sorted,
    q2p1_batched_matvec,
    q4p1_batched_matvec,
)

# Quantize any (N, K) weight matrix (K divisible by 64)
W = np.random.randn(512, 2048).astype(np.float32) * 0.02
masks, vals, scales = quantize_2p1bit_sorted(W)  # or quantize_4p1bit_sorted(W)

x = mx.random.normal((1, 2048)).astype(mx.float16)
y = q2p1_batched_matvec(x, mx.array(masks), mx.array(vals), mx.array(scales))
mx.eval(y)
```

---

## Support This Project

If you find `speed-up` (`2+1`-bit / `4+1`-bit sparse Metal quantization) useful and would like to support further open-source work:

[![Donate via PayPal](https://img.shields.io/badge/Donate_via_PayPal-@mrRak-00457C?style=for-the-badge&logo=paypal&logoColor=white)](https://paypal.me/mrRak)

PayPal: **[@mrRak](https://paypal.me/mrRak)** (`https://paypal.me/mrRak`)

---

## License

MIT License — see [LICENSE](LICENSE).
