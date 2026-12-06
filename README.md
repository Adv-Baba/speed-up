# speed-up (`nplus1-moe`)

[![Donate via PayPal](https://img.shields.io/badge/Donate-PayPal-00457C?logo=paypal&logoColor=white)](https://paypal.me/mrRak)

**Run 80B+ Mixture-of-Experts (MoE) LLMs on Apple Silicon Macs without loading the full model into RAM.**

This repository implements the **`2+1`-bit (`2.0 bpw`)** and **`4+1`-bit (`3.0 bpw`)** **True/False Sorted Sparse Quantization** design pattern combined with:

- **Apple Metal `ctz()` bit-skipping kernels** — skip 50% of weights (`0` bits in the mask) in hardware, cutting memory bandwidth and FLOPs in half.
- **2-Launch Zero-Copy Fused MoE Metal Kernels** — fuse `gate + up + SiLU` in Launch 1 and `down + router weighted sum` in Launch 2 directly from a contiguous Unified Memory slab.
- **Required-Pattern-Only SSD Streaming** — load only the tiny dense core (`~1.36 GB`) at startup (`~0.4s`), then fetch only the exact active experts from 4 KB-aligned SSD files on demand, with an LRU `--max-um-gb` memory cap.

---

## How the `N+1` Design Pattern Works

Every group of **32 weights** is magnitude-sorted into the top-16 **True** (kept) weights and bottom-16 **False** (pruned to 0) weights:

```text
32 FP16 weights (64 bytes)
        │
        ▼  Sort by |w| → keep top 16 (True), zero bottom 16 (False)
┌─────────────────────────────────┬──────────────────────────────────────┐
│  32-bit True/False Bitmask (4B) │  Packed Non-Zero Values (16 weights) │
│  1 = active, 0 = skipped        │  • 2+1-bit: uint32 (4B) → 16 × 2-bit │
│                                 │  • 4+1-bit: uint64 (8B) → 16 × 4-bit │
└─────────────────────────────────┴──────────────────────────────────────┘
        + 1 × FP16 scale per 64-weight group (1B/block amortized)
```

| Format | Mask | Values (16 active) | Effective Bits/Weight | 80B MoE SSD Size | Best For |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Standard 4-bit** | none | 32 × 4-bit | `4.5 bpw` | `43.5 GB` | Baseline reference |
| **`4+1`-bit (`16:32`)** | `uint32` (1 bit/wt) | `uint64` (16 × 4-bit) | **`3.0 bpw`** | **`29.3 GB`** | Near-lossless quality (`93.2%` Top-1 match) |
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

---

## Prerequisites

- **Apple Silicon Mac** (M1 / M2 / M3 / M4) running macOS
- **Python 3.10+**
- Install dependencies:

```bash
pip install -r requirements.txt
```

### Quick 3-Second Sanity Check (No Model Download Required)

Verify that both the **`2+1`-bit** and **`4+1`-bit** fused Apple Metal kernels compile and match FP32 reference outputs (`rel_err < 2e-3`):

```bash
python3 scripts/test_kernels.py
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
  --model mlx-community/Qwen3-Next-80B-A3B-Instruct-4bit \
  --out ./models/qwen80b-2p1 \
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

### Option C: Convert Directly from GGUF (Local File, Shards, or HuggingFace GGUF Repo)

`scripts/convert.py` includes a built-in zero-dependency GGUF v2/v3 reader (`F32`, `F16`, `BF16`, `Q4_0`, `Q4_1`, `Q5_0`, `Q5_1`, `Q8_0`, `Q4_K`, `Q5_K`, `Q6_K`, `MXFP4`) that streams one expert at a time directly into `4+1`-bit or `2+1`-bit:

```bash
# Directly from a HuggingFace GGUF repo:
python3 scripts/convert.py \
  --repo huihui-ai/Huihui-DeepSeek-V4-Flash-0731-abliterated-GGUF \
  --gguf-pattern Q4_K_M \
  --out-dir ./models/deepseek-v4-4p1 \
  --bits 4p1 \
  --delete-shards

# Or from a local .gguf file (or folder of split .gguf shards):
python3 scripts/convert.py \
  --gguf ./path/to/model.gguf \
  --out-dir ./models/my-gguf-4p1 \
  --bits 4p1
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
│   ├── __init__.py       # Package exports
│   ├── api.py            # High-level NPlus1Engine Python API (generate, stream, stats)
│   ├── q2p1.py           # 2+1-bit (2.0 bpw) quantizer, 4 KB SSD store, fused Metal kernels
│   ├── q4p1.py           # 4+1-bit (3.0 bpw) quantizer, 4 KB SSD store, fused Metal kernels
│   └── moe_runtime.py    # Zero-copy contiguous GPU slab, LRU eviction, mlx-lm loader
├── scripts/
│   ├── convert.py        # ONE-TIME offline HuggingFace shard-by-shard converter (2p1 / 4p1)
│   ├── serve.py          # OpenAI-compatible HTTP API server (zero extra dependencies)
│   ├── chat.py           # Interactive terminal chat CLI with memory cap & prompt_toolkit
│   ├── test_kernels.py   # Fast (<3s) standalone Metal kernel correctness self-test
│   └── test_api.py       # Fast (<1s) unit test for NPlus1Engine & HTTP API server
├── pyproject.toml        # Pip-installable package config
├── requirements.txt
├── LICENSE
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

Apache License 2.0 — see [LICENSE](LICENSE).
