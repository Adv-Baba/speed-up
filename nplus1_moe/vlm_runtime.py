"""Vision-Language (Text + Image -> Text) MoE Runtime for nplus1-moe (2+1, 3+1 Dynamic-LSB, 4+1).

Supports Apple Silicon Vision-Language MoE models such as:
  - mlx-community/Qwen3-VL-30B-A3B-Instruct-4bit
  - mlx-community/Qwen3-VL-235B-A22B-Instruct-4bit

Requires `pip install mlx-vlm` for image preprocessing & vision encoder.
"""

from __future__ import annotations

import json
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn

from .moe_runtime import FastSlab2P1MoE, FastSlab4P1MoE, configure_dynamic_slab
from .q2p1 import Q2P1SSDStore
from .q3p1 import FastSlab3P1MoE, Q3P1SSDStore
from .q4p1 import Q4P1SSDStore


def load_nplus1_vlm(
    model_dir: str | Path,
    mode: str = "3p1",
    max_um_gb: float = 12.0,
    top_p: float = 0.85,
    min_k: int = 4,
    skip_threshold: float = 0.0,
    io_threads: int = 8,
):
    """Load a converted Vision-Language MoE model (dense vision+text core + SSD MoE experts)."""
    try:
        from mlx_vlm.utils import load_config, load_model, load_processor
    except ImportError as e:
        raise ImportError(
            "Vision-Language support requires `mlx-vlm`. Install it with:\n  pip install -U mlx-vlm"
        ) from e

    model_dir = Path(model_dir)
    pattern = {"4p1": "*4p1bit*.bin", "3p1": "*3p1bit*.bin", "2p1": "*2p1bit*.bin"}[mode]
    matches = sorted(model_dir.glob(pattern))
    if not matches:
        raise FileNotFoundError(
            f"No {mode} packfile found in {model_dir}. Run `python3 scripts/convert.py --bits {mode}` first."
        )
    pack_path = matches[0]

    cfg = load_config(model_dir)
    tc = cfg.get("text_config", cfg)
    num_experts = tc.get("num_experts", tc.get("n_routed_experts"))

    # Load model skeleton + dense weights (vision_tower + text dense core)
    model = load_model(model_dir, lazy=True)
    dense_weights = mx.load(str(model_dir / "dense_weights.safetensors"))
    if hasattr(model, "sanitize"):
        dense_weights = model.sanitize(dense_weights)

    q_cfg = cfg.get("quantization", tc.get("quantization", {"bits": 4, "group_size": 64}))
    quant_prefixes = {k.rsplit(".scales", 1)[0] for k in dense_weights if k.endswith(".scales")}

    def _quant_pred(p, m):
        return p in quant_prefixes and hasattr(m, "to_quantized")

    nn.quantize(model, group_size=q_cfg["group_size"], bits=q_cfg["bits"], class_predicate=_quant_pred)
    model.load_weights(list(dense_weights.items()), strict=False)

    if mode == "4p1":
        store = Q4P1SSDStore(pack_path, nocache=True, io_threads=io_threads)
    elif mode == "3p1":
        store = Q3P1SSDStore(pack_path, nocache=True, io_threads=io_threads)
    else:
        store = Q2P1SSDStore(pack_path, nocache=True, io_threads=io_threads)

    lm = getattr(model, "language_model", model)
    layers = lm.layers if hasattr(lm, "layers") else lm.model.layers
    moes = []
    for i, layer in enumerate(layers):
        if hasattr(layer, "mlp") and hasattr(layer.mlp, "switch_mlp"):
            if mode == "3p1":
                m = FastSlab3P1MoE(layer.mlp, i, num_experts, store, top_p=top_p, min_k=min_k, skip_threshold=skip_threshold)
            elif mode == "4p1":
                m = FastSlab4P1MoE(layer.mlp, i, num_experts, store, top_p=top_p, min_k=min_k)
            else:
                m = FastSlab2P1MoE(layer.mlp, i, num_experts, store, top_p=top_p, min_k=min_k)
            layer.mlp = m
            moes.append(m)

    mx.eval(model.parameters())
    model.eval()
    configure_dynamic_slab(moes, store, max_um_gb, model=model)
    processor = load_processor(model_dir)
    return model, processor, cfg, store, moes, len(moes) * num_experts
