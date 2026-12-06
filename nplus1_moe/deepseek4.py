"""DeepSeek-V4-Flash (`deepseek_v4` / `deepseek4`) MLX runtime with 2+1-bit / 4+1-bit SSD MoE streaming.

Supports GGUF-converted DeepSeek-V4-Flash checkpoints prepared via:
  1. `scripts/convert.py --repo ...-GGUF --bits 4p1`  (97 GB 4+1-bit expert packfile)
  2. `scripts/prepare_deepseek4.py --bits 4`          (4.4 GB 4-bit dense core + tokenizer)

Total Unified Memory budget: ~4.4 GB dense core + configurable expert slab (e.g. --max-um-gb 9.5 -> ~13.9 GB total).
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Optional

import mlx.core as mx
import mlx.nn as nn
from mlx_lm.layers.rope import YarnRoPE
from mlx_lm.models.deepseek_v41.kernels import sinkhorn
from mlx_lm.models.deepseek_v41.layers import (
    DeepseekV41SwiGLU,
    LayerCache,
    _apply_rope,
    _sparse_attention,
    append,
    collapse,
)
from mlx_lm.models.deepseek_v41.model import _window_indices
from mlx_lm.tokenizer_utils import load as load_tokenizer

from .moe_runtime import FastSlab2P1MoE, FastSlab4P1MoE
from .q2p1 import Q2P1SSDStore
from .q4p1 import Q4P1SSDStore


def _make_linear(weights: dict[str, mx.array], prefix: str, in_dim: int, out_dim: int, bits: int = 4, group_size: int = 64):
    """Build either a QuantizedLinear (if .scales present) or plain nn.Linear."""
    if f"{prefix}.scales" in weights:
        ql = nn.QuantizedLinear(in_dim, out_dim, bias=False, group_size=group_size, bits=bits)
        ql.weight = weights[f"{prefix}.weight"]
        ql.scales = weights[f"{prefix}.scales"]
        ql.biases = weights[f"{prefix}.biases"]
        return ql
    lin = nn.Linear(in_dim, out_dim, bias=False)
    lin.weight = weights[f"{prefix}.weight"]
    return lin


def _make_embedding(weights: dict[str, mx.array], prefix: str, vocab_size: int, dims: int, bits: int = 4, group_size: int = 64):
    if f"{prefix}.scales" in weights:
        qe = nn.QuantizedEmbedding(vocab_size, dims, group_size=group_size, bits=bits)
        qe.weight = weights[f"{prefix}.weight"]
        qe.scales = weights[f"{prefix}.scales"]
        qe.biases = weights[f"{prefix}.biases"]
        return qe
    emb = nn.Embedding(vocab_size, dims)
    emb.weight = weights[f"{prefix}.weight"]
    return emb


class _GroupQuantizedLinear(nn.Module):
    """Block-diagonal quantized output projection `attn_output_a` (o_groups=8, each 4096 -> 1024)."""

    def __init__(self, weights: dict[str, mx.array], prefix: str, o_groups: int, bits: int = 4, group_size: int = 64):
        super().__init__()
        self.o_groups = o_groups
        self.bits = bits
        self.group_size = group_size
        self.quantized = f"{prefix}.scales" in weights
        w = weights[f"{prefix}.weight"]
        self.weight = w.reshape(o_groups, -1, w.shape[-1])
        if self.quantized:
            sc = weights[f"{prefix}.scales"]
            bi = weights[f"{prefix}.biases"]
            self.scales = sc.reshape(o_groups, -1, sc.shape[-1])
            self.biases = bi.reshape(o_groups, -1, bi.shape[-1])

    def __call__(self, x: mx.array) -> mx.array:
        # x: [B*S, o_groups, in_per_group]
        outs = []
        for g in range(self.o_groups):
            xg = x[:, g, :]
            if self.quantized:
                og = mx.quantized_matmul(
                    xg,
                    self.weight[g],
                    scales=self.scales[g],
                    biases=self.biases[g],
                    transpose=True,
                    group_size=self.group_size,
                    bits=self.bits,
                )
            else:
                og = xg @ self.weight[g].T
            outs.append(og)
        return mx.concatenate(outs, axis=-1)


class _HyperConnection(nn.Module):
    def __init__(self, weights: dict[str, mx.array], prefix: str, hc_mult: int, iters: int, hc_eps: float, norm_eps: float):
        super().__init__()
        self.hc = hc_mult
        self.iters = iters
        self.hc_eps = hc_eps
        self.norm_eps = norm_eps
        self._eps = mx.array([hc_eps], dtype=mx.float32)
        self._scale_ids = mx.array([0] * hc_mult + [1] * hc_mult + [2] * (hc_mult**2))
        self.fn = weights[f"{prefix}_fn.weight"].astype(mx.float32)
        self.base = weights[f"{prefix}_base.weight"].astype(mx.float32)
        self.scale = weights[f"{prefix}_scale.weight"].astype(mx.float32)

    def __call__(self, streams: mx.array) -> tuple[mx.array, mx.array, mx.array]:
        flat = streams.reshape(*streams.shape[:2], -1).astype(mx.float32)
        flat = mx.fast.rms_norm(flat, weight=None, eps=self.norm_eps)
        mix = (flat @ self.fn.T) * self.scale[self._scale_ids] + self.base
        pre, post, comb = mx.split(mix, [self.hc, 2 * self.hc], axis=-1)
        pre = mx.sigmoid(pre) + self.hc_eps
        post = 2.0 * mx.sigmoid(post)
        comb = comb.reshape(*comb.shape[:-1], self.hc, self.hc)
        comb = mx.softmax(comb, axis=-1) + self.hc_eps
        return pre, post, sinkhorn(comb, iters=self.iters, eps=self._eps)


class _OutputHyperConnection(nn.Module):
    def __init__(self, weights: dict[str, mx.array], hc_eps: float, norm_eps: float):
        super().__init__()
        self.hc_eps = hc_eps
        self.norm_eps = norm_eps
        self.fn = weights["output_hc_fn.weight"].astype(mx.float32)
        self.base = weights["output_hc_base.weight"].astype(mx.float32)
        self.scale = weights["output_hc_scale.weight"].astype(mx.float32)

    def __call__(self, streams: mx.array) -> mx.array:
        flat = streams.reshape(*streams.shape[:2], -1).astype(mx.float32)
        flat = mx.fast.rms_norm(flat, weight=None, eps=self.norm_eps)
        pre = mx.sigmoid((flat @ self.fn.T) * self.scale + self.base) + self.hc_eps
        return collapse(streams, pre)


def _expand(x: mx.array, residual: mx.array, post: mx.array, comb: mx.array) -> mx.array:
    mixed = mx.sum(comb[..., None] * residual[..., :, None, :], axis=2)
    out = post[..., None] * x[..., None, :] + mixed
    return out.astype(residual.dtype)


class _DeepSeek4Attention(nn.Module):
    def __init__(self, cfg: dict, layer_id: int, weights: dict[str, mx.array]):
        super().__init__()
        p = f"blk.{layer_id}"
        self.num_heads = cfg["num_attention_heads"]
        self.head_dim = cfg["head_dim"]
        self.rope_dim = cfg["qk_rope_head_dim"]
        self.o_groups = cfg["o_groups"]
        self.q_lora_rank = cfg["q_lora_rank"]
        self.hidden_size = cfg["hidden_size"]
        self.eps = cfg["rms_norm_eps"]
        eps = self.eps

        self.q_a_proj = _make_linear(weights, f"{p}.attn_q_a", self.hidden_size, self.q_lora_rank)
        self.q_a_norm = nn.RMSNorm(self.q_lora_rank, eps=eps)
        self.q_a_norm.weight = weights[f"{p}.attn_q_a_norm.weight"]
        self.q_b_proj = _make_linear(weights, f"{p}.attn_q_b", self.q_lora_rank, self.num_heads * self.head_dim)

        self.kv_proj = _make_linear(weights, f"{p}.attn_kv", self.hidden_size, self.head_dim)
        self.kv_norm = nn.RMSNorm(self.head_dim, eps=eps)
        self.kv_norm.weight = weights[f"{p}.attn_kv_a_norm.weight"]

        self.o_a_proj = _GroupQuantizedLinear(weights, f"{p}.attn_output_a", self.o_groups)
        self.o_b_proj = _make_linear(weights, f"{p}.attn_output_b", self.o_groups * cfg["o_lora_rank"], self.hidden_size)
        self.sinks = weights[f"{p}.attn_sinks.weight"].astype(mx.float32)

        ratios = cfg.get("compress_ratios", [])
        self.ratio = int(ratios[layer_id]) if layer_id < len(ratios) else 0
        if self.ratio:
            scaling = cfg.get("rope_scaling") or {}
            orig = scaling.get("original_max_position_embeddings", cfg["max_position_embeddings"])
            self.rope = YarnRoPE(
                dims=self.rope_dim,
                traditional=True,
                base=cfg.get("compress_rope_theta", 160000.0),
                scaling_factor=float(scaling.get("factor", 1.0)),
                original_max_position_embeddings=int(orig),
                beta_fast=int(scaling.get("beta_fast", 32)),
                beta_slow=int(scaling.get("beta_slow", 1)),
                mscale=0.0,
                mscale_all_dim=0.0,
            )
        else:
            self.rope = YarnRoPE(dims=self.rope_dim, traditional=True, base=cfg.get("rope_theta", 10000.0))

    def __call__(self, x: mx.array, *, start_pos: int, window_idx: mx.array, cache: LayerCache) -> mx.array:
        batch, length, _ = x.shape
        q_res = self.q_a_norm(self.q_a_proj(x))
        q = self.q_b_proj(q_res).reshape(batch, length, self.num_heads, self.head_dim)
        q = mx.fast.rms_norm(q.astype(mx.float32), weight=None, eps=self.eps).astype(q.dtype)
        q = _apply_rope(q, self.rope, rope_dim=self.rope_dim, offset=start_pos)

        kv = self.kv_norm(self.kv_proj(x))
        kv = _apply_rope(kv, self.rope, rope_dim=self.rope_dim, offset=start_pos)
        kvs = [cache.update_window(kv)]
        indices = [window_idx]

        out = _sparse_attention(q, kvs, indices, sinks=self.sinks, scale=self.head_dim**-0.5)
        out = _apply_rope(out, self.rope, rope_dim=self.rope_dim, offset=start_pos, inverse=True)
        out = out.reshape(batch * length, self.o_groups, -1)
        out = self.o_a_proj(out)
        return self.o_b_proj(out.reshape(batch, length, -1))


class _DeepSeek4SharedMLP(nn.Module):
    def __init__(self, cfg: dict, layer_id: int, weights: dict[str, mx.array]):
        super().__init__()
        p = f"blk.{layer_id}"
        d, f = cfg["hidden_size"], cfg["moe_intermediate_size"]
        self.gate_proj = _make_linear(weights, f"{p}.ffn_gate_shexp", d, f)
        self.up_proj = _make_linear(weights, f"{p}.ffn_up_shexp", d, f)
        self.down_proj = _make_linear(weights, f"{p}.ffn_down_shexp", f, d)
        self.activation = DeepseekV41SwiGLU(cfg.get("swiglu_limit", 10.0))

    def __call__(self, x: mx.array) -> mx.array:
        return self.down_proj(self.activation(self.up_proj(x), self.gate_proj(x)).astype(x.dtype))


class _DeepSeek4MoE(nn.Module):
    """DeepSeek-V4 MoE layer backed by FastSlab4P1MoE / FastSlab2P1MoE SSD streaming."""

    def __init__(
        self,
        cfg: dict,
        layer_id: int,
        weights: dict[str, mx.array],
        store,
        mode: str = "4p1",
        top_p: float = 0.85,
        min_k: int = 4,
    ):
        super().__init__()
        p = f"blk.{layer_id}"
        self.layer_id = layer_id
        self.num_experts = cfg["n_routed_experts"]
        self.top_k = cfg["num_experts_per_tok"]
        self.norm_topk_prob = cfg.get("norm_topk_prob", True)
        self.route_scale = cfg.get("routed_scaling_factor", 1.5)
        self.scoring_func = cfg.get("scoring_func", "sqrtsoftplus")
        self.top_p = top_p
        self.min_k = min(min_k, self.top_k)

        self.gate_weight = weights[f"{p}.ffn_gate_inp.weight"].astype(mx.float32)
        self.exp_bias = weights.get(f"{p}.exp_probs_b.bias")
        if self.exp_bias is not None:
            self.exp_bias = self.exp_bias.astype(mx.float32)
        self.tid2eid = weights.get(f"{p}.ffn_gate_tid2eid.weight")
        self.shared_experts = _DeepSeek4SharedMLP(cfg, layer_id, weights)

        # Wrap our existing FastSlab4P1MoE / FastSlab2P1MoE slab & Metal kernels
        dummy_orig = type(
            "_DummyOrig",
            (),
            {
                "gate": None,
                "shared_expert": None,
                "shared_expert_gate": None,
                "top_k": self.top_k,
                "norm_topk_prob": self.norm_topk_prob,
            },
        )()
        cls = FastSlab4P1MoE if mode == "4p1" else FastSlab2P1MoE
        self.slab = cls(dummy_orig, layer_id, self.num_experts, store, top_p=top_p, min_k=min_k)

    # Delegate slab stats/eviction API so scripts/chat.py & NPlus1Engine work unchanged!
    @property
    def num_loaded(self) -> int:
        return self.slab.num_loaded

    @property
    def _pending(self):
        return self.slab._pending

    @property
    def decode_hits(self) -> int:
        return self.slab.decode_hits

    @property
    def decode_misses(self) -> int:
        return self.slab.decode_misses

    @property
    def prefetch_hits(self) -> int:
        return self.slab.prefetch_hits

    def prefetch_async(self, eids: list[int]) -> None:
        self.slab.prefetch_async(eids)

    def predict_eids(self, streams: mx.array, norm: nn.RMSNorm, base_pre: mx.array) -> list[int]:
        """Fast 1-layer lookahead router prediction (top-1 only to avoid wasted SSD reads)."""
        if self.tid2eid is not None:
            return []
        pre = mx.sigmoid(base_pre)[None, None, :]
        h = norm(collapse(streams, pre)).reshape(1, -1)
        logits = h.astype(mx.float32) @ self.gate_weight.T
        scores = mx.sqrt(nn.softplus(logits)) if self.scoring_func == "sqrtsoftplus" else mx.sigmoid(logits)
        biased = scores + self.exp_bias if self.exp_bias is not None else scores
        top1 = mx.argmax(biased, axis=-1)[0]
        mx.eval(top1)
        return [int(top1.item())]

    def reset_stats(self) -> None:
        self.slab.reset_stats()

    @property
    def max_slab_experts(self) -> int:
        return self.slab.max_slab_experts

    @max_slab_experts.setter
    def max_slab_experts(self, val: int) -> None:
        self.slab.max_slab_experts = val

    @property
    def flush_pending_threshold(self) -> int:
        return self.slab.flush_pending_threshold

    @flush_pending_threshold.setter
    def flush_pending_threshold(self, val: int) -> None:
        self.slab.flush_pending_threshold = val

    def flush_pending_to_slab(self, max_slab_experts: int | None = None) -> None:
        self.slab.flush_pending_to_slab(max_slab_experts=max_slab_experts)

    def _route(self, flat_x: mx.array, flat_tids: Optional[mx.array]) -> tuple[mx.array, mx.array]:
        logits = flat_x.astype(mx.float32) @ self.gate_weight.T
        if self.scoring_func == "sigmoid":
            scores = mx.sigmoid(logits)
        elif self.scoring_func == "softmax":
            scores = mx.softmax(logits, axis=-1)
        else:
            scores = mx.sqrt(nn.softplus(logits))

        if self.tid2eid is not None and flat_tids is not None:
            chosen = self.tid2eid[flat_tids]
        else:
            biased = scores + self.exp_bias if self.exp_bias is not None else scores
            chosen = mx.argpartition(-biased, self.top_k - 1, axis=-1)[..., : self.top_k]

        w = mx.take_along_axis(scores, chosen, axis=-1)
        if self.norm_topk_prob and self.top_k > 1:
            w = w / (mx.sum(w, axis=-1, keepdims=True) + 1e-20)

        # Dynamic top_p expert pruning during single-token decode (cuts tail SSD misses)
        if flat_x.shape[0] == 1 and self.top_p < 1.0 and self.min_k < self.top_k and self.tid2eid is None:
            mx.eval(chosen, w)
            eids = chosen[0].tolist()
            ws = w[0].tolist()
            order = sorted(range(len(ws)), key=lambda i: ws[i], reverse=True)
            kept_e, kept_w = [], []
            cum = 0.0
            for pos in order:
                kept_e.append(eids[pos])
                kept_w.append(float(ws[pos]))
                cum += float(ws[pos])
                if len(kept_e) >= self.min_k and cum >= self.top_p:
                    break
            w_sum = sum(kept_w) + 1e-9
            chosen = mx.array([kept_e], dtype=mx.int32)
            w = mx.array([[v / w_sum for v in kept_w]], dtype=mx.float32)

        return chosen, (w * self.route_scale).astype(flat_x.dtype)

    def __call__(self, x: mx.array, input_ids: Optional[mx.array] = None) -> mx.array:
        shape = x.shape
        flat_x = x.reshape(-1, shape[-1])
        flat_tids = input_ids.reshape(-1) if input_ids is not None else None
        inds, scores = self._route(flat_x, flat_tids)

        routed = self.slab.forward_routed(flat_x, inds, scores)
        out = routed + self.shared_experts(flat_x)
        return out.reshape(shape).astype(x.dtype)


class _DeepSeek4DecoderLayer(nn.Module):
    def __init__(self, cfg: dict, layer_id: int, weights: dict[str, mx.array], store, mode: str, top_p: float, min_k: int):
        super().__init__()
        p = f"blk.{layer_id}"
        eps = cfg["rms_norm_eps"]
        self.self_attn = _DeepSeek4Attention(cfg, layer_id, weights)
        self.mlp = _DeepSeek4MoE(cfg, layer_id, weights, store, mode=mode, top_p=top_p, min_k=min_k)

        self.input_layernorm = nn.RMSNorm(cfg["hidden_size"], eps=eps)
        self.input_layernorm.weight = weights[f"{p}.attn_norm.weight"]
        self.post_attention_layernorm = nn.RMSNorm(cfg["hidden_size"], eps=eps)
        self.post_attention_layernorm.weight = weights[f"{p}.ffn_norm.weight"]

        hc, iters, hc_eps = cfg["hc_mult"], cfg["hc_sinkhorn_iters"], cfg["hc_eps"]
        self.attn_hc = _HyperConnection(weights, f"{p}.hc_attn", hc, iters, hc_eps, eps)
        self.ffn_hc = _HyperConnection(weights, f"{p}.hc_ffn", hc, iters, hc_eps, eps)

    def __call__(
        self,
        streams: mx.array,
        *,
        input_ids: mx.array,
        start_pos: int,
        window_idx: mx.array,
        cache: LayerCache,
        next_layer: Optional["_DeepSeek4DecoderLayer"] = None,
    ) -> mx.array:
        attn_pre, attn_post, attn_comb = self.attn_hc(streams)
        h = self.input_layernorm(collapse(streams, attn_pre))
        h = self.self_attn(h, start_pos=start_pos, window_idx=window_idx, cache=cache)
        streams = _expand(h, streams, attn_post, attn_comb)

        # Overlap next layer's SSD expert prefetch happens inside slab.forward_routed (zero GPU sync!)
        ffn_pre, ffn_post, ffn_comb = self.ffn_hc(streams)
        h = self.mlp(self.post_attention_layernorm(collapse(streams, ffn_pre)), input_ids=input_ids)
        streams = _expand(h, streams, ffn_post, ffn_comb)
        return streams


class DeepSeek4Model(nn.Module):
    """Standalone MLX DeepSeek-V4-Flash model compatible with mlx_lm.generate.stream_generate."""

    def __init__(self, cfg: dict, weights: dict[str, mx.array], store, mode: str = "4p1", top_p: float = 0.85, min_k: int = 4):
        super().__init__()
        self.cfg = cfg
        self.model_type = "deepseek_v4"
        self.hc_mult = cfg["hc_mult"]
        self.sliding_window = cfg.get("sliding_window", 128)
        self.embed_tokens = _make_embedding(weights, "token_embd", cfg["vocab_size"], cfg["hidden_size"])
        self.layers = [
            _DeepSeek4DecoderLayer(cfg, i, weights, store, mode=mode, top_p=top_p, min_k=min_k)
            for i in range(cfg["num_hidden_layers"])
        ]
        self.output_hc = _OutputHyperConnection(weights, cfg["hc_eps"], cfg["rms_norm_eps"])
        self.norm = nn.RMSNorm(cfg["hidden_size"], eps=cfg["rms_norm_eps"])
        self.norm.weight = weights["output_norm.weight"]
        self.lm_head = _make_linear(weights, "output", cfg["hidden_size"], cfg["vocab_size"])

    def make_cache(self) -> list[LayerCache]:
        return [LayerCache(self.sliding_window) for _ in self.layers]

    def __call__(self, inputs: mx.array, cache: Optional[list[LayerCache]] = None) -> mx.array:
        h = self.embed_tokens(inputs).astype(mx.bfloat16)
        batch, length, _ = h.shape
        cache = cache or self.make_cache()
        start_pos = cache[0].offset
        previous = 0 if cache[0].window is None else cache[0].window.shape[1]
        window_idx = _window_indices(previous=previous, length=length, window=self.sliding_window)
        window_idx = mx.broadcast_to(window_idx, (batch, *window_idx.shape))

        streams = mx.broadcast_to(h[:, :, None, :], (batch, length, self.hc_mult, h.shape[-1]))

        # Exact 100%-accurate async SSD prefetch for Hash-MoE layers (0, 1, 2) before Layer 0 starts!
        if length == 1:
            tid = int(inputs[0, 0].item())
            for layer in self.layers[:4]:
                if layer.mlp.tid2eid is not None:
                    eids = [int(i) for i in layer.mlp.tid2eid[tid].tolist()]
                    layer.mlp.prefetch_async(eids)

        n_layers = len(self.layers)
        for idx, (layer, layer_cache) in enumerate(zip(self.layers, cache, strict=True)):
            streams = layer(
                streams,
                input_ids=inputs,
                start_pos=start_pos,
                window_idx=window_idx,
                cache=layer_cache,
                next_layer=self.layers[idx + 1] if (length == 1 and idx + 1 < n_layers) else None,
            )

        out = self.output_hc(streams)
        return self.lm_head(self.norm(out).astype(mx.float16))


def load_deepseek4_nplus1(
    model_dir: str | Path,
    mode: str = "4p1",
    top_p: float = 0.85,
    min_k: int = 4,
    io_threads: int = 8,
):
    """Load a GGUF-converted + 4-bit-dense DeepSeek-V4-Flash directory into DeepSeek4Model."""
    model_dir = Path(model_dir)
    matches = sorted(model_dir.glob("*4p1bit*.bin" if mode == "4p1" else "*2p1bit*.bin"))
    if not matches:
        raise FileNotFoundError(f"No {mode} packfile found in {model_dir}.")
    pack_path = matches[0]

    cfg = json.loads((model_dir / "config.json").read_text())
    dense_path = model_dir / "dense_weights.safetensors"
    if not dense_path.exists():
        raise FileNotFoundError(
            f"Missing {dense_path}. Run `python3 scripts/prepare_deepseek4.py --model-dir {model_dir}` first."
        )

    weights = mx.load(str(dense_path))
    store = (
        Q4P1SSDStore(pack_path, nocache=True, io_threads=io_threads)
        if mode == "4p1"
        else Q2P1SSDStore(pack_path, nocache=True, io_threads=io_threads)
    )
    model = DeepSeek4Model(cfg, weights, store, mode=mode, top_p=top_p, min_k=min_k)
    mx.eval(model.parameters())
    model.eval()

    moes = [layer.mlp for layer in model.layers]
    tokenizer = load_tokenizer(model_dir)
    return model, tokenizer, store, moes, len(moes) * cfg["n_routed_experts"]
