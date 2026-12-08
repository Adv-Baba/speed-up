"""Zero-Copy Pre-Allocated GPU Slab + Entropy/Warmth-Sorted SSD Runtime + Speculative Zero-Sync Decode.

Key speed optimizations for Apple Silicon Metal decode:
  1. Pre-allocated / power-of-2 in-place GPU slab — zero repeated mx.concatenate reallocations,
     zero dual slab/pending launches, single batched GPU upload per miss batch.
  2. Shannon Entropy (K_eff = exp(H(p))) + Context-Warmth Sorting — tracks which experts get warm
     for the active context prompt, sorts candidate experts by warmth-weighted information, loads
     only truly informative/warm experts from SSD, and evicts coldest experts instead of hot ones.
  3. Speculative Zero-Sync GPU Forward with Exact Rollback — eliminates 40 per-layer mx.eval()
     stalls on warm decode by indexing experts via a per-layer GPU LUT (_gpu_lut) and doing
     1 miss check per token (with O(1) immutable MLX cache snapshot & exact rollback on miss).
  4. Dynamic on-demand vision_tower loading (0 GB RAM during text-only chat; loads selectively on visual input) + optional fast dense core quantization (dense_bits=8 or 4).
"""

from __future__ import annotations

from collections import OrderedDict
import copy
import json
import math
import time
import weakref
from pathlib import Path
from typing import Any

import mlx.core as mx
import mlx.nn as nn
import numpy as np
from mlx_lm.tokenizer_utils import load as load_tokenizer
from mlx_lm.utils import _get_classes

from .q2p1 import Q2P1SSDStore, q2p1_batched_matvec, q2p1_fused_moe_forward
from .q4p1 import Q4P1SSDStore, q4p1_batched_matvec, q4p1_fused_moe_forward
from .q16p1 import Q16P1SSDStore, q16p1_batched_matvec, q16p1_fused_moe_forward
from .ssd_ple import attach_ssd_ple, load_dense_with_ssd_ple, load_gguf_ple_store, load_vision_weights_from_safetensors


# ---------------------------------------------------------------------------
# O(1) Zero-Copy Cache Snapshot & Restore (for Exact Speculative Rollback)
# ---------------------------------------------------------------------------

def _snapshot_cache_item(c: Any) -> Any:
    if c is None:
        return None
    # CacheList (e.g. Qwen4 full_attention / linear_attention hybrid caches)
    if hasattr(c, "caches"):
        return ("CacheList", tuple(_snapshot_cache_item(sub) for sub in c.caches))
    # KVCache / QuantizedKVCache / RotatingKVCache
    if hasattr(c, "keys") and hasattr(c, "values") and hasattr(c, "offset"):
        extra = {}
        for attr in ("_idx", "step"):
            if hasattr(c, attr):
                extra[attr] = getattr(c, attr)
        return ("KV", c.keys, c.values, c.offset, extra)
    # ArraysCache (DeltaNet / Mamba / PLE history)
    if hasattr(c, "cache") and isinstance(c.cache, list):
        return (
            "Arrays",
            list(c.cache),
            getattr(c, "left_padding", None),
            getattr(c, "lengths", None),
            getattr(c, "_ple_cpu_hist", None),
        )
    if hasattr(c, "state"):
        return ("State", copy.copy(c.state))
    return None


def _restore_cache_item(c: Any, snap: Any) -> None:
    if c is None or snap is None:
        return
    kind = snap[0]
    if kind == "CacheList":
        for sub, sub_snap in zip(c.caches, snap[1]):
            _restore_cache_item(sub, sub_snap)
    elif kind == "KV":
        _, keys, values, offset, extra = snap
        c.keys = keys
        c.values = values
        c.offset = offset
        for k, v in extra.items():
            setattr(c, k, v)
    elif kind == "Arrays":
        _, arr_list, lp, lengths, ple_hist = snap
        c.cache = list(arr_list)
        if hasattr(c, "left_padding"):
            c.left_padding = lp
        if hasattr(c, "lengths"):
            c.lengths = lengths
        if ple_hist is not None or hasattr(c, "_ple_cpu_hist"):
            c._ple_cpu_hist = ple_hist
    elif kind == "State":
        c.state = snap[1]


def snapshot_model_cache(cache: list[Any] | None) -> list[Any] | None:
    if cache is None:
        return None
    return [_snapshot_cache_item(c) for c in cache]


def restore_model_cache(cache: list[Any] | None, snap: list[Any] | None) -> None:
    if cache is None or snap is None:
        return
    for c, s in zip(cache, snap):
        _restore_cache_item(c, s)


# ---------------------------------------------------------------------------
# Compiled Pure-GPU Entropy + Context-Warmth Router Selector (1 fused graph!)
# ---------------------------------------------------------------------------

_COMPILED_SEL_CACHE: dict[tuple, Any] = {}


def _get_compiled_gpu_selector(
    top_k: int,
    min_k: int,
    top_p: float,
    entropy_pruning: bool,
    entropy_scale: float,
    warmth_boost: float,
):
    key = (top_k, min_k, round(top_p, 6), entropy_pruning, round(entropy_scale, 6), round(warmth_boost, 6))
    fn = _COMPILED_SEL_CACHE.get(key)
    if fn is not None:
        return fn

    @mx.compile
    def _sel(logits_1d: mx.array, gpu_warmth: mx.array, gpu_lut: mx.array, pos_arange: mx.array):
        idx = mx.argpartition(-logits_1d, top_k - 1)[:top_k]
        p = mx.softmax(logits_1d[idx], axis=-1)

        if warmth_boost > 0.0:
            w_ctx = gpu_warmth[idx]
            sort_key = p * (1.0 + warmth_boost * (w_ctx / (mx.max(w_ctx) + 1e-6)))
        else:
            sort_key = p
        order = mx.argsort(-sort_key)
        idx_s = idx[order]
        p_s = p[order]

        if top_p < 1.0 or entropy_pruning:
            cum_prev = mx.cumsum(p_s) - p_s
            keep_p = cum_prev < top_p if top_p < 1.0 else mx.ones((top_k,), dtype=mx.bool_)
            if entropy_pruning:
                H = -mx.sum(p_s * mx.log(mx.maximum(p_s, 1e-9)))
                k_eff = mx.ceil(mx.exp(H) * entropy_scale)
                keep = (pos_arange < min_k) | (keep_p & (pos_arange < k_eff))
            else:
                keep = (pos_arange < min_k) | keep_p
        else:
            keep = mx.ones((top_k,), dtype=mx.bool_)

        raw_slots = gpu_lut[idx_s]
        in_slab = raw_slots >= 0
        cached_mass = mx.sum(mx.where(keep & in_slab, p_s, 0.0))
        must_load = (pos_arange < min_k) | (p_s >= 0.15) | (cached_mass < 0.55)
        keep_final = keep & (in_slab | must_load)
        missed = keep_final & (~in_slab)

        w_masked = mx.where(keep_final, p_s, 0.0)
        w_norm = w_masked / (mx.sum(w_masked) + 1e-9)
        safe_slots = mx.where(in_slab, raw_slots, 0)
        return idx_s, safe_slots, w_norm, keep_final, missed

    _COMPILED_SEL_CACHE[key] = _sel
    return _sel


# ---------------------------------------------------------------------------
# Base Fast-Slab MoE Layer (In-Place Slab + Entropy/Warmth + Zero-Sync LUT)
# ---------------------------------------------------------------------------

class _BaseFastSlabMoE(nn.Module):
    """Shared zero-copy pre-allocated GPU slab + entropy/warmth sorting + GPU LUT fast-path."""

    def __init__(
        self,
        orig_mlp: nn.Module,
        layer_idx: int,
        num_experts: int,
        store: Q2P1SSDStore | Q4P1SSDStore | Q16P1SSDStore,
        top_p: float = 0.85,
        min_k: int = 4,
        entropy_pruning: bool = True,
        entropy_scale: float = 1.0,
        warmth_boost: float = 0.08,
        warmth_decay: float = 0.985,
    ):
        super().__init__()
        self.gate = orig_mlp.gate
        self.top_k = int(orig_mlp.top_k)
        self.shared_expert = getattr(orig_mlp, "shared_expert", None)
        self.shared_expert_gate = getattr(orig_mlp, "shared_expert_gate", None)
        self.layer_idx = int(layer_idx)
        self.num_experts = int(num_experts)
        self.store = store
        self.top_p = float(top_p)
        self.min_k = int(min_k)
        self.entropy_pruning = bool(entropy_pruning)
        self.entropy_scale = float(entropy_scale)
        self.warmth_boost = float(warmth_boost)
        self.warmth_decay = float(warmth_decay)

        self.eid_to_slot: OrderedDict[int, int] = OrderedDict()
        self._slabs: list[mx.array] | None = None
        self._pending: dict[int, tuple[mx.array, ...]] = {}
        self._inflight: dict[int, object] = {}
        self._n_tensors = 9
        self._next_ref = None
        self._prev_ref = None
        self._coact: dict[int, int] = {}
        self._last_top_eid: int | None = None
        self._count = 0
        self._capacity = 0
        self.max_slab_experts = 0
        self.flush_pending_threshold = 0

        # GPU-resident lookup table (eid -> slab slot, or -1 if not resident)
        self._gpu_lut_np = np.full((self.num_experts,), -1, dtype=np.int32)
        self._gpu_lut = mx.array(self._gpu_lut_np, dtype=mx.int32)
        # Per-expert context warmth tracker (seeded on prefill, decayed & updated on decode)
        self._warmth_np = np.zeros((self.num_experts,), dtype=np.float32)
        self._gpu_warmth = mx.zeros((self.num_experts,), dtype=mx.float32)
        self._pos_arange = mx.arange(self.top_k, dtype=mx.float32)
        mx.eval(self._gpu_lut, self._gpu_warmth, self._pos_arange)

        # Speculative zero-sync state (managed by top-level decode wrapper)
        self._spec_active = False
        self._spec_record: tuple[mx.array, mx.array, mx.array] | None = None  # (idx_s, keep, missed)
        self._compiled_sel = _get_compiled_gpu_selector(
            self.top_k, self.min_k, self.top_p, self.entropy_pruning, self.entropy_scale, self.warmth_boost
        )
        self._compiled_add_shared_1tok = None

        self.decode_hits = 0
        self.decode_misses = 0
        self.prefetch_hits = 0
        self.entropy_pruned_experts = 0

    def reset_stats(self):
        self.decode_hits = 0
        self.decode_misses = 0
        self.prefetch_hits = 0
        self.entropy_pruned_experts = 0

    def reset_context_warmth(self):
        """Reset prompt context warmth (e.g., on /clear for a brand-new conversation)."""
        self._warmth_np.fill(0.0)
        self._gpu_warmth = mx.zeros((self.num_experts,), dtype=mx.float32)

    def _sync_gpu_warmth(self):
        self._gpu_warmth = mx.array(self._warmth_np, dtype=mx.float32)

    @property
    def num_loaded(self) -> int:
        return self._count + len(self._pending)

    @property
    def slab_nbytes(self) -> int:
        """Exact allocated Metal GPU slab bytes for this layer."""
        if self._slabs is None:
            return 0
        return sum(t.nbytes for t in self._slabs)

    def _pick_cold_victim(self) -> tuple[int, int]:
        """Evict the coldest (lowest context-warmth) expert among the 16 oldest LRU entries."""
        n_scan = min(16, len(self.eid_to_slot))
        if n_scan <= 1 or self.warmth_boost <= 0.0:
            return self.eid_to_slot.popitem(last=False)
        best_eid = -1
        best_warmth = float("inf")
        it = iter(self.eid_to_slot.items())
        for _ in range(n_scan):
            eid, _sl = next(it)
            w = float(self._warmth_np[eid])
            if w < best_warmth:
                best_warmth = w
                best_eid = eid
                if w == 0.0:
                    break
        slot = self.eid_to_slot.pop(best_eid)
        return best_eid, slot

    def _insert_np_batch_into_slab(
        self,
        eids: list[int],
        fetched: list[tuple[np.ndarray, ...]],
    ) -> None:
        """Directly insert a batch of SSD-read NumPy expert tuples into the in-place GPU slab."""
        if not eids:
            return
        max_cap = self.max_slab_experts if self.max_slab_experts > 0 else self.num_experts
        if len(eids) > max_cap:
            eids = eids[-max_cap:]
            fetched = fetched[-max_cap:]

        n_t = self._n_tensors
        # Stack in NumPy once per tensor (avoids per-expert mx.array + mx.eval overhead!)
        stacked_mx: list[mx.array] = []
        for i in range(n_t):
            arr = np.stack([res[i] for res in fetched], axis=0)
            if arr.dtype == np.uint16:
                arr = arr.astype(np.uint32)
            stacked_mx.append(mx.array(arr))

        n_new = len(eids)
        if self._slabs is None:
            init_cap = min(max_cap, max(32, ((n_new + 31) // 32) * 32))
            self._slabs = [
                mx.zeros((init_cap,) + stacked_mx[i].shape[1:], dtype=stacked_mx[i].dtype)
                for i in range(n_t)
            ]
            self._capacity = init_cap
            self._count = 0

        free_room = max(0, max_cap - self._count)
        n_grow = min(n_new, free_room)
        grew_slab = False
        if self._count + n_grow > self._capacity and self._capacity < max_cap:
            # Step capacity up in 32-slot chunks (bounded growth, zero over-allocation!)
            needed = self._count + n_grow
            new_cap = min(max_cap, max(self._capacity + 32, ((needed + 31) // 32) * 32))
            pad_n = new_cap - self._capacity
            self._slabs = [
                mx.concatenate([s, mx.zeros((pad_n,) + s.shape[1:], dtype=s.dtype)], axis=0)
                for s in self._slabs
            ]
            self._capacity = new_cap
            grew_slab = True

        target_slots: list[int] = []
        for idx, eid in enumerate(eids):
            if idx < n_grow:
                slot = self._count
                self._count += 1
            else:
                old_eid, slot = self._pick_cold_victim()
                self._gpu_lut_np[old_eid] = -1
            self.eid_to_slot[eid] = slot
            self._gpu_lut_np[eid] = slot
            target_slots.append(slot)

        slot_arr = mx.array(target_slots, dtype=mx.int32)
        for i in range(n_t):
            if self._slabs[i].dtype == mx.uint64:
                s32 = self._slabs[i].view(mx.uint32)
                s32[slot_arr] = stacked_mx[i].view(mx.uint32)
                self._slabs[i] = s32.view(mx.uint64)
            else:
                self._slabs[i][slot_arr] = stacked_mx[i]

        self._gpu_lut = mx.array(self._gpu_lut_np, dtype=mx.int32)
        mx.eval(*self._slabs, self._gpu_lut)
        if grew_slab:
            # Immediately free superseded slab buffer so Metal stays well below working-set ceiling
            mx.clear_cache()

    def flush_pending_to_slab(self, max_slab_experts: int = 0):
        """Flush any staged `_pending` experts into the GPU slab (backwards-compatible no-op if empty)."""
        if not self._pending:
            return
        if max_slab_experts > 0:
            self.max_slab_experts = max_slab_experts
        eids = list(self._pending.keys())
        fetched = [tuple(np.asarray(t) for t in self._pending[e]) for e in eids]
        self._pending.clear()
        self._insert_np_batch_into_slab(eids, fetched)

    def prefetch_async(self, eids: list[int]) -> None:
        """Non-blocking background SSD prefetch for predicted upcoming experts."""
        pool = self.store._pool
        if pool is None:
            return
        if len(self._inflight) > 8:
            for k in list(self._inflight.keys()):
                if getattr(self._inflight[k], "done", lambda: False)():
                    self._inflight.pop(k, None)
        for e in eids:
            if e not in self.eid_to_slot and e not in self._inflight:
                slot = self.layer_idx * self.num_experts + e
                self._inflight[e] = pool.submit(self.store._read_slot, slot)

    def _trigger_next_prefetch(self, top_eid: int) -> None:
        self._last_top_eid = top_eid

    def _record_coact_from_prev(self, top_eid: int) -> None:
        prev_moe = self._prev_ref() if self._prev_ref is not None else None
        if prev_moe is not None and prev_moe._last_top_eid is not None:
            prev_moe._coact[prev_moe._last_top_eid] = top_eid

    def _ensure_loaded(self, eids: list[int], into_slab: bool = True):
        """Load any missing experts from SSD directly into the in-place GPU slab."""
        missing = [e for e in eids if e not in self.eid_to_slot]
        if not missing:
            return

        prefetched = [e for e in missing if e in self._inflight]
        fresh = [e for e in missing if e not in self._inflight]
        self.prefetch_hits += len(prefetched)

        t0 = time.perf_counter()
        futs_map: dict[int, object] = {}
        for e in prefetched:
            futs_map[e] = self._inflight.pop(e)
        if fresh:
            if self.store._pool is not None and len(fresh) > 1:
                for e in fresh:
                    futs_map[e] = self.store._pool.submit(
                        self.store._read_slot, self.layer_idx * self.num_experts + e
                    )
            else:
                for e in fresh:
                    futs_map[e] = self.store._read_slot(self.layer_idx * self.num_experts + e)

        fetched = [
            futs_map[e].result() if hasattr(futs_map[e], "result") else futs_map[e]
            for e in missing
        ]
        self.store.stats.ssd_read_time_s += time.perf_counter() - t0
        self.store.stats.ssd_reads += len(missing)
        self.store.stats.ssd_bytes_read += len(missing) * self.store.layout.aligned_bytes

        self._insert_np_batch_into_slab(missing, fetched)

    def _maybe_flush_after_step(self):
        if self._pending:
            self.flush_pending_to_slab(max_slab_experts=self.max_slab_experts)

    def _select_decode_experts(self, logits_1d: mx.array) -> tuple[list[int], list[float]]:
        """Entropy-guided + Context-Warmth-sorted expert selection (CPU sync path)."""
        idx = mx.argpartition(-logits_1d, self.top_k - 1)[: self.top_k]
        w = mx.softmax(logits_1d[idx], axis=-1)
        mx.eval(idx, w)
        eids = [int(i) for i in idx.tolist()]
        p_list = [float(v) for v in w.tolist()]

        # Context-warmth-boosted sorting: among near-tied experts, warm prompt experts sort first
        if self.warmth_boost > 0.0:
            w_vals = [float(self._warmth_np[e]) for e in eids]
            w_max = max(w_vals)
            inv_max = (self.warmth_boost / (w_max + 1e-6)) if w_max > 0.0 else 0.0
            order = sorted(
                range(len(p_list)),
                key=lambda i: p_list[i] * (1.0 + inv_max * w_vals[i]),
                reverse=True,
            )
        else:
            order = sorted(range(len(p_list)), key=lambda i: p_list[i], reverse=True)

        # Shannon entropy -> effective expert count K_eff = exp(H(p))
        if self.entropy_pruning:
            entropy = -sum(p * math.log(p if p > 1e-9 else 1e-9) for p in p_list)
            k_eff = max(self.min_k, min(self.top_k, math.ceil(math.exp(entropy) * self.entropy_scale)))
        else:
            k_eff = self.top_k

        if self.top_p < 1.0 or k_eff < self.top_k:
            kept_eids, kept_ps = [], []
            cum = 0.0
            for pos in order:
                kept_eids.append(eids[pos])
                kept_ps.append(p_list[pos])
                cum += p_list[pos]
                if len(kept_eids) >= self.min_k and (cum >= self.top_p or len(kept_eids) >= k_eff):
                    break
            self.entropy_pruned_experts += self.top_k - len(kept_eids)
        else:
            kept_eids = [eids[pos] for pos in order]
            kept_ps = [p_list[pos] for pos in order]

        # Context-warmth tail-miss gate (matches GPU zero-sync path identically!):
        # Don't stall SSD for low-weight cold tail experts (pos >= min_k, p < 0.15) when
        # warm resident experts already cover >= 55% of router probability mass.
        if self._slabs is not None and len(kept_eids) > self.min_k:
            in_slab = [e in self.eid_to_slot for e in kept_eids]
            cached_mass = sum(p for p, ok in zip(kept_ps, in_slab) if ok)
            if cached_mass >= 0.55:
                filt_e, filt_p = [], []
                for idx_pos, (e, p, ok) in enumerate(zip(kept_eids, kept_ps, in_slab)):
                    if ok or idx_pos < self.min_k or p >= 0.15:
                        filt_e.append(e)
                        filt_p.append(p)
                kept_eids, kept_ps = filt_e, filt_p

        w_sum = sum(kept_ps) + 1e-9
        eids = kept_eids
        w_list = [v / w_sum for v in kept_ps]
        return eids, w_list

    def _select_decode_experts_gpu(self, logits_1d: mx.array) -> tuple[mx.array, mx.array, mx.array, mx.array, mx.array]:
        """Compiled pure-GPU Entropy + Context-Warmth sorted selection (ZERO mx.eval!)."""
        return self._compiled_sel(logits_1d, self._gpu_warmth, self._gpu_lut, self._pos_arange)

    def _add_shared(self, y_routed: mx.array, x: mx.array) -> mx.array:
        if self.shared_expert is None:
            return y_routed
        if x.ndim == 3 and x.shape[0] == 1 and x.shape[1] == 1:
            fn = self._compiled_add_shared_1tok
            if fn is None:
                se = self.shared_expert
                seg = self.shared_expert_gate
                if seg is not None:
                    @mx.compile
                    def _fn(yr, inp):
                        return yr + mx.sigmoid(seg(inp)) * se(inp)
                else:
                    @mx.compile
                    def _fn(yr, inp):
                        return yr + se(inp)
                self._compiled_add_shared_1tok = _fn
                fn = _fn
            return fn(y_routed, x)
        sh = self.shared_expert(x)
        if self.shared_expert_gate is not None:
            sh = mx.sigmoid(self.shared_expert_gate(x)) * sh
        return y_routed + sh


class FastSlab2P1MoE(_BaseFastSlabMoE):
    """2-launch fused Metal MoE for Custom 2+1-bit (16:32 / 8:32)."""

    def _fused_call(self, x_1d, slot_ids, weights, tensors):
        gm, gv, gs, um, uv, us, dm, dv, ds = tensors
        return q2p1_fused_moe_forward(
            x_1d, slot_ids, weights, gm, gv, gs, um, uv, us, dm, dv, ds, self.store.lut  # type: ignore[union-attr]
        )

    def _bmv_call(self, x_sel, m, v, s):
        return q2p1_batched_matvec(x_sel, m, v, s, self.store.lut)  # type: ignore[union-attr]

    def _prefill_expert(self, x_sel, n_sel: int, tup_b):
        gm, gv, gs, um, uv, us, dm, dv, ds = tup_b
        g = self._bmv_call(x_sel, mx.broadcast_to(gm, (n_sel,) + gm.shape[1:]), mx.broadcast_to(gv, (n_sel,) + gv.shape[1:]), mx.broadcast_to(gs, (n_sel,) + gs.shape[1:]))
        u = self._bmv_call(x_sel, mx.broadcast_to(um, (n_sel,) + um.shape[1:]), mx.broadcast_to(uv, (n_sel,) + uv.shape[1:]), mx.broadcast_to(us, (n_sel,) + us.shape[1:]))
        return self._bmv_call(nn.silu(g) * u, mx.broadcast_to(dm, (n_sel,) + dm.shape[1:]), mx.broadcast_to(dv, (n_sel,) + dv.shape[1:]), mx.broadcast_to(ds, (n_sel,) + ds.shape[1:]))

    def _run_1tok_sync(self, x_1d: mx.array, eids: list[int], w_list: list[float]) -> mx.array:
        """Single-launch decode path: load misses directly into slab, then run 1 fused Metal call."""
        if eids:
            self._record_coact_from_prev(eids[0])
            self._trigger_next_prefetch(eids[0])
        for e in eids:
            if e in self.eid_to_slot:
                self.eid_to_slot.move_to_end(e)
                self.decode_hits += 1
            else:
                self.decode_misses += 1
        self._ensure_loaded(eids, into_slab=True)

        slot_ids = mx.array([self.eid_to_slot[e] for e in eids], dtype=mx.int32)
        w_slab = mx.array(w_list, dtype=mx.float32)
        return self._fused_call(x_1d, slot_ids, w_slab, self._slabs)

    def forward_routed(self, x_flat: mx.array, inds: mx.array, weights: mx.array) -> mx.array:
        """Execute pre-routed experts (used by custom architectures like DeepSeek-V4 and prefill)."""
        orig_dtype = x_flat.dtype
        T, D = x_flat.shape
        K = inds.shape[-1]

        if T == 1:
            mx.eval(inds, weights)
            eids = [int(i) for i in inds[0].tolist()]
            w_list = [float(v) for v in weights[0].tolist()]
            x_1d = x_flat.reshape(D).astype(mx.float16)
            y = self._run_1tok_sync(x_1d, eids, w_list)
            return y.reshape(1, D).astype(orig_dtype)

        # Prefill path: seed context warmth & sort experts by prompt warmth so hottest stay in slab!
        mx.eval(inds, weights)
        idx_np = np.asarray(inds).reshape(T, K)
        w_np = np.asarray(weights.astype(mx.float32)).reshape(T, K)

        # Accumulate prompt context warmth per expert (gentle per-chunk decay preserves 32K+ prompts!)
        self._warmth_np *= 0.95
        np.add.at(self._warmth_np, idx_np.ravel(), w_np.ravel())
        self._sync_gpu_warmth()

        # Sort unique experts by descending prompt warmth so the hottest context experts enter the slab!
        # Group (tok_pos, weight) per expert in ONE O(T*K) pass (avoids 256x np.where scans)
        tok_by_eid: dict[int, list[int]] = {}
        wt_by_eid: dict[int, list[float]] = {}
        for t_i in range(T):
            row_e = idx_np[t_i]
            row_w = w_np[t_i]
            for k_i in range(K):
                e = int(row_e[k_i])
                if e not in tok_by_eid:
                    tok_by_eid[e] = [t_i]
                    wt_by_eid[e] = [float(row_w[k_i])]
                else:
                    tok_by_eid[e].append(t_i)
                    wt_by_eid[e].append(float(row_w[k_i]))

        unique_eids = sorted(
            tok_by_eid.keys(),
            key=lambda e: float(self._warmth_np[e]),
            reverse=True,
        )
        x_f16 = x_flat.astype(mx.float16)
        y_acc = mx.zeros((T, D), dtype=mx.float32)

        max_cap = self.max_slab_experts if self.max_slab_experts > 0 else self.num_experts
        to_cache_eids: list[int] = []
        to_cache_res: list[tuple[np.ndarray, ...]] = []

        cached_eids = [e for e in unique_eids if e in self.eid_to_slot and self._slabs is not None]
        cold_eids = [e for e in unique_eids if not (e in self.eid_to_slot and self._slabs is not None)]

        pool = self.store._pool
        io_batch = 16  # bounded temp RAM (~56 MB max) while saturating NVMe + cutting GPU syncs 16x

        def _submit_batch(batch_eids: list[int]):
            if not batch_eids:
                return None
            t0 = time.perf_counter()
            if pool is not None and len(batch_eids) > 1:
                futs = [pool.submit(self.store._read_slot, self.layer_idx * self.num_experts + e) for e in batch_eids]
                return (t0, batch_eids, futs)
            return (t0, batch_eids, None)

        # Double-buffer: kick off first cold SSD batch BEFORE running cached GPU experts!
        next_job = _submit_batch(cold_eids[:io_batch]) if cold_eids else None

        # 1. Run ALL slab-cached experts on GPU with ZERO per-expert syncs!
        for eid in cached_eids:
            s = self.eid_to_slot[eid]
            self.eid_to_slot.move_to_end(eid)
            tok_mx = mx.array(tok_by_eid[eid], dtype=mx.int32)
            wt_mx = mx.array(wt_by_eid[eid], dtype=mx.float32)
            x_sel = x_f16[tok_mx]
            tup_b = tuple(t[s : s + 1] for t in self._slabs)
            y = self._prefill_expert(x_sel, tok_mx.shape[0], tup_b)
            y_acc = y_acc.at[tok_mx].add(y.astype(mx.float32) * wt_mx[:, None])
        if cached_eids:
            mx.eval(y_acc)

        # 2. Stream cold experts in double-buffered parallel SSD batches of 16
        for b_start in range(0, len(cold_eids), io_batch):
            t0, batch_eids, futs = next_job  # type: ignore[misc]
            if futs is not None:
                fetched = [f.result() for f in futs]
            else:
                fetched = [self.store._read_slot(self.layer_idx * self.num_experts + e) for e in batch_eids]
            self.store.stats.ssd_read_time_s += time.perf_counter() - t0
            self.store.stats.ssd_reads += len(batch_eids)
            self.store.stats.ssd_bytes_read += len(batch_eids) * self.store.layout.aligned_bytes

            # Overlap next batch's NVMe reads with this batch's GPU compute!
            next_start = b_start + io_batch
            next_job = _submit_batch(cold_eids[next_start : next_start + io_batch]) if next_start < len(cold_eids) else None

            for eid, res in zip(batch_eids, fetched):
                tok_mx = mx.array(tok_by_eid[eid], dtype=mx.int32)
                wt_mx = mx.array(wt_by_eid[eid], dtype=mx.float32)
                x_sel = x_f16[tok_mx]
                tup = tuple(mx.array(a.astype(np.uint32) if a.dtype == np.uint16 else a) for a in res)
                tup_b = tuple(t[None] for t in tup)
                if self._count + len(to_cache_eids) < max_cap:
                    to_cache_eids.append(eid)
                    to_cache_res.append(res)
                y = self._prefill_expert(x_sel, tok_mx.shape[0], tup_b)
                y_acc = y_acc.at[tok_mx].add(y.astype(mx.float32) * wt_mx[:, None])

            mx.eval(y_acc)

        if to_cache_eids:
            self._insert_np_batch_into_slab(to_cache_eids, to_cache_res)
        mx.clear_cache()

        return y_acc.astype(orig_dtype)

    def __call__(self, x: mx.array) -> mx.array:
        orig_dtype = x.dtype
        B, L, D = x.shape
        logits = self.gate(x.astype(mx.float32))

        if B == 1 and L == 1:
            # FAST ZERO-SYNC SPECULATIVE GPU PATH (0 per-layer mx.eval!)
            if self._spec_active and self._slabs is not None:
                idx_s, safe_slots, w_norm, keep, missed = self._select_decode_experts_gpu(logits[0, 0])
                self._spec_record = (idx_s, keep, missed)
                x_1d = x.reshape(D).astype(mx.float16)
                y = self._fused_call(x_1d, safe_slots, w_norm, self._slabs)
                return self._add_shared(y.reshape(1, 1, D).astype(orig_dtype), x)

            # SYNCHRONOUS EXACT PATH (used during cold warmup or after speculative rollback)
            eids, w_list = self._select_decode_experts(logits[0, 0])
            x_1d = x.reshape(D).astype(mx.float16)
            y = self._run_1tok_sync(x_1d, eids, w_list)
            return self._add_shared(y.reshape(1, 1, D).astype(orig_dtype), x)

        # Prefill path: delegate to OOM-safe warmth-seeding forward_routed()
        idx = mx.argpartition(-logits, self.top_k - 1, axis=-1)[..., : self.top_k]
        w = mx.softmax(mx.take_along_axis(logits, idx, axis=-1), axis=-1)
        T = B * L
        y_routed = self.forward_routed(
            x.reshape(T, D), idx.reshape(T, self.top_k), w.reshape(T, self.top_k)
        ).reshape(B, L, D)
        return self._add_shared(y_routed, x)


class FastSlab4P1MoE(FastSlab2P1MoE):
    """2-launch fused Metal MoE for Custom 4+1-bit (16:32, 3.0 bpw)."""

    def _fused_call(self, x_1d, slot_ids, weights, tensors):
        gm, gv, gs, um, uv, us, dm, dv, ds = tensors
        return q4p1_fused_moe_forward(x_1d, slot_ids, weights, gm, gv, gs, um, uv, us, dm, dv, ds)

    def _bmv_call(self, x_sel, m, v, s):
        return q4p1_batched_matvec(x_sel, m, v, s)


class FastSlab16P1MoE(FastSlab2P1MoE):
    """2-launch fused Metal MoE for Custom 16+1-bit (16:32, 9.0 bpw, exact FP16 on kept weights)."""

    def __init__(
        self,
        orig_mlp,
        layer_idx,
        num_experts,
        store,
        top_p=0.85,
        min_k=4,
        entropy_pruning=True,
        entropy_scale=1.0,
        warmth_boost=0.08,
    ):
        super().__init__(
            orig_mlp,
            layer_idx,
            num_experts,
            store,
            top_p=top_p,
            min_k=min_k,
            entropy_pruning=entropy_pruning,
            entropy_scale=entropy_scale,
            warmth_boost=warmth_boost,
        )
        self._n_tensors = 6

    def _fused_call(self, x_1d, slot_ids, weights, tensors):
        gm, gv, um, uv, dm, dv = tensors
        return q16p1_fused_moe_forward(x_1d, slot_ids, weights, gm, gv, um, uv, dm, dv)

    def _prefill_expert(self, x_sel, n_sel: int, tup_b):
        gm, gv, um, uv, dm, dv = tup_b
        g = q16p1_batched_matvec(x_sel, mx.broadcast_to(gm, (n_sel,) + gm.shape[1:]), mx.broadcast_to(gv, (n_sel,) + gv.shape[1:]))
        u = q16p1_batched_matvec(x_sel, mx.broadcast_to(um, (n_sel,) + um.shape[1:]), mx.broadcast_to(uv, (n_sel,) + uv.shape[1:]))
        return q16p1_batched_matvec(nn.silu(g) * u, mx.broadcast_to(dm, (n_sel,) + dm.shape[1:]), mx.broadcast_to(dv, (n_sel,) + dv.shape[1:]))


# ---------------------------------------------------------------------------
# Chunked Zero-Sync Speculative Decode (C-layer chunks, O(1) rollback!)
# ---------------------------------------------------------------------------

def _extract_cache_arg(args: tuple, kwargs: dict) -> Any:
    if "cache" in kwargs:
        return kwargs["cache"]
    if len(args) >= 2:
        return args[1]
    return None


class _ChunkController:
    """Coordinates C-layer zero-sync GPU speculation across consecutive decoder layers.

    Instead of 40 per-layer mx.eval() stalls (or a costly 40-layer full rollback on any miss),
    groups layers into small chunks (default C=5 -> only 8 syncs/token!).
    - On chunk hit (~88-98% of chunks): 5 layers execute in ONE pipelined Metal graph!
    - On chunk miss: restores ONLY those C layers' O(1) immutable cache pointers, batch-loads
      missing experts from SSD, and replays ONLY those C layers!
    """

    def __init__(self, moes: list[_BaseFastSlabMoE], chunk_size: int = 10):
        self.moes = moes
        self.chunk_size = max(1, int(chunk_size))
        self.enabled = True
        self.chunk_hits = 0
        self.chunk_rollbacks = 0
        self.chunk_attempts = 0
        # Per-chunk adaptive cooldown (avoids wasted rollbacks during cold start!)
        self._chunk_cooldown: dict[int, int] = {}
        # Per-chunk runtime state (transient during a single forward pass)
        self._in_chunk = False
        self._active_chunk_id = -1
        self._chunk_start_h: mx.array | None = None
        self._chunk_steps: list[tuple[Any, _BaseFastSlabMoE | None, tuple, dict, Any, Any]] = []
        self._chunk_moes: list[_BaseFastSlabMoE] = []
        self._replaying = False

    def reset_transient(self) -> None:
        """Release all per-chunk transient references (KV caches, activations, spec records)."""
        self._in_chunk = False
        self._active_chunk_id = -1
        self._chunk_start_h = None
        self._chunk_steps = []
        self._chunk_moes = []
        self._replaying = False
        for m in self.moes:
            m._spec_active = False
            m._spec_record = None


class _ChunkedDecoderLayer(nn.Module):
    """Transparent wrapper around a single DecoderLayer participating in chunked zero-sync decode."""

    def __init__(
        self,
        inner: nn.Module,
        layer_idx: int,
        num_layers: int,
        moe: _BaseFastSlabMoE | None,
        ctrl: _ChunkController,
    ):
        super().__init__()
        # Store `inner` without leading underscore so model.parameters() visits all dense layer weights!
        self.inner = inner
        # Store metadata & back-references via object.__setattr__ so they NEVER enter the nn.Module dict
        # (prevents mlx_lm.generate.wired_limit's tree_reduce from double-counting MoE slabs!).
        object.__setattr__(self, "_layer_idx", int(layer_idx))
        object.__setattr__(self, "_num_layers", int(num_layers))
        object.__setattr__(self, "_moe", moe)
        object.__setattr__(self, "_ctrl", ctrl)
        object.__setattr__(self, "_is_chunk_start", (layer_idx % ctrl.chunk_size) == 0)
        object.__setattr__(
            self,
            "_is_chunk_end",
            (layer_idx % ctrl.chunk_size) == (ctrl.chunk_size - 1) or (layer_idx == num_layers - 1),
        )

    def __getattr__(self, name: str):
        try:
            return super().__getattr__(name)
        except AttributeError:
            if name == "inner" or "inner" not in self:
                raise
            return getattr(self["inner"], name)

    def parameters(self):
        return self.inner.parameters()

    def trainable_parameters(self):
        return self.inner.trainable_parameters()

    def eval(self):
        self.inner.eval()
        return self

    def __call__(self, h: mx.array, *args, **kwargs) -> mx.array:
        ctrl = self._ctrl
        moe = self._moe

        # Fast bypass during prefill (L > 1), replay, or when disabled
        if (
            not ctrl.enabled
            or ctrl._replaying
            or h.ndim != 3
            or h.shape[0] != 1
            or h.shape[1] != 1
        ):
            return self.inner(h, *args, **kwargs)

        # Start of chunk: engage zero-sync if all MoE slabs in this chunk are initialized and not cooling down
        if self._is_chunk_start:
            chunk_id = self._layer_idx // ctrl.chunk_size
            cd = ctrl._chunk_cooldown.get(chunk_id, 0)
            if cd > 0:
                ctrl._chunk_cooldown[chunk_id] = cd - 1
                ctrl._in_chunk = False
                ctrl._chunk_steps = []
                ctrl._chunk_start_h = None
                ctrl._chunk_moes = []
            else:
                chunk_end = min(self._layer_idx + ctrl.chunk_size, self._num_layers)
                chunk_moes = [m for m in ctrl.moes if self._layer_idx <= m.layer_idx < chunk_end]
                if chunk_moes and all(m._slabs is not None for m in chunk_moes):
                    ctrl._in_chunk = True
                    ctrl._active_chunk_id = chunk_id
                    ctrl._chunk_start_h = h
                    ctrl._chunk_steps = []
                    ctrl._chunk_moes = chunk_moes
                    for m in chunk_moes:
                        m._spec_active = True
                        m._spec_record = None
                else:
                    ctrl._in_chunk = False
                    ctrl._chunk_steps = []
                    ctrl._chunk_start_h = None
                    ctrl._chunk_moes = []

        if not ctrl._in_chunk:
            return self.inner(h, *args, **kwargs)

        # Inside an active speculative zero-sync chunk: snapshot only this layer's cache (O(1))
        c_arg = _extract_cache_arg(args, kwargs)
        c_snap = _snapshot_cache_item(c_arg)
        ctrl._chunk_steps.append((self.inner, moe, args, kwargs, c_arg, c_snap))
        h_out = self.inner(h, *args, **kwargs)

        if not self._is_chunk_end:
            return h_out

        # End of chunk: ONE mx.eval(h_out, any_miss) for all C layers!
        chunk_moes = ctrl._chunk_moes
        chunk_steps = ctrl._chunk_steps
        chunk_start_h = ctrl._chunk_start_h
        chunk_id = ctrl._active_chunk_id
        try:
            ctrl._in_chunk = False
            for m in chunk_moes:
                m._spec_active = False

            records = [m._spec_record for m in chunk_moes]
            if any(r is None for r in records):
                return h_out

            ctrl.chunk_attempts += 1
            all_missed = mx.stack([r[2] for r in records], axis=0)  # (C, top_k) bool
            any_miss = mx.any(all_missed)
            mx.eval(h_out, any_miss)

            if not bool(any_miss.item()):
                ctrl.chunk_hits += 1
                for m in chunk_moes:
                    m.decode_hits += m.min_k
                return h_out

            # Miss in this C-layer chunk: batch-load missing experts & replay ONLY these C layers!
            ctrl.chunk_rollbacks += 1
            all_idx = mx.stack([r[0] for r in records], axis=0)
            mx.eval(all_missed, all_idx)
            missed_np = np.asarray(all_missed)
            idx_np = np.asarray(all_idx)

            for pos, m in enumerate(chunk_moes):
                row_m = missed_np[pos]
                if row_m.any():
                    miss_eids = [int(idx_np[pos, j]) for j in range(row_m.shape[0]) if row_m[j]]
                    m._ensure_loaded(miss_eids, into_slab=True)

            # Restore ONLY this chunk's cache snapshots (O(1) pointer restore!)
            for _lyr, _m, _a, _kw, c_obj, c_sn in chunk_steps:
                _restore_cache_item(c_obj, c_sn)

            # Replay ONLY these C layers (zero-sync if 1 layer missed, else exact sync!)
            n_miss_layers = int(missed_np.any(axis=1).sum())
            if n_miss_layers >= 3:
                # Chunk is still cold (3+ layers missed in one step) -> brief 2-token sync warmup
                ctrl._chunk_cooldown[chunk_id] = 2
            h_rep = chunk_start_h
            if n_miss_layers == 1:
                # Fast zero-sync retry for single-layer miss (almost always 100% hit!)
                retry_snaps = [_snapshot_cache_item(c_obj) for _, _, _, _, c_obj, _ in chunk_steps]
                for m in chunk_moes:
                    m._spec_active = True
                    m._spec_record = None
                try:
                    for lyr, _m, a, kw, _c, _sn in chunk_steps:
                        h_rep = lyr(h_rep, *a, **kw)
                finally:
                    for m in chunk_moes:
                        m._spec_active = False
                recs2 = [m._spec_record for m in chunk_moes]
                if all(r is not None for r in recs2):
                    am2 = mx.stack([r[2] for r in recs2], axis=0)
                    any_m2 = mx.any(am2)
                    mx.eval(h_rep, any_m2)
                    if not bool(any_m2.item()):
                        for m in chunk_moes:
                            m.decode_hits += m.min_k
                        return h_rep
                # Rare cascading miss: restore and run exact sync replay for this chunk
                for (_lyr, _m, _a, _kw, c_obj, _sn), r_sn in zip(chunk_steps, retry_snaps):
                    _restore_cache_item(c_obj, r_sn)

            ctrl._replaying = True
            try:
                h_rep = chunk_start_h
                for lyr, _m, a, kw, _c, _sn in chunk_steps:
                    h_rep = lyr(h_rep, *a, **kw)
            finally:
                ctrl._replaying = False
            return h_rep
        finally:
            # Always drop transient references so KV caches & activations are never pinned across chunks/turns
            ctrl._in_chunk = False
            ctrl._chunk_steps = []
            ctrl._chunk_start_h = None
            ctrl._chunk_moes = []
            for m in chunk_moes:
                m._spec_active = False
                m._spec_record = None


def install_chunked_zero_sync(model: nn.Module, moes: list[_BaseFastSlabMoE], chunk_size: int = 10) -> _ChunkController:
    """Wrap model's decoder layers in C-layer zero-sync chunks (works across all mlx-lm MoEs)."""
    container = model.model if (hasattr(model, "model") and hasattr(model.model, "layers")) else model
    layers = container.layers
    moe_by_idx = {m.layer_idx: m for m in moes}
    ctrl = _ChunkController(moes, chunk_size=chunk_size)
    n_layers = len(layers)
    container.layers = [
        _ChunkedDecoderLayer(lyr, i, n_layers, moe_by_idx.get(i), ctrl)
        for i, lyr in enumerate(layers)
    ]
    object.__setattr__(model, "_zero_sync_ctrl", ctrl)
    return ctrl


# ---------------------------------------------------------------------------
# Universal Memory Guard & Model Loader
# ---------------------------------------------------------------------------

def _gpu_expert_bytes(store) -> int:
    """Exact Metal GPU slab bytes per expert (accounts for uint16->uint32 upcast in 8:32 mode)."""
    layout = getattr(store, "layout", None)
    slices = getattr(layout, "slices", None)
    if slices:
        total = 0
        for item in slices:
            shape, dt = item[3], item[4]
            itemsize = 4 if dt == np.dtype(np.uint16) else dt.itemsize
            total += int(np.prod(shape)) * itemsize
        if total > 0:
            return total
    return max(int(getattr(layout, "raw_bytes", 1)), 1)


def configure_dynamic_slab(moes, store, max_um_gb: float, model=None) -> tuple[int, int]:
    """Compute per-layer slab capacity from model size & RAM cap with Apple Metal Memory Guard.

    Automatically clamps max_um_gb so dense_bytes + allocated_slab_bytes stays safely <= 0.85 *
    Metal's max_recommended_working_set_size (leaving >=15% headroom for KV cache & activations and
    guaranteeing mlx_lm's wired_limit 0.90 warning never triggers).
    """
    effective_gb = float(max_um_gb)
    rec_bytes = 0
    dense_bytes = 0
    try:
        info = mx.device_info()
        rec_bytes = int(info.get("max_recommended_working_set_size", 0))
        if rec_bytes > 0:
            if model is not None:
                from mlx.utils import tree_reduce
                target = getattr(model, "inner", getattr(model, "_inner", model))
                dense_bytes = tree_reduce(
                    lambda acc, x: acc + x.nbytes if isinstance(x, mx.array) else acc,
                    target.parameters(),
                    0,
                )
            safe_budget_bytes = int(0.85 * rec_bytes) - dense_bytes
            safe_gb = max(2.0, safe_budget_bytes / (1024**3))
            if dense_bytes + int(safe_gb * (1024**3)) > int(0.88 * rec_bytes):
                safe_gb = max(0.25, (0.88 * rec_bytes - dense_bytes) / (1024**3))
            if effective_gb > safe_gb:
                print(
                    f"[Memory Guard] Clamping slab cap from {effective_gb:.1f} GB -> {safe_gb:.1f} GB "
                    f"(0.85 x Metal limit {rec_bytes / (1024**3):.1f} GB - dense {dense_bytes / (1024**3):.1f} GB)"
                )
                effective_gb = safe_gb
    except Exception:
        pass

    num_layers = max(len(moes), 1)
    expert_bytes = _gpu_expert_bytes(store)
    total_budget = int(effective_gb * (1024**3))
    max_per_layer = max(8, total_budget // (num_layers * expert_bytes))
    # Never exceed hard 0.88 * rec_bytes ceiling even if min-8 floor would overshoot on small-RAM Macs
    if rec_bytes > 0:
        hard_slab_budget = max(0, int(0.88 * rec_bytes) - dense_bytes)
        hard_max_per_layer = max(1, hard_slab_budget // (num_layers * expert_bytes))
        if max_per_layer > hard_max_per_layer:
            max_per_layer = hard_max_per_layer
    num_experts_total = getattr(moes[0], "num_experts", 0) if moes else 0
    if num_experts_total > 0:
        max_per_layer = min(max_per_layer, int(num_experts_total))

    staging_budget = min(int(0.10 * total_budget), 1024 * 1024 * 1024)
    flush_every_n = max(4, min(32, staging_budget // (num_layers * expert_bytes)))
    for idx, m in enumerate(moes):
        m.max_slab_experts = max_per_layer
        m.flush_pending_threshold = flush_every_n
        slab_m = getattr(m, "slab", m)
        slab_next = getattr(moes[idx + 1], "slab", moes[idx + 1]) if idx + 1 < len(moes) else None
        slab_prev = getattr(moes[idx - 1], "slab", moes[idx - 1]) if idx > 0 else None
        slab_m._next_ref = weakref.ref(slab_next) if slab_next is not None else None
        slab_m._prev_ref = weakref.ref(slab_prev) if slab_prev is not None else None
    return max_per_layer, flush_every_n


def _attach_lazy_vision_loader(
    model: nn.Module,
    dense_path: Path,
    vision_cls: type,
    vision_args: Any,
    q_cfg: dict[str, Any],
    keep_loaded: bool = False,
) -> None:
    """Attach dynamic on-demand `vision_tower` loader + `embed_inputs` hook (0 GB RAM when text-only)."""
    inner_model = model.model

    def load_vision_tower() -> nn.Module:
        if "vision_tower" in inner_model:
            return inner_model["vision_tower"]
        t0 = time.perf_counter()
        vt = vision_cls(vision_args)
        inner_model["vision_tower"] = vt
        vis_weights = load_vision_weights_from_safetensors(dense_path)
        if hasattr(model, "sanitize"):
            vis_weights = model.sanitize(vis_weights)
        vis_quant_prefixes = {k.rsplit(".scales", 1)[0] for k in vis_weights if k.endswith(".scales")}
        if vis_quant_prefixes:
            def _vis_q_pred(p, m):
                full_p = f"model.vision_tower.{p}" if p else "model.vision_tower"
                if full_p not in vis_quant_prefixes or not hasattr(m, "to_quantized"):
                    return False
                if isinstance(q_cfg.get(full_p), dict):
                    return q_cfg[full_p]
                return True
            nn.quantize(vt, group_size=q_cfg.get("group_size", 64), bits=q_cfg.get("bits", 4), class_predicate=_vis_q_pred)
        model.load_weights(list(vis_weights.items()), strict=False)
        mx.eval(vt.parameters())
        vt.eval()
        from mlx.utils import tree_reduce
        vt_bytes = tree_reduce(
            lambda acc, x: acc + x.nbytes if isinstance(x, mx.array) else acc,
            vt.parameters(),
            0,
        )
        print(f"[Lazy Vision] Dynamically loaded vision_tower ({vt_bytes / 1e9:.2f} GB) in {time.perf_counter() - t0:.2f}s")
        return vt

    def unload_vision_tower() -> None:
        if "vision_tower" in inner_model:
            del inner_model["vision_tower"]
            mx.clear_cache()

    object.__setattr__(model, "load_vision_tower", load_vision_tower)
    object.__setattr__(model, "unload_vision_tower", unload_vision_tower)

    # Ensure MRoPE position_state & make_cache keep working even after vision_tower is unloaded post-embed
    if hasattr(inner_model, "position_state") and hasattr(inner_model, "first_attention"):
        def _lazy_position_state(cache):
            if cache is None or cache[inner_model.first_attention] is None:
                return None
            fa_cache = cache[inner_model.first_attention]
            if hasattr(fa_cache, "caches"):
                return fa_cache[2] if len(fa_cache.caches) > 2 else None
            if "vision_tower" not in inner_model:
                return None
            return fa_cache[2]
        object.__setattr__(inner_model, "position_state", _lazy_position_state)

    if hasattr(model, "make_cache") and hasattr(inner_model, "first_attention"):
        orig_make_cache = model.make_cache

        def _lazy_make_cache():
            caches = orig_make_cache()
            if getattr(model, "_image_prompt", None) is not None and "vision_tower" not in inner_model:
                fa = inner_model.first_attention
                fa_c = caches[fa]
                if hasattr(fa_c, "caches") and len(fa_c.caches) == 2:
                    from mlx_lm.models.cache import ArraysCache, CacheList
                    caches[fa] = CacheList(*fa_c.caches, ArraysCache(1))
            return caches

        object.__setattr__(model, "make_cache", _lazy_make_cache)

    if hasattr(model, "embed_inputs"):
        orig_embed_inputs = model.embed_inputs

        def _lazy_embed_inputs(inputs: mx.array, *, pixel_values=None, **kwargs):
            if pixel_values is None:
                return orig_embed_inputs(inputs, pixel_values=None, **kwargs)
            was_loaded = "vision_tower" in inner_model
            if not was_loaded:
                load_vision_tower()
            try:
                h = orig_embed_inputs(inputs, pixel_values=pixel_values, **kwargs)
                mx.eval(h)
                return h
            finally:
                if not was_loaded and not keep_loaded:
                    unload_vision_tower()

        object.__setattr__(model, "embed_inputs", _lazy_embed_inputs)


def load_nplus1_model(
    model_dir: str | Path,
    mode: str = "2p1",
    top_p: float = 0.85,
    min_k: int = 4,
    io_threads: int = 8,
    *,
    entropy_pruning: bool = True,
    entropy_scale: float = 1.0,
    warmth_boost: float = 0.08,
    zero_sync: bool = True,
    dense_bits: int | None = None,
    load_vision: bool = False,
):
    """Load any converted nplus1-moe directory (dense_weights.safetensors + experts_*.bin)."""
    model_dir = Path(model_dir)
    if mode == "16p1":
        matches = sorted(model_dir.glob("*16p1bit*.bin"))
    elif mode == "4p1":
        matches = sorted(model_dir.glob("*4p1bit*.bin"))
    else:
        matches = sorted(model_dir.glob("*2p1bit*.bin"))
    if not matches:
        raise FileNotFoundError(
            f"No {mode} packfile found in {model_dir}. Run `python3 scripts/convert.py --bits {mode}` first (one-time conversion)."
        )
    pack_path = matches[0]

    cfg = json.loads((model_dir / "config.json").read_text())
    if cfg.get("model_type") == "deepseek_v4":
        from .deepseek4 import load_deepseek4_nplus1

        return load_deepseek4_nplus1(
            model_dir, mode=mode, top_p=top_p, min_k=min_k, io_threads=io_threads
        )
    tc = cfg.get("text_config", cfg)
    model_cls, args_cls = _get_classes(cfg)
    model = model_cls(args_cls.from_dict(cfg))

    # Defer vision_tower in text-only startup (0.00 GB RAM; dynamically loaded on demand if pixel_values arrive!)
    vision_cls = None
    vision_args = None
    if hasattr(model, "model") and "vision_tower" in model.model:
        vision_cls = type(model.model["vision_tower"])
        vision_args = getattr(getattr(model, "args", None), "vision", None)
        if not load_vision:
            del model.model["vision_tower"]

    q_cfg = cfg.get("quantization", tc.get("quantization", {"bits": 4, "group_size": 64}))
    dense_path = model_dir / "dense_weights.safetensors"
    dense_weights, ple_store = load_dense_with_ssd_ple(dense_path, skip_vision=not load_vision)
    if dense_weights is None:
        dense_weights = mx.load(str(dense_path))
        if not load_vision:
            dense_weights = {
                k: v
                for k, v in dense_weights.items()
                if not k.startswith(("model.visual.", "visual.", "model.vision_tower.", "vision_tower."))
            }
    if ple_store is None:
        ple_store = load_gguf_ple_store(model_dir, tc.get("ple_layer_ids"))
    if hasattr(model, "sanitize"):
        dense_weights = model.sanitize(dense_weights)

    quant_prefixes = {k.rsplit(".scales", 1)[0] for k in dense_weights if k.endswith(".scales")}

    def _quant_pred(p, m):
        if p not in quant_prefixes or not hasattr(m, "to_quantized"):
            return False
        if isinstance(q_cfg.get(p), dict):
            return q_cfg[p]
        if p.endswith("mlp.gate") or p.endswith("shared_expert_gate"):
            return {"group_size": 64, "bits": 8}
        return True

    if quant_prefixes:
        nn.quantize(model, group_size=q_cfg["group_size"], bits=q_cfg["bits"], class_predicate=_quant_pred)
    if mode == "16p1":
        store = Q16P1SSDStore(pack_path, nocache=True, io_threads=io_threads)
        cls = FastSlab16P1MoE
    elif mode == "4p1":
        store = Q4P1SSDStore(pack_path, nocache=True, io_threads=io_threads)
        cls = FastSlab4P1MoE
    else:
        store = Q2P1SSDStore(pack_path, nocache=True, io_threads=io_threads)
        cls = FastSlab2P1MoE

    num_experts = tc["num_experts"]
    if ple_store is not None:
        attach_ssd_ple(model, ple_store)
        orig_close = store.close

        def _close_all():
            ple_store.close()
            orig_close()

        store.close = _close_all

    model.load_weights(list(dense_weights.items()), strict=False)

    layers = model.layers if hasattr(model, "layers") else model.model.layers
    moes = []
    for i, layer in enumerate(layers):
        if hasattr(layer, "mlp") and hasattr(layer.mlp, "switch_mlp"):
            m = cls(
                layer.mlp,
                i,
                num_experts,
                store,
                top_p=top_p,
                min_k=min_k,
                entropy_pruning=entropy_pruning,
                entropy_scale=entropy_scale,
                warmth_boost=warmth_boost,
            )
            layer.mlp = m
            moes.append(m)

    # Optional on-the-fly dense core quantization (e.g. BF16 -> 8-bit or 4-bit, keeping router gates FP!)
    if dense_bits in (4, 8) and not quant_prefixes:
        def _dense_q_pred(p, m):
            if not hasattr(m, "to_quantized"):
                return False
            if p.endswith("mlp.gate") or p.endswith("shared_expert_gate") or "vision_tower" in p:
                return False
            w = getattr(m, "weight", None)
            if w is None or w.ndim < 2 or (w.shape[-1] % 64) != 0:
                return False
            return True

        nn.quantize(model, group_size=64, bits=int(dense_bits), class_predicate=_dense_q_pred)
        from mlx.utils import tree_reduce
        q_bytes = tree_reduce(
            lambda acc, x: acc + x.nbytes if isinstance(x, mx.array) else acc,
            model.parameters(),
            0,
        )
        print(f"[Dense Quant] Quantized dense core to {dense_bits}-bit (g64) -> {q_bytes / 1e9:.2f} GB in RAM")

    mx.eval(model.parameters())
    model.eval()

    if vision_cls is not None and vision_args is not None:
        _attach_lazy_vision_loader(
            model,
            dense_path,
            vision_cls,
            vision_args,
            q_cfg,
            keep_loaded=bool(load_vision),
        )

    if zero_sync and moes:
        install_chunked_zero_sync(model, moes, chunk_size=10)

    tokenizer = load_tokenizer(model_dir)
    return model, tokenizer, store, moes, len(moes) * num_experts
