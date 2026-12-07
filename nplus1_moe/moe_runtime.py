"""Zero-Copy Contiguous GPU Slab + Required-Pattern-Only SSD Runtime for 2+1-bit & 4+1-bit MoE."""

from __future__ import annotations

from collections import OrderedDict
import json
import time
import weakref
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn
import numpy as np
from mlx_lm.tokenizer_utils import load as load_tokenizer
from mlx_lm.utils import _get_classes

from .q2p1 import Q2P1SSDStore, q2p1_batched_matvec, q2p1_fused_moe_forward
from .q4p1 import Q4P1SSDStore, q4p1_batched_matvec, q4p1_fused_moe_forward
from .q16p1 import Q16P1SSDStore, q16p1_batched_matvec, q16p1_fused_moe_forward
from .ssd_ple import attach_ssd_ple, load_dense_with_ssd_ple


class _BaseFastSlabMoE(nn.Module):
    """Shared zero-copy contiguous GPU slab + dynamic top-p expert pruning + RAM cap."""

    def __init__(
        self,
        orig_mlp: nn.Module,
        layer_idx: int,
        num_experts: int,
        store: Q2P1SSDStore | Q4P1SSDStore,
        top_p: float = 0.85,
        min_k: int = 4,
    ):
        super().__init__()
        self.gate = orig_mlp.gate
        self.top_k = orig_mlp.top_k
        self.shared_expert = getattr(orig_mlp, "shared_expert", None)
        self.shared_expert_gate = getattr(orig_mlp, "shared_expert_gate", None)
        self.layer_idx = layer_idx
        self.num_experts = num_experts
        self.store = store
        self.top_p = top_p
        self.min_k = min_k

        self.eid_to_slot: OrderedDict[int, int] = OrderedDict()
        self._slabs: list[mx.array] | None = None
        self._pending: dict[int, tuple[mx.array, ...]] = {}
        self._inflight: dict[int, object] = {}
        self._n_tensors = 9
        self._next_ref = None
        self._prev_ref = None
        self._coact: dict[int, int] = {}  # layer L top-eid -> predicted layer L+1 top-eid (CPU, zero GPU sync)
        self._last_top_eid: int | None = None
        self._count = 0
        self.max_slab_experts = 0
        self.flush_pending_threshold = 0

        self.decode_hits = 0
        self.decode_misses = 0
        self.prefetch_hits = 0

    def reset_stats(self):
        self.decode_hits = 0
        self.decode_misses = 0
        self.prefetch_hits = 0

    @property
    def num_loaded(self) -> int:
        return self._count + len(self._pending)

    def flush_pending_to_slab(self, max_slab_experts: int = 0):
        """Promote pending experts into the contiguous GPU slab using true O(1) LRU in-place slot replacement."""
        if not self._pending:
            return
        if max_slab_experts <= 0:
            max_slab_experts = self.max_slab_experts

        eids = list(self._pending.keys())
        # Cap batch to max_slab_experts (keep most recent)
        if max_slab_experts > 0 and len(eids) > max_slab_experts:
            eids = eids[-max_slab_experts:]

        if self._slabs is None:
            new_tensors = [mx.stack([self._pending[e][i] for e in eids], axis=0) for i in range(self._n_tensors)]
            self._slabs = new_tensors
            for idx, eid in enumerate(eids):
                self.eid_to_slot[eid] = idx
            self._count = len(eids)
            self._pending.clear()
            mx.eval(*self._slabs)
            return

        # How many free slots can we grow before hitting max_slab_experts?
        free_room = max(0, max_slab_experts - self._count) if max_slab_experts > 0 else len(eids)
        grow_eids = eids[:free_room]
        repl_eids = eids[free_room:]

        if grow_eids:
            start = self._count
            grow_t = [mx.stack([self._pending[e][i] for e in grow_eids], axis=0) for i in range(self._n_tensors)]
            self._slabs = [mx.concatenate([old, new], axis=0) for old, new in zip(self._slabs, grow_t)]
            for offset, eid in enumerate(grow_eids):
                self.eid_to_slot[eid] = start + offset
            self._count += len(grow_eids)

        if repl_eids:
            # Evict the true Least-Recently-Used slots and overwrite them in-place!
            victim_slots = []
            for eid in repl_eids:
                _old_eid, slot = self.eid_to_slot.popitem(last=False)
                self.eid_to_slot[eid] = slot
                victim_slots.append(slot)
            slot_arr = mx.array(victim_slots, dtype=mx.int32)
            for i in range(self._n_tensors):
                upd = mx.stack([self._pending[e][i] for e in repl_eids], axis=0)
                if self._slabs[i].dtype == mx.uint64:
                    s32 = self._slabs[i].view(mx.uint32)
                    s32[slot_arr] = upd.view(mx.uint32)
                    self._slabs[i] = s32.view(mx.uint64)
                else:
                    self._slabs[i][slot_arr] = upd

        self._pending.clear()
        mx.eval(*self._slabs)

    def prefetch_async(self, eids: list[int]) -> None:
        """Non-blocking background SSD prefetch for predicted upcoming experts."""
        pool = self.store._pool
        if pool is None:
            return
        # Prune stale completed futures if previous predictions weren't used
        if len(self._inflight) > 8:
            for k in list(self._inflight.keys()):
                if getattr(self._inflight[k], "done", lambda: False)():
                    self._inflight.pop(k, None)
        for e in eids:
            if e not in self.eid_to_slot and e not in self._pending and e not in self._inflight:
                slot = self.layer_idx * self.num_experts + e
                self._inflight[e] = pool.submit(self.store._read_slot, slot)

    def _trigger_next_prefetch(self, top_eid: int) -> None:
        """Record top expert for diagnostics; speculative prefetch stays off when NVMe is saturated."""
        self._last_top_eid = top_eid

    def _record_coact_from_prev(self, top_eid: int) -> None:
        prev_moe = self._prev_ref() if self._prev_ref is not None else None
        if prev_moe is not None and prev_moe._last_top_eid is not None:
            prev_moe._coact[prev_moe._last_top_eid] = top_eid

    def _ensure_loaded(self, eids: list[int], into_slab: bool = False):
        missing = [e for e in eids if e not in self.eid_to_slot and e not in self._pending]
        if not missing:
            return

        # Separate experts already being prefetched in background vs brand-new misses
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
                    futs_map[e] = self.store._pool.submit(self.store._read_slot, self.layer_idx * self.num_experts + e)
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

        for eid, res in zip(missing, fetched):
            tup = tuple(mx.array(a.astype(np.uint32) if a.dtype == np.uint16 else a) for a in res)
            mx.eval(*tup)
            self._pending[eid] = tup

        if into_slab:
            self.flush_pending_to_slab(max_slab_experts=self.max_slab_experts)

    def _maybe_flush_after_step(self):
        if self.flush_pending_threshold > 0 and len(self._pending) >= self.flush_pending_threshold:
            self.flush_pending_to_slab(max_slab_experts=self.max_slab_experts)
            mx.clear_cache()

    def _select_decode_experts(self, logits_1d: mx.array) -> tuple[list[int], list[float]]:
        idx = mx.argpartition(-logits_1d, self.top_k - 1)[: self.top_k]
        w = mx.softmax(logits_1d[idx], axis=-1)
        mx.eval(idx, w)
        eids = [int(i) for i in idx.tolist()]
        w_list = w.tolist()

        if self.top_p < 1.0:
            order = sorted(range(len(w_list)), key=lambda i: w_list[i], reverse=True)
            kept_eids, kept_ws = [], []
            cum = 0.0
            for pos in order:
                kept_eids.append(eids[pos])
                kept_ws.append(float(w_list[pos]))
                cum += float(w_list[pos])
                if len(kept_eids) >= self.min_k and cum >= self.top_p:
                    break
            w_sum = sum(kept_ws) + 1e-9
            eids = kept_eids
            w_list = [v / w_sum for v in kept_ws]
        return eids, w_list

    def _add_shared(self, y_routed: mx.array, x: mx.array) -> mx.array:
        if self.shared_expert is None:
            return y_routed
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

    def forward_routed(self, x_flat: mx.array, inds: mx.array, weights: mx.array) -> mx.array:
        """Execute pre-routed experts (used by custom architectures like DeepSeek-V4)."""
        orig_dtype = x_flat.dtype
        T, D = x_flat.shape
        K = inds.shape[-1]
        mx.eval(inds, weights)

        if T == 1:
            eids = [int(i) for i in inds[0].tolist()]
            w_list = [float(v) for v in weights[0].tolist()]
            if eids:
                self._record_coact_from_prev(eids[0])
                self._trigger_next_prefetch(eids[0])
            for e in eids:
                if e in self.eid_to_slot:
                    self.eid_to_slot.move_to_end(e)
                    self.decode_hits += 1
                elif e in self._pending:
                    self.decode_hits += 1
                else:
                    self.decode_misses += 1
            self._ensure_loaded(eids, into_slab=False)

            slab_eids = [e for e in eids if e in self.eid_to_slot]
            pend_eids = [e for e in eids if e not in self.eid_to_slot]
            w_map = dict(zip(eids, w_list))
            x_1d = x_flat.reshape(D).astype(mx.float16)
            y_total = mx.zeros((D,), dtype=mx.float32)

            if slab_eids and self._slabs is not None:
                slot_ids = mx.array([self.eid_to_slot[e] for e in slab_eids], dtype=mx.int32)
                w_slab = mx.array([w_map[e] for e in slab_eids], dtype=mx.float32)
                y_total = y_total + self._fused_call(x_1d, slot_ids, w_slab, self._slabs).astype(mx.float32)

            if pend_eids:
                Kp = len(pend_eids)
                pend_t = [mx.stack([self._pending[e][i] for e in pend_eids], axis=0) for i in range(self._n_tensors)]
                y_total = y_total + self._fused_call(
                    x_1d,
                    mx.arange(Kp, dtype=mx.int32),
                    mx.array([w_map[e] for e in pend_eids], dtype=mx.float32),
                    pend_t,
                ).astype(mx.float32)

            out = y_total.reshape(1, D).astype(orig_dtype)
            if self.flush_pending_threshold > 0 and len(self._pending) >= self.flush_pending_threshold:
                mx.eval(out)
                self._maybe_flush_after_step()
            return out

        # Prefill path: stream each unique expert without exceeding max_slab_experts!
        idx_np = np.asarray(inds).reshape(T, K)
        unique_eids = sorted({int(e) for e in idx_np.ravel()})
        x_f16 = x_flat.astype(mx.float16)
        out_np = np.zeros((T, K, D), dtype=np.float16)

        for eid in unique_eids:
            tok_pos, k_pos = np.where(idx_np == eid)
            n_sel = len(tok_pos)
            x_sel = x_f16[mx.array(tok_pos.astype(np.int32))]

            if eid in self.eid_to_slot and self._slabs is not None:
                s = self.eid_to_slot[eid]
                tup_b = tuple(t[s : s + 1] for t in self._slabs)
            elif eid in self._pending:
                tup_b = tuple(t[None] for t in self._pending[eid])
            else:
                slot = self.layer_idx * self.num_experts + eid
                t0 = time.perf_counter()
                res = self.store._read_slot(slot)
                self.store.stats.ssd_read_time_s += time.perf_counter() - t0
                self.store.stats.ssd_reads += 1
                self.store.stats.ssd_bytes_read += self.store.layout.aligned_bytes
                tup = tuple(mx.array(a.astype(np.uint32) if a.dtype == np.uint16 else a) for a in res)
                tup_b = tuple(t[None] for t in tup)
                # Keep in cache only while under the RAM cap
                if self.max_slab_experts == 0 or self.num_loaded < self.max_slab_experts:
                    mx.eval(*tup)
                    self._pending[eid] = tup

            y = self._prefill_expert(x_sel, n_sel, tup_b)
            mx.eval(y)
            out_np[tok_pos, k_pos, :] = np.asarray(y)

        if self._pending:
            self.flush_pending_to_slab(max_slab_experts=self.max_slab_experts)
        mx.clear_cache()

        return (mx.array(out_np) * weights[..., None]).sum(axis=-2).astype(orig_dtype)

    def __call__(self, x: mx.array) -> mx.array:
        orig_dtype = x.dtype
        B, L, D = x.shape
        logits = self.gate(x.astype(mx.float32))

        if B == 1 and L == 1:
            eids, w_list = self._select_decode_experts(logits[0, 0])
            if eids:
                self._record_coact_from_prev(eids[0])
                self._trigger_next_prefetch(eids[0])
            for e in eids:
                if e in self.eid_to_slot:
                    self.eid_to_slot.move_to_end(e)
                    self.decode_hits += 1
                elif e in self._pending:
                    self.decode_hits += 1
                else:
                    self.decode_misses += 1
            self._ensure_loaded(eids, into_slab=False)

            slab_eids = [e for e in eids if e in self.eid_to_slot]
            pend_eids = [e for e in eids if e not in self.eid_to_slot]
            w_map = dict(zip(eids, w_list))
            x_1d = x.reshape(D).astype(mx.float16)
            y_total = mx.zeros((D,), dtype=mx.float32)

            if slab_eids and self._slabs is not None:
                slot_ids = mx.array([self.eid_to_slot[e] for e in slab_eids], dtype=mx.int32)
                w_slab = mx.array([w_map[e] for e in slab_eids], dtype=mx.float32)
                y_total = y_total + self._fused_call(x_1d, slot_ids, w_slab, self._slabs).astype(mx.float32)

            if pend_eids:
                Kp = len(pend_eids)
                pend_t = [mx.stack([self._pending[e][i] for e in pend_eids], axis=0) for i in range(self._n_tensors)]
                y_total = y_total + self._fused_call(
                    x_1d, mx.arange(Kp, dtype=mx.int32), mx.array([w_map[e] for e in pend_eids], dtype=mx.float32), pend_t
                ).astype(mx.float32)

            out = self._add_shared(y_total.reshape(1, 1, D).astype(orig_dtype), x)
            if self.flush_pending_threshold > 0 and len(self._pending) >= self.flush_pending_threshold:
                mx.eval(out)
                self._maybe_flush_after_step()
            return out

        # Prefill path: delegate to OOM-safe streaming forward_routed()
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

    def __init__(self, orig_mlp, layer_idx, num_experts, store, top_p=0.85, min_k=4):
        super().__init__(orig_mlp, layer_idx, num_experts, store, top_p=top_p, min_k=min_k)
        self._n_tensors = 6

    def _fused_call(self, x_1d, slot_ids, weights, tensors):
        gm, gv, um, uv, dm, dv = tensors
        return q16p1_fused_moe_forward(x_1d, slot_ids, weights, gm, gv, um, uv, dm, dv)

    def _prefill_expert(self, x_sel, n_sel: int, tup_b):
        gm, gv, um, uv, dm, dv = tup_b
        g = q16p1_batched_matvec(x_sel, mx.broadcast_to(gm, (n_sel,) + gm.shape[1:]), mx.broadcast_to(gv, (n_sel,) + gv.shape[1:]))
        u = q16p1_batched_matvec(x_sel, mx.broadcast_to(um, (n_sel,) + um.shape[1:]), mx.broadcast_to(uv, (n_sel,) + uv.shape[1:]))
        return q16p1_batched_matvec(nn.silu(g) * u, mx.broadcast_to(dm, (n_sel,) + dm.shape[1:]), mx.broadcast_to(dv, (n_sel,) + dv.shape[1:]))


def configure_dynamic_slab(moes, store, max_um_gb: float, model=None) -> tuple[int, int]:
    """Compute per-layer LRU slab capacity and dynamic flush threshold N from model size & RAM cap.

    Automatically clamps max_um_gb to Metal's recommended working set minus dense weights and
    a 6 GB activation/prefill safety buffer so multi-turn chats never hit Metal OOM.
    """
    effective_gb = float(max_um_gb)
    try:
        info = mx.device_info()
        rec_bytes = int(info.get("max_recommended_working_set_size", 0))
        if rec_bytes > 0:
            dense_bytes = 0
            if model is not None:
                from mlx.utils import tree_reduce
                dense_bytes = tree_reduce(
                    lambda acc, x: acc + x.nbytes if isinstance(x, mx.array) else acc,
                    model.parameters(),
                    0,
                )
            headroom_bytes = 6 * (1024**3)
            safe_gb = max(2.0, (rec_bytes - dense_bytes - headroom_bytes) / (1024**3))
            if effective_gb > safe_gb:
                print(
                    f"[Memory Guard] Clamping slab cap from {effective_gb:.1f} GB -> {safe_gb:.1f} GB "
                    f"(Metal limit {rec_bytes / (1024**3):.1f} GB - dense {dense_bytes / (1024**3):.1f} GB - 6.0 GB headroom)"
                )
                effective_gb = safe_gb
    except Exception:
        pass

    num_layers = max(len(moes), 1)
    expert_bytes = max(store.layout.raw_bytes, 1)
    total_budget = int(effective_gb * (1024**3))
    max_per_layer = max(8, total_budget // (num_layers * expert_bytes))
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


def load_nplus1_model(
    model_dir: str | Path,
    mode: str = "2p1",
    top_p: float = 0.85,
    min_k: int = 4,
    io_threads: int = 8,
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

    q_cfg = cfg.get("quantization", tc.get("quantization", {"bits": 4, "group_size": 64}))
    dense_path = model_dir / "dense_weights.safetensors"
    has_vision = hasattr(model, "model") and "vision_tower" in model.model
    dense_weights, ple_store = load_dense_with_ssd_ple(dense_path, skip_vision=not has_vision)
    if dense_weights is None:
        dense_weights = mx.load(str(dense_path))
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
            m = cls(layer.mlp, i, num_experts, store, top_p=top_p, min_k=min_k)
            layer.mlp = m
            moes.append(m)

    mx.eval(model.parameters())
    model.eval()
    tokenizer = load_tokenizer(model_dir)
    return model, tokenizer, store, moes, len(moes) * num_experts
