"""Custom 4+1-bit (16:32 = 3.0 bpw) Sorted Sparse Quantization + Fused Apple Metal Kernels.

Per 32-weight block (sorted by |w| to keep top 16 weights as True, 50% False skipped):
  - mask  : uint32 (4 B) -> 1 bit True/False per weight (False = 0 skipped completely via ctz!)
  - vals  : uint64 (8 B) -> packed 16 x 4-bit codes (0..15) ONLY for True weights
  - scale : float16 per row -> dequantized in 1 FMA: w = (float(q) - 7.5f) * scale
"""

from __future__ import annotations

import fcntl
import os
import struct
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import mlx.core as mx
import numpy as np

from .q2p1 import F_NOCACHE, HEADER_SIZE, PAGE_SIZE, StreamStats, align_up

MAGIC_4P1 = b"Q4P10001"

_BATCHED_4P1_SRC = r"""
    const uint E     = masks_shape[0];
    const uint M     = masks_shape[1];
    const uint N_blk = masks_shape[2];
    const uint K     = N_blk * 32;

    const uint simd_lane = thread_index_in_simdgroup;
    const uint simd_id   = simdgroup_index_in_threadgroup;
    const uint tg_x      = threadgroup_position_in_grid.x;
    const uint e         = threadgroup_position_in_grid.y;

    const uint m = tg_x * 8 + simd_id;
    if (e >= E || m >= M) return;

    const device uint32_t* mask_row = masks + (e * M + m) * N_blk;
    const device uint64_t* val_row  = vals  + (e * M + m) * N_blk;
    const device half*     x_row    = x     + e * K;

    float acc = 0.0f;
    for (uint b = simd_lane; b < N_blk; b += 32) {
        uint32_t mask = mask_row[b];
        uint64_t vpack = val_row[b];
        const uint k_base = b * 32;
        while (mask != 0u) {
            uint bit = ctz(mask); mask &= (mask - 1u);
            uint q = uint(vpack & 15ull); vpack >>= 4ull;
            acc += (float(q) - 7.5f) * float(x_row[k_base + bit]);
        }
    }
    acc = simd_sum(acc);
    if (simd_lane == 0) out[e * M + m] = half(acc * float(scales[e * M + m]));
"""

_FUSED_4P1_GATE_UP_SRC = r"""
    const uint E     = slot_ids_shape[0];
    const uint M     = g_masks_shape[1];
    const uint N_blk = g_masks_shape[2];

    const uint simd_lane = thread_index_in_simdgroup;
    const uint simd_id   = simdgroup_index_in_threadgroup;
    const uint tg_x      = threadgroup_position_in_grid.x;
    const uint e         = threadgroup_position_in_grid.y;

    const uint m = tg_x * 8 + simd_id;
    if (e >= E || m >= M) return;
    if (weights[e] == 0.0f) return;

    const uint slot = uint(slot_ids[e]);
    const uint row_off = (slot * M + m) * N_blk;
    const device uint32_t* gm_row = g_masks + row_off;
    const device uint64_t* gv_row = g_vals  + row_off;
    const device uint32_t* um_row = u_masks + row_off;
    const device uint64_t* uv_row = u_vals  + row_off;

    float acc_g = 0.0f, acc_u = 0.0f;
    for (uint b = simd_lane; b < N_blk; b += 32) {
        const device half* xb = x + b * 32;
        uint32_t gm = gm_row[b]; uint64_t gv64 = gv_row[b];
        uint32_t gv_lo = uint32_t(gv64), gv_hi = uint32_t(gv64 >> 32ull);
        uint bit;
        #pragma unroll
        for (uint i = 0; i < 8; ++i) {
            bit = ctz(gm); gm &= (gm - 1u);
            acc_g = metal::fma(float(gv_lo & 15u) - 7.5f, float(xb[bit]), acc_g);
            gv_lo >>= 4u;
        }
        #pragma unroll
        for (uint i = 0; i < 8; ++i) {
            bit = ctz(gm); gm &= (gm - 1u);
            acc_g = metal::fma(float(gv_hi & 15u) - 7.5f, float(xb[bit]), acc_g);
            gv_hi >>= 4u;
        }
        uint32_t um = um_row[b]; uint64_t uv64 = uv_row[b];
        uint32_t uv_lo = uint32_t(uv64), uv_hi = uint32_t(uv64 >> 32ull);
        #pragma unroll
        for (uint i = 0; i < 8; ++i) {
            bit = ctz(um); um &= (um - 1u);
            acc_u = metal::fma(float(uv_lo & 15u) - 7.5f, float(xb[bit]), acc_u);
            uv_lo >>= 4u;
        }
        #pragma unroll
        for (uint i = 0; i < 8; ++i) {
            bit = ctz(um); um &= (um - 1u);
            acc_u = metal::fma(float(uv_hi & 15u) - 7.5f, float(xb[bit]), acc_u);
            uv_hi >>= 4u;
        }
    }
    acc_g = simd_sum(acc_g);
    acc_u = simd_sum(acc_u);
    if (simd_lane == 0) {
        float g = acc_g * float(g_scales[slot * M + m]);
        float u = acc_u * float(u_scales[slot * M + m]);
        act[e * M + m] = half((g / (1.0f + metal::exp(-g))) * u);
    }
"""

_FUSED_4P1_DOWN_SRC = r"""
    const uint E     = slot_ids_shape[0];
    const uint M     = d_masks_shape[1];
    const uint N_blk = d_masks_shape[2];
    const uint K_ff  = N_blk * 32;

    const uint simd_lane = thread_index_in_simdgroup;
    const uint simd_id   = simdgroup_index_in_threadgroup;
    const uint tg_x      = threadgroup_position_in_grid.x;

    const uint m = tg_x * 8 + simd_id;
    if (m >= M) return;

    float total = 0.0f;
    for (uint e = 0; e < E; ++e) {
        const float w_e = weights[e];
        if (w_e == 0.0f) continue;
        const uint slot = uint(slot_ids[e]);
        const device uint32_t* dm_row = d_masks + (slot * M + m) * N_blk;
        const device uint64_t* dv_row = d_vals  + (slot * M + m) * N_blk;
        const device half*     a_row  = act     + e * K_ff;

        float acc = 0.0f;
        for (uint b = simd_lane; b < N_blk; b += 32) {
            uint32_t dm = dm_row[b]; uint64_t dv64 = dv_row[b];
            uint32_t dv_lo = uint32_t(dv64), dv_hi = uint32_t(dv64 >> 32ull);
            const device half* ab = a_row + b * 32;
            uint bit;
            #pragma unroll
            for (uint i = 0; i < 8; ++i) {
                bit = ctz(dm); dm &= (dm - 1u);
                acc = metal::fma(float(dv_lo & 15u) - 7.5f, float(ab[bit]), acc);
                dv_lo >>= 4u;
            }
            #pragma unroll
            for (uint i = 0; i < 8; ++i) {
                bit = ctz(dm); dm &= (dm - 1u);
                acc = metal::fma(float(dv_hi & 15u) - 7.5f, float(ab[bit]), acc);
                dv_hi >>= 4u;
            }
        }
        acc = simd_sum(acc);
        if (simd_lane == 0) total = metal::fma(acc * float(d_scales[slot * M + m]), w_e, total);
    }
    if (simd_lane == 0) out[m] = half(total);
"""

_K4_BMV = _K4_GU = _K4_DN = None


def _get_4p1_kernels():
    global _K4_BMV, _K4_GU, _K4_DN
    if _K4_BMV is None:
        _K4_BMV = mx.fast.metal_kernel(
            name="nplus1_q4p1_batched_matvec",
            input_names=["x", "masks", "vals", "scales"],
            output_names=["out"],
            source=_BATCHED_4P1_SRC,
            ensure_row_contiguous=True,
        )
        _K4_GU = mx.fast.metal_kernel(
            name="nplus1_q4p1_fused_gate_up",
            input_names=["x", "slot_ids", "weights", "g_masks", "g_vals", "g_scales", "u_masks", "u_vals", "u_scales"],
            output_names=["act"],
            source=_FUSED_4P1_GATE_UP_SRC,
            ensure_row_contiguous=True,
        )
        _K4_DN = mx.fast.metal_kernel(
            name="nplus1_q4p1_fused_down",
            input_names=["act", "slot_ids", "weights", "d_masks", "d_vals", "d_scales"],
            output_names=["out"],
            source=_FUSED_4P1_DOWN_SRC,
            ensure_row_contiguous=True,
        )
    return _K4_BMV, _K4_GU, _K4_DN


def q4p1_batched_matvec(x: mx.array, masks: mx.array, vals: mx.array, scales: mx.array) -> mx.array:
    E, M, _ = masks.shape
    k_bmv, _, _ = _get_4p1_kernels()
    (out,) = k_bmv(
        inputs=[x.astype(mx.float16), masks, vals, scales.astype(mx.float16)],
        grid=(((M + 7) // 8) * 256, E, 1),
        threadgroup=(256, 1, 1),
        output_shapes=[(E, M)],
        output_dtypes=[mx.float16],
    )
    return out


def q4p1_fused_moe_forward(
    x: mx.array, slot_ids: mx.array, weights: mx.array,
    g_masks: mx.array, g_vals: mx.array, g_scales: mx.array,
    u_masks: mx.array, u_vals: mx.array, u_scales: mx.array,
    d_masks: mx.array, d_vals: mx.array, d_scales: mx.array,
) -> mx.array:
    E, d_ff, D = slot_ids.shape[0], g_masks.shape[1], d_masks.shape[1]
    _, k_gu, k_dn = _get_4p1_kernels()
    (act,) = k_gu(
        inputs=[x, slot_ids, weights, g_masks, g_vals, g_scales, u_masks, u_vals, u_scales],
        grid=(((d_ff + 7) // 8) * 256, E, 1),
        threadgroup=(256, 1, 1),
        output_shapes=[(E, d_ff)],
        output_dtypes=[mx.float16],
    )
    (out,) = k_dn(
        inputs=[act, slot_ids, weights, d_masks, d_vals, d_scales],
        grid=(((D + 7) // 8) * 256, 1, 1),
        threadgroup=(256, 1, 1),
        output_shapes=[(D,)],
        output_dtypes=[mx.float16],
    )
    return out


def quantize_4p1bit_sorted(W: np.ndarray, k_active: int = 16) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Quantize W [M, K] (K % 32 == 0) into 1-bit True/False mask + 4-bit active values (3.0 bpw)."""
    assert k_active == 16
    M, K = W.shape
    assert K % 32 == 0
    n_blk = K // 32

    W_blk = np.asarray(W, dtype=np.float32).reshape(M, n_blk, 32)
    top_idx = np.argpartition(-np.abs(W_blk), kth=15, axis=-1)[..., :16]
    top_idx.sort(axis=-1)

    masks = np.bitwise_or.reduce(np.uint32(1) << top_idx.astype(np.uint32), axis=-1).astype(np.uint32)
    active_w = np.take_along_axis(W_blk, top_idx, axis=-1)

    flat_abs = np.abs(active_w).reshape(M, -1)
    scales = ((np.quantile(flat_abs, 0.995, axis=1) + 1e-8) / 7.5).astype(np.float32)

    q = np.clip(np.round(active_w / scales[:, None, None] + 7.5), 0, 15).astype(np.uint64)
    shifts = (np.arange(16, dtype=np.uint64) * 4)[None, None, :]
    vals = np.bitwise_or.reduce(q << shifts, axis=-1).astype(np.uint64)
    return masks, vals, scales.astype(np.float16)


@dataclass(frozen=True)
class Q4P1PacketLayout:
    d_model: int
    d_ff: int
    slices: tuple[tuple[str, int, int, tuple[int, ...], np.dtype], ...]
    raw_bytes: int
    aligned_bytes: int

    @staticmethod
    def build(d_model: int, d_ff: int) -> "Q4P1PacketLayout":
        specs = [
            ("gate_mask",  (d_ff, d_model // 32), np.dtype(np.uint32)),
            ("gate_val",   (d_ff, d_model // 32), np.dtype(np.uint64)),
            ("gate_scale", (d_ff,),               np.dtype(np.float16)),
            ("up_mask",    (d_ff, d_model // 32), np.dtype(np.uint32)),
            ("up_val",     (d_ff, d_model // 32), np.dtype(np.uint64)),
            ("up_scale",   (d_ff,),               np.dtype(np.float16)),
            ("down_mask",  (d_model, d_ff // 32), np.dtype(np.uint32)),
            ("down_val",   (d_model, d_ff // 32), np.dtype(np.uint64)),
            ("down_scale", (d_model,),            np.dtype(np.float16)),
        ]
        slices, offset = [], 0
        for name, shape, dtype in specs:
            offset = align_up(offset, 16)
            nbytes = int(np.prod(shape)) * dtype.itemsize
            slices.append((name, offset, offset + nbytes, shape, dtype))
            offset += nbytes
        return Q4P1PacketLayout(d_model, d_ff, tuple(slices), offset, align_up(offset, PAGE_SIZE))


class Q4P1SSDStore:
    """4 KB-aligned pure-SSD reader for Custom 4+1-bit experts."""

    def __init__(self, packfile_path: str | Path, nocache: bool = True, io_threads: int = 8):
        self.path = Path(packfile_path)
        self.fd = os.open(str(self.path), os.O_RDONLY)
        if nocache:
            try:
                fcntl.fcntl(self.fd, F_NOCACHE, 1)
            except OSError:
                pass
        header = os.pread(self.fd, HEADER_SIZE, 0)
        magic, _ver, self.num_slots, self.d_model, self.d_ff, aligned_bytes = struct.unpack(
            "<8sIIIII", header[:28]
        )
        assert magic == MAGIC_4P1, f"Bad 4+1-bit packfile magic: {magic!r}"
        self.layout = Q4P1PacketLayout.build(self.d_model, self.d_ff)
        assert self.layout.aligned_bytes == aligned_bytes
        self._pool = ThreadPoolExecutor(max_workers=io_threads) if io_threads > 1 else None
        self.stats = StreamStats()

    def close(self):
        if self._pool is not None:
            self._pool.shutdown(wait=False)
            self._pool = None
        if self.fd >= 0:
            os.close(self.fd)
            self.fd = -1

    def reset_stats(self):
        self.stats = StreamStats()

    def _read_slot(self, slot: int) -> tuple[np.ndarray, ...]:
        offset = HEADER_SIZE + (slot % self.num_slots) * self.layout.aligned_bytes
        raw = os.pread(self.fd, self.layout.aligned_bytes, offset)
        mv = memoryview(raw)
        return tuple(
            np.frombuffer(mv[s:e], dtype=dt).reshape(sh)
            for (_n, s, e, sh, dt) in self.layout.slices
        )
