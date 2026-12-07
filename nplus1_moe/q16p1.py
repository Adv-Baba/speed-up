"""Custom 16+1-bit (16:32 = 9.0 bpw) Sorted Sparse FP16 + Fused Apple Metal Kernels.

Per 32-weight block (sorted by |w| to keep top 16 weights as True, 50% False skipped):
  - mask : uint32 (4 B)        -> 1 bit True/False per weight (False = 0 skipped via Metal ctz!)
  - vals : float16[16] (32 B)  -> EXACT lossless FP16 values ONLY for the 16 True weights (no scales needed!)

Total = 36 bytes / 32 weights = 9.0 bpw (nearly 2x smaller than FP16/BF16, 0% quantization error on kept weights,
50% fewer GPU multiplies via hardware ctz() bit-skipping).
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

MAGIC_16P1 = b"Q16P1001"

_BATCHED_16P1_SRC = r"""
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
    const device half4*    val_row4 = (const device half4*)(vals + (e * M + m) * N_blk * 16);
    const device half*     x_row    = x     + e * K;

    float acc = 0.0f;
    for (uint b = simd_lane; b < N_blk; b += 32) {
        uint32_t mask = mask_row[b];
        const device half4* vp4 = val_row4 + b * 4;
        const device half*  xb  = x_row + b * 32;
        half4 v0 = vp4[0]; half4 v1 = vp4[1]; half4 v2 = vp4[2]; half4 v3 = vp4[3];
        uint bit;
        bit = ctz(mask); mask &= mask - 1u; acc = metal::fma(float(v0.x), float(xb[bit]), acc);
        bit = ctz(mask); mask &= mask - 1u; acc = metal::fma(float(v0.y), float(xb[bit]), acc);
        bit = ctz(mask); mask &= mask - 1u; acc = metal::fma(float(v0.z), float(xb[bit]), acc);
        bit = ctz(mask); mask &= mask - 1u; acc = metal::fma(float(v0.w), float(xb[bit]), acc);
        bit = ctz(mask); mask &= mask - 1u; acc = metal::fma(float(v1.x), float(xb[bit]), acc);
        bit = ctz(mask); mask &= mask - 1u; acc = metal::fma(float(v1.y), float(xb[bit]), acc);
        bit = ctz(mask); mask &= mask - 1u; acc = metal::fma(float(v1.z), float(xb[bit]), acc);
        bit = ctz(mask); mask &= mask - 1u; acc = metal::fma(float(v1.w), float(xb[bit]), acc);
        bit = ctz(mask); mask &= mask - 1u; acc = metal::fma(float(v2.x), float(xb[bit]), acc);
        bit = ctz(mask); mask &= mask - 1u; acc = metal::fma(float(v2.y), float(xb[bit]), acc);
        bit = ctz(mask); mask &= mask - 1u; acc = metal::fma(float(v2.z), float(xb[bit]), acc);
        bit = ctz(mask); mask &= mask - 1u; acc = metal::fma(float(v2.w), float(xb[bit]), acc);
        bit = ctz(mask); mask &= mask - 1u; acc = metal::fma(float(v3.x), float(xb[bit]), acc);
        bit = ctz(mask); mask &= mask - 1u; acc = metal::fma(float(v3.y), float(xb[bit]), acc);
        bit = ctz(mask); mask &= mask - 1u; acc = metal::fma(float(v3.z), float(xb[bit]), acc);
        bit = ctz(mask);                    acc = metal::fma(float(v3.w), float(xb[bit]), acc);
    }
    acc = simd_sum(acc);
    if (simd_lane == 0) out[e * M + m] = half(acc);
"""

_FUSED_16P1_GATE_UP_SRC = r"""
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
    const device uint32_t* gm_row  = g_masks + row_off;
    const device half4*    gv_row4 = (const device half4*)(g_vals + row_off * 16);
    const device uint32_t* um_row  = u_masks + row_off;
    const device half4*    uv_row4 = (const device half4*)(u_vals + row_off * 16);

    float acc_g = 0.0f, acc_u = 0.0f;
    for (uint b = simd_lane; b < N_blk; b += 32) {
        const device half* xb = x + b * 32;
        uint32_t gm = gm_row[b];
        const device half4* gvp4 = gv_row4 + b * 4;
        half4 g0 = gvp4[0]; half4 g1 = gvp4[1]; half4 g2 = gvp4[2]; half4 g3 = gvp4[3];
        uint bit;
        bit = ctz(gm); gm &= gm - 1u; acc_g = metal::fma(float(g0.x), float(xb[bit]), acc_g);
        bit = ctz(gm); gm &= gm - 1u; acc_g = metal::fma(float(g0.y), float(xb[bit]), acc_g);
        bit = ctz(gm); gm &= gm - 1u; acc_g = metal::fma(float(g0.z), float(xb[bit]), acc_g);
        bit = ctz(gm); gm &= gm - 1u; acc_g = metal::fma(float(g0.w), float(xb[bit]), acc_g);
        bit = ctz(gm); gm &= gm - 1u; acc_g = metal::fma(float(g1.x), float(xb[bit]), acc_g);
        bit = ctz(gm); gm &= gm - 1u; acc_g = metal::fma(float(g1.y), float(xb[bit]), acc_g);
        bit = ctz(gm); gm &= gm - 1u; acc_g = metal::fma(float(g1.z), float(xb[bit]), acc_g);
        bit = ctz(gm); gm &= gm - 1u; acc_g = metal::fma(float(g1.w), float(xb[bit]), acc_g);
        bit = ctz(gm); gm &= gm - 1u; acc_g = metal::fma(float(g2.x), float(xb[bit]), acc_g);
        bit = ctz(gm); gm &= gm - 1u; acc_g = metal::fma(float(g2.y), float(xb[bit]), acc_g);
        bit = ctz(gm); gm &= gm - 1u; acc_g = metal::fma(float(g2.z), float(xb[bit]), acc_g);
        bit = ctz(gm); gm &= gm - 1u; acc_g = metal::fma(float(g2.w), float(xb[bit]), acc_g);
        bit = ctz(gm); gm &= gm - 1u; acc_g = metal::fma(float(g3.x), float(xb[bit]), acc_g);
        bit = ctz(gm); gm &= gm - 1u; acc_g = metal::fma(float(g3.y), float(xb[bit]), acc_g);
        bit = ctz(gm); gm &= gm - 1u; acc_g = metal::fma(float(g3.z), float(xb[bit]), acc_g);
        bit = ctz(gm);                acc_g = metal::fma(float(g3.w), float(xb[bit]), acc_g);

        uint32_t um = um_row[b];
        const device half4* uvp4 = uv_row4 + b * 4;
        half4 u0 = uvp4[0]; half4 u1 = uvp4[1]; half4 u2 = uvp4[2]; half4 u3 = uvp4[3];
        bit = ctz(um); um &= um - 1u; acc_u = metal::fma(float(u0.x), float(xb[bit]), acc_u);
        bit = ctz(um); um &= um - 1u; acc_u = metal::fma(float(u0.y), float(xb[bit]), acc_u);
        bit = ctz(um); um &= um - 1u; acc_u = metal::fma(float(u0.z), float(xb[bit]), acc_u);
        bit = ctz(um); um &= um - 1u; acc_u = metal::fma(float(u0.w), float(xb[bit]), acc_u);
        bit = ctz(um); um &= um - 1u; acc_u = metal::fma(float(u1.x), float(xb[bit]), acc_u);
        bit = ctz(um); um &= um - 1u; acc_u = metal::fma(float(u1.y), float(xb[bit]), acc_u);
        bit = ctz(um); um &= um - 1u; acc_u = metal::fma(float(u1.z), float(xb[bit]), acc_u);
        bit = ctz(um); um &= um - 1u; acc_u = metal::fma(float(u1.w), float(xb[bit]), acc_u);
        bit = ctz(um); um &= um - 1u; acc_u = metal::fma(float(u2.x), float(xb[bit]), acc_u);
        bit = ctz(um); um &= um - 1u; acc_u = metal::fma(float(u2.y), float(xb[bit]), acc_u);
        bit = ctz(um); um &= um - 1u; acc_u = metal::fma(float(u2.z), float(xb[bit]), acc_u);
        bit = ctz(um); um &= um - 1u; acc_u = metal::fma(float(u2.w), float(xb[bit]), acc_u);
        bit = ctz(um); um &= um - 1u; acc_u = metal::fma(float(u3.x), float(xb[bit]), acc_u);
        bit = ctz(um); um &= um - 1u; acc_u = metal::fma(float(u3.y), float(xb[bit]), acc_u);
        bit = ctz(um); um &= um - 1u; acc_u = metal::fma(float(u3.z), float(xb[bit]), acc_u);
        bit = ctz(um);                acc_u = metal::fma(float(u3.w), float(xb[bit]), acc_u);
    }
    acc_g = simd_sum(acc_g);
    acc_u = simd_sum(acc_u);
    if (simd_lane == 0) {
        act[e * M + m] = half((acc_g / (1.0f + metal::exp(-acc_g))) * acc_u);
    }
"""

_FUSED_16P1_DOWN_SRC = r"""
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
        const uint row_off = (slot * M + m) * N_blk;
        const device uint32_t* dm_row  = d_masks + row_off;
        const device half4*    dv_row4 = (const device half4*)(d_vals + row_off * 16);
        const device half*     a_row   = act     + e * K_ff;

        float acc = 0.0f;
        for (uint b = simd_lane; b < N_blk; b += 32) {
            uint32_t dm = dm_row[b];
            const device half4* dvp4 = dv_row4 + b * 4;
            const device half*  ab   = a_row + b * 32;
            half4 d0 = dvp4[0]; half4 d1 = dvp4[1]; half4 d2 = dvp4[2]; half4 d3 = dvp4[3];
            uint bit;
            bit = ctz(dm); dm &= dm - 1u; acc = metal::fma(float(d0.x), float(ab[bit]), acc);
            bit = ctz(dm); dm &= dm - 1u; acc = metal::fma(float(d0.y), float(ab[bit]), acc);
            bit = ctz(dm); dm &= dm - 1u; acc = metal::fma(float(d0.z), float(ab[bit]), acc);
            bit = ctz(dm); dm &= dm - 1u; acc = metal::fma(float(d0.w), float(ab[bit]), acc);
            bit = ctz(dm); dm &= dm - 1u; acc = metal::fma(float(d1.x), float(ab[bit]), acc);
            bit = ctz(dm); dm &= dm - 1u; acc = metal::fma(float(d1.y), float(ab[bit]), acc);
            bit = ctz(dm); dm &= dm - 1u; acc = metal::fma(float(d1.z), float(ab[bit]), acc);
            bit = ctz(dm); dm &= dm - 1u; acc = metal::fma(float(d1.w), float(ab[bit]), acc);
            bit = ctz(dm); dm &= dm - 1u; acc = metal::fma(float(d2.x), float(ab[bit]), acc);
            bit = ctz(dm); dm &= dm - 1u; acc = metal::fma(float(d2.y), float(ab[bit]), acc);
            bit = ctz(dm); dm &= dm - 1u; acc = metal::fma(float(d2.z), float(ab[bit]), acc);
            bit = ctz(dm); dm &= dm - 1u; acc = metal::fma(float(d2.w), float(ab[bit]), acc);
            bit = ctz(dm); dm &= dm - 1u; acc = metal::fma(float(d3.x), float(ab[bit]), acc);
            bit = ctz(dm); dm &= dm - 1u; acc = metal::fma(float(d3.y), float(ab[bit]), acc);
            bit = ctz(dm); dm &= dm - 1u; acc = metal::fma(float(d3.z), float(ab[bit]), acc);
            bit = ctz(dm);                acc = metal::fma(float(d3.w), float(ab[bit]), acc);
        }
        acc = simd_sum(acc);
        if (simd_lane == 0) total = metal::fma(acc, w_e, total);
    }
    if (simd_lane == 0) out[m] = half(total);
"""

_K16_BMV = _K16_GU = _K16_DN = None


def _get_kernels():
    global _K16_BMV, _K16_GU, _K16_DN
    if _K16_BMV is None:
        _K16_BMV = mx.fast.metal_kernel(
            name="q16p1_batched_mv",
            input_names=["x", "masks", "vals"],
            output_names=["out"],
            source=_BATCHED_16P1_SRC,
        )
        _K16_GU = mx.fast.metal_kernel(
            name="q16p1_fused_gu",
            input_names=["x", "slot_ids", "weights", "g_masks", "g_vals", "u_masks", "u_vals"],
            output_names=["act"],
            source=_FUSED_16P1_GATE_UP_SRC,
        )
        _K16_DN = mx.fast.metal_kernel(
            name="q16p1_fused_dn",
            input_names=["act", "slot_ids", "weights", "d_masks", "d_vals"],
            output_names=["out"],
            source=_FUSED_16P1_DOWN_SRC,
        )
    return _K16_BMV, _K16_GU, _K16_DN


def q16p1_batched_matvec(x: mx.array, masks: mx.array, vals: mx.array) -> mx.array:
    """Batched 16+1-bit Metal matvec for prefill: x (E, K) @ W_16p1^T -> (E, M)."""
    bmv, _, _ = _get_kernels()
    E, M, _ = masks.shape
    return bmv(
        inputs=[x.astype(mx.float16), masks, vals],
        grid=(((M + 7) // 8) * 256, E, 1),
        threadgroup=(256, 1, 1),
        output_shapes=[(E, M)],
        output_dtypes=[mx.float16],
    )[0]


def q16p1_fused_moe_forward(
    x_1d: mx.array,
    slot_ids: mx.array,
    weights: mx.array,
    g_masks: mx.array,
    g_vals: mx.array,
    u_masks: mx.array,
    u_vals: mx.array,
    d_masks: mx.array,
    d_vals: mx.array,
) -> mx.array:
    """2-launch zero-copy fused Metal forward for K experts in Custom 16+1-bit (9.0 bpw)."""
    _, k_gu, k_dn = _get_kernels()
    K = slot_ids.shape[0]
    D_ff = g_masks.shape[1]
    D = d_masks.shape[1]
    w_f32 = weights.astype(mx.float32)
    act = k_gu(
        inputs=[x_1d.astype(mx.float16), slot_ids, w_f32, g_masks, g_vals, u_masks, u_vals],
        grid=(((D_ff + 7) // 8) * 256, K, 1),
        threadgroup=(256, 1, 1),
        output_shapes=[(K, D_ff)],
        output_dtypes=[mx.float16],
    )[0]
    return k_dn(
        inputs=[act, slot_ids, w_f32, d_masks, d_vals],
        grid=(((D + 7) // 8) * 256, 1, 1),
        threadgroup=(256, 1, 1),
        output_shapes=[(D,)],
        output_dtypes=[mx.float16],
    )[0]


def quantize_16p1bit_sorted(W: np.ndarray, k_active: int = 16) -> tuple[np.ndarray, np.ndarray]:
    """Magnitude-sort each 32-weight block, keep top-16 True weights in exact lossless FP16.

    Returns:
        masks : uint32 (M, K//32)      — 1-bit True/False mask
        vals  : float16 (M, K//32, 16) — exact FP16 values of the 16 True weights in ascending bit order
    """
    assert k_active == 16, "16+1-bit uses k_active=16 (50% skip, 9.0 bpw)"
    W_f16 = np.ascontiguousarray(W, dtype=np.float16)
    M, K = W_f16.shape
    assert K % 32 == 0, f"K={K} must be divisible by 32"
    N_blk = K // 32

    W_blk = W_f16.reshape(M, N_blk, 32)
    top_idx = np.argpartition(-np.abs(W_blk), 15, axis=-1)[..., :16]
    top_idx = np.sort(top_idx, axis=-1)  # Ascending bit order to match Metal ctz()

    masks = np.bitwise_or.reduce((np.uint32(1) << top_idx.astype(np.uint32)), axis=-1)
    vals = np.take_along_axis(W_blk, top_idx, axis=-1)  # (M, N_blk, 16) float16
    return masks.astype(np.uint32), np.ascontiguousarray(vals, dtype=np.float16)


@dataclass(frozen=True)
class Q16P1PacketLayout:
    """4 KB-aligned SSD packet layout for 1 MoE expert in Custom 16+1-bit (9.0 bpw)."""

    d_model: int
    d_ff: int
    slices: tuple[tuple[str, int, int, tuple[int, ...], np.dtype], ...]
    raw_bytes: int
    aligned_bytes: int

    @classmethod
    def build(cls, d_model: int, d_ff: int) -> "Q16P1PacketLayout":
        nb_d = d_model // 32
        nb_f = d_ff // 32
        specs = [
            ("gate_mask", (d_ff, nb_d), np.dtype(np.uint32)),
            ("gate_val", (d_ff, nb_d, 16), np.dtype(np.float16)),
            ("up_mask", (d_ff, nb_d), np.dtype(np.uint32)),
            ("up_val", (d_ff, nb_d, 16), np.dtype(np.float16)),
            ("down_mask", (d_model, nb_f), np.dtype(np.uint32)),
            ("down_val", (d_model, nb_f, 16), np.dtype(np.float16)),
        ]
        slices = []
        off = 0
        for name, shape, dt in specs:
            off = align_up(off, 8)
            sz = int(np.prod(shape)) * dt.itemsize
            slices.append((name, off, off + sz, shape, dt))
            off += sz
        return cls(d_model, d_ff, tuple(slices), off, align_up(off, PAGE_SIZE))


class Q16P1SSDStore:
    """4 KB-aligned direct-IO SSD reader for Custom 16+1-bit (9.0 bpw) MoE packfiles."""

    def __init__(self, path: str | Path, nocache: bool = True, io_threads: int = 8):
        self.path = Path(path)
        self.fd = os.open(str(self.path), os.O_RDONLY)
        if nocache:
            try:
                fcntl.fcntl(self.fd, F_NOCACHE, 1)
            except OSError:
                pass
        hdr = os.pread(self.fd, HEADER_SIZE, 0)
        magic, _ver, total_slots, d_model, d_ff, aligned_bytes = struct.unpack("<8sIIIII", hdr[:28])
        if magic != MAGIC_16P1:
            raise ValueError(f"Bad Q16P1 magic {magic!r} in {self.path}")
        self.num_slots = total_slots
        self.total_slots = total_slots
        self.d_model = d_model
        self.d_ff = d_ff
        self.layout = Q16P1PacketLayout.build(d_model, d_ff)
        assert self.layout.aligned_bytes == aligned_bytes
        self.stats = StreamStats()
        self._pool = ThreadPoolExecutor(max_workers=io_threads) if io_threads > 1 else None

    def reset_stats(self):
        self.stats = StreamStats()

    def _read_slot(self, slot: int) -> tuple[np.ndarray, ...]:
        buf = os.pread(self.fd, self.layout.aligned_bytes, HEADER_SIZE + (slot % self.num_slots) * self.layout.aligned_bytes)
        mv = memoryview(buf)
        return tuple(np.frombuffer(mv[s:e], dtype=dt).reshape(sh) for _, s, e, sh, dt in self.layout.slices)

    def close(self):
        if self._pool is not None:
            self._pool.shutdown(wait=False)
            self._pool = None
        if self.fd >= 0:
            os.close(self.fd)
            self.fd = -1
