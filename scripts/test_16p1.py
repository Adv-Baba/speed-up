#!/usr/bin/env python3
"""Self-test for Custom 16+1-bit (16:32, 9.0 bpw lossless FP16) Metal kernels & SSD store."""

from __future__ import annotations

import os
import struct
import sys
import tempfile
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import mlx.core as mx
import numpy as np

from nplus1_moe.q16p1 import (
    HEADER_SIZE,
    MAGIC_16P1,
    Q16P1PacketLayout,
    Q16P1SSDStore,
    q16p1_batched_matvec,
    q16p1_fused_moe_forward,
    quantize_16p1bit_sorted,
)


def _dequant_ref_16p1(masks: np.ndarray, vals: np.ndarray) -> np.ndarray:
    """Exact CPU reference reconstruction of (M, K) from 16+1-bit masks & sorted FP16 vals."""
    M, G = masks.shape
    W = np.zeros((M, G * 32), dtype=np.float32)
    for r in range(M):
        for g in range(G):
            m = int(masks[r, g])
            for k in range(16):
                lsb = m & -m
                bit = lsb.bit_length() - 1
                W[r, g * 32 + bit] = float(vals[r, g, k])
                m ^= lsb
    return W


def test_batched_matvec():
    rng = np.random.default_rng(42)
    B, M, K = 4, 128, 256
    W = rng.standard_normal((B, M, K), dtype=np.float32) * 0.2
    X = rng.standard_normal((B, K), dtype=np.float32)

    masks_l, vals_l, W_ref_l = [], [], []
    for b in range(B):
        m, v = quantize_16p1bit_sorted(W[b], 16)
        masks_l.append(m)
        vals_l.append(v)
        W_ref_l.append(_dequant_ref_16p1(m, v))

    masks_mx = mx.array(np.stack(masks_l))
    vals_mx = mx.array(np.stack(vals_l))
    x_mx = mx.array(X, dtype=mx.float16)

    y_gpu = q16p1_batched_matvec(x_mx, masks_mx, vals_mx)
    mx.eval(y_gpu)
    y_gpu_np = np.asarray(y_gpu.astype(mx.float32))

    y_ref = np.einsum("bmk,bk->bm", np.stack(W_ref_l), X.astype(np.float16).astype(np.float32))
    rel_err = np.linalg.norm(y_gpu_np - y_ref) / (np.linalg.norm(y_ref) + 1e-8)
    print(f"[PASS] q16p1_batched_matvec      | shape={y_gpu_np.shape} | rel_err={rel_err:.2e}")
    assert rel_err < 1e-3, f"batched_matvec rel_err too high: {rel_err}"


def test_fused_moe_and_ssd_store():
    rng = np.random.default_rng(123)
    E, d_model, d_ff = 8, 256, 128
    top_k = 4

    layout = Q16P1PacketLayout.build(d_model, d_ff)
    with tempfile.TemporaryDirectory() as td:
        pack_path = Path(td) / "experts_16p1bit_k16.bin"
        header = bytearray(HEADER_SIZE)
        header[:28] = struct.pack("<8sIIIII", MAGIC_16P1, 1, E, d_model, d_ff, layout.aligned_bytes)
        fd = os.open(str(pack_path), os.O_CREAT | os.O_RDWR | os.O_TRUNC, 0o644)
        os.pwrite(fd, header, 0)

        W_refs = []
        for e in range(E):
            wg = rng.standard_normal((d_ff, d_model), dtype=np.float32) * 0.15
            wu = rng.standard_normal((d_ff, d_model), dtype=np.float32) * 0.15
            wd = rng.standard_normal((d_model, d_ff), dtype=np.float32) * 0.15
            gm, gv = quantize_16p1bit_sorted(wg, 16)
            um, uv = quantize_16p1bit_sorted(wu, 16)
            dm, dv = quantize_16p1bit_sorted(wd, 16)
            W_refs.append((_dequant_ref_16p1(gm, gv), _dequant_ref_16p1(um, uv), _dequant_ref_16p1(dm, dv)))
            tmap = {
                "gate_mask": gm, "gate_val": gv,
                "up_mask": um, "up_val": uv,
                "down_mask": dm, "down_val": dv,
            }
            buf = bytearray(layout.aligned_bytes)
            for name, s, e_off, _sh, dt in layout.slices:
                buf[s:e_off] = np.ascontiguousarray(tmap[name], dtype=dt).tobytes()
            os.pwrite(fd, buf, HEADER_SIZE + e * layout.aligned_bytes)
        os.fsync(fd)
        os.close(fd)

        store = Q16P1SSDStore(pack_path, nocache=True, io_threads=4)
        loaded = {e: tuple(mx.array(a) for a in store._read_slot(e)) for e in range(E)}
        slabs = [mx.stack([loaded[e][i] for e in range(E)], axis=0) for i in range(6)]
        mx.eval(*slabs)
        store.close()

    x_np = rng.standard_normal((d_model,), dtype=np.float32)
    x_mx = mx.array(x_np, dtype=mx.float16)
    slot_ids = mx.array([1, 3, 5, 7], dtype=mx.uint32)
    weights = mx.array([0.4, 0.3, 0.2, 0.1], dtype=mx.float32)

    t0 = time.perf_counter()
    y_gpu = q16p1_fused_moe_forward(x_mx, slot_ids, weights, *slabs)
    mx.eval(y_gpu)
    dt_ms = (time.perf_counter() - t0) * 1000.0
    y_gpu_np = np.asarray(y_gpu.astype(mx.float32))

    x_f16 = x_np.astype(np.float16).astype(np.float32)
    y_ref = np.zeros((d_model,), dtype=np.float32)
    for e_idx, w_r in zip([1, 3, 5, 7], [0.4, 0.3, 0.2, 0.1]):
        wg_r, wu_r, wd_r = W_refs[e_idx]
        g = wg_r @ x_f16
        u = wu_r @ x_f16
        h = (g / (1.0 + np.exp(-g))) * u
        y_ref += w_r * (wd_r @ h)

    rel_err = np.linalg.norm(y_gpu_np - y_ref) / (np.linalg.norm(y_ref) + 1e-8)
    print(f"[PASS] q16p1_fused_moe_forward   | shape={y_gpu_np.shape} | rel_err={rel_err:.2e} | {dt_ms:.2f} ms")
    assert rel_err < 2e-3, f"fused_moe rel_err too high: {rel_err}"


if __name__ == "__main__":
    test_batched_matvec()
    test_fused_moe_and_ssd_store()
    print("ALL 16+1-BIT METAL KERNEL & SSD STORE TESTS PASSED!")
