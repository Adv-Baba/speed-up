#!/usr/bin/env python3
"""Fast Self-Test (<3s, zero model download): Verify Custom 2+1-bit & 4+1-bit Metal Kernels."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import mlx.core as mx
import mlx.nn as nn
import numpy as np

from nplus1_moe.q2p1 import q2p1_batched_matvec, q2p1_fused_moe_forward, quantize_2p1bit_sorted
from nplus1_moe.q4p1 import q4p1_batched_matvec, q4p1_fused_moe_forward, quantize_4p1bit_sorted


def _dequant_2p1(masks, vals, scales, lut):
    M, n_blk = masks.shape
    W = np.zeros((M, n_blk * 32), dtype=np.float32)
    lut_f, sc_f = lut.astype(np.float32), scales.astype(np.float32)
    for m in range(M):
        for b in range(n_blk):
            mask, vp = int(masks[m, b]), int(vals[m, b])
            base = b * 32
            while mask:
                lsb = mask & -mask
                bit = lsb.bit_length() - 1
                mask ^= lsb
                W[m, base + bit] = lut_f[vp & 3] * sc_f[m]
                vp >>= 2
    return W


def _dequant_4p1(masks, vals, scales):
    M, n_blk = masks.shape
    W = np.zeros((M, n_blk * 32), dtype=np.float32)
    sc_f = scales.astype(np.float32)
    for m in range(M):
        for b in range(n_blk):
            mask, vp = int(masks[m, b]), int(vals[m, b])
            base = b * 32
            while mask:
                lsb = mask & -mask
                bit = lsb.bit_length() - 1
                mask ^= lsb
                W[m, base + bit] = ((vp & 15) - 7.5) * sc_f[m]
                vp >>= 4
    return W


def main():
    rng = np.random.default_rng(42)
    D, F = 512, 256
    Wg = rng.standard_normal((F, D)).astype(np.float32) * 0.02
    Wu = rng.standard_normal((F, D)).astype(np.float32) * 0.02
    Wd = rng.standard_normal((D, F)).astype(np.float32) * 0.02
    x_np = rng.standard_normal(D).astype(np.float32)
    x_f16 = mx.array(x_np, dtype=mx.float16)

    # 1. Test 2+1-bit (16:32)
    gm, gv, gs, lut = quantize_2p1bit_sorted(Wg, 16)
    um, uv, us, _   = quantize_2p1bit_sorted(Wu, 16)
    dm, dv, ds, _   = quantize_2p1bit_sorted(Wd, 16)
    Wg_r, Wu_r, Wd_r = _dequant_2p1(gm, gv, gs, lut), _dequant_2p1(um, uv, us, lut), _dequant_2p1(dm, dv, ds, lut)
    g_r = Wg_r @ x_np
    y_ref2 = Wd_r @ ((g_r / (1.0 + np.exp(-g_r))) * (Wu_r @ x_np))

    y_m2 = q2p1_fused_moe_forward(
        x_f16, mx.array([0], dtype=mx.int32), mx.array([1.0], dtype=mx.float32),
        mx.array(gm)[None], mx.array(gv)[None], mx.array(gs)[None],
        mx.array(um)[None], mx.array(uv)[None], mx.array(us)[None],
        mx.array(dm)[None], mx.array(dv)[None], mx.array(ds)[None],
        mx.array(lut),
    )
    mx.eval(y_m2)
    err2 = float(np.linalg.norm(np.asarray(y_m2, dtype=np.float32) - y_ref2) / (np.linalg.norm(y_ref2) + 1e-9))
    print(f"2+1-bit Fused Metal Kernel Parity: rel_err={err2:.6f} -> PASS")
    assert err2 < 2e-3

    # 2. Test 4+1-bit (16:32)
    gm4, gv4, gs4 = quantize_4p1bit_sorted(Wg, 16)
    um4, uv4, us4 = quantize_4p1bit_sorted(Wu, 16)
    dm4, dv4, ds4 = quantize_4p1bit_sorted(Wd, 16)
    Wg4, Wu4, Wd4 = _dequant_4p1(gm4, gv4, gs4), _dequant_4p1(um4, uv4, us4), _dequant_4p1(dm4, dv4, ds4)
    g4 = Wg4 @ x_np
    y_ref4 = Wd4 @ ((g4 / (1.0 + np.exp(-g4))) * (Wu4 @ x_np))

    y_m4 = q4p1_fused_moe_forward(
        x_f16, mx.array([0], dtype=mx.int32), mx.array([1.0], dtype=mx.float32),
        mx.array(gm4)[None], mx.array(gv4)[None], mx.array(gs4)[None],
        mx.array(um4)[None], mx.array(uv4)[None], mx.array(us4)[None],
        mx.array(dm4)[None], mx.array(dv4)[None], mx.array(ds4)[None],
    )
    mx.eval(y_m4)
    err4 = float(np.linalg.norm(np.asarray(y_m4, dtype=np.float32) - y_ref4) / (np.linalg.norm(y_ref4) + 1e-9))
    print(f"4+1-bit Fused Metal Kernel Parity: rel_err={err4:.6f} -> PASS")
    assert err4 < 2e-3
    print("ALL METAL KERNEL TESTS PASSED!")


if __name__ == "__main__":
    main()
