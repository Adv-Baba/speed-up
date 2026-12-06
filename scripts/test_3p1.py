#!/usr/bin/env python3
"""Fast (<3s, zero model download) Metal GPU test for 3+1 Dynamic-LSB & Dynamic Layer Skip."""

from __future__ import annotations

import os
import struct
import sys
import tempfile
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from nplus1_moe.q2p1 import HEADER_SIZE, LEVELS_16_32, q2p1_batched_matvec, quantize_2p1bit_sorted
from nplus1_moe.q3p1 import (
    MAGIC_3P1,
    FastSlab3P1MoE,
    Q3P1PacketLayout,
    Q3P1SSDStore,
    quantize_3p1_dynamic_lsb,
)


def main():
    rng = np.random.default_rng(7)
    d_model, d_ff = 512, 256
    # Low-rank + Gaussian structured weight matrix (like real LLM MoE weights)
    base_lr = rng.normal(0, 0.08, (d_ff, 24)).astype(np.float32) @ rng.normal(0, 0.08, (24, d_model)).astype(np.float32)
    W = base_lr + rng.normal(0, 0.015, (d_ff, d_model)).astype(np.float32)
    x_np = rng.normal(0, 1.0, (1, d_model)).astype(np.float32)
    y_ref = x_np @ W.T

    # 1. Compare 2+1-bit vs 3+1-bit Dynamic-LSB reconstruction error on Apple Metal
    m2, v2, s2, lut2 = quantize_2p1bit_sorted(W, k_active=16)
    x_mx = mx.array(x_np.astype(np.float16))
    y_2p1 = q2p1_batched_matvec(x_mx, mx.array(m2)[None], mx.array(v2)[None], mx.array(s2)[None], mx.array(lut2))
    mx.eval(y_2p1)
    err_2p1 = np.linalg.norm(np.asarray(y_2p1).astype(np.float32) - y_ref) / np.linalg.norm(y_ref)

    m3, v3, s3, u3, vr3, lut3 = quantize_3p1_dynamic_lsb(W, k_active=16, rank=16)
    y_3p1 = (
        q2p1_batched_matvec(x_mx, mx.array(m3)[None], mx.array(v3)[None], mx.array(s3)[None], mx.array(lut3))
        + (x_mx @ mx.array(vr3).T) @ mx.array(u3).T
    )
    mx.eval(y_3p1)
    err_3p1 = np.linalg.norm(np.asarray(y_3p1).astype(np.float32) - y_ref) / np.linalg.norm(y_ref)
    assert err_3p1 < err_2p1, f"Expected 3+1 Dynamic-LSB ({err_3p1:.4f}) < 2+1 ({err_2p1:.4f})"
    print(f"3+1 Dynamic-LSB accuracy gain: 2+1 rel_err={err_2p1:.4f} -> 3+1 rel_err={err_3p1:.4f} -> PASS")

    # 2. Verify Q3P1SSDStore pack/unpack + FastSlab3P1MoE + Dynamic Layer Skip
    with tempfile.TemporaryDirectory() as td:
        pack = Path(td) / "experts_3p1bit_k16_r16.bin"
        layout = Q3P1PacketLayout.build(d_model, d_ff, k_active=16, rank=16)
        hdr = bytearray(HEADER_SIZE)
        hdr[:36] = struct.pack("<8sIIIIIII", MAGIC_3P1, 1, 2, d_model, d_ff, 16, 16, layout.aligned_bytes)
        hdr[64 : 64 + 8] = LEVELS_16_32.astype(np.float16).tobytes()
        fd = os.open(str(pack), os.O_CREAT | os.O_RDWR | os.O_TRUNC, 0o644)
        os.pwrite(fd, hdr, 0)
        for eid in range(2):
            gm, gv, gsc, gu, gvr, _ = quantize_3p1_dynamic_lsb(W, 16, 16)
            dm, dv, dsc, du, dvr, _ = quantize_3p1_dynamic_lsb(W.T, 16, 16)
            buf = bytearray(layout.aligned_bytes)
            tmap = {
                "gate_mask": gm, "gate_val": gv, "gate_scale": gsc, "gate_u": gu, "gate_v": gvr,
                "up_mask": gm,   "up_val": gv,   "up_scale": gsc,   "up_u": gu,   "up_v": gvr,
                "down_mask": dm, "down_val": dv, "down_scale": dsc, "down_u": du, "down_v": dvr,
            }
            for name, s, e, _sh, dt in layout.slices:
                buf[s:e] = np.ascontiguousarray(tmap[name], dtype=dt).tobytes()
            os.pwrite(fd, bytes(buf), HEADER_SIZE + eid * layout.aligned_bytes)
        os.close(fd)

        store = Q3P1SSDStore(pack)
        dummy = type("_D", (), {"gate": nn.Linear(d_model, 2, bias=False), "top_k": 2, "shared_expert": None, "shared_expert_gate": None})()
        # High skip_threshold=0.99 forces dynamic layer skip (0 SSD reads!)
        moe_skip = FastSlab3P1MoE(dummy, 0, 2, store, top_p=1.0, min_k=2, skip_threshold=0.99)
        y_skip = moe_skip(x_mx.reshape(1, 1, d_model))
        mx.eval(y_skip)
        assert moe_skip.layers_skipped == 1 and store.stats.ssd_reads == 0
        # Normal execution (skip_threshold=0.0) loads experts & computes 3+1 forward
        moe_run = FastSlab3P1MoE(dummy, 0, 2, store, top_p=1.0, min_k=2, skip_threshold=0.0)
        y_run = moe_run(x_mx.reshape(1, 1, d_model))
        mx.eval(y_run)
        assert store.stats.ssd_reads == 2 and y_run.shape == (1, 1, d_model)
        store.close()
    print("3+1 SSD Store + Dynamic Layer Skip (0 SSD reads on skip) -> PASS")


if __name__ == "__main__":
    main()
