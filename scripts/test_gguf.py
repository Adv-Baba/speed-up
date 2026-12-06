#!/usr/bin/env python3
"""Fast (<1s, no model download) end-to-end test for GGUF v3 reader, dequantizers, and 4+1-bit conversion."""

from __future__ import annotations

import struct
import sys
import tempfile
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from nplus1_moe.gguf_reader import GGUFReader, dequantize_ggml
from nplus1_moe.q4p1 import Q4P1PacketLayout, quantize_4p1bit_sorted


def _pack_q4_0(arr: np.ndarray) -> bytes:
    flat = arr.astype(np.float32).reshape(-1, 32)
    max_abs = np.max(np.abs(flat), axis=1, keepdims=True)
    d = max_abs / 7.0
    inv_d = np.where(d > 0, 1.0 / d, 0.0)
    q = np.clip(np.round(flat * inv_d) + 8, 0, 15).astype(np.uint8)
    packed = (q[:, :16] & 0x0F) | ((q[:, 16:] & 0x0F) << 4)
    d16 = d.astype(np.float16).view(np.uint8)
    return np.concatenate([d16, packed], axis=1).tobytes()


def _write_str(buf: bytearray, s: str) -> None:
    b = s.encode("utf-8")
    buf.extend(struct.pack("<Q", len(b)))
    buf.extend(b)


def _write_tiny_moe_gguf(path: Path, n_experts: int = 2, d_model: int = 64, d_ff: int = 64) -> dict[str, np.ndarray]:
    rng = np.random.default_rng(42)
    wg = rng.normal(0, 0.1, (n_experts, d_ff, d_model)).astype(np.float32)
    wu = rng.normal(0, 0.1, (n_experts, d_ff, d_model)).astype(np.float32)
    wd = rng.normal(0, 0.1, (n_experts, d_model, d_ff)).astype(np.float32)

    tensors = [
        ("blk.0.ffn_gate_exps.weight", (d_model, d_ff, n_experts), 2, _pack_q4_0(wg)),
        ("blk.0.ffn_up_exps.weight", (d_model, d_ff, n_experts), 2, _pack_q4_0(wu)),
        ("blk.0.ffn_down_exps.weight", (d_ff, d_model, n_experts), 2, _pack_q4_0(wd)),
    ]

    buf = bytearray()
    buf.extend(b"GGUF")
    buf.extend(struct.pack("<IQQ", 3, len(tensors), 1))  # v3, 3 tensors, 1 KV
    _write_str(buf, "general.architecture")
    buf.extend(struct.pack("<I", 8))  # STRING
    _write_str(buf, "deepseek_v4")

    data = bytearray()
    for name, dims_gguf, gtype, raw in tensors:
        while len(data) % 32 != 0:
            data.append(0)
        offset = len(data)
        data.extend(raw)
        _write_str(buf, name)
        buf.extend(struct.pack("<I", len(dims_gguf)))
        for d in dims_gguf:
            buf.extend(struct.pack("<Q", d))
        buf.extend(struct.pack("<IQ", gtype, offset))

    while len(buf) % 32 != 0:
        buf.append(0)
    buf.extend(data)
    path.write_bytes(buf)
    return {"wg": wg, "wu": wu, "wd": wd}


def main():
    with tempfile.TemporaryDirectory() as td:
        gguf_path = Path(td) / "tiny_moe.gguf"
        refs = _write_tiny_moe_gguf(gguf_path, n_experts=2, d_model=64, d_ff=64)

        with GGUFReader([gguf_path]) as reader:
            info = reader.detect_moe_layout()
            assert info["kind"] == "stacked"
            assert info["arch"] == "deepseek_v4"
            assert info["layers"] == [0]
            assert info["num_experts"] == 2
            assert info["d_model"] == 64 and info["d_ff"] == 64

            # Verify per-expert slice reading + dequant accuracy
            wg0 = reader.read_expert_slice("blk.0.ffn_gate_exps.weight", 0)
            rel_err = np.linalg.norm(wg0 - refs["wg"][0]) / np.linalg.norm(refs["wg"][0])
            assert rel_err < 0.15, f"Q4_0 dequant rel_err too high: {rel_err}"

            # Verify 4+1-bit quantization of the GGUF expert slice
            m, v, s = quantize_4p1bit_sorted(wg0, 16)
            layout = Q4P1PacketLayout.build(64, 64)
            assert m.shape == (64, 2) and v.shape == (64, 2) and s.shape == (64,), f"shapes: {m.shape}, {v.shape}, {s.shape}"
            assert layout.aligned_bytes % 4096 == 0

            # Also verify MXFP4 dequantizer roundtrip on known E2M1 nibbles
            raw_mxfp4 = np.zeros((1, 17), dtype=np.uint8)
            raw_mxfp4[0, 0] = 127  # scale = 2^0 = 1.0
            raw_mxfp4[0, 1] = 0x24  # lo=4 -> 2.0, hi=2 -> 1.0
            dec = dequantize_ggml(raw_mxfp4, 39, (32,))
            assert dec[0] == 2.0 and dec[16] == 1.0, f"Unexpected MXFP4 decode: {dec[0]}, {dec[16]}"

    print(f"GGUF v3 Reader + Q4_0/MXFP4 Dequant + 4+1-bit Quantization Test (rel_err={rel_err:.4f}) -> PASS")


if __name__ == "__main__":
    main()
