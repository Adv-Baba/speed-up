#!/usr/bin/env python3
"""Ultra-fast local transcoder: Custom 4+1-bit (3.0 bpw) -> Custom 2+1-bit (2.0 bpw) SSD packfile.

Zero network download, zero FP32 dequantization! Keeps the exact uint32 True/False masks
and maps every 4-bit active code (0..15) to its nearest 2-bit LEVELS_16_32 code via a
vectorized 256-entry byte LUT (~100x faster than re-quantizing from scratch).

Usage:
  python3 scripts/transcode_4p1_to_2p1.py --model-dir ./models/deepseek-v4-4p1
"""

from __future__ import annotations

import argparse
import os
import struct
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

HEADER_SIZE = 4096
PAGE_SIZE = 4096
MAGIC_2P1 = b"Q2P10001"
MAGIC_4P1 = b"Q4P10001"
LEVELS_16_32 = np.array([-1.0, -0.45, 0.45, 1.0], dtype=np.float32)


def _align_up(x: int, a: int) -> int:
    return (x + a - 1) // a * a


def _build_slices(d_model: int, d_ff: int, val_dt: np.dtype):
    nb_d, nb_f = d_model // 32, d_ff // 32
    specs = [
        ("gate_mask", (d_ff, nb_d), np.dtype(np.uint32)),
        ("gate_val", (d_ff, nb_d), val_dt),
        ("gate_scale", (d_ff,), np.dtype(np.float16)),
        ("up_mask", (d_ff, nb_d), np.dtype(np.uint32)),
        ("up_val", (d_ff, nb_d), val_dt),
        ("up_scale", (d_ff,), np.dtype(np.float16)),
        ("down_mask", (d_model, nb_f), np.dtype(np.uint32)),
        ("down_val", (d_model, nb_f), val_dt),
        ("down_scale", (d_model,), np.dtype(np.float16)),
    ]
    slices, off = [], 0
    for name, shape, dt in specs:
        off = _align_up(off, 8)
        sz = int(np.prod(shape)) * dt.itemsize
        slices.append((name, off, off + sz, shape, dt))
        off += sz
    return tuple(slices), _align_up(off, PAGE_SIZE)


def _build_byte_lut() -> np.ndarray:
    """Build 256-entry LUT mapping 1 byte (two 4-bit codes 0..15) -> 4 bits (two 2-bit codes 0..3)."""
    levels = LEVELS_16_32.astype(np.float32)  # [-1.0, -0.45, 0.45, 1.0]
    q4_to_q2 = np.empty(16, dtype=np.uint8)
    for q in range(16):
        w_norm = (q - 7.5) / 7.5
        q4_to_q2[q] = int(np.argmin(np.abs(levels - w_norm)))
    lut = np.empty(256, dtype=np.uint8)
    for b in range(256):
        c0 = q4_to_q2[b & 0x0F]
        c1 = q4_to_q2[(b >> 4) & 0x0F]
        lut[b] = c0 | (c1 << 2)
    return lut


_BYTE_LUT = _build_byte_lut()


def _transcode_vals_u64_to_u32(v64: np.ndarray) -> np.ndarray:
    """Vectorized uint64 (16 x 4-bit) -> uint32 (16 x 2-bit) via 256-entry byte LUT."""
    raw = np.ascontiguousarray(v64, dtype=np.uint64).view(np.uint8).reshape(*v64.shape, 8)
    nibs = _BYTE_LUT[raw]  # (*shape, 8), each entry in 0..15
    packed = nibs[..., 0::2] | (nibs[..., 1::2] << 4)  # (*shape, 4) uint8
    return np.ascontiguousarray(packed, dtype=np.uint8).view(np.uint32).reshape(v64.shape)


def main():
    parser = argparse.ArgumentParser(description="Fast local 4+1-bit -> 2+1-bit SSD packfile transcoder")
    parser.add_argument("--model-dir", required=True, help="Directory containing *4p1bit*.bin")
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()

    model_dir = Path(args.model_dir)
    matches = sorted(model_dir.glob("*4p1bit*.bin"))
    if not matches:
        raise FileNotFoundError(f"No *4p1bit*.bin found in {model_dir}")
    src_path = matches[0]
    dst_path = model_dir / "experts_2p1bit_k16.bin"

    fd_in = os.open(str(src_path), os.O_RDONLY)
    hdr_in = os.pread(fd_in, HEADER_SIZE, 0)
    magic, _ver, total_slots, d_model, d_ff, src_aligned = struct.unpack("<8sIIIII", hdr_in[:28])
    if magic != MAGIC_4P1:
        raise ValueError(f"Bad 4+1 magic {magic!r} in {src_path}")

    src_slices, src_aligned_calc = _build_slices(d_model, d_ff, np.dtype(np.uint64))
    assert src_aligned_calc == src_aligned
    dst_slices, dst_aligned = _build_slices(d_model, d_ff, np.dtype(np.uint32))

    hdr_out = bytearray(HEADER_SIZE)
    hdr_out[:32] = struct.pack(
        "<8sIIIIII", MAGIC_2P1, 1, total_slots, d_model, d_ff, 16, dst_aligned
    )
    hdr_out[64 : 64 + 8] = LEVELS_16_32.astype(np.float16).tobytes()

    print(
        f"[LOCAL TRANSCODE 4+1 -> 2+1] {src_path.name} ({src_path.stat().st_size / 1e9:.2f} GB) -> {dst_path.name}\n"
        f"  {total_slots:,} experts | d_model={d_model}, d_ff={d_ff} | "
        f"{src_aligned / 1e3:.1f} KB -> {dst_aligned / 1e3:.1f} KB/expert | "
        f"Target ~{(HEADER_SIZE + total_slots * dst_aligned) / 1e9:.2f} GB"
    )

    fd_out = os.open(str(dst_path), os.O_CREAT | os.O_RDWR | os.O_TRUNC, 0o644)
    os.pwrite(fd_out, hdr_out, 0)

    def _transcode_slot(slot: int) -> tuple[int, bytes]:
        raw_in = os.pread(fd_in, src_aligned, HEADER_SIZE + slot * src_aligned)
        src_map = {
            name: np.frombuffer(raw_in, dtype=dt, count=int(np.prod(sh)), offset=s).reshape(sh)
            for name, s, _e, sh, dt in src_slices
        }
        tmap = {}
        for proj in ("gate", "up", "down"):
            tmap[f"{proj}_mask"] = src_map[f"{proj}_mask"]
            tmap[f"{proj}_val"] = _transcode_vals_u64_to_u32(src_map[f"{proj}_val"])
            tmap[f"{proj}_scale"] = (src_map[f"{proj}_scale"].astype(np.float32) * 7.5).astype(np.float16)

        buf = bytearray(dst_aligned)
        for name, s, e, _sh, dt in dst_slices:
            buf[s:e] = np.ascontiguousarray(tmap[name], dtype=dt).tobytes()
        return slot, bytes(buf)

    t0 = time.perf_counter()
    batch = 256
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        for start in range(0, total_slots, batch):
            end = min(start + batch, total_slots)
            for slot, pkt in pool.map(_transcode_slot, range(start, end)):
                os.pwrite(fd_out, pkt, HEADER_SIZE + slot * dst_aligned)
            if (end % 1024 == 0) or end == total_slots:
                dt = time.perf_counter() - t0
                pct = end / total_slots * 100.0
                print(f"  [{end:5d}/{total_slots:,} ({pct:5.1f}%)] {dt:.1f}s elapsed ({end / max(dt, 1e-3):.0f} experts/s)")

    os.fsync(fd_out)
    os.close(fd_out)
    os.close(fd_in)
    print(
        f"\nDone in {time.perf_counter() - t0:.1f}s! "
        f"Saved {dst_path} ({dst_path.stat().st_size / 1e9:.2f} GB)"
    )


if __name__ == "__main__":
    main()
