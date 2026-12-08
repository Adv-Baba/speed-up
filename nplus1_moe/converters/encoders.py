"""Extensible N+1-bit PacketEncoders (Open/Closed Principle — register new bit patterns without touching converters)."""

from __future__ import annotations

import struct
from pathlib import Path
from typing import Any

import numpy as np

from ..q2p1 import (
    HEADER_SIZE,
    LEVELS_8_32,
    LEVELS_16_32,
    MAGIC_2P1,
    Q2P1PacketLayout,
    quantize_2p1bit_sorted,
)
from ..q3p1 import (
    MAGIC_3P1,
    Q3P1PacketLayout,
    quantize_3p1_dynamic_lsb,
)
from ..q4p1 import (
    MAGIC_4P1,
    Q4P1PacketLayout,
    quantize_4p1bit_sorted,
)
from ..q16p1 import (
    MAGIC_16P1,
    Q16P1PacketLayout,
    quantize_16p1bit_sorted,
)
from .base import PacketEncoder


def _pack_slices(layout: Any, tmap: dict[str, np.ndarray]) -> bytes:
    buf = bytearray(layout.aligned_bytes)
    for name, s, e, _sh, dt in layout.slices:
        buf[s:e] = np.ascontiguousarray(tmap[name], dtype=dt).tobytes()
    return bytes(buf)


class Q2P1Encoder(PacketEncoder):
    bits = "2p1"

    def build_layout_and_header(
        self, total_slots: int, d_model: int, d_ff: int, out_dir: Path, *, k_active: int = 16, lsb_rank: int = 16
    ) -> tuple[Any, Path, bytearray]:
        layout = Q2P1PacketLayout.build(d_model, d_ff, k_active=k_active)
        pack_path = out_dir / f"experts_2p1bit_k{k_active}.bin"
        lut = (LEVELS_16_32 if k_active == 16 else LEVELS_8_32).astype(np.float16)
        header = bytearray(HEADER_SIZE)
        header[:32] = struct.pack(
            "<8sIIIIII", MAGIC_2P1, 1, total_slots, d_model, d_ff, k_active, layout.aligned_bytes
        )
        header[64 : 64 + 8] = lut.tobytes()
        return layout, pack_path, header

    def encode_packet(
        self, layout: Any, wg: np.ndarray, wu: np.ndarray, wd: np.ndarray, *, k_active: int = 16, lsb_rank: int = 16
    ) -> bytes:
        gm, gv, gsc, _ = quantize_2p1bit_sorted(wg, k_active)
        um, uv, usc, _ = quantize_2p1bit_sorted(wu, k_active)
        dm, dv, dsc, _ = quantize_2p1bit_sorted(wd, k_active)
        return _pack_slices(layout, {
            "gate_mask": gm, "gate_val": gv, "gate_scale": gsc,
            "up_mask": um, "up_val": uv, "up_scale": usc,
            "down_mask": dm, "down_val": dv, "down_scale": dsc,
        })


class Q3P1Encoder(PacketEncoder):
    bits = "3p1"

    def build_layout_and_header(
        self, total_slots: int, d_model: int, d_ff: int, out_dir: Path, *, k_active: int = 16, lsb_rank: int = 16
    ) -> tuple[Any, Path, bytearray]:
        layout = Q3P1PacketLayout.build(d_model, d_ff, k_active=k_active, rank=lsb_rank)
        pack_path = out_dir / f"experts_3p1bit_k{k_active}_r{lsb_rank}.bin"
        lut = (LEVELS_16_32 if k_active == 16 else LEVELS_8_32).astype(np.float16)
        header = bytearray(HEADER_SIZE)
        header[:36] = struct.pack(
            "<8sIIIIIII", MAGIC_3P1, 1, total_slots, d_model, d_ff, k_active, lsb_rank, layout.aligned_bytes
        )
        header[64 : 64 + 8] = lut.tobytes()
        return layout, pack_path, header

    def encode_packet(
        self, layout: Any, wg: np.ndarray, wu: np.ndarray, wd: np.ndarray, *, k_active: int = 16, lsb_rank: int = 16
    ) -> bytes:
        gm, gv, gsc, gu, gv_r, _ = quantize_3p1_dynamic_lsb(wg, k_active=k_active, rank=lsb_rank)
        um, uv, usc, uu, uv_r, _ = quantize_3p1_dynamic_lsb(wu, k_active=k_active, rank=lsb_rank)
        dm, dv, dsc, du, dv_r, _ = quantize_3p1_dynamic_lsb(wd, k_active=k_active, rank=lsb_rank)
        return _pack_slices(layout, {
            "gate_mask": gm, "gate_val": gv, "gate_scale": gsc, "gate_u": gu, "gate_v": gv_r,
            "up_mask": um, "up_val": uv, "up_scale": usc, "up_u": uu, "up_v": uv_r,
            "down_mask": dm, "down_val": dv, "down_scale": dsc, "down_u": du, "down_v": dv_r,
        })


class Q4P1Encoder(PacketEncoder):
    bits = "4p1"

    def build_layout_and_header(
        self, total_slots: int, d_model: int, d_ff: int, out_dir: Path, *, k_active: int = 16, lsb_rank: int = 16
    ) -> tuple[Any, Path, bytearray]:
        if k_active != 16:
            raise ValueError("4p1 currently supports k_active=16 (50% skip).")
        layout = Q4P1PacketLayout.build(d_model, d_ff)
        pack_path = out_dir / "experts_4p1bit_k16.bin"
        header = bytearray(HEADER_SIZE)
        header[:28] = struct.pack("<8sIIIII", MAGIC_4P1, 1, total_slots, d_model, d_ff, layout.aligned_bytes)
        return layout, pack_path, header

    def encode_packet(
        self, layout: Any, wg: np.ndarray, wu: np.ndarray, wd: np.ndarray, *, k_active: int = 16, lsb_rank: int = 16
    ) -> bytes:
        gm, gv, gsc = quantize_4p1bit_sorted(wg, 16)
        um, uv, usc = quantize_4p1bit_sorted(wu, 16)
        dm, dv, dsc = quantize_4p1bit_sorted(wd, 16)
        return _pack_slices(layout, {
            "gate_mask": gm, "gate_val": gv, "gate_scale": gsc,
            "up_mask": um, "up_val": uv, "up_scale": usc,
            "down_mask": dm, "down_val": dv, "down_scale": dsc,
        })


class Q16P1Encoder(PacketEncoder):
    bits = "16p1"

    def build_layout_and_header(
        self, total_slots: int, d_model: int, d_ff: int, out_dir: Path, *, k_active: int = 16, lsb_rank: int = 16
    ) -> tuple[Any, Path, bytearray]:
        if k_active != 16:
            raise ValueError("16p1 currently supports k_active=16 (50% skip).")
        layout = Q16P1PacketLayout.build(d_model, d_ff)
        pack_path = out_dir / "experts_16p1bit_k16.bin"
        header = bytearray(HEADER_SIZE)
        header[:28] = struct.pack("<8sIIIII", MAGIC_16P1, 1, total_slots, d_model, d_ff, layout.aligned_bytes)
        return layout, pack_path, header

    def encode_packet(
        self, layout: Any, wg: np.ndarray, wu: np.ndarray, wd: np.ndarray, *, k_active: int = 16, lsb_rank: int = 16
    ) -> bytes:
        gm, gv = quantize_16p1bit_sorted(wg, 16)
        um, uv = quantize_16p1bit_sorted(wu, 16)
        dm, dv = quantize_16p1bit_sorted(wd, 16)
        return _pack_slices(layout, {
            "gate_mask": gm, "gate_val": gv,
            "up_mask": um, "up_val": uv,
            "down_mask": dm, "down_val": dv,
        })


class EncoderRegistry:
    """Registry mapping format names ('2p1', '3p1', '4p1', '16p1', ...) to PacketEncoder instances."""

    _encoders: dict[str, PacketEncoder] = {
        "2p1": Q2P1Encoder(),
        "3p1": Q3P1Encoder(),
        "4p1": Q4P1Encoder(),
        "16p1": Q16P1Encoder(),
    }

    @classmethod
    def register(cls, encoder: PacketEncoder) -> None:
        cls._encoders[encoder.bits] = encoder

    @classmethod
    def get(cls, bits: str) -> PacketEncoder:
        if bits not in cls._encoders:
            raise ValueError(f"Unsupported bits={bits!r}. Registered: {sorted(cls._encoders)}")
        return cls._encoders[bits]

    @classmethod
    def choices(cls) -> list[str]:
        return list(cls._encoders.keys())
