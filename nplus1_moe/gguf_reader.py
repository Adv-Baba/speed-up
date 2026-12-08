"""Zero-dependency, memory-mapped GGUF v2/v3 reader & vectorized NumPy dequantizer.

Supports single-file and multi-shard GGUF MoE checkpoints without loading entire
3D expert tensors into RAM. Designed for streaming GGUF experts directly into
nplus1-moe's 4 KB-aligned 2+1-bit and 4+1-bit SSD packfiles.
"""

from __future__ import annotations

import math
import mmap
import re
import struct
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

GGUF_MAGIC = b"GGUF"

# GGUF metadata value types
_GGUF_TYPE_FMT = {
    0: "<B",  # UINT8
    1: "<b",  # INT8
    2: "<H",  # UINT16
    3: "<h",  # INT16
    4: "<I",  # UINT32
    5: "<i",  # INT32
    6: "<f",  # FLOAT32
    7: "<?",  # BOOL
    10: "<Q",  # UINT64
    11: "<q",  # INT64
    12: "<d",  # FLOAT64
}

# GGML tensor type IDs -> (name, block_size, type_size_bytes)
GGML_TYPES: dict[int, tuple[str, int, int]] = {
    0: ("F32", 1, 4),
    1: ("F16", 1, 2),
    2: ("Q4_0", 32, 18),
    3: ("Q4_1", 32, 20),
    6: ("Q5_0", 32, 22),
    7: ("Q5_1", 32, 24),
    8: ("Q8_0", 32, 34),
    9: ("Q8_1", 32, 36),
    10: ("Q2_K", 256, 84),
    11: ("Q3_K", 256, 110),
    12: ("Q4_K", 256, 144),
    13: ("Q5_K", 256, 176),
    14: ("Q6_K", 256, 210),
    16: ("IQ2_XXS", 256, 66),
    20: ("IQ4_NL", 32, 18),
    23: ("IQ4_XS", 256, 136),
    24: ("I8", 1, 1),
    25: ("I16", 1, 2),
    26: ("I32", 1, 4),
    27: ("I64", 1, 8),
    28: ("F64", 1, 8),
    30: ("BF16", 1, 2),
    39: ("MXFP4", 32, 17),
}

_MXFP4_LUT = np.array(
    [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0],
    dtype=np.float32,
)

_KVALUES_IQ4NL = np.array(
    [-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113],
    dtype=np.float32,
)

_IQ2_XXS_KSIGNS = np.frombuffer(
    b"\x00\x81\x82\x03\x84\x05\x06\x87\x88\x09\x0a\x8b\x0c\x8d\x8e\x0f"
    b"\x90\x11\x12\x93\x14\x95\x96\x17\x18\x99\x9a\x1b\x9c\x1d\x1e\x9f"
    b"\xa0\x21\x22\xa3\x24\xa5\xa6\x27\x28\xa9\xaa\x2b\xac\x2d\x2e\xaf"
    b"\x30\xb1\xb2\x33\xb4\x35\x36\xb7\xb8\x39\x3a\xbb\x3c\xbd\xbe\x3f"
    b"\xc0\x41\x42\xc3\x44\xc5\xc6\x47\x48\xc9\xca\x4b\xcc\x4d\x4e\xcf"
    b"\x50\xd1\xd2\x53\xd4\x55\x56\xd7\xd8\x59\x5a\xdb\x5c\xdd\xde\x5f"
    b"\x60\xe1\xe2\x63\xe4\x65\x66\xe7\xe8\x69\x6a\xeb\x6c\xed\xee\x6f"
    b"\xf0\x71\x72\xf3\x74\xf5\xf6\x77\x78\xf9\xfa\x7b\xfc\x7d\x7e\xff",
    dtype=np.uint8,
)

_IQ2_XXS_GRID_HEX = (
    b"00000200050008000a00110014002000220028002a0041004400500058006100"
    b"6400800082008a00a20001010401100115014001840198010002020222028202"
    b"010404041004210424044004420448046004810484049004a404000502050805"
    b"200546056905800591050906100640068406a406000805080808140828084108"
    b"440850085208880804094009020a140a01100410101021104010601084109010"
    b"951000110811201150115a118011241245120014081420142514491480141815"
    b"6215001616160118041810184018811800190519a019511a002002200a204420"
    b"6120802082202921482100220222012404241024402456240025412564259026"
    b"082820289428442a014004401040184021402440404048405640604081408440"
    b"9040004120416141804185410142104248425642684200440844204480449944"
    b"124524450046014804481048404845480049584961498249454a904a00500850"
    b"1150195020508050885004514251a4519152905492540a550156545600581158"
    b"195864584059085a046010604060686000615561186260620064056410651265"
    b"84654268008002800a8041808280048118814081118201840484108415844084"
    b"608400854685948509864086608602880489118a0490109024904090a1901691"
    b"8091459200942294449451958198209902a050a085a009a100a218a450a804a9"
)


def _build_iq2_xxs_grid() -> np.ndarray:
    raw = np.frombuffer(bytes.fromhex(_IQ2_XXS_GRID_HEX.decode("ascii")), dtype=np.uint8)
    shifts = np.array([0, 2, 4, 6], dtype=np.uint8)[None, :]
    idx = ((raw[:, None] >> shifts) & 0x03).reshape(256, 8)
    gmap = np.array([0x08, 0x19, 0x2B, 0x00], dtype=np.float32)
    return gmap[idx]


_IQ2_XXS_GRID = _build_iq2_xxs_grid()


@dataclass(frozen=True)
class GGUFTensorInfo:
    name: str
    dims_gguf: tuple[int, ...]  # GGML order (innermost first: ne0, ne1, ne2, ...)
    shape: tuple[int, ...]  # NumPy / PyTorch order (outermost first: reversed dims_gguf)
    ggml_type: int
    offset: int  # byte offset relative to file's tensor data section
    file_path: Path
    data_offset: int  # absolute byte offset of data section in file_path

    @property
    def type_name(self) -> str:
        return GGML_TYPES.get(self.ggml_type, (f"TYPE_{self.ggml_type}", 1, 1))[0]

    @property
    def n_elements(self) -> int:
        return math.prod(self.shape)

    @property
    def nbytes(self) -> int:
        _, bs, ts = GGML_TYPES[self.ggml_type]
        return (self.n_elements // bs) * ts


def _read_u32(buf: memoryview, pos: int) -> tuple[int, int]:
    return struct.unpack_from("<I", buf, pos)[0], pos + 4


def _read_u64(buf: memoryview, pos: int) -> tuple[int, int]:
    return struct.unpack_from("<Q", buf, pos)[0], pos + 8


def _read_str(buf: memoryview, pos: int) -> tuple[str, int]:
    n, pos = _read_u64(buf, pos)
    s = bytes(buf[pos : pos + n]).decode("utf-8", errors="replace")
    return s, pos + n


def _read_value(buf: memoryview, pos: int, vtype: int) -> tuple[Any, int]:
    if vtype == 8:  # STRING
        return _read_str(buf, pos)
    if vtype == 9:  # ARRAY
        elem_type, pos = _read_u32(buf, pos)
        count, pos = _read_u64(buf, pos)
        # Skip huge tokenizer vocab arrays quickly if needed, or decode cleanly
        if elem_type in _GGUF_TYPE_FMT:
            fmt = _GGUF_TYPE_FMT[elem_type]
            sz = struct.calcsize(fmt)
            if count > 4096:
                return f"<array[{count}]>", pos + count * sz
            vals = [struct.unpack_from(fmt, buf, pos + i * sz)[0] for i in range(count)]
            return vals, pos + count * sz
        if elem_type == 8:
            if count > 4096:
                for _ in range(count):
                    n, pos = _read_u64(buf, pos)
                    pos += n
                return f"<str_array[{count}]>", pos
            vals = []
            for _ in range(count):
                s, pos = _read_str(buf, pos)
                vals.append(s)
            return vals, pos
        vals = []
        for _ in range(count):
            v, pos = _read_value(buf, pos, elem_type)
            vals.append(v)
        return vals, pos
    fmt = _GGUF_TYPE_FMT[vtype]
    return struct.unpack_from(fmt, buf, pos)[0], pos + struct.calcsize(fmt)


def dequantize_ggml(raw: np.ndarray, ggml_type: int, shape: tuple[int, ...]) -> np.ndarray:
    """Dequantize a contiguous uint8 buffer of GGML blocks into float32 of `shape`."""
    raw = np.ascontiguousarray(raw, dtype=np.uint8)
    n_elems = math.prod(shape)

    if ggml_type == 0:  # F32
        return raw.view(np.float32).reshape(shape).copy()

    if ggml_type == 1:  # F16
        return raw.view(np.float16).astype(np.float32).reshape(shape)

    if ggml_type == 30:  # BF16
        u16 = raw.view(np.uint16).astype(np.uint32) << 16
        return u16.view(np.float32).reshape(shape)

    if ggml_type == 24:  # I8
        return raw.view(np.int8).astype(np.float32).reshape(shape)
    if ggml_type == 25:  # I16
        return raw.view(np.int16).astype(np.float32).reshape(shape)
    if ggml_type == 26:  # I32
        return raw.view(np.int32).astype(np.float32).reshape(shape)
    if ggml_type == 27:  # I64
        return raw.view(np.int64).astype(np.float32).reshape(shape)
    if ggml_type == 28:  # F64
        return raw.view(np.float64).astype(np.float32).reshape(shape)

    if ggml_type == 2:  # Q4_0 (32 weights = 2B f16 scale + 16B nibbles)
        nb = n_elems // 32
        b = raw.reshape(nb, 18)
        d = b[:, :2].copy().view(np.float16).astype(np.float32)  # (nb, 1)
        qs = b[:, 2:]  # (nb, 16)
        lo = (qs & 0x0F).astype(np.float32) - 8.0
        hi = ((qs >> 4) & 0x0F).astype(np.float32) - 8.0
        out = np.concatenate([lo, hi], axis=1) * d
        return out.reshape(shape)

    if ggml_type == 3:  # Q4_1 (32 weights = 2B f16 d + 2B f16 m + 16B nibbles)
        nb = n_elems // 32
        b = raw.reshape(nb, 20)
        d = b[:, :2].copy().view(np.float16).astype(np.float32)
        m = b[:, 2:4].copy().view(np.float16).astype(np.float32)
        qs = b[:, 4:]
        lo = (qs & 0x0F).astype(np.float32)
        hi = ((qs >> 4) & 0x0F).astype(np.float32)
        out = np.concatenate([lo, hi], axis=1) * d + m
        return out.reshape(shape)

    if ggml_type == 6:  # Q5_0 (2B d + 4B qh + 16B qs)
        nb = n_elems // 32
        b = raw.reshape(nb, 22)
        d = b[:, :2].copy().view(np.float16).astype(np.float32)
        qh = b[:, 2:6].copy().view(np.uint32)  # (nb, 1)
        qs = b[:, 6:]
        shifts_lo = np.arange(16, dtype=np.uint32)
        shifts_hi = np.arange(16, 32, dtype=np.uint32)
        h_lo = ((qh >> shifts_lo) & 1).astype(np.uint8) << 4
        h_hi = ((qh >> shifts_hi) & 1).astype(np.uint8) << 4
        lo = ((qs & 0x0F) | h_lo).astype(np.float32) - 16.0
        hi = (((qs >> 4) & 0x0F) | h_hi).astype(np.float32) - 16.0
        out = np.concatenate([lo, hi], axis=1) * d
        return out.reshape(shape)

    if ggml_type == 7:  # Q5_1 (2B d + 2B m + 4B qh + 16B qs)
        nb = n_elems // 32
        b = raw.reshape(nb, 24)
        d = b[:, :2].copy().view(np.float16).astype(np.float32)
        m = b[:, 2:4].copy().view(np.float16).astype(np.float32)
        qh = b[:, 4:8].copy().view(np.uint32)
        qs = b[:, 8:]
        shifts_lo = np.arange(16, dtype=np.uint32)
        shifts_hi = np.arange(16, 32, dtype=np.uint32)
        h_lo = ((qh >> shifts_lo) & 1).astype(np.uint8) << 4
        h_hi = ((qh >> shifts_hi) & 1).astype(np.uint8) << 4
        lo = ((qs & 0x0F) | h_lo).astype(np.float32)
        hi = (((qs >> 4) & 0x0F) | h_hi).astype(np.float32)
        out = np.concatenate([lo, hi], axis=1) * d + m
        return out.reshape(shape)

    if ggml_type == 8:  # Q8_0 (2B f16 d + 32B int8 qs)
        nb = n_elems // 32
        b = raw.reshape(nb, 34)
        d = b[:, :2].copy().view(np.float16).astype(np.float32)
        qs = b[:, 2:].view(np.int8).astype(np.float32)
        return (qs * d).reshape(shape)

    if ggml_type == 39:  # MXFP4 (1B E8M0 exponent + 16B E2M1 nibbles)
        nb = n_elems // 32
        b = raw.reshape(nb, 17)
        e = b[:, 0].astype(np.int32)
        # E8M0 scale = 2^(e - 127)
        scale = np.ldexp(np.ones(nb, dtype=np.float32), e - 127)[:, None]
        qs = b[:, 1:]
        lo = _MXFP4_LUT[qs & 0x0F]
        hi = _MXFP4_LUT[(qs >> 4) & 0x0F]
        out = np.concatenate([lo, hi], axis=1) * scale
        return out.reshape(shape)

    if ggml_type == 10:  # Q2_K (256 weights = 16B scales + 64B qs + 2B d + 2B dmin = 84B)
        nb = n_elems // 256
        b = raw.reshape(nb, 84)
        sc = b[:, 0:16]
        qs = b[:, 16:80]
        d = b[:, 80:82].copy().view(np.float16).astype(np.float32)
        dmin = b[:, 82:84].copy().view(np.float16).astype(np.float32)

        scales = (sc & 0x0F).astype(np.float32) * d
        mins = (sc >> 4).astype(np.float32) * dmin
        out = np.empty((nb, 256), dtype=np.float32)
        is_idx = 0
        pos = 0
        for n in range(2):
            q = qs[:, n * 32 : (n + 1) * 32]
            for shift in (0, 2, 4, 6):
                out[:, pos : pos + 16] = ((q[:, :16] >> shift) & 3).astype(np.float32) * scales[:, is_idx : is_idx + 1] - mins[:, is_idx : is_idx + 1]
                is_idx += 1
                pos += 16
                out[:, pos : pos + 16] = ((q[:, 16:32] >> shift) & 3).astype(np.float32) * scales[:, is_idx : is_idx + 1] - mins[:, is_idx : is_idx + 1]
                is_idx += 1
                pos += 16
        return out.reshape(shape)

    if ggml_type == 16:  # IQ2_XXS (256 weights = 2B fp16 d + 64B qs = 66B)
        nb = n_elems // 256
        b = raw.reshape(nb, 66)
        d = b[:, 0:2].copy().view(np.float16).astype(np.float32)  # (nb, 1)
        qs = b[:, 2:66].copy().view(np.uint32).reshape(nb, 8, 2)
        db = (d * (0.5 + (qs[..., 1] >> 28).astype(np.float32)) * 0.25)[:, :, None, None]  # (nb, 8, 1, 1)

        s_idx = (qs[..., 1][..., None] >> np.array([0, 7, 14, 21], dtype=np.uint32)) & np.uint32(0x7F)
        s_bytes = _IQ2_XXS_KSIGNS[s_idx]  # (nb, 8, 4) uint8
        s_bits = (s_bytes[..., None] >> np.arange(8, dtype=np.uint8)) & np.uint8(1)
        signs = np.where(s_bits == 0, np.float32(1.0), np.float32(-1.0))  # (nb, 8, 4, 8)

        g_idx = qs[..., 0].copy().view(np.uint8).reshape(nb, 8, 4)
        grid = _IQ2_XXS_GRID[g_idx]  # (nb, 8, 4, 8)
        return (db * grid * signs).reshape(shape)

    if ggml_type == 12:  # Q4_K (256 weights = 2B d + 2B dmin + 12B scales + 128B qs)
        nb = n_elems // 256
        b = raw.reshape(nb, 144)
        d = b[:, 0:2].copy().view(np.float16).astype(np.float32)
        dmin = b[:, 2:4].copy().view(np.float16).astype(np.float32)
        sc = b[:, 4:16]
        qs = b[:, 16:144]

        # Unpack 8 6-bit scales & mins
        scales = np.empty((nb, 8), dtype=np.float32)
        mins = np.empty((nb, 8), dtype=np.float32)
        scales[:, :4] = sc[:, :4] & 0x3F
        mins[:, :4] = sc[:, 4:8] & 0x3F
        scales[:, 4:] = (sc[:, 8:12] & 0x0F) | ((sc[:, :4] >> 6) << 4)
        mins[:, 4:] = (sc[:, 8:12] >> 4) | ((sc[:, 4:8] >> 6) << 4)
        scales *= d
        mins *= dmin

        out = np.empty((nb, 256), dtype=np.float32)
        for j in range(4):
            q_chunk = qs[:, j * 32 : (j + 1) * 32]
            out[:, j * 64 : j * 64 + 32] = (q_chunk & 0x0F).astype(np.float32) * scales[:, 2 * j : 2 * j + 1] - mins[:, 2 * j : 2 * j + 1]
            out[:, j * 64 + 32 : j * 64 + 64] = ((q_chunk >> 4) & 0x0F).astype(np.float32) * scales[:, 2 * j + 1 : 2 * j + 2] - mins[:, 2 * j + 1 : 2 * j + 2]
        return out.reshape(shape)

    if ggml_type == 13:  # Q5_K (256 weights = 2B d + 2B dmin + 12B sc + 32B qh + 128B qs)
        nb = n_elems // 256
        b = raw.reshape(nb, 176)
        d = b[:, 0:2].copy().view(np.float16).astype(np.float32)
        dmin = b[:, 2:4].copy().view(np.float16).astype(np.float32)
        sc = b[:, 4:16]
        qh = b[:, 16:48]
        qs = b[:, 48:176]

        scales = np.empty((nb, 8), dtype=np.float32)
        mins = np.empty((nb, 8), dtype=np.float32)
        scales[:, :4] = sc[:, :4] & 0x3F
        mins[:, :4] = sc[:, 4:8] & 0x3F
        scales[:, 4:] = (sc[:, 8:12] & 0x0F) | ((sc[:, :4] >> 6) << 4)
        mins[:, 4:] = (sc[:, 8:12] >> 4) | ((sc[:, 4:8] >> 6) << 4)
        scales *= d
        mins *= dmin

        out = np.empty((nb, 256), dtype=np.float32)
        for j in range(4):
            q_chunk = qs[:, j * 32 : (j + 1) * 32]
            h_lo = ((qh >> (2 * j)) & 1) << 4
            h_hi = ((qh >> (2 * j + 1)) & 1) << 4
            out[:, j * 64 : j * 64 + 32] = ((q_chunk & 0x0F) | h_lo).astype(np.float32) * scales[:, 2 * j : 2 * j + 1] - mins[:, 2 * j : 2 * j + 1]
            out[:, j * 64 + 32 : j * 64 + 64] = (((q_chunk >> 4) & 0x0F) | h_hi).astype(np.float32) * scales[:, 2 * j + 1 : 2 * j + 2] - mins[:, 2 * j + 1 : 2 * j + 2]
        return out.reshape(shape)

    if ggml_type == 14:  # Q6_K (256 weights = 128B ql + 64B qh + 16B scales + 2B d)
        nb = n_elems // 256
        b = raw.reshape(nb, 210)
        ql = b[:, 0:128]
        qh = b[:, 128:192]
        sc = b[:, 192:208].view(np.int8).astype(np.float32)
        d = b[:, 208:210].copy().view(np.float16).astype(np.float32)

        out = np.empty((nb, 256), dtype=np.float32)
        for n in range(2):
            ql_n = ql[:, n * 64 : (n + 1) * 64]
            qh_n = qh[:, n * 32 : (n + 1) * 32]
            sc_n = sc[:, n * 8 : (n + 1) * 8]
            q1 = ((ql_n[:, :32] & 0x0F) | (((qh_n >> 0) & 3) << 4)).astype(np.float32) - 32.0
            q2 = ((ql_n[:, 32:] & 0x0F) | (((qh_n >> 2) & 3) << 4)).astype(np.float32) - 32.0
            q3 = ((ql_n[:, :32] >> 4) | (((qh_n >> 4) & 3) << 4)).astype(np.float32) - 32.0
            q4 = ((ql_n[:, 32:] >> 4) | (((qh_n >> 6) & 3) << 4)).astype(np.float32) - 32.0

            base = n * 128
            out[:, base + 0 : base + 16] = d * sc_n[:, 0:1] * q1[:, :16]
            out[:, base + 16 : base + 32] = d * sc_n[:, 1:2] * q1[:, 16:]
            out[:, base + 32 : base + 48] = d * sc_n[:, 2:3] * q2[:, :16]
            out[:, base + 48 : base + 64] = d * sc_n[:, 3:4] * q2[:, 16:]
            out[:, base + 64 : base + 80] = d * sc_n[:, 4:5] * q3[:, :16]
            out[:, base + 80 : base + 96] = d * sc_n[:, 5:6] * q3[:, 16:]
            out[:, base + 96 : base + 112] = d * sc_n[:, 6:7] * q4[:, :16]
            out[:, base + 112 : base + 128] = d * sc_n[:, 7:8] * q4[:, 16:]
        return out.reshape(shape)

    if ggml_type == 20:  # IQ4_NL (32 weights = 2B fp16 d + 16B qs = 18B)
        nb = n_elems // 32
        b = raw.reshape(nb, 18)
        d = b[:, 0:2].copy().view(np.float16).astype(np.float32)  # (nb, 1)
        qs = b[:, 2:18]  # (nb, 16)
        lo = _KVALUES_IQ4NL[qs & 0x0F]
        hi = _KVALUES_IQ4NL[qs >> 4]
        return (np.concatenate([lo, hi], axis=1) * d).reshape(shape)

    if ggml_type == 23:  # IQ4_XS (256 weights = 2B fp16 d + 2B uint16 scales_h + 4B uint8 scales_l + 128B qs = 136B)
        nb = n_elems // 256
        b = raw.reshape(nb, 136)
        d = b[:, 0:2].copy().view(np.float16).astype(np.float32)  # (nb, 1)
        scales_h = b[:, 2:4].copy().view(np.uint16)[:, 0]  # (nb,)
        scales_l = b[:, 4:8]  # (nb, 4)
        qs = b[:, 8:136]  # (nb, 128)

        out = np.empty((nb, 256), dtype=np.float32)
        for ib in range(8):
            ls_lo = (scales_l[:, ib // 2] >> (4 * (ib % 2))) & 0x0F
            ls_hi = ((scales_h >> (2 * ib)) & 0x03).astype(np.uint16) << 4
            dl = d[:, 0] * ((ls_lo.astype(np.int32) | ls_hi.astype(np.int32)) - 32).astype(np.float32)
            q_ib = qs[:, ib * 16 : (ib + 1) * 16]
            out[:, ib * 32 : ib * 32 + 16] = _KVALUES_IQ4NL[q_ib & 0x0F] * dl[:, None]
            out[:, ib * 32 + 16 : ib * 32 + 32] = _KVALUES_IQ4NL[q_ib >> 4] * dl[:, None]
        return out.reshape(shape)

    # Optional fallback if python `gguf` package is installed (e.g., for IQ2/IQ3/IQ4 types)
    try:
        import gguf as _gguf

        return _gguf.dequantize(raw, _gguf.GGMLQuantizationType(ggml_type)).astype(np.float32).reshape(shape)
    except Exception as e:
        raise NotImplementedError(
            f"Unsupported GGML tensor type {ggml_type}. Install `pip install gguf` for exotic IQ* formats "
            f"or use Q4_0/Q4_K/Q5_K/Q6_K/Q8_0/MXFP4/F16/BF16 GGUF files."
        ) from e


class GGUFReader:
    """Memory-mapped reader for single or multi-shard GGUF v2/v3 files."""

    def __init__(self, paths: list[Path]):
        if not paths:
            raise ValueError("No GGUF files provided")
        self.paths = [Path(p) for p in paths]
        self.metadata: dict[str, Any] = {}
        self.tensors: dict[str, GGUFTensorInfo] = {}
        self._files: dict[Path, Any] = {}
        self._mmaps: dict[Path, mmap.mmap] = {}

        for p in self.paths:
            self._parse_file(p)

    def _parse_file(self, path: Path) -> None:
        f = open(path, "rb")
        mm = mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ)
        self._files[path] = f
        self._mmaps[path] = mm
        buf = memoryview(mm)

        if bytes(buf[:4]) != GGUF_MAGIC:
            raise ValueError(f"{path} is not a valid GGUF file (bad magic)")
        version, pos = _read_u32(buf, 4)
        if version not in (2, 3):
            raise ValueError(f"Unsupported GGUF version {version} in {path}")

        n_tensors, pos = _read_u64(buf, pos)
        n_kv, pos = _read_u64(buf, pos)

        file_meta: dict[str, Any] = {}
        for _ in range(n_kv):
            key, pos = _read_str(buf, pos)
            vtype, pos = _read_u32(buf, pos)
            val, pos = _read_value(buf, pos, vtype)
            file_meta[key] = val
            if key not in self.metadata:
                self.metadata[key] = val

        alignment = int(file_meta.get("general.alignment", 32))

        raw_infos = []
        for _ in range(n_tensors):
            name, pos = _read_str(buf, pos)
            n_dims, pos = _read_u32(buf, pos)
            dims = []
            for _ in range(n_dims):
                d, pos = _read_u64(buf, pos)
                dims.append(d)
            ggml_type, pos = _read_u32(buf, pos)
            offset, pos = _read_u64(buf, pos)
            raw_infos.append((name, tuple(dims), ggml_type, offset))

        data_offset = (pos + alignment - 1) // alignment * alignment
        for name, dims, ggml_type, offset in raw_infos:
            self.tensors[name] = GGUFTensorInfo(
                name=name,
                dims_gguf=dims,
                shape=tuple(reversed(dims)),
                ggml_type=ggml_type,
                offset=offset,
                file_path=path,
                data_offset=data_offset,
            )

    def read_tensor(self, name: str) -> np.ndarray:
        """Read and dequantize an entire tensor into float32."""
        info = self.tensors[name]
        mm = self._mmaps[info.file_path]
        start = info.data_offset + info.offset
        raw = np.frombuffer(mm, dtype=np.uint8, count=info.nbytes, offset=start)
        return dequantize_ggml(raw, info.ggml_type, info.shape)

    def read_expert_slice(self, name: str, expert_idx: int) -> np.ndarray:
        """Read and dequantize ONLY a single expert slice [expert_idx] from a 3D (E, N, K) tensor."""
        info = self.tensors[name]
        if len(info.shape) != 3:
            raise ValueError(f"Expected 3D stacked expert tensor for {name}, got shape {info.shape}")
        num_experts, n_out, k_in = info.shape
        if not (0 <= expert_idx < num_experts):
            raise IndexError(f"expert_idx {expert_idx} out of range for {num_experts}")
        bytes_per_expert = info.nbytes // num_experts
        mm = self._mmaps[info.file_path]
        start = info.data_offset + info.offset + expert_idx * bytes_per_expert
        raw = np.frombuffer(mm, dtype=np.uint8, count=bytes_per_expert, offset=start)
        return dequantize_ggml(raw, info.ggml_type, (n_out, k_in))

    def detect_moe_layout(self) -> dict[str, Any]:
        """Inspect GGUF tensors to find MoE layer indices, expert count, d_model, d_ff, and layout kind."""
        nextn_layers = set()
        for name in self.tensors:
            mn = re.match(r"^blk\.(\d+)\.nextn\.", name)
            if mn:
                nextn_layers.add(int(mn.group(1)))

        stacked_layers = set()
        split_layers: dict[int, set[int]] = {}
        for name in self.tensors:
            m = re.match(r"^blk\.(\d+)\.ffn_gate_exps\.weight$", name)
            if m:
                l_idx = int(m.group(1))
                if l_idx not in nextn_layers:
                    stacked_layers.add(l_idx)
                continue
            m2 = re.match(r"^blk\.(\d+)\.ffn_gate\.(\d+)\.weight$", name)
            if m2:
                l_idx = int(m2.group(1))
                if l_idx not in nextn_layers:
                    split_layers.setdefault(l_idx, set()).add(int(m2.group(2)))

        if stacked_layers:
            layers = sorted(stacked_layers)
            sample = self.tensors[f"blk.{layers[0]}.ffn_gate_exps.weight"]
            num_experts, d_ff, d_model = sample.shape
            return {
                "kind": "stacked",
                "layers": layers,
                "num_experts": num_experts,
                "d_model": d_model,
                "d_ff": d_ff,
                "arch": self.metadata.get("general.architecture", "unknown"),
            }

        if split_layers:
            layers = sorted(split_layers.keys())
            eids = sorted(split_layers[layers[0]])
            sample = self.tensors[f"blk.{layers[0]}.ffn_gate.{eids[0]}.weight"]
            d_ff, d_model = sample.shape
            return {
                "kind": "split",
                "layers": layers,
                "num_experts": len(eids),
                "d_model": d_model,
                "d_ff": d_ff,
                "arch": self.metadata.get("general.architecture", "unknown"),
            }

        raise ValueError("No MoE expert tensors (ffn_gate_exps.weight or ffn_gate.{e}.weight) found in GGUF.")

    def close(self) -> None:
        for mm in self._mmaps.values():
            mm.close()
        for f in self._files.values():
            f.close()
        self._mmaps.clear()
        self._files.clear()

    def __enter__(self) -> "GGUFReader":
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self.close()
