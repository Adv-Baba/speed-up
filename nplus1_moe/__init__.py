"""nplus1-moe: Custom 2+1-bit & 4+1-bit True/False Sparse Metal Quantization + Required-Pattern SSD Streaming."""

from .q2p1 import (
    Q2P1PacketLayout,
    Q2P1SSDStore,
    q2p1_batched_matvec,
    q2p1_fused_moe_forward,
    quantize_2p1bit_sorted,
)
from .q4p1 import (
    Q4P1PacketLayout,
    Q4P1SSDStore,
    q4p1_batched_matvec,
    q4p1_fused_moe_forward,
    quantize_4p1bit_sorted,
)
from .moe_runtime import FastSlab2P1MoE, FastSlab4P1MoE, configure_dynamic_slab, load_nplus1_model
from .api import EngineStats, GenerationResult, NPlus1Engine
from .gguf_reader import GGUFReader, GGUFTensorInfo, dequantize_ggml

__all__ = [
    "Q2P1PacketLayout",
    "Q2P1SSDStore",
    "q2p1_batched_matvec",
    "q2p1_fused_moe_forward",
    "quantize_2p1bit_sorted",
    "Q4P1PacketLayout",
    "Q4P1SSDStore",
    "q4p1_batched_matvec",
    "q4p1_fused_moe_forward",
    "quantize_4p1bit_sorted",
    "FastSlab2P1MoE",
    "FastSlab4P1MoE",
    "configure_dynamic_slab",
    "load_nplus1_model",
    "NPlus1Engine",
    "GenerationResult",
    "EngineStats",
    "GGUFReader",
    "GGUFTensorInfo",
    "dequantize_ggml",
]
