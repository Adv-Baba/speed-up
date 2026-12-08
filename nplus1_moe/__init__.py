"""nplus1-moe: Custom 2+1-bit, 3+1-bit, 4+1-bit & 16+1-bit True/False Sparse Metal Quantization + Required-Pattern SSD Streaming."""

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
from .q16p1 import (
    Q16P1PacketLayout,
    Q16P1SSDStore,
    q16p1_batched_matvec,
    q16p1_fused_moe_forward,
    quantize_16p1bit_sorted,
)
from .q3p1 import (
    FastSlab3P1MoE,
    Q3P1PacketLayout,
    Q3P1SSDStore,
    quantize_3p1_dynamic_lsb,
)
from .moe_runtime import (
    FastSlab2P1MoE,
    FastSlab4P1MoE,
    FastSlab16P1MoE,
    configure_dynamic_slab,
    load_nplus1_model,
)
from .vlm_runtime import load_nplus1_vlm
from .api import EngineStats, GenerationResult, NPlus1Engine
from .gguf_reader import GGUFReader, GGUFTensorInfo, dequantize_ggml
from .converters import (
    DEFAULT_CONVERT_ROOT,
    ConvertConfig,
    DenseMapper,
    DenseMapperRegistry,
    EncoderRegistry,
    GGUFModelConverter,
    ModelConverter,
    PacketEncoder,
    Qwen4GGUFDenseMapper,
    SafetensorsModelConverter,
    create_converter,
    resolve_convert_out_dir,
)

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
    "Q16P1PacketLayout",
    "Q16P1SSDStore",
    "q16p1_batched_matvec",
    "q16p1_fused_moe_forward",
    "quantize_16p1bit_sorted",
    "FastSlab2P1MoE",
    "FastSlab3P1MoE",
    "FastSlab4P1MoE",
    "FastSlab16P1MoE",
    "Q3P1PacketLayout",
    "Q3P1SSDStore",
    "quantize_3p1_dynamic_lsb",
    "configure_dynamic_slab",
    "load_nplus1_model",
    "load_nplus1_vlm",
    "NPlus1Engine",
    "GenerationResult",
    "EngineStats",
    "GGUFReader",
    "GGUFTensorInfo",
    "dequantize_ggml",
    "DEFAULT_CONVERT_ROOT",
    "ConvertConfig",
    "PacketEncoder",
    "DenseMapper",
    "ModelConverter",
    "EncoderRegistry",
    "DenseMapperRegistry",
    "Qwen4GGUFDenseMapper",
    "GGUFModelConverter",
    "SafetensorsModelConverter",
    "create_converter",
    "resolve_convert_out_dir",
]
