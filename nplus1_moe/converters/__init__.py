"""SOLID conversion package for nplus1-moe (default output root: `models/convert/`)."""

from .base import (
    DEFAULT_CONVERT_ROOT,
    ConvertConfig,
    DenseMapper,
    ModelConverter,
    PacketEncoder,
    resolve_convert_out_dir,
)
from .encoders import (
    EncoderRegistry,
    Q2P1Encoder,
    Q3P1Encoder,
    Q4P1Encoder,
    Q16P1Encoder,
)
from .gguf_converter import GGUFModelConverter
from .mappers import (
    DenseMapperRegistry,
    Qwen4GGUFDenseMapper,
    RawGGUFDenseMapper,
)
from .safetensors_converter import SafetensorsModelConverter


def create_converter(cfg: ConvertConfig) -> ModelConverter:
    """Factory resolving the right PacketEncoder and source-format ModelConverter."""
    encoder = EncoderRegistry.get(cfg.bits)
    is_gguf = bool(cfg.gguf or cfg.gguf_pattern or (cfg.repo and cfg.repo.lower().endswith("-gguf")))
    return GGUFModelConverter(encoder) if is_gguf else SafetensorsModelConverter(encoder)


__all__ = [
    "DEFAULT_CONVERT_ROOT",
    "ConvertConfig",
    "PacketEncoder",
    "DenseMapper",
    "ModelConverter",
    "EncoderRegistry",
    "Q2P1Encoder",
    "Q3P1Encoder",
    "Q4P1Encoder",
    "Q16P1Encoder",
    "DenseMapperRegistry",
    "Qwen4GGUFDenseMapper",
    "RawGGUFDenseMapper",
    "GGUFModelConverter",
    "SafetensorsModelConverter",
    "create_converter",
    "resolve_convert_out_dir",
]
