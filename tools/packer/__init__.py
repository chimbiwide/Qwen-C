"""Offline weight packer package for Qwen-C."""

from __future__ import annotations

from .cli import build_parser, main
from .io_utils import ALIGN, BlobWriter, tensor_to_bytes
from .quant import NVFP4_GROUP, quantize_nvfp4_group16, quantize_rowwise_int8
from .trunk import (
    NUM_LAYERS,
    NUM_PLE_SHARDS,
    PLE_SHARD_ROWS,
    pack_all,
    pack_dense_int8_from_bf16,
    pack_draft_lmhead_from_bf16,
    pack_mtp,
    pack_runtime_int8,
)
from .vision import pack_vision

__all__ = [
    "ALIGN",
    "NUM_LAYERS",
    "NUM_PLE_SHARDS",
    "NVFP4_GROUP",
    "PLE_SHARD_ROWS",
    "BlobWriter",
    "build_parser",
    "main",
    "pack_all",
    "pack_dense_int8_from_bf16",
    "pack_draft_lmhead_from_bf16",
    "pack_mtp",
    "pack_runtime_int8",
    "pack_vision",
    "quantize_nvfp4_group16",
    "quantize_rowwise_int8",
    "tensor_to_bytes",
]
