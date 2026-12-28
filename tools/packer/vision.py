"""Vision encoder (`vision_bf16.bin`) weight packing."""

from __future__ import annotations

import os
import time
from typing import TYPE_CHECKING

from .io_utils import (
    BlobWriter,
    evict_file_cache,
    load_checkpoint_config,
    load_weight_map,
    open_safetensors,
    tensor_to_bytes,
    write_manifest,
)

if TYPE_CHECKING:
    import torch

_BLOCK_SUFFIXES = (
    "norm1.weight",
    "norm1.bias",
    "attn.qkv.weight",
    "attn.qkv.bias",
    "attn.proj.weight",
    "attn.proj.bias",
    "norm2.weight",
    "norm2.bias",
    "mlp.linear_fc1.weight",
    "mlp.linear_fc1.bias",
    "mlp.linear_fc2.weight",
    "mlp.linear_fc2.bias",
)

_MERGER_KEYS = (
    "model.visual.merger.norm.weight",
    "model.visual.merger.norm.bias",
    "model.visual.merger.linear_fc1.weight",
    "model.visual.merger.linear_fc1.bias",
    "model.visual.merger.linear_fc2.weight",
    "model.visual.merger.linear_fc2.bias",
)


def pack_vision(src_dir: str, out_dir: str) -> None:
    """Packs the 333 model.visual.* BF16 tensors -> vision_bf16.bin + manifest_vision.json.

    Blocks 0..26 are packed contiguously with identical per-block byte stride so the CUDA ViT
    can stream each block over PCIe in one async DMA transfer (double-buffered, ~0 permanent VRAM).
    """
    import torch

    t0 = time.time()
    src_dir = os.path.expanduser(src_dir)
    os.makedirs(out_dir, exist_ok=True)

    cfg = load_checkpoint_config(src_dir)
    vis_cfg = cfg["vision_config"]
    depth = int(vis_cfg["depth"])
    weight_map = load_weight_map(src_dir)

    vis_keys = [k for k in weight_map if k.startswith("model.visual.")]
    if not vis_keys:
        raise RuntimeError("No model.visual.* tensors found in checkpoint index")

    # Load all visual tensors into CPU RAM (~0.83 GiB total, spans 1-2 shards).
    raw_tensors: dict[str, torch.Tensor] = {}
    by_shard: dict[str, list[str]] = {}
    for k in vis_keys:
        by_shard.setdefault(weight_map[k], []).append(k)
    for shard_file, keys in sorted(by_shard.items()):
        shard_path = os.path.join(src_dir, shard_file)
        with open_safetensors(shard_path) as sf:
            for k in keys:
                raw_tensors[k] = sf.get_tensor(k)
        evict_file_cache(shard_path)

    vis_w = BlobWriter(out_dir, "vision_bf16.bin")
    tensors: list[dict] = []

    def write_t(key: str, shape_override: list[int] | None = None) -> dict:
        t = raw_tensors[key]
        if t.dtype != torch.bfloat16:
            t = t.to(torch.bfloat16)
        t = t.contiguous()
        raw, dt = tensor_to_bytes(t)
        shape = shape_override if shape_override is not None else list(t.shape)
        ent = vis_w.write_bytes(key, raw, dt, shape)
        tensors.append(ent)
        return ent

    # 1. Pre-block tensors (patch_embed, pos_embed)
    pe = raw_tensors["model.visual.patch_embed.proj.weight"]
    write_t(
        "model.visual.patch_embed.proj.weight",
        [int(pe.shape[0]), int(pe.numel() // pe.shape[0])],
    )
    write_t("model.visual.patch_embed.proj.bias")
    write_t("model.visual.pos_embed.weight")

    # 2. 27 ViT blocks packed with identical per-block layout and stride
    blocks_base_offset = None
    block_stride = None
    block_rel_offsets: dict[str, int] = {}

    for b in range(depth):
        vis_w._pad()
        b_start = vis_w.offset
        if b == 0:
            blocks_base_offset = b_start
        for suf in _BLOCK_SUFFIXES:
            ent = write_t(f"model.visual.blocks.{b}.{suf}")
            rel = int(ent["offset"]) - b_start
            if b == 0:
                block_rel_offsets[suf] = rel
            elif block_rel_offsets[suf] != rel:
                raise RuntimeError(
                    f"Block {b} layout mismatch on {suf}: {rel} vs {block_rel_offsets[suf]}"
                )
        vis_w._pad()
        stride_b = vis_w.offset - b_start
        if b == 0:
            block_stride = stride_b
        elif stride_b != block_stride:
            raise RuntimeError(
                f"Block {b} stride mismatch: {stride_b} vs {block_stride}"
            )

    # 3. Post-block merger tensors
    vis_w._pad()
    merger_base_offset = vis_w.offset
    for k in _MERGER_KEYS:
        write_t(k)
    vis_w._pad()
    merger_bytes = vis_w.offset - merger_base_offset

    vis_w.close()
    if len(tensors) != len(vis_keys):
        raise RuntimeError(
            f"Expected {len(vis_keys)} visual tensors, packed {len(tensors)}"
        )

    tensors.sort(key=lambda e: e["name"])
    manifest = {
        "format_version": 1,
        "vision_config": {
            "depth": depth,
            "hidden_size": int(vis_cfg["hidden_size"]),
            "intermediate_size": int(vis_cfg["intermediate_size"]),
            "num_heads": int(vis_cfg["num_heads"]),
            "out_hidden_size": int(vis_cfg["out_hidden_size"]),
            "patch_size": int(vis_cfg["patch_size"]),
            "temporal_patch_size": int(vis_cfg["temporal_patch_size"]),
            "spatial_merge_size": int(vis_cfg["spatial_merge_size"]),
            "num_position_embeddings": int(vis_cfg["num_position_embeddings"]),
            "rope_theta": 10000.0,
            "image_token_id": int(cfg["image_token_id"]),
            "vision_start_token_id": int(cfg["vision_start_token_id"]),
            "vision_end_token_id": int(cfg["vision_end_token_id"]),
        },
        "blocks_base_offset": int(blocks_base_offset),
        "block_stride": int(block_stride),
        "merger_base_offset": int(merger_base_offset),
        "merger_bytes": int(merger_bytes),
        "files": ["vision_bf16.bin"],
        "tensors": tensors,
    }
    out_path = write_manifest(out_dir, "manifest_vision.json", manifest)

    print(
        f"Packed vision_bf16.bin ({vis_w.offset / 2**30:.3f} GiB, {len(tensors)} tensors, "
        f"{depth} blocks x {block_stride / 1024**2:.2f} MiB) in {time.time() - t0:.1f}s -> {out_path}",
        flush=True,
    )
