"""Trunk dense/experts/embed/PLE/MTP/draft-lmhead weight packing."""

from __future__ import annotations

import os
import shutil
import time
from typing import TYPE_CHECKING

from .io_utils import (
    BlobWriter,
    ReuseContext,
    build_text_manifest_config,
    evict_file_cache,
    group_trunk_keys_by_shard,
    load_checkpoint_config,
    load_json,
    load_weight_map,
    open_safetensors,
    read_blob_slice,
    read_model_revision,
    tensor_to_bytes,
    write_manifest,
)
from .quant import (
    NVFP4_GROUP,
    quantize_nvfp4_2d,
    quantize_ple_shard_fp8,
    write_nvfp4_expert,
    write_rowwise_int8,
)
from .vision import pack_vision

if TYPE_CHECKING:
    import torch

NUM_LAYERS = 40
NUM_PLE_SHARDS = 128
PLE_SHARD_ROWS = 1250028

_EXPERT_SUFFIXES = (".mlp.experts.gate_up_proj", ".mlp.experts.down_proj")


def _ple_shard_keys() -> list[str]:
    return [
        f"model.language_model.layers.1.ple.ple_embedding.ngram_embedding.shard_{i}.weight"
        for i in range(NUM_PLE_SHARDS)
    ]


def _pack_ple_fp8(
    src_dir: str,
    out_dir: str,
    weight_map: dict[str, str],
    ple_keys: list[str] | None = None,
) -> tuple[dict, float]:
    """Stream all 128 PLE n-gram BF16 shards in strict numerical order into ple_fp8.bin."""
    t0 = time.time()
    keys = ple_keys if ple_keys is not None else _ple_shard_keys()
    ple_w = BlobWriter(out_dir, "ple_fp8.bin")
    ple_entry = ple_w.begin_stream(
        "layers.1.ple.ple_embedding.ngram_embedding.weight",
        dtype="fp8_e4m3",
        shape=[NUM_PLE_SHARDS * PLE_SHARD_ROWS, 128],
    )
    ple_max_abs = 0.0
    open_handles: dict[str, object] = {}
    try:
        for shard_idx, ckpt_key in enumerate(keys):
            shard_path = os.path.join(src_dir, weight_map[ckpt_key])
            if shard_path not in open_handles:
                # Evict previously finished shard files to keep RAM low.
                for prev_path, prev_h in list(open_handles.items()):
                    prev_h.__exit__(None, None, None)
                    evict_file_cache(prev_path)
                    del open_handles[prev_path]
                h = open_safetensors(shard_path)
                h.__enter__()
                open_handles[shard_path] = h
            t_bf16 = open_handles[shard_path].get_tensor(ckpt_key)
            t_fp8, m = quantize_ple_shard_fp8(t_bf16, shard_idx, PLE_SHARD_ROWS)
            ple_max_abs = max(ple_max_abs, m)
            ple_w.write_stream_chunk(ple_entry, t_fp8)
            if (shard_idx + 1) % 32 == 0:
                print(
                    f"  PLE FP8 packed {shard_idx + 1}/{NUM_PLE_SHARDS} shards "
                    f"({time.time() - t0:.1f}s, max_abs={ple_max_abs:.4f})",
                    flush=True,
                )
    finally:
        for prev_path, prev_h in list(open_handles.items()):
            prev_h.__exit__(None, None, None)
            evict_file_cache(prev_path)
    ple_w.close()
    print(
        f"PLE FP8 done: {ple_entry['nbytes'] / 2**30:.2f} GiB in {time.time() - t0:.1f}s",
        flush=True,
    )
    return ple_entry, ple_max_abs


def _pack_draft_lmhead_tensor(w_bf16: torch.Tensor, out_dir: str) -> None:
    """Quantizes [V, H] BF16 lm_head.weight to group-16 NVFP4 for lossless MTP drafting."""
    t0 = time.time()
    N, K = int(w_bf16.shape[0]), int(w_bf16.shape[1])
    qdata_out, scales_out, tscale, cos = quantize_nvfp4_2d(w_bf16)
    n_groups = K // NVFP4_GROUP

    bw = BlobWriter(out_dir, "lm_head_draft_nvfp4.bin")
    tensors = [
        bw.write_bytes(
            "lm_head.weight.qdata", qdata_out.numpy().tobytes(), "nvfp4_u8", [N, K // 2]
        ),
        bw.write_bytes(
            "lm_head.weight.scales",
            scales_out.numpy().tobytes(),
            "fp8_e4m3",
            [N, n_groups],
        ),
        bw.write_bytes(
            "lm_head.weight.tensor_scale", tscale.numpy().tobytes(), "f32", [1]
        ),
    ]
    bw.close()
    tensors.sort(key=lambda e: e["name"])
    manifest = {
        "format_version": 1,
        "nvfp4_group_size": NVFP4_GROUP,
        "files": ["lm_head_draft_nvfp4.bin"],
        "tensors": tensors,
    }
    out_path = write_manifest(out_dir, "manifest_draft_lmhead.json", manifest)
    print(
        f"Packed lm_head_draft_nvfp4.bin ({bw.offset / 2**30:.3f} GiB, shape=[{N},{K}], cos={cos:.6f}) "
        f"in {time.time() - t0:.1f}s -> {out_path}",
        flush=True,
    )


def pack_all(src_dir: str, out_dir: str) -> None:
    """Pack BF16 trunk + NVFP4 experts + BF16 embed + FP8 PLE into `out_dir`."""
    t_start = time.time()
    src_dir = os.path.expanduser(src_dir)
    os.makedirs(out_dir, exist_ok=True)

    text_cfg = load_checkpoint_config(src_dir)["text_config"]
    weight_map = load_weight_map(src_dir)
    revision = read_model_revision(
        src_dir, (".cache/huggingface/download/config.json.metadata",)
    )

    manifest_tensors: list[dict] = []

    # 1. Pack 128 PLE n-gram embedding shards in strict numerical order -> ple_fp8.bin.
    ple_entry, ple_max_abs = _pack_ple_fp8(src_dir, out_dir, weight_map)
    manifest_tensors.append(ple_entry)

    # 2. Pack embed_tokens, dense trunk (BF16 + PLE I64), and NVFP4 routed experts, streaming by shard file.
    t1 = time.time()
    dense_w = BlobWriter(out_dir, "dense_bf16.bin")
    experts_w = BlobWriter(out_dir, "experts_nvfp4.bin")
    embed_w = BlobWriter(out_dir, "embed_tokens.bin")
    by_shard = group_trunk_keys_by_shard(weight_map)

    n_experts_packed = 0
    for shard_file in sorted(by_shard.keys()):
        shard_path = os.path.join(src_dir, shard_file)
        with open_safetensors(shard_path) as sf:
            for ckpt_key, name in sorted(by_shard[shard_file]):
                t = sf.get_tensor(ckpt_key)
                if name == "embed_tokens.weight":
                    raw, dt = tensor_to_bytes(t)
                    manifest_tensors.append(
                        embed_w.write_bytes(name, raw, dt, list(t.shape))
                    )
                elif name.endswith(_EXPERT_SUFFIXES):
                    manifest_tensors.extend(write_nvfp4_expert(experts_w, name, t))
                    n_experts_packed += 1
                else:
                    raw, dt = tensor_to_bytes(t)
                    manifest_tensors.append(
                        dense_w.write_bytes(name, raw, dt, list(t.shape))
                    )
        evict_file_cache(shard_path)

    dense_w.close()
    experts_w.close()
    embed_w.close()
    if n_experts_packed != NUM_LAYERS * 2:
        raise RuntimeError(
            f"Expected {NUM_LAYERS * 2} expert tensors, packed {n_experts_packed}"
        )

    manifest_tensors.sort(key=lambda e: e["name"])
    manifest = {
        "format_version": 1,
        "model_revision": revision,
        "ple_max_abs": round(ple_max_abs, 6),
        "nvfp4_group_size": NVFP4_GROUP,
        "config": build_text_manifest_config(text_cfg),
        "files": [
            "dense_bf16.bin",
            "experts_nvfp4.bin",
            "embed_tokens.bin",
            "ple_fp8.bin",
        ],
        "tensors": manifest_tensors,
    }
    manifest_path = write_manifest(out_dir, "manifest.json", manifest)

    print(
        f"Trunk+experts packed in {time.time() - t1:.1f}s "
        f"(dense {dense_w.offset / 2**30:.2f} GiB, experts {experts_w.offset / 2**30:.2f} GiB, "
        f"embed {embed_w.offset / 2**30:.2f} GiB). Total time {time.time() - t_start:.1f}s -> {manifest_path}",
        flush=True,
    )


def pack_dense_int8_from_bf16(out_dir: str) -> None:
    """Builds dense_int8.bin + manifest_int8.json from existing dense_bf16.bin + manifest.json."""
    import numpy as np
    import torch

    t0 = time.time()
    m = load_json(os.path.join(out_dir, "manifest.json"))
    bf16_blob_path = os.path.join(out_dir, "dense_bf16.bin")

    dense_i8 = BlobWriter(out_dir, "dense_int8.bin")
    new_tensors: list[dict] = []
    min_cos = 1.0
    min_cos_name = ""
    n_quant = 0

    with open(bf16_blob_path, "rb") as bf:
        for t in m["tensors"]:
            if t["file"] != "dense_bf16.bin":
                new_tensors.append(dict(t))
                continue
            raw = read_blob_slice(bf, t)
            if t["dtype"] == "bf16" and len(t["shape"]) == 2:
                arr = np.frombuffer(raw, dtype=np.uint16).copy().reshape(t["shape"])
                w_bf16 = torch.from_numpy(arr).view(torch.bfloat16)
                entries, cos = write_rowwise_int8(dense_i8, t["name"], w_bf16)
                if cos < min_cos:
                    min_cos = cos
                    min_cos_name = t["name"]
                n_quant += 1
                new_tensors.extend(entries)
            else:
                new_tensors.append(
                    dense_i8.write_bytes(t["name"], raw, t["dtype"], list(t["shape"]))
                )

    dense_i8.close()
    new_tensors.sort(key=lambda e: e["name"])
    out_manifest = dict(m)
    out_manifest["format_version"] = 2
    out_manifest["dense_dtype"] = "int8"
    out_manifest["files"] = [
        "dense_int8.bin",
        "experts_nvfp4.bin",
        "embed_tokens.bin",
        "ple_fp8.bin",
    ]
    out_manifest["tensors"] = new_tensors
    out_manifest_path = write_manifest(out_dir, "manifest_int8.json", out_manifest)

    print(
        f"Packed dense_int8.bin ({dense_i8.offset / 2**30:.3f} GiB, {n_quant} 2D matrices, "
        f"min_cos={min_cos:.7f} at {min_cos_name}) in {time.time() - t0:.1f}s -> {out_manifest_path}",
        flush=True,
    )


def pack_mtp(src_dir: str, out_dir: str) -> None:
    """Packs the 31 mtp.* tensors -> mtp_dense_int8.bin + mtp_experts_nvfp4.bin + manifest_mtp.json."""
    import torch

    t0 = time.time()
    src_dir = os.path.expanduser(src_dir)
    os.makedirs(out_dir, exist_ok=True)

    text_cfg = load_checkpoint_config(src_dir)["text_config"]
    weight_map = load_weight_map(src_dir)

    by_shard: dict[str, list[str]] = {}
    for ckpt_key, shard_file in weight_map.items():
        if ckpt_key.startswith("mtp."):
            by_shard.setdefault(shard_file, []).append(ckpt_key)

    total_keys = sum(len(v) for v in by_shard.values())
    if total_keys != 31:
        raise RuntimeError(f"Expected 31 mtp.* tensors, found {total_keys}")

    dense_w = BlobWriter(out_dir, "mtp_dense_int8.bin")
    experts_w = BlobWriter(out_dir, "mtp_experts_nvfp4.bin")
    tensors: list[dict] = []
    min_cos = 1.0
    min_cos_name = ""
    n_i8 = 0
    n_exp = 0

    for shard_file in sorted(by_shard.keys()):
        shard_path = os.path.join(src_dir, shard_file)
        with open_safetensors(shard_path) as sf:
            for ckpt_key in sorted(by_shard[shard_file]):
                t = sf.get_tensor(ckpt_key)
                if ckpt_key.endswith(_EXPERT_SUFFIXES):
                    tensors.extend(write_nvfp4_expert(experts_w, ckpt_key, t))
                    n_exp += 1
                elif t.dtype == torch.bfloat16 and t.ndim == 2:
                    entries, cos = write_rowwise_int8(dense_w, ckpt_key, t)
                    if cos < min_cos:
                        min_cos = cos
                        min_cos_name = ckpt_key
                    n_i8 += 1
                    tensors.extend(entries)
                else:
                    raw, dt = tensor_to_bytes(t)
                    tensors.append(
                        dense_w.write_bytes(ckpt_key, raw, dt, list(t.shape))
                    )
        evict_file_cache(shard_path)

    dense_w.close()
    experts_w.close()
    if n_exp != 2:
        raise RuntimeError(f"Expected 2 MTP expert tensors, packed {n_exp}")

    tensors.sort(key=lambda e: e["name"])
    mtp_cfg = text_cfg.get("mtp") or {}
    manifest = {
        "format_version": 1,
        "nvfp4_group_size": NVFP4_GROUP,
        "mtp_num_hidden_layers": int(text_cfg.get("mtp_num_hidden_layers", 1)),
        "mtp_rope_theta": float(
            mtp_cfg.get("rope_theta", text_cfg["rope_parameters"]["rope_theta"])
        ),
        "files": ["mtp_dense_int8.bin", "mtp_experts_nvfp4.bin"],
        "tensors": tensors,
    }
    out_path = write_manifest(out_dir, "manifest_mtp.json", manifest)

    print(
        f"Packed MTP in {time.time() - t0:.1f}s: dense_int8 {dense_w.offset / 2**30:.3f} GiB "
        f"({n_i8} 2D mats, min_cos={min_cos:.7f} at {min_cos_name}), "
        f"experts_nvfp4 {experts_w.offset / 2**30:.3f} GiB -> {out_path}",
        flush=True,
    )


def pack_draft_lmhead_from_bf16(out_dir: str) -> None:
    """Quantizes lm_head.weight [248320, 2048] from dense_bf16.bin to group-16 NVFP4 for lossless MTP drafting."""
    import numpy as np
    import torch

    m = load_json(os.path.join(out_dir, "manifest.json"))
    bf16_blob_path = os.path.join(out_dir, "dense_bf16.bin")

    lm_ent = next((t for t in m["tensors"] if t["name"] == "lm_head.weight"), None)
    if (
        lm_ent is None
        or lm_ent["file"] != "dense_bf16.bin"
        or lm_ent["dtype"] != "bf16"
    ):
        raise RuntimeError("lm_head.weight BF16 entry not found in manifest.json")
    N, K = int(lm_ent["shape"][0]), int(lm_ent["shape"][1])

    with open(bf16_blob_path, "rb") as bf:
        bf.seek(int(lm_ent["offset"]))
        raw = bf.read(int(lm_ent["nbytes"]))
        if len(raw) != int(lm_ent["nbytes"]):
            raise EOFError("short read for lm_head.weight")
    w_bf16 = torch.from_numpy(
        np.frombuffer(raw, dtype=np.uint16).copy().reshape(N, K)
    ).view(torch.bfloat16)
    _pack_draft_lmhead_tensor(w_bf16, out_dir)


def _try_reuse_ple(
    ctx: ReuseContext | None, ple_keys: list[str]
) -> tuple[dict, float] | None:
    if (
        ctx is None
        or ctx.reuse_manifest is None
        or not ctx.has_files("ple_fp8.bin")
    ):
        return None
    t_ple = time.time()
    print(
        "Verifying PLE n-gram shards (0..127) against base checkpoint...",
        flush=True,
    )
    if not ctx.keys_identical(ple_keys):
        return None
    ple_entry = next(
        (dict(e) for e in ctx.reuse_manifest["tensors"] if e["file"] == "ple_fp8.bin"),
        None,
    )
    if ple_entry is None:
        return None
    ctx.link_blob("ple_fp8.bin")
    ple_max_abs = float(ctx.reuse_manifest.get("ple_max_abs", 0.0))
    print(
        f"PLE shards 0..127 byte-identical -> linked ple_fp8.bin in {time.time() - t_ple:.1f}s",
        flush=True,
    )
    return ple_entry, ple_max_abs


def _try_reuse_embed(ctx: ReuseContext | None) -> dict | None:
    if (
        ctx is None
        or ctx.reuse_manifest is None
        or not ctx.has_files("embed_tokens.bin")
        or not ctx.keys_identical(["model.language_model.embed_tokens.weight"])
    ):
        return None
    emb_ent = next(
        (
            dict(e)
            for e in ctx.reuse_manifest["tensors"]
            if e["name"] == "embed_tokens.weight"
        ),
        None,
    )
    if emb_ent is None:
        return None
    ctx.link_blob("embed_tokens.bin")
    print(
        "embed_tokens.weight byte-identical -> linked embed_tokens.bin",
        flush=True,
    )
    return emb_ent


def _pack_or_reuse_lmhead_draft(
    t: torch.Tensor,
    ckpt_key: str,
    out_dir: str,
    ctx: ReuseContext | None,
    base_sf: object | None,
) -> None:
    import torch

    can_reuse_lm = (
        ctx is not None
        and ctx.has_files("lm_head_draft_nvfp4.bin", "manifest_draft_lmhead.json")
        and (
            (base_sf is not None and torch.equal(t, base_sf.get_tensor(ckpt_key)))
            or (base_sf is None and ctx.keys_identical(["lm_head.weight"]))
        )
    )
    if can_reuse_lm and ctx is not None:
        ctx.link_blob("lm_head_draft_nvfp4.bin")
        ctx.copy_file("manifest_draft_lmhead.json")
        print(
            "lm_head.weight byte-identical -> linked lm_head_draft_nvfp4.bin",
            flush=True,
        )
    else:
        _pack_draft_lmhead_tensor(t, out_dir)


def pack_runtime_int8(
    src_dir: str,
    out_dir: str,
    reuse_from: str | None = None,
    base_src: str | None = None,
) -> None:
    """Packs a complete INT8-dense + NVFP4-experts runtime store directly from raw BF16 safetensors.

    When `reuse_from` (an existing packed runtime dir) and `base_src` (its raw BF16 checkpoint) are
    provided, untouched weight groups (PLE, MTP, Vision, draft lm_head, embed_tokens) are byte-verified
    against `base_src` and symlinked relative to `reuse_from` to save disk space and OS page cache.
    """
    import torch

    t_start = time.time()
    src_dir = os.path.expanduser(src_dir)
    os.makedirs(out_dir, exist_ok=True)
    reuse_dir = os.path.expanduser(reuse_from) if reuse_from else None
    base_dir = os.path.expanduser(base_src) if base_src else None
    if bool(reuse_dir) != bool(base_dir):
        raise ValueError("--reuse-from and --base-src must be provided together")

    text_cfg = load_checkpoint_config(src_dir)["text_config"]
    weight_map = load_weight_map(src_dir)

    ctx: ReuseContext | None = None
    if reuse_dir and base_dir:
        base_map = load_weight_map(base_dir)
        reuse_mpath = os.path.join(reuse_dir, "manifest_int8.json")
        reuse_manifest = load_json(reuse_mpath) if os.path.isfile(reuse_mpath) else None
        ctx = ReuseContext(
            src_dir=src_dir,
            weight_map=weight_map,
            out_dir=out_dir,
            reuse_dir=reuse_dir,
            base_dir=base_dir,
            base_map=base_map,
            reuse_manifest=reuse_manifest,
        )

    revision = read_model_revision(src_dir)
    manifest_tensors: list[dict] = []

    # 1. PLE FP8 n-gram table (19.07 GiB): verify & symlink from reuse_from if byte-identical.
    ple_keys = _ple_shard_keys()
    reused_ple = _try_reuse_ple(ctx, ple_keys)
    if reused_ple is not None:
        ple_entry, ple_max_abs = reused_ple
    else:
        ple_entry, ple_max_abs = _pack_ple_fp8(src_dir, out_dir, weight_map, ple_keys)
    manifest_tensors.append(ple_entry)

    # 2. Pack embed_tokens.bin, dense_int8.bin, experts_nvfp4.bin, and lm_head_draft_nvfp4.bin.
    t1 = time.time()
    by_shard = group_trunk_keys_by_shard(weight_map)

    dense_i8 = BlobWriter(out_dir, "dense_int8.bin")
    experts_w = BlobWriter(out_dir, "experts_nvfp4.bin")
    reused_embed = _try_reuse_embed(ctx)
    embed_reused = reused_embed is not None
    if reused_embed is not None:
        manifest_tensors.append(reused_embed)
    embed_w = None if embed_reused else BlobWriter(out_dir, "embed_tokens.bin")

    draft_lmhead_done = False
    min_cos = 1.0
    min_cos_name = ""
    n_i8 = 0
    n_experts_packed = 0
    n_changed = 0
    n_same = 0

    for shard_file in sorted(by_shard.keys()):
        shard_path = os.path.join(src_dir, shard_file)
        base_sf = None
        base_sf_path: str | None = None
        if ctx is not None and all(
            ctx.base_map.get(k) == shard_file for k, _ in by_shard[shard_file]
        ):
            base_sf_path = os.path.join(ctx.base_dir, shard_file)
            base_sf = open_safetensors(base_sf_path)
            base_sf.__enter__()
        try:
            with open_safetensors(shard_path) as sf:
                for ckpt_key, name in sorted(by_shard[shard_file]):
                    t = sf.get_tensor(ckpt_key)
                    if base_sf is not None:
                        if torch.equal(t, base_sf.get_tensor(ckpt_key)):
                            n_same += 1
                        else:
                            n_changed += 1
                    if name == "embed_tokens.weight":
                        if not embed_reused and embed_w is not None:
                            raw, dt = tensor_to_bytes(t)
                            manifest_tensors.append(
                                embed_w.write_bytes(name, raw, dt, list(t.shape))
                            )
                    elif name.endswith(_EXPERT_SUFFIXES):
                        manifest_tensors.extend(write_nvfp4_expert(experts_w, name, t))
                        n_experts_packed += 1
                    elif t.dtype == torch.bfloat16 and t.ndim == 2:
                        entries, cos = write_rowwise_int8(dense_i8, name, t)
                        if cos < min_cos:
                            min_cos = cos
                            min_cos_name = name
                        n_i8 += 1
                        manifest_tensors.extend(entries)
                        if name == "lm_head.weight":
                            _pack_or_reuse_lmhead_draft(
                                t, ckpt_key, out_dir, ctx, base_sf
                            )
                            draft_lmhead_done = True
                    else:
                        raw, dt = tensor_to_bytes(t)
                        manifest_tensors.append(
                            dense_i8.write_bytes(name, raw, dt, list(t.shape))
                        )
        finally:
            if base_sf is not None:
                base_sf.__exit__(None, None, None)
                if base_sf_path:
                    evict_file_cache(base_sf_path)
            evict_file_cache(shard_path)

    dense_i8.close()
    experts_w.close()
    if embed_w is not None:
        embed_w.close()
    if n_experts_packed != NUM_LAYERS * 2:
        raise RuntimeError(
            f"Expected {NUM_LAYERS * 2} expert tensors, packed {n_experts_packed}"
        )
    if not draft_lmhead_done:
        raise RuntimeError("lm_head.weight not found while packing runtime int8")

    manifest_tensors.sort(key=lambda e: e["name"])
    manifest = {
        "format_version": 2,
        "dense_dtype": "int8",
        "model_revision": revision,
        "ple_max_abs": round(ple_max_abs, 6),
        "nvfp4_group_size": NVFP4_GROUP,
        "config": build_text_manifest_config(text_cfg),
        "files": [
            "dense_int8.bin",
            "experts_nvfp4.bin",
            "embed_tokens.bin",
            "ple_fp8.bin",
        ],
        "tensors": manifest_tensors,
    }
    manifest_path = write_manifest(out_dir, "manifest_int8.json", manifest)

    diff_note = (
        f", trunk diff vs base: {n_changed} changed / {n_same} identical"
        if base_dir
        else ""
    )
    print(
        f"Trunk+experts INT8 packed in {time.time() - t1:.1f}s "
        f"(dense_int8 {dense_i8.offset / 2**30:.3f} GiB, {n_i8} 2D mats, min_cos={min_cos:.7f} at {min_cos_name}, "
        f"experts {experts_w.offset / 2**30:.2f} GiB{diff_note}) -> {manifest_path}",
        flush=True,
    )

    # 3. MTP weights: verify & symlink if byte-identical, else pack fresh.
    mtp_keys = sorted(k for k in weight_map if k.startswith("mtp."))
    if ctx is not None and ctx.try_reuse_group(
        mtp_keys,
        ("mtp_dense_int8.bin", "mtp_experts_nvfp4.bin"),
        "manifest_mtp.json",
    ):
        print(
            f"MTP ({len(mtp_keys)} tensors) byte-identical -> linked mtp_*.bin",
            flush=True,
        )
    else:
        pack_mtp(src_dir, out_dir)

    # 4. Vision weights: verify & symlink if byte-identical, else pack fresh.
    vis_keys = sorted(k for k in weight_map if k.startswith("model.visual."))
    if ctx is not None and ctx.try_reuse_group(
        vis_keys,
        ("vision_bf16.bin",),
        "manifest_vision.json",
    ):
        print(
            f"Vision ({len(vis_keys)} tensors) byte-identical -> linked vision_bf16.bin",
            flush=True,
        )
    else:
        pack_vision(src_dir, out_dir)

    # 5. Tokenizer files (self-contained copies, ~4.8 MB).
    for tok_file in ("tiktoken.model", "tokenizer_config.json"):
        src_tok = os.path.join(src_dir, tok_file)
        if os.path.isfile(src_tok):
            shutil.copy2(src_tok, os.path.join(out_dir, tok_file))

    print(
        f"Runtime INT8 pack complete in {time.time() - t_start:.1f}s -> {out_dir}",
        flush=True,
    )
