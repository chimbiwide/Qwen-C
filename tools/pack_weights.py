"""Offline weight packer for Qwen-C: raw BF16 safetensors -> packed runtime weight store.

Writes 64-byte-aligned binary blobs plus weights/manifest.json:
  dense_bf16.bin     non-expert GPU-resident trunk weights (BF16) + PLE I64 hash metadata (~4.31 GiB)
  experts_nvfp4.bin  40-layer routed experts quantized to W4A16 NVFP4 (group-16 FP8 scales, 16.88 GiB)
  embed_tokens.bin   embed_tokens.weight in BF16 for host mmap (0.95 GiB)
  ple_fp8.bin        concatenated shard_0..127 PLE n-gram table in FP8-E4M3 for host mmap (19.07 GiB)

Usage:
  .venv/bin/python tools/pack_weights.py --src ~/models/Qwen4-35B --out weights/
"""

import argparse
import hashlib
import json
import os
import shutil
import time

import numpy as np
import torch
from safetensors import safe_open

ALIGN = 64
NUM_LAYERS = 40
NUM_PLE_SHARDS = 128
PLE_SHARD_ROWS = 1250028
NVFP4_GROUP = 16


def _evict_file_cache(path: str):
    if not hasattr(os, "posix_fadvise"):
        return
    try:
        fd = os.open(path, os.O_RDONLY)
        try:
            os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
        finally:
            os.close(fd)
    except OSError:
        pass


class BlobWriter:
    def __init__(self, out_dir: str, filename: str):
        self.filename = filename
        self.path = os.path.join(out_dir, filename)
        self.f = open(self.path, "wb")
        self.offset = 0

    def _pad(self):
        rem = self.offset % ALIGN
        if rem != 0:
            pad = ALIGN - rem
            self.f.write(b"\x00" * pad)
            self.offset += pad

    def write_bytes(self, name: str, data: bytes, dtype: str, shape: list[int]) -> dict:
        self._pad()
        start = self.offset
        self.f.write(data)
        self.offset += len(data)
        return {
            "name": name,
            "file": self.filename,
            "offset": start,
            "nbytes": len(data),
            "dtype": dtype,
            "shape": [int(x) for x in shape],
        }

    def begin_stream(self, name: str, dtype: str, shape: list[int]) -> dict:
        self._pad()
        return {
            "name": name,
            "file": self.filename,
            "offset": self.offset,
            "nbytes": 0,
            "dtype": dtype,
            "shape": [int(x) for x in shape],
        }

    def write_stream_chunk(self, entry: dict, data: bytes):
        self.f.write(data)
        self.offset += len(data)
        entry["nbytes"] += len(data)

    def close(self):
        self.f.flush()
        self.f.close()


def quantize_nvfp4_group16(
    w_bf16: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Quantizes [E, N, K] BF16 weights to NVFP4-E2M1 (group-16 FP8-E4M3 scales + per-expert fp32 scale).

    Byte layout of qdata [E, N, K // 2] uint8:
      low nibble  (bits 0..3) = element 2j     (sign bit 3, 3-bit E2M1 magnitude bits 0..2)
      high nibble (bits 4..7) = element 2j + 1
    Exact dequant formula:
      w = fp4_e2m1_lut[nibble] * (fp8_e4m3_to_f32(scales[e, n, k // 16]) * tensor_scale[e])
    """
    if w_bf16.ndim != 3 or w_bf16.shape[2] % NVFP4_GROUP != 0:
        raise ValueError(
            f"Expected 3D tensor with K % {NVFP4_GROUP} == 0, got {tuple(w_bf16.shape)}"
        )

    E, N, K = w_bf16.shape
    n_groups = K // NVFP4_GROUP

    qdata_out = torch.empty((E, N, K // 2), dtype=torch.uint8, device="cpu")
    scales_out = torch.empty((E, N, n_groups), dtype=torch.uint8, device="cpu")
    tscale_out = torch.empty((E,), dtype=torch.float32, device="cpu")

    # Process in slices of 32 experts on GPU so peak VRAM stays tiny (~300 MB).
    step = 32
    for e0 in range(0, E, step):
        e1 = min(E, e0 + step)
        w = w_bf16[e0:e1].to(device="cuda:0", dtype=torch.float32)
        if not torch.isfinite(w).all():
            raise RuntimeError(f"Non-finite weight in experts {e0}..{e1 - 1}")
        amax_e = w.abs().amax(dim=(1, 2))
        tscale = torch.where(
            amax_e > 0.0, amax_e / (6.0 * 448.0), torch.ones_like(amax_e)
        )

        wg = w.reshape(e1 - e0, N, n_groups, NVFP4_GROUP)
        g_amax = wg.abs().amax(dim=-1)
        s_raw = (g_amax / (6.0 * tscale[:, None, None])).clamp(0.0, 448.0)
        s_fp8 = s_raw.to(torch.float8_e4m3fn)
        eff_scale = s_fp8.float() * tscale[:, None, None]

        inv = torch.where(eff_scale > 0.0, 1.0 / eff_scale, torch.zeros_like(eff_scale))
        scaled = wg * inv.unsqueeze(-1)
        sign_bit = (scaled < 0.0).to(torch.uint8) << 3
        abs_v = scaled.abs()

        # Round-to-nearest-even onto E2M1 magnitudes {0, 0.5, 1, 1.5, 2, 3, 4, 6}.
        mag = torch.zeros_like(abs_v, dtype=torch.uint8)
        mag = torch.where(
            abs_v > 0.25, torch.tensor(1, dtype=torch.uint8, device="cuda:0"), mag
        )
        mag = torch.where(
            abs_v >= 0.75, torch.tensor(2, dtype=torch.uint8, device="cuda:0"), mag
        )
        mag = torch.where(
            abs_v > 1.25, torch.tensor(3, dtype=torch.uint8, device="cuda:0"), mag
        )
        mag = torch.where(
            abs_v >= 1.75, torch.tensor(4, dtype=torch.uint8, device="cuda:0"), mag
        )
        mag = torch.where(
            abs_v > 2.5, torch.tensor(5, dtype=torch.uint8, device="cuda:0"), mag
        )
        mag = torch.where(
            abs_v >= 3.5, torch.tensor(6, dtype=torch.uint8, device="cuda:0"), mag
        )
        mag = torch.where(
            abs_v > 5.0, torch.tensor(7, dtype=torch.uint8, device="cuda:0"), mag
        )

        # Canonicalize negative zero to +0 (code 0x0).
        nib = torch.where(mag == 0, mag, sign_bit | mag).reshape(e1 - e0, N, K)
        packed = nib[:, :, 0::2] | (nib[:, :, 1::2] << 4)

        qdata_out[e0:e1] = packed.cpu()
        scales_out[e0:e1] = s_fp8.view(torch.uint8).cpu()
        tscale_out[e0:e1] = tscale.cpu()

    return qdata_out, scales_out, tscale_out


def tensor_to_bytes(t: torch.Tensor) -> tuple[bytes, str]:
    t = t.contiguous().cpu()
    if t.dtype == torch.bfloat16:
        return t.view(torch.uint16).numpy().tobytes(), "bf16"
    if t.dtype == torch.int64:
        return t.numpy().tobytes(), "i64"
    if t.dtype == torch.float32:
        return t.numpy().tobytes(), "f32"
    if t.dtype == torch.uint8:
        return t.numpy().tobytes(), "u8"
    if t.dtype == torch.float8_e4m3fn:
        return t.view(torch.uint8).numpy().tobytes(), "fp8_e4m3"
    raise ValueError(f"Unsupported dtype: {t.dtype}")


def pack_all(src_dir: str, out_dir: str):
    t_start = time.time()
    src_dir = os.path.expanduser(src_dir)
    os.makedirs(out_dir, exist_ok=True)

    with open(os.path.join(src_dir, "config.json")) as f:
        full_cfg = json.load(f)
    text_cfg = full_cfg["text_config"]

    with open(os.path.join(src_dir, "model.safetensors.index.json")) as f:
        weight_map = json.load(f)["weight_map"]

    rev_file = os.path.join(src_dir, ".cache/huggingface/download/config.json.metadata")
    revision = None
    if os.path.exists(rev_file):
        with open(rev_file) as f:
            revision = f.readline().strip()

    dense_w = BlobWriter(out_dir, "dense_bf16.bin")
    experts_w = BlobWriter(out_dir, "experts_nvfp4.bin")
    embed_w = BlobWriter(out_dir, "embed_tokens.bin")
    ple_w = BlobWriter(out_dir, "ple_fp8.bin")
    manifest_tensors: list[dict] = []

    # 1. Pack 128 PLE n-gram embedding shards in strict numerical order -> ple_fp8.bin.
    t0 = time.time()
    ple_entry = ple_w.begin_stream(
        "layers.1.ple.ple_embedding.ngram_embedding.weight",
        dtype="fp8_e4m3",
        shape=[NUM_PLE_SHARDS * PLE_SHARD_ROWS, 128],
    )
    ple_max_abs = 0.0
    open_handles: dict[str, object] = {}
    try:
        for shard_idx in range(NUM_PLE_SHARDS):
            ckpt_key = (
                f"model.language_model.layers.1.ple.ple_embedding."
                f"ngram_embedding.shard_{shard_idx}.weight"
            )
            shard_file = weight_map[ckpt_key]
            shard_path = os.path.join(src_dir, shard_file)
            if shard_path not in open_handles:
                # Evict previously finished shard files to keep RAM low.
                for prev_path, prev_h in list(open_handles.items()):
                    prev_h.__exit__(None, None, None)
                    _evict_file_cache(prev_path)
                    del open_handles[prev_path]
                h = safe_open(shard_path, framework="pt", device="cpu")
                h.__enter__()
                open_handles[shard_path] = h
            t_bf16 = open_handles[shard_path].get_tensor(ckpt_key)
            if list(t_bf16.shape) != [PLE_SHARD_ROWS, 128]:
                raise RuntimeError(
                    f"Unexpected shard_{shard_idx} shape {tuple(t_bf16.shape)}"
                )
            t_gpu = t_bf16.to(device="cuda:0")
            m = float(t_gpu.abs().max().item())
            if m > ple_max_abs:
                ple_max_abs = m
            if not torch.isfinite(t_gpu).all() or m > 448.0:
                raise RuntimeError(
                    f"PLE shard_{shard_idx} out of FP8-E4M3 range (max_abs={m})"
                )
            t_fp8 = (
                t_gpu.to(torch.float8_e4m3fn).view(torch.uint8).cpu().numpy().tobytes()
            )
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
            _evict_file_cache(prev_path)
    manifest_tensors.append(ple_entry)
    ple_w.close()
    print(
        f"PLE FP8 done: {ple_entry['nbytes'] / 2**30:.2f} GiB in {time.time() - t0:.1f}s",
        flush=True,
    )

    # 2. Pack embed_tokens, dense trunk (BF16 + PLE I64), and NVFP4 routed experts, streaming by shard file.
    t1 = time.time()
    by_shard: dict[str, list[tuple[str, str]]] = {}
    for ckpt_key, shard_file in weight_map.items():
        if ckpt_key.startswith("model.visual.") or ckpt_key.startswith("mtp."):
            continue
        if "ngram_embedding.shard_" in ckpt_key:
            continue
        if ckpt_key == "lm_head.weight":
            name = "lm_head.weight"
        elif ckpt_key.startswith("model.language_model."):
            name = ckpt_key[len("model.language_model.") :]
        else:
            raise RuntimeError(f"Unexpected checkpoint key: {ckpt_key}")
        by_shard.setdefault(shard_file, []).append((ckpt_key, name))

    n_experts_packed = 0
    for shard_file in sorted(by_shard.keys()):
        shard_path = os.path.join(src_dir, shard_file)
        with safe_open(shard_path, framework="pt", device="cpu") as sf:
            for ckpt_key, name in sorted(by_shard[shard_file]):
                t = sf.get_tensor(ckpt_key)
                if name == "embed_tokens.weight":
                    raw, dt = tensor_to_bytes(t)
                    manifest_tensors.append(
                        embed_w.write_bytes(name, raw, dt, list(t.shape))
                    )
                elif name.endswith(".mlp.experts.gate_up_proj") or name.endswith(
                    ".mlp.experts.down_proj"
                ):
                    qdata, scales, tscale = quantize_nvfp4_group16(t)
                    manifest_tensors.append(
                        experts_w.write_bytes(
                            name + ".qdata",
                            qdata.numpy().tobytes(),
                            "nvfp4_u8",
                            list(qdata.shape),
                        )
                    )
                    manifest_tensors.append(
                        experts_w.write_bytes(
                            name + ".scales",
                            scales.numpy().tobytes(),
                            "fp8_e4m3",
                            list(scales.shape),
                        )
                    )
                    manifest_tensors.append(
                        experts_w.write_bytes(
                            name + ".tensor_scale",
                            tscale.numpy().tobytes(),
                            "f32",
                            list(tscale.shape),
                        )
                    )
                    n_experts_packed += 1
                else:
                    raw, dt = tensor_to_bytes(t)
                    manifest_tensors.append(
                        dense_w.write_bytes(name, raw, dt, list(t.shape))
                    )
        _evict_file_cache(shard_path)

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
        "config": {
            "vocab_size": text_cfg["vocab_size"],
            "hidden_size": text_cfg["hidden_size"],
            "num_hidden_layers": text_cfg["num_hidden_layers"],
            "hc_count": text_cfg["hc_count"],
            "hc_lowrank": text_cfg["hc_lowrank"],
            "num_attention_heads": text_cfg["num_attention_heads"],
            "num_key_value_heads": text_cfg["num_key_value_heads"],
            "head_dim": text_cfg["head_dim"],
            "indexer_n_heads": text_cfg["indexer_n_heads"],
            "indexer_kv_heads": text_cfg["indexer_kv_heads"],
            "indexer_head_dim": text_cfg["indexer_head_dim"],
            "indexer_compress_ratio": text_cfg["indexer_compress_ratio"],
            "indexer_budget": text_cfg["indexer_budget"],
            "linear_num_key_heads": text_cfg["linear_num_key_heads"],
            "linear_num_value_heads": text_cfg["linear_num_value_heads"],
            "linear_key_head_dim": text_cfg["linear_key_head_dim"],
            "linear_value_head_dim": text_cfg["linear_value_head_dim"],
            "linear_conv_kernel_dim": text_cfg["linear_conv_kernel_dim"],
            "num_experts": text_cfg["num_experts"],
            "num_experts_per_tok": text_cfg["num_experts_per_tok"],
            "moe_intermediate_size": text_cfg["moe_intermediate_size"],
            "shared_expert_intermediate_size": text_cfg[
                "shared_expert_intermediate_size"
            ],
            "ple_layer_ids": text_cfg["ple_layer_ids"],
            "ple_embed_dim": text_cfg["ple_embed_dim"],
            "ple_conv_kernel_size": text_cfg["ple_conv_kernel_size"],
            "ngram_size": text_cfg["ngram_size"],
            "heads_per_ngram": text_cfg["heads_per_ngram"],
            "eos_token_id": text_cfg["eos_token_id"],
            "rms_norm_eps": text_cfg["rms_norm_eps"],
            "rope_theta": text_cfg["rope_parameters"]["rope_theta"],
            "partial_rotary_factor": text_cfg["rope_parameters"][
                "partial_rotary_factor"
            ],
            "max_position_embeddings": text_cfg["max_position_embeddings"],
        },
        "files": [
            "dense_bf16.bin",
            "experts_nvfp4.bin",
            "embed_tokens.bin",
            "ple_fp8.bin",
        ],
        "tensors": manifest_tensors,
    }
    manifest_path = os.path.join(out_dir, "manifest.json")
    with open(manifest_path, "w") as f:
        json.dump(manifest, f, indent=1)
        f.write("\n")

    print(
        f"Trunk+experts packed in {time.time() - t1:.1f}s "
        f"(dense {dense_w.offset / 2**30:.2f} GiB, experts {experts_w.offset / 2**30:.2f} GiB, "
        f"embed {embed_w.offset / 2**30:.2f} GiB). Total time {time.time() - t_start:.1f}s -> {manifest_path}",
        flush=True,
    )


def quantize_rowwise_int8(
    w_bf16: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, float]:
    """Per-row symmetric INT8 quantization: w_f32 ~= q_i8 * scale[row], q_i8 in [-127, 127]."""
    if w_bf16.ndim != 2:
        raise ValueError(
            f"Expected 2D tensor for rowwise int8, got {tuple(w_bf16.shape)}"
        )
    M, K = w_bf16.shape
    q_out = torch.empty((M, K), dtype=torch.int8, device="cpu")
    s_out = torch.empty((M,), dtype=torch.float32, device="cpu")
    dot_acc = 0.0
    n_ref = 0.0
    n_rec = 0.0
    step = 16384
    for r0 in range(0, M, step):
        r1 = min(M, r0 + step)
        w = w_bf16[r0:r1].to(device="cuda:0", dtype=torch.float32)
        if not torch.isfinite(w).all():
            raise RuntimeError(f"Non-finite weight in rows {r0}..{r1 - 1}")
        amax = w.abs().amax(dim=1)
        scale = torch.where(amax > 0.0, amax / 127.0, torch.ones_like(amax))
        q = torch.round(w / scale[:, None]).clamp(-127.0, 127.0).to(torch.int8)
        rec = q.float() * scale[:, None]
        dot_acc += float((w * rec).sum(dtype=torch.float64).item())
        n_ref += float((w * w).sum(dtype=torch.float64).item())
        n_rec += float((rec * rec).sum(dtype=torch.float64).item())
        q_out[r0:r1] = q.cpu()
        s_out[r0:r1] = scale.cpu()
    cos = dot_acc / ((n_ref * n_rec) ** 0.5) if (n_ref > 0.0 and n_rec > 0.0) else 1.0
    return q_out, s_out, cos


def pack_dense_int8_from_bf16(out_dir: str):
    """Builds dense_int8.bin + manifest_int8.json from existing dense_bf16.bin + manifest.json."""
    t0 = time.time()
    bf16_manifest_path = os.path.join(out_dir, "manifest.json")
    bf16_blob_path = os.path.join(out_dir, "dense_bf16.bin")
    with open(bf16_manifest_path) as f:
        m = json.load(f)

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
            bf.seek(int(t["offset"]))
            expected_nbytes = int(t["nbytes"])
            raw = bf.read(expected_nbytes)
            if len(raw) != expected_nbytes:
                raise EOFError(
                    f"short read for {t['name']}: got {len(raw)} of {expected_nbytes} bytes"
                )
            if t["dtype"] == "bf16" and len(t["shape"]) == 2:
                arr = np.frombuffer(raw, dtype=np.uint16).copy().reshape(t["shape"])
                w_bf16 = torch.from_numpy(arr).view(torch.bfloat16)
                q, s, cos = quantize_rowwise_int8(w_bf16)
                if cos < min_cos:
                    min_cos = cos
                    min_cos_name = t["name"]
                n_quant += 1
                new_tensors.append(
                    dense_i8.write_bytes(
                        t["name"], q.numpy().tobytes(), "i8", list(q.shape)
                    )
                )
                new_tensors.append(
                    dense_i8.write_bytes(
                        t["name"] + ".scale", s.numpy().tobytes(), "f32", list(s.shape)
                    )
                )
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
    out_manifest_path = os.path.join(out_dir, "manifest_int8.json")
    with open(out_manifest_path, "w") as f:
        json.dump(out_manifest, f, indent=1)
        f.write("\n")

    print(
        f"Packed dense_int8.bin ({dense_i8.offset / 2**30:.3f} GiB, {n_quant} 2D matrices, "
        f"min_cos={min_cos:.7f} at {min_cos_name}) in {time.time() - t0:.1f}s -> {out_manifest_path}",
        flush=True,
    )


def pack_mtp(src_dir: str, out_dir: str):
    """Packs the 31 mtp.* tensors -> mtp_dense_int8.bin + mtp_experts_nvfp4.bin + manifest_mtp.json."""
    t0 = time.time()
    src_dir = os.path.expanduser(src_dir)
    os.makedirs(out_dir, exist_ok=True)

    with open(os.path.join(src_dir, "config.json")) as f:
        text_cfg = json.load(f)["text_config"]
    with open(os.path.join(src_dir, "model.safetensors.index.json")) as f:
        weight_map = json.load(f)["weight_map"]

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
        with safe_open(shard_path, framework="pt", device="cpu") as sf:
            for ckpt_key in sorted(by_shard[shard_file]):
                t = sf.get_tensor(ckpt_key)
                if ckpt_key.endswith(".mlp.experts.gate_up_proj") or ckpt_key.endswith(
                    ".mlp.experts.down_proj"
                ):
                    qdata, scales, tscale = quantize_nvfp4_group16(t)
                    tensors.append(
                        experts_w.write_bytes(
                            ckpt_key + ".qdata",
                            qdata.numpy().tobytes(),
                            "nvfp4_u8",
                            list(qdata.shape),
                        )
                    )
                    tensors.append(
                        experts_w.write_bytes(
                            ckpt_key + ".scales",
                            scales.numpy().tobytes(),
                            "fp8_e4m3",
                            list(scales.shape),
                        )
                    )
                    tensors.append(
                        experts_w.write_bytes(
                            ckpt_key + ".tensor_scale",
                            tscale.numpy().tobytes(),
                            "f32",
                            list(tscale.shape),
                        )
                    )
                    n_exp += 1
                elif t.dtype == torch.bfloat16 and t.ndim == 2:
                    q, s, cos = quantize_rowwise_int8(t)
                    if cos < min_cos:
                        min_cos = cos
                        min_cos_name = ckpt_key
                    n_i8 += 1
                    tensors.append(
                        dense_w.write_bytes(
                            ckpt_key, q.numpy().tobytes(), "i8", list(q.shape)
                        )
                    )
                    tensors.append(
                        dense_w.write_bytes(
                            ckpt_key + ".scale",
                            s.numpy().tobytes(),
                            "f32",
                            list(s.shape),
                        )
                    )
                else:
                    raw, dt = tensor_to_bytes(t)
                    tensors.append(
                        dense_w.write_bytes(ckpt_key, raw, dt, list(t.shape))
                    )
        _evict_file_cache(shard_path)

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
    out_path = os.path.join(out_dir, "manifest_mtp.json")
    with open(out_path, "w") as f:
        json.dump(manifest, f, indent=1)
        f.write("\n")

    print(
        f"Packed MTP in {time.time() - t0:.1f}s: dense_int8 {dense_w.offset / 2**30:.3f} GiB "
        f"({n_i8} 2D mats, min_cos={min_cos:.7f} at {min_cos_name}), "
        f"experts_nvfp4 {experts_w.offset / 2**30:.3f} GiB -> {out_path}",
        flush=True,
    )


def pack_vision(src_dir: str, out_dir: str):
    """Packs the 333 model.visual.* BF16 tensors -> vision_bf16.bin + manifest_vision.json.

    Blocks 0..26 are packed contiguously with identical per-block byte stride so the CUDA ViT
    can stream each block over PCIe in one async DMA transfer (double-buffered, ~0 permanent VRAM).
    """
    t0 = time.time()
    src_dir = os.path.expanduser(src_dir)
    os.makedirs(out_dir, exist_ok=True)

    with open(os.path.join(src_dir, "config.json")) as f:
        cfg = json.load(f)
    vis_cfg = cfg["vision_config"]
    depth = int(vis_cfg["depth"])
    with open(os.path.join(src_dir, "model.safetensors.index.json")) as f:
        weight_map = json.load(f)["weight_map"]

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
        with safe_open(shard_path, framework="pt", device="cpu") as sf:
            for k in keys:
                raw_tensors[k] = sf.get_tensor(k)
        _evict_file_cache(shard_path)

    vis_w = BlobWriter(out_dir, "vision_bf16.bin")
    tensors: list[dict] = []

    def write_t(key: str, shape_override: list[int] | None = None):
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
    block_suffixes = [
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
    ]
    blocks_base_offset = None
    block_stride = None
    block_rel_offsets: dict[str, int] = {}

    for b in range(depth):
        vis_w._pad()
        b_start = vis_w.offset
        if b == 0:
            blocks_base_offset = b_start
        for suf in block_suffixes:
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
    merger_keys = [
        "model.visual.merger.norm.weight",
        "model.visual.merger.norm.bias",
        "model.visual.merger.linear_fc1.weight",
        "model.visual.merger.linear_fc1.bias",
        "model.visual.merger.linear_fc2.weight",
        "model.visual.merger.linear_fc2.bias",
    ]
    merger_base_offset = None
    vis_w._pad()
    merger_base_offset = vis_w.offset
    for k in merger_keys:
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
    out_path = os.path.join(out_dir, "manifest_vision.json")
    with open(out_path, "w") as f:
        json.dump(manifest, f, indent=1)
        f.write("\n")

    print(
        f"Packed vision_bf16.bin ({vis_w.offset / 2**30:.3f} GiB, {len(tensors)} tensors, "
        f"{depth} blocks x {block_stride / 1024**2:.2f} MiB) in {time.time() - t0:.1f}s -> {out_path}",
        flush=True,
    )


def _pack_draft_lmhead_tensor(w_bf16: torch.Tensor, out_dir: str):
    """Quantizes [V, H] BF16 lm_head.weight to group-16 NVFP4 for lossless MTP drafting."""
    t0 = time.time()
    N, K = int(w_bf16.shape[0]), int(w_bf16.shape[1])
    if K % NVFP4_GROUP != 0:
        raise ValueError(f"lm_head K={K} not divisible by {NVFP4_GROUP}")
    n_groups = K // NVFP4_GROUP

    # Pass 1: global amax across all rows in GPU chunks to keep peak VRAM small.
    row_step = 32768
    g_amax = 0.0
    for r0 in range(0, N, row_step):
        r1 = min(N, r0 + row_step)
        w = w_bf16[r0:r1].to(device="cuda:0", dtype=torch.float32)
        if not torch.isfinite(w).all():
            raise RuntimeError(f"Non-finite lm_head weight in rows {r0}..{r1 - 1}")
        g_amax = max(g_amax, float(w.abs().amax().item()))
    tscale_val = g_amax / (6.0 * 448.0) if g_amax > 0.0 else 1.0
    tscale = torch.tensor([tscale_val], dtype=torch.float32, device="cpu")

    qdata_out = torch.empty((N, K // 2), dtype=torch.uint8, device="cpu")
    scales_out = torch.empty((N, n_groups), dtype=torch.uint8, device="cpu")
    fp4_pos = torch.tensor(
        [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0], device="cuda:0", dtype=torch.float32
    )
    fp4_mid = torch.tensor(
        [0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0], device="cuda:0", dtype=torch.float32
    )

    dot_acc = 0.0
    n_orig = 0.0
    n_deq = 0.0
    for r0 in range(0, N, row_step):
        r1 = min(N, r0 + row_step)
        w = w_bf16[r0:r1].to(device="cuda:0", dtype=torch.float32)
        wg = w.reshape(r1 - r0, n_groups, NVFP4_GROUP)
        gmax = wg.abs().amax(dim=-1)
        sf_raw = (gmax / (6.0 * tscale_val)).clamp(min=0.0, max=448.0)
        sf_fp8 = sf_raw.to(torch.float8_e4m3fn)
        sf_f32 = sf_fp8.to(torch.float32) * tscale_val
        inv_s = torch.where(sf_f32 > 0.0, 1.0 / sf_f32, torch.zeros_like(sf_f32))
        wn = wg * inv_s.unsqueeze(-1)
        sign = (wn < 0.0).to(torch.uint8) << 3
        mag = wn.abs().clamp(max=6.0)
        idx = torch.bucketize(mag, fp4_mid).to(torch.uint8)
        nib = torch.where(idx == 0, idx, sign | idx)
        packed = nib[..., 0::2] | (nib[..., 1::2] << 4)
        qdata_out[r0:r1].copy_(packed.reshape(r1 - r0, K // 2).cpu())
        scales_out[r0:r1].copy_(sf_fp8.view(torch.uint8).cpu())

        # Compute exact cosine vs original BF16 lm_head.
        w_deq = torch.where(
            sign != 0, -fp4_pos[idx.long()], fp4_pos[idx.long()]
        ) * sf_f32.unsqueeze(-1)
        w_deq_f = w_deq.reshape(r1 - r0, K).to(torch.float64)
        w_f64 = w.to(torch.float64)
        dot_acc += float((w_f64 * w_deq_f).sum().item())
        n_orig += float((w_f64 * w_f64).sum().item())
        n_deq += float((w_deq_f * w_deq_f).sum().item())

    cos = dot_acc / ((n_orig * n_deq) ** 0.5) if n_orig > 0.0 and n_deq > 0.0 else 1.0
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
    out_path = os.path.join(out_dir, "manifest_draft_lmhead.json")
    with open(out_path, "w") as f:
        json.dump(manifest, f, indent=1)
        f.write("\n")
    print(
        f"Packed lm_head_draft_nvfp4.bin ({bw.offset / 2**30:.3f} GiB, shape=[{N},{K}], cos={cos:.6f}) "
        f"in {time.time() - t0:.1f}s -> {out_path}",
        flush=True,
    )


def pack_draft_lmhead_from_bf16(out_dir: str):
    """Quantizes lm_head.weight [248320, 2048] from dense_bf16.bin to group-16 NVFP4 for lossless MTP drafting."""
    bf16_manifest_path = os.path.join(out_dir, "manifest.json")
    bf16_blob_path = os.path.join(out_dir, "dense_bf16.bin")
    with open(bf16_manifest_path) as f:
        m = json.load(f)

    lm_ent = None
    for t in m["tensors"]:
        if t["name"] == "lm_head.weight":
            lm_ent = t
            break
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


def _sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            chunk = f.read(8 * 1024 * 1024)
            if not chunk:
                break
            h.update(chunk)
    _evict_file_cache(path)
    return h.hexdigest()


def _tensors_byte_identical(
    keys: list[str],
    src_dir: str,
    src_map: dict[str, str],
    base_dir: str,
    base_map: dict[str, str],
) -> bool:
    """Returns True iff every key in `keys` exists in both checkpoints with identical dtype, shape, and bytes."""
    if not keys:
        return False
    for k in keys:
        if k not in src_map or k not in base_map:
            return False

    # Fast path: if every referenced shard file has identical size & SHA-256, all tensors inside match.
    src_shards = sorted({src_map[k] for k in keys})
    base_shards = sorted({base_map[k] for k in keys})
    if src_shards == base_shards and all(src_map[k] == base_map[k] for k in keys):
        all_shards_match = True
        for sf in src_shards:
            p_src = os.path.join(src_dir, sf)
            p_base = os.path.join(base_dir, sf)
            if os.path.getsize(p_src) != os.path.getsize(p_base):
                all_shards_match = False
                break
            if _sha256_file(p_src) != _sha256_file(p_base):
                all_shards_match = False
                break
        if all_shards_match:
            return True

    # Slow path: compare each individual tensor's raw bytes (needed when a shard holds mixed edited/untouched tensors).
    by_pair: dict[tuple[str, str], list[str]] = {}
    for k in keys:
        by_pair.setdefault((src_map[k], base_map[k]), []).append(k)
    for (sf_src, sf_base), group_keys in sorted(by_pair.items()):
        p_src = os.path.join(src_dir, sf_src)
        p_base = os.path.join(base_dir, sf_base)
        with (
            safe_open(p_src, framework="pt", device="cpu") as hs,
            safe_open(p_base, framework="pt", device="cpu") as hb,
        ):
            for k in group_keys:
                ts = hs.get_tensor(k)
                tb = hb.get_tensor(k)
                if ts.dtype != tb.dtype or ts.shape != tb.shape:
                    return False
                if not torch.equal(ts, tb):
                    return False
        _evict_file_cache(p_src)
        _evict_file_cache(p_base)
    return True


def _link_relative(target_path: str, link_path: str):
    rel = os.path.relpath(
        os.path.abspath(target_path), os.path.dirname(os.path.abspath(link_path))
    )
    if os.path.lexists(link_path):
        os.unlink(link_path)
    os.symlink(rel, link_path)


def pack_runtime_int8(
    src_dir: str,
    out_dir: str,
    reuse_from: str | None = None,
    base_src: str | None = None,
):
    """Packs a complete INT8-dense + NVFP4-experts runtime store directly from raw BF16 safetensors.

    When `reuse_from` (an existing packed runtime dir) and `base_src` (its raw BF16 checkpoint) are
    provided, untouched weight groups (PLE, MTP, Vision, draft lm_head, embed_tokens) are byte-verified
    against `base_src` and symlinked relative to `reuse_from` to save disk space and OS page cache.
    """
    t_start = time.time()
    src_dir = os.path.expanduser(src_dir)
    os.makedirs(out_dir, exist_ok=True)
    reuse_dir = os.path.expanduser(reuse_from) if reuse_from else None
    base_dir = os.path.expanduser(base_src) if base_src else None
    if bool(reuse_dir) != bool(base_dir):
        raise ValueError("--reuse-from and --base-src must be provided together")

    with open(os.path.join(src_dir, "config.json")) as f:
        full_cfg = json.load(f)
    text_cfg = full_cfg["text_config"]

    with open(os.path.join(src_dir, "model.safetensors.index.json")) as f:
        weight_map = json.load(f)["weight_map"]

    base_map: dict[str, str] | None = None
    reuse_manifest: dict | None = None
    if reuse_dir and base_dir:
        with open(os.path.join(base_dir, "model.safetensors.index.json")) as f:
            base_map = json.load(f)["weight_map"]
        reuse_mpath = os.path.join(reuse_dir, "manifest_int8.json")
        if os.path.isfile(reuse_mpath):
            with open(reuse_mpath) as f:
                reuse_manifest = json.load(f)

    revision = None
    for rev_rel in (
        ".cache/huggingface/download/config.json.metadata",
        ".cache/huggingface/download/bf16/config.json.metadata",
    ):
        rev_file = os.path.join(src_dir, rev_rel)
        if os.path.exists(rev_file):
            with open(rev_file) as f:
                revision = f.readline().strip()
            break

    manifest_tensors: list[dict] = []

    # 1. PLE FP8 n-gram table (19.07 GiB): verify & symlink from reuse_from if byte-identical.
    ple_keys = [
        f"model.language_model.layers.1.ple.ple_embedding.ngram_embedding.shard_{i}.weight"
        for i in range(NUM_PLE_SHARDS)
    ]
    ple_reused = False
    ple_max_abs = 0.0
    if (
        reuse_dir
        and base_dir
        and base_map is not None
        and reuse_manifest is not None
        and os.path.isfile(os.path.join(reuse_dir, "ple_fp8.bin"))
    ):
        t_ple = time.time()
        print(
            "Verifying PLE n-gram shards (0..127) against base checkpoint...",
            flush=True,
        )
        if _tensors_byte_identical(ple_keys, src_dir, weight_map, base_dir, base_map):
            ple_entry = next(
                (
                    dict(e)
                    for e in reuse_manifest["tensors"]
                    if e["file"] == "ple_fp8.bin"
                ),
                None,
            )
            if ple_entry is not None:
                _link_relative(
                    os.path.join(reuse_dir, "ple_fp8.bin"),
                    os.path.join(out_dir, "ple_fp8.bin"),
                )
                manifest_tensors.append(ple_entry)
                ple_max_abs = float(reuse_manifest.get("ple_max_abs", 0.0))
                ple_reused = True
                print(
                    f"PLE shards 0..127 byte-identical -> linked ple_fp8.bin in {time.time() - t_ple:.1f}s",
                    flush=True,
                )

    if not ple_reused:
        t0 = time.time()
        ple_w = BlobWriter(out_dir, "ple_fp8.bin")
        ple_entry = ple_w.begin_stream(
            "layers.1.ple.ple_embedding.ngram_embedding.weight",
            dtype="fp8_e4m3",
            shape=[NUM_PLE_SHARDS * PLE_SHARD_ROWS, 128],
        )
        open_handles: dict[str, object] = {}
        try:
            for shard_idx, ckpt_key in enumerate(ple_keys):
                shard_path = os.path.join(src_dir, weight_map[ckpt_key])
                if shard_path not in open_handles:
                    for prev_path, prev_h in list(open_handles.items()):
                        prev_h.__exit__(None, None, None)
                        _evict_file_cache(prev_path)
                        del open_handles[prev_path]
                    h = safe_open(shard_path, framework="pt", device="cpu")
                    h.__enter__()
                    open_handles[shard_path] = h
                t_bf16 = open_handles[shard_path].get_tensor(ckpt_key)
                if list(t_bf16.shape) != [PLE_SHARD_ROWS, 128]:
                    raise RuntimeError(
                        f"Unexpected shard_{shard_idx} shape {tuple(t_bf16.shape)}"
                    )
                t_gpu = t_bf16.to(device="cuda:0")
                m = float(t_gpu.abs().max().item())
                if m > ple_max_abs:
                    ple_max_abs = m
                if not torch.isfinite(t_gpu).all() or m > 448.0:
                    raise RuntimeError(
                        f"PLE shard_{shard_idx} out of FP8-E4M3 range (max_abs={m})"
                    )
                t_fp8 = (
                    t_gpu.to(torch.float8_e4m3fn)
                    .view(torch.uint8)
                    .cpu()
                    .numpy()
                    .tobytes()
                )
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
                _evict_file_cache(prev_path)
        manifest_tensors.append(ple_entry)
        ple_w.close()
        print(
            f"PLE FP8 done: {ple_entry['nbytes'] / 2**30:.2f} GiB in {time.time() - t0:.1f}s",
            flush=True,
        )

    # 2. Pack embed_tokens.bin, dense_int8.bin, experts_nvfp4.bin, and lm_head_draft_nvfp4.bin.
    t1 = time.time()
    by_shard: dict[str, list[tuple[str, str]]] = {}
    for ckpt_key, shard_file in weight_map.items():
        if ckpt_key.startswith("model.visual.") or ckpt_key.startswith("mtp."):
            continue
        if "ngram_embedding.shard_" in ckpt_key:
            continue
        if ckpt_key == "lm_head.weight":
            name = "lm_head.weight"
        elif ckpt_key.startswith("model.language_model."):
            name = ckpt_key[len("model.language_model.") :]
        else:
            raise RuntimeError(f"Unexpected checkpoint key: {ckpt_key}")
        by_shard.setdefault(shard_file, []).append((ckpt_key, name))

    dense_i8 = BlobWriter(out_dir, "dense_int8.bin")
    experts_w = BlobWriter(out_dir, "experts_nvfp4.bin")
    embed_w: BlobWriter | None = None
    embed_reused = False
    draft_lmhead_done = False

    if (
        reuse_dir
        and base_dir
        and base_map is not None
        and reuse_manifest is not None
        and os.path.isfile(os.path.join(reuse_dir, "embed_tokens.bin"))
        and _tensors_byte_identical(
            ["model.language_model.embed_tokens.weight"],
            src_dir,
            weight_map,
            base_dir,
            base_map,
        )
    ):
        emb_ent = next(
            (
                dict(e)
                for e in reuse_manifest["tensors"]
                if e["name"] == "embed_tokens.weight"
            ),
            None,
        )
        if emb_ent is not None:
            _link_relative(
                os.path.join(reuse_dir, "embed_tokens.bin"),
                os.path.join(out_dir, "embed_tokens.bin"),
            )
            manifest_tensors.append(emb_ent)
            embed_reused = True
            print(
                "embed_tokens.weight byte-identical -> linked embed_tokens.bin",
                flush=True,
            )

    if not embed_reused:
        embed_w = BlobWriter(out_dir, "embed_tokens.bin")

    min_cos = 1.0
    min_cos_name = ""
    n_i8 = 0
    n_experts_packed = 0
    n_changed = 0
    n_same = 0

    for shard_file in sorted(by_shard.keys()):
        shard_path = os.path.join(src_dir, shard_file)
        base_sf_path = (
            os.path.join(base_dir, base_map[by_shard[shard_file][0][0]])
            if (base_dir and base_map)
            else None
        )
        base_sf = None
        if (
            base_dir
            and base_map
            and all(base_map.get(k) == shard_file for k, _ in by_shard[shard_file])
        ):
            base_sf = safe_open(
                os.path.join(base_dir, shard_file), framework="pt", device="cpu"
            )
            base_sf.__enter__()
        try:
            with safe_open(shard_path, framework="pt", device="cpu") as sf:
                for ckpt_key, name in sorted(by_shard[shard_file]):
                    t = sf.get_tensor(ckpt_key)
                    if base_sf is not None:
                        tb = base_sf.get_tensor(ckpt_key)
                        if torch.equal(t, tb):
                            n_same += 1
                        else:
                            n_changed += 1
                    if name == "embed_tokens.weight":
                        if not embed_reused:
                            raw, dt = tensor_to_bytes(t)
                            manifest_tensors.append(
                                embed_w.write_bytes(name, raw, dt, list(t.shape))
                            )
                    elif name.endswith(".mlp.experts.gate_up_proj") or name.endswith(
                        ".mlp.experts.down_proj"
                    ):
                        qdata, scales, tscale = quantize_nvfp4_group16(t)
                        manifest_tensors.append(
                            experts_w.write_bytes(
                                name + ".qdata",
                                qdata.numpy().tobytes(),
                                "nvfp4_u8",
                                list(qdata.shape),
                            )
                        )
                        manifest_tensors.append(
                            experts_w.write_bytes(
                                name + ".scales",
                                scales.numpy().tobytes(),
                                "fp8_e4m3",
                                list(scales.shape),
                            )
                        )
                        manifest_tensors.append(
                            experts_w.write_bytes(
                                name + ".tensor_scale",
                                tscale.numpy().tobytes(),
                                "f32",
                                list(tscale.shape),
                            )
                        )
                        n_experts_packed += 1
                    elif t.dtype == torch.bfloat16 and t.ndim == 2:
                        q, s, cos = quantize_rowwise_int8(t)
                        if cos < min_cos:
                            min_cos = cos
                            min_cos_name = name
                        n_i8 += 1
                        manifest_tensors.append(
                            dense_i8.write_bytes(
                                name, q.numpy().tobytes(), "i8", list(q.shape)
                            )
                        )
                        manifest_tensors.append(
                            dense_i8.write_bytes(
                                name + ".scale",
                                s.numpy().tobytes(),
                                "f32",
                                list(s.shape),
                            )
                        )
                        if name == "lm_head.weight":
                            can_reuse_lm = (
                                reuse_dir
                                and base_dir
                                and base_map is not None
                                and os.path.isfile(
                                    os.path.join(reuse_dir, "lm_head_draft_nvfp4.bin")
                                )
                                and os.path.isfile(
                                    os.path.join(
                                        reuse_dir, "manifest_draft_lmhead.json"
                                    )
                                )
                                and (
                                    (
                                        base_sf is not None
                                        and torch.equal(t, base_sf.get_tensor(ckpt_key))
                                    )
                                    or (
                                        base_sf is None
                                        and _tensors_byte_identical(
                                            ["lm_head.weight"],
                                            src_dir,
                                            weight_map,
                                            base_dir,
                                            base_map,
                                        )
                                    )
                                )
                            )
                            if can_reuse_lm:
                                _link_relative(
                                    os.path.join(reuse_dir, "lm_head_draft_nvfp4.bin"),
                                    os.path.join(out_dir, "lm_head_draft_nvfp4.bin"),
                                )
                                shutil.copy2(
                                    os.path.join(
                                        reuse_dir, "manifest_draft_lmhead.json"
                                    ),
                                    os.path.join(out_dir, "manifest_draft_lmhead.json"),
                                )
                                print(
                                    "lm_head.weight byte-identical -> linked lm_head_draft_nvfp4.bin",
                                    flush=True,
                                )
                            else:
                                _pack_draft_lmhead_tensor(t, out_dir)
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
                    _evict_file_cache(base_sf_path)
            _evict_file_cache(shard_path)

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
        "config": {
            "vocab_size": text_cfg["vocab_size"],
            "hidden_size": text_cfg["hidden_size"],
            "num_hidden_layers": text_cfg["num_hidden_layers"],
            "hc_count": text_cfg["hc_count"],
            "hc_lowrank": text_cfg["hc_lowrank"],
            "num_attention_heads": text_cfg["num_attention_heads"],
            "num_key_value_heads": text_cfg["num_key_value_heads"],
            "head_dim": text_cfg["head_dim"],
            "indexer_n_heads": text_cfg["indexer_n_heads"],
            "indexer_kv_heads": text_cfg["indexer_kv_heads"],
            "indexer_head_dim": text_cfg["indexer_head_dim"],
            "indexer_compress_ratio": text_cfg["indexer_compress_ratio"],
            "indexer_budget": text_cfg["indexer_budget"],
            "linear_num_key_heads": text_cfg["linear_num_key_heads"],
            "linear_num_value_heads": text_cfg["linear_num_value_heads"],
            "linear_key_head_dim": text_cfg["linear_key_head_dim"],
            "linear_value_head_dim": text_cfg["linear_value_head_dim"],
            "linear_conv_kernel_dim": text_cfg["linear_conv_kernel_dim"],
            "num_experts": text_cfg["num_experts"],
            "num_experts_per_tok": text_cfg["num_experts_per_tok"],
            "moe_intermediate_size": text_cfg["moe_intermediate_size"],
            "shared_expert_intermediate_size": text_cfg[
                "shared_expert_intermediate_size"
            ],
            "ple_layer_ids": text_cfg["ple_layer_ids"],
            "ple_embed_dim": text_cfg["ple_embed_dim"],
            "ple_conv_kernel_size": text_cfg["ple_conv_kernel_size"],
            "ngram_size": text_cfg["ngram_size"],
            "heads_per_ngram": text_cfg["heads_per_ngram"],
            "eos_token_id": text_cfg["eos_token_id"],
            "rms_norm_eps": text_cfg["rms_norm_eps"],
            "rope_theta": text_cfg["rope_parameters"]["rope_theta"],
            "partial_rotary_factor": text_cfg["rope_parameters"][
                "partial_rotary_factor"
            ],
            "max_position_embeddings": text_cfg["max_position_embeddings"],
        },
        "files": [
            "dense_int8.bin",
            "experts_nvfp4.bin",
            "embed_tokens.bin",
            "ple_fp8.bin",
        ],
        "tensors": manifest_tensors,
    }
    manifest_path = os.path.join(out_dir, "manifest_int8.json")
    with open(manifest_path, "w") as f:
        json.dump(manifest, f, indent=1)
        f.write("\n")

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
    if (
        reuse_dir
        and base_dir
        and base_map is not None
        and os.path.isfile(os.path.join(reuse_dir, "mtp_dense_int8.bin"))
        and os.path.isfile(os.path.join(reuse_dir, "mtp_experts_nvfp4.bin"))
        and os.path.isfile(os.path.join(reuse_dir, "manifest_mtp.json"))
        and _tensors_byte_identical(mtp_keys, src_dir, weight_map, base_dir, base_map)
    ):
        _link_relative(
            os.path.join(reuse_dir, "mtp_dense_int8.bin"),
            os.path.join(out_dir, "mtp_dense_int8.bin"),
        )
        _link_relative(
            os.path.join(reuse_dir, "mtp_experts_nvfp4.bin"),
            os.path.join(out_dir, "mtp_experts_nvfp4.bin"),
        )
        shutil.copy2(
            os.path.join(reuse_dir, "manifest_mtp.json"),
            os.path.join(out_dir, "manifest_mtp.json"),
        )
        print(
            f"MTP ({len(mtp_keys)} tensors) byte-identical -> linked mtp_*.bin",
            flush=True,
        )
    else:
        pack_mtp(src_dir, out_dir)

    # 4. Vision weights: verify & symlink if byte-identical, else pack fresh.
    vis_keys = sorted(k for k in weight_map if k.startswith("model.visual."))
    if (
        reuse_dir
        and base_dir
        and base_map is not None
        and os.path.isfile(os.path.join(reuse_dir, "vision_bf16.bin"))
        and os.path.isfile(os.path.join(reuse_dir, "manifest_vision.json"))
        and _tensors_byte_identical(vis_keys, src_dir, weight_map, base_dir, base_map)
    ):
        _link_relative(
            os.path.join(reuse_dir, "vision_bf16.bin"),
            os.path.join(out_dir, "vision_bf16.bin"),
        )
        shutil.copy2(
            os.path.join(reuse_dir, "manifest_vision.json"),
            os.path.join(out_dir, "manifest_vision.json"),
        )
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


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--src", default="~/models/Qwen4-35B")
    parser.add_argument("--out", default="weights")
    parser.add_argument(
        "--quantize-dense-int8",
        action="store_true",
        help="Pack dense_int8.bin + manifest_int8.json from existing dense_bf16.bin",
    )
    parser.add_argument(
        "--pack-mtp",
        action="store_true",
        help="Pack mtp.* weights into mtp_dense_int8.bin + mtp_experts_nvfp4.bin + manifest_mtp.json",
    )
    parser.add_argument(
        "--pack-vision",
        action="store_true",
        help="Pack model.visual.* BF16 weights into vision_bf16.bin + manifest_vision.json",
    )
    parser.add_argument(
        "--pack-draft-lmhead",
        action="store_true",
        help="Pack lm_head.weight to group-16 NVFP4 (lm_head_draft_nvfp4.bin) for lossless MTP drafting",
    )
    parser.add_argument(
        "--pack-runtime-int8",
        action="store_true",
        help="Pack full INT8-dense + NVFP4-experts runtime dir directly from raw BF16 safetensors",
    )
    parser.add_argument(
        "--reuse-from",
        default=None,
        help="Optional existing packed runtime dir to symlink verified byte-identical blobs from",
    )
    parser.add_argument(
        "--base-src",
        default=None,
        help="Raw BF16 checkpoint dir matching --reuse-from (required with --reuse-from)",
    )
    args = parser.parse_args()
    if args.pack_runtime_int8:
        pack_runtime_int8(
            args.src, args.out, reuse_from=args.reuse_from, base_src=args.base_src
        )
    elif args.pack_draft_lmhead:
        pack_draft_lmhead_from_bf16(args.out)
    elif args.pack_vision:
        pack_vision(args.src, args.out)
    elif args.pack_mtp:
        pack_mtp(args.src, args.out)
    elif args.quantize_dense_int8:
        pack_dense_int8_from_bf16(args.out)
    else:
        pack_all(args.src, args.out)


if __name__ == "__main__":
    main()
