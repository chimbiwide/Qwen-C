"""I/O, safetensors shard indexing, binary blob writing, manifest emission, and reuse helpers."""

from __future__ import annotations

import hashlib
import json
import os
import shutil
from dataclasses import dataclass
from typing import TYPE_CHECKING, BinaryIO

if TYPE_CHECKING:
    from typing import Self

    import torch

ALIGN = 64

_DEFAULT_REVISION_PATHS = (
    ".cache/huggingface/download/config.json.metadata",
    ".cache/huggingface/download/bf16/config.json.metadata",
)


def evict_file_cache(path: str) -> None:
    """Advise the OS kernel to drop page-cache pages for `path`."""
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
    """64-byte-aligned binary weight blob writer with streaming support."""

    def __init__(self, out_dir: str, filename: str):
        self.filename = filename
        self.path = os.path.join(out_dir, filename)
        self.f = open(self.path, "wb")  # noqa: SIM115
        self.offset = 0

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *_exc: object) -> None:
        self.close()

    def _pad(self) -> None:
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

    def write_stream_chunk(self, entry: dict, data: bytes) -> None:
        self.f.write(data)
        self.offset += len(data)
        entry["nbytes"] += len(data)

    def close(self) -> None:
        self.f.flush()
        self.f.close()


def tensor_to_bytes(t: torch.Tensor) -> tuple[bytes, str]:
    """Serialize a tensor on CPU into raw little-endian bytes and its manifest dtype tag."""
    import torch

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


def open_safetensors(path: str):
    """Open a safetensors shard on CPU with the PyTorch framework."""
    from safetensors import safe_open

    return safe_open(path, framework="pt", device="cpu")


def load_json(path: str) -> dict:
    with open(path) as f:
        return json.load(f)


def load_checkpoint_config(src_dir: str) -> dict:
    return load_json(os.path.join(src_dir, "config.json"))


def load_weight_map(src_dir: str) -> dict[str, str]:
    return load_json(os.path.join(src_dir, "model.safetensors.index.json"))["weight_map"]


def read_model_revision(
    src_dir: str,
    rel_paths: tuple[str, ...] = _DEFAULT_REVISION_PATHS,
) -> str | None:
    """Read the Hugging Face snapshot revision hash if download metadata exists."""
    for rev_rel in rel_paths:
        rev_file = os.path.join(src_dir, rev_rel)
        if os.path.exists(rev_file):
            with open(rev_file) as f:
                return f.readline().strip()
    return None


def group_trunk_keys_by_shard(
    weight_map: dict[str, str],
) -> dict[str, list[tuple[str, str]]]:
    """Group non-visual, non-MTP, non-PLE-shard trunk keys by shard filename."""
    by_shard: dict[str, list[tuple[str, str]]] = {}
    for ckpt_key, shard_file in weight_map.items():
        if ckpt_key.startswith(("model.visual.", "mtp.")):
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
    return by_shard


def build_text_manifest_config(text_cfg: dict) -> dict:
    """Build the runtime manifest `config` section from Hugging Face `text_config`."""
    return {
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
        "partial_rotary_factor": text_cfg["rope_parameters"]["partial_rotary_factor"],
        "max_position_embeddings": text_cfg["max_position_embeddings"],
    }


def write_manifest(out_dir: str, filename: str, manifest: dict) -> str:
    """Write a JSON manifest file with standard indentation and trailing newline."""
    out_path = os.path.join(out_dir, filename)
    with open(out_path, "w") as f:
        json.dump(manifest, f, indent=1)
        f.write("\n")
    return out_path


def read_blob_slice(blob_file: BinaryIO, entry: dict) -> bytes:
    """Seek and read the exact byte slice described by a manifest tensor entry."""
    blob_file.seek(int(entry["offset"]))
    expected_nbytes = int(entry["nbytes"])
    raw = blob_file.read(expected_nbytes)
    if len(raw) != expected_nbytes:
        raise EOFError(
            f"short read for {entry['name']}: got {len(raw)} of {expected_nbytes} bytes"
        )
    return raw


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            chunk = f.read(8 * 1024 * 1024)
            if not chunk:
                break
            h.update(chunk)
    evict_file_cache(path)
    return h.hexdigest()


def tensors_byte_identical(
    keys: list[str],
    src_dir: str,
    src_map: dict[str, str],
    base_dir: str,
    base_map: dict[str, str],
) -> bool:
    """Return True iff every key in `keys` exists in both checkpoints with identical dtype, shape, and bytes."""
    import torch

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
            if sha256_file(p_src) != sha256_file(p_base):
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
            open_safetensors(p_src) as hs,
            open_safetensors(p_base) as hb,
        ):
            for k in group_keys:
                ts = hs.get_tensor(k)
                tb = hb.get_tensor(k)
                if ts.dtype != tb.dtype or ts.shape != tb.shape:
                    return False
                if not torch.equal(ts, tb):
                    return False
        evict_file_cache(p_src)
        evict_file_cache(p_base)
    return True


def link_relative(target_path: str, link_path: str) -> None:
    """Create or replace `link_path` as a relative symlink pointing to `target_path`."""
    rel = os.path.relpath(
        os.path.abspath(target_path), os.path.dirname(os.path.abspath(link_path))
    )
    if os.path.lexists(link_path):
        os.unlink(link_path)
    os.symlink(rel, link_path)


@dataclass(frozen=True)
class ReuseContext:
    """Verified blob-reuse context pairing an existing packed runtime dir with its BF16 base checkpoint."""

    src_dir: str
    weight_map: dict[str, str]
    out_dir: str
    reuse_dir: str
    base_dir: str
    base_map: dict[str, str]
    reuse_manifest: dict | None

    def has_files(self, *filenames: str) -> bool:
        return all(
            os.path.isfile(os.path.join(self.reuse_dir, fn)) for fn in filenames
        )

    def keys_identical(self, keys: list[str]) -> bool:
        return tensors_byte_identical(
            keys, self.src_dir, self.weight_map, self.base_dir, self.base_map
        )

    def link_blob(self, filename: str) -> None:
        link_relative(
            os.path.join(self.reuse_dir, filename),
            os.path.join(self.out_dir, filename),
        )

    def copy_file(self, filename: str) -> None:
        shutil.copy2(
            os.path.join(self.reuse_dir, filename),
            os.path.join(self.out_dir, filename),
        )

    def try_reuse_group(
        self,
        keys: list[str],
        blob_files: tuple[str, ...],
        manifest_file: str,
    ) -> bool:
        if not self.has_files(*blob_files, manifest_file):
            return False
        if not self.keys_identical(keys):
            return False
        for blob in blob_files:
            self.link_blob(blob)
        self.copy_file(manifest_file)
        return True
