"""CLI argument parsing and dispatch for Qwen-C offline weight packing."""

from __future__ import annotations

import argparse

from .trunk import (
    pack_all,
    pack_dense_int8_from_bf16,
    pack_draft_lmhead_from_bf16,
    pack_mtp,
    pack_runtime_int8,
)
from .vision import pack_vision


def build_parser() -> argparse.ArgumentParser:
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
    return parser


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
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
