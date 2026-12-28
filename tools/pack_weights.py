#!/usr/bin/env python3
"""Offline weight packer for Qwen-C: raw BF16 safetensors -> packed runtime weight store.

Writes 64-byte-aligned binary blobs plus weights/manifest.json:
  dense_bf16.bin     non-expert GPU-resident trunk weights (BF16) + PLE I64 hash metadata (~4.31 GiB)
  experts_nvfp4.bin  40-layer routed experts quantized to W4A16 NVFP4 (group-16 FP8 scales, 16.88 GiB)
  embed_tokens.bin   embed_tokens.weight in BF16 for host mmap (0.95 GiB)
  ple_fp8.bin        concatenated shard_0..127 PLE n-gram table in FP8-E4M3 for host mmap (19.07 GiB)

Usage:
  .venv/bin/python tools/pack_weights.py --src ~/models/Qwen4-35B --out weights/
"""

from __future__ import annotations

import os
import sys

_TOOLS_DIR = os.path.dirname(os.path.abspath(__file__))
if _TOOLS_DIR not in sys.path:
    sys.path.insert(0, _TOOLS_DIR)

from packer.cli import main

if __name__ == "__main__":
    main()
