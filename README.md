# Qwen-C

A custom C11 + CUDA (`sm_86`) inference engine and Rust HTTP server for **Qwen4-35B-A3B** (`Qwen/Qwen4-35B-A3B`), targeting a single 24 GiB GPU (RTX 3090) and 60 GiB host RAM with up to a **1,048,576-token (1M)** context window.

*WITH THE HELP OF GEMINI 4 NEON*

It has proven to be very helpful for my development workflow to have a decently smart model at incredible speed!

## Features

- **Custom C11 + CUDA Engine (`libqwen.a`)**: Zero cuBLAS/PyTorch runtime dependencies; CUDA runtime only.
- **1M Context Memory Plan**: INT8 dense weights + NVFP4 MoE experts in VRAM, FP8 host-mmap PLE n-gram table, VRAM-resident QSA indexer, tiered VRAM + pinned host-RAM INT8 KV cache, and GDN state snapshots with radix prefix caching.
- **Fast Decode & Prefill**: Fused CUDA Graph decode, tensor-core GEMM/MoE and WY-GDN chunked prefill, MTP speculative decoding + prompt n-gram lookup, and continuous batching (up to `B = 4`).
- **Multimodal & Structured Output**: Native ViT image encoder (`visual.*` + 3D interleaved M-RoPE) and grammar-constrained decoding for JSON schemas and tool calls.
- **Pure-Rust HTTP Server (`qwen-server`)**: Static release binary linked directly against `libqwen.a` with native BPE tokenizer and OpenAI, Anthropic, and Responses API compatibility.

## Requirements

- Linux with an NVIDIA `sm_86` GPU (24 GiB VRAM, e.g. RTX 3090) and ~60 GiB host RAM
- CUDA Toolkit (`nvcc` in `/usr/local/cuda` or `CUDA_HOME`) and GCC (`-std=c11`)
- Rust toolchain (`cargo`)
- Python 3 with `torch`, `safetensors`, and `numpy` (offline weight packing only)
- Hugging Face CLI (`hf`) or `huggingface_hub` (model download only)

## Quick Start

### 1. Download BF16 safetensors

```bash
./tools/download_weights.sh
```

By default this downloads `Qwen/Qwen4-35B-A3B` into `~/models/Qwen4-35B`. Use `--repo` and `--out` to override:

```bash
./tools/download_weights.sh --repo Qwen/Qwen4-35B-A3B --out ~/models/Qwen4-35B
```

### 2. Pack runtime weights

Quantize and pack the raw BF16 safetensors into the runtime store (`weights/`):

```bash
python3 tools/pack_weights.py --pack-runtime-int8 --src ~/models/Qwen4-35B --out weights
```

This writes `dense_int8.bin`, `experts_nvfp4.bin`, `embed_tokens.bin`, `ple_fp8.bin`, `lm_head_draft_nvfp4.bin`, `mtp_*`, `vision_bf16.bin`, manifests, and tokenizer files into `weights/`.

### 3. Build engine and server

```bash
make server
```

This builds `build/libqwen.a` and links the standalone `./qwen-server` binary.

### 4. Run the server

```bash
./qwen-server --weights weights --host 0.0.0.0 --port 8089
```

Common flags (`./qwen-server --help` for the full list):

- `--host IP --port N` — bind address and port
- `--weights DIR` — packed runtime weights directory (default: `weights`)
- `--tokenizer DIR` — tokenizer directory (auto-detected from `--weights` if present)
- `--max-context N` — KV context limit (default: `1048576`)
- `--max-batch 1..4` — concurrent decode slots (default: `4`)
- `--kv-dtype int8|bf16` — KV cache dtype (default: `int8`)
- `--use-mtp` / `--no-mtp`, `--mtp-draft-steps 1|2|3` — MTP speculative decoding
- `--enable-vision` / `--no-vision` — vision encoder toggle

## HTTP Endpoints

- `POST /v1/chat/completions` — OpenAI Chat Completions (streaming SSE, reasoning, vision, tool calls, JSON schema)
- `POST /v1/completions` — OpenAI Legacy Completions
- `POST /v1/responses` — OpenAI Responses API
- `POST /v1/messages` & `POST /v1/messages/count_tokens` — Anthropic Messages API
- `POST /v1/tokenize` & `POST /v1/detokenize` — tokenizer endpoints
- `GET /v1/models`, `GET /v1/memory`, `GET /v1/slots`, `DELETE /v1/slots/{id}`, `GET /health`

## Layout

- `include/qwen.h` — public C API
- `src/` — engine runtime, weight loader, host PLE, tiered KV cache, GDN state, prompt lookup
- `src/kernels/` — CUDA kernels (dequant, GDN, QSA, MoE, tensor-core prefill, MTP, batch decode, sampling, vision)
- `server-rs/` — Rust HTTP server, FFI bindings, tokenizer, chat/tool/vision/grammar modules
- `tools/download_weights.sh` — Hugging Face BF16 safetensors downloader
- `tools/pack_weights.py` — offline BF16-to-runtime weight packer
