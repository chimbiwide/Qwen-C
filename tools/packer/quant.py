"""INT8, NVFP4, and FP8 quantization and packing helpers."""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import torch

    from .io_utils import BlobWriter

NVFP4_GROUP = 16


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
    import torch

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


def quantize_nvfp4_2d(
    w_bf16: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, float]:
    """Quantizes [V, H] BF16 lm_head.weight to group-16 NVFP4 and returns (qdata, scales, tscale, cos)."""
    import torch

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
    return qdata_out, scales_out, tscale, cos


def quantize_rowwise_int8(
    w_bf16: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, float]:
    """Per-row symmetric INT8 quantization: w_f32 ~= q_i8 * scale[row], q_i8 in [-127, 127]."""
    import torch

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


def quantize_ple_shard_fp8(
    t_bf16: torch.Tensor,
    shard_idx: int,
    expected_rows: int,
) -> tuple[bytes, float]:
    """Validate and convert a single PLE n-gram BF16 shard tensor to FP8-E4M3 raw bytes."""
    import torch

    if list(t_bf16.shape) != [expected_rows, 128]:
        raise RuntimeError(f"Unexpected shard_{shard_idx} shape {tuple(t_bf16.shape)}")
    t_gpu = t_bf16.to(device="cuda:0")
    max_abs = float(t_gpu.abs().max().item())
    if not torch.isfinite(t_gpu).all() or max_abs > 448.0:
        raise RuntimeError(
            f"PLE shard_{shard_idx} out of FP8-E4M3 range (max_abs={max_abs})"
        )
    raw_fp8 = t_gpu.to(torch.float8_e4m3fn).view(torch.uint8).cpu().numpy().tobytes()
    return raw_fp8, max_abs


def write_nvfp4_expert(
    writer: BlobWriter, name: str, w_bf16: torch.Tensor
) -> list[dict]:
    """Quantize a 3D MoE expert tensor to NVFP4 and append its three blob entries."""
    qdata, scales, tscale = quantize_nvfp4_group16(w_bf16)
    return [
        writer.write_bytes(
            name + ".qdata",
            qdata.numpy().tobytes(),
            "nvfp4_u8",
            list(qdata.shape),
        ),
        writer.write_bytes(
            name + ".scales",
            scales.numpy().tobytes(),
            "fp8_e4m3",
            list(scales.shape),
        ),
        writer.write_bytes(
            name + ".tensor_scale",
            tscale.numpy().tobytes(),
            "f32",
            list(tscale.shape),
        ),
    ]


def write_rowwise_int8(
    writer: BlobWriter, name: str, w_bf16: torch.Tensor
) -> tuple[list[dict], float]:
    """Quantize a 2D BF16 matrix to rowwise INT8 and append weight + scale blob entries."""
    q, s, cos = quantize_rowwise_int8(w_bf16)
    entries = [
        writer.write_bytes(name, q.numpy().tobytes(), "i8", list(q.shape)),
        writer.write_bytes(name + ".scale", s.numpy().tobytes(), "f32", list(s.shape)),
    ]
    return entries, cos
