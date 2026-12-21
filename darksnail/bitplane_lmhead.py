"""
Exact 2-Stage Bit-Plane Q8_0 LM Head for Large-Vocabulary Models (Gemma 4 262,144-Token Vocab).

Implements lossless Q8_0 block quantization decomposed into:
  - Upper 4-bit signed nibble plane ``q_hi`` in ``[-8, 7]``, packed 2 nibbles per ``uint8``
    byte (``[V, D // 2]`` -> 2x smaller weight payload read in Stage 1),
  - Exact residual ``q_lo = q - 16 * q_hi`` (``int8``, lossless for all ``q in [-128, 127]``),
  - Per-32-element block ``float16`` scale ``d`` (``[V, D // 32]``),
  - Per-group (``group_size=256``) directed-round-up ``float16`` Cauchy-Schwarz residual L2 norm
    ``rho_lo`` (V2 bound) AND per-row upper-rounded L1 residual norm ``rho_l1`` (V1 bound),
  - Optional Patch 0061 FP16 activation slack constant ``724.08`` (``32 * 128^2 = 524288 < 724.08^2``).

Stage 1 strictly reads ONLY ``q_hi_packed``, ``d``, and residual bound metadata (``rho_lo`` / ``rho_l1``),
NEVER touching ``q_lo``. Any row with ``s_hi(r) + err(r) + eps < best_exact`` (strict ``<``) is pruned,
preserving 100.0% exact first-index greedy argmax and exact top-k logits (including under Gemma 4's
strictly monotonic ``final_logit_softcapping = 30.0``).
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
import inspect
import math
import time
from typing import Any, Callable, Dict, Iterator, List, Literal, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

try:
    import triton
    import triton.language as tl

    HAS_TRITON = True
except Exception:  # pragma: no cover - CPU / non-Triton environments
    triton = None  # type: ignore[assignment]
    tl = None  # type: ignore[assignment]
    HAS_TRITON = False


Q8_BLOCK_SIZE: int = 32
GEMMA4_DEFAULT_SOFTCAP: float = 30.0
# Patch 0061 exact Metal/FP16 half-MMA slack constant: 32 * 128^2 = 524288 < 724.08^2
PATCH0061_FP16_SLACK_CONST: float = 724.08


def fp32_to_fp16_round_up(x: torch.Tensor) -> torch.Tensor:
    """
    Directed round-up from non-negative float32/float64 tensor to float16.

    Guarantees ``result.to(torch.float64) >= x.to(torch.float64)`` elementwise for all
    non-negative finite inputs up to ``65504.0`` (and saturates to ``+inf`` above FP16 max,
    which remains mathematically sound as an upper bound because rows with ``+inf`` bound
    always survive Stage 1).
    """
    x_f64 = x.detach().to(dtype=torch.float64)
    x_pos = torch.clamp(x_f64, min=0.0)
    h = x_pos.to(dtype=torch.float16)
    under = (h.to(dtype=torch.float64) < x_pos) & torch.isfinite(h)
    if torch.any(under):
        # For non-negative finite IEEE-754 float16 values, incrementing the uint16 bit pattern
        # moves to the exact next representable float16 value toward +inf (0x7bff -> 0x7c00 = +inf).
        bits = h.view(torch.int16)
        bits = torch.where(under, (bits.to(torch.int32) + 1).to(torch.int16), bits)
        h = bits.view(torch.float16)
    return h


def apply_logit_softcap(logits: torch.Tensor, softcap: Optional[float]) -> torch.Tensor:
    """
    Applies Gemma 4's strictly monotonic logit softcapping: ``cap * tanh(z / cap)``.

    Because ``d/dz [cap * tanh(z / cap)] = sech^2(z / cap) > 0`` for all finite ``z`` and
    ``cap > 0``, softcapping strictly preserves exact argmax and top-k ordering.
    """
    if softcap is None or float(softcap) <= 0.0:
        return logits
    cap = float(softcap)
    return cap * torch.tanh(logits / cap)


def pack_q_hi_nibbles(q_hi: torch.Tensor) -> torch.Tensor:
    """
    Packs signed 4-bit nibbles ``q_hi`` in ``[-8, 7]`` of shape ``[V, D]`` (even ``D``)
    into ``uint8`` of shape ``[V, D // 2]`` (low nibble = even index, high nibble = odd index).
    """
    if q_hi.shape[-1] % 2 != 0:
        raise ValueError(f"Last dimension D must be even, got {q_hi.shape[-1]}")
    u4 = (q_hi.to(torch.int16) + 8).clamp(0, 15).to(torch.uint8)
    even = u4[..., 0::2]
    odd = u4[..., 1::2]
    return (even | (odd << 4)).contiguous()


def unpack_q_hi_nibbles(q_hi_packed: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Unpacks ``uint8`` ``[C, D // 2]`` into signed ``int8`` even and odd nibble planes
    each of shape ``[C, D // 2]`` in ``[-8, 7]``.
    """
    even = (q_hi_packed & 0x0F).to(torch.int8) - 8
    odd = ((q_hi_packed >> 4) & 0x0F).to(torch.int8) - 8
    return even, odd


def unpack_q_hi_interleaved(q_hi_packed: torch.Tensor) -> torch.Tensor:
    """Unpacks ``uint8`` ``[C, D // 2]`` back into full interleaved ``int8`` ``[C, D]`` in ``[-8, 7]``."""
    even, odd = unpack_q_hi_nibbles(q_hi_packed)
    out = torch.empty(
        (*q_hi_packed.shape[:-1], q_hi_packed.shape[-1] * 2),
        dtype=torch.int8,
        device=q_hi_packed.device,
    )
    out[..., 0::2] = even
    out[..., 1::2] = odd
    return out


def unpack_q_hi_u32(q_hi_packed: torch.Tensor) -> torch.Tensor:
    """
    Reinterprets ``uint8`` ``[..., D // 2]`` (``D % 8 == 0``) as little-endian ``int32``
    ``[..., D // 8]`` and extracts all 8 signed nibbles in ``[-8, 7]`` via bitshifts
    ``((word >> (4 * nib)) & 0xF) - 8``, matching ``_bitplane_stage1_coalesced_u32_kernel``.
    """
    if q_hi_packed.dtype != torch.uint8:
        raise ValueError(f"Expected uint8 tensor, got {q_hi_packed.dtype}")
    if q_hi_packed.shape[-1] % 4 != 0:
        raise ValueError(
            f"Last dimension D//2={q_hi_packed.shape[-1]} must be divisible by 4 (D % 8 == 0)"
        )
    words = q_hi_packed.contiguous().view(torch.int32)
    out = torch.empty(
        (*q_hi_packed.shape[:-1], q_hi_packed.shape[-1] * 2),
        dtype=torch.int8,
        device=q_hi_packed.device,
    )
    for nib in range(8):
        out[..., nib::8] = (((words >> (4 * nib)) & 0x0F) - 8).to(torch.int8)
    return out


def _compute_group_l2_norms_conservative(
    x: torch.Tensor,
    group_size: int,
    hidden_size: int,
) -> torch.Tensor:
    """
    Fully vectorized conservative upper bound on per-group L2 norms ``||x_g||_2``.

    Supports 1D ``[D]``, 2D ``[B, D]``, or arbitrary ``[..., D]`` inputs with ZERO
    ``.item()`` calls and ZERO GPU->CPU synchronizations. Computes norms in ``float64``,
    casts to ``float32``, and bumps positive finite entries via ``torch.nextafter(..., +inf)``
    so ``result.to(torch.float64) >= true_l2_f64`` holds elementwise.
    """
    if x.shape[-1] != hidden_size:
        raise ValueError(f"Expected last dim {hidden_size}, got {x.shape[-1]}")
    if group_size <= 0:
        raise ValueError(f"group_size must be positive, got {group_size}")

    n_groups = (hidden_size + group_size - 1) // group_size
    prefix_shape = x.shape[:-1]
    x_f64 = x.to(torch.float64)
    rem = hidden_size % group_size
    if rem != 0:
        x_f64 = F.pad(x_f64, (0, group_size - rem))
    x_grp = x_f64.reshape(*prefix_shape, n_groups, group_size)
    nrm_f64 = torch.linalg.vector_norm(x_grp, ord=2, dim=-1)
    nrm_f32 = nrm_f64.to(torch.float32)
    bump_mask = ((nrm_f32 > 0.0) | (nrm_f64 > 0.0)) & torch.isfinite(nrm_f32)
    inf_t = torch.full_like(nrm_f32, float("inf"))
    return torch.where(bump_mask, torch.nextafter(nrm_f32, inf_t), nrm_f32).contiguous()


def _compute_bf16_norm_bounds(x_2d: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Computes conservative ``float32`` upper bounds on ``||bf16(x)||_2`` and ``||x - bf16(x)||_2``
    per row of ``x_2d`` (``[B, D]``) with zero GPU->CPU synchronizations.
    """
    x_f64 = x_2d.to(torch.float64)
    x_hat_f64 = x_2d.to(torch.bfloat16).to(torch.float64)
    x_hat_n64 = torch.linalg.vector_norm(x_hat_f64, ord=2, dim=-1)
    dx_n64 = torch.linalg.vector_norm(x_f64 - x_hat_f64, ord=2, dim=-1)

    x_hat_n32 = x_hat_n64.to(torch.float32)
    dx_n32 = dx_n64.to(torch.float32)

    inf_t = torch.full_like(x_hat_n32, float("inf"))
    x_hat_up = torch.where(
        ((x_hat_n32 > 0.0) | (x_hat_n64 > 0.0)) & torch.isfinite(x_hat_n32),
        torch.nextafter(x_hat_n32, inf_t),
        x_hat_n32,
    )
    dx_up = torch.where(
        ((dx_n32 > 0.0) | (dx_n64 > 0.0)) & torch.isfinite(dx_n32),
        torch.nextafter(dx_n32, inf_t),
        dx_n32,
    )
    return x_hat_up.contiguous(), dx_up.contiguous()


def quantize_q8_0(weight: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Quantizes a 2D weight matrix ``[V, D]`` (``D % 32 == 0``) into standard ``Q8_0`` format:
      - ``q``: ``int8`` tensor of shape ``[V, D]`` in ``[-127, 127]``
      - ``d``: ``float16`` per-32-element block scale of shape ``[V, D // 32]``
    """
    if weight.dim() != 2:
        raise ValueError(f"Expected 2D weight tensor [V, D], got shape {tuple(weight.shape)}")
    V, D = weight.shape
    if D % Q8_BLOCK_SIZE != 0:
        raise ValueError(f"Hidden dim D={D} must be a multiple of {Q8_BLOCK_SIZE}")

    w_blk = weight.detach().to(torch.float32).reshape(V, D // Q8_BLOCK_SIZE, Q8_BLOCK_SIZE)
    amax = w_blk.abs().amax(dim=-1)  # [V, n_blk]
    d = (amax / 127.0).to(torch.float16)  # [V, n_blk]
    d_f32 = d.to(torch.float32).unsqueeze(-1)
    safe_inv_d = torch.where(d_f32 > 0.0, 1.0 / d_f32.clamp(min=1e-30), torch.zeros_like(d_f32))
    q = torch.round(w_blk * safe_inv_d).clamp(-127.0, 127.0).to(torch.int8).reshape(V, D)
    return q.contiguous(), d.contiguous()


def decompose_q8_nibbles(q: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Exact Q8_0 centered 4-bit nibble split matching ``q8_hi_nibble`` in Lean 4:
      ``q_hi = clamp((q + 8) >> 4, -8, 7)``
      ``q_lo = q - 16 * q_hi``

    Satisfies the lossless identity ``q == 16 * q_hi + q_lo`` for all ``q in [-128, 127]``,
    with ``q_lo in [-8, 7]`` for ``q <= 119`` and ``q_lo in [-8, 15]`` across all ``int8``.
    Uses ``int16`` arithmetic (row-chunked for large matrices) to avoid multi-GiB ``int32`` spikes
    on 262,144-vocab LM heads.
    """
    if q.dim() == 2 and q.numel() > 16_777_216:
        V, D = q.shape
        q_hi_out = torch.empty((V, D), dtype=torch.int8, device=q.device)
        q_lo_out = torch.empty((V, D), dtype=torch.int8, device=q.device)
        chunk = max(1, 16_777_216 // max(1, D))
        for start in range(0, V, chunk):
            end = min(V, start + chunk)
            qi = q[start:end].to(torch.int16)
            hi = torch.clamp(torch.div(qi + 8, 16, rounding_mode="floor"), -8, 7)
            lo = qi - 16 * hi
            q_hi_out[start:end] = hi.to(torch.int8)
            q_lo_out[start:end] = lo.to(torch.int8)
        return q_hi_out, q_lo_out

    q_i16 = q.to(torch.int16)
    q_hi = torch.clamp(torch.div(q_i16 + 8, 16, rounding_mode="floor"), -8, 7)
    q_lo = q_i16 - 16 * q_hi
    return q_hi.to(torch.int8), q_lo.to(torch.int8)


def decompose_q8_5bit(q: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Exact Q8_0 centered 5-bit upper-plane split matching ``q8_hi5`` in Lean 4:
      ``q_hi = clamp((q + 4) >> 3, -16, 15)``
      ``q_lo = q - 8 * q_hi``

    Satisfies the lossless identity ``q == 8 * q_hi + q_lo`` for all ``q in [-128, 127]``,
    with ``q_lo in [-4, 3]`` for ``q <= 123`` (exact 2x tighter residual vs. 4-bit) and
    ``q_lo in [-4, 7]`` across all ``int8``. Uses row-chunked ``int16`` arithmetic for large
    matrices to keep peak RAM bounded on 262,144-vocab LM heads.
    """
    if q.dim() == 2 and q.numel() > 16_777_216:
        V, D = q.shape
        q_hi_out = torch.empty((V, D), dtype=torch.int8, device=q.device)
        q_lo_out = torch.empty((V, D), dtype=torch.int8, device=q.device)
        chunk = max(1, 16_777_216 // max(1, D))
        for start in range(0, V, chunk):
            end = min(V, start + chunk)
            qi = q[start:end].to(torch.int16)
            hi = torch.clamp(torch.div(qi + 4, 8, rounding_mode="floor"), -16, 15)
            lo = qi - 8 * hi
            q_hi_out[start:end] = hi.to(torch.int8)
            q_lo_out[start:end] = lo.to(torch.int8)
        return q_hi_out, q_lo_out

    q_i16 = q.to(torch.int16)
    q_hi = torch.clamp(torch.div(q_i16 + 4, 8, rounding_mode="floor"), -16, 15)
    q_lo = q_i16 - 8 * q_hi
    return q_hi.to(torch.int8), q_lo.to(torch.int8)


def pack_q_hi_5bit(q_hi: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Packs signed 5-bit upper-plane values ``q_hi`` in ``[-16, 15]`` of shape ``[..., D]``
    (``D % 32 == 0``) into a zero-overhead 4+1-bit plane representation:
      - ``q_hi_packed``: ``uint8[..., D // 2]`` holding low 4 bits ``u4 = u5 & 0x0F``
        (2 nibbles per byte, identical layout to 4-bit ``pack_q_hi_nibbles``),
      - ``q_hi_b4``: ``int32[..., D // 32]`` holding high bit ``b4 = (u5 >> 4) & 1``
        packed 32 bits per ``int32`` (bit ``k`` of word ``blk`` = ``b4[..., 32 * blk + k]``),
    where ``u5 = clamp(q_hi + 16, 0, 31)``.
    """
    D = q_hi.shape[-1]
    if D % Q8_BLOCK_SIZE != 0:
        raise ValueError(f"Last dimension D={D} must be a multiple of {Q8_BLOCK_SIZE}")

    def _pack_chunk(chunk_t: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        prefix = chunk_t.shape[:-1]
        u5 = (chunk_t.to(torch.int16) + 16).clamp(0, 31).to(torch.uint8)
        u4 = u5 & 0x0F
        packed_u4 = (u4[..., 0::2] | (u4[..., 1::2] << 4)).contiguous()
        b4 = ((u5 >> 4) & 1).reshape(*prefix, D // 8, 8)
        b4_bytes = (
            b4[..., 0]
            | (b4[..., 1] << 1)
            | (b4[..., 2] << 2)
            | (b4[..., 3] << 3)
            | (b4[..., 4] << 4)
            | (b4[..., 5] << 5)
            | (b4[..., 6] << 6)
            | (b4[..., 7] << 7)
        ).contiguous()
        b4_i32 = b4_bytes.view(torch.int32).contiguous()
        return packed_u4, b4_i32

    if q_hi.dim() == 2 and q_hi.numel() > 16_777_216:
        V = q_hi.shape[0]
        q_hi_packed = torch.empty((V, D // 2), dtype=torch.uint8, device=q_hi.device)
        q_hi_b4 = torch.empty((V, D // Q8_BLOCK_SIZE), dtype=torch.int32, device=q_hi.device)
        chunk = max(1, 16_777_216 // max(1, D))
        for start in range(0, V, chunk):
            end = min(V, start + chunk)
            p_c, b_c = _pack_chunk(q_hi[start:end])
            q_hi_packed[start:end] = p_c
            q_hi_b4[start:end] = b_c
        return q_hi_packed, q_hi_b4

    return _pack_chunk(q_hi)


def unpack_q_hi_5bit(q_hi_packed: torch.Tensor, q_hi_b4: torch.Tensor) -> torch.Tensor:
    """
    Unpacks 4+1-bit plane tensors ``q_hi_packed`` (``uint8[..., D // 2]``) and ``q_hi_b4``
    (``int32[..., D // 32]``) back into signed ``int8[..., D]`` in ``[-16, 15]`` via
    ``q_hi = (u4 + (b4 << 4)) - 16``.
    """
    if q_hi_packed.dtype != torch.uint8:
        raise ValueError(f"Expected uint8 q_hi_packed, got {q_hi_packed.dtype}")
    if q_hi_b4.dtype != torch.int32:
        raise ValueError(f"Expected int32 q_hi_b4, got {q_hi_b4.dtype}")
    D = q_hi_packed.shape[-1] * 2
    if D % Q8_BLOCK_SIZE != 0:
        raise ValueError(f"Unpacked dimension D={D} must be a multiple of {Q8_BLOCK_SIZE}")
    prefix = q_hi_packed.shape[:-1]
    expected_b4_shape = (*prefix, D // Q8_BLOCK_SIZE)
    if tuple(q_hi_b4.shape) != expected_b4_shape:
        raise ValueError(f"q_hi_b4 shape {tuple(q_hi_b4.shape)} != expected {expected_b4_shape}")

    out = torch.empty((*prefix, D), dtype=torch.int8, device=q_hi_packed.device)
    out[..., 0::2] = (q_hi_packed & 0x0F).to(torch.int8)
    out[..., 1::2] = ((q_hi_packed >> 4) & 0x0F).to(torch.int8)

    shifts = torch.arange(32, dtype=torch.int32, device=q_hi_b4.device)
    b4 = ((q_hi_b4.unsqueeze(-1) >> shifts) & 1).to(torch.int8).reshape(*prefix, D)
    return (out + (b4 << 4) - 16).contiguous()


if HAS_TRITON:  # pragma: no cover - requires Triton + CUDA runtime

    @triton.jit
    def _bitplane_stage1_coalesced_u32_kernel(
        q_hi_u32_ptr,
        d_ptr,
        rho_lo_ptr,
        x_ptr,
        x_grp_norm_ptr,
        s_hi_out_ptr,
        err_out_ptr,
        V,
        D_U32: tl.constexpr,
        N_BLK: tl.constexpr,
        N_GRP: tl.constexpr,
        BLOCK_V: tl.constexpr,
        BLOCK_K_U32: tl.constexpr,
        BLOCK_G: tl.constexpr,
    ):
        """
        High-bandwidth vectorized coalesced ``BLOCK_V x BLOCK_K_U32`` Stage-1 GEMV kernel.

        Reinterprets ``q_hi_packed`` ``[V, D // 2]`` (``uint8``) as ``int32`` ``[V, D // 8]``,
        unpacks all 8 signed nibbles per ``int32`` word in registers via bitshifts, and
        broadcasts 8 strided lane vectors of ``x`` across all ``BLOCK_V`` rows in the CTA
        for ``BLOCK_V``x register/L1 reuse of ``x``.

        STRICT MEMORY CONTRACT: Reads ONLY ``q_hi_u32``, ``d``, and ``rho_lo`` (NEVER ``q_lo``).
        """
        pid = tl.program_id(0)
        rows = pid * BLOCK_V + tl.arange(0, BLOCK_V)
        row_mask = rows < V
        rows_i64 = rows.to(tl.int64)

        s_acc = tl.zeros((BLOCK_V,), dtype=tl.float32)
        for k_start in range(0, D_U32, BLOCK_K_U32):
            k_offs = k_start + tl.arange(0, BLOCK_K_U32)
            k_mask = k_offs < D_U32

            words = tl.load(
                q_hi_u32_ptr + rows_i64[:, None] * D_U32 + k_offs[None, :],
                mask=row_mask[:, None] & k_mask[None, :],
                other=0,
            )
            q0 = ((words & 0x0F) - 8).to(tl.float32)
            q1 = (((words >> 4) & 0x0F) - 8).to(tl.float32)
            q2 = (((words >> 8) & 0x0F) - 8).to(tl.float32)
            q3 = (((words >> 12) & 0x0F) - 8).to(tl.float32)
            q4 = (((words >> 16) & 0x0F) - 8).to(tl.float32)
            q5 = (((words >> 20) & 0x0F) - 8).to(tl.float32)
            q6 = (((words >> 24) & 0x0F) - 8).to(tl.float32)
            q7 = (((words >> 28) & 0x0F) - 8).to(tl.float32)

            x_base = k_offs * 8
            x0 = tl.load(x_ptr + x_base + 0, mask=k_mask, other=0.0).to(tl.float32)
            x1 = tl.load(x_ptr + x_base + 1, mask=k_mask, other=0.0).to(tl.float32)
            x2 = tl.load(x_ptr + x_base + 2, mask=k_mask, other=0.0).to(tl.float32)
            x3 = tl.load(x_ptr + x_base + 3, mask=k_mask, other=0.0).to(tl.float32)
            x4 = tl.load(x_ptr + x_base + 4, mask=k_mask, other=0.0).to(tl.float32)
            x5 = tl.load(x_ptr + x_base + 5, mask=k_mask, other=0.0).to(tl.float32)
            x6 = tl.load(x_ptr + x_base + 6, mask=k_mask, other=0.0).to(tl.float32)
            x7 = tl.load(x_ptr + x_base + 7, mask=k_mask, other=0.0).to(tl.float32)

            dot8 = (
                q0 * x0[None, :]
                + q1 * x1[None, :]
                + q2 * x2[None, :]
                + q3 * x3[None, :]
                + q4 * x4[None, :]
                + q5 * x5[None, :]
                + q6 * x6[None, :]
                + q7 * x7[None, :]
            )

            blk_idx = k_offs >> 2
            d_val = tl.load(
                d_ptr + rows_i64[:, None] * N_BLK + blk_idx[None, :],
                mask=row_mask[:, None] & k_mask[None, :] & (blk_idx[None, :] < N_BLK),
                other=0.0,
            ).to(tl.float32)
            s_acc += tl.sum(d_val * dot8, axis=1)

        s_acc = 16.0 * s_acc

        err_acc = tl.zeros((BLOCK_V,), dtype=tl.float32)
        grp_offs = tl.arange(0, BLOCK_G)
        for g_start in range(0, N_GRP, BLOCK_G):
            g_idx = g_start + grp_offs
            g_mask = g_idx < N_GRP
            rho = tl.load(
                rho_lo_ptr + rows_i64[:, None] * N_GRP + g_idx[None, :],
                mask=row_mask[:, None] & g_mask[None, :],
                other=0.0,
            ).to(tl.float32)
            xn = tl.load(x_grp_norm_ptr + g_idx, mask=g_mask, other=0.0).to(tl.float32)
            err_acc += tl.sum(rho * xn[None, :], axis=1)

        tl.store(s_hi_out_ptr + rows_i64, s_acc, mask=row_mask)
        tl.store(err_out_ptr + rows_i64, err_acc, mask=row_mask)

    @triton.jit
    def _bitplane_stage1_coalesced_u32_fused_ub_kernel(
        q_hi_u32_ptr,
        d_ptr,
        rho_lo_ptr,
        x_ptr,
        x_grp_norm_ptr,
        s_hi_out_ptr,
        ub_out_ptr,
        V,
        safety_eps,
        D_U32: tl.constexpr,
        N_BLK: tl.constexpr,
        N_GRP: tl.constexpr,
        BLOCK_V: tl.constexpr,
        BLOCK_K_U32: tl.constexpr,
        BLOCK_G: tl.constexpr,
    ):
        """
        Fused Stage-1 + conservative Upper-Bound coalesced ``u32`` GEMV kernel (``hi_bits == 4``).

        Supports 2D grid ``(cdiv(V, BLOCK_V), B)`` for ``B >= 1`` (optimal for ``B < 16``,
        especially ``B == 1``), computing ``s_hi`` and
        ``ub = s_hi + err + (safety_eps + 1e-5 * (|s_hi| + err))`` in a single pass with zero
        intermediate DRAM round-trips for ``err`` or ``margin``.

        STRICT MEMORY CONTRACT: Reads ONLY ``q_hi_u32``, ``d``, and ``rho_lo`` (NEVER ``q_lo``).
        """
        pid_v = tl.program_id(0)
        pid_b = tl.program_id(1)
        b_i64 = pid_b.to(tl.int64)
        rows = pid_v * BLOCK_V + tl.arange(0, BLOCK_V)
        row_mask = rows < V
        rows_i64 = rows.to(tl.int64)
        x_row_base = b_i64 * (D_U32 * 8)

        s_acc = tl.zeros((BLOCK_V,), dtype=tl.float32)
        for k_start in range(0, D_U32, BLOCK_K_U32):
            k_offs = k_start + tl.arange(0, BLOCK_K_U32)
            k_mask = k_offs < D_U32

            words = tl.load(
                q_hi_u32_ptr + rows_i64[:, None] * D_U32 + k_offs[None, :],
                mask=row_mask[:, None] & k_mask[None, :],
                other=0,
            )
            q0 = ((words & 0x0F) - 8).to(tl.float32)
            q1 = (((words >> 4) & 0x0F) - 8).to(tl.float32)
            q2 = (((words >> 8) & 0x0F) - 8).to(tl.float32)
            q3 = (((words >> 12) & 0x0F) - 8).to(tl.float32)
            q4 = (((words >> 16) & 0x0F) - 8).to(tl.float32)
            q5 = (((words >> 20) & 0x0F) - 8).to(tl.float32)
            q6 = (((words >> 24) & 0x0F) - 8).to(tl.float32)
            q7 = (((words >> 28) & 0x0F) - 8).to(tl.float32)

            x_base = x_row_base + k_offs.to(tl.int64) * 8
            x0 = tl.load(x_ptr + x_base + 0, mask=k_mask, other=0.0).to(tl.float32)
            x1 = tl.load(x_ptr + x_base + 1, mask=k_mask, other=0.0).to(tl.float32)
            x2 = tl.load(x_ptr + x_base + 2, mask=k_mask, other=0.0).to(tl.float32)
            x3 = tl.load(x_ptr + x_base + 3, mask=k_mask, other=0.0).to(tl.float32)
            x4 = tl.load(x_ptr + x_base + 4, mask=k_mask, other=0.0).to(tl.float32)
            x5 = tl.load(x_ptr + x_base + 5, mask=k_mask, other=0.0).to(tl.float32)
            x6 = tl.load(x_ptr + x_base + 6, mask=k_mask, other=0.0).to(tl.float32)
            x7 = tl.load(x_ptr + x_base + 7, mask=k_mask, other=0.0).to(tl.float32)

            dot8 = (
                q0 * x0[None, :]
                + q1 * x1[None, :]
                + q2 * x2[None, :]
                + q3 * x3[None, :]
                + q4 * x4[None, :]
                + q5 * x5[None, :]
                + q6 * x6[None, :]
                + q7 * x7[None, :]
            )

            blk_idx = k_offs >> 2
            d_val = tl.load(
                d_ptr + rows_i64[:, None] * N_BLK + blk_idx[None, :],
                mask=row_mask[:, None] & k_mask[None, :] & (blk_idx[None, :] < N_BLK),
                other=0.0,
            ).to(tl.float32)
            s_acc += tl.sum(d_val * dot8, axis=1)

        s_acc = 16.0 * s_acc

        err_acc = tl.zeros((BLOCK_V,), dtype=tl.float32)
        grp_offs = tl.arange(0, BLOCK_G)
        x_grp_base = b_i64 * N_GRP
        for g_start in range(0, N_GRP, BLOCK_G):
            g_idx = g_start + grp_offs
            g_mask = g_idx < N_GRP
            rho = tl.load(
                rho_lo_ptr + rows_i64[:, None] * N_GRP + g_idx[None, :],
                mask=row_mask[:, None] & g_mask[None, :],
                other=0.0,
            ).to(tl.float32)
            xn = tl.load(
                x_grp_norm_ptr + x_grp_base + g_idx.to(tl.int64),
                mask=g_mask,
                other=0.0,
            ).to(tl.float32)
            err_acc += tl.sum(rho * xn[None, :], axis=1)

        margin = (safety_eps + 1e-5 * (tl.abs(s_acc) + err_acc)).to(tl.float32)
        ub = (s_acc + err_acc + margin).to(tl.float32)
        out_offs = b_i64 * V + rows_i64
        tl.store(s_hi_out_ptr + out_offs, s_acc, mask=row_mask)
        tl.store(ub_out_ptr + out_offs, ub, mask=row_mask)

    @triton.jit
    def _bitplane_stage1_batched_tensorcore_kernel(
        q_hi_ptr,
        d_ptr,
        rho_lo_ptr,
        x_ptr,
        x_grp_norm_ptr,
        x_hat_norm_ptr,
        dx_norm_ptr,
        s_hi_out_ptr,
        err_out_ptr,
        B,
        V,
        safety_eps,
        D: tl.constexpr,
        D_HALF: tl.constexpr,
        N_BLK: tl.constexpr,
        N_GRP: tl.constexpr,
        BLOCK_B: tl.constexpr,
        BLOCK_V: tl.constexpr,
        BLOCK_K: tl.constexpr,
        FUSED_UB: tl.constexpr = False,
    ):
        """
        Batched Tensor-Core Stage-1 screening kernel for ``B >= 16``.

        Tiles ``[BLOCK_B, BLOCK_V]``, unpacks ``q_hi_packed`` tiles into ``bfloat16``
        pre-multiplied by ``16.0 * d`` in registers, accumulates ``tl.dot(x_tile, w_hi_tile^T, acc)``
        on Tensor Cores in ``float32``, and adds certified Cauchy-Schwarz BF16 rounding slack to
        ``err`` so exactness holds even on zero-residual ties.

        STRICT MEMORY CONTRACT: Reads ONLY ``q_hi_packed``, ``d``, and ``rho_lo`` (NEVER ``q_lo``).
        """
        pid_v = tl.program_id(0)
        pid_b = tl.program_id(1)

        v_offs = pid_v * BLOCK_V + tl.arange(0, BLOCK_V)
        b_offs = pid_b * BLOCK_B + tl.arange(0, BLOCK_B)
        v_mask = v_offs < V
        b_mask = b_offs < B
        v_offs_i64 = v_offs.to(tl.int64)
        b_offs_i64 = b_offs.to(tl.int64)

        acc = tl.zeros((BLOCK_B, BLOCK_V), dtype=tl.float32)
        w_sq_acc = tl.zeros((BLOCK_V,), dtype=tl.float32)
        dw_sq_acc = tl.zeros((BLOCK_V,), dtype=tl.float32)

        for k_start in range(0, D, BLOCK_K):
            k_offs = k_start + tl.arange(0, BLOCK_K)
            k_mask = k_offs < D
            byte_offs = k_offs >> 1
            nibble_shift = (k_offs & 1) * 4
            blk_offs = k_offs >> 5

            packed = tl.load(
                q_hi_ptr + v_offs_i64[:, None] * D_HALF + byte_offs[None, :],
                mask=v_mask[:, None] & k_mask[None, :],
                other=0,
            ).to(tl.int32)
            q_hi = ((packed >> nibble_shift[None, :]) & 0x0F).to(tl.float32) - 8.0
            d_val = tl.load(
                d_ptr + v_offs_i64[:, None] * N_BLK + blk_offs[None, :],
                mask=v_mask[:, None] & k_mask[None, :] & (blk_offs[None, :] < N_BLK),
                other=0.0,
            ).to(tl.float32)
            w_hi_f32 = 16.0 * d_val * q_hi
            w_hi_bf16 = w_hi_f32.to(tl.bfloat16)

            dw = w_hi_f32 - w_hi_bf16.to(tl.float32)
            w_sq_acc += tl.sum(w_hi_f32 * w_hi_f32, axis=1)
            dw_sq_acc += tl.sum(dw * dw, axis=1)

            x_f32 = tl.load(
                x_ptr + b_offs_i64[:, None] * D + k_offs[None, :],
                mask=b_mask[:, None] & k_mask[None, :],
                other=0.0,
            ).to(tl.float32)
            x_bf16 = x_f32.to(tl.bfloat16)

            acc = tl.dot(x_bf16, tl.trans(w_hi_bf16), acc)

        out_offs = b_offs_i64[:, None] * V + v_offs_i64[None, :]
        out_mask = b_mask[:, None] & v_mask[None, :]
        tl.store(s_hi_out_ptr + out_offs, acc, mask=out_mask)

        err_acc = tl.zeros((BLOCK_B, BLOCK_V), dtype=tl.float32)
        for g in range(N_GRP):
            x_g = tl.load(
                x_grp_norm_ptr + b_offs_i64 * N_GRP + g,
                mask=b_mask,
                other=0.0,
            ).to(tl.float32)
            rho_g = tl.load(
                rho_lo_ptr + v_offs_i64 * N_GRP + g,
                mask=v_mask,
                other=0.0,
            ).to(tl.float32)
            err_acc += x_g[:, None] * rho_g[None, :]

        w_norm = tl.sqrt(w_sq_acc)
        dw_norm = tl.sqrt(dw_sq_acc)
        x_hat_n = tl.load(x_hat_norm_ptr + b_offs_i64, mask=b_mask, other=0.0).to(tl.float32)
        dx_n = tl.load(dx_norm_ptr + b_offs_i64, mask=b_mask, other=0.0).to(tl.float32)
        err_acc += 1.0001 * (dx_n[:, None] * w_norm[None, :] + x_hat_n[:, None] * dw_norm[None, :])

        if FUSED_UB:
            margin = (safety_eps + 1e-5 * (tl.abs(acc) + err_acc)).to(tl.float32)
            out_second = (acc + err_acc + margin).to(tl.float32)
        else:
            out_second = err_acc
        tl.store(err_out_ptr + out_offs, out_second, mask=out_mask)

    @triton.jit
    def _bitplane_stage2_sparse_triton_kernel(
        q_hi_ptr,
        q_lo_ptr,
        d_ptr,
        x_ptr,
        rows_ptr,
        out_ptr,
        D: tl.constexpr,
        D_HALF: tl.constexpr,
        N_BLK: tl.constexpr,
        BLOCK_K: tl.constexpr,
    ):
        """
        Fused Stage-2 sparse-row exact ``Q8_0`` dot-product kernel.

        Evaluates ONLY the ``M = rows_ptr.numel()`` surviving row indices directly in a
        single fused pass over ``q_hi_packed``, ``q_lo``, and ``d`` without allocating
        intermediate PyTorch gather copies.
        """
        pid = tl.program_id(0)
        pid_i64 = pid.to(tl.int64)
        row = tl.load(rows_ptr + pid_i64).to(tl.int64)

        acc = 0.0
        for k_start in range(0, D, BLOCK_K):
            k_offs = k_start + tl.arange(0, BLOCK_K)
            k_mask = k_offs < D
            byte_offs = k_offs >> 1
            nibble_shift = (k_offs & 1) * 4
            blk_offs = k_offs >> 5

            packed = tl.load(
                q_hi_ptr + row * D_HALF + byte_offs,
                mask=k_mask,
                other=0,
            ).to(tl.int32)
            q_hi = ((packed >> nibble_shift) & 0x0F) - 8
            q_lo = tl.load(
                q_lo_ptr + row * D + k_offs,
                mask=k_mask,
                other=0,
            ).to(tl.int32)
            q_full = (16 * q_hi + q_lo).to(tl.float32)

            x_val = tl.load(x_ptr + k_offs, mask=k_mask, other=0.0).to(tl.float32)
            d_val = tl.load(
                d_ptr + row * N_BLK + blk_offs,
                mask=k_mask & (blk_offs < N_BLK),
                other=0.0,
            ).to(tl.float32)
            acc += tl.sum(d_val * (q_full * x_val), axis=0)

        tl.store(out_ptr + pid_i64, acc)

    @triton.jit
    def _bitplane_stage2_batched_sparse_triton_kernel(
        q_hi_ptr,
        q_lo_ptr,
        d_ptr,
        x_ptr,
        batch_idx_ptr,
        rows_ptr,
        out_ptr,
        D: tl.constexpr,
        D_HALF: tl.constexpr,
        N_BLK: tl.constexpr,
        BLOCK_K: tl.constexpr,
    ):
        """
        Batched fused Stage-2 sparse-pair exact ``Q8_0`` dot-product kernel (``hi_bits == 4``).

        Evaluates all ``M`` flat ``(batch_idx[m], rows[m])`` pairs across the entire batch in
        ONE single kernel launch of grid ``(M,)``.
        """
        pid = tl.program_id(0)
        pid_i64 = pid.to(tl.int64)
        b = tl.load(batch_idx_ptr + pid_i64).to(tl.int64)
        row = tl.load(rows_ptr + pid_i64).to(tl.int64)

        acc = 0.0
        for k_start in range(0, D, BLOCK_K):
            k_offs = k_start + tl.arange(0, BLOCK_K)
            k_mask = k_offs < D
            byte_offs = k_offs >> 1
            nibble_shift = (k_offs & 1) * 4
            blk_offs = k_offs >> 5

            packed = tl.load(
                q_hi_ptr + row * D_HALF + byte_offs,
                mask=k_mask,
                other=0,
            ).to(tl.int32)
            q_hi = ((packed >> nibble_shift) & 0x0F) - 8
            q_lo = tl.load(
                q_lo_ptr + row * D + k_offs,
                mask=k_mask,
                other=0,
            ).to(tl.int32)
            q_full = (16 * q_hi + q_lo).to(tl.float32)

            x_val = tl.load(
                x_ptr + b * D + k_offs,
                mask=k_mask,
                other=0.0,
            ).to(tl.float32)
            d_val = tl.load(
                d_ptr + row * N_BLK + blk_offs,
                mask=k_mask & (blk_offs < N_BLK),
                other=0.0,
            ).to(tl.float32)
            acc += tl.sum(d_val * (q_full * x_val), axis=0)

        tl.store(out_ptr + pid_i64, acc)

    @triton.jit
    def _bitplane_stage1_coalesced_u32_5bit_kernel(
        q_hi_u32_ptr,
        q_hi_b4_ptr,
        d_ptr,
        rho_lo_ptr,
        x_ptr,
        x_grp_norm_ptr,
        s_hi_out_ptr,
        err_out_ptr,
        V,
        D_U32: tl.constexpr,
        N_BLK: tl.constexpr,
        N_GRP: tl.constexpr,
        BLOCK_V: tl.constexpr,
        BLOCK_K_U32: tl.constexpr,
        BLOCK_G: tl.constexpr,
    ):
        """
        High-bandwidth vectorized coalesced ``BLOCK_V x BLOCK_K_U32`` 5-bit Stage-1 GEMV kernel.

        Reinterprets ``q_hi_packed`` ``[V, D // 2]`` (``uint8``) as ``int32`` ``[V, D // 8]`` and
        combines each 8-nibble word with its matching 8 high bits from ``q_hi_b4`` ``[V, D // 32]``
        in registers, reconstructing signed 5-bit values ``q_hi = (u4 | (b4 << 4)) - 16`` scaled
        by ``8.0 * d``.

        STRICT MEMORY CONTRACT: Reads ONLY ``q_hi_u32``, ``q_hi_b4``, ``d``, and ``rho_lo``
        (NEVER ``q_lo``).
        """
        pid = tl.program_id(0)
        rows = pid * BLOCK_V + tl.arange(0, BLOCK_V)
        row_mask = rows < V
        rows_i64 = rows.to(tl.int64)

        s_acc = tl.zeros((BLOCK_V,), dtype=tl.float32)
        for k_start in range(0, D_U32, BLOCK_K_U32):
            k_offs = k_start + tl.arange(0, BLOCK_K_U32)
            k_mask = k_offs < D_U32
            blk_idx = k_offs >> 2
            b4_shift = (k_offs & 3) * 8

            words = tl.load(
                q_hi_u32_ptr + rows_i64[:, None] * D_U32 + k_offs[None, :],
                mask=row_mask[:, None] & k_mask[None, :],
                other=0,
            )
            b4_words = tl.load(
                q_hi_b4_ptr + rows_i64[:, None] * N_BLK + blk_idx[None, :],
                mask=row_mask[:, None] & k_mask[None, :] & (blk_idx[None, :] < N_BLK),
                other=0,
            )
            b4_byte = (b4_words >> b4_shift[None, :]) & 0xFF

            q0 = (((words & 0x0F) | ((b4_byte & 1) << 4)) - 16).to(tl.float32)
            q1 = ((((words >> 4) & 0x0F) | (((b4_byte >> 1) & 1) << 4)) - 16).to(tl.float32)
            q2 = ((((words >> 8) & 0x0F) | (((b4_byte >> 2) & 1) << 4)) - 16).to(tl.float32)
            q3 = ((((words >> 12) & 0x0F) | (((b4_byte >> 3) & 1) << 4)) - 16).to(tl.float32)
            q4 = ((((words >> 16) & 0x0F) | (((b4_byte >> 4) & 1) << 4)) - 16).to(tl.float32)
            q5 = ((((words >> 20) & 0x0F) | (((b4_byte >> 5) & 1) << 4)) - 16).to(tl.float32)
            q6 = ((((words >> 24) & 0x0F) | (((b4_byte >> 6) & 1) << 4)) - 16).to(tl.float32)
            q7 = ((((words >> 28) & 0x0F) | (((b4_byte >> 7) & 1) << 4)) - 16).to(tl.float32)

            x_base = k_offs * 8
            x0 = tl.load(x_ptr + x_base + 0, mask=k_mask, other=0.0).to(tl.float32)
            x1 = tl.load(x_ptr + x_base + 1, mask=k_mask, other=0.0).to(tl.float32)
            x2 = tl.load(x_ptr + x_base + 2, mask=k_mask, other=0.0).to(tl.float32)
            x3 = tl.load(x_ptr + x_base + 3, mask=k_mask, other=0.0).to(tl.float32)
            x4 = tl.load(x_ptr + x_base + 4, mask=k_mask, other=0.0).to(tl.float32)
            x5 = tl.load(x_ptr + x_base + 5, mask=k_mask, other=0.0).to(tl.float32)
            x6 = tl.load(x_ptr + x_base + 6, mask=k_mask, other=0.0).to(tl.float32)
            x7 = tl.load(x_ptr + x_base + 7, mask=k_mask, other=0.0).to(tl.float32)

            dot8 = (
                q0 * x0[None, :]
                + q1 * x1[None, :]
                + q2 * x2[None, :]
                + q3 * x3[None, :]
                + q4 * x4[None, :]
                + q5 * x5[None, :]
                + q6 * x6[None, :]
                + q7 * x7[None, :]
            )

            d_val = tl.load(
                d_ptr + rows_i64[:, None] * N_BLK + blk_idx[None, :],
                mask=row_mask[:, None] & k_mask[None, :] & (blk_idx[None, :] < N_BLK),
                other=0.0,
            ).to(tl.float32)
            s_acc += tl.sum(d_val * dot8, axis=1)

        s_acc = 8.0 * s_acc

        err_acc = tl.zeros((BLOCK_V,), dtype=tl.float32)
        grp_offs = tl.arange(0, BLOCK_G)
        for g_start in range(0, N_GRP, BLOCK_G):
            g_idx = g_start + grp_offs
            g_mask = g_idx < N_GRP
            rho = tl.load(
                rho_lo_ptr + rows_i64[:, None] * N_GRP + g_idx[None, :],
                mask=row_mask[:, None] & g_mask[None, :],
                other=0.0,
            ).to(tl.float32)
            xn = tl.load(x_grp_norm_ptr + g_idx, mask=g_mask, other=0.0).to(tl.float32)
            err_acc += tl.sum(rho * xn[None, :], axis=1)

        tl.store(s_hi_out_ptr + rows_i64, s_acc, mask=row_mask)
        tl.store(err_out_ptr + rows_i64, err_acc, mask=row_mask)

    @triton.jit
    def _bitplane_stage1_coalesced_u32_5bit_fused_ub_kernel(
        q_hi_u32_ptr,
        q_hi_b4_ptr,
        d_ptr,
        rho_lo_ptr,
        x_ptr,
        x_grp_norm_ptr,
        s_hi_out_ptr,
        ub_out_ptr,
        V,
        safety_eps,
        D_U32: tl.constexpr,
        N_BLK: tl.constexpr,
        N_GRP: tl.constexpr,
        BLOCK_V: tl.constexpr,
        BLOCK_K_U32: tl.constexpr,
        BLOCK_G: tl.constexpr,
    ):
        """
        Fused Stage-1 + conservative Upper-Bound coalesced ``u32`` 5-bit GEMV kernel.

        Supports 2D grid ``(cdiv(V, BLOCK_V), B)`` for ``B >= 1`` (optimal for ``B < 16``,
        especially ``B == 1``), computing ``s_hi`` and
        ``ub = s_hi + err + (safety_eps + 1e-5 * (|s_hi| + err))`` in a single pass with zero
        intermediate DRAM round-trips for ``err`` or ``margin``.

        STRICT MEMORY CONTRACT: Reads ONLY ``q_hi_u32``, ``q_hi_b4``, ``d``, and ``rho_lo``
        (NEVER ``q_lo``).
        """
        pid_v = tl.program_id(0)
        pid_b = tl.program_id(1)
        b_i64 = pid_b.to(tl.int64)
        rows = pid_v * BLOCK_V + tl.arange(0, BLOCK_V)
        row_mask = rows < V
        rows_i64 = rows.to(tl.int64)
        x_row_base = b_i64 * (D_U32 * 8)

        s_acc = tl.zeros((BLOCK_V,), dtype=tl.float32)
        for k_start in range(0, D_U32, BLOCK_K_U32):
            k_offs = k_start + tl.arange(0, BLOCK_K_U32)
            k_mask = k_offs < D_U32
            blk_idx = k_offs >> 2
            b4_shift = (k_offs & 3) * 8

            words = tl.load(
                q_hi_u32_ptr + rows_i64[:, None] * D_U32 + k_offs[None, :],
                mask=row_mask[:, None] & k_mask[None, :],
                other=0,
            )
            b4_words = tl.load(
                q_hi_b4_ptr + rows_i64[:, None] * N_BLK + blk_idx[None, :],
                mask=row_mask[:, None] & k_mask[None, :] & (blk_idx[None, :] < N_BLK),
                other=0,
            )
            b4_byte = (b4_words >> b4_shift[None, :]) & 0xFF

            q0 = (((words & 0x0F) | ((b4_byte & 1) << 4)) - 16).to(tl.float32)
            q1 = ((((words >> 4) & 0x0F) | (((b4_byte >> 1) & 1) << 4)) - 16).to(tl.float32)
            q2 = ((((words >> 8) & 0x0F) | (((b4_byte >> 2) & 1) << 4)) - 16).to(tl.float32)
            q3 = ((((words >> 12) & 0x0F) | (((b4_byte >> 3) & 1) << 4)) - 16).to(tl.float32)
            q4 = ((((words >> 16) & 0x0F) | (((b4_byte >> 4) & 1) << 4)) - 16).to(tl.float32)
            q5 = ((((words >> 20) & 0x0F) | (((b4_byte >> 5) & 1) << 4)) - 16).to(tl.float32)
            q6 = ((((words >> 24) & 0x0F) | (((b4_byte >> 6) & 1) << 4)) - 16).to(tl.float32)
            q7 = ((((words >> 28) & 0x0F) | (((b4_byte >> 7) & 1) << 4)) - 16).to(tl.float32)

            x_base = x_row_base + k_offs.to(tl.int64) * 8
            x0 = tl.load(x_ptr + x_base + 0, mask=k_mask, other=0.0).to(tl.float32)
            x1 = tl.load(x_ptr + x_base + 1, mask=k_mask, other=0.0).to(tl.float32)
            x2 = tl.load(x_ptr + x_base + 2, mask=k_mask, other=0.0).to(tl.float32)
            x3 = tl.load(x_ptr + x_base + 3, mask=k_mask, other=0.0).to(tl.float32)
            x4 = tl.load(x_ptr + x_base + 4, mask=k_mask, other=0.0).to(tl.float32)
            x5 = tl.load(x_ptr + x_base + 5, mask=k_mask, other=0.0).to(tl.float32)
            x6 = tl.load(x_ptr + x_base + 6, mask=k_mask, other=0.0).to(tl.float32)
            x7 = tl.load(x_ptr + x_base + 7, mask=k_mask, other=0.0).to(tl.float32)

            dot8 = (
                q0 * x0[None, :]
                + q1 * x1[None, :]
                + q2 * x2[None, :]
                + q3 * x3[None, :]
                + q4 * x4[None, :]
                + q5 * x5[None, :]
                + q6 * x6[None, :]
                + q7 * x7[None, :]
            )

            d_val = tl.load(
                d_ptr + rows_i64[:, None] * N_BLK + blk_idx[None, :],
                mask=row_mask[:, None] & k_mask[None, :] & (blk_idx[None, :] < N_BLK),
                other=0.0,
            ).to(tl.float32)
            s_acc += tl.sum(d_val * dot8, axis=1)

        s_acc = 8.0 * s_acc

        err_acc = tl.zeros((BLOCK_V,), dtype=tl.float32)
        grp_offs = tl.arange(0, BLOCK_G)
        x_grp_base = b_i64 * N_GRP
        for g_start in range(0, N_GRP, BLOCK_G):
            g_idx = g_start + grp_offs
            g_mask = g_idx < N_GRP
            rho = tl.load(
                rho_lo_ptr + rows_i64[:, None] * N_GRP + g_idx[None, :],
                mask=row_mask[:, None] & g_mask[None, :],
                other=0.0,
            ).to(tl.float32)
            xn = tl.load(
                x_grp_norm_ptr + x_grp_base + g_idx.to(tl.int64),
                mask=g_mask,
                other=0.0,
            ).to(tl.float32)
            err_acc += tl.sum(rho * xn[None, :], axis=1)

        margin = (safety_eps + 1e-5 * (tl.abs(s_acc) + err_acc)).to(tl.float32)
        ub = (s_acc + err_acc + margin).to(tl.float32)
        out_offs = b_i64 * V + rows_i64
        tl.store(s_hi_out_ptr + out_offs, s_acc, mask=row_mask)
        tl.store(ub_out_ptr + out_offs, ub, mask=row_mask)

    @triton.jit
    def _bitplane_stage1_batched_tensorcore_5bit_kernel(
        q_hi_ptr,
        q_hi_b4_ptr,
        d_ptr,
        rho_lo_ptr,
        x_ptr,
        x_grp_norm_ptr,
        x_hat_norm_ptr,
        dx_norm_ptr,
        s_hi_out_ptr,
        err_out_ptr,
        B,
        V,
        safety_eps,
        D: tl.constexpr,
        D_HALF: tl.constexpr,
        N_BLK: tl.constexpr,
        N_GRP: tl.constexpr,
        BLOCK_B: tl.constexpr,
        BLOCK_V: tl.constexpr,
        BLOCK_K: tl.constexpr,
        FUSED_UB: tl.constexpr = False,
    ):
        """
        Batched Tensor-Core 5-bit Stage-1 screening kernel for ``B >= 16``.

        Unpacks ``q_hi_packed`` and ``q_hi_b4`` tiles into ``bfloat16`` pre-multiplied by
        ``8.0 * d`` in registers, accumulates ``tl.dot(x_tile, w_hi_tile^T, acc)`` on Tensor
        Cores in ``float32``, and adds certified Cauchy-Schwarz BF16 rounding slack to ``err``.

        STRICT MEMORY CONTRACT: Reads ONLY ``q_hi_packed``, ``q_hi_b4``, ``d``, and ``rho_lo``
        (NEVER ``q_lo``).
        """
        pid_v = tl.program_id(0)
        pid_b = tl.program_id(1)

        v_offs = pid_v * BLOCK_V + tl.arange(0, BLOCK_V)
        b_offs = pid_b * BLOCK_B + tl.arange(0, BLOCK_B)
        v_mask = v_offs < V
        b_mask = b_offs < B
        v_offs_i64 = v_offs.to(tl.int64)
        b_offs_i64 = b_offs.to(tl.int64)

        acc = tl.zeros((BLOCK_B, BLOCK_V), dtype=tl.float32)
        w_sq_acc = tl.zeros((BLOCK_V,), dtype=tl.float32)
        dw_sq_acc = tl.zeros((BLOCK_V,), dtype=tl.float32)

        for k_start in range(0, D, BLOCK_K):
            k_offs = k_start + tl.arange(0, BLOCK_K)
            k_mask = k_offs < D
            byte_offs = k_offs >> 1
            nibble_shift = (k_offs & 1) * 4
            blk_offs = k_offs >> 5
            bit_offs = k_offs & 31

            packed = tl.load(
                q_hi_ptr + v_offs_i64[:, None] * D_HALF + byte_offs[None, :],
                mask=v_mask[:, None] & k_mask[None, :],
                other=0,
            ).to(tl.int32)
            u4 = (packed >> nibble_shift[None, :]) & 0x0F
            b4_word = tl.load(
                q_hi_b4_ptr + v_offs_i64[:, None] * N_BLK + blk_offs[None, :],
                mask=v_mask[:, None] & k_mask[None, :] & (blk_offs[None, :] < N_BLK),
                other=0,
            ).to(tl.int32)
            b4 = (b4_word >> bit_offs[None, :]) & 1
            q_hi = ((u4 | (b4 << 4)) - 16).to(tl.float32)

            d_val = tl.load(
                d_ptr + v_offs_i64[:, None] * N_BLK + blk_offs[None, :],
                mask=v_mask[:, None] & k_mask[None, :] & (blk_offs[None, :] < N_BLK),
                other=0.0,
            ).to(tl.float32)
            w_hi_f32 = 8.0 * d_val * q_hi
            w_hi_bf16 = w_hi_f32.to(tl.bfloat16)

            dw = w_hi_f32 - w_hi_bf16.to(tl.float32)
            w_sq_acc += tl.sum(w_hi_f32 * w_hi_f32, axis=1)
            dw_sq_acc += tl.sum(dw * dw, axis=1)

            x_f32 = tl.load(
                x_ptr + b_offs_i64[:, None] * D + k_offs[None, :],
                mask=b_mask[:, None] & k_mask[None, :],
                other=0.0,
            ).to(tl.float32)
            x_bf16 = x_f32.to(tl.bfloat16)

            acc = tl.dot(x_bf16, tl.trans(w_hi_bf16), acc)

        out_offs = b_offs_i64[:, None] * V + v_offs_i64[None, :]
        out_mask = b_mask[:, None] & v_mask[None, :]
        tl.store(s_hi_out_ptr + out_offs, acc, mask=out_mask)

        err_acc = tl.zeros((BLOCK_B, BLOCK_V), dtype=tl.float32)
        for g in range(N_GRP):
            x_g = tl.load(
                x_grp_norm_ptr + b_offs_i64 * N_GRP + g,
                mask=b_mask,
                other=0.0,
            ).to(tl.float32)
            rho_g = tl.load(
                rho_lo_ptr + v_offs_i64 * N_GRP + g,
                mask=v_mask,
                other=0.0,
            ).to(tl.float32)
            err_acc += x_g[:, None] * rho_g[None, :]

        w_norm = tl.sqrt(w_sq_acc)
        dw_norm = tl.sqrt(dw_sq_acc)
        x_hat_n = tl.load(x_hat_norm_ptr + b_offs_i64, mask=b_mask, other=0.0).to(tl.float32)
        dx_n = tl.load(dx_norm_ptr + b_offs_i64, mask=b_mask, other=0.0).to(tl.float32)
        err_acc += 1.0001 * (dx_n[:, None] * w_norm[None, :] + x_hat_n[:, None] * dw_norm[None, :])

        if FUSED_UB:
            margin = (safety_eps + 1e-5 * (tl.abs(acc) + err_acc)).to(tl.float32)
            out_second = (acc + err_acc + margin).to(tl.float32)
        else:
            out_second = err_acc
        tl.store(err_out_ptr + out_offs, out_second, mask=out_mask)

    @triton.jit
    def _bitplane_stage2_sparse_5bit_triton_kernel(
        q_hi_ptr,
        q_hi_b4_ptr,
        q_lo_ptr,
        d_ptr,
        x_ptr,
        rows_ptr,
        out_ptr,
        D: tl.constexpr,
        D_HALF: tl.constexpr,
        N_BLK: tl.constexpr,
        BLOCK_K: tl.constexpr,
    ):
        """
        Fused Stage-2 sparse-row exact ``Q8_0`` dot-product kernel for ``hi_bits == 5``.

        Reads ``q_hi_packed``, ``q_hi_b4``, ``q_lo``, and ``d`` directly for the ``M`` surviving
        row indices without allocating intermediate PyTorch gather copies.
        """
        pid = tl.program_id(0)
        pid_i64 = pid.to(tl.int64)
        row = tl.load(rows_ptr + pid_i64).to(tl.int64)

        acc = 0.0
        for k_start in range(0, D, BLOCK_K):
            k_offs = k_start + tl.arange(0, BLOCK_K)
            k_mask = k_offs < D
            byte_offs = k_offs >> 1
            nibble_shift = (k_offs & 1) * 4
            blk_offs = k_offs >> 5
            bit_offs = k_offs & 31

            packed = tl.load(
                q_hi_ptr + row * D_HALF + byte_offs,
                mask=k_mask,
                other=0,
            ).to(tl.int32)
            u4 = (packed >> nibble_shift) & 0x0F
            b4_word = tl.load(
                q_hi_b4_ptr + row * N_BLK + blk_offs,
                mask=k_mask & (blk_offs < N_BLK),
                other=0,
            ).to(tl.int32)
            b4 = (b4_word >> bit_offs) & 1
            q_hi = (u4 | (b4 << 4)) - 16
            q_lo = tl.load(
                q_lo_ptr + row * D + k_offs,
                mask=k_mask,
                other=0,
            ).to(tl.int32)
            q_full = (8 * q_hi + q_lo).to(tl.float32)

            x_val = tl.load(x_ptr + k_offs, mask=k_mask, other=0.0).to(tl.float32)
            d_val = tl.load(
                d_ptr + row * N_BLK + blk_offs,
                mask=k_mask & (blk_offs < N_BLK),
                other=0.0,
            ).to(tl.float32)
            acc += tl.sum(d_val * (q_full * x_val), axis=0)

        tl.store(out_ptr + pid_i64, acc)

    @triton.jit
    def _bitplane_stage2_batched_sparse_5bit_triton_kernel(
        q_hi_ptr,
        q_hi_b4_ptr,
        q_lo_ptr,
        d_ptr,
        x_ptr,
        batch_idx_ptr,
        rows_ptr,
        out_ptr,
        D: tl.constexpr,
        D_HALF: tl.constexpr,
        N_BLK: tl.constexpr,
        BLOCK_K: tl.constexpr,
    ):
        """
        Batched fused Stage-2 sparse-pair exact ``Q8_0`` dot-product kernel (``hi_bits == 5``).

        Evaluates all ``M`` flat ``(batch_idx[m], rows[m])`` pairs across the entire batch in
        ONE single kernel launch of grid ``(M,)``.
        """
        pid = tl.program_id(0)
        pid_i64 = pid.to(tl.int64)
        b = tl.load(batch_idx_ptr + pid_i64).to(tl.int64)
        row = tl.load(rows_ptr + pid_i64).to(tl.int64)

        acc = 0.0
        for k_start in range(0, D, BLOCK_K):
            k_offs = k_start + tl.arange(0, BLOCK_K)
            k_mask = k_offs < D
            byte_offs = k_offs >> 1
            nibble_shift = (k_offs & 1) * 4
            blk_offs = k_offs >> 5
            bit_offs = k_offs & 31

            packed = tl.load(
                q_hi_ptr + row * D_HALF + byte_offs,
                mask=k_mask,
                other=0,
            ).to(tl.int32)
            u4 = (packed >> nibble_shift) & 0x0F
            b4_word = tl.load(
                q_hi_b4_ptr + row * N_BLK + blk_offs,
                mask=k_mask & (blk_offs < N_BLK),
                other=0,
            ).to(tl.int32)
            b4 = (b4_word >> bit_offs) & 1
            q_hi = (u4 | (b4 << 4)) - 16
            q_lo = tl.load(
                q_lo_ptr + row * D + k_offs,
                mask=k_mask,
                other=0,
            ).to(tl.int32)
            q_full = (8 * q_hi + q_lo).to(tl.float32)

            x_val = tl.load(
                x_ptr + b * D + k_offs,
                mask=k_mask,
                other=0.0,
            ).to(tl.float32)
            d_val = tl.load(
                d_ptr + row * N_BLK + blk_offs,
                mask=k_mask & (blk_offs < N_BLK),
                other=0.0,
            ).to(tl.float32)
            acc += tl.sum(d_val * (q_full * x_val), axis=0)

        tl.store(out_ptr + pid_i64, acc)

    @triton.jit
    def _bitplane_stage1_triton_kernel(
        q_hi_ptr,
        d_ptr,
        rho_lo_ptr,
        x_even_ptr,
        x_odd_ptr,
        x_grp_norm_ptr,
        s_hi_out_ptr,
        err_out_ptr,
        V,
        D_HALF: tl.constexpr,
        N_BLK: tl.constexpr,
        N_GRP: tl.constexpr,
        BLOCK_D_HALF: tl.constexpr,
    ):
        """
        Legacy 1-row-per-CTA Stage-1 Bit-Plane upper-nibble screening kernel (kept for
        backwards compatibility; ``stage1_screen`` uses ``_bitplane_stage1_coalesced_u32_kernel``).
        Reads ONLY ``q_hi_packed``, ``d``, and ``rho_lo`` (never touches ``q_lo``).
        """
        row = tl.program_id(0)
        if row >= V:
            return
        row_i64 = row.to(tl.int64)

        s_acc = 0.0
        for blk_start in range(0, D_HALF, BLOCK_D_HALF):
            offs = blk_start + tl.arange(0, BLOCK_D_HALF)
            mask = offs < D_HALF
            packed = tl.load(q_hi_ptr + row_i64 * D_HALF + offs, mask=mask, other=0).to(tl.int32)
            q_even = (packed & 0x0F).to(tl.float32) - 8.0
            q_odd = ((packed >> 4) & 0x0F).to(tl.float32) - 8.0

            xe = tl.load(x_even_ptr + offs, mask=mask, other=0.0).to(tl.float32)
            xo = tl.load(x_odd_ptr + offs, mask=mask, other=0.0).to(tl.float32)

            blk_idx = offs // 16
            d_val = tl.load(
                d_ptr + row_i64 * N_BLK + blk_idx, mask=mask & (blk_idx < N_BLK), other=0.0
            ).to(tl.float32)
            s_acc += tl.sum(16.0 * d_val * (q_even * xe + q_odd * xo), axis=0)

        err_acc = 0.0
        grp_offs = tl.arange(0, 64)
        for g_start in range(0, N_GRP, 64):
            g_idx = g_start + grp_offs
            g_mask = g_idx < N_GRP
            rho = tl.load(rho_lo_ptr + row_i64 * N_GRP + g_idx, mask=g_mask, other=0.0).to(tl.float32)
            xn = tl.load(x_grp_norm_ptr + g_idx, mask=g_mask, other=0.0).to(tl.float32)
            err_acc += tl.sum(rho * xn, axis=0)

        tl.store(s_hi_out_ptr + row, s_acc)
        tl.store(err_out_ptr + row, err_acc)


@dataclass
class BitPlaneStats:
    """Telemetry receipt for ``BitPlaneQ8LMHead.argmax_exact`` and ``top_k_exact``."""

    vocab_size: int
    hidden_size: int
    batch_size: int
    survivors: int
    total_survivors: int
    survivors_per_token: List[int]
    prune_rate: float
    stage1_ms: float
    stage2_ms: float
    total_ms: float
    dram_reduction_ratio: float
    q_hi_bytes: int
    full_q8_weight_bytes: int
    full_q8_total_bytes: int
    stage1_bytes_per_token: int
    stage2_bytes_avg_per_token: float
    bound_mode: str = "v2"
    used_triton: bool = False
    softcap: Optional[float] = None
    extra: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    def __getitem__(self, key: str) -> Any:
        if hasattr(self, key):
            return getattr(self, key)
        if key in self.extra:
            return self.extra[key]
        raise KeyError(key)

    def get(self, key: str, default: Any = None) -> Any:
        if hasattr(self, key):
            return getattr(self, key)
        return self.extra.get(key, default)

    def __contains__(self, key: object) -> bool:
        return isinstance(key, str) and (hasattr(self, key) or key in self.extra)

    def keys(self) -> Iterator[str]:
        return iter(self.to_dict().keys())


class BitPlaneQ8LMHead(nn.Module):
    """
    Exact 2-Stage Bit-Plane ``Q8_0`` Language Model Head (Gemma 4 ``262,144``-Token Vocab).

    Packs a linear head ``[V, D]`` into lossless ``Q8_0`` blocks split into:
      - ``q_hi_packed``: ``uint8[V, D // 2]`` (4-bit signed upper nibbles, 2 per byte)
      - ``q_lo``: ``int8[V, D]`` (exact lower residual ``q - 16 * q_hi``, NEVER read in Stage 1)
      - ``d``: ``float16[V, D // 32]`` (per-block Q8_0 scales)
      - ``rho_lo``: ``float16[V, n_groups]`` (directed-round-up V2 grouped Cauchy-Schwarz bounds)
      - ``rho_l1``: ``float32[V]`` (upper-rounded V1 per-row L1 residual norm ``||w_lo[r]||_1``)
      - ``d2_row``: ``float32[V]`` (``sum_b d[r, b]^2`` for Patch 0061 ``724.08`` FP16 activation bound)
    """

    def __init__(
        self,
        q_hi_packed: torch.Tensor,
        q_lo: torch.Tensor,
        d: torch.Tensor,
        rho_lo: torch.Tensor,
        rho_l1: torch.Tensor,
        d2_row: torch.Tensor,
        *,
        group_size: int = 256,
        softcap: Optional[float] = GEMMA4_DEFAULT_SOFTCAP,
        seed_k: int = 64,
        safety_eps: float = 1e-5,
        bound_mode: Literal["v2", "v1"] = "v2",
        fp16_activations: bool = False,
        stage1_chunk_rows: int = 4096,
        hi_bits: Literal[4, 5] = 4,
        q_hi_b4: Optional[torch.Tensor] = None,
    ) -> None:
        super().__init__()
        if q_hi_packed.dtype != torch.uint8:
            raise ValueError(f"q_hi_packed must be uint8, got {q_hi_packed.dtype}")
        if q_lo.dtype != torch.int8:
            raise ValueError(f"q_lo must be int8, got {q_lo.dtype}")
        if d.dtype != torch.float16:
            raise ValueError(f"d must be float16, got {d.dtype}")
        if rho_lo.dtype != torch.float16:
            raise ValueError(f"rho_lo must be float16, got {rho_lo.dtype}")
        if hi_bits not in (4, 5):
            raise ValueError(f"hi_bits must be 4 or 5, got {hi_bits!r}")

        V, D = q_lo.shape
        if q_hi_packed.shape != (V, D // 2):
            raise ValueError(
                f"q_hi_packed shape {tuple(q_hi_packed.shape)} != expected {(V, D // 2)}"
            )
        if D % Q8_BLOCK_SIZE != 0:
            raise ValueError(f"Hidden size D={D} must be divisible by {Q8_BLOCK_SIZE}")
        if d.shape != (V, D // Q8_BLOCK_SIZE):
            raise ValueError(f"d shape {tuple(d.shape)} != expected {(V, D // Q8_BLOCK_SIZE)}")
        if group_size <= 0 or group_size % Q8_BLOCK_SIZE != 0:
            raise ValueError(f"group_size={group_size} must be a positive multiple of {Q8_BLOCK_SIZE}")
        if bound_mode not in ("v2", "v1"):
            raise ValueError(f"bound_mode must be 'v2' or 'v1', got {bound_mode!r}")

        if hi_bits == 5:
            if q_hi_b4 is None:
                raise ValueError("q_hi_b4 must be provided when hi_bits == 5")
            if q_hi_b4.dtype != torch.int32:
                raise ValueError(f"q_hi_b4 must be int32, got {q_hi_b4.dtype}")
            if q_hi_b4.shape != (V, D // Q8_BLOCK_SIZE):
                raise ValueError(
                    f"q_hi_b4 shape {tuple(q_hi_b4.shape)} != expected {(V, D // Q8_BLOCK_SIZE)}"
                )
        elif q_hi_b4 is not None:
            raise ValueError("q_hi_b4 must be None when hi_bits == 4")

        self.vocab_size: int = int(V)
        self.hidden_size: int = int(D)
        self.n_blocks: int = int(D // Q8_BLOCK_SIZE)
        self.group_size: int = int(group_size)
        self.n_groups: int = int(rho_lo.shape[1])
        self.softcap: Optional[float] = None if softcap is None else float(softcap)
        self.seed_k: int = max(1, int(seed_k))
        self.safety_eps: float = max(0.0, float(safety_eps))
        self.bound_mode: Literal["v2", "v1"] = bound_mode
        self.fp16_activations: bool = bool(fp16_activations)
        self.stage1_chunk_rows: int = max(1, int(stage1_chunk_rows))
        self.hi_bits: Literal[4, 5] = hi_bits

        # Register tensors as buffers so .to(device) moves them together cleanly.
        self.register_buffer("q_hi_packed", q_hi_packed.contiguous())
        self.register_buffer("q_hi_b4", q_hi_b4.contiguous() if q_hi_b4 is not None else None)
        self.register_buffer("q_lo", q_lo.contiguous())
        self.register_buffer("d", d.contiguous())
        self.register_buffer("rho_lo", rho_lo.contiguous())
        self.register_buffer("rho_l1", rho_l1.contiguous())
        self.register_buffer("d2_row", d2_row.contiguous())

    @classmethod
    def from_q8_0(
        cls,
        q: torch.Tensor,
        d: torch.Tensor,
        *,
        group_size: int = 256,
        softcap: Optional[float] = GEMMA4_DEFAULT_SOFTCAP,
        seed_k: int = 64,
        safety_eps: float = 1e-5,
        bound_mode: Literal["v2", "v1"] = "v2",
        fp16_activations: bool = False,
        stage1_chunk_rows: int = 4096,
        hi_bits: Literal[4, 5] = 4,
    ) -> "BitPlaneQ8LMHead":
        """Constructs a ``BitPlaneQ8LMHead`` directly from lossless ``Q8_0`` ``(q, d)`` tensors."""
        if q.dim() != 2 or q.dtype != torch.int8:
            raise ValueError(f"q must be 2D int8 [V, D], got {q.dtype} {tuple(q.shape)}")
        V, D = q.shape
        if D % Q8_BLOCK_SIZE != 0:
            raise ValueError(f"Hidden dim D={D} must be a multiple of {Q8_BLOCK_SIZE}")
        if group_size <= 0 or group_size % Q8_BLOCK_SIZE != 0:
            raise ValueError(f"group_size={group_size} must be a positive multiple of {Q8_BLOCK_SIZE}")
        if hi_bits not in (4, 5):
            raise ValueError(f"hi_bits must be 4 or 5, got {hi_bits!r}")

        d_fp16 = d.detach().to(dtype=torch.float16).contiguous()
        q_hi_b4: Optional[torch.Tensor] = None
        if hi_bits == 4:
            q_hi, q_lo = decompose_q8_nibbles(q)
            q_hi_packed = pack_q_hi_nibbles(q_hi)
        else:
            q_hi, q_lo = decompose_q8_5bit(q)
            q_hi_packed, q_hi_b4 = pack_q_hi_5bit(q_hi)

        # Compute exact residual w_lo = d * q_lo in float64 per chunk to keep peak RAM bounded.
        n_groups = (D + group_size - 1) // group_size
        rho_lo = torch.empty((V, n_groups), dtype=torch.float16, device=q.device)
        rho_l1 = torch.empty((V,), dtype=torch.float32, device=q.device)
        d2_row = torch.empty((V,), dtype=torch.float32, device=q.device)

        chunk = max(1, min(V, int(stage1_chunk_rows)))
        for r0 in range(0, V, chunk):
            r1 = min(V, r0 + chunk)
            d_c = d_fp16[r0:r1].to(torch.float64)  # [C, n_blk]
            q_lo_c = q_lo[r0:r1].to(torch.float64).reshape(r1 - r0, D // Q8_BLOCK_SIZE, Q8_BLOCK_SIZE)
            w_lo_c = (q_lo_c * d_c.unsqueeze(-1)).reshape(r1 - r0, D)

            # V1 per-row L1 residual bound (upper-rounded to float32)
            l1_f64 = w_lo_c.abs().sum(dim=-1)
            l1_f32 = l1_f64.to(torch.float32)
            under_l1 = (l1_f32.to(torch.float64) < l1_f64) & torch.isfinite(l1_f32)
            if torch.any(under_l1):
                l1_f32 = torch.where(
                    under_l1,
                    torch.nextafter(l1_f32, torch.full_like(l1_f32, float("inf"))),
                    l1_f32,
                )
            rho_l1[r0:r1] = l1_f32

            # Patch 0061 per-row sum of squared block scales d2_row = sum_b d_b^2
            d2_f64 = (d_c * d_c).sum(dim=-1)
            d2_f32 = d2_f64.to(torch.float32)
            under_d2 = (d2_f32.to(torch.float64) < d2_f64) & torch.isfinite(d2_f32)
            if torch.any(under_d2):
                d2_f32 = torch.where(
                    under_d2,
                    torch.nextafter(d2_f32, torch.full_like(d2_f32, float("inf"))),
                    d2_f32,
                )
            d2_row[r0:r1] = d2_f32

            # V2 per-group Cauchy-Schwarz residual L2 norm (directed round-up to float16)
            for g in range(n_groups):
                c0 = g * group_size
                c1 = min(D, c0 + group_size)
                seg = w_lo_c[:, c0:c1]
                l2_g = torch.sqrt((seg * seg).sum(dim=-1))
                rho_lo[r0:r1, g] = fp32_to_fp16_round_up(l2_g)

        return cls(
            q_hi_packed=q_hi_packed,
            q_lo=q_lo,
            d=d_fp16,
            rho_lo=rho_lo,
            rho_l1=rho_l1,
            d2_row=d2_row,
            group_size=group_size,
            softcap=softcap,
            seed_k=seed_k,
            safety_eps=safety_eps,
            bound_mode=bound_mode,
            fp16_activations=fp16_activations,
            stage1_chunk_rows=stage1_chunk_rows,
            hi_bits=hi_bits,
            q_hi_b4=q_hi_b4,
        )

    @classmethod
    def from_weight(
        cls,
        weight: torch.Tensor,
        *,
        group_size: int = 256,
        softcap: Optional[float] = GEMMA4_DEFAULT_SOFTCAP,
        seed_k: int = 64,
        safety_eps: float = 1e-5,
        bound_mode: Literal["v2", "v1"] = "v2",
        fp16_activations: bool = False,
        stage1_chunk_rows: int = 4096,
        hi_bits: Literal[4, 5] = 4,
    ) -> "BitPlaneQ8LMHead":
        """Quantizes a 2D weight tensor ``[V, D]`` and packs it into a lossless ``BitPlaneQ8LMHead``."""
        q, d = quantize_q8_0(weight.detach())
        return cls.from_q8_0(
            q=q,
            d=d,
            group_size=group_size,
            softcap=softcap,
            seed_k=seed_k,
            safety_eps=safety_eps,
            bound_mode=bound_mode,
            fp16_activations=fp16_activations,
            stage1_chunk_rows=stage1_chunk_rows,
            hi_bits=hi_bits,
        )

    @classmethod
    def from_linear(
        cls,
        linear: nn.Linear,
        *,
        group_size: int = 256,
        softcap: Optional[float] = GEMMA4_DEFAULT_SOFTCAP,
        seed_k: int = 64,
        safety_eps: float = 1e-5,
        bound_mode: Literal["v2", "v1"] = "v2",
        fp16_activations: bool = False,
        stage1_chunk_rows: int = 4096,
        hi_bits: Literal[4, 5] = 4,
    ) -> "BitPlaneQ8LMHead":
        """
        Packs an ``nn.Linear(D, V, bias=False)`` into a lossless ``BitPlaneQ8LMHead``.

        Supports Gemma 4's ``[262144, 5376]`` LM head (``final_logit_softcapping = 30.0``)
        as well as arbitrary ``[V, D]`` linear heads with ``D % 32 == 0``.
        """
        if not isinstance(linear, nn.Linear):
            raise TypeError(f"Expected nn.Linear, got {type(linear).__name__}")
        if linear.bias is not None:
            raise ValueError("BitPlaneQ8LMHead requires bias=False nn.Linear")
        return cls.from_weight(
            linear.weight.detach(),
            group_size=group_size,
            softcap=softcap,
            seed_k=seed_k,
            safety_eps=safety_eps,
            bound_mode=bound_mode,
            fp16_activations=fp16_activations,
            stage1_chunk_rows=stage1_chunk_rows,
            hi_bits=hi_bits,
        )

    @property
    def q_hi_nbytes(self) -> int:
        """Byte size of packed upper bit-plane(s) (``q_hi_packed`` plus ``q_hi_b4`` when ``hi_bits == 5``)."""
        total = int(self.q_hi_packed.numel() * self.q_hi_packed.element_size())
        if self.q_hi_b4 is not None:
            total += int(self.q_hi_b4.numel() * self.q_hi_b4.element_size())
        return total

    @property
    def full_q8_weight_nbytes(self) -> int:
        """Byte size of full ``Q8_0`` int8 weight payload (``V * D`` bytes)."""
        return int(self.vocab_size * self.hidden_size)

    @property
    def full_q8_total_nbytes(self) -> int:
        """Byte size of full ``Q8_0`` blocks including fp16 scales (``V * (D + 2 * D/32)`` bytes)."""
        return int(self.vocab_size * (self.hidden_size + 2 * self.n_blocks))

    @property
    def stage1_nbytes(self) -> int:
        """Bytes read per token during Stage 1 (``q_hi_packed [+ q_hi_b4] + d + bound_meta``; zero ``q_lo``)."""
        q_hi_b = self.q_hi_nbytes
        d_b = int(self.d.numel() * self.d.element_size())
        if self.bound_mode == "v2":
            bound_b = int(self.rho_lo.numel() * self.rho_lo.element_size())
        else:
            bound_b = int(self.rho_l1.numel() * self.rho_l1.element_size())
        act_b = int(self.d2_row.numel() * self.d2_row.element_size()) if self.fp16_activations else 0
        return q_hi_b + d_b + bound_b + act_b

    def _unpack_q_hi(self, rows: Optional[torch.Tensor] = None) -> torch.Tensor:
        """Unpacks signed ``int8`` ``q_hi`` for all rows or a selected ``rows`` slice."""
        if self.hi_bits == 4:
            return unpack_q_hi_interleaved(self.q_hi_packed if rows is None else self.q_hi_packed[rows])
        assert self.q_hi_b4 is not None
        if rows is None:
            return unpack_q_hi_5bit(self.q_hi_packed, self.q_hi_b4)
        return unpack_q_hi_5bit(self.q_hi_packed[rows], self.q_hi_b4[rows])

    def dequantize_q8(self, rows: Optional[torch.Tensor] = None) -> torch.Tensor:
        """
        Reconstructs exact ``Q8_0`` float32 weights ``w_q8 = d * (step * q_hi + q_lo)``,
        where ``step = 16`` for ``hi_bits == 4`` and ``step = 8`` for ``hi_bits == 5``.
        When ``rows`` is provided, only those row indices are reconstructed.
        """
        hi_step = 16 if self.hi_bits == 4 else 8
        q_hi_i16 = self._unpack_q_hi(rows).to(torch.int16)
        if rows is None:
            q_full = (hi_step * q_hi_i16 + self.q_lo.to(torch.int16)).to(torch.float32)
            d_f32 = self.d.to(torch.float32)
            V = self.vocab_size
        else:
            q_full = (hi_step * q_hi_i16 + self.q_lo[rows].to(torch.int16)).to(torch.float32)
            d_f32 = self.d[rows].to(torch.float32)
            V = int(rows.numel())
        return (q_full.reshape(V, self.n_blocks, Q8_BLOCK_SIZE) * d_f32.unsqueeze(-1)).reshape(
            V, self.hidden_size
        )

    def forward_dense_q8(
        self,
        x: torch.Tensor,
        *,
        apply_softcap: bool = True,
    ) -> torch.Tensor:
        """
        Reference dense full ``Q8_0`` matmul across all ``V`` rows (used for exactness audits).
        Evaluates per-block ``sum_b d[r, b] * dot(x_b, q[r, b])`` identically to Stage 2.
        """
        orig_shape = x.shape[:-1]
        x_2d = x.reshape(-1, self.hidden_size).to(device=self.d.device, dtype=torch.float32)
        B = x_2d.shape[0]
        x_blk = x_2d.reshape(B, self.n_blocks, Q8_BLOCK_SIZE)  # [B, n_blk, 32]
        out = torch.empty((B, self.vocab_size), dtype=torch.float32, device=self.d.device)

        chunk = self.stage1_chunk_rows
        for r0 in range(0, self.vocab_size, chunk):
            r1 = min(self.vocab_size, r0 + chunk)
            rows = torch.arange(r0, r1, device=self.d.device, dtype=torch.long)
            out[:, r0:r1] = self._stage2_exact_rows_batch(x_blk, rows)

        if apply_softcap:
            out = apply_logit_softcap(out, self.softcap)
        return out.reshape(*orig_shape, self.vocab_size)

    def compute_fp16_activation_slack(self, x: torch.Tensor) -> torch.Tensor:
        """
        Computes Patch 0061's certified FP16 activation quantization slack per row:
          ``err_fp16[..., r] = 724.08 * sqrt(d2_row[r]) * ||x - fp16(x)||_2``

        Supports both 1D ``[D]`` (returns ``[V]``) and 2D ``[B, D]`` (returns ``[B, V]``)
        with zero ``.item()`` calls and zero GPU->CPU synchronizations.
        """
        x_f32 = x.to(device=self.d2_row.device, dtype=torch.float32)
        x_hat = x_f32.to(torch.float16).to(torch.float32)
        dx_norm = torch.linalg.vector_norm(x_f32 - x_hat, ord=2, dim=-1)
        d_sqrt = torch.sqrt(self.d2_row.to(torch.float32))
        if x_f32.dim() == 1:
            return (PATCH0061_FP16_SLACK_CONST * dx_norm) * d_sqrt
        return (PATCH0061_FP16_SLACK_CONST * dx_norm).unsqueeze(-1) * d_sqrt.unsqueeze(0)

    def _launch_stage1_coalesced_u32_1d(
        self,
        x_eval_1d: torch.Tensor,
        x_grp_norms_1d: torch.Tensor,
        s_hi_out_1d: torch.Tensor,
        err_out_1d: torch.Tensor,
    ) -> None:  # pragma: no cover - requires CUDA + Triton
        """Launches the coalesced ``BLOCK_V x BLOCK_K_U32`` Triton Stage-1 GEMV kernel (4-bit or 5-bit)."""
        q_hi_u32 = self.q_hi_packed.view(torch.int32)
        d_u32 = self.hidden_size // 8
        block_v = 16
        block_k_u32 = 64
        block_g = 32
        grid = (triton.cdiv(self.vocab_size, block_v),)
        if self.hi_bits == 5:
            assert self.q_hi_b4 is not None
            _bitplane_stage1_coalesced_u32_5bit_kernel[grid](
                q_hi_u32,
                self.q_hi_b4,
                self.d,
                self.rho_lo,
                x_eval_1d,
                x_grp_norms_1d,
                s_hi_out_1d,
                err_out_1d,
                self.vocab_size,
                D_U32=d_u32,
                N_BLK=self.n_blocks,
                N_GRP=self.n_groups,
                BLOCK_V=block_v,
                BLOCK_K_U32=block_k_u32,
                BLOCK_G=block_g,
                num_warps=4,
            )
            return
        _bitplane_stage1_coalesced_u32_kernel[grid](
            q_hi_u32,
            self.d,
            self.rho_lo,
            x_eval_1d,
            x_grp_norms_1d,
            s_hi_out_1d,
            err_out_1d,
            self.vocab_size,
            D_U32=d_u32,
            N_BLK=self.n_blocks,
            N_GRP=self.n_groups,
            BLOCK_V=block_v,
            BLOCK_K_U32=block_k_u32,
            BLOCK_G=block_g,
            num_warps=4,
        )

    def _launch_stage1_coalesced_u32_fused_ub_batch(
        self,
        x_eval_2d: torch.Tensor,
        x_grp_norms_2d: torch.Tensor,
        s_hi_out_2d: torch.Tensor,
        ub_out_2d: torch.Tensor,
    ) -> None:  # pragma: no cover - requires CUDA + Triton
        """Launches the fused Stage-1 + Upper-Bound coalesced u32 Triton kernel (4-bit or 5-bit)."""
        q_hi_u32 = self.q_hi_packed.view(torch.int32)
        d_u32 = self.hidden_size // 8
        block_v = 16
        block_k_u32 = 64
        block_g = 32
        B = int(x_eval_2d.shape[0])
        grid = (triton.cdiv(self.vocab_size, block_v), B)
        if self.hi_bits == 5:
            assert self.q_hi_b4 is not None
            _bitplane_stage1_coalesced_u32_5bit_fused_ub_kernel[grid](
                q_hi_u32,
                self.q_hi_b4,
                self.d,
                self.rho_lo,
                x_eval_2d,
                x_grp_norms_2d,
                s_hi_out_2d,
                ub_out_2d,
                self.vocab_size,
                float(self.safety_eps),
                D_U32=d_u32,
                N_BLK=self.n_blocks,
                N_GRP=self.n_groups,
                BLOCK_V=block_v,
                BLOCK_K_U32=block_k_u32,
                BLOCK_G=block_g,
                num_warps=4,
            )
            return
        _bitplane_stage1_coalesced_u32_fused_ub_kernel[grid](
            q_hi_u32,
            self.d,
            self.rho_lo,
            x_eval_2d,
            x_grp_norms_2d,
            s_hi_out_2d,
            ub_out_2d,
            self.vocab_size,
            float(self.safety_eps),
            D_U32=d_u32,
            N_BLK=self.n_blocks,
            N_GRP=self.n_groups,
            BLOCK_V=block_v,
            BLOCK_K_U32=block_k_u32,
            BLOCK_G=block_g,
            num_warps=4,
        )

    def stage1_screen(
        self,
        x_1d: torch.Tensor,
        *,
        bound_mode: Optional[Literal["v2", "v1"]] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, bool]:
        """
        Stage 1 (Exact Upper-Plane Screen).

        STRICT MEMORY CONTRACT: Reads ONLY ``self.q_hi_packed`` (plus ``self.q_hi_b4`` when
        ``hi_bits == 5``), ``self.d``, and residual bound tensors (``self.rho_lo`` or ``self.rho_l1``;
        plus ``self.d2_row`` when ``fp16_activations`` is enabled). NEVER reads ``self.q_lo``.

        Returns:
            ``(s_hi, err, used_triton)`` where ``s_hi`` and ``err`` are float32 tensors of shape ``[V]``
            satisfying ``|s_exact[r] - s_hi[r]| <= err[r]`` (up to ``safety_eps``).
        """
        mode = self.bound_mode if bound_mode is None else bound_mode
        if mode not in ("v2", "v1"):
            raise ValueError(f"Unsupported bound_mode={mode!r}")

        x_f32 = x_1d.to(device=self.q_hi_packed.device, dtype=torch.float32).contiguous()
        x_eval = x_f32.to(torch.float16).to(torch.float32) if self.fp16_activations else x_f32

        # Fully vectorized per-group L2 norms (zero .item() calls, zero GPU->CPU syncs)
        x_grp_norms: Optional[torch.Tensor] = None
        if mode == "v2":
            x_grp_norms = _compute_group_l2_norms_conservative(
                x_f32, self.group_size, self.hidden_size
            )

        # High-bandwidth coalesced u32 Triton Stage-1 CUDA path (reads ONLY upper planes, d, rho_lo)
        if (
            HAS_TRITON
            and x_eval.is_cuda
            and self.q_hi_packed.is_cuda
            and mode == "v2"
            and not self.fp16_activations
            and x_grp_norms is not None
        ):  # pragma: no cover - requires CUDA + Triton
            s_hi_out = torch.empty((self.vocab_size,), dtype=torch.float32, device=x_eval.device)
            err_out = torch.empty((self.vocab_size,), dtype=torch.float32, device=x_eval.device)
            self._launch_stage1_coalesced_u32_1d(x_eval, x_grp_norms, s_hi_out, err_out)
            return s_hi_out, err_out, True

        # Vectorized PyTorch Stage-1 path (CPU / non-Triton / V1 / FP16-activation)
        s_hi_out = torch.empty((self.vocab_size,), dtype=torch.float32, device=x_eval.device)
        chunk = self.stage1_chunk_rows
        if self.hi_bits == 4:
            x_even_blk = (16.0 * x_eval[0::2]).reshape(self.n_blocks, Q8_BLOCK_SIZE // 2)  # [n_blk, 16]
            x_odd_blk = (16.0 * x_eval[1::2]).reshape(self.n_blocks, Q8_BLOCK_SIZE // 2)  # [n_blk, 16]
            x_blk_sum = x_even_blk.sum(dim=-1) + x_odd_blk.sum(dim=-1)  # [n_blk], includes factor 16

            for r0 in range(0, self.vocab_size, chunk):
                r1 = min(self.vocab_size, r0 + chunk)
                packed_c = self.q_hi_packed[r0:r1]  # [C, D // 2], uint8
                u4_even = (packed_c & 0x0F).to(torch.float32).reshape(r1 - r0, self.n_blocks, 16)
                u4_odd = ((packed_c >> 4) & 0x0F).to(torch.float32).reshape(r1 - r0, self.n_blocks, 16)
                # (u4 - 8) dot x = u4 dot x - 8 * sum(x)
                blk_dot = (
                    (u4_even * x_even_blk.unsqueeze(0)).sum(dim=-1)
                    + (u4_odd * x_odd_blk.unsqueeze(0)).sum(dim=-1)
                    - 8.0 * x_blk_sum.unsqueeze(0)
                )
                s_hi_out[r0:r1] = (blk_dot * self.d[r0:r1].to(torch.float32)).sum(dim=-1)
        else:
            assert self.q_hi_b4 is not None
            x_blk_8 = (8.0 * x_eval).reshape(self.n_blocks, Q8_BLOCK_SIZE)
            for r0 in range(0, self.vocab_size, chunk):
                r1 = min(self.vocab_size, r0 + chunk)
                q_hi_c = (
                    unpack_q_hi_5bit(self.q_hi_packed[r0:r1], self.q_hi_b4[r0:r1])
                    .to(torch.float32)
                    .reshape(r1 - r0, self.n_blocks, Q8_BLOCK_SIZE)
                )
                blk_dot = (q_hi_c * x_blk_8.unsqueeze(0)).sum(dim=-1)
                s_hi_out[r0:r1] = (blk_dot * self.d[r0:r1].to(torch.float32)).sum(dim=-1)

        if mode == "v2":
            assert x_grp_norms is not None
            err_out = torch.matmul(self.rho_lo.to(torch.float32), x_grp_norms)
        else:
            x_linf = x_f32.abs().amax()
            err_out = self.rho_l1.to(torch.float32) * x_linf

        if self.fp16_activations:
            err_out = err_out + self.compute_fp16_activation_slack(x_f32)

        return s_hi_out, err_out, False

    def _stage1_screen_batch_impl(
        self,
        x_2d: torch.Tensor,
        *,
        bound_mode: Optional[Literal["v2", "v1"]] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, bool, bool]:
        """
        Internal batched Stage-1 screen returning ``(s_hi_2d, err_2d, used_triton, use_tensorcore)``.

        STRICT MEMORY CONTRACT: Reads ONLY ``q_hi_packed`` (plus ``q_hi_b4`` when ``hi_bits == 5``),
        ``d``, and bound metadata (``rho_lo`` / ``rho_l1`` / ``d2_row``). NEVER touches ``q_lo``.
        """
        if x_2d.dim() != 2 or x_2d.shape[-1] != self.hidden_size:
            raise ValueError(
                f"Expected 2D tensor [B, {self.hidden_size}], got shape {tuple(x_2d.shape)}"
            )
        mode = self.bound_mode if bound_mode is None else bound_mode
        if mode not in ("v2", "v1"):
            raise ValueError(f"Unsupported bound_mode={mode!r}")

        B = int(x_2d.shape[0])
        x_f32 = x_2d.to(device=self.q_hi_packed.device, dtype=torch.float32).contiguous()
        if B == 0:
            empty = torch.empty((0, self.vocab_size), dtype=torch.float32, device=x_f32.device)
            return empty, empty.clone(), False, False

        x_eval = x_f32.to(torch.float16).to(torch.float32) if self.fp16_activations else x_f32

        x_grp_norms: Optional[torch.Tensor] = None
        if mode == "v2":
            x_grp_norms = _compute_group_l2_norms_conservative(
                x_f32, self.group_size, self.hidden_size
            )  # [B, n_groups]

        # CUDA + Triton fast paths (reads ONLY upper planes, d, rho_lo)
        if (
            HAS_TRITON
            and x_eval.is_cuda
            and self.q_hi_packed.is_cuda
            and mode == "v2"
            and not self.fp16_activations
            and x_grp_norms is not None
        ):  # pragma: no cover - requires CUDA + Triton
            s_hi_out = torch.empty((B, self.vocab_size), dtype=torch.float32, device=x_eval.device)
            err_out = torch.empty((B, self.vocab_size), dtype=torch.float32, device=x_eval.device)
            if B >= 16:
                x_hat_norm, dx_norm = _compute_bf16_norm_bounds(x_eval)
                block_b = 16
                block_v = 64
                block_k = 64
                grid = (triton.cdiv(self.vocab_size, block_v), triton.cdiv(B, block_b))
                if self.hi_bits == 5:
                    assert self.q_hi_b4 is not None
                    _bitplane_stage1_batched_tensorcore_5bit_kernel[grid](
                        self.q_hi_packed,
                        self.q_hi_b4,
                        self.d,
                        self.rho_lo,
                        x_eval,
                        x_grp_norms,
                        x_hat_norm,
                        dx_norm,
                        s_hi_out,
                        err_out,
                        B,
                        self.vocab_size,
                        0.0,
                        D=self.hidden_size,
                        D_HALF=self.hidden_size // 2,
                        N_BLK=self.n_blocks,
                        N_GRP=self.n_groups,
                        BLOCK_B=block_b,
                        BLOCK_V=block_v,
                        BLOCK_K=block_k,
                        FUSED_UB=False,
                        num_warps=4,
                        num_stages=2,
                    )
                else:
                    _bitplane_stage1_batched_tensorcore_kernel[grid](
                        self.q_hi_packed,
                        self.d,
                        self.rho_lo,
                        x_eval,
                        x_grp_norms,
                        x_hat_norm,
                        dx_norm,
                        s_hi_out,
                        err_out,
                        B,
                        self.vocab_size,
                        0.0,
                        D=self.hidden_size,
                        D_HALF=self.hidden_size // 2,
                        N_BLK=self.n_blocks,
                        N_GRP=self.n_groups,
                        BLOCK_B=block_b,
                        BLOCK_V=block_v,
                        BLOCK_K=block_k,
                        FUSED_UB=False,
                        num_warps=4,
                        num_stages=2,
                    )
                return s_hi_out, err_out, True, True

            for b in range(B):
                self._launch_stage1_coalesced_u32_1d(
                    x_eval[b], x_grp_norms[b], s_hi_out[b], err_out[b]
                )
            return s_hi_out, err_out, True, False

        # B == 1 delegates directly to stage1_screen for zero overhead & exact parity
        if B == 1:
            s1, e1, used_tri = self.stage1_screen(x_f32[0], bound_mode=mode)
            return s1.unsqueeze(0), e1.unsqueeze(0), used_tri, False

        # Vectorized chunked PyTorch BLAS SGEMM path across all B rows (unpacks q_hi once per chunk)
        d_half = self.hidden_size // 2
        x_even = x_eval[:, 0::2].contiguous() if self.hi_bits == 4 else None
        x_odd = x_eval[:, 1::2].contiguous() if self.hi_bits == 4 else None

        s_hi_out = torch.empty((B, self.vocab_size), dtype=torch.float32, device=x_eval.device)
        err_out = torch.empty((B, self.vocab_size), dtype=torch.float32, device=x_eval.device)
        x_linf: Optional[torch.Tensor] = None
        if mode == "v1":
            x_linf = x_f32.abs().amax(dim=-1, keepdim=True)  # [B, 1]

        chunk = self.stage1_chunk_rows
        for r0 in range(0, self.vocab_size, chunk):
            r1 = min(self.vocab_size, r0 + chunk)
            c_rows = r1 - r0
            if self.hi_bits == 4:
                assert x_even is not None and x_odd is not None
                packed_c = self.q_hi_packed[r0:r1]  # [C, D // 2], uint8
                d_c_16 = (16.0 * self.d[r0:r1].to(torch.float32)).unsqueeze(-1)  # [C, n_blk, 1]

                w_even_c = (
                    ((packed_c & 0x0F).to(torch.float32) - 8.0).reshape(c_rows, self.n_blocks, 16)
                    * d_c_16
                ).reshape(c_rows, d_half)
                w_odd_c = (
                    (((packed_c >> 4) & 0x0F).to(torch.float32) - 8.0).reshape(
                        c_rows, self.n_blocks, 16
                    )
                    * d_c_16
                ).reshape(c_rows, d_half)
                s_hi_out[:, r0:r1] = torch.matmul(x_even, w_even_c.t()) + torch.matmul(
                    x_odd, w_odd_c.t()
                )
            else:
                assert self.q_hi_b4 is not None
                q_hi_c = (
                    unpack_q_hi_5bit(self.q_hi_packed[r0:r1], self.q_hi_b4[r0:r1])
                    .to(torch.float32)
                    .reshape(c_rows, self.n_blocks, Q8_BLOCK_SIZE)
                )
                d_c_8 = (8.0 * self.d[r0:r1].to(torch.float32)).unsqueeze(-1)
                w_hi_c = (q_hi_c * d_c_8).reshape(c_rows, self.hidden_size)
                s_hi_out[:, r0:r1] = torch.matmul(x_eval, w_hi_c.t())

            if mode == "v2":
                assert x_grp_norms is not None
                err_out[:, r0:r1] = torch.matmul(
                    x_grp_norms, self.rho_lo[r0:r1].to(torch.float32).t()
                )
            else:
                assert x_linf is not None
                err_out[:, r0:r1] = x_linf * self.rho_l1[r0:r1].to(torch.float32).unsqueeze(0)

        if self.fp16_activations:
            err_out = err_out + self.compute_fp16_activation_slack(x_f32)

        return s_hi_out, err_out, False, False

    def _stage1_screen_and_ub_batch(
        self,
        x_2d: torch.Tensor,
        *,
        bound_mode: Optional[Literal["v2", "v1"]] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, bool, bool]:
        """
        Internal batched Stage-1 screen returning ``(s_hi_2d, ub_2d, used_triton, use_tensorcore)``.

        On CUDA + Triton with ``bound_mode == "v2"`` and ``not fp16_activations``, computes
        ``margin = safety_eps + 1e-5 * (|s_hi| + err)`` and ``ub = s_hi + err + margin``
        directly inside the fused Stage-1 Triton kernel (both ``B < 16`` coalesced ``u32`` GEMV
        and ``B >= 16`` batched Tensor-Core paths), avoiding intermediate DRAM round-trips.

        STRICT MEMORY CONTRACT: NEVER reads ``self.q_lo``.
        """
        if x_2d.dim() != 2 or x_2d.shape[-1] != self.hidden_size:
            raise ValueError(
                f"Expected 2D tensor [B, {self.hidden_size}], got shape {tuple(x_2d.shape)}"
            )
        mode = self.bound_mode if bound_mode is None else bound_mode
        if mode not in ("v2", "v1"):
            raise ValueError(f"Unsupported bound_mode={mode!r}")

        B = int(x_2d.shape[0])
        x_f32 = x_2d.to(device=self.q_hi_packed.device, dtype=torch.float32).contiguous()
        if B == 0:
            empty = torch.empty((0, self.vocab_size), dtype=torch.float32, device=x_f32.device)
            return empty, empty.clone(), False, False

        if (
            HAS_TRITON
            and x_f32.is_cuda
            and self.q_hi_packed.is_cuda
            and mode == "v2"
            and not self.fp16_activations
        ):  # pragma: no cover - requires CUDA + Triton
            x_grp_norms = _compute_group_l2_norms_conservative(
                x_f32, self.group_size, self.hidden_size
            )
            s_hi_out = torch.empty((B, self.vocab_size), dtype=torch.float32, device=x_f32.device)
            ub_out = torch.empty((B, self.vocab_size), dtype=torch.float32, device=x_f32.device)
            if B >= 16:
                x_hat_norm, dx_norm = _compute_bf16_norm_bounds(x_f32)
                block_b = 16
                block_v = 64
                block_k = 64
                grid = (triton.cdiv(self.vocab_size, block_v), triton.cdiv(B, block_b))
                if self.hi_bits == 5:
                    assert self.q_hi_b4 is not None
                    _bitplane_stage1_batched_tensorcore_5bit_kernel[grid](
                        self.q_hi_packed,
                        self.q_hi_b4,
                        self.d,
                        self.rho_lo,
                        x_f32,
                        x_grp_norms,
                        x_hat_norm,
                        dx_norm,
                        s_hi_out,
                        ub_out,
                        B,
                        self.vocab_size,
                        float(self.safety_eps),
                        D=self.hidden_size,
                        D_HALF=self.hidden_size // 2,
                        N_BLK=self.n_blocks,
                        N_GRP=self.n_groups,
                        BLOCK_B=block_b,
                        BLOCK_V=block_v,
                        BLOCK_K=block_k,
                        FUSED_UB=True,
                        num_warps=4,
                        num_stages=2,
                    )
                else:
                    _bitplane_stage1_batched_tensorcore_kernel[grid](
                        self.q_hi_packed,
                        self.d,
                        self.rho_lo,
                        x_f32,
                        x_grp_norms,
                        x_hat_norm,
                        dx_norm,
                        s_hi_out,
                        ub_out,
                        B,
                        self.vocab_size,
                        float(self.safety_eps),
                        D=self.hidden_size,
                        D_HALF=self.hidden_size // 2,
                        N_BLK=self.n_blocks,
                        N_GRP=self.n_groups,
                        BLOCK_B=block_b,
                        BLOCK_V=block_v,
                        BLOCK_K=block_k,
                        FUSED_UB=True,
                        num_warps=4,
                        num_stages=2,
                    )
                return s_hi_out, ub_out, True, True

            self._launch_stage1_coalesced_u32_fused_ub_batch(
                x_f32, x_grp_norms, s_hi_out, ub_out
            )
            return s_hi_out, ub_out, True, False

        s_hi_2d, err_2d, used_tri, used_tc = self._stage1_screen_batch_impl(
            x_f32, bound_mode=mode
        )
        margin_2d = self.safety_eps + 1e-5 * (s_hi_2d.abs() + err_2d)
        ub_2d = s_hi_2d + err_2d + margin_2d
        return s_hi_2d, ub_2d, used_tri, used_tc

    def stage1_screen_batch(
        self,
        x_2d: torch.Tensor,
        *,
        bound_mode: Optional[Literal["v2", "v1"]] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, bool]:
        """
        Batched Stage-1 (Exact Upper-Nibble Screen) for 2D inputs ``x_2d`` of shape ``[B, D]``.

        Dispatches to:
          - ``_bitplane_stage1_batched_tensorcore_kernel`` when ``HAS_TRITON and x_2d.is_cuda
            and B >= 16 and mode == "v2" and not self.fp16_activations``,
          - ``_bitplane_stage1_coalesced_u32_kernel`` per row when CUDA + Triton and ``B < 16``,
          - Vectorized chunked PyTorch BLAS SGEMM on CPU / V1 / FP16-activation modes.

        STRICT MEMORY CONTRACT: NEVER reads ``self.q_lo``.

        Returns:
            ``(s_hi_2d, err_2d, used_triton)`` of shapes ``([B, V], [B, V], bool)``.
        """
        s_hi_2d, err_2d, used_triton, _ = self._stage1_screen_batch_impl(
            x_2d, bound_mode=bound_mode
        )
        return s_hi_2d, err_2d, used_triton

    def _stage2_exact_rows_batch(
        self,
        x_blk: torch.Tensor,
        rows: torch.Tensor,
    ) -> torch.Tensor:
        """
        Stage 2 exact Q8_0 dot product for a batch ``x_blk`` (``[B, n_blk, 32]``)
        restricted strictly to ``rows`` (1D ``LongTensor``).
        """
        if rows.numel() == 0:
            return torch.empty((x_blk.shape[0], 0), dtype=torch.float32, device=x_blk.device)
        hi_step = 16 if self.hi_bits == 4 else 8
        q_hi_sub = self._unpack_q_hi(rows).to(torch.int16)
        q_exact = (hi_step * q_hi_sub + self.q_lo[rows].to(torch.int16)).to(torch.float32)
        q_blk = q_exact.reshape(rows.numel(), self.n_blocks, Q8_BLOCK_SIZE)
        d_sub = self.d[rows].to(torch.float32)  # [S, n_blk]
        # [B, S, n_blk] -> multiply by d_sub -> sum over blocks
        blk_dots = torch.einsum("bnk,snk->bsn", x_blk, q_blk)
        return (blk_dots * d_sub.unsqueeze(0)).sum(dim=-1)

    def _stage2_exact_rows_1d(
        self,
        x_blk_1d: torch.Tensor,
        rows: torch.Tensor,
    ) -> torch.Tensor:
        """
        Stage 2 exact Q8_0 dot product for a single token ``x_blk_1d`` (``[n_blk, 32]``).

        On CUDA with Triton, executes ``_bitplane_stage2_sparse_triton_kernel`` (4-bit) or
        ``_bitplane_stage2_sparse_5bit_triton_kernel`` (5-bit) directly over the ``M = rows.numel()``
        surviving row indices in a single fused pass without intermediate PyTorch gather copies.
        """
        if rows.numel() == 0:
            return torch.empty((0,), dtype=torch.float32, device=x_blk_1d.device)
        if (
            HAS_TRITON
            and x_blk_1d.is_cuda
            and rows.is_cuda
            and self.q_hi_packed.is_cuda
        ):  # pragma: no cover - requires CUDA + Triton
            x_1d = x_blk_1d.reshape(-1).contiguous()
            rows_c = rows.contiguous()
            m_rows = int(rows_c.numel())
            out = torch.empty((m_rows,), dtype=torch.float32, device=x_1d.device)
            if self.hi_bits == 5:
                assert self.q_hi_b4 is not None
                _bitplane_stage2_sparse_5bit_triton_kernel[(m_rows,)](
                    self.q_hi_packed,
                    self.q_hi_b4,
                    self.q_lo,
                    self.d,
                    x_1d,
                    rows_c,
                    out,
                    D=self.hidden_size,
                    D_HALF=self.hidden_size // 2,
                    N_BLK=self.n_blocks,
                    BLOCK_K=256,
                    num_warps=4,
                )
            else:
                _bitplane_stage2_sparse_triton_kernel[(m_rows,)](
                    self.q_hi_packed,
                    self.q_lo,
                    self.d,
                    x_1d,
                    rows_c,
                    out,
                    D=self.hidden_size,
                    D_HALF=self.hidden_size // 2,
                    N_BLK=self.n_blocks,
                    BLOCK_K=256,
                    num_warps=4,
                )
            return out

        hi_step = 16 if self.hi_bits == 4 else 8
        q_hi_sub = self._unpack_q_hi(rows).to(torch.int16)
        q_exact = (hi_step * q_hi_sub + self.q_lo[rows].to(torch.int16)).to(torch.float32)
        q_blk = q_exact.reshape(rows.numel(), self.n_blocks, Q8_BLOCK_SIZE)
        d_sub = self.d[rows].to(torch.float32)  # [S, n_blk]
        blk_dots = (q_blk * x_blk_1d.unsqueeze(0)).sum(dim=-1)  # [S, n_blk]
        return (blk_dots * d_sub).sum(dim=-1)

    def _stage2_exact_pairs_batch(
        self,
        x_blk_3d: torch.Tensor,
        batch_idx: torch.Tensor,
        row_idx: torch.Tensor,
    ) -> torch.Tensor:
        """
        Batched Stage-2 exact ``Q8_0`` dot product for flat ``(batch_idx[m], row_idx[m])`` pairs.

        Accepts ``x_blk_3d`` of shape ``[B, n_blocks, 32]`` (or ``[B, D]``) plus 1D integer
        index tensors ``batch_idx`` and ``row_idx`` of length ``M``, returning ``float32[M]``.
        On CUDA + Triton, launches ONE single ``_bitplane_stage2_batched_sparse_*_triton_kernel``
        over grid ``(M,)``; on CPU / non-Triton, runs a vectorized chunked PyTorch fallback.
        """
        m_pairs = int(row_idx.numel())
        if m_pairs == 0:
            return torch.empty((0,), dtype=torch.float32, device=x_blk_3d.device)

        if (
            HAS_TRITON
            and x_blk_3d.is_cuda
            and batch_idx.is_cuda
            and row_idx.is_cuda
            and self.q_hi_packed.is_cuda
        ):  # pragma: no cover - requires CUDA + Triton
            x_2d = x_blk_3d.reshape(-1, self.hidden_size).contiguous()
            b_i32 = batch_idx.to(torch.int32).contiguous()
            r_i32 = row_idx.to(torch.int32).contiguous()
            out = torch.empty((m_pairs,), dtype=torch.float32, device=x_2d.device)
            if self.hi_bits == 5:
                assert self.q_hi_b4 is not None
                _bitplane_stage2_batched_sparse_5bit_triton_kernel[(m_pairs,)](
                    self.q_hi_packed,
                    self.q_hi_b4,
                    self.q_lo,
                    self.d,
                    x_2d,
                    b_i32,
                    r_i32,
                    out,
                    D=self.hidden_size,
                    D_HALF=self.hidden_size // 2,
                    N_BLK=self.n_blocks,
                    BLOCK_K=256,
                    num_warps=4,
                )
            else:
                _bitplane_stage2_batched_sparse_triton_kernel[(m_pairs,)](
                    self.q_hi_packed,
                    self.q_lo,
                    self.d,
                    x_2d,
                    b_i32,
                    r_i32,
                    out,
                    D=self.hidden_size,
                    D_HALF=self.hidden_size // 2,
                    N_BLK=self.n_blocks,
                    BLOCK_K=256,
                    num_warps=4,
                )
            return out

        x_blk = (
            x_blk_3d.reshape(-1, self.n_blocks, Q8_BLOCK_SIZE)
            if x_blk_3d.dim() != 3
            else x_blk_3d
        )
        b_long = batch_idx.to(torch.long)
        r_long = row_idx.to(torch.long)
        hi_step = 16 if self.hi_bits == 4 else 8
        out = torch.empty((m_pairs,), dtype=torch.float32, device=x_blk.device)
        chunk = max(1, self.stage1_chunk_rows)
        for start in range(0, m_pairs, chunk):
            end = min(m_pairs, start + chunk)
            r_c = r_long[start:end]
            b_c = b_long[start:end]
            q_hi_sub = self._unpack_q_hi(r_c).to(torch.int16)
            q_exact = (hi_step * q_hi_sub + self.q_lo[r_c].to(torch.int16)).to(torch.float32)
            q_blk = q_exact.reshape(end - start, self.n_blocks, Q8_BLOCK_SIZE)
            d_sub = self.d[r_c].to(torch.float32)  # [C, n_blk]
            x_sub = x_blk[b_c]  # [C, n_blk, 32]
            blk_dots = (q_blk * x_sub).sum(dim=-1)  # [C, n_blk]
            out[start:end] = (blk_dots * d_sub).sum(dim=-1)
        return out

    def _build_stats(
        self,
        *,
        batch_size: int,
        survivors_per_token: List[int],
        stage2_rows_per_token: List[int],
        stage1_ms: float,
        stage2_ms: float,
        used_triton: bool,
        bound_mode: str,
        use_tensorcore_stage1: bool = False,
    ) -> BitPlaneStats:
        total_surv = int(sum(survivors_per_token))
        avg_surv = float(total_surv) / max(1, batch_size)
        avg_s2_rows = float(sum(stage2_rows_per_token)) / max(1, batch_size)
        prune_rate = 1.0 - (float(total_surv) / float(max(1, batch_size * self.vocab_size)))
        s1_bytes = self.stage1_nbytes
        row_q8_bytes = self.hidden_size + 2 * self.n_blocks
        # Stage 2 bills full Q8_0 row bytes for every distinct row evaluated (union of seed + survivors)
        s2_bytes_avg = avg_s2_rows * float(row_q8_bytes)
        dram_ratio = float(self.full_q8_total_nbytes) / max(1.0, float(s1_bytes) + s2_bytes_avg)
        return BitPlaneStats(
            vocab_size=self.vocab_size,
            hidden_size=self.hidden_size,
            batch_size=batch_size,
            survivors=int(round(avg_surv)),
            total_survivors=total_surv,
            survivors_per_token=survivors_per_token,
            prune_rate=float(prune_rate),
            stage1_ms=float(stage1_ms),
            stage2_ms=float(stage2_ms),
            total_ms=float(stage1_ms + stage2_ms),
            dram_reduction_ratio=float(dram_ratio),
            q_hi_bytes=self.q_hi_nbytes,
            full_q8_weight_bytes=self.full_q8_weight_nbytes,
            full_q8_total_bytes=self.full_q8_total_nbytes,
            stage1_bytes_per_token=s1_bytes,
            stage2_bytes_avg_per_token=s2_bytes_avg,
            bound_mode=bound_mode,
            used_triton=used_triton,
            softcap=self.softcap,
            extra={
                "stage2_eval_rows_per_token": stage2_rows_per_token,
                "use_tensorcore_stage1": bool(use_tensorcore_stage1),
                "hi_bits": int(self.hi_bits),
            },
        )

    @torch.no_grad()
    def argmax_exact(
        self,
        x: torch.Tensor,
        *,
        seed_k: Optional[int] = None,
        bound_mode: Optional[Literal["v2", "v1"]] = None,
        apply_softcap: bool = True,
        collect_stats: bool = True,
    ) -> Tuple[torch.Tensor, torch.Tensor, BitPlaneStats]:
        """
        Computes exact greedy argmax over the lossless ``Q8_0`` vocabulary using 2-Stage
        Bit-Plane pruning with guaranteed first-index tie-breaking.

        Fully vectorized across the batch with ZERO Python ``for b in range(B)`` loops and
        ZERO ``.item()`` host syncs. Set ``collect_stats=False`` during timed decode loops to
        skip per-token telemetry transfers while still returning a valid aggregate ``BitPlaneStats``.

        Returns:
            ``(token_ids, best_logits, stats)`` matching ``x.shape[:-1]``.
        """
        if x.shape[-1] != self.hidden_size:
            raise ValueError(f"Expected last dim {self.hidden_size}, got {x.shape[-1]}")

        orig_shape = x.shape[:-1]
        x_2d = x.reshape(-1, self.hidden_size).to(
            device=self.q_hi_packed.device, dtype=torch.float32
        ).contiguous()
        B = int(x_2d.shape[0])
        eff_seed_k = min(self.vocab_size, max(1, int(self.seed_k if seed_k is None else seed_k)))
        eff_mode = self.bound_mode if bound_mode is None else bound_mode
        dev = x_2d.device

        if B == 0:
            token_ids = torch.empty((0,), dtype=torch.long, device=dev)
            best_logits = torch.empty((0,), dtype=torch.float32, device=dev)
            stats = self._build_stats(
                batch_size=0,
                survivors_per_token=[],
                stage2_rows_per_token=[],
                stage1_ms=0.0,
                stage2_ms=0.0,
                used_triton=False,
                bound_mode=eff_mode,
                use_tensorcore_stage1=False,
            )
            return token_ids.reshape(orig_shape), best_logits.reshape(orig_shape), stats

        t0 = time.perf_counter()
        s_hi_2d, ub_2d, used_tri, used_tc = self._stage1_screen_and_ub_batch(
            x_2d, bound_mode=eff_mode
        )

        # Pick top-seed_k rows by Stage-1 score to establish a tight exact lower bound
        if eff_seed_k >= self.vocab_size:
            seed_idx_2d = (
                torch.arange(self.vocab_size, device=dev, dtype=torch.long)
                .unsqueeze(0)
                .expand(B, self.vocab_size)
            )
        else:
            seed_idx_2d = torch.topk(
                s_hi_2d, k=eff_seed_k, dim=-1, largest=True, sorted=False
            ).indices
        t1 = time.perf_counter()
        stage1_ms = (t1 - t0) * 1000.0

        t2 = time.perf_counter()
        x_blk_3d = x_2d.reshape(B, self.n_blocks, Q8_BLOCK_SIZE)

        if B == 1:
            # Fast 1D decode path: avoids scatter_reduce_ / broadcasting overhead on single-token decode
            seed_idx = seed_idx_2d[0]
            seed_exact = self._stage2_exact_rows_1d(x_blk_3d[0], seed_idx)
            best_exact = seed_exact.max()
            surv_mask_1d = ~(ub_2d[0] < best_exact)
            r_idx = torch.nonzero(surv_mask_1d, as_tuple=False).squeeze(-1)
            if r_idx.numel() == 0:
                r_idx = seed_idx.sort().values
            surv_exact = self._stage2_exact_rows_1d(x_blk_3d[0], r_idx)
            best_local = torch.argmax(surv_exact)
            token_ids = r_idx[best_local].unsqueeze(0)
            best_logits = surv_exact[best_local].unsqueeze(0)
            b_idx = torch.zeros_like(r_idx)
            surv_mask = surv_mask_1d.unsqueeze(0)
        else:
            # 1. Evaluate all B * eff_seed_k seed pairs in ONE single batched Stage-2 call
            seed_b_idx = (
                torch.arange(B, device=dev, dtype=torch.int32)
                .unsqueeze(1)
                .expand(B, eff_seed_k)
                .reshape(-1)
            )
            seed_r_idx = seed_idx_2d.to(torch.int32).reshape(-1)
            seed_exact_2d = self._stage2_exact_pairs_batch(
                x_blk_3d, seed_b_idx, seed_r_idx
            ).reshape(B, eff_seed_k)
            best_exact = seed_exact_2d.max(dim=-1).values  # [B]

            # 2. Strict `<` pruning preserves exact first-index tie-breaking!
            #    Branchless empty-row safeguard (only triggers on NaN / degenerate inputs)
            surv_mask = ~(ub_2d < best_exact.unsqueeze(1))  # [B, V]
            empty_b = ~surv_mask.any(dim=1)  # [B]
            surv_mask.scatter_(
                1,
                seed_idx_2d,
                surv_mask.gather(1, seed_idx_2d) | empty_b.unsqueeze(1),
            )

            # ONE single torch.nonzero across the entire batch -> [M_surv, 2] of (b, r)
            nz = torch.nonzero(surv_mask, as_tuple=False)
            b_idx = nz[:, 0]  # torch.long [M_surv]
            r_idx = nz[:, 1]  # torch.long [M_surv]

            # 3. Evaluate ALL M_surv survivor pairs in ONE single batched Stage-2 call
            surv_exact = self._stage2_exact_pairs_batch(x_blk_3d, b_idx, r_idx)

            # 4. Bit-exact first-index tie-breaking argmax reduction on GPU (ZERO Python loops!)
            max_per_b = torch.full((B,), -float("inf"), device=dev, dtype=torch.float32)
            max_per_b.scatter_reduce_(0, b_idx, surv_exact, reduce="amax", include_self=True)
            is_max = surv_exact == max_per_b[b_idx]
            cand_r = torch.where(is_max, r_idx, torch.full_like(r_idx, self.vocab_size))
            best_r = torch.full((B,), self.vocab_size, device=dev, dtype=torch.long)
            best_r.scatter_reduce_(0, b_idx, cand_r, reduce="amin", include_self=True)

            # Defensive NaN fallback (if all survivors of a row are NaN, best_r == vocab_size)
            valid_best = best_r < self.vocab_size
            fallback_r = seed_idx_2d.amin(dim=1)
            token_ids = torch.where(valid_best, best_r, fallback_r)
            best_logits = torch.where(
                valid_best, max_per_b, torch.full_like(max_per_b, float("nan"))
            )
        t3 = time.perf_counter()
        stage2_ms = (t3 - t2) * 1000.0

        if apply_softcap:
            best_logits = apply_logit_softcap(best_logits, self.softcap)

        if collect_stats:
            surv_counts = torch.bincount(b_idx, minlength=B)
            # Exact distinct union |surv_mask[b] U seed_idx_2d[b]| without torch.unique
            seed_not_in_surv = (~surv_mask.gather(1, seed_idx_2d)).sum(dim=1)
            stage2_counts = surv_counts + seed_not_in_surv
            counts_pair = torch.stack([surv_counts, stage2_counts], dim=0).tolist()
            stats = self._build_stats(
                batch_size=B,
                survivors_per_token=counts_pair[0],
                stage2_rows_per_token=counts_pair[1],
                stage1_ms=stage1_ms,
                stage2_ms=stage2_ms,
                used_triton=used_tri,
                bound_mode=eff_mode,
                use_tensorcore_stage1=used_tc,
            )
        else:
            total_surv = int(r_idx.numel())
            avg_surv = float(total_surv) / max(1, B)
            prune_rate = 1.0 - (float(total_surv) / float(max(1, B * self.vocab_size)))
            s1_bytes = self.stage1_nbytes
            row_q8_bytes = self.hidden_size + 2 * self.n_blocks
            s2_bytes_avg = avg_surv * float(row_q8_bytes)
            dram_ratio = float(self.full_q8_total_nbytes) / max(
                1.0, float(s1_bytes) + s2_bytes_avg
            )
            stats = BitPlaneStats(
                vocab_size=self.vocab_size,
                hidden_size=self.hidden_size,
                batch_size=B,
                survivors=int(round(avg_surv)),
                total_survivors=total_surv,
                survivors_per_token=[],
                prune_rate=float(prune_rate),
                stage1_ms=float(stage1_ms),
                stage2_ms=float(stage2_ms),
                total_ms=float(stage1_ms + stage2_ms),
                dram_reduction_ratio=float(dram_ratio),
                q_hi_bytes=self.q_hi_nbytes,
                full_q8_weight_bytes=self.full_q8_weight_nbytes,
                full_q8_total_bytes=self.full_q8_total_nbytes,
                stage1_bytes_per_token=s1_bytes,
                stage2_bytes_avg_per_token=s2_bytes_avg,
                bound_mode=eff_mode,
                used_triton=used_tri,
                softcap=self.softcap,
                extra={
                    "stage2_eval_rows_per_token": [],
                    "use_tensorcore_stage1": bool(used_tc),
                    "hi_bits": int(self.hi_bits),
                    "collect_stats": False,
                },
            )
        return token_ids.reshape(orig_shape), best_logits.reshape(orig_shape), stats

    @torch.no_grad()
    def top_k_exact(
        self,
        x: torch.Tensor,
        k: int,
        *,
        seed_k: Optional[int] = None,
        bound_mode: Optional[Literal["v2", "v1"]] = None,
        apply_softcap: bool = True,
    ) -> Tuple[torch.Tensor, torch.Tensor, BitPlaneStats]:
        """
        Computes exact top-``k`` logits and token indices over the lossless ``Q8_0`` vocabulary.

        Evaluates ``seed_k >= k`` Stage-1 leaders to obtain the ``k``-th largest exact logit
        ``thresh_k``, prunes every row with ``s_hi(r) + err(r) + margin < thresh_k`` (strict ``<``),
        and performs stable descending sort on Stage-2 exact survivors (preserving exact
        first-index tie-breaking).
        """
        if x.shape[-1] != self.hidden_size:
            raise ValueError(f"Expected last dim {self.hidden_size}, got {x.shape[-1]}")
        if k <= 0 or k > self.vocab_size:
            raise ValueError(f"k={k} must be in [1, {self.vocab_size}]")

        orig_shape = x.shape[:-1]
        x_2d = x.reshape(-1, self.hidden_size).to(device=self.q_hi_packed.device, dtype=torch.float32)
        B = x_2d.shape[0]
        base_seed = self.seed_k if seed_k is None else int(seed_k)
        eff_seed_k = min(self.vocab_size, max(k, base_seed, min(self.vocab_size, k * 2)))
        eff_mode = self.bound_mode if bound_mode is None else bound_mode

        top_indices = torch.empty((B, k), dtype=torch.long, device=x_2d.device)
        top_logits = torch.empty((B, k), dtype=torch.float32, device=x_2d.device)
        survivors_per_token: List[int] = []
        stage2_rows_per_token: List[int] = []

        if B == 0:
            stats = self._build_stats(
                batch_size=0,
                survivors_per_token=[],
                stage2_rows_per_token=[],
                stage1_ms=0.0,
                stage2_ms=0.0,
                used_triton=False,
                bound_mode=eff_mode,
                use_tensorcore_stage1=False,
            )
            return (
                top_indices.reshape(*orig_shape, k),
                top_logits.reshape(*orig_shape, k),
                stats,
            )

        t0 = time.perf_counter()
        s_hi_2d, ub_2d, used_tri, used_tc = self._stage1_screen_and_ub_batch(
            x_2d, bound_mode=eff_mode
        )

        if eff_seed_k >= self.vocab_size:
            seed_idx_2d = (
                torch.arange(self.vocab_size, device=x_2d.device, dtype=torch.long)
                .unsqueeze(0)
                .expand(B, self.vocab_size)
            )
        else:
            seed_idx_2d = torch.topk(
                s_hi_2d, k=eff_seed_k, dim=-1, largest=True, sorted=False
            ).indices
        t1 = time.perf_counter()
        stage1_ms = (t1 - t0) * 1000.0

        t2 = time.perf_counter()
        x_blk_3d = x_2d.reshape(B, self.n_blocks, Q8_BLOCK_SIZE)
        for b in range(B):
            xb_blk = x_blk_3d[b]
            seed_idx = seed_idx_2d[b]
            seed_exact = self._stage2_exact_rows_1d(xb_blk, seed_idx)
            # k-th largest exact score among distinct seed rows
            thresh_k = torch.topk(seed_exact, k=k, largest=True, sorted=True).values[-1]

            # Strict `<` keeps all rows tied at or above thresh_k -> exact top-k + first-index ties
            pruned_mask = ub_2d[b] < thresh_k
            surv_idx = torch.nonzero(~pruned_mask, as_tuple=False).squeeze(-1)
            if surv_idx.numel() < k:
                surv_idx = seed_idx.sort().values

            surv_exact = self._stage2_exact_rows_1d(xb_blk, surv_idx)
            # Stable descending sort on ascending surv_idx guarantees exact first-index tie-breaking
            sorted_vals, sorted_pos = torch.sort(surv_exact, descending=True, stable=True)
            top_indices[b] = surv_idx[sorted_pos[:k]]
            top_logits[b] = sorted_vals[:k]
            survivors_per_token.append(int(surv_idx.numel()))
            stage2_rows_per_token.append(int(torch.unique(torch.cat([seed_idx, surv_idx])).numel()))
        t3 = time.perf_counter()
        stage2_ms = (t3 - t2) * 1000.0

        if apply_softcap:
            top_logits = apply_logit_softcap(top_logits, self.softcap)

        stats = self._build_stats(
            batch_size=B,
            survivors_per_token=survivors_per_token,
            stage2_rows_per_token=stage2_rows_per_token,
            stage1_ms=stage1_ms,
            stage2_ms=stage2_ms,
            used_triton=used_tri,
            bound_mode=eff_mode,
            use_tensorcore_stage1=used_tc,
        )
        return (
            top_indices.reshape(*orig_shape, k),
            top_logits.reshape(*orig_shape, k),
            stats,
        )

    @torch.no_grad()
    def benchmark_decode_latency(
        self,
        x: torch.Tensor,
        *,
        warmup: int = 5,
        iters: int = 20,
        mode: Literal["argmax", "topk"] = "argmax",
        k: int = 5,
        seed_k: Optional[int] = None,
        bound_mode: Optional[Literal["v2", "v1"]] = None,
        apply_softcap: bool = True,
        head_fn: Optional[Callable[[torch.Tensor], Tuple[Any, Any, BitPlaneStats]]] = None,
    ) -> Dict[str, Any]:
        """
        Measures clean decode latency (``p50_ms``, ``p95_ms``, ``p99_ms``, ``tokens_per_sec``)
        with explicit warmup and CUDA event timing (when on CUDA) without mixing any
        ``forward_dense_q8`` exactness audit time into timed decode latency.

        Works on ``BitPlaneQ8LMHead`` and duck-typed wrappers such as ``RotatedBitPlaneQ8LMHead``.
        """
        if warmup < 0:
            raise ValueError(f"warmup must be >= 0, got {warmup}")
        if iters < 1:
            raise ValueError(f"iters must be >= 1, got {iters}")
        if mode not in ("argmax", "topk"):
            raise ValueError(f"mode must be 'argmax' or 'topk', got {mode!r}")

        # Resolve target device cleanly across BitPlaneQ8LMHead and RotatedBitPlaneQ8LMHead
        target_device = (
            self.q_hi_packed.device
            if hasattr(self, "q_hi_packed")
            else self.head.q_hi_packed.device  # type: ignore[attr-defined]
        )
        x_in = x.to(device=target_device, dtype=torch.float32).contiguous()
        batch_size = int(x_in.reshape(-1, self.hidden_size).shape[0])
        is_cuda = bool(x_in.is_cuda and torch.cuda.is_available())

        use_fast_argmax_stats = False
        if head_fn is not None:
            run_once = head_fn
            run_stats = head_fn
        elif mode == "argmax":
            supports_collect_stats = (
                "collect_stats" in inspect.signature(self.argmax_exact).parameters
            )
            if supports_collect_stats:
                use_fast_argmax_stats = True
                run_once = lambda inp: self.argmax_exact(  # noqa: E731
                    inp,
                    seed_k=seed_k,
                    bound_mode=bound_mode,
                    apply_softcap=apply_softcap,
                    collect_stats=False,
                )
                run_stats = lambda inp: self.argmax_exact(  # noqa: E731
                    inp,
                    seed_k=seed_k,
                    bound_mode=bound_mode,
                    apply_softcap=apply_softcap,
                    collect_stats=True,
                )
            else:
                run_once = lambda inp: self.argmax_exact(  # noqa: E731
                    inp,
                    seed_k=seed_k,
                    bound_mode=bound_mode,
                    apply_softcap=apply_softcap,
                )
                run_stats = run_once
        else:
            run_once = lambda inp: self.top_k_exact(  # noqa: E731
                inp,
                k=k,
                seed_k=seed_k,
                bound_mode=bound_mode,
                apply_softcap=apply_softcap,
            )
            run_stats = run_once

        # Warmup iterations (excluded from timing)
        last_stats: Optional[BitPlaneStats] = None
        for _ in range(int(warmup)):
            _, _, last_stats = run_once(x_in)
        if is_cuda:  # pragma: no cover - requires CUDA runtime
            torch.cuda.synchronize(target_device)

        latencies_ms: List[float] = []
        for _ in range(int(iters)):
            if is_cuda:  # pragma: no cover - requires CUDA runtime
                start_evt = torch.cuda.Event(enable_timing=True)
                end_evt = torch.cuda.Event(enable_timing=True)
                start_evt.record()
                _, _, last_stats = run_once(x_in)
                end_evt.record()
                torch.cuda.synchronize(target_device)
                latencies_ms.append(float(start_evt.elapsed_time(end_evt)))
            else:
                t0 = time.perf_counter()
                _, _, last_stats = run_once(x_in)
                latencies_ms.append((time.perf_counter() - t0) * 1000.0)

        # Populate exact prune_rate / survivors / dram_reduction_ratio via 1 untimed pass
        if use_fast_argmax_stats:
            _, _, last_stats = run_stats(x_in)
            if is_cuda:  # pragma: no cover - requires CUDA runtime
                torch.cuda.synchronize(target_device)

        assert last_stats is not None
        arr = np.asarray(latencies_ms, dtype=np.float64)
        p50_ms, p95_ms, p99_ms = [float(v) for v in np.percentile(arr, [50.0, 95.0, 99.0])]
        mean_ms = float(arr.mean())
        min_ms = float(arr.min())
        max_ms = float(arr.max())
        eff_b = max(1, batch_size)
        return {
            "p50_ms": p50_ms,
            "p95_ms": p95_ms,
            "p99_ms": p99_ms,
            "mean_ms": mean_ms,
            "min_ms": min_ms,
            "max_ms": max_ms,
            "per_token_p50_ms": p50_ms / float(eff_b),
            "per_token_p95_ms": p95_ms / float(eff_b),
            "tokens_per_sec": (float(batch_size) * 1000.0 / p50_ms) if p50_ms > 0.0 else 0.0,
            "batch_size": batch_size,
            "warmup": int(warmup),
            "iters": int(iters),
            "mode": mode,
            "device": str(target_device),
            "used_triton": bool(last_stats.used_triton),
            "use_tensorcore_stage1": bool(last_stats.extra.get("use_tensorcore_stage1", False)),
            "hi_bits": int(last_stats.extra.get("hi_bits", 4)),
            "prune_rate": float(last_stats.prune_rate),
            "survivors": int(last_stats.survivors),
            "dram_reduction_ratio": float(last_stats.dram_reduction_ratio),
            "latencies_ms": latencies_ms,
        }

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, BitPlaneStats]:
        """Default forward returns ``argmax_exact(x)``."""
        return self.argmax_exact(x)


__all__ = [
    "HAS_TRITON",
    "Q8_BLOCK_SIZE",
    "GEMMA4_DEFAULT_SOFTCAP",
    "PATCH0061_FP16_SLACK_CONST",
    "BitPlaneStats",
    "BitPlaneQ8LMHead",
    "_compute_group_l2_norms_conservative",
    "apply_logit_softcap",
    "decompose_q8_5bit",
    "decompose_q8_nibbles",
    "fp32_to_fp16_round_up",
    "pack_q_hi_5bit",
    "pack_q_hi_nibbles",
    "quantize_q8_0",
    "unpack_q_hi_5bit",
    "unpack_q_hi_interleaved",
    "unpack_q_hi_nibbles",
    "unpack_q_hi_u32",
]
