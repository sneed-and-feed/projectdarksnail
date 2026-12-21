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
import math
import time
from typing import Any, Dict, Iterator, List, Literal, Optional, Tuple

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


if HAS_TRITON:  # pragma: no cover - requires Triton + CUDA runtime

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
        Fused Stage-1 Bit-Plane upper-nibble screening kernel.
        Reads ONLY ``q_hi_packed``, ``d``, and ``rho_lo`` (never touches ``q_lo``).
        One Triton program computes ``s_hi[row]`` and ``err[row]`` for one vocabulary row.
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

        # Register tensors as buffers so .to(device) moves them together cleanly.
        self.register_buffer("q_hi_packed", q_hi_packed.contiguous())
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
    ) -> "BitPlaneQ8LMHead":
        """Constructs a ``BitPlaneQ8LMHead`` directly from lossless ``Q8_0`` ``(q, d)`` tensors."""
        if q.dim() != 2 or q.dtype != torch.int8:
            raise ValueError(f"q must be 2D int8 [V, D], got {q.dtype} {tuple(q.shape)}")
        V, D = q.shape
        if D % Q8_BLOCK_SIZE != 0:
            raise ValueError(f"Hidden dim D={D} must be a multiple of {Q8_BLOCK_SIZE}")
        if group_size <= 0 or group_size % Q8_BLOCK_SIZE != 0:
            raise ValueError(f"group_size={group_size} must be a positive multiple of {Q8_BLOCK_SIZE}")

        d_fp16 = d.detach().to(dtype=torch.float16).contiguous()
        q_hi, q_lo = decompose_q8_nibbles(q)
        q_hi_packed = pack_q_hi_nibbles(q_hi)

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
        q, d = quantize_q8_0(linear.weight.detach())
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
        )

    @property
    def q_hi_nbytes(self) -> int:
        """Byte size of packed 4-bit upper-nibble plane ``q_hi_packed`` (exact half of Q8_0 qs)."""
        return int(self.q_hi_packed.numel() * self.q_hi_packed.element_size())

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
        """Bytes read per token during Stage 1 (``q_hi_packed + d + bound_meta``; zero ``q_lo``)."""
        q_hi_b = self.q_hi_nbytes
        d_b = int(self.d.numel() * self.d.element_size())
        if self.bound_mode == "v2":
            bound_b = int(self.rho_lo.numel() * self.rho_lo.element_size())
        else:
            bound_b = int(self.rho_l1.numel() * self.rho_l1.element_size())
        act_b = int(self.d2_row.numel() * self.d2_row.element_size()) if self.fp16_activations else 0
        return q_hi_b + d_b + bound_b + act_b

    def dequantize_q8(self, rows: Optional[torch.Tensor] = None) -> torch.Tensor:
        """
        Reconstructs exact ``Q8_0`` float32 weights ``w_q8 = d * (16 * q_hi + q_lo)``.
        When ``rows`` is provided, only those row indices are reconstructed.
        """
        if rows is None:
            q_hi_full = unpack_q_hi_interleaved(self.q_hi_packed).to(torch.int16)
            q_full = (16 * q_hi_full + self.q_lo.to(torch.int16)).to(torch.float32)
            d_f32 = self.d.to(torch.float32)
            V = self.vocab_size
        else:
            q_hi_sub = unpack_q_hi_interleaved(self.q_hi_packed[rows]).to(torch.int16)
            q_full = (16 * q_hi_sub + self.q_lo[rows].to(torch.int16)).to(torch.float32)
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

    def compute_fp16_activation_slack(self, x_1d: torch.Tensor) -> torch.Tensor:
        """
        Computes Patch 0061's certified FP16 activation quantization slack per row:
          ``err_fp16[r] = 724.08 * sqrt(d2_row[r]) * ||x - fp16(x)||_2``
        """
        x_f32 = x_1d.to(torch.float32)
        x_hat = x_f32.to(torch.float16).to(torch.float32)
        dx_norm = float(torch.linalg.vector_norm(x_f32 - x_hat, ord=2).item())
        if dx_norm == 0.0:
            return torch.zeros((self.vocab_size,), dtype=torch.float32, device=x_f32.device)
        return (PATCH0061_FP16_SLACK_CONST * dx_norm) * torch.sqrt(self.d2_row.to(torch.float32))

    def stage1_screen(
        self,
        x_1d: torch.Tensor,
        *,
        bound_mode: Optional[Literal["v2", "v1"]] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, bool]:
        """
        Stage 1 (Exact Upper-Nibble Screen).

        STRICT MEMORY CONTRACT: Reads ONLY ``self.q_hi_packed``, ``self.d``, and residual bound
        tensors (``self.rho_lo`` or ``self.rho_l1``; plus ``self.d2_row`` when ``fp16_activations``
        is enabled). NEVER reads ``self.q_lo``.

        Returns:
            ``(s_hi, err, used_triton)`` where ``s_hi`` and ``err`` are float32 tensors of shape ``[V]``
            satisfying ``|s_exact[r] - s_hi[r]| <= err[r]`` (up to ``safety_eps``).
        """
        mode = self.bound_mode if bound_mode is None else bound_mode
        if mode not in ("v2", "v1"):
            raise ValueError(f"Unsupported bound_mode={mode!r}")

        x_f32 = x_1d.to(device=self.q_hi_packed.device, dtype=torch.float32).contiguous()
        x_eval = x_f32.to(torch.float16).to(torch.float32) if self.fp16_activations else x_f32

        # Precompute per-group L2 norms of x (for V2) or L_inf norm of x (for V1)
        x_grp_norms: Optional[torch.Tensor] = None
        if mode == "v2":
            norms: List[torch.Tensor] = []
            for g in range(self.n_groups):
                c0 = g * self.group_size
                c1 = min(self.hidden_size, c0 + self.group_size)
                seg = x_f32[c0:c1].to(torch.float64)
                # Upper-bound ||x_g||_2 slightly in float32 via nextafter to stay conservative
                nrm = torch.sqrt((seg * seg).sum()).to(torch.float32)
                if nrm.item() > 0.0 and torch.isfinite(nrm):
                    nrm = torch.nextafter(nrm, torch.tensor(float("inf"), device=nrm.device))
                norms.append(nrm)
            x_grp_norms = torch.stack(norms, dim=0)  # [n_groups]

        # Optional Triton Stage-1 CUDA path (reads ONLY q_hi_packed, d, rho_lo)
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
            x_even = x_eval[0::2].contiguous()
            x_odd = x_eval[1::2].contiguous()
            grid = (self.vocab_size,)
            _bitplane_stage1_triton_kernel[grid](
                self.q_hi_packed,
                self.d,
                self.rho_lo,
                x_even,
                x_odd,
                x_grp_norms,
                s_hi_out,
                err_out,
                self.vocab_size,
                D_HALF=self.hidden_size // 2,
                N_BLK=self.n_blocks,
                N_GRP=self.n_groups,
                BLOCK_D_HALF=128,
            )
            return s_hi_out, err_out, True

        # Vectorized PyTorch Stage-1 path (CPU / non-Triton / V1 / FP16-activation)
        x_even_blk = (16.0 * x_eval[0::2]).reshape(self.n_blocks, Q8_BLOCK_SIZE // 2)  # [n_blk, 16]
        x_odd_blk = (16.0 * x_eval[1::2]).reshape(self.n_blocks, Q8_BLOCK_SIZE // 2)  # [n_blk, 16]
        x_blk_sum = x_even_blk.sum(dim=-1) + x_odd_blk.sum(dim=-1)  # [n_blk], includes factor 16

        s_hi_out = torch.empty((self.vocab_size,), dtype=torch.float32, device=x_eval.device)
        chunk = self.stage1_chunk_rows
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

        if mode == "v2":
            assert x_grp_norms is not None
            err_out = torch.matmul(self.rho_lo.to(torch.float32), x_grp_norms)
        else:
            x_linf = x_f32.abs().amax()
            err_out = self.rho_l1.to(torch.float32) * x_linf

        if self.fp16_activations:
            err_out = err_out + self.compute_fp16_activation_slack(x_f32)

        return s_hi_out, err_out, False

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
        q_hi_sub = unpack_q_hi_interleaved(self.q_hi_packed[rows]).to(torch.int16)
        q_exact = (16 * q_hi_sub + self.q_lo[rows].to(torch.int16)).to(torch.float32)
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
        """Stage 2 exact Q8_0 dot product for a single token ``x_blk_1d`` (``[n_blk, 32]``)."""
        if rows.numel() == 0:
            return torch.empty((0,), dtype=torch.float32, device=x_blk_1d.device)
        q_hi_sub = unpack_q_hi_interleaved(self.q_hi_packed[rows]).to(torch.int16)
        q_exact = (16 * q_hi_sub + self.q_lo[rows].to(torch.int16)).to(torch.float32)
        q_blk = q_exact.reshape(rows.numel(), self.n_blocks, Q8_BLOCK_SIZE)
        d_sub = self.d[rows].to(torch.float32)  # [S, n_blk]
        blk_dots = (q_blk * x_blk_1d.unsqueeze(0)).sum(dim=-1)  # [S, n_blk]
        return (blk_dots * d_sub).sum(dim=-1)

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
            extra={"stage2_eval_rows_per_token": stage2_rows_per_token},
        )

    @torch.no_grad()
    def argmax_exact(
        self,
        x: torch.Tensor,
        *,
        seed_k: Optional[int] = None,
        bound_mode: Optional[Literal["v2", "v1"]] = None,
        apply_softcap: bool = True,
    ) -> Tuple[torch.Tensor, torch.Tensor, BitPlaneStats]:
        """
        Computes exact greedy argmax over the lossless ``Q8_0`` vocabulary using 2-Stage
        Bit-Plane pruning with guaranteed first-index tie-breaking.

        Returns:
            ``(token_ids, best_logits, stats)`` matching ``x.shape[:-1]``.
        """
        if x.shape[-1] != self.hidden_size:
            raise ValueError(f"Expected last dim {self.hidden_size}, got {x.shape[-1]}")

        orig_shape = x.shape[:-1]
        x_2d = x.reshape(-1, self.hidden_size).to(device=self.q_hi_packed.device, dtype=torch.float32)
        B = x_2d.shape[0]
        eff_seed_k = min(self.vocab_size, max(1, int(self.seed_k if seed_k is None else seed_k)))
        eff_mode = self.bound_mode if bound_mode is None else bound_mode

        token_ids = torch.empty((B,), dtype=torch.long, device=x_2d.device)
        best_logits = torch.empty((B,), dtype=torch.float32, device=x_2d.device)
        survivors_per_token: List[int] = []
        stage2_rows_per_token: List[int] = []
        stage1_ms = 0.0
        stage2_ms = 0.0
        any_triton = False

        for b in range(B):
            xb = x_2d[b]
            xb_blk = xb.reshape(self.n_blocks, Q8_BLOCK_SIZE)

            t0 = time.perf_counter()
            s_hi, err, used_tri = self.stage1_screen(xb, bound_mode=eff_mode)
            any_triton = any_triton or used_tri
            # Conservative FP32 reassociation slack + user safety_eps
            margin = self.safety_eps + 1e-5 * (s_hi.abs() + err)
            ub = s_hi + err + margin

            # Pick top-seed_k rows by Stage-1 score to establish a tight exact lower bound
            if eff_seed_k >= self.vocab_size:
                seed_idx = torch.arange(self.vocab_size, device=x_2d.device, dtype=torch.long)
            else:
                seed_idx = torch.topk(s_hi, k=eff_seed_k, largest=True, sorted=False).indices
            t1 = time.perf_counter()
            stage1_ms += (t1 - t0) * 1000.0

            t2 = time.perf_counter()
            seed_exact = self._stage2_exact_rows_1d(xb_blk, seed_idx)
            best_exact = seed_exact.max()

            # Strict `<` pruning preserves exact first-index tie-breaking!
            # Rows with ub < best_exact are provably strictly below best_exact and pruned.
            pruned_mask = ub < best_exact
            surv_idx = torch.nonzero(~pruned_mask, as_tuple=False).squeeze(-1)
            if surv_idx.numel() == 0:
                # Defensive fallback (only possible on NaN inputs)
                surv_idx = seed_idx.sort().values

            # surv_idx is strictly ascending from torch.nonzero; evaluate exact Stage-2 on survivors
            surv_exact = self._stage2_exact_rows_1d(xb_blk, surv_idx)
            # torch.argmax returns the FIRST index attaining the maximum -> exact first-index tie-break
            best_local = int(torch.argmax(surv_exact).item())
            token_ids[b] = surv_idx[best_local]
            best_logits[b] = surv_exact[best_local]
            survivors_per_token.append(int(surv_idx.numel()))
            stage2_rows_per_token.append(int(torch.unique(torch.cat([seed_idx, surv_idx])).numel()))
            t3 = time.perf_counter()
            stage2_ms += (t3 - t2) * 1000.0

        if apply_softcap:
            best_logits = apply_logit_softcap(best_logits, self.softcap)

        stats = self._build_stats(
            batch_size=B,
            survivors_per_token=survivors_per_token,
            stage2_rows_per_token=stage2_rows_per_token,
            stage1_ms=stage1_ms,
            stage2_ms=stage2_ms,
            used_triton=any_triton,
            bound_mode=eff_mode,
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
        stage1_ms = 0.0
        stage2_ms = 0.0
        any_triton = False

        for b in range(B):
            xb = x_2d[b]
            xb_blk = xb.reshape(self.n_blocks, Q8_BLOCK_SIZE)

            t0 = time.perf_counter()
            s_hi, err, used_tri = self.stage1_screen(xb, bound_mode=eff_mode)
            any_triton = any_triton or used_tri
            margin = self.safety_eps + 1e-5 * (s_hi.abs() + err)
            ub = s_hi + err + margin

            if eff_seed_k >= self.vocab_size:
                seed_idx = torch.arange(self.vocab_size, device=x_2d.device, dtype=torch.long)
            else:
                seed_idx = torch.topk(s_hi, k=eff_seed_k, largest=True, sorted=False).indices
            t1 = time.perf_counter()
            stage1_ms += (t1 - t0) * 1000.0

            t2 = time.perf_counter()
            seed_exact = self._stage2_exact_rows_1d(xb_blk, seed_idx)
            # k-th largest exact score among distinct seed rows
            thresh_k = torch.topk(seed_exact, k=k, largest=True, sorted=True).values[-1]

            # Strict `<` keeps all rows tied at or above thresh_k -> exact top-k + first-index ties
            pruned_mask = ub < thresh_k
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
            stage2_ms += (t3 - t2) * 1000.0

        if apply_softcap:
            top_logits = apply_logit_softcap(top_logits, self.softcap)

        stats = self._build_stats(
            batch_size=B,
            survivors_per_token=survivors_per_token,
            stage2_rows_per_token=stage2_rows_per_token,
            stage1_ms=stage1_ms,
            stage2_ms=stage2_ms,
            used_triton=any_triton,
            bound_mode=eff_mode,
        )
        return (
            top_indices.reshape(*orig_shape, k),
            top_logits.reshape(*orig_shape, k),
            stats,
        )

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
    "apply_logit_softcap",
    "decompose_q8_nibbles",
    "fp32_to_fp16_round_up",
    "pack_q_hi_nibbles",
    "quantize_q8_0",
    "unpack_q_hi_interleaved",
    "unpack_q_hi_nibbles",
]
