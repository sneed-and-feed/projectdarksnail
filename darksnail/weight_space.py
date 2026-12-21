# SPDX-License-Identifier: CC0-1.0
"""
darksnail.weight_space: Weight-Space Programming Primitives for Project DarkSnail.

Provides two production-grade, zero-base-weight-copying weight-space compilers:

1. **Exact Inner-Product-Preserving Transforms for ``BitPlaneQ8LMHead``**:
   - ``BlockHadamardOrthogonalTransform``: fast structured orthogonal transform
     ``Q = diag(H_B) P diag(H_B) D_s`` (or ``diag(H_B) D_s`` when ``permute=False``) using
     normalized power-of-2 Sylvester Walsh-Hadamard blocks ``H_B`` (e.g. ``B = 256`` for
     Gemma 4's ``D = 5376 = 21 * 256``), deterministic Rademacher signs ``s in {-1, +1}^D``,
     and cross-block permutation ``P`` to spread channel outliers evenly across all ``Q8_0``
     32-element groups. Serialized footprint is ``< 50 KB`` even at ``D = 5376``.
   - ``RotatedBitPlaneQ8LMHead``: wraps ``BitPlaneQ8LMHead`` with:
       (a) exact vocabulary row mean-centering ``w_r - mu`` with exact scalar shift
           restoration ``c(x) = <mu, x>`` prior to Gemma 4 logit softcapping,
       (b) orthogonal rotation (``"block_hadamard"``, ``"dense_qr"``, or ``"mean_only"``),
       (c) optional exact ``float32`` top-``r`` PCA cone split (``pca_rank``),
       (d) delta-only ``.safetensors`` serialization of transform metadata (never saving full
           base weights).

2. **Hook-to-Weight Folding (Zero-Overhead Weight-Space Compilation)**:
   - ``fold_orthogonal_steering_into_linear``: compiles a stationary ``SphericalLieSteeringHook``
     skew-symmetric ``so(M)`` generator via exact matrix exponential ``exp(dt * steps * A)`` or
     exact Cayley transform ``((I - dt/2 A)^{-1}(I + dt/2 A))^{steps}`` directly into
     ``nn.Linear.weight`` (and ``bias`` when ``side == "output"``), returning a reversible
     ``WeightFoldHandle``.
   - ``fold_cone_debias_into_linear``: compiles a stationary ``AllButTheTopGramHook`` orthogonal
     projector ``P_perp = I - V_k^T V_k`` directly into ``nn.Linear.weight`` (and ``bias`` when
     ``side == "output"``).
   - Both folders enforce a strict Gemma 4 ``attention_k_eq_v`` guard: mutating a shared
     ``k_proj`` weight raises ``ValueError`` unless ``allow_k_eq_v_mutation=True`` is passed
     explicitly.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import math
from pathlib import Path
import time
from typing import Any, Dict, List, Literal, Optional, Tuple, Union

from safetensors import safe_open
from safetensors.torch import save_file as safetensors_save_file
import torch
import torch.nn as nn

from .bitplane_lmhead import (
    BitPlaneQ8LMHead,
    BitPlaneStats,
    GEMMA4_DEFAULT_SOFTCAP,
    Q8_BLOCK_SIZE,
    apply_logit_softcap,
    quantize_q8_0,
)


TransformMode = Literal["block_hadamard", "dense_qr", "mean_only"]
FoldSide = Literal["output", "input"]
RotationMethod = Literal["expm", "cayley"]

_HADAMARD_CACHE: Dict[Tuple[int, torch.dtype], torch.Tensor] = {}


def _largest_pow2_divisor(dim: int, max_block_size: int = 256) -> int:
    """Returns the largest power-of-2 divisor of ``dim`` that is ``<= max_block_size``."""
    d = int(dim)
    cap_in = int(max_block_size)
    if d <= 0:
        raise ValueError(f"dim must be positive, got {d}")
    if cap_in <= 0:
        raise ValueError(f"max_block_size must be positive, got {cap_in}")
    p2_div = d & -d
    cap_p2 = 1
    while (cap_p2 << 1) <= cap_in:
        cap_p2 <<= 1
    return min(p2_div, cap_p2)


def _get_normalized_hadamard_matrix(
    block_size: int,
    *,
    dtype: torch.dtype = torch.float32,
    device: Optional[torch.device] = None,
) -> torch.Tensor:
    """
    Constructs and caches the exact symmetric orthogonal Sylvester Walsh-Hadamard matrix
    ``H_B`` of shape ``[B, B]`` satisfying ``H_B^T = H_B`` and ``H_B^T H_B = I_B``.
    """
    B = int(block_size)
    if B <= 0 or (B & (B - 1)) != 0:
        raise ValueError(f"block_size must be a positive power of 2, got {B}")
    cache_key = (B, dtype)
    h_cpu = _HADAMARD_CACHE.get(cache_key)
    if h_cpu is None:
        h = torch.ones((1, 1), dtype=torch.float64)
        while h.shape[0] < B:
            top = torch.cat([h, h], dim=1)
            bot = torch.cat([h, -h], dim=1)
            h = torch.cat([top, bot], dim=0)
        h = (h / math.sqrt(float(B))).to(dtype=dtype).contiguous()
        _HADAMARD_CACHE[cache_key] = h
        h_cpu = h
    if device is not None and h_cpu.device != device:
        return h_cpu.to(device=device)
    return h_cpu


def _apply_block_hadamard(x: torch.Tensor, block_size: int) -> torch.Tensor:
    """
    Applies block-diagonal normalized Walsh-Hadamard ``diag(H_B)`` along the last axis of ``x``.
    Uses BLAS-backed Sylvester blocks for ``B <= 1024`` and vectorized butterfly FWHT for larger ``B``.
    """
    B = int(block_size)
    if B == 1:
        return x
    orig_shape = x.shape
    D = orig_shape[-1]
    if D % B != 0:
        raise ValueError(f"Last dimension D={D} is not divisible by block_size={B}")
    n_blocks = D // B

    if B <= 1024:
        h_mat = _get_normalized_hadamard_matrix(B, dtype=x.dtype, device=x.device)
        y = x.reshape(-1, n_blocks, B)
        y = torch.matmul(y, h_mat)
        return y.reshape(orig_shape)

    # Vectorized butterfly Fast Walsh-Hadamard Transform for large power-of-2 block sizes
    y = x.reshape(-1, n_blocks, B)
    step = 1
    while step < B:
        y = y.reshape(-1, n_blocks, B // (2 * step), 2, step)
        a = y[..., 0, :]
        b = y[..., 1, :]
        y = torch.stack([a + b, a - b], dim=-2).reshape(-1, n_blocks, B)
        step <<= 1
    y = y * (1.0 / math.sqrt(float(B)))
    return y.reshape(orig_shape)


def _build_dense_haar_orthogonal(
    dim: int,
    *,
    seed: int = 20260404,
    dtype: torch.dtype = torch.float32,
    device: Optional[torch.device] = None,
) -> torch.Tensor:
    """Constructs a deterministic Haar-distributed orthogonal matrix ``Q in O(dim)`` via QR."""
    D = int(dim)
    if D <= 0:
        raise ValueError(f"dim must be positive, got {D}")
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(int(seed))
        g = torch.randn((D, D), dtype=torch.float64)
    q, r = torch.linalg.qr(g, mode="reduced")
    diag_sign = torch.sgn(torch.diagonal(r))
    diag_sign = torch.where(diag_sign == 0.0, torch.ones_like(diag_sign), diag_sign)
    q = (q * diag_sign.unsqueeze(0)).to(dtype=dtype).contiguous()
    if device is not None and q.device != device:
        q = q.to(device=device)
    return q


def _compute_top_right_pcs(
    w_centered: torch.Tensor,
    rank: int,
    *,
    seed: int = 20260404,
    n_iter: int = 4,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Computes the top-``rank`` orthonormal right singular vectors ``V_r`` (``[r, D]``)
    and exact row projections ``C_r = W_centered @ V_r^T`` (``[V, r]``) deterministically.
    """
    V, D = w_centered.shape
    r = int(rank)
    if r <= 0:
        raise ValueError(f"rank must be positive, got {r}")
    if r > min(V, D):
        raise ValueError(f"pca_rank={r} exceeds min(V={V}, D={D})")

    w_f32 = w_centered.detach().to(torch.float32)
    if min(V, D) <= 256 and V <= 4096:
        _, _, vh = torch.linalg.svd(w_f32.to(torch.float64), full_matrices=False)
        v_r = vh[:r].to(torch.float32).contiguous()
    elif D <= 1024:
        gram = torch.matmul(w_f32.t(), w_f32).to(torch.float64)
        _, eigvecs = torch.linalg.eigh(gram)
        v_r = eigvecs[:, -r:].flip(dims=[-1]).t().to(torch.float32).contiguous()
    else:
        oversample = min(8, min(V, D) - r)
        q_dim = r + oversample
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(int(seed) + 17)
            omega = torch.randn((D, q_dim), dtype=torch.float32, device=w_f32.device)
        y = torch.matmul(w_f32, omega)
        q_mat, _ = torch.linalg.qr(y, mode="reduced")
        for _ in range(max(1, int(n_iter))):
            z = torch.matmul(w_f32.t(), q_mat)
            z, _ = torch.linalg.qr(z, mode="reduced")
            y = torch.matmul(w_f32, z)
            q_mat, _ = torch.linalg.qr(y, mode="reduced")
        b_mat = torch.matmul(q_mat.t(), w_f32)
        _, _, vh = torch.linalg.svd(b_mat.to(torch.float64), full_matrices=False)
        v_r = vh[:r].to(torch.float32).contiguous()

    # Re-orthonormalize rows of V_r in float64 for exactness
    q_orth, _ = torch.linalg.qr(v_r.t().to(torch.float64), mode="reduced")
    v_r = q_orth.t().to(dtype=torch.float32, device=w_f32.device).contiguous()
    c_r = torch.matmul(w_f32, v_r.t()).contiguous()
    return v_r, c_r


# ============================================================================
# 1. BlockHadamardOrthogonalTransform
# ============================================================================


class BlockHadamardOrthogonalTransform(nn.Module):
    """
    Fast structured orthogonal transform ``Q in O(D)`` built from power-of-2 normalized
    Walsh-Hadamard blocks, deterministic seeded Rademacher signs, and optional cross-block
    permutation:

    - When ``permute=False``:
        ``Q = diag(H_B) D_s``
    - When ``permute=True`` and ``D == B``:
        ``Q = P diag(H_B) D_s``
    - When ``permute=True`` and ``D > B`` (default ``double_hadamard=True``):
        ``Q = diag(H_B) P diag(H_B) D_s``
      which spreads any single outlier channel evenly across all ``D / B`` blocks and all
      ``Q8_0`` 32-element quantization groups while storing ONLY the 1D ``signs`` and ``perm``
      vectors (``< 27 KB`` serialized at Gemma 4's ``D = 5376``).
    """

    def __init__(
        self,
        dim: int,
        *,
        max_block_size: int = 256,
        seed: int = 20260404,
        permute: bool = True,
        double_hadamard: Optional[bool] = None,
        signs: Optional[torch.Tensor] = None,
        perm: Optional[torch.Tensor] = None,
    ) -> None:
        super().__init__()
        self.dim: int = int(dim)
        self.max_block_size: int = int(max_block_size)
        self.block_size: int = _largest_pow2_divisor(self.dim, self.max_block_size)
        self.n_blocks: int = self.dim // self.block_size
        self.seed: int = int(seed)
        self.permute: bool = bool(permute)
        if double_hadamard is None:
            self.double_hadamard: bool = bool(self.permute and (self.dim > self.block_size))
        else:
            self.double_hadamard = bool(double_hadamard and self.permute)

        if signs is not None:
            s_i8 = signs.detach().to(torch.int8).reshape(-1).contiguous()
            if s_i8.shape != (self.dim,):
                raise ValueError(f"signs must have shape ({self.dim},), got {tuple(s_i8.shape)}")
            if not bool(torch.all((s_i8 == 1) | (s_i8 == -1)).item()):
                raise ValueError("signs must contain only Rademacher values in {-1, +1}")
        else:
            with torch.random.fork_rng(devices=[]):
                torch.manual_seed(self.seed)
                bits = torch.randint(0, 2, (self.dim,), dtype=torch.int8)
                s_i8 = (bits * 2 - 1).to(torch.int8).contiguous()

        self.register_buffer("signs", s_i8)

        if self.permute:
            if perm is not None:
                p_i32 = perm.detach().to(torch.int32).reshape(-1).contiguous()
                if p_i32.shape != (self.dim,):
                    raise ValueError(f"perm must have shape ({self.dim},), got {tuple(p_i32.shape)}")
                sorted_p = torch.sort(p_i32.to(torch.long)).values
                expected = torch.arange(self.dim, dtype=torch.long, device=p_i32.device)
                if not bool(torch.equal(sorted_p, expected)):
                    raise ValueError("perm must be a valid permutation of 0..dim-1")
            else:
                with torch.random.fork_rng(devices=[]):
                    torch.manual_seed(self.seed + 1)
                    p_i32 = torch.randperm(self.dim, dtype=torch.int32).contiguous()

            inv_p = torch.empty_like(p_i32)
            inv_p[p_i32.to(torch.long)] = torch.arange(self.dim, dtype=torch.int32, device=p_i32.device)
            self.register_buffer("perm", p_i32)
            self.register_buffer("inv_perm", inv_p, persistent=False)
        else:
            self.register_buffer("perm", None)
            self.register_buffer("inv_perm", None, persistent=False)

    @property
    def serialized_nbytes(self) -> int:
        """Exact byte size of the 1D ``signs`` (int8) and optional ``perm`` (int32) vectors."""
        total = int(self.signs.numel() * self.signs.element_size())
        if self.perm is not None:
            total += int(self.perm.numel() * self.perm.element_size())
        return total

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Applies the orthogonal transform ``x' = Q x`` along the last dimension."""
        if x.shape[-1] != self.dim:
            raise ValueError(f"Expected last dim {self.dim}, got {x.shape[-1]}")
        orig_dtype = x.dtype
        work_dtype = torch.float64 if orig_dtype == torch.float64 else torch.float32
        y = x.to(dtype=work_dtype)
        y = y * self.signs.to(device=y.device, dtype=work_dtype)
        y = _apply_block_hadamard(y, self.block_size)
        if self.permute:
            assert self.perm is not None
            y = y.index_select(-1, self.perm.to(device=y.device, dtype=torch.long))
            if self.double_hadamard:
                y = _apply_block_hadamard(y, self.block_size)
        return y.to(dtype=orig_dtype) if orig_dtype.is_floating_point else y

    def inverse(self, y: torch.Tensor) -> torch.Tensor:
        """Applies the exact inverse / transpose transform ``x = Q^T y`` along the last dimension."""
        if y.shape[-1] != self.dim:
            raise ValueError(f"Expected last dim {self.dim}, got {y.shape[-1]}")
        orig_dtype = y.dtype
        work_dtype = torch.float64 if orig_dtype == torch.float64 else torch.float32
        x = y.to(dtype=work_dtype)
        if self.permute:
            assert self.inv_perm is not None
            if self.double_hadamard:
                x = _apply_block_hadamard(x, self.block_size)
            x = x.index_select(-1, self.inv_perm.to(device=x.device, dtype=torch.long))
        x = _apply_block_hadamard(x, self.block_size)
        x = x * self.signs.to(device=x.device, dtype=work_dtype)
        return x.to(dtype=orig_dtype) if orig_dtype.is_floating_point else x

    def transform_weight(self, weight: torch.Tensor) -> torch.Tensor:
        """
        Transforms row-major weight matrix ``W`` (``[V, D]``) into ``W' = W Q^T`` so that
        each row satisfies ``w'_r = Q w_r`` and ``(W Q^T)(Q x) = W x`` identically.
        """
        if weight.shape[-1] != self.dim:
            raise ValueError(f"Expected weight last dim {self.dim}, got {weight.shape[-1]}")
        return self.forward(weight)

    def inverse_transform_weight(self, weight_rot: torch.Tensor) -> torch.Tensor:
        """Inverts ``W' = W Q^T`` back to ``W = W' Q``."""
        if weight_rot.shape[-1] != self.dim:
            raise ValueError(f"Expected weight_rot last dim {self.dim}, got {weight_rot.shape[-1]}")
        return self.inverse(weight_rot)

    def as_dense_matrix(
        self,
        *,
        dtype: torch.dtype = torch.float32,
        device: Optional[torch.device] = None,
    ) -> torch.Tensor:
        """Materializes the explicit ``[D, D]`` matrix ``Q`` such that ``forward(x) == x @ Q.T``."""
        dev = device if device is not None else self.signs.device
        eye = torch.eye(self.dim, dtype=dtype, device=dev)
        # forward(I) has row i equal to (Q e_i)^T, so forward(I) == Q^T -> transpose gives Q.
        return self.forward(eye).t().contiguous()

    @torch.no_grad()
    def verify_orthogonality(
        self,
        *,
        tol: float = 1e-5,
        exact_dense: Optional[bool] = None,
        num_probes: int = 32,
    ) -> Dict[str, Any]:
        """
        Verifies ``||Q^T Q - I||_F <= tol`` (exact dense matrix check when ``D <= 1024`` or
        ``exact_dense=True``; certified block-operator + probe check for large ``D`` like ``5376``).
        """
        use_dense = (self.dim <= 1024) if exact_dense is None else bool(exact_dense)
        dev = self.signs.device

        if use_dense:
            q_mat = self.as_dense_matrix(dtype=torch.float32, device=dev)
            gram = torch.matmul(q_mat.t(), q_mat)
            diff = gram - torch.eye(self.dim, dtype=torch.float32, device=dev)
            frob_err = float(torch.linalg.norm(diff, ord="fro").item())
            max_err = float(diff.abs().max().item())
        else:
            # Structural certificate: Q = diag(H_B) [P diag(H_B)] D_s.
            # Check H_B orthogonality directly, sign unit magnitude, permutation bijection,
            # and randomized probe round-trip error.
            h_b = _get_normalized_hadamard_matrix(self.block_size, dtype=torch.float32, device=dev)
            h_diff = torch.matmul(h_b.t(), h_b) - torch.eye(self.block_size, dtype=torch.float32, device=dev)
            h_frob = float(torch.linalg.norm(h_diff, ord="fro").item())
            mult = 2.0 if self.double_hadamard else 1.0
            frob_err = mult * math.sqrt(float(self.n_blocks)) * h_frob
            max_err = mult * float(h_diff.abs().max().item())

        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(self.seed + 99)
            probes = torch.randn((max(2, int(num_probes)), self.dim), dtype=torch.float32, device=dev)
        y = self.forward(probes)
        x_rec = self.inverse(y)
        roundtrip_err = float((x_rec - probes).abs().max().item())
        dot_orig = torch.matmul(probes, probes.t())
        dot_rot = torch.matmul(y, y.t())
        dot_err = float((dot_rot - dot_orig).abs().max().item())

        return {
            "dim": self.dim,
            "block_size": self.block_size,
            "n_blocks": self.n_blocks,
            "frobenius_error": frob_err,
            "max_entry_error": max_err,
            "roundtrip_max_error": roundtrip_err,
            "inner_product_max_error": dot_err,
            "passed": bool(frob_err <= float(tol) and roundtrip_err <= float(tol)),
            "exact_dense": use_dense,
        }


# ============================================================================
# 2. RotatedBitPlaneQ8LMHead
# ============================================================================


class RotatedBitPlaneQ8LMHead(nn.Module):
    """
    Exact Inner-Product-Preserving Wrapper around ``BitPlaneQ8LMHead``.

    Solves the anisotropic / outlier-channel Stage-1 pruning bottleneck on real LLM vocabulary
    heads (such as Gemma 4's ``[262144, 5376]`` tied embeddings) without mutating the tied
    input embedding table:
      1. **Row Mean-Centering**: subtracts ``mu = (1/V) sum_r w_r`` prior to quantization and
         restores the exact constant shift ``c(x) = <mu, x>`` to winning logits before
         ``softcap``.
      2. **Orthogonal Rotation**: applies ``BlockHadamardOrthogonalTransform`` (``< 50 KB``),
         ``dense_qr``, or ``mean_only`` (identity) to spread channel outliers across ``Q8_0``
         groups and tighten ``rho_lo``.
      3. **Optional Top-r PCA Cone Split**: evaluates the top-``pca_rank`` shared vocabulary
         cone directions in exact ``float32`` while quantizing only the well-conditioned residual
         into ``BitPlaneQ8LMHead``.
    """

    def __init__(
        self,
        head: BitPlaneQ8LMHead,
        *,
        transform_mode: TransformMode = "block_hadamard",
        block_transform: Optional[BlockHadamardOrthogonalTransform] = None,
        dense_q: Optional[torch.Tensor] = None,
        row_mean: Optional[torch.Tensor] = None,
        pca_basis: Optional[torch.Tensor] = None,
        pca_coeffs: Optional[torch.Tensor] = None,
        softcap: Optional[float] = GEMMA4_DEFAULT_SOFTCAP,
        seed: int = 20260404,
    ) -> None:
        super().__init__()
        if transform_mode not in ("block_hadamard", "dense_qr", "mean_only"):
            raise ValueError(
                f"transform_mode must be 'block_hadamard', 'dense_qr', or 'mean_only', got {transform_mode!r}"
            )
        if transform_mode == "block_hadamard" and block_transform is None:
            raise ValueError("block_transform must be provided when transform_mode == 'block_hadamard'")
        if transform_mode == "dense_qr" and dense_q is None:
            raise ValueError("dense_q must be provided when transform_mode == 'dense_qr'")

        self.head: BitPlaneQ8LMHead = head
        self.vocab_size: int = head.vocab_size
        self.hidden_size: int = head.hidden_size
        self.hi_bits: Literal[4, 5] = head.hi_bits
        self.transform_mode: TransformMode = transform_mode
        self.mean_centered: bool = row_mean is not None
        self.pca_rank: int = int(pca_basis.shape[0]) if pca_basis is not None else 0
        self.softcap: Optional[float] = None if softcap is None else float(softcap)
        self.seed: int = int(seed)

        self.block_transform: Optional[BlockHadamardOrthogonalTransform] = block_transform
        self.register_buffer(
            "dense_q", dense_q.detach().to(torch.float32).contiguous() if dense_q is not None else None
        )
        self.register_buffer(
            "row_mean", row_mean.detach().to(torch.float32).reshape(self.hidden_size).contiguous()
            if row_mean is not None
            else None,
        )
        if pca_basis is not None and pca_coeffs is not None:
            self.register_buffer("pca_basis", pca_basis.detach().to(torch.float32).contiguous())
            self.register_buffer("pca_coeffs", pca_coeffs.detach().to(torch.float32).contiguous())
        else:
            self.register_buffer("pca_basis", None)
            self.register_buffer("pca_coeffs", None)

    @property
    def transform_bytes(self) -> int:
        """Serialized byte footprint of the transform metadata (excluding base Q8_0 head)."""
        total = 0
        if self.row_mean is not None:
            total += int(self.row_mean.numel() * self.row_mean.element_size())
        if self.transform_mode == "block_hadamard" and self.block_transform is not None:
            total += self.block_transform.serialized_nbytes
        elif self.transform_mode == "dense_qr" and self.dense_q is not None:
            total += int(self.dense_q.numel() * self.dense_q.element_size())
        if self.pca_basis is not None:
            total += int(self.pca_basis.numel() * self.pca_basis.element_size())
        if self.pca_coeffs is not None:
            total += int(self.pca_coeffs.numel() * self.pca_coeffs.element_size())
        return total

    def transform_input(self, x: torch.Tensor) -> torch.Tensor:
        """Maps activation vector(s) ``x`` into the rotated space ``x' = Q x``."""
        x_f32 = x.to(device=self.head.d.device, dtype=torch.float32)
        if self.transform_mode == "block_hadamard":
            assert self.block_transform is not None
            return self.block_transform(x_f32)
        if self.transform_mode == "dense_qr":
            assert self.dense_q is not None
            return torch.matmul(x_f32, self.dense_q.t())
        return x_f32

    def _compute_mean_shift(self, x_2d: torch.Tensor) -> torch.Tensor:
        """Computes exact constant scalar shift ``c(x) = <mu, x>`` per token (shape ``[B]``)."""
        if self.row_mean is None:
            return torch.zeros((x_2d.shape[0],), dtype=torch.float32, device=x_2d.device)
        return torch.matmul(x_2d, self.row_mean.to(device=x_2d.device, dtype=torch.float32))

    def _compute_pca_scores_1d(self, x_1d: torch.Tensor) -> Optional[torch.Tensor]:
        """Computes exact rank-``r`` PCA logit contribution ``C_r (V_r x)`` of shape ``[V]``."""
        if self.pca_basis is None or self.pca_coeffs is None:
            return None
        proj = torch.matmul(self.pca_basis.to(device=x_1d.device, dtype=torch.float32), x_1d)
        return torch.matmul(self.pca_coeffs.to(device=x_1d.device, dtype=torch.float32), proj)

    @classmethod
    def from_weight(
        cls,
        weight: torch.Tensor,
        *,
        transform_mode: TransformMode = "block_hadamard",
        mean_center: bool = True,
        pca_rank: int = 0,
        max_block_size: int = 256,
        permute: bool = True,
        double_hadamard: Optional[bool] = None,
        seed: int = 20260404,
        group_size: int = 256,
        softcap: Optional[float] = GEMMA4_DEFAULT_SOFTCAP,
        seed_k: int = 64,
        safety_eps: float = 1e-5,
        bound_mode: Literal["v2", "v1"] = "v2",
        fp16_activations: bool = False,
        stage1_chunk_rows: int = 4096,
        hi_bits: Literal[4, 5] = 4,
        precomputed_transform: Optional[Dict[str, Any]] = None,
    ) -> "RotatedBitPlaneQ8LMHead":
        """
        Constructs a ``RotatedBitPlaneQ8LMHead`` from a 2D weight tensor ``[V, D]`` without
        mutating the caller's ``weight`` tensor.
        """
        if weight.dim() != 2:
            raise ValueError(f"Expected 2D weight [V, D], got shape {tuple(weight.shape)}")
        V, D = weight.shape
        if D % Q8_BLOCK_SIZE != 0:
            raise ValueError(f"Hidden dim D={D} must be divisible by {Q8_BLOCK_SIZE}")
        if transform_mode not in ("block_hadamard", "dense_qr", "mean_only"):
            raise ValueError(f"Unsupported transform_mode={transform_mode!r}")

        w_work = weight.detach().to(torch.float32)

        # 1. Row mean-centering (never mutates original weight)
        row_mean: Optional[torch.Tensor] = None
        if precomputed_transform is not None and "row_mean" in precomputed_transform:
            row_mean = precomputed_transform["row_mean"].to(device=w_work.device, dtype=torch.float32)
            w_work = w_work - row_mean.unsqueeze(0)
        elif mean_center:
            row_mean = w_work.mean(dim=0, dtype=torch.float64).to(torch.float32)
            w_work = w_work - row_mean.unsqueeze(0)

        # 2. Optional exact float32 top-r PCA cone split
        pca_basis: Optional[torch.Tensor] = None
        pca_coeffs: Optional[torch.Tensor] = None
        if precomputed_transform is not None and "pca_basis" in precomputed_transform:
            pca_basis = precomputed_transform["pca_basis"].to(device=w_work.device, dtype=torch.float32)
            if "pca_coeffs" in precomputed_transform:
                pca_coeffs = precomputed_transform["pca_coeffs"].to(device=w_work.device, dtype=torch.float32)
            else:
                pca_coeffs = torch.matmul(w_work, pca_basis.t()).contiguous()
            w_work = w_work - torch.matmul(pca_coeffs, pca_basis)
        elif int(pca_rank) > 0:
            pca_basis, pca_coeffs = _compute_top_right_pcs(w_work, int(pca_rank), seed=seed)
            w_work = w_work - torch.matmul(pca_coeffs, pca_basis)

        # 3. Orthogonal rotation W' = W_res Q^T
        block_transform: Optional[BlockHadamardOrthogonalTransform] = None
        dense_q: Optional[torch.Tensor] = None
        if transform_mode == "block_hadamard":
            if precomputed_transform is not None and "signs" in precomputed_transform:
                block_transform = BlockHadamardOrthogonalTransform(
                    dim=D,
                    max_block_size=max_block_size,
                    seed=seed,
                    permute=permute,
                    double_hadamard=double_hadamard,
                    signs=precomputed_transform["signs"],
                    perm=precomputed_transform.get("perm"),
                ).to(w_work.device)
            else:
                block_transform = BlockHadamardOrthogonalTransform(
                    dim=D,
                    max_block_size=max_block_size,
                    seed=seed,
                    permute=permute,
                    double_hadamard=double_hadamard,
                ).to(w_work.device)
            w_rot = block_transform.transform_weight(w_work)
            del w_work
        elif transform_mode == "dense_qr":
            if precomputed_transform is not None and "dense_q" in precomputed_transform:
                dense_q = precomputed_transform["dense_q"].to(device=w_work.device, dtype=torch.float32)
            else:
                dense_q = _build_dense_haar_orthogonal(D, seed=seed, dtype=torch.float32, device=w_work.device)
            w_rot = torch.matmul(w_work, dense_q.t())
            del w_work
        else:
            w_rot = w_work

        q, d = quantize_q8_0(w_rot)
        del w_rot
        if q.is_cuda:
            torch.cuda.empty_cache()
        head = BitPlaneQ8LMHead.from_q8_0(
            q=q,
            d=d,
            group_size=group_size,
            softcap=None,  # softcap applied after restoring <mu, x> and PCA term
            seed_k=seed_k,
            safety_eps=safety_eps,
            bound_mode=bound_mode,
            fp16_activations=fp16_activations,
            stage1_chunk_rows=stage1_chunk_rows,
            hi_bits=hi_bits,
        )
        del q, d
        return cls(
            head=head,
            transform_mode=transform_mode,
            block_transform=block_transform,
            dense_q=dense_q,
            row_mean=row_mean,
            pca_basis=pca_basis,
            pca_coeffs=pca_coeffs,
            softcap=softcap,
            seed=seed,
        )

    @classmethod
    def from_linear(
        cls,
        linear: nn.Linear,
        *,
        hi_bits: Literal[4, 5] = 4,
        **kwargs: Any,
    ) -> "RotatedBitPlaneQ8LMHead":
        """Constructs a ``RotatedBitPlaneQ8LMHead`` from a bias-free ``nn.Linear`` without mutating it."""
        if not isinstance(linear, nn.Linear):
            raise TypeError(f"Expected nn.Linear, got {type(linear).__name__}")
        if linear.bias is not None:
            raise ValueError("RotatedBitPlaneQ8LMHead requires bias=False nn.Linear")
        return cls.from_weight(linear.weight.detach(), hi_bits=hi_bits, **kwargs)

    @torch.no_grad()
    def forward_dense_q8(
        self,
        x: torch.Tensor,
        *,
        apply_softcap: bool = True,
    ) -> torch.Tensor:
        """
        Reference exact dense Q8_0 logits of the rotated/centered/PCA-split representation:
          ``z_r(x) = <w'_{res,q8,r}, Q x> + (C_r (V_r x))_r + <mu, x>``
        followed by optional ``softcap``.
        """
        orig_shape = x.shape[:-1]
        x_2d = x.reshape(-1, self.hidden_size).to(device=self.head.d.device, dtype=torch.float32)
        x_rot = self.transform_input(x_2d)
        logits = self.head.forward_dense_q8(x_rot, apply_softcap=False)
        if self.pca_basis is not None and self.pca_coeffs is not None:
            proj = torch.matmul(x_2d, self.pca_basis.t())  # [B, r]
            logits = logits + torch.matmul(proj, self.pca_coeffs.t())
        if self.row_mean is not None:
            shift = self._compute_mean_shift(x_2d)  # [B]
            logits = logits + shift.unsqueeze(-1)
        if apply_softcap:
            logits = apply_logit_softcap(logits, self.softcap)
        return logits.reshape(*orig_shape, self.vocab_size)

    def _annotate_stats(
        self,
        stats: BitPlaneStats,
        *,
        extra_stage1_bytes: int = 0,
    ) -> BitPlaneStats:
        stats.softcap = self.softcap
        if extra_stage1_bytes > 0:
            stats.stage1_bytes_per_token += int(extra_stage1_bytes)
            stats.dram_reduction_ratio = float(stats.full_q8_total_bytes) / max(
                1.0, float(stats.stage1_bytes_per_token) + float(stats.stage2_bytes_avg_per_token)
            )
        stats.extra.update(
            {
                "transform_mode": self.transform_mode,
                "mean_centered": self.mean_centered,
                "pca_rank": self.pca_rank,
                "transform_bytes": self.transform_bytes,
                "hi_bits": int(self.head.hi_bits),
            }
        )
        return stats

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
        Computes 100% exact first-index greedy argmax over the rotated Q8_0 vocabulary,
        restoring exact ``<mu, x>`` and optional rank-``r`` PCA terms prior to ``softcap``.
        Uses zero-loop batched Stage-2 GPU kernels and exact GPU first-index tie-breaking.
        """
        if x.shape[-1] != self.hidden_size:
            raise ValueError(f"Expected last dim {self.hidden_size}, got {x.shape[-1]}")

        orig_shape = x.shape[:-1]
        x_2d = x.reshape(-1, self.hidden_size).to(device=self.head.d.device, dtype=torch.float32)
        B = x_2d.shape[0]
        dev = x_2d.device
        x_rot = self.transform_input(x_2d)
        mean_shift = self._compute_mean_shift(x_2d)

        # Fast path when pca_rank == 0: row shift <mu, x> is constant across V
        if self.pca_rank == 0:
            token_ids, best_logits, stats = self.head.argmax_exact(
                x_rot,
                seed_k=seed_k,
                bound_mode=bound_mode,
                apply_softcap=False,
                collect_stats=collect_stats,
            )
            best_logits = best_logits + mean_shift
            if apply_softcap:
                best_logits = apply_logit_softcap(best_logits, self.softcap)
            stats = self._annotate_stats(stats)
            return token_ids.reshape(orig_shape), best_logits.reshape(orig_shape), stats

        # General path with exact float32 PCA split (zero Python loops, batched GPU Stage-2!)
        eff_seed_k = min(self.vocab_size, max(1, int(self.head.seed_k if seed_k is None else seed_k)))
        eff_mode = self.head.bound_mode if bound_mode is None else bound_mode
        pca_bytes = int(self.pca_coeffs.numel() * self.pca_coeffs.element_size()) if self.pca_coeffs is not None else 0

        if B == 0:
            stats = self.head._build_stats(
                batch_size=0,
                survivors_per_token=[],
                stage2_rows_per_token=[],
                stage1_ms=0.0,
                stage2_ms=0.0,
                used_triton=False,
                bound_mode=eff_mode,
                use_tensorcore_stage1=False,
            )
            stats = self._annotate_stats(stats, extra_stage1_bytes=pca_bytes)
            return (
                torch.empty(orig_shape, dtype=torch.long, device=dev),
                torch.empty(orig_shape, dtype=torch.float32, device=dev),
                stats,
            )

        t0 = time.perf_counter()
        s_hi_2d, err_2d, used_tri, used_tc = self.head._stage1_screen_batch_impl(
            x_rot, bound_mode=eff_mode
        )
        assert self.pca_basis is not None and self.pca_coeffs is not None
        s_pca_2d = torch.matmul(torch.matmul(x_2d, self.pca_basis.t()), self.pca_coeffs.t())
        s_hi_tot_2d = s_hi_2d + s_pca_2d
        margin_2d = self.head.safety_eps + 1e-5 * (s_hi_tot_2d.abs() + s_pca_2d.abs() + err_2d)
        ub_2d = s_hi_tot_2d + err_2d + margin_2d
        if eff_seed_k >= self.vocab_size:
            seed_idx_2d = (
                torch.arange(self.vocab_size, device=dev, dtype=torch.long)
                .unsqueeze(0)
                .expand(B, self.vocab_size)
            )
        else:
            seed_idx_2d = torch.topk(
                s_hi_tot_2d, k=eff_seed_k, dim=-1, largest=True, sorted=False
            ).indices
        t1 = time.perf_counter()
        stage1_ms = (t1 - t0) * 1000.0

        t2 = time.perf_counter()
        x_blk_3d = x_rot.reshape(B, self.head.n_blocks, Q8_BLOCK_SIZE)

        if B == 1:
            seed_idx = seed_idx_2d[0]
            s_pca_1d = s_pca_2d[0]
            seed_exact = self.head._stage2_exact_rows_1d(x_blk_3d[0], seed_idx) + s_pca_1d[seed_idx]
            best_exact = seed_exact.max()
            surv_mask_1d = ~(ub_2d[0] < best_exact)
            r_idx = torch.nonzero(surv_mask_1d, as_tuple=False).squeeze(-1)
            if r_idx.numel() == 0:
                r_idx = seed_idx.sort().values
            surv_exact = self.head._stage2_exact_rows_1d(x_blk_3d[0], r_idx) + s_pca_1d[r_idx]
            best_local = torch.argmax(surv_exact)
            token_ids = r_idx[best_local].unsqueeze(0)
            best_logits = (surv_exact[best_local] + mean_shift[0]).unsqueeze(0)
            b_idx = torch.zeros_like(r_idx)
            surv_mask = surv_mask_1d.unsqueeze(0)
        else:
            seed_b_idx = (
                torch.arange(B, device=dev, dtype=torch.int32)
                .unsqueeze(1)
                .expand(B, eff_seed_k)
                .reshape(-1)
            )
            seed_r_idx = seed_idx_2d.to(torch.int32).reshape(-1)
            seed_exact_2d = (
                self.head._stage2_exact_pairs_batch(x_blk_3d, seed_b_idx, seed_r_idx).reshape(B, eff_seed_k)
                + s_pca_2d.gather(1, seed_idx_2d)
            )
            best_exact = seed_exact_2d.max(dim=-1).values

            surv_mask = ~(ub_2d < best_exact.unsqueeze(1))
            empty_b = ~surv_mask.any(dim=1)
            surv_mask.scatter_(
                1,
                seed_idx_2d,
                surv_mask.gather(1, seed_idx_2d) | empty_b.unsqueeze(1),
            )
            nz = torch.nonzero(surv_mask, as_tuple=False)
            b_idx = nz[:, 0]
            r_idx = nz[:, 1]

            surv_exact = (
                self.head._stage2_exact_pairs_batch(x_blk_3d, b_idx, r_idx)
                + s_pca_2d[b_idx, r_idx]
            )
            max_per_b = torch.full((B,), -float("inf"), device=dev, dtype=torch.float32)
            max_per_b.scatter_reduce_(0, b_idx, surv_exact, reduce="amax", include_self=True)
            is_max = surv_exact == max_per_b[b_idx]
            cand_r = torch.where(is_max, r_idx, torch.full_like(r_idx, self.vocab_size))
            best_r = torch.full((B,), self.vocab_size, device=dev, dtype=torch.long)
            best_r.scatter_reduce_(0, b_idx, cand_r, reduce="amin", include_self=True)

            valid_best = best_r < self.vocab_size
            fallback_r = seed_idx_2d.amin(dim=1)
            token_ids = torch.where(valid_best, best_r, fallback_r)
            best_logits = torch.where(
                valid_best, max_per_b + mean_shift, torch.full_like(max_per_b, float("nan"))
            )
        t3 = time.perf_counter()
        stage2_ms = (t3 - t2) * 1000.0

        if apply_softcap:
            best_logits = apply_logit_softcap(best_logits, self.softcap)

        if collect_stats:
            surv_counts = torch.bincount(b_idx, minlength=B)
            seed_not_in_surv = (~surv_mask.gather(1, seed_idx_2d)).sum(dim=1)
            stage2_counts = surv_counts + seed_not_in_surv
            counts_pair = torch.stack([surv_counts, stage2_counts], dim=0).tolist()
            stats = self.head._build_stats(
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
            s1_bytes = self.head.stage1_nbytes
            row_q8_bytes = self.hidden_size + 2 * self.head.n_blocks
            s2_bytes_avg = avg_surv * float(row_q8_bytes)
            dram_ratio = float(self.head.full_q8_total_nbytes) / max(1.0, float(s1_bytes) + s2_bytes_avg)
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
                q_hi_bytes=self.head.q_hi_nbytes,
                full_q8_weight_bytes=self.head.full_q8_weight_nbytes,
                full_q8_total_bytes=self.head.full_q8_total_nbytes,
                stage1_bytes_per_token=s1_bytes,
                stage2_bytes_avg_per_token=s2_bytes_avg,
                bound_mode=eff_mode,
                used_triton=used_tri,
                softcap=self.softcap,
                extra={
                    "stage2_eval_rows_per_token": [],
                    "use_tensorcore_stage1": bool(used_tc),
                    "hi_bits": int(self.head.hi_bits),
                    "collect_stats": False,
                },
            )
        stats = self._annotate_stats(stats, extra_stage1_bytes=pca_bytes)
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
        Computes 100% exact top-``k`` token indices and logits with exact first-index tie-breaking.
        """
        if x.shape[-1] != self.hidden_size:
            raise ValueError(f"Expected last dim {self.hidden_size}, got {x.shape[-1]}")
        if k <= 0 or k > self.vocab_size:
            raise ValueError(f"k={k} must be in [1, {self.vocab_size}]")

        orig_shape = x.shape[:-1]
        x_2d = x.reshape(-1, self.hidden_size).to(device=self.head.d.device, dtype=torch.float32)
        B = x_2d.shape[0]
        x_rot = self.transform_input(x_2d)
        mean_shift = self._compute_mean_shift(x_2d)

        if self.pca_rank == 0:
            top_indices, top_logits, stats = self.head.top_k_exact(
                x_rot,
                k=k,
                seed_k=seed_k,
                bound_mode=bound_mode,
                apply_softcap=False,
            )
            top_logits = top_logits + mean_shift.unsqueeze(-1)
            if apply_softcap:
                top_logits = apply_logit_softcap(top_logits, self.softcap)
            stats = self._annotate_stats(stats)
            return (
                top_indices.reshape(*orig_shape, k),
                top_logits.reshape(*orig_shape, k),
                stats,
            )

        base_seed = self.head.seed_k if seed_k is None else int(seed_k)
        eff_seed_k = min(self.vocab_size, max(k, base_seed, min(self.vocab_size, k * 2)))
        eff_mode = self.head.bound_mode if bound_mode is None else bound_mode

        top_indices = torch.empty((B, k), dtype=torch.long, device=x_2d.device)
        top_logits = torch.empty((B, k), dtype=torch.float32, device=x_2d.device)
        survivors_per_token: List[int] = []
        stage2_rows_per_token: List[int] = []
        stage1_ms = 0.0
        stage2_ms = 0.0
        any_triton = False

        for b in range(B):
            xb = x_2d[b]
            xb_rot = x_rot[b]
            xb_blk = xb_rot.reshape(self.head.n_blocks, Q8_BLOCK_SIZE)

            t0 = time.perf_counter()
            s_hi, err, used_tri = self.head.stage1_screen(xb_rot, bound_mode=eff_mode)
            any_triton = any_triton or used_tri
            s_pca = self._compute_pca_scores_1d(xb)
            assert s_pca is not None
            s_hi_tot = s_hi + s_pca
            margin = self.head.safety_eps + 1e-5 * (s_hi_tot.abs() + s_pca.abs() + err)
            ub = s_hi_tot + err + margin

            if eff_seed_k >= self.vocab_size:
                seed_idx = torch.arange(self.vocab_size, device=x_2d.device, dtype=torch.long)
            else:
                seed_idx = torch.topk(s_hi_tot, k=eff_seed_k, largest=True, sorted=False).indices
            t1 = time.perf_counter()
            stage1_ms += (t1 - t0) * 1000.0

            t2 = time.perf_counter()
            seed_exact = self.head._stage2_exact_rows_1d(xb_blk, seed_idx) + s_pca[seed_idx]
            thresh_k = torch.topk(seed_exact, k=k, largest=True, sorted=True).values[-1]

            pruned_mask = ub < thresh_k
            surv_idx = torch.nonzero(~pruned_mask, as_tuple=False).squeeze(-1)
            if surv_idx.numel() < k:
                surv_idx = seed_idx.sort().values

            surv_exact = self.head._stage2_exact_rows_1d(xb_blk, surv_idx) + s_pca[surv_idx]
            sorted_vals, sorted_pos = torch.sort(surv_exact, descending=True, stable=True)
            top_indices[b] = surv_idx[sorted_pos[:k]]
            top_logits[b] = sorted_vals[:k] + mean_shift[b]
            survivors_per_token.append(int(surv_idx.numel()))
            stage2_rows_per_token.append(int(torch.unique(torch.cat([seed_idx, surv_idx])).numel()))
            t3 = time.perf_counter()
            stage2_ms += (t3 - t2) * 1000.0

        if apply_softcap:
            top_logits = apply_logit_softcap(top_logits, self.softcap)

        pca_bytes = int(self.pca_coeffs.numel() * self.pca_coeffs.element_size()) if self.pca_coeffs is not None else 0
        stats = self.head._build_stats(
            batch_size=B,
            survivors_per_token=survivors_per_token,
            stage2_rows_per_token=stage2_rows_per_token,
            stage1_ms=stage1_ms,
            stage2_ms=stage2_ms,
            used_triton=any_triton,
            bound_mode=eff_mode,
        )
        stats = self._annotate_stats(stats, extra_stage1_bytes=pca_bytes)
        return (
            top_indices.reshape(*orig_shape, k),
            top_logits.reshape(*orig_shape, k),
            stats,
        )

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, BitPlaneStats]:
        return self.argmax_exact(x)

    def save_transform(self, path: Union[str, Path]) -> Dict[str, Any]:
        """
        Saves ONLY the delta transform metadata (``row_mean``, ``signs``, ``perm``, optional
        PCA factors, or ``dense_q``) to a ``.safetensors`` file. NEVER writes base weights.
        """
        out_path = Path(path)
        out_path.parent.mkdir(parents=True, exist_ok=True)

        tensors: Dict[str, torch.Tensor] = {}
        if self.row_mean is not None:
            tensors["row_mean"] = self.row_mean.detach().cpu().contiguous()
        if self.transform_mode == "block_hadamard" and self.block_transform is not None:
            tensors["signs"] = self.block_transform.signs.detach().cpu().contiguous()
            if self.block_transform.perm is not None:
                tensors["perm"] = self.block_transform.perm.detach().cpu().contiguous()
        elif self.transform_mode == "dense_qr" and self.dense_q is not None:
            tensors["dense_q"] = self.dense_q.detach().cpu().contiguous()
        if self.pca_basis is not None and self.pca_coeffs is not None:
            tensors["pca_basis"] = self.pca_basis.detach().cpu().contiguous()
            tensors["pca_coeffs"] = self.pca_coeffs.detach().cpu().contiguous()

        # Safetensors requires at least one tensor in the file
        if not tensors:
            tensors["identity_marker"] = torch.zeros((1,), dtype=torch.int8)

        metadata: Dict[str, str] = {
            "format": "darksnail.rotated_bitplane_transform.v1",
            "transform_mode": str(self.transform_mode),
            "vocab_size": str(self.vocab_size),
            "hidden_size": str(self.hidden_size),
            "mean_centered": "1" if self.mean_centered else "0",
            "pca_rank": str(self.pca_rank),
            "seed": str(self.seed),
            "group_size": str(self.head.group_size),
            "bound_mode": str(self.head.bound_mode),
            "hi_bits": str(self.head.hi_bits),
            "softcap": "none" if self.softcap is None else repr(float(self.softcap)),
            "max_block_size": str(
                self.block_transform.max_block_size if self.block_transform is not None else 256
            ),
            "permute": "1" if (self.block_transform is not None and self.block_transform.permute) else "0",
            "double_hadamard": (
                "1" if (self.block_transform is not None and self.block_transform.double_hadamard) else "0"
            ),
        }
        safetensors_save_file(tensors, str(out_path), metadata=metadata)
        file_bytes = out_path.stat().st_size
        return {
            "path": str(out_path),
            "file_bytes": int(file_bytes),
            "tensor_keys": sorted(tensors.keys()),
            "metadata": metadata,
        }

    @classmethod
    def load_transform(
        cls,
        path: Union[str, Path],
        *,
        weight: Optional[torch.Tensor] = None,
        linear: Optional[nn.Linear] = None,
        hi_bits: Optional[Literal[4, 5]] = None,
        **overrides: Any,
    ) -> Union["RotatedBitPlaneQ8LMHead", Dict[str, Any]]:
        """
        Loads delta transform metadata saved by ``save_transform``.
        If ``weight`` or ``linear`` is provided, reconstructs and returns a full
        ``RotatedBitPlaneQ8LMHead``; otherwise returns the deserialized transform bundle dict.
        """
        in_path = Path(path)
        tensors: Dict[str, torch.Tensor] = {}
        with safe_open(str(in_path), framework="pt", device="cpu") as f:
            metadata = dict(f.metadata() or {})
            for key in f.keys():
                tensors[key] = f.get_tensor(key)

        transform_mode = str(overrides.pop("transform_mode", metadata.get("transform_mode", "block_hadamard")))
        mean_centered = bool(overrides.pop("mean_center", metadata.get("mean_centered", "1") == "1"))
        pca_rank = int(overrides.pop("pca_rank", int(metadata.get("pca_rank", "0"))))
        seed = int(overrides.pop("seed", int(metadata.get("seed", "20260404"))))
        group_size = int(overrides.pop("group_size", int(metadata.get("group_size", "256"))))
        bound_mode = str(overrides.pop("bound_mode", metadata.get("bound_mode", "v2")))
        eff_hi_bits: Literal[4, 5] = (
            hi_bits if hi_bits is not None else int(metadata.get("hi_bits", "4"))  # type: ignore[assignment]
        )
        if eff_hi_bits not in (4, 5):
            raise ValueError(f"hi_bits must be 4 or 5, got {eff_hi_bits!r}")
        max_block_size = int(overrides.pop("max_block_size", int(metadata.get("max_block_size", "256"))))
        permute = bool(overrides.pop("permute", metadata.get("permute", "1") == "1"))
        double_hadamard = bool(overrides.pop("double_hadamard", metadata.get("double_hadamard", "0") == "1"))

        raw_softcap = metadata.get("softcap", "none")
        default_softcap = None if raw_softcap == "none" else float(raw_softcap)
        softcap = overrides.pop("softcap", default_softcap)

        bundle: Dict[str, Any] = {
            "path": str(in_path),
            "metadata": metadata,
            "tensors": tensors,
            "transform_mode": transform_mode,
            "mean_centered": mean_centered,
            "pca_rank": pca_rank,
            "seed": seed,
            "group_size": group_size,
            "bound_mode": bound_mode,
            "hi_bits": int(eff_hi_bits),
            "softcap": softcap,
            "max_block_size": max_block_size,
            "permute": permute,
            "double_hadamard": double_hadamard,
        }

        if linear is not None:
            if not isinstance(linear, nn.Linear):
                raise TypeError(f"Expected nn.Linear, got {type(linear).__name__}")
            if linear.bias is not None:
                raise ValueError("RotatedBitPlaneQ8LMHead requires bias=False nn.Linear")
            weight = linear.weight.detach()

        if weight is None:
            return bundle

        return cls.from_weight(
            weight,
            transform_mode=transform_mode,  # type: ignore[arg-type]
            mean_center=mean_centered,
            pca_rank=pca_rank,
            max_block_size=max_block_size,
            permute=permute,
            double_hadamard=double_hadamard,
            seed=seed,
            group_size=group_size,
            softcap=softcap,
            bound_mode=bound_mode,  # type: ignore[arg-type]
            hi_bits=eff_hi_bits,
            precomputed_transform=tensors,
            **overrides,
        )

    @classmethod
    @torch.no_grad()
    def compare_against_unrotated(
        cls,
        weight: torch.Tensor,
        x: torch.Tensor,
        *,
        k: int = 5,
        transform_mode: TransformMode = "block_hadamard",
        mean_center: bool = True,
        pca_rank: int = 0,
        max_block_size: int = 256,
        permute: bool = True,
        seed: int = 20260404,
        group_size: int = 256,
        softcap: Optional[float] = GEMMA4_DEFAULT_SOFTCAP,
        seed_k: int = 64,
        bound_mode: Literal["v2", "v1"] = "v2",
        hi_bits: Literal[4, 5] = 4,
        save_transform_path: Optional[Union[str, Path]] = None,
    ) -> Dict[str, Any]:
        """
        Benchmarks ``RotatedBitPlaneQ8LMHead`` against an unrotated ``BitPlaneQ8LMHead`` on
        the same weight matrix ``W`` and activation batch ``x``, returning exact parity metrics
        and before/after Stage-1 pruning telemetry. Frees intermediate baseline buffers before
        building the rotated head to stay safely inside 96 GiB VRAM alongside Gemma 4 31B.
        """
        w_f32 = weight.detach().to(torch.float32)
        x_f32 = x.detach().to(device=w_f32.device, dtype=torch.float32)
        x_2d = x_f32.reshape(-1, w_f32.shape[1])
        V = w_f32.shape[0]
        k_eff = max(1, min(int(k), V))

        # Reference exact FP32 dense logits
        fp32_logits = apply_logit_softcap(torch.matmul(x_2d, w_f32.t()), softcap)
        fp32_argmax = torch.argmax(fp32_logits, dim=-1)

        # Unrotated baseline (freed before building rotated head to minimize peak GPU VRAM)
        q_u, d_u = quantize_q8_0(w_f32)
        unrot_head = BitPlaneQ8LMHead.from_q8_0(
            q=q_u,
            d=d_u,
            group_size=group_size,
            softcap=softcap,
            seed_k=seed_k,
            bound_mode=bound_mode,
            hi_bits=hi_bits,
        )
        del q_u, d_u
        unrot_dense = unrot_head.forward_dense_q8(x_2d, apply_softcap=True)
        unrot_ids, unrot_vals, unrot_stats = unrot_head.argmax_exact(x_2d, apply_softcap=True)
        unrot_rho_mean = float(unrot_head.rho_lo.to(torch.float32).mean().item())
        unrot_max_err_fp32 = float((unrot_dense - fp32_logits).abs().max().item())
        unrot_fp32_parity = float((unrot_ids == fp32_argmax).float().mean().item())
        del unrot_head, unrot_dense, unrot_ids, unrot_vals
        if w_f32.is_cuda:
            torch.cuda.empty_cache()

        # Rotated head
        rot_head = cls.from_weight(
            w_f32,
            transform_mode=transform_mode,
            mean_center=mean_center,
            pca_rank=pca_rank,
            max_block_size=max_block_size,
            permute=permute,
            seed=seed,
            group_size=group_size,
            softcap=softcap,
            seed_k=seed_k,
            bound_mode=bound_mode,
            hi_bits=hi_bits,
        )
        del w_f32
        if save_transform_path is not None:
            rot_head.save_transform(save_transform_path)
        rot_dense = rot_head.forward_dense_q8(x_2d, apply_softcap=True)
        rot_dense_argmax = torch.argmax(rot_dense, dim=-1)
        rot_dense_topk = torch.sort(rot_dense, dim=-1, descending=True, stable=True).indices[:, :k_eff]

        rot_ids, rot_vals, rot_stats = rot_head.argmax_exact(x_2d, apply_softcap=True)
        rot_tk_ids, rot_tk_vals, _ = rot_head.top_k_exact(x_2d, k=k_eff, apply_softcap=True)

        rot_rho_mean = float(rot_head.head.rho_lo.to(torch.float32).mean().item())
        rot_transform_bytes = int(rot_head.transform_bytes)
        hidden_dim = int(x_2d.shape[1])

        return {
            "vocab_size": int(V),
            "hidden_size": hidden_dim,
            "batch_size": int(x_2d.shape[0]),
            "transform_mode": transform_mode,
            "hi_bits": int(hi_bits),
            "mean_centered": bool(mean_center),
            "pca_rank": int(pca_rank),
            "transform_bytes": rot_transform_bytes,
            "unrotated_prune_rate": float(unrot_stats.prune_rate),
            "rotated_prune_rate": float(rot_stats.prune_rate),
            "prune_rate_gain": float(rot_stats.prune_rate - unrot_stats.prune_rate),
            "unrotated_avg_survivors": float(unrot_stats.total_survivors) / max(1, x_2d.shape[0]),
            "rotated_avg_survivors": float(rot_stats.total_survivors) / max(1, x_2d.shape[0]),
            "unrotated_dram_reduction_ratio": float(unrot_stats.dram_reduction_ratio),
            "rotated_dram_reduction_ratio": float(rot_stats.dram_reduction_ratio),
            "unrotated_mean_rho_lo": unrot_rho_mean,
            "rotated_mean_rho_lo": rot_rho_mean,
            "rho_lo_reduction_ratio": float(unrot_rho_mean / max(1e-12, rot_rho_mean)),
            "rotated_q8_argmax_parity": float((rot_ids == rot_dense_argmax).float().mean().item()),
            "rotated_q8_topk_parity": float((rot_tk_ids == rot_dense_topk).all(dim=-1).float().mean().item()),
            "unrotated_fp32_argmax_parity": unrot_fp32_parity,
            "rotated_fp32_argmax_parity": float((rot_ids == fp32_argmax).float().mean().item()),
            "rotated_max_logit_err_vs_q8": float(
                (rot_vals - rot_dense.gather(1, rot_ids.unsqueeze(-1)).squeeze(-1)).abs().max().item()
            ),
            "unrotated_max_logit_err_vs_fp32": unrot_max_err_fp32,
            "rotated_max_logit_err_vs_fp32": float((rot_dense - fp32_logits).abs().max().item()),
        }


# ============================================================================
# 3. Hook-to-Weight Folding (Zero-Overhead Weight-Space Compilation)
# ============================================================================


def _enforce_k_eq_v_guard(*, is_k_eq_v_k_proj: bool, allow_k_eq_v_mutation: bool, op_name: str) -> None:
    if is_k_eq_v_k_proj and not allow_k_eq_v_mutation:
        raise ValueError(
            f"Refusing to run {op_name} on a Gemma 4 attention_k_eq_v k_proj weight: "
            "mutating W_K perturbs the shared value stream V = v_norm(K_raw). "
            "Set allow_k_eq_v_mutation=True to override explicitly."
        )


def _resolve_subspace_slice(
    subspace_slice: Optional[slice],
    subspace_dim: int,
    target_dim: int,
) -> slice:
    if subspace_dim <= 0 or subspace_dim > target_dim:
        raise ValueError(
            f"Generator dimension M={subspace_dim} must be in [1, {target_dim}]"
        )
    if subspace_slice is None:
        return slice(0, subspace_dim)
    start = 0 if subspace_slice.start is None else int(subspace_slice.start)
    stop = (start + subspace_dim) if subspace_slice.stop is None else int(subspace_slice.stop)
    if subspace_slice.step not in (None, 1):
        raise ValueError(f"Only unit-stride subspace_slice is supported, got {subspace_slice}")
    if start < 0 or stop > target_dim or (stop - start) != subspace_dim:
        raise ValueError(
            f"subspace_slice={subspace_slice} incompatible with generator dim {subspace_dim} "
            f"and target dim {target_dim}"
        )
    return slice(start, stop)


@dataclass
class WeightFoldHandle:
    """
    Reversible receipt returned by ``fold_orthogonal_steering_into_linear`` and
    ``fold_cone_debias_into_linear``. Supports exact restoration via ``revert()`` or
    as a context manager (``with fold_...(...) as h: ...``).
    """

    linear: nn.Linear
    kind: Literal["orthogonal_steering", "cone_debias"]
    side: FoldSide
    subspace_slice: slice
    orig_weight_snapshot: torch.Tensor
    orig_bias_snapshot: Optional[torch.Tensor]
    frobenius_delta: float
    metadata: Dict[str, Any] = field(default_factory=dict)
    reverted: bool = False

    @torch.no_grad()
    def revert(self) -> None:
        """Restores the linear layer's exact pre-fold weight (and bias) in place."""
        if self.reverted:
            return
        w_orig = self.orig_weight_snapshot.to(device=self.linear.weight.device, dtype=self.linear.weight.dtype)
        if self.side == "output":
            self.linear.weight[self.subspace_slice, :].copy_(w_orig)
            if self.linear.bias is not None and self.orig_bias_snapshot is not None:
                b_orig = self.orig_bias_snapshot.to(device=self.linear.bias.device, dtype=self.linear.bias.dtype)
                self.linear.bias[self.subspace_slice].copy_(b_orig)
        else:
            self.linear.weight[:, self.subspace_slice].copy_(w_orig)
        self.reverted = True

    def __enter__(self) -> "WeightFoldHandle":
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.revert()


def build_so_rotation_matrix(
    so_generator: torch.Tensor,
    *,
    dt: float = 0.15,
    steps: int = 1,
    method: RotationMethod = "expm",
) -> torch.Tensor:
    """
    Builds an exact special orthogonal rotation matrix ``R in SO(M)`` from a skew-symmetric
    ``so(M)`` generator ``A = 0.5 * (G - G^T)`` via:
      - ``method == "expm"``: ``R = exp(dt * steps * A)``
      - ``method == "cayley"``: ``R = ((I - (dt/2) A)^{-1} (I + (dt/2) A))^{steps}``
    Computed in ``float64`` for exact orthogonality and returned in ``float64``.
    """
    if so_generator.dim() != 2 or so_generator.shape[0] != so_generator.shape[1]:
        raise ValueError(
            f"so_generator must be square 2D [M, M], got shape {tuple(so_generator.shape)}"
        )
    if method not in ("expm", "cayley"):
        raise ValueError(f"method must be 'expm' or 'cayley', got {method!r}")
    n_steps = max(0, int(steps))
    M = so_generator.shape[0]
    g = so_generator.detach().to(dtype=torch.float64)
    a = 0.5 * (g - g.t())
    if n_steps == 0 or float(dt) == 0.0:
        return torch.eye(M, dtype=torch.float64, device=a.device)

    if method == "expm":
        return torch.linalg.matrix_exp((float(dt) * float(n_steps)) * a)

    eye = torch.eye(M, dtype=torch.float64, device=a.device)
    half_dt_a = (0.5 * float(dt)) * a
    r_step = torch.linalg.solve(eye - half_dt_a, eye + half_dt_a)
    if n_steps == 1:
        return r_step
    return torch.linalg.matrix_power(r_step, n_steps)


@torch.no_grad()
def fold_orthogonal_steering_into_linear(
    linear: nn.Linear,
    so_generator: torch.Tensor,
    *,
    dt: float = 0.15,
    steps: int = 1,
    subspace_slice: Optional[slice] = None,
    side: FoldSide = "output",
    method: RotationMethod = "expm",
    allow_k_eq_v_mutation: bool = False,
    is_k_eq_v_k_proj: bool = False,
) -> WeightFoldHandle:
    """
    Compiles a stationary ``SphericalLieSteeringHook`` skew-symmetric ``so(M)`` generator
    directly into ``linear.weight`` (and ``linear.bias`` when ``side == "output"``) with zero
    inference-time hook overhead.

    - ``side == "output"``: folds ``y_sl <- R y_sl`` via ``W[sl, :] <- R @ W[sl, :]`` and
      ``b[sl] <- R @ b[sl]``.
    - ``side == "input"``: folds ``x_sl <- R x_sl`` via ``W[:, sl] <- W[:, sl] @ R``.
    - Raises ``ValueError`` when ``is_k_eq_v_k_proj=True`` and ``not allow_k_eq_v_mutation``
      to protect Gemma 4's coupled ``V = v_norm(K_raw)`` stream.
    """
    _enforce_k_eq_v_guard(
        is_k_eq_v_k_proj=is_k_eq_v_k_proj,
        allow_k_eq_v_mutation=allow_k_eq_v_mutation,
        op_name="fold_orthogonal_steering_into_linear",
    )
    if not isinstance(linear, nn.Linear):
        raise TypeError(f"Expected nn.Linear, got {type(linear).__name__}")
    if side not in ("output", "input"):
        raise ValueError(f"side must be 'output' or 'input', got {side!r}")

    M = int(so_generator.shape[0])
    target_dim = int(linear.out_features if side == "output" else linear.in_features)
    sl = _resolve_subspace_slice(subspace_slice, M, target_dim)

    dev = linear.weight.device
    orig_dtype = linear.weight.dtype
    r_f64 = build_so_rotation_matrix(
        so_generator.to(device=dev),
        dt=dt,
        steps=steps,
        method=method,
    )
    eye_m = torch.eye(M, dtype=torch.float64, device=dev)
    ortho_err = float(torch.linalg.norm(torch.matmul(r_f64.t(), r_f64) - eye_m, ord="fro").item())

    if side == "output":
        orig_w_slice = linear.weight[sl, :].detach().clone()
        orig_b_slice = linear.bias[sl].detach().clone() if linear.bias is not None else None
        w_new = torch.matmul(r_f64, orig_w_slice.to(torch.float64))
        frob_delta = float(torch.linalg.norm(w_new - orig_w_slice.to(torch.float64), ord="fro").item())
        linear.weight[sl, :].copy_(w_new.to(dtype=orig_dtype))
        if linear.bias is not None and orig_b_slice is not None:
            b_new = torch.matmul(r_f64, orig_b_slice.to(torch.float64))
            linear.bias[sl].copy_(b_new.to(dtype=linear.bias.dtype))
    else:
        orig_w_slice = linear.weight[:, sl].detach().clone()
        orig_b_slice = None
        w_new = torch.matmul(orig_w_slice.to(torch.float64), r_f64)
        frob_delta = float(torch.linalg.norm(w_new - orig_w_slice.to(torch.float64), ord="fro").item())
        linear.weight[:, sl].copy_(w_new.to(dtype=orig_dtype))

    return WeightFoldHandle(
        linear=linear,
        kind="orthogonal_steering",
        side=side,
        subspace_slice=sl,
        orig_weight_snapshot=orig_w_slice,
        orig_bias_snapshot=orig_b_slice,
        frobenius_delta=frob_delta,
        metadata={
            "method": method,
            "dt": float(dt),
            "steps": int(steps),
            "subspace_dim": M,
            "orthogonality_error": ortho_err,
            "rotation_matrix": r_f64.to(torch.float32).detach(),
        },
    )


@torch.no_grad()
def fold_cone_debias_into_linear(
    linear: nn.Linear,
    top_pcs: torch.Tensor,
    *,
    side: FoldSide = "output",
    allow_k_eq_v_mutation: bool = False,
    is_k_eq_v_k_proj: bool = False,
) -> WeightFoldHandle:
    """
    Compiles a stationary ``AllButTheTopGramHook`` orthogonal projector
    ``P_perp = I - U^T U`` (where rows of ``U`` orthonormalize ``top_pcs``) directly into
    ``linear.weight`` (and ``linear.bias`` when ``side == "output"``):

    - ``side == "output"``: ``W <- (I - U^T U) W``, ``b <- (I - U^T U) b``
    - ``side == "input"``: ``W <- W (I - U^T U)``
    - Raises ``ValueError`` when ``is_k_eq_v_k_proj=True`` and ``not allow_k_eq_v_mutation``.
    """
    _enforce_k_eq_v_guard(
        is_k_eq_v_k_proj=is_k_eq_v_k_proj,
        allow_k_eq_v_mutation=allow_k_eq_v_mutation,
        op_name="fold_cone_debias_into_linear",
    )
    if not isinstance(linear, nn.Linear):
        raise TypeError(f"Expected nn.Linear, got {type(linear).__name__}")
    if side not in ("output", "input"):
        raise ValueError(f"side must be 'output' or 'input', got {side!r}")

    pcs = top_pcs.detach().to(device=linear.weight.device, dtype=torch.float64)
    if pcs.dim() == 1:
        pcs = pcs.unsqueeze(0)
    if pcs.dim() != 2:
        raise ValueError(f"top_pcs must be 1D [D] or 2D [k, D], got shape {tuple(pcs.shape)}")

    k_in, D_pc = pcs.shape
    target_dim = int(linear.out_features if side == "output" else linear.in_features)
    if D_pc != target_dim:
        raise ValueError(
            f"top_pcs feature dim {D_pc} does not match linear {side} dim {target_dim}"
        )

    # Filter near-zero rows and orthonormalize via reduced QR in float64
    row_norms = torch.linalg.vector_norm(pcs, ord=2, dim=-1)
    valid = row_norms > 1e-12
    pcs_valid = pcs[valid]

    sl = slice(0, target_dim)
    orig_dtype = linear.weight.dtype
    orig_w = linear.weight.detach().clone()
    orig_b = linear.bias.detach().clone() if (side == "output" and linear.bias is not None) else None

    if pcs_valid.shape[0] == 0:
        return WeightFoldHandle(
            linear=linear,
            kind="cone_debias",
            side=side,
            subspace_slice=sl,
            orig_weight_snapshot=orig_w,
            orig_bias_snapshot=orig_b,
            frobenius_delta=0.0,
            metadata={"rank": 0, "orthonormality_error": 0.0},
        )

    q_col, r_mat = torch.linalg.qr(pcs_valid.t(), mode="reduced")  # [D, k_eff]
    diag_abs = torch.diagonal(r_mat).abs()
    keep = diag_abs > 1e-10 * float(diag_abs.max().item())
    u_f64 = q_col[:, keep].t().contiguous()  # [k_eff, D] with U U^T = I
    k_eff = int(u_f64.shape[0])
    ortho_err = float(
        torch.linalg.norm(
            torch.matmul(u_f64, u_f64.t()) - torch.eye(k_eff, dtype=torch.float64, device=u_f64.device),
            ord="fro",
        ).item()
    )

    w_f64 = orig_w.to(torch.float64)
    if side == "output":
        # (I - U^T U) W = W - U^T (U W)
        w_new = w_f64 - torch.matmul(u_f64.t(), torch.matmul(u_f64, w_f64))
        frob_delta = float(torch.linalg.norm(w_new - w_f64, ord="fro").item())
        linear.weight.copy_(w_new.to(dtype=orig_dtype))
        if linear.bias is not None and orig_b is not None:
            b_f64 = orig_b.to(torch.float64)
            b_new = b_f64 - torch.matmul(u_f64.t(), torch.matmul(u_f64, b_f64))
            linear.bias.copy_(b_new.to(dtype=linear.bias.dtype))
    else:
        # W (I - U^T U) = W - (W U^T) U
        w_new = w_f64 - torch.matmul(torch.matmul(w_f64, u_f64.t()), u_f64)
        frob_delta = float(torch.linalg.norm(w_new - w_f64, ord="fro").item())
        linear.weight.copy_(w_new.to(dtype=orig_dtype))

    return WeightFoldHandle(
        linear=linear,
        kind="cone_debias",
        side=side,
        subspace_slice=sl,
        orig_weight_snapshot=orig_w,
        orig_bias_snapshot=orig_b,
        frobenius_delta=frob_delta,
        metadata={
            "rank": k_eff,
            "input_pcs": int(k_in),
            "orthonormality_error": ortho_err,
            "orthonormal_pcs": u_f64.to(torch.float32).detach(),
        },
    )


__all__ = [
    "BlockHadamardOrthogonalTransform",
    "RotatedBitPlaneQ8LMHead",
    "WeightFoldHandle",
    "build_so_rotation_matrix",
    "fold_cone_debias_into_linear",
    "fold_orthogonal_steering_into_linear",
]
