"""
darksnail_gemma4: Project DarkSnail V2 Adaptation for Google Gemma 4 31B (arXiv:2607.02770).

Adapts the bidirectional Project DarkSnail architecture (Ultrametric Bruhat-Tits
Dyadic Shell Hydrodynamics x Bi-Hemispheric Lateralized Neuromorphic Reasoning)
from `Meta-Llama-3.1-8B-Instruct` (32 homogeneous layers, d_model=4096, head_dim=128)
to `google/gemma-4-31B` (60 heterogeneous 5:1 Local/Global layers, d_model=5376,
global_head_dim=512, num_global_key_value_heads=4, attention_k_eq_v=True, 25% p-RoPE).

Key Architectural Adaptations & Audit Fixes for Gemma 4 31B (arXiv:2607.02770):
1. Selective 5:1 Global Layer Surgery (`GLOBAL_LAYER_INDICES = [5, 11, 17, 23, 29, 35, 41, 47, 53, 59]`):
   Leaves the 50 Local Sliding-Window (`W = 1024`, `head_dim = 256`, `H_kv = 16`) layers
   untouched and restricts surgical hooks and Bruhat-Tits tree routing strictly to the
   10 Global Full-Attention layers (`head_dim = 512`, `H_kv = 4`, `H_q = 32`, `scale = 1.0`).
2. Dual-Layout Proportional RoPE (`p-RoPE`, `partial_rotary_factor = 0.25`, `theta = 1,000,000.0`)
   Subspace Separation (`ProportionalRoPESubspaceSplitter`) & 3D/Position-Indexed `apply_gemma4_prope`:
   Separates the 25% rotary phase-entangled channels (`d_rope = 128`) from the 75%
   position-invariant semantic content channels (`d_nope = 384`) under both HuggingFace's
   `rotate_half` split-half layout (`[0:64] U [256:320]` vs. `[64:256] U [320:512]`) and
   contiguous prefix layout (`[0:128]` vs. `[128:512]`). Properly handles 3D `(B, S, D)`
   `position_embeddings` from `Gemma4TextRotaryEmbedding` as well as `position_ids` offsets
   during single-token autoregressive decoding (`seq_len == 1, past_len > 0`).
3. Zero-Shot Haar-DCT Spectral Hyperplane Routing (`init_mode="haar_dct"`) + Optional Block-KL
   Lagrangian Router Warmup (`warmup_gemma4_routers_kl`):
   Prevents untrained `init_mode="collapse"` (`+5.0` branch-0 bias) from degenerating into
   100% dense masks when no pre-trained Gemma 4 `.safetensors` sidecar is present, while
   supporting fast self-supervised block-KL distillation warmup on `google/gemma-4-31B`.
4. Full Prefill + Autoregressive Decode (`seq_len == 1`) Parity in `SurgicalGemma4Attention`:
   Includes tail-block decode routing cache updates, live decode-step neighborhood span
   shielding (`decode_k = 64`), measure-preserving donor pruning during prefill,
   `surgical_mask_override in ("window", "oracle")` for iso-budget baselines, and
   `_block_list_prefill` + `_apply_darksnail_block_bridge`.
5. Zero-Copy Submodule Reuse (`skip_proj_init=True`) & 4-Bit `bitsandbytes` Compatibility:
   Reuses `old_attn.q_proj`, `k_proj`, `v_proj`, `o_proj` directly without allocating
   ~7.5 GB of temporary FP32 projection matrices, reading `in_features` / `out_features`
   so 4-bit quantized (`Params4bit` / NF4) checkpoints patch cleanly on 24-40 GB GPUs.
"""

from __future__ import annotations

from dataclasses import dataclass
import inspect
import json
import math
import os
from pathlib import Path
from typing import Any, Dict, List, Literal, Optional, Sequence, Tuple, Union

import torch
import torch.nn as nn
import torch.nn.functional as F


# ============================================================================
# 1. Gemma 4 31B Architecture Specification (arXiv:2607.02770)
# ============================================================================

GLOBAL_LAYER_INDICES: Tuple[int, ...] = (5, 11, 17, 23, 29, 35, 41, 47, 53, 59)
SLIDING_LAYER_INDICES: Tuple[int, ...] = tuple(
    i for i in range(60) if i not in GLOBAL_LAYER_INDICES
)


@dataclass(frozen=True)
class Gemma4_31B_Spec:
    """Ground-truth architectural specification for `google/gemma-4-31B` (arXiv:2607.02770)."""

    model_id: str = "google/gemma-4-31B"
    arxiv_ref: str = "arXiv:2607.02770"
    vocab_size: int = 262144
    d_model: int = 5376
    intermediate_size: int = 21504
    num_hidden_layers: int = 60
    num_attention_heads: int = 32
    # Local Sliding-Window Layers (50 layers: indices i % 6 != 5)
    num_key_value_heads_sliding: int = 16
    head_dim_sliding: int = 256
    sliding_window: int = 1024
    rope_theta_sliding: float = 10000.0
    # Global Full-Attention Layers (10 layers: indices [5, 11, 17, 23, 29, 35, 41, 47, 53, 59])
    num_key_value_heads_global: int = 4
    head_dim_global: int = 512
    rope_theta_global: float = 1000000.0
    partial_rotary_factor: float = 0.25
    attention_k_eq_v: bool = True
    attention_scale: float = 1.0
    max_position_embeddings: int = 262144
    rms_norm_eps: float = 1e-6
    final_logit_softcapping: float = 30.0
    # DarkSnail V2 Surgery & Callosal Bridge Defaults
    global_layer_indices: Tuple[int, ...] = GLOBAL_LAYER_INDICES
    mid_global_hook_layer: int = 29  # 5th Global Layer (30/60 = 50% network depth)
    bridge_dim: int = 64
    callosal_cond_dim: int = 4096  # Frozen brain-ai CallosalConditioning input contract

    @property
    def d_rope_global(self) -> int:
        return int(round(self.head_dim_global * self.partial_rotary_factor))

    @property
    def d_nope_global(self) -> int:
        return self.head_dim_global - self.d_rope_global

    @staticmethod
    def is_global_layer(layer_idx: int, num_layers: int = 60) -> bool:
        return (layer_idx % 6 == 5) or (layer_idx == num_layers - 1)

    @staticmethod
    def snap_to_nearest_global_layer(
        layer_idx: int,
        global_indices: Sequence[int] = GLOBAL_LAYER_INDICES,
    ) -> int:
        """Snaps any requested layer index (e.g., Llama's 16) to the closest Gemma 4 Global layer."""
        if not global_indices:
            return layer_idx
        if layer_idx in global_indices:
            return int(layer_idx)
        if layer_idx == 16 and 29 in global_indices:
            return 29
        return int(min(global_indices, key=lambda g: abs(int(g) - int(layer_idx))))


GEMMA4_31B_SPEC = Gemma4_31B_Spec()


# ============================================================================
# 2. Gemma 4 RMSNorm & Proportional RoPE (p-RoPE) Subspace Geometry
# ============================================================================


class Gemma4RMSNorm(nn.Module):
    """Gemma 4 RMSNorm with direct learnable scale (`weight * x / rms(x)`)."""

    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.eps = float(eps)
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_f = x.float()
        normed = x_f * torch.pow(x_f.pow(2).mean(-1, keepdim=True) + self.eps, -0.5)
        return (normed * self.weight.float()).to(x.dtype)


class Gemma4RMSNormNoScale(nn.Module):
    """Scale-free RMSNorm (`with_scale=False`) used for `v_norm` in Gemma 4 Attention."""

    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.eps = float(eps)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_f = x.float()
        normed = x_f * torch.pow(x_f.pow(2).mean(-1, keepdim=True) + self.eps, -0.5)
        return normed.to(x.dtype)


def build_gemma4_prope_cache(
    seq_len: int,
    head_dim: int = 512,
    theta: float = 1000000.0,
    partial_rotary_factor: float = 0.25,
    device: Optional[Union[str, torch.device]] = None,
    layout: Literal["hf_split_half", "contiguous_prefix"] = "hf_split_half",
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Constructs the Gemma 4 Proportional RoPE (`p-RoPE`) cos/sin cache of shape `(seq_len, head_dim)`.
    """
    dev = torch.device(device) if device is not None else torch.device("cpu")
    rope_angles = int(partial_rotary_factor * head_dim // 2)
    nope_angles = (head_dim // 2) - rope_angles

    inv_freq_rot = 1.0 / (
        theta ** (torch.arange(0, 2 * rope_angles, 2, device=dev, dtype=torch.float32) / float(head_dim))
    )
    positions = torch.arange(seq_len, device=dev, dtype=torch.float32)

    if layout == "hf_split_half":
        if nope_angles > 0:
            inv_freq = torch.cat(
                [inv_freq_rot, torch.zeros(nope_angles, device=dev, dtype=torch.float32)], dim=-1
            )
        else:
            inv_freq = inv_freq_rot
        freqs = torch.outer(positions, inv_freq)  # (seq_len, head_dim // 2)
        emb = torch.cat([freqs, freqs], dim=-1)   # (seq_len, head_dim)
        return emb.cos(), emb.sin()
    elif layout == "contiguous_prefix":
        freqs_rot = torch.outer(positions, inv_freq_rot)  # (seq_len, rope_angles)
        emb_rot = torch.cat([freqs_rot, freqs_rot], dim=-1)  # (seq_len, 2 * rope_angles = d_rope)
        if nope_angles > 0:
            zeros_nope = torch.zeros((seq_len, 2 * nope_angles), device=dev, dtype=torch.float32)
            emb = torch.cat([emb_rot, zeros_nope], dim=-1)
        else:
            emb = emb_rot
        return emb.cos(), emb.sin()
    else:
        raise ValueError(f"Unsupported p-RoPE layout: {layout}")


def apply_gemma4_prope(
    x: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    layout: Literal["hf_split_half", "contiguous_prefix"] = "hf_split_half",
    position_ids: Optional[torch.Tensor] = None,
    position_offset: int = 0,
) -> torch.Tensor:
    """
    Applies Gemma 4 Proportional RoPE to `x` of shape `(B, H, S, head_dim)`.

    Audit Fix #2:
    Properly handles:
      - 3D `(B, S, head_dim)` `cos/sin` tensors passed directly by HuggingFace `Gemma4TextRotaryEmbedding`
        (without erroneously slicing `cos[:S]` along the batch axis `dim=0`!),
      - 4D `(B, 1, S, head_dim)` pre-unsqueezed `cos/sin` tensors, and
      - 2D `(max_seq_len, head_dim)` cached tables indexed by `position_ids` (`(B, S)`) or
        `position_offset` (`past_len` during `seq_len == 1` autoregressive decoding).
    """
    S = x.shape[-2]
    head_dim = x.shape[-1]
    cos_t = cos.to(device=x.device, dtype=x.dtype)
    sin_t = sin.to(device=x.device, dtype=x.dtype)

    if cos_t.dim() == 2:
        if position_ids is not None:
            c = cos_t[position_ids].unsqueeze(1)  # (B, 1, S, D)
            s = sin_t[position_ids].unsqueeze(1)
        else:
            start = max(0, int(position_offset))
            c = cos_t[start : start + S].unsqueeze(0).unsqueeze(0)  # (1, 1, S, D)
            s = sin_t[start : start + S].unsqueeze(0).unsqueeze(0)
    elif cos_t.dim() == 3:
        # Shape from HF Gemma4TextRotaryEmbedding: (B, S_cos, D)
        if cos_t.shape[1] > S:
            c = cos_t[:, -S:, :].unsqueeze(1)
            s = sin_t[:, -S:, :].unsqueeze(1)
        else:
            c = cos_t.unsqueeze(1)
            s = sin_t.unsqueeze(1)
    elif cos_t.dim() == 4:
        c = cos_t[:, :, -S:, :] if cos_t.shape[2] > S else cos_t
        s = sin_t[:, :, -S:, :] if sin_t.shape[2] > S else sin_t
    else:
        raise ValueError(f"Unexpected cos tensor rank {cos_t.dim()} with shape {tuple(cos_t.shape)}")

    if layout == "hf_split_half" or c.shape[-1] == head_dim and layout != "contiguous_prefix":
        half = head_dim // 2
        x1, x2 = x[..., :half], x[..., half:]
        x_rot = torch.cat([-x2, x1], dim=-1)
        return (x * c + x_rot * s).to(x.dtype)
    elif layout == "contiguous_prefix":
        if c.shape[-1] < head_dim:
            d_rope = c.shape[-1]
        else:
            d_rope = int((s.abs().amax(dim=(0, 1, 2)) > 0).sum().item())
            if d_rope == 0:
                d_rope = head_dim // 4
        x_r, x_n = x[..., :d_rope], x[..., d_rope:]
        c_r, s_r = c[..., :d_rope], s[..., :d_rope]
        half_r = d_rope // 2
        xr1, xr2 = x_r[..., :half_r], x_r[..., half_r:]
        xr_rot = torch.cat([-xr2, xr1], dim=-1)
        x_r_out = x_r * c_r + xr_rot * s_r
        return torch.cat([x_r_out, x_n], dim=-1).to(x.dtype)
    else:
        raise ValueError(f"Unsupported p-RoPE layout: {layout}")


class ProportionalRoPESubspaceSplitter(nn.Module):
    """
    Exact subspace projector splitting Gemma 4 Global `head_dim = 512` into:
      - `x_rope` (`d_rope = 128`, 25%): 1M-theta phase-rotated positional channels
      - `x_nope` (`d_nope = 384`, 75%): Pure position-invariant semantic content channels
    """

    def __init__(
        self,
        head_dim: int = 512,
        p_rope_ratio: float = 0.25,
        layout: Literal["contiguous_prefix", "hf_split_half"] = "contiguous_prefix",
    ):
        super().__init__()
        self.head_dim = int(head_dim)
        self.p_rope_ratio = float(p_rope_ratio)
        self.rope_angles = int(round(self.head_dim * self.p_rope_ratio)) // 2
        self.d_rope = 2 * self.rope_angles
        self.d_nope = self.head_dim - self.d_rope
        self.layout = layout

    def split(
        self,
        x: torch.Tensor,
        layout_override: Optional[Literal["contiguous_prefix", "hf_split_half"]] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        mode = layout_override or self.layout
        if mode == "contiguous_prefix":
            return x[..., : self.d_rope], x[..., self.d_rope :]
        elif mode == "hf_split_half":
            half = self.head_dim // 2
            ra = self.rope_angles
            x_rope = torch.cat([x[..., :ra], x[..., half : half + ra]], dim=-1)
            x_nope = torch.cat([x[..., ra:half], x[..., half + ra :]], dim=-1)
            return x_rope, x_nope
        else:
            raise ValueError(f"Unknown p-RoPE layout '{mode}'")

    def merge(
        self,
        x_rope: torch.Tensor,
        x_nope: torch.Tensor,
        layout_override: Optional[Literal["contiguous_prefix", "hf_split_half"]] = None,
    ) -> torch.Tensor:
        mode = layout_override or self.layout
        if mode == "contiguous_prefix":
            return torch.cat([x_rope, x_nope], dim=-1)
        elif mode == "hf_split_half":
            ra = self.rope_angles
            nh = self.d_nope // 2
            r1, r2 = x_rope[..., :ra], x_rope[..., ra:]
            n1, n2 = x_nope[..., :nh], x_nope[..., nh:]
            return torch.cat([r1, n1, r2, n2], dim=-1)
        else:
            raise ValueError(f"Unknown p-RoPE layout '{mode}'")


# ============================================================================
# 3. DarkSnailGemma4GlobalHook (Global p-RoPE Surgical KV & Callosal Hook)
# ============================================================================

_NOPE_SHELL_BASIS_CACHE: Dict[Tuple[int, int], Tuple[torch.Tensor, torch.Tensor]] = {}


class DarkSnailGemma4GlobalHook(nn.Module):
    """
    Hooks strictly into the 10 Global p-RoPE layers of a frozen Gemma 4 31B backbone
    (`GLOBAL_LAYER_INDICES = [5, 11, 17, 23, 29, 35, 41, 47, 53, 59]`).
    Leaves the 50 Local Sliding-Window (1024-token) layers untouched.
    """

    def __init__(
        self,
        head_dim: int = 512,
        d_model: int = 5376,
        bridge_dim: int = 64,
        p_rope_ratio: float = 0.25,
        prope_layout: Literal["contiguous_prefix", "hf_split_half"] = "contiguous_prefix",
        target_keep_ratio: float = 0.50,
        local_window: int = 32,
        d_shell: int = 16,
        shield_radius: int = 2,
        preserve_sphere_norm: bool = True,
        zero_init_up_for_homotopy: bool = True,
    ):
        super().__init__()
        self.head_dim = int(head_dim)
        self.d_model = int(d_model)
        self.bridge_dim = int(bridge_dim)
        self.p_rope_ratio = float(p_rope_ratio)
        self.d_rope = int(round(self.head_dim * self.p_rope_ratio))
        self.d_nope = self.head_dim - self.d_rope
        self.prope_layout = prope_layout
        self.target_keep_ratio = float(target_keep_ratio)
        self.local_window = max(0, int(local_window))
        self.d_shell = max(2, int(d_shell))
        self.shield_radius = max(0, int(shield_radius))
        self.preserve_sphere_norm = bool(preserve_sphere_norm)

        self.splitter = ProportionalRoPESubspaceSplitter(
            head_dim=self.head_dim,
            p_rope_ratio=self.p_rope_ratio,
            layout=self.prope_layout,
        )

        # 1. brain-ai Lateralized Callosal Bridge (5376-D <-> 64-D continuous manifold)
        self.callosal_down = nn.Linear(self.d_model, self.bridge_dim, bias=False)
        self.callosal_up = nn.Linear(self.bridge_dim, self.d_model, bias=False)

        # 2. Skew-Symmetric Triad Operator (J = A - A^T in 64-D continuous manifold)
        self.triad_gen = nn.Parameter(torch.randn(self.bridge_dim, self.bridge_dim) * 0.02)

        # 3. Deterministic orthogonal coarse/fine shell bases on k_nope (384-D) for Beltrami flux
        p_c, p_f = self._build_nope_shell_bases(self.d_nope, self.d_shell)
        self.register_buffer("nope_proj_coarse", p_c, persistent=False)
        self.register_buffer("nope_proj_fine", p_f, persistent=False)

        with torch.no_grad():
            w_orth = torch.empty(self.bridge_dim, self.d_model, dtype=torch.float32)
            nn.init.orthogonal_(w_orth, gain=1.0)
            self.callosal_down.weight.copy_(w_orth.to(self.callosal_down.weight.dtype))
            if zero_init_up_for_homotopy:
                nn.init.zeros_(self.callosal_up.weight)

        self.last_keep_mask: Optional[torch.Tensor] = None
        self.last_spectral_salience: Optional[torch.Tensor] = None
        self.last_beltrami_flux: Optional[torch.Tensor] = None
        self.last_tangent_ortho_residual: float = 0.0
        self.last_sphere_norm_drift: float = 0.0

    @staticmethod
    def _build_nope_shell_bases(d_nope: int, d_shell: int) -> Tuple[torch.Tensor, torch.Tensor]:
        cache_key = (int(d_nope), int(d_shell))
        cached = _NOPE_SHELL_BASIS_CACHE.get(cache_key)
        if cached is not None:
            return cached[0].clone(), cached[1].clone()

        idx = torch.arange(d_nope, dtype=torch.float32).unsqueeze(0)
        k_c = torch.arange(1, d_shell + 1, dtype=torch.float32).unsqueeze(1)
        k_f = torch.arange(d_shell + 1, 2 * d_shell + 1, dtype=torch.float32).unsqueeze(1)

        raw_c = torch.cos(math.pi * (idx + 0.5) * k_c / float(d_nope))
        haar = torch.where((torch.arange(d_nope) % 2) == 0, 1.0, -1.0).float().unsqueeze(0)
        raw_f = torch.sin(math.pi * (idx + 0.5) * k_f / float(d_nope)) * haar

        stacked = torch.cat([raw_c, raw_f], dim=0).t()
        if d_nope >= 2 * d_shell:
            q, _ = torch.linalg.qr(stacked, mode="reduced")
            p_c = q[:, :d_shell].t().contiguous()
            p_f = q[:, d_shell : 2 * d_shell].t().contiguous()
        else:
            p_c = F.normalize(raw_c, p=2, dim=-1).contiguous()
            p_f = F.normalize(raw_f, p=2, dim=-1).contiguous()
        _NOPE_SHELL_BASIS_CACHE[cache_key] = (p_c, p_f)
        return p_c.clone(), p_f.clone()

    def get_skew_triad(self) -> torch.Tensor:
        gen_f = self.triad_gen.float()
        return gen_f - gen_f.transpose(-1, -2)

    def compute_nope_beltrami_salience(
        self,
        k_nope: torch.Tensor,
        q_global: Optional[torch.Tensor] = None,
        k_global: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        k_nf = k_nope.float()
        B, H_kv, N, D_n = k_nf.shape
        spectral_energy = torch.norm(k_nf, p=2, dim=-1).mean(dim=1)  # [B, N]

        if N <= 1:
            self.last_beltrami_flux = torch.zeros_like(spectral_energy)
            return spectral_energy

        k_mean = k_nf.mean(dim=1)  # [B, N, D_n]
        if D_n == self.nope_proj_coarse.shape[-1]:
            p_c = self.nope_proj_coarse.to(k_nf.device)
            p_f = self.nope_proj_fine.to(k_nf.device)
        else:
            p_c, p_f = self._build_nope_shell_bases(D_n, self.d_shell)
            p_c, p_f = p_c.to(k_nf.device), p_f.to(k_nf.device)

        u_c = F.linear(k_mean, p_c)
        u_f = F.linear(k_mean, p_f)
        if N >= 3:
            u_c = F.avg_pool1d(u_c.transpose(1, 2), kernel_size=3, stride=1, padding=1).transpose(1, 2)

        u_hat_c = F.normalize(u_c, p=2, dim=-1)
        u_hat_f = F.normalize(u_f, p=2, dim=-1)
        cos_cf = (u_hat_c * u_hat_f).sum(dim=-1).clamp(min=-1.0, max=1.0)
        curl = torch.sqrt(torch.clamp(1.0 - cos_cf * cos_cf, min=0.0))

        dk = torch.zeros((B, H_kv, N), dtype=torch.float32, device=k_nf.device)
        diff = torch.norm(k_nf[:, :, 1:, :] - k_nf[:, :, :-1, :], p=2, dim=-1)
        dk[:, :, 1:] = diff
        dk[:, :, :-1] = torch.maximum(dk[:, :, :-1], diff)
        jump_flux = dk.mean(dim=1) * (0.25 + 0.75 * curl)

        if self.shield_radius > 0 and N > 1:
            k_sz = 2 * self.shield_radius + 1
            jump_flux = F.max_pool1d(
                jump_flux.unsqueeze(1), kernel_size=k_sz, stride=1, padding=self.shield_radius
            ).squeeze(1)[:, :N]

        self.last_beltrami_flux = jump_flux.detach()

        e_z = (spectral_energy - spectral_energy.mean(dim=-1, keepdim=True)) / (
            spectral_energy.std(dim=-1, keepdim=True, correction=0) + 1e-6
        )
        f_z = (jump_flux - jump_flux.mean(dim=-1, keepdim=True)) / (
            jump_flux.std(dim=-1, keepdim=True, correction=0) + 1e-6
        )
        salience = spectral_energy * (1.0 + 0.35 * torch.sigmoid(f_z + 0.5 * e_z))

        if q_global is not None and k_global is not None and q_global.shape[-2] >= 1:
            w_q = min(32, q_global.shape[-2])
            q_tail = q_global[:, :, -w_q:, :].float()
            k_full = k_global.float()
            if q_tail.shape[1] != k_full.shape[1]:
                groups = max(1, q_tail.shape[1] // max(1, k_full.shape[1]))
                k_full = k_full.repeat_interleave(groups, dim=1)
            res = torch.matmul(q_tail, k_full.transpose(-2, -1)).amax(dim=(1, 2))
            res_z = (res - res.mean(dim=-1, keepdim=True)) / (
                res.std(dim=-1, keepdim=True, correction=0) + 1e-6
            )
            salience = salience + 0.25 * spectral_energy.mean(dim=-1, keepdim=True) * torch.sigmoid(res_z)

        return salience

    def compute_ultrametric_mask(
        self,
        spectral_salience: torch.Tensor,
        keep_ratio: Optional[float] = None,
    ) -> torch.Tensor:
        sal_f = spectral_salience.float()
        if sal_f.dim() == 1:
            sal_f = sal_f.unsqueeze(0)
        B, N = sal_f.shape
        device = sal_f.device
        ratio = float(keep_ratio if keep_ratio is not None else self.target_keep_ratio)
        ratio = max(0.05, min(1.0, ratio))

        hard_mask = torch.zeros((B, N), dtype=torch.float32, device=device)
        if N == 0:
            return hard_mask.to(spectral_salience.dtype)

        hard_mask[:, 0] = 1.0
        loc_w = min(self.local_window, N)
        if loc_w > 0:
            hard_mask[:, N - loc_w :] = 1.0

        far_end = max(1, N - loc_w)
        if far_end > 1:
            far_len = far_end - 1
            total_far_keep = max(1, min(far_len, int(round(far_len * ratio))))
            outlier_k = max(1, total_far_keep // 2)
            medoid_c = max(0, total_far_keep - outlier_k)

            far_sal = sal_f[:, 1:far_end]
            _, top_idx = torch.topk(far_sal, k=min(outlier_k, far_len), dim=-1)
            hard_mask.scatter_(1, top_idx + 1, 1.0)

            if medoid_c > 0 and far_len >= medoid_c:
                boundaries = [1 + int((c * far_len) // medoid_c) for c in range(medoid_c + 1)]
                boundaries[-1] = far_end
                for c in range(medoid_c):
                    s_c, e_c = boundaries[c], max(boundaries[c] + 1, boundaries[c + 1])
                    if s_c < far_end:
                        e_c = min(e_c, far_end)
                        blk_peak = sal_f[:, s_c:e_c].argmax(dim=-1, keepdim=True) + s_c
                        hard_mask.scatter_(1, blk_peak, 1.0)

        if sal_f.requires_grad:
            mu = sal_f.mean(dim=-1, keepdim=True)
            std = sal_f.std(dim=-1, keepdim=True, correction=0).clamp(min=1e-6)
            soft_gate = torch.sigmoid((sal_f - mu) / (0.5 * std))
            mask_out = hard_mask.detach() - soft_gate.detach() + soft_gate
        else:
            mask_out = hard_mask

        return mask_out.to(spectral_salience.dtype)

    @staticmethod
    def _project_tangent_orthogonal(z: torch.Tensor, dz: torch.Tensor) -> torch.Tensor:
        z_f = z.float()
        dz_f = dz.float()
        denom = (z_f * z_f).sum(dim=-1, keepdim=True).clamp(min=1e-30)
        proj1 = ((z_f * dz_f).sum(dim=-1, keepdim=True) / denom) * z_f
        dz_1 = dz_f - proj1
        proj2 = ((z_f * dz_1).sum(dim=-1, keepdim=True) / denom) * z_f
        return dz_1 - proj2

    @staticmethod
    def _retract_to_sphere(z_updated: torch.Tensor, z_ref: torch.Tensor) -> torch.Tensor:
        ref_norm = torch.norm(z_ref.float(), p=2, dim=-1, keepdim=True)
        new_norm = torch.norm(z_updated.float(), p=2, dim=-1, keepdim=True).clamp(min=1e-12)
        return torch.where(ref_norm > 0.0, z_updated.float() * (ref_norm / new_norm), z_updated.float())

    def forward_global_kv_hook(
        self,
        k_global: torch.Tensor,
        hidden_states: torch.Tensor,
        dt: float = 0.1,
        steps: int = 4,
        v_global: Optional[torch.Tensor] = None,
        q_global: Optional[torch.Tensor] = None,
        prope_layout: Optional[Literal["contiguous_prefix", "hf_split_half"]] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        orig_k_dtype = k_global.dtype
        orig_h_dtype = hidden_states.dtype

        _, k_nope = self.splitter.split(k_global, layout_override=prope_layout)

        spectral_salience = self.compute_nope_beltrami_salience(
            k_nope, q_global=q_global, k_global=k_global
        )
        keep_mask = self.compute_ultrametric_mask(spectral_salience)
        self.last_spectral_salience = spectral_salience.detach()
        self.last_keep_mask = keep_mask.detach()

        mask_4d = keep_mask.to(orig_k_dtype).unsqueeze(1).unsqueeze(-1)
        k_pruned = k_global * mask_4d
        if v_global is None:
            v_pruned = k_pruned
        else:
            v_pruned = v_global * mask_4d

        h_f = hidden_states.float()
        w_down = self.callosal_down.weight.float()
        z0 = F.linear(h_f, w_down)
        z = z0
        J = self.get_skew_triad()
        mask_3d = keep_mask.float().unsqueeze(-1)

        max_ortho = 0.0
        for _ in range(max(1, int(steps))):
            dz_raw = torch.matmul(z, J)
            dz_orth = self._project_tangent_orthogonal(z, dz_raw) * mask_3d
            with torch.no_grad():
                ortho_err = float((z * dz_orth).sum(dim=-1).abs().amax().item())
                if ortho_err > max_ortho:
                    max_ortho = ortho_err
            z_step = z + float(dt) * torch.tanh(dz_orth)
            if self.preserve_sphere_norm:
                z = torch.where(mask_3d > 0.0, self._retract_to_sphere(z_step, z0), z0)
            else:
                z = z_step

        with torch.no_grad():
            self.last_tangent_ortho_residual = max_ortho
            self.last_sphere_norm_drift = float(
                (torch.norm(z, p=2, dim=-1) - torch.norm(z0, p=2, dim=-1)).abs().amax().item()
            )

        w_up = self.callosal_up.weight.float()
        delta_h = F.linear(z, w_up).to(orig_h_dtype)
        return k_pruned, v_pruned, hidden_states + delta_h, keep_mask

    def forward(
        self,
        k_global: torch.Tensor,
        hidden_states: torch.Tensor,
        dt: float = 0.1,
        steps: int = 4,
        v_global: Optional[torch.Tensor] = None,
        q_global: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        return self.forward_global_kv_hook(
            k_global=k_global,
            hidden_states=hidden_states,
            dt=dt,
            steps=steps,
            v_global=v_global,
            q_global=q_global,
        )


# ============================================================================
# 4. Gemma 4 Beltrami Callosal Shell (Global Layer 29 + 5376 -> 4096 Bridge)
# ============================================================================


class Gemma4BeltramiCallosalShell(nn.Module):
    """
    Gemma 4 31B Left-Hemisphere Adelic + Beltrami Outlier-Shielded Callosal Shell Extractor.
    Hooks Global Layer 29 (50% network depth) and bridges `(B, 32, 5376)` -> `(B, 32, 4096)`
    for frozen `brain-ai` `CallosalConditioning` compatibility.
    """

    def __init__(
        self,
        d_model: int = 5376,
        callosal_cond_dim: int = 4096,
        target_tokens: int = 32,
        outlier_budget: int = 16,
        condensed_budget: int = 16,
        d_shell: int = 16,
        shield_radius: int = 2,
        viscous_nu: float = 0.05,
        hook_layer: int = 29,
        bridge_to_callosal_cond: bool = True,
        sidecar_path: Optional[str] = None,
    ):
        super().__init__()
        self.d_model = int(d_model)
        self.callosal_cond_dim = int(callosal_cond_dim)
        self.target_tokens = int(target_tokens)
        self.outlier_budget = int(outlier_budget)
        self.condensed_budget = int(condensed_budget)
        self.d_shell = int(d_shell)
        self.shield_radius = int(shield_radius)
        self.viscous_nu = float(viscous_nu)
        self.hook_layer = Gemma4_31B_Spec.snap_to_nearest_global_layer(hook_layer)
        self.bridge_to_callosal_cond = bool(bridge_to_callosal_cond)

        try:
            from .shell import BeltramiCallosalShell
        except ImportError:
            from darksnail.shell import BeltramiCallosalShell

        self.inner_shell = BeltramiCallosalShell(
            d_model=self.d_model,
            target_tokens=self.target_tokens,
            outlier_budget=self.outlier_budget,
            condensed_budget=self.condensed_budget,
            d_shell=self.d_shell,
            shield_radius=self.shield_radius,
            viscous_nu=self.viscous_nu,
            hook_layer=self.hook_layer,
            sidecar_path=sidecar_path,
        )

        p_bridge = self._build_isometric_callosal_bridge(self.d_model, self.callosal_cond_dim)
        self.register_buffer("callosal_bridge_proj", p_bridge, persistent=False)

    @staticmethod
    def _build_isometric_callosal_bridge(d_in: int, d_out: int) -> torch.Tensor:
        if d_in == d_out:
            return torch.eye(d_out, dtype=torch.float32)
        cache_key = (int(d_in), int(d_out))
        cached = _CALLOSAL_BRIDGE_PROJ_CACHE.get(cache_key)
        if cached is not None:
            return cached.clone()
        proj = torch.zeros((d_out, d_in), dtype=torch.float32)
        if d_in > d_out:
            rem = d_in - d_out
            direct = d_out - rem
            if direct > 0:
                idx_d = torch.arange(direct)
                proj[idx_d, idx_d] = 1.0
            idx_r = torch.arange(rem)
            inv_sqrt2 = 1.0 / math.sqrt(2.0)
            proj[direct + idx_r, direct + idx_r] = inv_sqrt2
            proj[direct + idx_r, direct + rem + idx_r] = inv_sqrt2
        else:
            idx = torch.arange(d_in)
            proj[idx, idx] = 1.0
        proj = proj.contiguous()
        _CALLOSAL_BRIDGE_PROJ_CACHE[cache_key] = proj
        return proj.clone()

    def project_to_callosal_4096(self, shell_5376: torch.Tensor) -> torch.Tensor:
        d_in = shell_5376.shape[-1]
        d_out = self.callosal_cond_dim
        if d_in == d_out:
            return shell_5376.float()
        x_f = shell_5376.float()
        rms_scale = math.sqrt(float(self.d_model) / float(d_out))
        if d_in == self.d_model and d_in < d_out:
            return F.pad(x_f * rms_scale, (0, d_out - d_in))
        if d_in == self.d_model and d_in > d_out and (d_in - d_out) <= d_out:
            rem = d_in - d_out
            direct = d_out - rem
            inv_sqrt2 = 1.0 / math.sqrt(2.0)
            paired = (
                x_f[..., direct : direct + rem] * inv_sqrt2
                + x_f[..., direct + rem : direct + 2 * rem] * inv_sqrt2
            )
            out = torch.cat([x_f[..., :direct], paired], dim=-1) if direct > 0 else paired
            return out * rms_scale
        proj = self.callosal_bridge_proj.to(device=shell_5376.device, dtype=torch.float32)
        return F.linear(x_f, proj) * rms_scale

    def lift_from_callosal_4096(self, shell_4096: torch.Tensor) -> torch.Tensor:
        d_in = self.d_model
        d_out = self.callosal_cond_dim
        if shell_4096.shape[-1] == d_in:
            return shell_4096.float()
        inv_scale = math.sqrt(float(d_out) / float(d_in))
        x_s = shell_4096.float() * inv_scale
        if shell_4096.shape[-1] == d_out and d_in < d_out:
            return x_s[..., :d_in].contiguous()
        if shell_4096.shape[-1] == d_out and d_in > d_out and (d_in - d_out) <= d_out:
            rem = d_in - d_out
            direct = d_out - rem
            inv_sqrt2 = 1.0 / math.sqrt(2.0)
            half_p = x_s[..., direct:] * inv_sqrt2
            return (
                torch.cat([x_s[..., :direct], half_p, half_p], dim=-1)
                if direct > 0
                else torch.cat([half_p, half_p], dim=-1)
            )
        proj = self.callosal_bridge_proj.to(device=shell_4096.device, dtype=torch.float32)
        return torch.matmul(x_s, proj)

    def forward(
        self,
        raw_latents: torch.Tensor,
        return_diagnostics: bool = False,
        bridge_to_callosal: Optional[bool] = None,
    ) -> Union[torch.Tensor, Tuple[torch.Tensor, Dict[str, Any]]]:
        use_bridge = self.bridge_to_callosal_cond if bridge_to_callosal is None else bool(bridge_to_callosal)
        shell_native, diag = self.inner_shell(raw_latents, return_diagnostics=True)
        diag["hook_layer"] = self.hook_layer
        diag["native_d_model"] = self.d_model
        diag["shell_native_5376"] = shell_native

        # Scale-normalized contraction/flux ratio rho in [0, 1] (eliminates post-RMSNorm tanh saturation to 1.0000)
        x_f = raw_latents.float()
        if x_f.dim() == 3 and x_f.shape[1] > 1:
            step_norm = torch.linalg.vector_norm(x_f[:, 1:, :] - x_f[:, :-1, :], ord=2, dim=-1)
            denom_norm = (
                torch.linalg.vector_norm(x_f[:, 1:, :], ord=2, dim=-1)
                + torch.linalg.vector_norm(x_f[:, :-1, :], ord=2, dim=-1)
                + 1e-6
            )
            rel_flux = (step_norm / denom_norm).clamp(0.0, 1.0)
            q90 = torch.quantile(rel_flux.reshape(-1), 0.90)
            rho = float((0.65 * rel_flux.mean() + 0.35 * q90).clamp(0.0, 1.0).item())
        else:
            rho = 0.0

        diag["zeno_flux_raw"] = float(diag.get("zeno_flux", 0.0))
        diag["zeno_flux"] = rho
        diag["contraction_ratio"] = rho

        if use_bridge:
            shell_out = self.project_to_callosal_4096(shell_native)
            diag["bridged_d_model"] = self.callosal_cond_dim
        else:
            shell_out = shell_native
            diag["bridged_d_model"] = self.d_model

        if return_diagnostics:
            return shell_out, diag
        return shell_out


# ============================================================================
# 5. SurgicalGemma4Attention (Gemma 4 Global Layer Ultrametric + DarkSnail Surgery)
# ============================================================================

_CALLOSAL_BRIDGE_PROJ_CACHE: Dict[Tuple[int, int], torch.Tensor] = {}
_ROUTER_BB_CACHE: Dict[int, torch.Tensor] = {}
_ROUTER_RH_CACHE: Dict[Tuple[int, int, int], torch.Tensor] = {}


def _get_topology_module() -> Any:
    """
    Audit Fix #1: Loads `llama_surgery.topology` without triggering `llama_surgery/__init__.py`
    (which eagerly imports `transformers.Trainer`), with zero recursive self-calls or temp paths.
    Also registers a lazy-loading `llama_surgery` package entry in `sys.modules` so subsequent
    `from llama_surgery.topology import ...` statements across the codebase resolve instantaneously.
    """
    import importlib.util
    import sys
    import types

    if "_darksnail_ls_topology" in sys.modules:
        return sys.modules["_darksnail_ls_topology"]

    here = Path(__file__).resolve().parent
    search_roots = [here.parent, here, Path.cwd()] + [Path(sp) for sp in sys.path if sp]
    for root in search_roots:
        for sub in ("llama_surgery", "ultrametric"):
            cand = root / sub / "topology.py"
            if cand.exists():
                spec = importlib.util.spec_from_file_location("_darksnail_ls_topology", str(cand))
                if spec and spec.loader:
                    mod = importlib.util.module_from_spec(spec)
                    sys.modules["_darksnail_ls_topology"] = mod
                    spec.loader.exec_module(mod)
                    if sub == "llama_surgery":
                        sys.modules.setdefault("llama_surgery.topology", mod)
                        if "llama_surgery" not in sys.modules:
                            pkg_dir = cand.parent
                            init_py = pkg_dir / "__init__.py"
                            pkg = types.ModuleType("llama_surgery")
                            pkg.__path__ = [str(pkg_dir)]
                            pkg.__file__ = str(init_py)
                            pkg.__package__ = "llama_surgery"
                            pkg.topology = mod  # type: ignore[attr-defined]

                            def _lazy_ls_getattr(
                                name: str,
                                _pkg: types.ModuleType = pkg,
                                _init_py: Path = init_py,
                            ) -> Any:
                                _pkg.__dict__.pop("__getattr__", None)
                                if _init_py.exists():
                                    init_spec = importlib.util.spec_from_file_location(
                                        "llama_surgery",
                                        str(_init_py),
                                        submodule_search_locations=[str(_init_py.parent)],
                                    )
                                    if init_spec and init_spec.loader:
                                        init_spec.loader.exec_module(_pkg)
                                if name in _pkg.__dict__:
                                    return _pkg.__dict__[name]
                                raise AttributeError(f"module 'llama_surgery' has no attribute {name!r}")

                            pkg.__getattr__ = _lazy_ls_getattr  # type: ignore[attr-defined]
                            sys.modules["llama_surgery"] = pkg
                    return mod

    from llama_surgery import topology as mod
    return mod


# Pre-register lightweight `llama_surgery.topology` on import so downstream imports avoid Trainer stall
try:
    _top_mod = _get_topology_module()
    TriadTopologyRouter = getattr(_top_mod, "TriadTopologyRouter", getattr(_top_mod, "DynamicTopologyRouter", None))
except Exception:
    TriadTopologyRouter = None


def _init_router_haar_dct_spectral_hash(router: nn.Module, seed: int = 0) -> None:
    """
    Audit Fix #3: Deterministic Orthonormal Haar-DCT Spectral Hyperplane Initialization
    for zero-shot / sidecar-free Bruhat-Tits routing on `google/gemma-4-31B`.

    Why this is essential:
    `DynamicTopologyRouter(init_mode="collapse")` sets `route_heads.weight = 0` and
    `route_heads.bias = [+5.0, -5.0]` so that 100% of tokens collapse into branch 0 at
    Step 0 of training. If evaluated without a pre-trained `.safetensors` sidecar,
    `"collapse"` assigns every token `branch_id == 0`, producing a 100% dense mask at
    every depth `r in {2, 3, 4, 5}`!
    In contrast, `"haar_dct"` initializes:
      - `backbone` as a symmetric `0.5 * (q_nope + k_nope)` locality-sensitive projector
        (so queries and keys in the same semantic subspace map to the same tree path!),
      - `route_heads.weight` as QR-orthonormalized multi-scale Haar/DCT spectral hyperplanes
        with zero bias (`route_heads.bias = 0`), and
      - `triad_readout` with small orthogonal weights (`gain = 0.25 / sqrt(d_shell)`),
    yielding genuine hierarchical Bruhat-Tits tree partitions (`~1 / p^r` branch collision)
    immediately at Step 0 even before KL distillation warmup.
    """
    with torch.no_grad():
        in_dim = int(router.in_dim)
        half_d = in_dim // 2
        if 2 * half_d == in_dim and half_d > 0:
            w_bb = _ROUTER_BB_CACHE.get(in_dim)
            if w_bb is None:
                w_bb = torch.zeros((in_dim, in_dim), dtype=torch.float32)
                eye_h = torch.eye(half_d, dtype=torch.float32) * (1.0 / math.sqrt(2.0))
                w_bb[:half_d, :half_d] = eye_h
                w_bb[:half_d, half_d:] = eye_h
                w_bb[half_d:, :half_d] = eye_h
                w_bb[half_d:, half_d:] = -eye_h
                _ROUTER_BB_CACHE[in_dim] = w_bb
        else:
            w_bb = torch.zeros((in_dim, in_dim), dtype=torch.float32)
            nn.init.orthogonal_(w_bb, gain=1.0)
        router.backbone.weight.copy_(w_bb.to(router.backbone.weight.dtype))
        if router.backbone.bias is not None:
            nn.init.zeros_(router.backbone.bias)

        # Build deterministic DCT/Haar hyperplane projections per head
        total_out = router.route_heads.weight.shape[0]
        rh_key = (in_dim, int(total_out), int(seed) % 2)
        w_rh = _ROUTER_RH_CACHE.get(rh_key)
        if w_rh is None:
            idx = torch.arange(in_dim, dtype=torch.float32).unsqueeze(0)
            k_freq = torch.arange(1, total_out + 1, dtype=torch.float32).unsqueeze(1)
            haar = torch.where(((torch.arange(in_dim) + int(seed)) % 2) == 0, 1.0, -1.0).float().unsqueeze(0)
            raw = torch.cos(math.pi * (idx + 0.5) * k_freq / float(in_dim)) * haar
            w_rh = (F.normalize(raw, p=2, dim=-1) * 1.5).contiguous()
            _ROUTER_RH_CACHE[rh_key] = w_rh
        router.route_heads.weight.copy_(w_rh.to(router.route_heads.weight.dtype))
        if router.route_heads.bias is not None:
            nn.init.zeros_(router.route_heads.bias)

        if getattr(router, "triad_readout", None) is not None:
            M = int(router.d_shell)
            nn.init.normal_(router.triad_readout, mean=0.0, std=0.15 / math.sqrt(max(1, M)))


def _repeat_kv(hidden_states: torch.Tensor, n_rep: int) -> torch.Tensor:
    batch, num_key_value_heads, slen, head_dim = hidden_states.shape
    if n_rep == 1:
        return hidden_states
    hidden_states = hidden_states[:, :, None, :, :].expand(
        batch, num_key_value_heads, n_rep, slen, head_dim
    )
    return hidden_states.reshape(batch, num_key_value_heads * n_rep, slen, head_dim)


# ============================================================================
# 4B. Self-Contained Riemannian Optimization, Shielding & Blind-Head Primitives
# ============================================================================


def project_simplex_box(
    v: torch.Tensor,
    lower: float = 0.05,
    upper: float = 1.0,
    target_sum: Optional[float] = None,
    tol: float = 1e-12,
    max_iter: int = 80,
) -> torch.Tensor:
    """
    Exact Euclidean projection onto the bounded hyperplane (Simplex-Box / Knapsack):
        C = { z in [lower, upper]^d : sum_i z_i = target_sum }
    (HeadWiseKV arXiv:2609.02029 / Dai-Fletcher SLBQP).

    Uses optional `fortchuck.project_linear_box` fast path when installed, with an exact
    100% self-contained float64 bisection fallback for standalone Colab execution.
    """
    orig_dtype = v.dtype
    orig_device = v.device
    v_flat = v.reshape(-1)
    d = int(v_flat.numel())
    if d == 0:
        return v.clone()

    lo = float(lower)
    hi = float(upper)
    if lo > hi:
        raise ValueError(f"lower ({lo}) must be <= upper ({hi})")
    b = float(target_sum) if target_sum is not None else float(v_flat.float().sum().item())
    b = max(d * lo, min(d * hi, b))

    # Optional fortchuck fast path (falls back transparently if not installed)
    if not v.is_cuda:
        try:
            import numpy as np
            import fortchuck  # type: ignore[import-not-found]

            if hasattr(fortchuck, "project_linear_box"):
                v_np = np.ascontiguousarray(v_flat.detach().cpu().double().numpy())
                l_np = np.full(d, lo, dtype=np.float64)
                u_np = np.full(d, hi, dtype=np.float64)
                a_np = np.ones(d, dtype=np.float64)
                z_np, _nu = fortchuck.project_linear_box(v_np, l_np, u_np, a_np, b)
                z_t = torch.from_numpy(np.asarray(z_np, dtype=np.float64)).to(
                    device=orig_device, dtype=orig_dtype
                )
                return z_t.view_as(v)
        except Exception:
            pass

    v64 = v_flat.detach().to(torch.float64)
    lam_lo = float((v64.min() - hi).item()) - 1.0
    lam_hi = float((v64.max() - lo).item()) + 1.0

    for _ in range(max_iter):
        lam_mid = 0.5 * (lam_lo + lam_hi)
        z_mid = torch.clamp(v64 - lam_mid, min=lo, max=hi)
        s_mid = float(z_mid.sum().item())
        if abs(s_mid - b) <= tol:
            break
        if s_mid > b:
            lam_lo = lam_mid
        else:
            lam_hi = lam_mid

    lam_star = 0.5 * (lam_lo + lam_hi)
    z_out = torch.clamp(v64 - lam_star, min=lo, max=hi)
    return z_out.to(device=orig_device, dtype=orig_dtype).view_as(v)


def cayley_stiefel_step(
    X: torch.Tensor,
    G: torch.Tensor,
    lr: float,
    eps: float = 1e-8,
) -> torch.Tensor:
    """
    Exact Tall-Stiefel Cayley retraction step (Skewon arXiv:2608.06218 / Stiefel-AdamW arXiv:2609.21039).

    Supports both column-orthonormal matrices X of shape `(..., n, p)` with `p <= n` (`X^T X = I_p`)
    and row-orthonormal PyTorch weight matrices of shape `(..., p, n)` with `p <= n` (`X X^T = I_p`,
    e.g., `shell_inject` `(H, L, M, in_dim)` or `callosal_down.weight` `(bridge_dim, d_model)`).
    Uses the O(n p^2 + p^3) Woodbury / Wen-Yin Cayley formula to maintain exact orthogonality.
    """
    orig_dtype = X.dtype
    if X.dim() < 2:
        return (X.float() - float(lr) * G.float()).to(orig_dtype)

    transposed = X.shape[-2] < X.shape[-1]
    X_f = X.float().transpose(-2, -1) if transposed else X.float()
    G_f = G.float().transpose(-2, -1) if transposed else G.float()
    # Now X_f has shape (..., n, p) with n >= p
    n, p = X_f.shape[-2], X_f.shape[-1]
    tau = float(lr)

    # Tangent projection: Z = G - X * sym(X^T G)
    XtG = torch.matmul(X_f.transpose(-2, -1), G_f)
    sym_XtG = 0.5 * (XtG + XtG.transpose(-2, -1))
    Z = G_f - torch.matmul(X_f, sym_XtG)

    # Woodbury Cayley transform: W_skew = Z X^T - X Z^T = U V^T
    # Y = X - tau * U @ (I_{2p} + (tau / 2) * V^T U)^{-1} @ (V^T X)
    U = torch.cat([Z, X_f], dim=-1)    # (..., n, 2p)
    V = torch.cat([X_f, -Z], dim=-1)   # (..., n, 2p)

    VtU = torch.matmul(V.transpose(-2, -1), U)  # (..., 2p, 2p)
    VtX = torch.matmul(V.transpose(-2, -1), X_f)  # (..., 2p, p)
    eye_2p = torch.eye(2 * p, device=X_f.device, dtype=torch.float32)
    lhs = eye_2p + (0.5 * tau) * VtU
    if eps > 0.0:
        lhs = lhs + eps * eye_2p

    rhs = torch.linalg.solve(lhs, VtX)  # (..., 2p, p)
    Y = X_f - tau * torch.matmul(U, rhs)

    if transposed:
        Y = Y.transpose(-2, -1)
    return Y.to(orig_dtype)


class StiefelAdamW(torch.optim.Optimizer):
    """
    Self-contained Riemannian Stiefel-AdamW optimizer (arXiv:2609.21039, arXiv:2608.06218).

    Applies tangent-projected adaptive momentum + exact Cayley retraction on parameter groups
    marked `stiefel=True` (keeping `X X^T = I_p` orthonormal throughout router warmup), and
    standard decoupled AdamW on Euclidean parameter groups (`stiefel=False`).
    """

    def __init__(
        self,
        params: Any,
        lr: float = 2e-3,
        betas: Tuple[float, float] = (0.9, 0.999),
        eps: float = 1e-8,
        weight_decay: float = 0.01,
        stiefel: bool = False,
    ):
        defaults = dict(
            lr=float(lr),
            betas=betas,
            eps=float(eps),
            weight_decay=float(weight_decay),
            stiefel=bool(stiefel),
        )
        super().__init__(params, defaults)

    @torch.no_grad()
    def step(self, closure: Optional[Any] = None) -> Optional[torch.Tensor]:
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        for group in self.param_groups:
            lr = float(group["lr"])
            beta1, beta2 = group["betas"]
            eps = float(group["eps"])
            wd = float(group["weight_decay"])
            is_stiefel = bool(group.get("stiefel", False))

            for p in group["params"]:
                if p.grad is None:
                    continue
                grad = p.grad.float()
                state = self.state[p]
                if len(state) == 0:
                    state["step"] = 0
                    state["exp_avg"] = torch.zeros_like(p, dtype=torch.float32)
                    state["exp_avg_sq"] = torch.zeros_like(p, dtype=torch.float32)

                state["step"] += 1
                step_t = state["step"]
                exp_avg = state["exp_avg"]
                exp_avg_sq = state["exp_avg_sq"]

                bias_corr1 = 1.0 - beta1 ** step_t
                bias_corr2 = 1.0 - beta2 ** step_t

                if is_stiefel and p.dim() >= 2:
                    # Project gradient onto Stiefel tangent space before updating momentum
                    x_f = p.data.float()
                    transposed = x_f.shape[-2] < x_f.shape[-1]
                    x_c = x_f.transpose(-2, -1) if transposed else x_f
                    g_c = grad.transpose(-2, -1) if transposed else grad
                    xtg = torch.matmul(x_c.transpose(-2, -1), g_c)
                    g_tan_c = g_c - torch.matmul(x_c, 0.5 * (xtg + xtg.transpose(-2, -1)))
                    g_tan = g_tan_c.transpose(-2, -1) if transposed else g_tan_c

                    exp_avg.mul_(beta1).add_(g_tan, alpha=1.0 - beta1)
                    exp_avg_sq.mul_(beta2).addcmul_(g_tan, g_tan, value=1.0 - beta2)

                    denom = (exp_avg_sq.sqrt() / math.sqrt(bias_corr2)).add_(eps)
                    direction = (exp_avg / bias_corr1) / denom
                    # Retract via exact Tall-Stiefel Cayley transform
                    p_new = cayley_stiefel_step(p.data, direction, lr=lr)
                    p.data.copy_(p_new)
                else:
                    if wd != 0.0:
                        p.data.mul_(1.0 - lr * wd)
                    exp_avg.mul_(beta1).add_(grad, alpha=1.0 - beta1)
                    exp_avg_sq.mul_(beta2).addcmul_(grad, grad, value=1.0 - beta2)
                    denom = (exp_avg_sq.sqrt() / math.sqrt(bias_corr2)).add_(eps)
                    step_size = lr / bias_corr1
                    p.data.addcdiv_(exp_avg, denom, value=-step_size)

        return loss


def morse_mad_zscore(
    x: torch.Tensor,
    *,
    apply_morse: bool = True,
    mad_floor: float = 1e-6,
    strict_peaks_only: bool = True,
) -> torch.Tensor:
    """
    Self-contained 3-point Discrete Morse strict extremum gate + robust MAD z-score.

    - Robust MAD scaling (`1.4826 * median(|x - median(x)|)`) eliminates repeated-haystack
      `std()` inflation when 55x repeated filler coexists with an isolated needle.
    - When `apply_morse=True`, enforces the 3-point Discrete Morse criterion
      `(v_t - v_{t-1}) * (v_t - v_{t+1}) > 0` (strict peaks when `strict_peaks_only=True`),
      producing exact `0.0` residual on monotone ramps and flat plateaus.
    """
    x_f = x.float()
    S = x_f.shape[-1]
    if S == 0:
        return x_f

    med = x_f.median(dim=-1, keepdim=True).values
    abs_dev = (x_f - med).abs()
    mad = abs_dev.median(dim=-1, keepdim=True).values
    mean_dev = abs_dev.mean(dim=-1, keepdim=True).clamp(min=mad_floor)
    scale = torch.where(mad > mad_floor, 1.4826 * mad, mean_dev)
    z = (x_f - med) / scale

    if not apply_morse or S < 3:
        return z

    d_prev = x_f[..., 1:-1] - x_f[..., :-2]
    d_next = x_f[..., 1:-1] - x_f[..., 2:]
    if strict_peaks_only:
        is_ext = (d_prev > 0.0) & (d_next > 0.0)
    else:
        is_ext = (d_prev * d_next) > 0.0

    mask = torch.zeros_like(x_f, dtype=torch.bool)
    mask[..., 1:-1] = is_ext
    return torch.where(mask, z, torch.zeros_like(z))


def swa_center_knope(k_nope: torch.Tensor, kernel_size: int = 256) -> torch.Tensor:
    """
    Subtracts causal/local moving average from `k_nope` (`arXiv:2609.38109`), removing the
    implicit piecewise-linear inner-product decay induced by 5 stacked SWA layers (`W_eff ~ 5120`)
    while preserving sharp semantic needle spikes.
    """
    k_f = k_nope.float()
    if k_f.dim() != 4:
        return k_f - k_f.mean(dim=-2, keepdim=True)
    B, H, S, D = k_f.shape
    if S < 4 or kernel_size <= 1:
        return k_f - k_f.mean(dim=-2, keepdim=True)

    k_eff = min(int(kernel_size), S)
    if k_eff % 2 == 0:
        k_eff = max(1, k_eff - 1)
    if k_eff <= 1:
        return k_f - k_f.mean(dim=-2, keepdim=True)

    pad = k_eff // 2
    x_t = k_f.reshape(B * H, S, D).transpose(1, 2)  # (B*H, D, S)
    x_pad = F.pad(x_t, (pad, pad), mode="replicate")
    local_mean = F.avg_pool1d(x_pad, kernel_size=k_eff, stride=1).transpose(1, 2).reshape(B, H, S, D)
    return k_f - local_mean


def compute_topocompress_ppr_block_salience(
    k_blk_nope: torch.Tensor,
    s0: torch.Tensor,
    *,
    beta: float = 0.35,
    eta: float = 0.30,
    steps: int = 2,
) -> torch.Tensor:
    """
    TopoCompress 2-step Personalized PageRank (arXiv:2608.30811) over the `NB x NB`
    hybrid sequential-plus-semantic block transition graph:
        W = beta * W_seq + (1 - beta) * W_sem,   P = D^{-1} W
        s^{(m+1)} = (1 - eta) * s^{(0)} + eta * P^T s^{(m)}
    Supports native GQA broadcasting when `k_blk_nope` has `H_kv` heads and `s0` has `H_q` heads
    (computing the `NB x NB` transition matrix strictly once per KV head).
    """
    B, H_k, NB, _ = k_blk_nope.shape
    H_s = s0.shape[1]
    s0_f = s0.float()
    if NB <= 2 or steps <= 0:
        return s0_f

    dev = k_blk_nope.device
    k_unit = F.normalize(k_blk_nope.float(), p=2, dim=-1, eps=1e-6)
    sim = torch.matmul(k_unit, k_unit.transpose(-2, -1))  # (B, H_k, NB, NB)
    eye = torch.eye(NB, device=dev, dtype=torch.bool).unsqueeze(0).unsqueeze(0)
    w_sem = F.relu(sim).masked_fill(eye, 0.0)

    idx = torch.arange(NB, device=dev)
    w_seq = ((idx.unsqueeze(0) - idx.unsqueeze(1)).abs() == 1).float().unsqueeze(0).unsqueeze(0)

    W = float(beta) * w_seq + (1.0 - float(beta)) * w_sem
    row_sum = W.sum(dim=-1, keepdim=True).clamp(min=1e-6)
    P = W / row_sum  # (B, H_k, NB, NB)

    if H_k != H_s and H_s % H_k == 0:
        G = H_s // H_k
        s0_g = s0_f.view(B, H_k, G, NB)
        s_g = s0_g
        for _ in range(int(steps)):
            # (P^T @ s) == (s @ P) for row-vectors s
            propagated = torch.matmul(s_g, P)
            s_g = (1.0 - float(eta)) * s0_g + float(eta) * propagated
        return s_g.reshape(B, H_s, NB)

    s = s0_f
    for _ in range(int(steps)):
        propagated = torch.matmul(P.transpose(-2, -1), s.unsqueeze(-1)).squeeze(-1)
        s = (1.0 - float(eta)) * s0_f + float(eta) * propagated
    return s


def select_mmr_diverse_blocks(
    blk_sal: torch.Tensor,
    k_blk_nope: torch.Tensor,
    k: int,
    *,
    lambda_1: float = 0.15,
    lambda_2: float = -0.35,
    blk_std: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """
    Diversity-Aware Layer-Wise MMR block selection (arXiv:2609.30738):
        U(i | S) = mu_i + lambda_1 * sigma_i + lambda_2 * max_{j in S} cos(k_i, k_j)
    Accepts 1D `blk_sal` of shape `(M,)` and `k_blk_nope` of shape `(M, D)` over interior
    candidate blocks, returning the `min(k, M)` selected local indices (unsorted `int64`).
    """
    M = int(blk_sal.shape[0])
    k_eff = min(max(0, int(k)), M)
    if k_eff == 0:
        return torch.empty((0,), dtype=torch.long, device=blk_sal.device)

    base = blk_sal.float().clone()
    if blk_std is not None and float(lambda_1) != 0.0:
        base = base + float(lambda_1) * blk_std.float()

    k_unit = F.normalize(k_blk_nope.float(), p=2, dim=-1, eps=1e-6)
    sim_mat = torch.matmul(k_unit, k_unit.t())  # (M, M)

    chosen: List[int] = []
    used = torch.zeros(M, dtype=torch.bool, device=blk_sal.device)
    max_sim = torch.zeros(M, dtype=torch.float32, device=blk_sal.device)

    for step_i in range(k_eff):
        if step_i == 0:
            score = base
        else:
            score = base + float(lambda_2) * max_sim
        score = score.masked_fill(used, float("-inf"))
        best = int(score.argmax().item())
        chosen.append(best)
        used[best] = True
        max_sim = torch.maximum(max_sim, sim_mat[:, best])

    return torch.tensor(chosen, dtype=torch.long, device=blk_sal.device)


def select_mmr_diverse_blocks_batched(
    blk_sal: torch.Tensor,
    k_blk_nope: torch.Tensor,
    k: int,
    *,
    lambda_1: float = 0.15,
    lambda_2: float = -0.35,
    blk_std: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """
    Fully vectorized, GPU-native, zero-sync batched MMR block selection over `(B, H, M)`.

    Supports GQA `k_blk_nope` of shape `(B, H_kv, M, D)` or `(B, H, M, D)` without duplicating
    the `(M, M)` cosine similarity matrix across query heads.
    Returns `(B, H, min(k, M))` int64 selected local indices in selection order.
    """
    B, H, M = blk_sal.shape
    dev = blk_sal.device
    k_eff = min(max(0, int(k)), M)
    if k_eff == 0:
        return torch.empty((B, H, 0), dtype=torch.long, device=dev)

    base = blk_sal.float()
    if blk_std is not None and float(lambda_1) != 0.0:
        base = base + float(lambda_1) * blk_std.float()

    H_k = k_blk_nope.shape[1]
    k_unit = F.normalize(k_blk_nope.float(), p=2, dim=-1, eps=1e-6)
    sim_mat = torch.matmul(k_unit, k_unit.transpose(-2, -1))  # (B, H_k, M, M)
    gqa_shared = (H_k != H) and (H % H_k == 0)
    G = H // H_k if gqa_shared else 1

    used = torch.zeros((B, H, M), dtype=torch.bool, device=dev)
    max_sim = torch.zeros((B, H, M), dtype=torch.float32, device=dev)
    chosen_cols: List[torch.Tensor] = []

    for step_i in range(k_eff):
        score = base if step_i == 0 else (base + float(lambda_2) * max_sim)
        score = score.masked_fill(used, float("-inf"))
        best = score.argmax(dim=-1, keepdim=True)  # (B, H, 1)
        chosen_cols.append(best)
        used.scatter_(-1, best, True)
        if step_i + 1 < k_eff:
            if gqa_shared:
                best_g = best.view(B, H_k, G, 1, 1).expand(B, H_k, G, 1, M)
                sim_view = sim_mat.unsqueeze(2).expand(B, H_k, G, M, M)
                sim_best = torch.gather(sim_view, dim=3, index=best_g).reshape(B, H, M)
            else:
                sim_best = torch.gather(sim_mat, dim=2, index=best.unsqueeze(-1).expand(B, H, 1, M)).squeeze(2)
            max_sim = torch.maximum(max_sim, sim_best)

    return torch.cat(chosen_cols, dim=-1)


def quantize_keys_4bit_group(
    k: torch.Tensor,
    group_size: int = 32,
) -> Tuple[torch.Tensor, torch.Tensor, int]:
    """
    4-bit symmetric group quantization for Blind-Head Max-Scoring Repair (arXiv:2611.21917).
    Quantizes the last dimension into signed 4-bit integers in `[-7, 7]` stored as `int8`
    alongside per-group scales (`< 0.4%` KV overhead on 4/40 flagged blind heads).
    """
    k_f = k.float()
    D = int(k_f.shape[-1])
    gs = max(1, min(int(group_size), D))
    pad = (gs - (D % gs)) % gs
    if pad > 0:
        k_f = F.pad(k_f, (0, pad), value=0.0)
    D_pad = k_f.shape[-1]
    n_groups = D_pad // gs
    k_grp = k_f.view(*k_f.shape[:-1], n_groups, gs)
    amax = k_grp.abs().amax(dim=-1, keepdim=True).clamp(min=1e-8)
    scale = amax / 7.0
    q4 = torch.round(k_grp / scale).clamp(-7.0, 7.0).to(torch.int8)
    return q4, scale.to(torch.float16), D


def score_blocks_4bit_max(
    q: torch.Tensor,
    k_q4: torch.Tensor,
    scales: torch.Tensor,
    orig_dim: int,
    *,
    route_block: int = 128,
    sm_scale: float = 1.0,
) -> torch.Tensor:
    """
    Evaluates the 4-bit group-quantized block max-scorer (arXiv:2611.21917):
        M_hat_b(q) = max_{t in B_b} <q, k_hat_t> * sm_scale
    Eliminates 1/R_B block-mean needle dilution on flagged blind KV heads.

    Args:
        q: `(B, H, Q, D)` query tensor
        k_q4: `(B, H_k, S, n_groups, gs)` int8 quantized keys
        scales: `(B, H_k, S, n_groups, 1)` fp16 per-group scales
        orig_dim: original head_dim `D`
        route_block: block size `R_B`
        sm_scale: attention scale factor
    Returns:
        block_max_scores: `(B, H, Q, NB)` float32 tensor
    """
    k_deq = (k_q4.float() * scales.float()).flatten(-2)[..., :orig_dim]  # (B, H_k, S, D)
    B, H, Q, _ = q.shape
    H_k, S = k_deq.shape[1], k_deq.shape[2]
    if H_k != H:
        k_deq = _repeat_kv(k_deq, max(1, H // max(1, H_k)))

    RB = max(1, int(route_block))
    NB = -(-S // RB)
    scores = torch.matmul(q.float(), k_deq.transpose(-2, -1)) * float(sm_scale)  # (B, H, Q, S)
    pad_len = NB * RB - S
    if pad_len > 0:
        scores = F.pad(scores, (0, pad_len), value=float("-inf"))
    return scores.view(B, H, Q, NB, RB).max(dim=-1).values


def diagnose_blind_heads_ig(
    q_per_layer: Sequence[torch.Tensor],
    k_per_layer: Sequence[torch.Tensor],
    v_per_layer: Sequence[torch.Tensor],
    selected_block_masks: Sequence[torch.Tensor],
    *,
    route_block: int = 128,
    sm_scale: float = 1.0,
    m_steps: int = 16,
    top_k_blind: int = 4,
    num_kv_heads: Optional[int] = None,
) -> Dict[str, Any]:
    """
    16-point Midpoint Integrated-Gradients Blind-Head Diagnostic (Zhang & Chen, arXiv:2611.21917).

    Interpolates per-(layer, kv_head) gate `g_u in [0, 1]` between the deployed block selector
    attention output `O_sel` and the exact-mass oracle `O_oracle` (selecting the same block
    budget using exact within-block attention mass `M_b^*(q) = sum_{j in B_b} alpha_j(q)`).
    Computes:
        Gamma_u = (1/m) * sum_{r=1}^m dJ/dg_u |_{g = ((r - 0.5)/m) * 1}
    where `J(g) = -MSE(O(g), O_dense)` measures retrieval recovery gain.
    Returns ranked `(layer_idx, kv_head_idx)` blind heads plus exact completeness error.
    """
    n_layers = len(q_per_layer)
    if n_layers == 0:
        return {"attributions": [], "blind_heads": [], "completeness_error": 0.0}

    units: List[Tuple[int, int, torch.Tensor, torch.Tensor, torch.Tensor]] = []
    RB = max(1, int(route_block))

    with torch.no_grad():
        for l_idx in range(n_layers):
            q = q_per_layer[l_idx].float()
            k = k_per_layer[l_idx].float()
            v = v_per_layer[l_idx].float()
            sel_blk = selected_block_masks[l_idx].bool()  # (B, H_q, Q, NB) or (B, H_q, NB, NB)

            B, H_q, Q, D = q.shape
            S = k.shape[2]
            H_kv = int(num_kv_heads) if num_kv_heads is not None else int(k.shape[1])
            g_size = max(1, H_q // max(1, H_kv))
            k_full = _repeat_kv(k, g_size) if k.shape[1] != H_q else k
            v_full = _repeat_kv(v, g_size) if v.shape[1] != H_q else v

            NB = -(-S // RB)
            scores = torch.matmul(q, k_full.transpose(-2, -1)) * float(sm_scale)  # (B, H_q, Q, S)
            idx_q = torch.arange(S - Q, S, device=q.device)
            idx_k = torch.arange(S, device=q.device)
            causal = (idx_k.unsqueeze(0) <= idx_q.unsqueeze(1)).unsqueeze(0).unsqueeze(0)
            scores_c = scores.masked_fill(~causal, float("-inf"))
            w_dense = F.softmax(scores_c, dim=-1).nan_to_num(0.0)
            o_dense = torch.matmul(w_dense, v_full)  # (B, H_q, Q, D)

            # Expand block-level selection mask to token level
            if sel_blk.shape[2] == NB and Q != NB:
                qb_for_q = idx_q // RB
                sel_q_blk = sel_blk[:, :, qb_for_q, :]  # (B, H_q, Q, NB)
            else:
                sel_q_blk = sel_blk[:, :, :Q, :NB]
            sel_tok = sel_q_blk.repeat_interleave(RB, dim=-1)[..., :S] & causal

            # Compute exact-mass oracle mask at the identical per-row block budget
            pad_len = NB * RB - S
            w_pad = F.pad(w_dense, (0, pad_len), value=0.0) if pad_len > 0 else w_dense
            blk_mass = w_pad.view(B, H_q, Q, NB, RB).sum(dim=-1)  # (B, H_q, Q, NB)
            k_budget = sel_q_blk.sum(dim=-1).clamp(min=1, max=NB)  # (B, H_q, Q)
            max_k_b = int(k_budget.max().item())
            _, oracle_top = blk_mass.topk(max_k_b, dim=-1)
            rank_idx = torch.arange(max_k_b, device=q.device).view(1, 1, 1, max_k_b)
            valid_top = rank_idx < k_budget.unsqueeze(-1)
            oracle_q_blk = torch.zeros_like(sel_q_blk)
            oracle_q_blk.scatter_(-1, oracle_top, valid_top)
            oracle_tok = oracle_q_blk.repeat_interleave(RB, dim=-1)[..., :S] & causal

            # Output under selector vs oracle
            w_sel = F.softmax(scores_c.masked_fill(~sel_tok, float("-inf")), dim=-1).nan_to_num(0.0)
            o_sel = torch.matmul(w_sel, v_full)
            w_ora = F.softmax(scores_c.masked_fill(~oracle_tok, float("-inf")), dim=-1).nan_to_num(0.0)
            o_ora = torch.matmul(w_ora, v_full)

            for h_kv in range(H_kv):
                h0 = h_kv * g_size
                h1 = min(H_q, (h_kv + 1) * g_size)
                units.append((l_idx, h_kv, o_dense[:, h0:h1], o_sel[:, h0:h1], o_ora[:, h0:h1]))

    n_units = len(units)
    dev = units[0][2].device
    gammas = torch.zeros(n_units, dtype=torch.float64, device=dev)
    m = max(1, int(m_steps))

    def _eval_objective(g_vec: torch.Tensor) -> torch.Tensor:
        total = torch.zeros((), dtype=torch.float64, device=dev)
        for u_i, (_, _, o_d, o_s, o_o) in enumerate(units):
            o_interp = (1.0 - g_vec[u_i]) * o_s.double() + g_vec[u_i] * o_o.double()
            total = total - ((o_interp - o_d.double()) ** 2).mean()
        return total

    # 16-point midpoint Integrated Gradients
    for r_step in range(1, m + 1):
        alpha = (r_step - 0.5) / float(m)
        g_vec = torch.full((n_units,), alpha, dtype=torch.float64, device=dev, requires_grad=True)
        j_val = _eval_objective(g_vec)
        grad_g = torch.autograd.grad(j_val, g_vec)[0]
        gammas = gammas + grad_g.detach() / float(m)

    with torch.no_grad():
        j_0 = float(_eval_objective(torch.zeros(n_units, dtype=torch.float64, device=dev)).item())
        j_1 = float(_eval_objective(torch.ones(n_units, dtype=torch.float64, device=dev)).item())
        completeness_err = abs(float(gammas.sum().item()) - (j_1 - j_0))

    attributions = [
        {"layer_idx": units[i][0], "kv_head": units[i][1], "gamma": float(gammas[i].item())}
        for i in range(n_units)
    ]
    attributions.sort(key=lambda item: item["gamma"], reverse=True)
    blind_heads = [
        (item["layer_idx"], item["kv_head"]) for item in attributions[: max(0, int(top_k_blind))]
    ]
    return {
        "attributions": attributions,
        "blind_heads": blind_heads,
        "total_oracle_gain": float(j_1 - j_0),
        "completeness_error": float(completeness_err),
    }


_COBS_SKETCH_CACHE: Dict[Tuple[int, int, str], torch.Tensor] = {}


def _get_cobs_dct_sketch(d_in: int, l_dim: int, device: torch.device) -> torch.Tensor:
    key = (int(d_in), int(l_dim), str(device))
    cached = _COBS_SKETCH_CACHE.get(key)
    if cached is not None:
        return cached
    idx = torch.arange(d_in, dtype=torch.float32, device=device).unsqueeze(1)
    freq = torch.arange(1, l_dim + 1, dtype=torch.float32, device=device).unsqueeze(0)
    raw = torch.cos(math.pi * (idx + 0.5) * freq / float(d_in))
    q_orth, _ = torch.linalg.qr(raw, mode="reduced")
    q_orth = q_orth.contiguous()
    _COBS_SKETCH_CACHE[key] = q_orth
    return q_orth


def compute_cobs_block_stats(
    k_nope: torch.Tensor,
    *,
    route_block: int = 128,
    rank: int = 4,
    power_iters: int = 2,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    COBS Rank-4 Block Covariance Statistics (Tian et al., arXiv:2607.09052).

    Computes the first cumulant (block mean `k_mean`) and rank-r second cumulant factors
    `xi_{b,i} = sqrt(lambda_{b,i}) * u_{b,i}` capturing within-block needle variance spikes
    that are invisible to first-order mean pooling.

    Uses fast deterministic 2-step subspace iteration (Halko-Martinsson-Tropp with oversampling)
    whenever `min(RB, D) >= 32` and `r_eff <= min(RB, D) // 4`, eliminating the slow batched
    cuSOLVER `torch.linalg.svd` stall on CUDA while preserving exact rank-r covariance factors
    (`U_top^T B_mat / sqrt(count_b) = (sigma_i / sqrt(count_b)) * v_i^T`, zero 0/0 divisions).
    """
    k_f = k_nope.float()
    B, H, S, D = k_f.shape
    RB = max(1, int(route_block))
    NB = -(-S // RB)
    pad_len = NB * RB - S
    if pad_len > 0:
        k_pad = F.pad(k_f, (0, 0, 0, pad_len), value=0.0)
    else:
        k_pad = k_f

    idx = torch.arange(NB * RB, device=k_f.device).view(1, 1, NB, RB, 1)
    valid = (idx < S).float()
    counts = valid.sum(dim=3).clamp(min=1.0)  # (1, 1, NB, 1)

    k_blk = k_pad.view(B, H, NB, RB, D)
    k_mean = (k_blk * valid).sum(dim=3) / counts  # (B, H, NB, D)
    centered = (k_blk - k_mean.unsqueeze(3)) * valid  # (B, H, NB, RB, D)

    r_eff = min(max(1, int(rank)), RB, D)
    n_total = B * H * NB
    flat_c = centered.reshape(n_total, RB, D)
    denom_sqrt = torch.sqrt(counts.expand(B, H, NB, 1).reshape(n_total, 1, 1)).clamp(min=1.0)

    min_dim = min(RB, D)
    if min_dim >= 32 and r_eff <= (min_dim // 4):
        l_dim = min(min_dim, r_eff + 8)
        omega = _get_cobs_dct_sketch(D, l_dim, k_f.device)  # (D, l_dim)
        Y = torch.matmul(flat_c, omega)  # (n_total, RB, l_dim)
        Q_basis, _ = torch.linalg.qr(Y, mode="reduced")
        c_t = flat_c.transpose(-2, -1)
        for _ in range(max(1, int(power_iters))):
            Z = torch.matmul(c_t, Q_basis)  # (n_total, D, l_dim)
            Y = torch.matmul(flat_c, Z)  # (n_total, RB, l_dim)
            Q_basis, _ = torch.linalg.qr(Y, mode="reduced")
        B_mat = torch.matmul(Q_basis.transpose(-2, -1), flat_c)  # (n_total, l_dim, D)
        G_small = torch.matmul(B_mat, B_mat.transpose(-2, -1))  # (n_total, l_dim, l_dim)
        G_small = 0.5 * (G_small + G_small.transpose(-2, -1))
        _, eigvecs = torch.linalg.eigh(G_small)
        u_top = eigvecs[:, :, -r_eff:].flip(dims=[-1])  # (n_total, l_dim, r_eff)
        # U_top^T @ B_mat == diag(S_top) @ Vh_top directly (exact even when sigma_i == 0!)
        xi = torch.matmul(u_top.transpose(-2, -1), B_mat) / denom_sqrt
        return k_mean, xi.view(B, H, NB, r_eff, D)

    _, S_vals, Vh = torch.linalg.svd(flat_c, full_matrices=False)
    sqrt_eig = S_vals[:, :r_eff] / denom_sqrt.squeeze(-1)  # (n_total, r_eff)
    xi = Vh[:, :r_eff, :] * sqrt_eig.unsqueeze(-1)  # (n_total, r_eff, D)
    return k_mean, xi.view(B, H, NB, r_eff, D)


def score_blocks_cobs(
    q_nope: torch.Tensor,
    k_mean: torch.Tensor,
    basis_xi: torch.Tensor,
    *,
    sm_scale: float = 1.0,
) -> torch.Tensor:
    """
    Evaluates the COBS 2nd-order Cumulant Generating Function block score (arXiv:2607.09052):
        S_COBS(q, b) = (q^T k_mean_b) * s + 0.5 * s^2 * sum_{i=1}^r (xi_{b,i}^T q)^2

    Uses native GQA batched GEMMs without duplicating `k_mean` or `basis_xi` across query heads.
    """
    q_f = q_nope.float()
    B, H_q, Q, D = q_f.shape
    H_k, NB, r_dim = k_mean.shape[1], k_mean.shape[2], basis_xi.shape[3]
    s = float(sm_scale)

    if H_k != H_q and H_q % H_k == 0:
        G = H_q // H_k
        q_g = q_f.reshape(B, H_k, G * Q, D)
        first_order = torch.matmul(q_g, k_mean.float().transpose(-2, -1)).reshape(B, H_q, Q, NB) * s
        xi_flat = basis_xi.float().reshape(B, H_k, NB * r_dim, D)
        proj = torch.matmul(q_g, xi_flat.transpose(-2, -1)).reshape(B, H_q, Q, NB, r_dim)
        second_order = 0.5 * (s * s) * (proj * proj).sum(dim=-1)
        return first_order + second_order

    km = _repeat_kv(k_mean.float(), max(1, H_q // max(1, H_k))) if H_k != H_q else k_mean.float()
    xi = basis_xi.float().repeat_interleave(max(1, H_q // max(1, H_k)), dim=1) if H_k != H_q else basis_xi.float()
    first_order = torch.matmul(q_f, km.transpose(-2, -1)) * s
    xi_flat = xi.reshape(B, H_q, NB * r_dim, D)
    proj = torch.matmul(q_f, xi_flat.transpose(-2, -1)).view(B, H_q, Q, NB, r_dim)
    second_order = 0.5 * (s * s) * (proj * proj).sum(dim=-1)
    return first_order + second_order


def _apply_disjoint_shield_and_prune_inplace(
    mask_4d: torch.Tensor,
    sh_tokens: torch.Tensor,
    causal_tail: torch.Tensor,
    donor_start: int,
    n_donor: int,
    tail_start: int,
    w_q: int,
    seq_len: int,
    L_kv: int,
    local_window: int,
    extra_ratio: float = 0.0,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Applies query-tail outlier shielding on `tail_rows = [tail_start, seq_len)` and exact `1:1`
    measure-preserving donor pruning strictly on `donor_rows = [donor_start, safe_donor_end)`
    with STRICT DISJOINTNESS `W_prune ∩ W_shield == ∅` (`safe_donor_end <= tail_start`).

    Caps newly added shield entries per `(b, h)` by the exact available non-local donor capacity
    in `donor_rows` (preserving highest-salience `sh_tokens` first) so `Delta Budget == 0` holds
    identically on every sequence length and tree depth without ever touching `tail_rows`!

    Returns `(added, pruned)` int32 tensors of shape `(B, H)`.
    """
    dev = mask_4d.device
    B, H = mask_4d.shape[0], mask_4d.shape[1]
    safe_donor_end = min(donor_start + n_donor, tail_start)
    if safe_donor_end <= donor_start or w_q <= 0:
        zeros = torch.zeros((B, H), dtype=torch.int32, device=dev)
        return zeros, zeros

    donor_rows = torch.arange(safe_donor_end - 1, donor_start - 1, -1, device=dev, dtype=torch.long)
    q_abs = (L_kv - seq_len) + donor_rows
    k_lim = (q_abs - local_window).clamp(min=1)
    k_idx = torch.arange(L_kv, device=dev, dtype=torch.long).unsqueeze(0)
    eligible = (k_idx >= 1) & (k_idx < k_lim.unsqueeze(1))
    donor_cand = mask_4d[:, :, donor_rows, :] & eligible.unsqueeze(0).unsqueeze(0)
    avail_cap = donor_cand.sum(dim=(-2, -1)).to(torch.int32)  # (B, H)

    # Candidate shield mask on tail rows (ordered by salience rank in sh_tokens: most salient first!)
    sh_clamped = sh_tokens.clamp(0, L_kv - 1)  # (B, H, K_sh)
    tail_view = mask_4d[:, :, tail_start:, :]  # (B, H, w_q, L_kv)

    # Build exact new-addition mask preserving highest-salience tokens first up to avail_cap
    sh_exp = sh_clamped.unsqueeze(2).expand(-1, -1, w_q, -1)  # (B, H, w_q, K_sh)
    # Check which (tail_row, sh_rank) entries are causal and not already True in tail_view
    already_true = torch.gather(tail_view, dim=-1, index=sh_exp)
    causal_at_sh = torch.gather(causal_tail.expand(B, H, -1, -1), dim=-1, index=sh_exp)
    is_new = (~already_true) & causal_at_sh  # (B, H, w_q, K_sh)

    # Prioritize by salience rank first (K_sh outer, w_q inner) so highest-salience needles are always kept!
    is_new_prio = is_new.permute(0, 1, 3, 2).contiguous().view(B, H, -1)
    csum_new = is_new_prio.to(torch.int32).cumsum(dim=-1)
    keep_new_prio = is_new_prio & (csum_new <= avail_cap.unsqueeze(-1))
    keep_new = keep_new_prio.view(B, H, sh_clamped.shape[-1], w_q).permute(0, 1, 3, 2)  # (B, H, w_q, K_sh)

    before_causal = (tail_view & causal_tail).sum(dim=(-2, -1)).to(torch.int32)
    # Scatter only the budgeted shield entries (note: repeated indices in sh_exp are harmless)
    scatter_vals = already_true | keep_new
    tail_view.scatter_(-1, sh_exp, scatter_vals)
    after_causal = (tail_view & causal_tail).sum(dim=(-2, -1)).to(torch.int32)
    added = (after_causal - before_causal).clamp(min=0)

    before_donor = donor_cand.sum(dim=(-2, -1)).to(torch.int32)
    _prune_donor_mask_inplace(
        mask_4d,
        added,
        donor_start=donor_start,
        n_donor=safe_donor_end - donor_start,
        tail_start=tail_start,
        w_q=w_q,
        seq_len=seq_len,
        L_kv=L_kv,
        local_window=local_window,
        extra_ratio=extra_ratio,
    )
    after_donor = (mask_4d[:, :, donor_rows, :] & eligible.unsqueeze(0).unsqueeze(0)).sum(dim=(-2, -1)).to(torch.int32)
    pruned = (before_donor - after_donor).clamp(min=0)
    return added, pruned


def _prune_donor_mask_inplace(
    mask_4d: torch.Tensor,
    added: torch.Tensor,
    donor_start: int,
    n_donor: int,
    tail_start: int,
    w_q: int,
    seq_len: int,
    L_kv: int,
    local_window: int,
    extra_ratio: float = 0.0,
) -> None:
    """
    Vectorized measure-preserving donor pruning across `(B, H, Q, K)`.

    Fixes B3 (self-cannibalization & over-pruning):
    - Enforces STRICT DISJOINTNESS `W_prune ∩ W_shield == ∅`: NEVER concatenates `tail_rows`
      into `row_order`; pruning is strictly confined to `donor_rows < tail_start`.
    - Enforces EXACT `1:1` conservation (`extra_ratio = 0.0`, `extra = 0`) instead of `1.55x`.
    - Prunes descending key indices furthest from the sink (`k = k_lim-1 .. 1`) or ascending
      within donor rows while protecting sink token `0` and the local band `[q_abs - local_window, q_abs]`.
    """
    if not bool((added > 0).any().item()) or n_donor <= 0:
        return
    dev = mask_4d.device
    safe_donor_end = min(donor_start + n_donor, tail_start)
    if safe_donor_end <= donor_start:
        return
    # Strictly disjoint donor rows: EVERY row index is strictly < tail_start (zero overlap with shield rows!)
    donor_rows = torch.arange(safe_donor_end - 1, donor_start - 1, -1, device=dev, dtype=torch.long)
    if donor_rows.numel() == 0:
        return

    q_abs = (L_kv - seq_len) + donor_rows
    k_lim = (q_abs - local_window).clamp(min=1)
    k_idx = torch.arange(L_kv, device=dev, dtype=torch.long).unsqueeze(0)
    eligible = (k_idx >= 1) & (k_idx < k_lim.unsqueeze(1))

    m_vis = mask_4d[:, :, donor_rows, :]
    cand = m_vis & eligible.unsqueeze(0).unsqueeze(0)
    B, H, N_vis, _ = cand.shape
    cand_flat = cand.view(B, H, N_vis * L_kv)
    csum = cand_flat.to(torch.int32).cumsum(dim=-1)

    if extra_ratio > 0.0:
        extra = torch.round(added.to(torch.float64) * float(extra_ratio)).to(torch.int32)
    else:
        extra = torch.zeros_like(added, dtype=torch.int32)
    rem = torch.where(added > 0, added.to(torch.int32) + extra, torch.zeros_like(extra))
    to_clear = cand_flat & (csum <= rem.unsqueeze(-1))
    mask_4d[:, :, donor_rows, :] = m_vis & (~to_clear.view(B, H, N_vis, L_kv))


class SurgicalGemma4Attention(nn.Module):
    """
    Gemma 4 31B Global Full-Attention layer upgraded with V4 Triad Ultrametric Routing,
    p-RoPE Subspace Separation, Unified `K = V` (`attention_k_eq_v = True`) Handling,
    Query-Tail Beltrami Outlier Shielding, Measure-Preserving Donor Pruning / Block Bridge,
    and optional inline `DarkSnailGemma4GlobalHook`.
    """

    def __init__(
        self,
        config: Any,
        layer_idx: int = 5,
        head_dim_override: Optional[int] = None,
        num_heads_override: Optional[int] = None,
        num_kv_heads_override: Optional[int] = None,
        enable_global_hook: bool = False,
        prope_nope_routing: bool = True,
        prope_layout: Literal["contiguous_prefix", "hf_split_half"] = "hf_split_half",
        skip_proj_init: bool = False,
    ):
        super().__init__()
        top_mod = _get_topology_module()
        DynamicTopologyRouter = top_mod.DynamicTopologyRouter
        self._compute_expected_block_distance = top_mod.compute_expected_block_distance
        self._get_dynamic_ultrametric_mask = top_mod.get_dynamic_ultrametric_mask

        self.config = config
        self.root_config = None
        self.layer_idx = int(layer_idx)
        self.patched_layer_idx = int(layer_idx)
        self.is_sliding = False
        self.layer_type = "full_attention"
        self.is_kv_shared_layer = False
        self.kv_shared_layer_index: Optional[int] = None
        self.store_full_length_kv = False
        self.is_causal = True

        def _cfg_get(attr_name: str, default_val: Any = None) -> Any:
            try:
                val = getattr(config, attr_name, default_val)
                return default_val if val is None else val
            except Exception:
                return default_val

        self.embed_dim = int(_cfg_get("hidden_size", 5376))
        self.num_heads = int(
            num_heads_override
            if num_heads_override is not None
            else _cfg_get("num_attention_heads", 32)
        )
        if head_dim_override is not None:
            self.head_dim = int(head_dim_override)
        else:
            hd_cfg = _cfg_get("global_head_dim", None)
            if hd_cfg is None:
                hd_cfg = _cfg_get("head_dim", 512)
            self.head_dim = int(hd_cfg)
        if num_kv_heads_override is not None:
            self.num_key_value_heads = int(num_kv_heads_override)
        else:
            kv_cfg = _cfg_get("num_global_key_value_heads", None)
            if kv_cfg is None:
                kv_cfg = _cfg_get("num_key_value_heads", 4)
            self.num_key_value_heads = int(kv_cfg)
        self.num_key_value_groups = max(1, self.num_heads // max(1, self.num_key_value_heads))

        self.k_eq_v = bool(_cfg_get("attention_k_eq_v", True))
        self.scale = float(_cfg_get("surgical_attn_scale", 1.0))
        self.p_rope_ratio = float(_cfg_get("partial_rotary_factor", 0.25))
        self.prope_layout = prope_layout
        self.prope_nope_routing = bool(prope_nope_routing)

        self.splitter = ProportionalRoPESubspaceSplitter(
            head_dim=self.head_dim,
            p_rope_ratio=self.p_rope_ratio,
            layout=self.prope_layout,
        )

        attn_bias = bool(getattr(config, "attention_bias", False))
        if skip_proj_init:
            # Zero-copy placeholder attributes populated from old_attn in patch_gemma4_model
            self.q_proj = None
            self.k_proj = None
            self.v_proj = None
            self.o_proj = None
            self.q_norm = None
            self.k_norm = None
            self.v_norm = None
        else:
            self.q_proj = nn.Linear(self.embed_dim, self.num_heads * self.head_dim, bias=attn_bias)
            self.k_proj = nn.Linear(self.embed_dim, self.num_key_value_heads * self.head_dim, bias=attn_bias)
            if not self.k_eq_v:
                self.v_proj = nn.Linear(self.embed_dim, self.num_key_value_heads * self.head_dim, bias=attn_bias)
            else:
                self.v_proj = None
            self.o_proj = nn.Linear(self.num_heads * self.head_dim, self.embed_dim, bias=attn_bias)

            eps = float(getattr(config, "rms_norm_eps", 1e-6))
            self.q_norm = Gemma4RMSNorm(self.head_dim, eps=eps)
            self.k_norm = Gemma4RMSNorm(self.head_dim, eps=eps)
            self.v_norm = Gemma4RMSNormNoScale(self.head_dim, eps=eps)

        self.p = int(getattr(config, "surgical_p", 2))
        self.qk_mode = bool(getattr(config, "surgical_qk_mode", True))
        self.prime_arities = getattr(config, "surgical_prime_arities", [2, 2])
        self.swin_shift = bool(getattr(config, "surgical_swin_shift", True))
        self.route_stride = int(getattr(config, "surgical_route_stride", 1))
        self.distill_kl = bool(getattr(config, "surgical_distill_kl", True))
        self.target_density = float(getattr(config, "surgical_target_density", 0.25))
        self.triad_mode = bool(getattr(config, "surgical_triad_mode", True))
        self.d_shell = int(getattr(config, "surgical_d_shell", 8))
        self.kv_grouped_routing = bool(getattr(config, "surgical_kv_grouped_routing", False))
        self.dlsa_min_blocks_per_leaf = int(getattr(config, "surgical_dlsa_min_blocks_per_leaf", 0))
        self.detach_shells = bool(getattr(config, "surgical_detach_shells", True))
        self._compute_dlsa_effective_depth = getattr(top_mod, "compute_dlsa_effective_depth", None)

        init_mode = str(getattr(config, "surgical_init_mode", "haar_dct"))
        base_init_mode = "collapse" if init_mode in ("collapse", "haar_dct") else init_mode
        router_head_dim = self.splitter.d_nope if (self.qk_mode and self.prope_nope_routing) else self.head_dim
        router_num_heads = self.num_key_value_heads if self.kv_grouped_routing else self.num_heads
        max_pos = int(getattr(config, "max_position_embeddings", 262144))
        self.router = DynamicTopologyRouter(
            embed_dim=self.embed_dim,
            seq_len=min(max_pos, 65536),
            num_heads=router_num_heads,
            p=self.p,
            init_mode=base_init_mode,
            levels=getattr(config, "surgical_tree_depth", 5),
            tree_mode=getattr(config, "surgical_tree_mode", False),
            qk_mode=self.qk_mode,
            head_dim=router_head_dim,
            prime_arities=self.prime_arities,
            triad_mode=self.triad_mode,
            d_shell=self.d_shell,
            detach_shells=self.detach_shells,
        )
        if init_mode == "haar_dct":
            _init_router_haar_dct_spectral_hash(self.router, seed=self.layer_idx)
        self.p = self.router.p

        if enable_global_hook:
            self.global_hook: Optional[DarkSnailGemma4GlobalHook] = DarkSnailGemma4GlobalHook(
                head_dim=self.head_dim,
                d_model=self.embed_dim,
                bridge_dim=int(getattr(config, "surgical_bridge_dim", 64)),
                p_rope_ratio=self.p_rope_ratio,
                prope_layout=self.prope_layout,
            )
        else:
            self.global_hook = None

        self.register_buffer("density_lambda", torch.tensor(5.0, dtype=torch.float32), persistent=False)
        self._rope_cache: Optional[Tuple[torch.Tensor, torch.Tensor]] = None
        self._route_cache_ref: Optional[Dict[Any, Any]] = None
        self._cached_assignments: Optional[torch.Tensor] = None
        self._cached_block_assignments: Optional[torch.Tensor] = None
        self._cached_branch_id: Optional[torch.Tensor] = None
        self._cached_block_branch_id: Optional[torch.Tensor] = None
        self._cached_branch_r: Optional[int] = None
        self._cached_q_blk: Optional[torch.Tensor] = None
        self._cached_k_blk: Optional[torch.Tensor] = None
        self._cached_k_blk_nope: Optional[torch.Tensor] = None
        self._cached_v_tail_mean: Optional[torch.Tensor] = None
        self._cached_v_sum: Optional[torch.Tensor] = None
        self._cached_v_count: int = 0
        self._cached_jssa_proj: Optional[torch.Tensor] = None
        self._cached_jssa_k_sketch: Optional[torch.Tensor] = None
        self._cached_jssa_tail_sum: Optional[torch.Tensor] = None
        self._cached_jssa_len: int = 0
        self._last_k_raw_log_norm: Optional[torch.Tensor] = None
        self._darksnail_shield_tokens: Optional[torch.Tensor] = None
        self._darksnail_token_salience: Optional[torch.Tensor] = None
        self._darksnail_block_salience: Optional[torch.Tensor] = None
        self._cached_is_shielded: Optional[torch.Tensor] = None
        self.blind_kv_heads: set[int] = set()
        self.head_target_densities: Optional[torch.Tensor] = None
        self._dynamic_req_depth_delta: int = 0
        self._dynamic_bridge_blocks_delta: int = 0
        self.last_swin_shift_applied: int = 0
        self.last_mean_allowed_keys: Optional[float] = None
        self.last_mean_causal_keys: Optional[float] = None
        self.last_block_density: Optional[float] = None
        self.last_redundant_overlap: Optional[float] = None
        self.current_penalty: Optional[torch.Tensor] = None
        self.current_distill_loss: Optional[torch.Tensor] = None

    def set_blind_kv_heads(self, head_indices: Sequence[int]) -> None:
        """Flag specific KV head indices on this layer for 4-bit Max-Scoring Repair (arXiv:2611.21917)."""
        self.blind_kv_heads = {int(h) for h in head_indices if 0 <= int(h) < self.num_key_value_heads}

    def compute_blind_head_block_scores(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        *,
        route_block: Optional[int] = None,
        group_size: int = 32,
    ) -> torch.Tensor:
        """Computes 4-bit group-quantized block max-scores M_hat_b(q) (arXiv:2611.21917) on `k_nope`."""
        rb = int(route_block if route_block is not None else getattr(self.config, "surgical_route_block", 128))
        q_r, k_r = self._extract_routing_qk(q, k)
        k_q4, scales, orig_d = quantize_keys_4bit_group(k_r, group_size=group_size)
        return score_blocks_4bit_max(q_r, k_q4, scales, orig_d, route_block=rb, sm_scale=self.scale)

    def compute_cobs_block_scores(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        *,
        route_block: Optional[int] = None,
        rank: int = 4,
    ) -> torch.Tensor:
        """Computes COBS 2nd-order rank-4 block covariance scores (arXiv:2607.09052) on `k_nope`."""
        rb = int(route_block if route_block is not None else getattr(self.config, "surgical_route_block", 128))
        q_r, k_r = self._extract_routing_qk(q, k)
        k_mean, basis_xi = compute_cobs_block_stats(k_r, route_block=rb, rank=rank)
        return score_blocks_cobs(q_r, k_mean, basis_xi, sm_scale=self.scale)

    def _resolve_effective_depth(self, req_depth: Optional[int], levels: int, num_blocks: int) -> int:
        base_r = int(req_depth) if req_depth is not None else max(levels // 2, 1)
        if base_r <= 0:
            return 0
        eff_r = max(1, min(levels, base_r + int(self._dynamic_req_depth_delta)))
        min_bpl = int(getattr(self.config, "surgical_dlsa_min_blocks_per_leaf", self.dlsa_min_blocks_per_leaf))
        if min_bpl > 0 and self._compute_dlsa_effective_depth is not None:
            # For tiny block counts (NB < 24), keep >= 2 blocks/leaf to avoid singleton-leaf starvation;
            # for long-context NB >= 24 (e.g. NB=32 at 4K, NB=47 at 6K, NB=128 at 16K), honor min_bpl=1
            # so r=5 (32 leaves) genuinely splits finer than r=4 (16 leaves).
            eff_min_bpl = 2 if (min_bpl == 1 and int(num_blocks) < 24) else min_bpl
            eff_r = self._compute_dlsa_effective_depth(
                num_blocks=num_blocks, req_depth=eff_r, arity=self.p, min_blocks_per_leaf=eff_min_bpl
            )
        return max(1, min(levels, eff_r))

    @staticmethod
    def _pool_tensor_blocks(x: torch.Tensor, route_block: int) -> torch.Tensor:
        B, H, S, D = x.shape
        RB = max(1, int(route_block))
        if RB == 1 or S == 1:
            return x
        NB = -(-S // RB)
        pad_len = NB * RB - S
        x_pad = F.pad(x, (0, 0, 0, pad_len), value=0.0) if pad_len > 0 else x
        x_blk = x_pad.view(B, H, NB, RB, D)

        idx = torch.arange(NB * RB, device=x.device).view(1, 1, NB, RB, 1)
        valid_bool = idx < S
        valid_f = valid_bool.to(x.dtype)
        valid_counts = valid_f.sum(dim=3).clamp(min=1.0)

        mean_pool = (x_blk * valid_f).sum(dim=3) / valid_counts
        norms = torch.linalg.vector_norm(x_blk, ord=2, dim=-1, dtype=torch.float32).masked_fill(
            ~valid_bool.squeeze(-1), float("-inf")
        )
        peak_idx = norms.argmax(dim=-1, keepdim=True).unsqueeze(-1).expand(B, H, NB, 1, D)
        peak_pool = torch.gather(x_blk, dim=3, index=peak_idx).squeeze(3)
        return 0.5 * (mean_pool + peak_pool)

    def _extract_routing_qk(
        self, q: torch.Tensor, k: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        if self.prope_nope_routing and self.router.in_dim == 2 * self.splitter.d_nope:
            _, q_nope = self.splitter.split(q)
            _, k_nope = self.splitter.split(k)
            return q_nope, k_nope
        return q, k

    def _route_with_optional_stride(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        tau: float,
        past_key_value: Any = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Alias to `_compute_qk_routing` with live alternating `swin_shift` and KV-grouped support."""
        return self._compute_qk_routing(q, k, tau=tau, past_key_value=past_key_value)

    def _compute_qk_routing(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        tau: float,
        past_key_value: Any = None,
        need_token_assignments: bool = True,
    ) -> Tuple[Optional[torch.Tensor], torch.Tensor, torch.Tensor]:
        """
        Full Prefill (`seq_len > 1`) AND Autoregressive Decode (`seq_len == 1, L > 1`)
        post-p-RoPE `k_nope` routing with:
        - Live alternating `swin_shift` (evaluates `swin_active` BEFORE stride cache check so
          `route_stride=2` never dead-codes odd-layer shifts!),
        - Default `route_stride = 1` for independent Global-layer KV projections (CLSA/HySparse2),
        - Native unexpanded `H_kv` input support (`kv_grouped_routing=True` without `_repeat_kv`),
        - Zero per-token `L`-length `torch.cat` copies on `block_sparse` decode when
          `need_token_assignments=False`.
        """
        B, H_q, seq_len, _ = q.shape
        L = k.shape[-2]
        cfg_rb = int(getattr(self.config, "surgical_route_block", 128))
        RB = max(1, min(cfg_rb, max(1, L // 8)) if L >= 8 else 1)
        stride = max(1, int(getattr(self.config, "surgical_route_stride", self.route_stride)))
        p_idx = self.patched_layer_idx

        # Compute swin_shift FIRST so stride caching never bypasses alternating odd-layer shifts!
        swin_active = (
            bool(getattr(self.config, "surgical_swin_shift", self.swin_shift))
            and p_idx is not None
            and (p_idx % 2 == 1)
            and RB > 1
        )
        shift = (RB // 2) if swin_active else 0
        self.last_swin_shift_applied = shift

        use_kv_group = self.kv_grouped_routing and self.router.num_heads == self.num_key_value_heads and H_q > self.num_key_value_heads
        g_rep = max(1, H_q // max(1, self.num_key_value_heads)) if use_kv_group else 1

        # O(1) slice on decode BEFORE _extract_routing_qk so we never split/copy the full L-token KV cache!
        is_decode_step = (
            past_key_value is not None
            and seq_len == 1
            and self._cached_block_assignments is not None
        )
        if is_decode_step:
            NB_total = -(-L // RB)
            tail_start = (NB_total - 1) * RB
            k_slice_in = k[:, :, tail_start:L, :]
        else:
            k_slice_in = k[:, :, -seq_len:, :] if L >= seq_len else k

        q_r, k_r = self._extract_routing_qk(q, k_slice_in)
        D = q_r.shape[-1]

        if use_kv_group:
            q_route = q_r.reshape(B, self.num_key_value_heads, g_rep, seq_len, D).mean(dim=2)
            k_route = k_r if k_r.shape[1] == self.num_key_value_heads else k_r[:, ::g_rep, :, :]
            H_route = self.num_key_value_heads
        else:
            q_route = q_r
            k_route = _repeat_kv(k_r, H_q // k_r.shape[1]) if k_r.shape[1] != H_q else k_r
            H_route = H_q

        # Stride cache only reuses an anchor with MATCHING shift parity (never dead-coding swin_shift!)
        if (
            stride > 1
            and p_idx is not None
            and (p_idx % stride != 0)
            and self._route_cache_ref is not None
        ):
            anchor_key = (H_q, D, (p_idx // stride) * stride, shift)
            cached = self._route_cache_ref.get(anchor_key)
            if cached is not None and cached["L"] == L and cached["B"] == B and cached.get("shift", 0) == shift:
                self._cached_block_assignments = cached["block_assignments"]
                self._cached_assignments = cached["assignments"]
                self._cached_q_blk = cached.get("q_blk")
                self._cached_k_blk = cached.get("k_blk")
                return cached["assignments"], cached["block_assignments"], cached["load_balance_loss"]

        if not is_decode_step:
            k_curr = k_route
            q_in = torch.roll(q_route, shifts=shift, dims=-2) if (shift > 0 and seq_len > 1) else q_route
            k_in = torch.roll(k_curr, shifts=shift, dims=-2) if (shift > 0 and k_curr.shape[-2] > 1) else k_curr

            q_blk = self._pool_tensor_blocks(q_in, RB)
            k_blk = self._pool_tensor_blocks(k_in, RB)
            qk_desc = torch.cat([q_blk, k_blk], dim=-1)

            block_assignments_raw, load_balance_loss = self.router(qk_desc, tau_override=tau)
            if use_kv_group:
                block_assignments = block_assignments_raw.repeat_interleave(g_rep, dim=1)
            else:
                block_assignments = block_assignments_raw

            self._cached_block_assignments = block_assignments
            if self.training or self.router.training:
                self._cached_q_blk = q_blk.repeat_interleave(g_rep, dim=1) if use_kv_group else q_blk
                self._cached_k_blk = k_blk.repeat_interleave(g_rep, dim=1) if use_kv_group else k_blk
            else:
                self._cached_q_blk = None
                self._cached_k_blk = None

            if need_token_assignments:
                if RB > 1:
                    token_assign = block_assignments.repeat_interleave(RB, dim=2)[:, :, :seq_len, :, :]
                    if shift > 0 and seq_len > 1:
                        token_assign = torch.roll(token_assign, shifts=-shift, dims=2)
                else:
                    token_assign = block_assignments[:, :, :seq_len, :, :]

                if L > seq_len and self._cached_assignments is not None and self._cached_assignments.shape[2] == L - seq_len:
                    assignments = torch.cat([self._cached_assignments, token_assign], dim=2)
                else:
                    assignments = token_assign
                self._cached_assignments = assignments
            else:
                assignments = None
        else:
            # Decode step: seq_len == 1 with cached history of total length L (O(RB) tail-only routing!)
            k_tail_blk = self._pool_tensor_blocks(k_route, RB)[:, :, :1, :]
            q_tail_blk = q_route  # (B, H_route, 1, D)
            qk_tail_desc = torch.cat([q_tail_blk, k_tail_blk], dim=-1)

            tail_block_assign_raw, load_balance_loss = self.router(qk_tail_desc, tau_override=tau)
            tail_block_assign = (
                tail_block_assign_raw.repeat_interleave(g_rep, dim=1) if use_kv_group else tail_block_assign_raw
            )
            prev_nb = self._cached_block_assignments.shape[2]
            if NB_total > prev_nb:
                block_assignments = torch.cat([self._cached_block_assignments, tail_block_assign], dim=2)
            else:
                block_assignments = self._cached_block_assignments
                block_assignments[:, :, -1:, :, :] = tail_block_assign
            self._cached_block_assignments = block_assignments

            if need_token_assignments:
                if self._cached_assignments is not None and self._cached_assignments.shape[2] == L - 1:
                    assignments = torch.cat([self._cached_assignments, tail_block_assign], dim=2)
                else:
                    assignments = block_assignments.repeat_interleave(RB, dim=2)[:, :, :L, :, :]
                self._cached_assignments = assignments
            else:
                assignments = None

        if stride > 1 and p_idx is not None and self._route_cache_ref is not None:
            self._route_cache_ref[(H_q, D, (p_idx // stride) * stride, shift)] = {
                "B": B,
                "L": L,
                "H": H_q,
                "D": D,
                "shift": shift,
                "assignments": assignments,
                "block_assignments": block_assignments,
                "load_balance_loss": load_balance_loss,
                "q_blk": self._cached_q_blk,
                "k_blk": self._cached_k_blk,
            }

        return assignments, block_assignments, load_balance_loss

    def _compute_block_kl_lagrangian_loss(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        assignments: torch.Tensor,
        block_assignments: Optional[torch.Tensor] = None,
        bridge_aware: bool = True,
        bridge_aware_mode: str = "residual",
        req_depth_override: Optional[int] = None,
        use_sas_loss: bool = False,
        sas_weight: float = 0.5,
    ) -> torch.Tensor:
        """
        Computes `O(NB^2 * D)` block-level KL divergence between teacher QK scores (`scale = 1.0`)
        and differentiable ultrametric cophenetic distances + Dual Lagrangian density penalty +
        optional SAS differentiable inner `log softmax` ranking loss (arXiv:2609.13141).

        When `bridge_aware=True` (default), isolates the unshielded target context or models the joint
        tree-plus-bridge student distribution, preventing the Bruhat-Tits prefix tree from wasting branch
        capacity on tokens/blocks already rescued by the Beltrami outlier spike shield at r >= 5 (< 35% budget).
        """
        if block_assignments is not None and q.shape[2] == block_assignments.shape[2]:
            q_blk = q
            k_blk = k
        else:
            RB = max(1, int(getattr(self.config, "surgical_route_block", 128)))
            q_blk = self._pool_tensor_blocks(q, RB)
            k_blk = self._pool_tensor_blocks(k, RB)
            if block_assignments is None:
                block_assignments = assignments[:, :, : q_blk.shape[2]]

        NB = block_assignments.shape[2]
        levels = block_assignments.shape[-2]
        surgical_req_depth = (
            int(req_depth_override)
            if req_depth_override is not None
            else getattr(self.config, "surgical_req_depth", None)
        )
        eff_req_depth = (
            min(levels, int(surgical_req_depth))
            if (surgical_req_depth is not None and int(surgical_req_depth) > 0)
            else max(levels // 2, 1)
        )
        max_dist = getattr(self.config, "surgical_max_dist", None)
        if max_dist is None or req_depth_override is not None:
            max_dist = max(levels - eff_req_depth, 0)
        tau = max(float(getattr(self.config, "surgical_tau", 1.0)), 1e-4)

        idx_b = torch.arange(NB, device=q.device)
        causal_blk = idx_b.unsqueeze(1) >= idx_b.unsqueeze(0)
        causal_mask_4d = causal_blk.unsqueeze(0).unsqueeze(0)
        off_diag_mask = (idx_b.unsqueeze(1) > idx_b.unsqueeze(0)).unsqueeze(0).unsqueeze(0).clone()
        if NB > 0:
            off_diag_mask[:, :, 0, 0] = True

        with torch.no_grad():
            teacher_scores = torch.matmul(q_blk.float(), k_blk.float().transpose(-2, -1)) * self.scale
            teacher_scores_off = teacher_scores.masked_fill(~off_diag_mask, float("-inf"))
            teacher_probs = F.softmax(teacher_scores_off, dim=-1).nan_to_num(0.0)
            row_peak = teacher_scores.masked_fill(~off_diag_mask, 0.0).abs().amax(dim=-1, keepdim=True)
            row_weight = (row_peak / (row_peak.mean(dim=-2, keepdim=True) + 1e-6)).clamp(0.05, 8.0)

        M_agree = torch.einsum("bhilp,bhjlp->bhijl", block_assignments.float(), block_assignments.float())
        level_agree = M_agree[:, :, :, :, :eff_req_depth].mean(dim=-1)
        expected_block_dist = 0.5 * self._compute_expected_block_distance(
            block_assignments.float(), p=self.p
        ) + 0.5 * float(levels) * (1.0 - level_agree)
        eff_tau = min(tau, 0.25)
        student_logits = (max_dist - expected_block_dist) / eff_tau
        student_logits_masked = student_logits.masked_fill(~off_diag_mask, float("-inf"))
        student_log_probs = F.log_softmax(student_logits_masked, dim=-1).masked_fill(~off_diag_mask, 0.0)

        # Bridge-Aware Outlier Shield Determination (matching _update_darksnail_shield & _apply_darksnail_block_bridge)
        if hasattr(self.config, "surgical_darksnail_bridge_aware") and bridge_aware is True:
            bridge_active = bool(getattr(self.config, "surgical_darksnail_bridge_aware", bridge_aware))
        else:
            bridge_active = bool(bridge_aware)
        is_shielded = torch.zeros((q_blk.shape[0], q_blk.shape[1], NB, NB), dtype=torch.bool, device=q.device)
        overlap_penalty = torch.zeros((), device=q.device, dtype=q_blk.dtype)

        if bridge_active and NB > 1:
            B, H = q_blk.shape[0], q_blk.shape[1]
            local_window = int(getattr(self.config, "surgical_local_window", 16))
            RB = max(1, int(getattr(self.config, "surgical_route_block", 128)))
            local_blocks = max(1, -(-local_window // RB)) if local_window > 0 else 1
            bridge_k = int(getattr(self.config, "surgical_darksnail_bridge_blocks", 4))
            eff_bridge_k = min(bridge_k, max(1, NB // 12)) if NB < 32 else bridge_k
            w_q_blk = max(1, min(4, NB // 4 if NB >= 8 else NB))
            tail_start = max(0, NB - w_q_blk)

            with torch.no_grad():
                if hasattr(self, "splitter") and self.splitter is not None and k_blk.shape[-1] == self.head_dim:
                    _, k_nope = self.splitter.split(k_blk)
                else:
                    k_nope = k_blk

                dk = torch.zeros((B, H, NB), dtype=torch.float32, device=k_blk.device)
                if NB > 1:
                    dk[:, :, 1:] = torch.linalg.vector_norm(
                        k_nope[:, :, 1:, :] - k_nope[:, :, :-1, :], ord=2, dim=-1, dtype=torch.float32
                    )
                flux_norm = dk / (dk.mean(dim=-1, keepdim=True) + 1e-6)
                ksize_flux = 1 if NB < 32 else min(9, NB if NB % 2 == 1 else max(1, NB - 1))
                pad_flux = (ksize_flux - 1) // 2
                flux_shield = F.max_pool1d(
                    flux_norm.reshape(B * H, 1, NB), kernel_size=ksize_flux, stride=1, padding=pad_flux
                ).reshape(B, H, NB)
                flux_z = (flux_shield - flux_shield.mean(dim=-1, keepdim=True)) / (
                    flux_shield.std(dim=-1, keepdim=True, correction=0) + 1e-6
                )

                q_tail = q_blk[:, :, tail_start:, :]
                res_scores = (torch.matmul(q_tail.float(), k_blk.float().transpose(-2, -1)) * self.scale).to(torch.float32)
                res_max = res_scores.max(dim=-2).values
                ksize_res = 1 if NB < 32 else min(13, NB if NB % 2 == 1 else max(1, NB - 1))
                pad_res = (ksize_res - 1) // 2
                res_shield = F.max_pool1d(
                    res_max.reshape(B * H, 1, NB), kernel_size=ksize_res, stride=1, padding=pad_res
                ).reshape(B, H, NB)
                res_z = (res_shield - res_shield.mean(dim=-1, keepdim=True)) / (
                    res_shield.std(dim=-1, keepdim=True, correction=0) + 1e-6
                )

                salience = torch.maximum(res_z, 0.85 * flux_z) + 0.35 * (res_z + flux_z)
                self._darksnail_block_salience = salience

                # Block 0 sink is unconditionally preserved for all queries
                is_shielded[:, :, :, 0] = True

                for i_blk in range(NB):
                    int_end = i_blk - local_blocks
                    if int_end > 1:
                        k_cand = min(eff_bridge_k, int_end - 1)
                        sal_slice = salience[:, :, 1:int_end]
                        _, top_sub = sal_slice.topk(k_cand, dim=-1)
                        top_j = top_sub + 1
                        is_shielded[:, :, i_blk, :].scatter_(-1, top_j, True)

            self._cached_is_shielded = is_shielded
        else:
            self._cached_is_shielded = None

        if not bridge_active:
            per_elem_kl = F.kl_div(student_log_probs, teacher_probs, reduction="none") * row_weight
            kl_loss = per_elem_kl.sum() / max(1, block_assignments.shape[0] * block_assignments.shape[1] * NB)
        elif bridge_aware_mode == "joint":
            shield_f = (is_shielded & off_diag_mask).float()
            gamma = (teacher_probs * shield_f).sum(dim=-1, keepdim=True).clamp(0.0, 0.95)
            bridge_probs = (teacher_probs * shield_f) / (gamma + 1e-8)

            student_probs = F.softmax(student_logits_masked, dim=-1).nan_to_num(0.0)
            joint_student_probs = (1.0 - gamma) * student_probs + gamma * bridge_probs
            joint_student_log_probs = torch.log(joint_student_probs.clamp(min=1e-12)).masked_fill(~off_diag_mask, 0.0)
            per_elem_kl = F.kl_div(joint_student_log_probs, teacher_probs, reduction="none") * row_weight
            kl_loss = per_elem_kl.sum() / max(1, block_assignments.shape[0] * block_assignments.shape[1] * NB)
            overlap_penalty = (level_agree * shield_f * row_weight).sum(dim=-1).mean()
        else:  # residual (default)
            unshielded_mask = off_diag_mask & (~is_shielded)
            if NB > 0:
                unshielded_mask[:, :, 0, 0] = True
            if NB > 1:
                unshielded_mask[:, :, 1, 0] = True
            teacher_scores_res = teacher_scores.masked_fill(~unshielded_mask, float("-inf"))
            teacher_probs_res = F.softmax(teacher_scores_res, dim=-1).nan_to_num(0.0)

            student_logits_res = student_logits.masked_fill(~unshielded_mask, float("-inf"))
            student_log_probs_res = F.log_softmax(student_logits_res, dim=-1).masked_fill(~unshielded_mask, 0.0)
            per_elem_kl = F.kl_div(student_log_probs_res, teacher_probs_res, reduction="none") * row_weight
            kl_loss = per_elem_kl.sum() / max(1, block_assignments.shape[0] * block_assignments.shape[1] * NB)

            shield_f = (is_shielded & off_diag_mask).float()
            overlap_penalty = (level_agree * shield_f * row_weight).sum(dim=-1).mean()

        soft_block_mask = torch.sigmoid((max_dist - expected_block_dist) / 0.5)
        causal_f = causal_mask_4d.float()
        per_head_density = (soft_block_mask * causal_f).sum(dim=(-2, -1)) / causal_f.sum().clamp(min=1.0)  # (B, H)
        measured_density = per_head_density.mean()
        target_density = float(getattr(self.config, "surgical_target_density", self.target_density))
        lambda_val = self.density_lambda.detach().clone().to(measured_density.dtype)

        if self.head_target_densities is not None and self.head_target_densities.numel() == per_head_density.shape[1]:
            h_targets = self.head_target_densities.to(device=per_head_density.device, dtype=per_head_density.dtype).view(1, -1)
            lagrangian_penalty = lambda_val * (F.relu(per_head_density - h_targets) ** 2).mean()
        else:
            lagrangian_penalty = lambda_val * (F.relu(measured_density - target_density) ** 2)

        # SAS differentiable inner log-softmax attention ranking loss (arXiv:2609.13141):
        # softmax(q K^T / sqrt(d) + log(g_S)) vs dense teacher attention
        sas_loss = torch.zeros((), device=q.device, dtype=kl_loss.dtype)
        if use_sas_loss or bool(getattr(self.config, "surgical_use_sas_loss", False)):
            gate_eff = soft_block_mask.clamp(min=1e-6)
            if bridge_active and bridge_aware_mode == "residual":
                sas_mask = off_diag_mask & (~is_shielded)
                if NB > 0:
                    sas_mask[:, :, 0, 0] = True
                if NB > 1:
                    sas_mask[:, :, 1, 0] = True
                sas_teacher = F.softmax(teacher_scores.masked_fill(~sas_mask, float("-inf")), dim=-1).nan_to_num(0.0)
            else:
                sas_mask = off_diag_mask
                sas_teacher = teacher_probs
            sas_logits = (teacher_scores.detach() + torch.log(gate_eff)).masked_fill(~sas_mask, float("-inf"))
            sas_log_probs = F.log_softmax(sas_logits, dim=-1).masked_fill(~sas_mask, 0.0)
            sas_elem = F.kl_div(sas_log_probs, sas_teacher, reduction="none") * row_weight
            sas_loss = sas_elem.sum() / max(1, block_assignments.shape[0] * block_assignments.shape[1] * NB)

        if self.training or self.router.training:
            with torch.no_grad():
                lambda_lr = float(getattr(self.config, "surgical_lambda_lr", 0.0))
                if lambda_lr > 0.0:
                    self.density_lambda.add_(lambda_lr * (measured_density.detach() - target_density)).clamp_(0.0, 100.0)

        self.last_block_density = float(measured_density.detach().item())
        self.last_redundant_overlap = float(overlap_penalty.detach().item()) if bridge_active else 0.0
        overlap_weight = float(getattr(self.config, "surgical_bridge_overlap_weight", 2.5))
        return (
            kl_loss
            + lagrangian_penalty
            + (overlap_weight * overlap_penalty if bridge_active else 0.0)
            + (float(sas_weight) * sas_loss if (use_sas_loss or bool(getattr(self.config, "surgical_use_sas_loss", False))) else 0.0)
        )

    def _update_darksnail_shield(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        k_kv: Optional[torch.Tensor] = None,
        k_raw_log_norm: Optional[torch.Tensor] = None,
    ) -> None:
        """
        Debiased Beltrami + VestigeKV + 3-point Discrete Morse + MAD Query-Tail Outlier Shielding:
        - Evaluates `res_scores` strictly on SWA-centered `384-D` unrotated `k_nope` via native
          GQA matmul (eliminating both `25%` `p-RoPE` rotary recency bias and 8x KV expansion).
        - Incorporates pre-RMSNorm `VestigeKV` (`2609.03949`) norm signal (`log(1 + ||k_raw||_2)`).
        - Applies single-pass 3-point Discrete Morse strict peak gating + robust MAD z-scoring.
        - Optionally propagates salience via GQA 2-step `TopoCompress` PPR (`2608.30811`), applies
          fast subspace-iteration `COBS` rank-4 block covariance (`2607.09052`), and repairs flagged
          `blind_kv_heads` with 4-bit Max-Scoring (`2611.21917`).
        """
        B, H, _, _ = q.shape
        S = k.shape[-2]
        local_window = int(getattr(self.config, "surgical_local_window", 16))
        shield_k = int(getattr(self.config, "surgical_darksnail_shield_k", 96))
        cfg_w_q = int(getattr(self.config, "surgical_darksnail_query_window", 48))
        w_q = min(cfg_w_q, S)
        RB = max(1, int(getattr(self.config, "surgical_route_block", 128)))

        with torch.no_grad():
            k_flux_src = k_kv if (k_kv is not None and k_kv.shape[-2] == S) else k
            H_src = k_flux_src.shape[1]
            _, k_nope_src = self.splitter.split(k_flux_src)
            _, q_nope = self.splitter.split(q)

            # SWA-centered 384-D unrotated k_nope (arXiv:2609.38109 + arXiv:2609.22884)
            swa_kernel = int(getattr(self.config, "surgical_swa_center_kernel", 256))
            k_nope_centered_src = swa_center_knope(k_nope_src, kernel_size=swa_kernel)

            # Cache block-level k_nope centroids at H_src (no 8x GQA duplication!)
            NB = -(-S // RB)
            k_blk_nope_src = self._pool_tensor_blocks(k_nope_src.float(), RB)  # (B, H_src, NB, d_nope)
            self._cached_k_blk_nope = k_blk_nope_src

            # 1. Jump-flux dk on unrotated k_nope + single-pass 3-point Discrete Morse + MAD z-score
            dk = torch.zeros((B, H_src, S), dtype=torch.float32, device=k.device)
            if S > 1:
                dk[:, :, 1:] = torch.linalg.vector_norm(
                    k_nope_src[:, :, 1:, :].float() - k_nope_src[:, :, :-1, :].float(), ord=2, dim=-1
                )
            flux_norm = dk / (dk.mean(dim=-1, keepdim=True) + 1e-6)
            flux_mad_z = morse_mad_zscore(flux_norm, apply_morse=False)
            if S >= 3:
                d_prev = flux_norm[..., 1:-1] - flux_norm[..., :-2]
                d_next = flux_norm[..., 1:-1] - flux_norm[..., 2:]
                peak_mask = torch.zeros_like(flux_norm, dtype=torch.bool)
                peak_mask[..., 1:-1] = (d_prev > 0.0) & (d_next > 0.0)
                flux_morse_z = torch.where(peak_mask, flux_mad_z, torch.zeros_like(flux_mad_z))
            else:
                flux_morse_z = flux_mad_z
            flux_comb = 0.65 * flux_morse_z + 0.35 * flux_mad_z
            ksize_f = min(9, S if S % 2 == 1 else max(1, S - 1))
            flux_z = F.max_pool1d(
                flux_comb.reshape(B * H_src, 1, S), kernel_size=ksize_f, stride=1, padding=ksize_f // 2
            ).reshape(B, H_src, S)
            if H_src != H:
                flux_z = flux_z.repeat_interleave(max(1, H // max(1, H_src)), dim=1)

            # 2. Debiased Query-Tail Resonance strictly on SWA-centered 384-D k_nope (native GQA GEMM!)
            q_tail_nope = q_nope[:, :, -w_q:, :].float()
            if H_src != H and H % H_src == 0:
                G_src = H // H_src
                q_tg = q_tail_nope.reshape(B, H_src, G_src * w_q, -1)
                res_scores = torch.matmul(q_tg, k_nope_centered_src.transpose(-2, -1)).reshape(B, H, w_q, S) * self.scale
            else:
                k_nc = (
                    k_nope_centered_src.repeat_interleave(max(1, H // max(1, H_src)), dim=1)
                    if H_src != H
                    else k_nope_centered_src
                )
                res_scores = torch.matmul(q_tail_nope, k_nc.transpose(-2, -1)) * self.scale
            res_max = res_scores.max(dim=-2).values  # (B, H, S)
            ksize_r = min(13, S if S % 2 == 1 else max(1, S - 1))
            res_shield = F.max_pool1d(
                res_max.reshape(B * H, 1, S), kernel_size=ksize_r, stride=1, padding=ksize_r // 2
            ).reshape(B, H, S)
            res_z = morse_mad_zscore(res_shield, apply_morse=False)

            salience = torch.maximum(res_z, 0.85 * flux_z) + 0.35 * (res_z + flux_z)

            # 3. VestigeKV pre-RMSNorm intrinsic amplitude signal (arXiv:2609.03949)
            vestige_w = float(getattr(self.config, "surgical_vestige_weight", 0.35))
            k_raw_ln = k_raw_log_norm if k_raw_log_norm is not None else self._last_k_raw_log_norm
            if k_raw_ln is not None and k_raw_ln.shape[-1] == S and vestige_w > 0.0:
                v_z = morse_mad_zscore(k_raw_ln.to(device=k.device, dtype=torch.float32), apply_morse=False)
                if v_z.shape[1] != H:
                    v_z = v_z.repeat_interleave(max(1, H // max(1, v_z.shape[1])), dim=1)
                salience = salience + vestige_w * v_z

            def _block_to_tok_mad_z(blk_vals: torch.Tensor) -> torch.Tensor:
                if S == NB * RB:
                    return morse_mad_zscore(blk_vals, apply_morse=False).repeat_interleave(RB, dim=-1)
                return morse_mad_zscore(blk_vals.repeat_interleave(RB, dim=-1)[:, :, :S], apply_morse=False)

            # 4. Optional 2-step TopoCompress Personalized PageRank multi-hop propagation (arXiv:2608.30811)
            enable_ppr = bool(getattr(self.config, "surgical_enable_topocompress_ppr", True))
            if enable_ppr and NB >= 4 and S >= RB:
                pad_len = NB * RB - S
                sal_pad = F.pad(salience, (0, pad_len), value=float("-inf")) if pad_len > 0 else salience[:, :, : NB * RB]
                blk_s0 = sal_pad.view(B, H, NB, RB).max(dim=-1).values
                blk_s0 = torch.where(torch.isfinite(blk_s0), blk_s0, torch.zeros_like(blk_s0))
                ppr_blk = compute_topocompress_ppr_block_salience(
                    k_blk_nope_src,
                    blk_s0,
                    beta=float(getattr(self.config, "surgical_ppr_beta", 0.35)),
                    eta=float(getattr(self.config, "surgical_ppr_eta", 0.30)),
                    steps=int(getattr(self.config, "surgical_ppr_steps", 2)),
                )
                salience = salience + 0.25 * _block_to_tok_mad_z(ppr_blk)

            # 5. Optional COBS rank-4 block covariance boost (arXiv:2607.09052)
            if bool(getattr(self.config, "surgical_enable_cobs", False)) and NB >= 2:
                cobs_rank = int(getattr(self.config, "surgical_cobs_rank", 4))
                cobs_scores = self.compute_cobs_block_scores(
                    q[:, :, -w_q:, :], k_flux_src, route_block=RB, rank=cobs_rank
                ).max(dim=-2).values  # (B, H, NB)
                salience = salience + 0.30 * _block_to_tok_mad_z(cobs_scores)

            # 6. Blind-Head 4-Bit Max-Scoring Repair (arXiv:2611.21917) for flagged KV heads
            if self.blind_kv_heads and NB >= 2:
                max4_scores = self.compute_blind_head_block_scores(
                    q[:, :, -w_q:, :], k_flux_src, route_block=RB
                ).max(dim=-2).values  # (B, H, NB)
                max4_tok = _block_to_tok_mad_z(max4_scores)
                g_rep = max(1, H // max(1, self.num_key_value_heads))
                for kv_h in self.blind_kv_heads:
                    h0 = kv_h * g_rep
                    h1 = min(H, (kv_h + 1) * g_rep)
                    if h0 < h1:
                        salience[:, h0:h1, :] = salience[:, h0:h1, :] + 0.75 * max4_tok[:, h0:h1, :]

            backend = getattr(self.config, "surgical_attention_backend", "eager")
            if backend in ("block_list", "block_sparse"):
                self._darksnail_token_salience = salience.clone()
            else:
                self._darksnail_token_salience = None

            salience[:, :, 0] = float("-inf")
            if local_window > 0 and S > local_window:
                salience[:, :, max(1, S - local_window) :] = float("-inf")

            avail = max(1, S - max(1, local_window) - 1)
            actual_k = min(shield_k, max(1, avail // 4), avail, S)
            if actual_k > 0:
                _, top_idx = salience.topk(actual_k, dim=-1)
                self._darksnail_shield_tokens = top_idx
            else:
                self._darksnail_shield_tokens = None

    def _block_list_eligible(
        self,
        hidden_states: torch.Tensor,
        attention_mask: Optional[torch.Tensor],
        past_key_value: Any,
        past_len: Optional[int] = None,
    ) -> bool:
        if getattr(self.config, "surgical_attention_backend", "eager") != "block_list":
            return False
        if hidden_states.shape[1] <= 1:
            return False
        interpret = os.environ.get("TRITON_INTERPRET", "0") == "1"
        if not interpret and (
            not getattr(hidden_states, "is_cuda", False)
            or hidden_states.dtype not in (getattr(torch, "float16", None), getattr(torch, "bfloat16", None))
        ):
            return False
        if getattr(self.config, "surgical_mask_override", None) is not None:
            return False
        if past_len is not None:
            if int(past_len) != 0:
                return False
        elif past_key_value is not None:
            eff_past = 0
            if hasattr(past_key_value, "get_seq_length"):
                try:
                    eff_past = int(past_key_value.get_seq_length(self.layer_idx))
                except TypeError:
                    eff_past = int(past_key_value.get_seq_length())
            elif isinstance(past_key_value, tuple) and len(past_key_value) == 2:
                eff_past = past_key_value[0].shape[-2]
            if eff_past != 0:
                return False
        return True

    def _apply_darksnail_block_bridge(self, bl: Any, RB: int, S: int, local_blocks: int) -> Any:
        from ultrametric.block_list import BlockLists

        salience = self._darksnail_token_salience
        if salience is None:
            return bl

        lists = bl.lists.clone()
        counts = bl.counts.clone()
        max_count = int(bl.max_count)
        B, H, NB = counts.shape
        dev = lists.device
        if NB <= local_blocks + 3 or max_count <= 2:
            return bl

        bridge_k = max(
            1,
            int(getattr(self.config, "surgical_darksnail_bridge_blocks", 4))
            + int(self._dynamic_bridge_blocks_delta),
        )
        use_mmr = bool(getattr(self.config, "surgical_enable_mmr_bridge", True))
        use_native = bool(getattr(self.config, "surgical_use_native_bridge", False))

        # Only invoke CPU Rust SparseRouteArena when already on CPU (never stall CUDA for CPU bridge!)
        if use_native and not use_mmr and not lists.is_cuda:
            try:
                from darksnail._sparse_native import apply_darksnail_block_bridge as _native_bridge

                res_bl = _native_bridge(
                    lists,
                    counts,
                    max_count=max_count,
                    RB=RB,
                    S=S,
                    local_blocks=local_blocks,
                    token_salience=salience,
                    bridge_k=bridge_k,
                    fallback_on_bounds=True,
                )
                return BlockLists(res_bl.lists, res_bl.counts, res_bl.max_count)
            except Exception:
                pass

        pad_len = NB * RB - S
        sal_pad = F.pad(salience, (0, pad_len), value=float("-inf")) if pad_len > 0 else salience[:, :, : NB * RB]
        sal_blocks = sal_pad.view(B, H, NB, RB)
        blk_sal = sal_blocks.max(dim=-1).values.to(dev)
        finite_sal = torch.where(torch.isfinite(sal_blocks), sal_blocks, torch.zeros_like(sal_blocks))
        blk_std = finite_sal.std(dim=-1, correction=0).to(dev)

        k_blk_nope_dev = (
            self._cached_k_blk_nope.detach().to(dev)
            if (use_mmr and self._cached_k_blk_nope is not None and self._cached_k_blk_nope.shape[2] == NB)
            else None
        )
        is_mid_layer = self.layer_idx in (17, 23, 29, 35, 41) or self.patched_layer_idx in (2, 3, 4, 5, 6)
        mmr_lambda1 = float(getattr(self.config, "surgical_mmr_lambda1", 0.15))
        mmr_lambda2 = float(
            getattr(self.config, "surgical_mmr_lambda2_mid", -0.05)
            if is_mid_layer
            else getattr(self.config, "surgical_mmr_lambda2_edge", -0.35)
        )

        def _pick_top_interior_batched(int_end: int, k_take_max: int) -> torch.Tensor:
            if k_blk_nope_dev is not None and k_take_max > 1:
                sel_local = select_mmr_diverse_blocks_batched(
                    blk_sal[:, :, 1:int_end],
                    k_blk_nope_dev[:, :, 1:int_end],
                    k=k_take_max,
                    lambda_1=mmr_lambda1,
                    lambda_2=mmr_lambda2,
                    blk_std=blk_std[:, :, 1:int_end],
                )
                return (sel_local + 1).to(torch.int32)
            return (torch.topk(blk_sal[:, :, 1:int_end], k=k_take_max, dim=-1).indices + 1).to(torch.int32)

        n_loc = local_blocks + 1

        # 1. Penultimate block NB - 2 retargeting (vectorized on-device, preserves counts identically)
        if NB >= local_blocks + 5:
            qb2 = NB - 2
            int_end2 = qb2 - local_blocks
            if int_end2 > 1:
                cnt2 = counts[:, :, qb2].to(torch.long)  # (B, H)
                n_int2 = (cnt2 - 1 - n_loc).clamp(min=0, max=int_end2 - 1)
                k2_max = int(n_int2.max().item())
                if k2_max > 0:
                    top2_all = _pick_top_interior_batched(int_end2, k2_max)  # (B, H, k2_max)
                    slot_k2 = torch.arange(k2_max, device=dev).view(1, 1, k2_max)
                    valid_k2 = slot_k2 < n_int2.unsqueeze(-1)
                    cand2 = torch.where(valid_k2, top2_all, torch.full_like(top2_all, NB + 1))
                    sorted2, _ = torch.sort(cand2, dim=-1)
                    cur_slice2 = lists[:, :, qb2, 1 : 1 + k2_max]
                    lists[:, :, qb2, 1 : 1 + k2_max] = torch.where(valid_k2, sorted2, cur_slice2)

        # 2. Tail query block NB - 1 donor-to-tail transfer (vectorized on-device, Delta Budget <= 0)
        qb = NB - 1
        int_end = qb - local_blocks
        if int_end > 1:
            m_int = int_end - 1
            cnt = counts[:, :, qb].to(torch.long)  # (B, H)
            n_int = (cnt - 1 - n_loc).clamp(min=0)
            cap_int = max(0, min(bridge_k, m_int, max_count - 1 - n_loc))
            target_int = torch.maximum(n_int, torch.full_like(n_int, cap_int))
            need = (target_int - n_int).clamp(min=0)
            need = torch.minimum(need, (max_count - cnt).clamp(min=0))

            d_start = local_blocks + 2
            d_end = NB - 2
            if d_end > d_start:
                d_cnt = counts[:, :, d_start:d_end].to(torch.long)  # (B, H, n_donors)
                d_n_int = (d_cnt - 1 - n_loc).clamp(min=0)
                cum_avail = d_n_int.cumsum(dim=-1)
                prev_avail = cum_avail - d_n_int
                take = torch.minimum((need.unsqueeze(-1) - prev_avail).clamp(min=0), d_n_int)
                donated = take.sum(dim=-1)  # (B, H)

                new_d_cnt = d_cnt - take
                slot_m = torch.arange(max_count, device=dev).view(1, 1, 1, max_count)
                src_slot = torch.where(
                    slot_m == 0,
                    slot_m,
                    (slot_m + take.unsqueeze(-1)).clamp(max=max_count - 1),
                )
                donor_lists = lists[:, :, d_start:d_end, :]
                shifted = torch.gather(donor_lists, dim=-1, index=src_slot)
                lists[:, :, d_start:d_end, :] = torch.where(
                    slot_m < new_d_cnt.unsqueeze(-1), shifted, torch.zeros_like(shifted)
                )
                counts[:, :, d_start:d_end] = new_d_cnt.to(counts.dtype)

                cnt = cnt + donated
                n_int = n_int + donated
                counts[:, :, qb] = cnt.to(counts.dtype)

            n_int_clamped = n_int.clamp(max=m_int)
            k_tail_max = int(n_int_clamped.max().item())
            if k_tail_max > 0:
                top_tail_all = _pick_top_interior_batched(int_end, k_tail_max)  # (B, H, k_tail_max)
                slot_kt = torch.arange(k_tail_max, device=dev).view(1, 1, k_tail_max)
                valid_kt = slot_kt < n_int_clamped.unsqueeze(-1)
                cand_t = torch.where(valid_kt, top_tail_all, torch.full_like(top_tail_all, NB + 1))
                sorted_t, _ = torch.sort(cand_t, dim=-1)  # (B, H, k_tail_max)

                slot_row = torch.arange(max_count, device=dev).view(1, 1, max_count)
                has_int = (n_int_clamped > 0).unsqueeze(-1)
                is_sink = slot_row == 0
                int_end_pos = 1 + n_int_clamped.unsqueeze(-1)
                is_int = (slot_row >= 1) & (slot_row < int_end_pos)
                is_loc = (slot_row >= int_end_pos) & (slot_row < cnt.unsqueeze(-1))

                gather_k = (slot_row - 1).clamp(0, k_tail_max - 1).expand(B, H, max_count)
                int_vals = torch.gather(sorted_t, dim=-1, index=gather_k)
                loc_vals = (int_end + (slot_row - int_end_pos)).to(torch.int32)
                cur_row = lists[:, :, qb, :]
                new_row = torch.where(
                    is_sink,
                    torch.zeros((1, 1, 1), dtype=torch.int32, device=dev),
                    torch.where(is_int, int_vals, torch.where(is_loc, loc_vals, cur_row)),
                )
                lists[:, :, qb, :] = torch.where(has_int, new_row, cur_row)

        return BlockLists(lists, counts, max_count)

    def _block_sparse_prefill_eligible(
        self,
        hidden_states: torch.Tensor,
        attention_mask: Optional[torch.Tensor],
        past_key_value: Any,
        past_len: Optional[int] = None,
    ) -> bool:
        """Checks whether `attention_backend='block_sparse'` should run `block_sparse_gemma4_prefill`."""
        if getattr(self.config, "surgical_attention_backend", "eager") != "block_sparse":
            return False
        if hidden_states.shape[1] <= 1:
            return False
        if getattr(self.config, "surgical_mask_override", None) is not None:
            return False
        if past_len is not None:
            if int(past_len) != 0:
                return False
        elif past_key_value is not None:
            eff_past = 0
            if hasattr(past_key_value, "get_seq_length"):
                try:
                    eff_past = int(past_key_value.get_seq_length(self.layer_idx))
                except TypeError:
                    eff_past = int(past_key_value.get_seq_length())
            elif isinstance(past_key_value, tuple) and len(past_key_value) == 2:
                eff_past = int(past_key_value[0].shape[-2])
            if eff_past != 0:
                return False
        return True

    def _block_sparse_prefill(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        assignments: Optional[torch.Tensor],
        r: int,
        block_assignments: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """
        Wires `block_sparse_gemma4_prefill` (native-GQA bfloat16/float16 Triton + CPU
        block-gather fallback + vectorized HiLS causal landmark block) and on-device
        block bridge into `SurgicalGemma4Attention`, while caching O(1) incremental
        decode states (`jssa_proj`, `jssa_k_sketch`, `jssa_tail_sum`, `v_sum`, `block_branch_id`).
        """
        from ultrametric.block_list import build_block_lists
        from ultrametric.block_sparse_kernel import (
            BlockLists as KernelBlockLists,
            block_sparse_gemma4_prefill,
            build_jssa_block_sketches,
            compute_jssa_projection,
        )

        RB = int(getattr(self.config, "surgical_route_block", 128))
        B, H, S, _ = q.shape
        NB = -(-S // RB)
        levels = (
            block_assignments.shape[-2]
            if block_assignments is not None
            else (assignments.shape[-2] if assignments is not None else 5)
        )
        eff_r = self._resolve_effective_depth(r, levels=levels, num_blocks=NB)

        if block_assignments is not None and block_assignments.shape[2] == NB:
            block_route = block_assignments[:, :, :NB, :eff_r, :].argmax(dim=-1).to(torch.int32)
        elif assignments is not None:
            idx = assignments[:, :, :S, :eff_r, :].argmax(dim=-1)
            votes = F.one_hot(idx, self.p).to(torch.float32)
            if NB * RB != S:
                votes = F.pad(votes, (0, 0, 0, 0, 0, NB * RB - S))
            block_route = votes.view(B, H, NB, RB, eff_r, self.p).sum(3).argmax(-1).to(torch.int32)
        else:
            assert block_assignments is not None
            # Down-bin fine-grained router blocks to NB target blocks via majority vote
            nb_src = block_assignments.shape[2]
            ba_f = block_assignments[:, :, :, :eff_r, :].float().permute(0, 1, 3, 4, 2).reshape(B * H * eff_r * self.p, 1, nb_src)
            ba_bin = F.adaptive_avg_pool1d(ba_f, NB).reshape(B, H, eff_r, self.p, NB).permute(0, 1, 4, 2, 3)
            block_route = ba_bin.argmax(dim=-1).to(torch.int32)

        # Cache O(1) incremental decode states: block_branch_id, v_sum/v_tail_mean (CertKV), and JSSA sketch
        powers = (self.p ** torch.arange(eff_r, device=q.device, dtype=torch.long)).view(1, 1, 1, eff_r)
        if self.kv_grouped_routing and self.router.num_heads == self.num_key_value_heads and H > self.num_key_value_heads:
            g_rep = max(1, H // max(1, self.num_key_value_heads))
            self._cached_block_branch_id = (block_route[:, ::g_rep, :, :].long() * powers).sum(dim=-1)
        else:
            self._cached_block_branch_id = (block_route.long() * powers).sum(dim=-1)
        self._cached_branch_r = eff_r
        if assignments is not None:
            self._cached_branch_id = (assignments[:, :, :S, :eff_r, :].argmax(dim=-1) * powers.view(-1)).sum(dim=-1)
        else:
            self._cached_branch_id = None

        v_sum = v.float().sum(dim=-2).detach()
        self._cached_v_sum = v_sum
        self._cached_v_count = S
        self._cached_v_tail_mean = v_sum / float(max(1, S))

        if bool(getattr(self.config, "surgical_enable_jssa", False)):
            jssa_rank = int(getattr(self.config, "surgical_jssa_rank", 64))
            try:
                proj = compute_jssa_projection(q.detach(), k.detach(), rank=jssa_rank)
                k_sketch, proj = build_jssa_block_sketches(k.detach(), proj=proj, route_block=RB, rank=jssa_rank)
                self._cached_jssa_proj = proj
                self._cached_jssa_k_sketch = k_sketch
                rem = S % RB
                self._cached_jssa_tail_sum = (
                    k[:, :, -rem:, :].float().sum(dim=2).detach() if rem > 0 else None
                )
                self._cached_jssa_len = S
            except Exception:
                self._cached_jssa_proj = None
                self._cached_jssa_k_sketch = None
                self._cached_jssa_tail_sum = None
                self._cached_jssa_len = 0
        else:
            self._cached_jssa_proj = None
            self._cached_jssa_k_sketch = None
            self._cached_jssa_tail_sum = None
            self._cached_jssa_len = 0

        local_window = int(getattr(self.config, "surgical_local_window", 16))
        local_blocks = -(-local_window // RB) if local_window > 0 else 0

        bl_kwargs: Dict[str, Any] = dict(
            is_causal=True,
            sink_block=True,
            local_blocks=local_blocks,
            arity=self.p,
        )
        if self.router.prime_arities is not None:
            if not hasattr(SurgicalGemma4Attention, "_bl_has_head_arities"):
                SurgicalGemma4Attention._bl_has_head_arities = (
                    "head_arities" in inspect.signature(build_block_lists).parameters
                )
            if SurgicalGemma4Attention._bl_has_head_arities:
                bl_kwargs["head_arities"] = self.router.head_arities

        bl = build_block_lists(block_route, eff_r, **bl_kwargs)

        if (
            getattr(self.config, "surgical_darksnail_mode", False)
            and getattr(self.config, "surgical_mask_override", None) is None
        ):
            bl = self._apply_darksnail_block_bridge(bl, RB=RB, S=S, local_blocks=local_blocks)

        k_bl = KernelBlockLists(bl.lists, bl.counts, int(bl.max_count))

        if getattr(self.config, "surgical_collect_stats", False):
            lens = torch.full((NB,), RB, dtype=torch.float32, device=q.device)
            lens[-1] = S - (NB - 1) * RB
            c = k_bl.counts.to(torch.float32)
            allowed = ((c - 1) * RB * lens + lens * (lens + 1) / 2).sum(-1)
            self.last_mean_allowed_keys = float((allowed.mean() / S).item())
            self.last_mean_causal_keys = float((S + 1) / 2.0)
            self.last_block_density = float((c.sum() / (B * H * NB * (NB + 1) / 2)).item())

        enable_hils = bool(getattr(self.config, "surgical_enable_hils_landmark", False))
        hils_weight = float(getattr(self.config, "surgical_hils_landmark_weight", 1.0))

        return block_sparse_gemma4_prefill(
            q,
            k,
            v,
            k_bl,
            route_block=RB,
            is_causal=True,
            sm_scale=self.scale,
            enable_hils_landmark=enable_hils,
            hils_landmark_weight=hils_weight,
        )

    def _block_sparse_decode(
        self,
        q: torch.Tensor,
        k_kv: torch.Tensor,
        v_kv: torch.Tensor,
        assignments: Optional[torch.Tensor],
        r: int,
        local_window: int,
        darksnail_mode: bool,
        block_assignments: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """
        Wires `span_shielded_gemma4_decode` (JSSA + CVSA + CertKV + KVFetch) into
        `SurgicalGemma4Attention` for `seq_len == 1` autoregressive decoding with O(1)
        incremental state updates (`block_branch_id`, `jssa_k_sketch`, `v_tail_mean`).
        """
        from ultrametric.block_sparse_kernel import (
            build_jssa_block_sketches,
            compute_jssa_projection,
            span_shielded_gemma4_decode,
            update_jssa_block_sketches_incremental,
        )

        RB = int(getattr(self.config, "surgical_route_block", 128))
        B, H, _, _ = q.shape
        L_kv = k_kv.shape[-2]
        NB = -(-L_kv // RB)
        levels = (
            block_assignments.shape[-2]
            if block_assignments is not None
            else (assignments.shape[-2] if assignments is not None else 5)
        )
        eff_r = self._resolve_effective_depth(r, levels=levels, num_blocks=NB)

        # O(1) incremental block_branch_id update (size NB <= 128 instead of L_kv <= 16384!)
        block_branch_id: Optional[torch.Tensor] = None
        if block_assignments is not None:
            powers = self.p ** torch.arange(eff_r, device=block_assignments.device, dtype=torch.long)
            use_kv_b = (
                self.kv_grouped_routing
                and self.router.num_heads == self.num_key_value_heads
                and block_assignments.shape[1] > self.num_key_value_heads
            )
            g_rep = max(1, block_assignments.shape[1] // max(1, self.num_key_value_heads))
            ba_src = block_assignments[:, ::g_rep, :, :, :] if use_kv_b else block_assignments
            if (
                self._cached_block_branch_id is not None
                and self._cached_branch_r == eff_r
                and self._cached_block_branch_id.shape[1] == ba_src.shape[1]
                and self._cached_block_branch_id.shape[2] in (NB, NB - 1)
            ):
                tail_b = (ba_src[:, :, -1:, :eff_r, :].argmax(dim=-1) * powers).sum(dim=-1)
                if NB > self._cached_block_branch_id.shape[2]:
                    block_branch_id = torch.cat([self._cached_block_branch_id, tail_b], dim=-1)
                else:
                    block_branch_id = self._cached_block_branch_id
                    block_branch_id[:, :, -1:] = tail_b
            else:
                if ba_src.shape[2] >= NB:
                    block_branch_id = (ba_src[:, :, :NB, :eff_r, :].argmax(dim=-1) * powers).sum(dim=-1)
                else:
                    nb_src = ba_src.shape[2]
                    ba_f = ba_src[:, :, :, :eff_r, :].float().permute(0, 1, 3, 4, 2).reshape(
                        B * ba_src.shape[1] * eff_r * self.p, 1, nb_src
                    )
                    ba_bin = F.adaptive_avg_pool1d(ba_f, NB).reshape(
                        B, ba_src.shape[1], eff_r, self.p, NB
                    ).permute(0, 1, 4, 2, 3)
                    block_branch_id = (ba_bin.argmax(dim=-1) * powers).sum(dim=-1)
            self._cached_block_branch_id = block_branch_id
            self._cached_branch_r = eff_r

        shield_tokens = self._darksnail_shield_tokens if darksnail_mode else None
        enable_jssa = bool(getattr(self.config, "surgical_enable_jssa", False))
        enable_cvsa = bool(getattr(self.config, "surgical_enable_cvsa", False))
        enable_certkv = bool(getattr(self.config, "surgical_enable_certkv", False))
        enable_kvfetch = bool(getattr(self.config, "surgical_enable_kvfetch", False))
        cvsa_threshold = float(getattr(self.config, "surgical_cvsa_threshold", 0.90))
        jssa_rank = int(getattr(self.config, "surgical_jssa_rank", 64))
        jssa_top_k = int(getattr(self.config, "surgical_jssa_top_k", 4))
        # When JSSA (+ CVSA/KVFetch/shield_tokens) is active, avoid the O(L_kv) full-cache decode_k scan!
        decode_k = (
            0
            if enable_jssa
            else (int(getattr(self.config, "surgical_darksnail_decode_k", 64)) if darksnail_mode else 0)
        )

        # O(1) incremental CertKV running mean update
        if enable_certkv:
            if self._cached_v_sum is not None and self._cached_v_count == L_kv - 1:
                self._cached_v_sum = self._cached_v_sum + v_kv[:, :, -1, :].float().detach()
                self._cached_v_count = L_kv
                self._cached_v_tail_mean = self._cached_v_sum / float(L_kv)
            elif self._cached_v_tail_mean is None or self._cached_v_count != L_kv:
                self._cached_v_sum = v_kv.float().sum(dim=-2).detach()
                self._cached_v_count = L_kv
                self._cached_v_tail_mean = self._cached_v_sum / float(max(1, L_kv))

        # O(1) incremental JSSA block-sketch update (zero full-cache rescan even across block boundaries!)
        jssa_proj_use: Optional[torch.Tensor] = None
        jssa_sketch_use: Optional[torch.Tensor] = None
        if enable_jssa:
            if (
                self._cached_jssa_proj is not None
                and self._cached_jssa_k_sketch is not None
                and self._cached_jssa_len == L_kv - 1
            ):
                k_sk, t_sum, new_len = update_jssa_block_sketches_incremental(
                    self._cached_jssa_k_sketch,
                    self._cached_jssa_proj,
                    k_kv[:, :, -1:, :].detach(),
                    prev_len=L_kv - 1,
                    tail_sum=self._cached_jssa_tail_sum,
                    route_block=RB,
                )
                self._cached_jssa_k_sketch = k_sk
                self._cached_jssa_tail_sum = t_sum
                self._cached_jssa_len = new_len
            elif (
                self._cached_jssa_proj is not None
                and self._cached_jssa_k_sketch is not None
                and self._cached_jssa_len == L_kv
                and self._cached_jssa_k_sketch.shape[2] == NB
            ):
                pass
            else:
                # Cold start without preceding prefill: build once and cache for all subsequent steps
                proj_in = (
                    self._cached_jssa_proj
                    if self._cached_jssa_proj is not None
                    else compute_jssa_projection(q.detach(), k_kv.detach(), rank=jssa_rank)
                )
                k_sk, proj_in = build_jssa_block_sketches(
                    k_kv.detach(), proj=proj_in, route_block=RB, rank=jssa_rank
                )
                rem = L_kv % RB
                self._cached_jssa_proj = proj_in
                self._cached_jssa_k_sketch = k_sk
                self._cached_jssa_tail_sum = (
                    k_kv[:, :, -rem:, :].float().sum(dim=2).detach() if rem > 0 else None
                )
                self._cached_jssa_len = L_kv

            jssa_proj_use = self._cached_jssa_proj
            jssa_sketch_use = self._cached_jssa_k_sketch

        return span_shielded_gemma4_decode(
            q,
            k_kv,
            v_kv,
            branch_id=None,
            block_branch_id=block_branch_id,
            shield_tokens=shield_tokens,
            r=eff_r,
            local_window=local_window,
            sink_block=True,
            route_block=RB,
            sm_scale=self.scale,
            decode_k=decode_k,
            enable_jssa=enable_jssa,
            jssa_rank=jssa_rank,
            jssa_top_k=jssa_top_k,
            jssa_proj=jssa_proj_use,
            jssa_k_sketch=jssa_sketch_use,
            enable_cvsa=enable_cvsa,
            cvsa_threshold=cvsa_threshold,
            enable_certkv=enable_certkv,
            v_tail_mean=self._cached_v_tail_mean if enable_certkv else None,
            enable_kvfetch=enable_kvfetch,
        )

    def _block_list_prefill(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        assignments: torch.Tensor,
        r: int,
        block_assignments: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        from ultrametric.block_list import block_list_attention, build_block_lists

        RB = int(getattr(self.config, "surgical_route_block", 128))
        B, H, S, _ = q.shape
        NB = -(-S // RB)

        if block_assignments is not None and block_assignments.shape[2] == NB:
            block_route = block_assignments[:, :, :NB, :r, :].argmax(dim=-1).to(torch.int32)
        else:
            idx = assignments[:, :, :S, :r, :].argmax(dim=-1)
            votes = F.one_hot(idx, self.p).to(torch.float32)
            if NB * RB != S:
                votes = F.pad(votes, (0, 0, 0, 0, 0, NB * RB - S))
            block_route = votes.view(B, H, NB, RB, r, self.p).sum(3).argmax(-1).to(torch.int32)

        local_window = int(getattr(self.config, "surgical_local_window", 16))
        local_blocks = -(-local_window // RB) if local_window > 0 else 0

        bl_kwargs: Dict[str, Any] = dict(
            is_causal=True,
            sink_block=True,
            local_blocks=local_blocks,
            arity=self.p,
        )
        if self.router.prime_arities is not None:
            sig = inspect.signature(build_block_lists)
            if "head_arities" in sig.parameters:
                bl_kwargs["head_arities"] = self.router.head_arities

        bl = build_block_lists(block_route, r, **bl_kwargs)

        if (
            getattr(self.config, "surgical_darksnail_mode", False)
            and getattr(self.config, "surgical_mask_override", None) is None
        ):
            bl = self._apply_darksnail_block_bridge(bl, RB=RB, S=S, local_blocks=local_blocks)

        if getattr(self.config, "surgical_collect_stats", False):
            lens = torch.full((NB,), RB, dtype=torch.float32, device=q.device)
            lens[-1] = S - (NB - 1) * RB
            c = bl.counts.to(torch.float32)
            allowed = ((c - 1) * RB * lens + lens * (lens + 1) / 2).sum(-1)
            self.last_mean_allowed_keys = float((allowed.mean() / S).item())
            self.last_mean_causal_keys = float((S + 1) / 2.0)
            self.last_block_density = float((c.sum() / (B * H * NB * (NB + 1) / 2)).item())

        return block_list_attention(
            q, k, v, bl, route_block=RB, is_causal=True, sm_scale=self.scale, soft_block_bias=None
        )

    def forward(
        self,
        hidden_states: torch.Tensor,
        position_embeddings: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
        attention_mask: Optional[torch.Tensor] = None,
        past_key_values: Any = None,
        **kwargs: Any,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        if getattr(self, "root_config", None) is not None and self.root_config is not self.config:
            for _k, _v in self.root_config.__dict__.items():
                if _k.startswith("surgical_") or _k in ("preserve_sinks",):
                    setattr(self.config, _k, _v)

        batch_size, seq_len, _ = hidden_states.size()
        past_key_value = kwargs.get("cache", None)
        if past_key_value is None:
            past_key_value = kwargs.get("past_key_value", past_key_values)
        shared_kv_states = kwargs.get("shared_kv_states", None)
        position_ids = kwargs.get("position_ids", None)

        req_depth_cfg = getattr(self.config, "surgical_req_depth", None)
        mask_override = getattr(self.config, "surgical_mask_override", None)
        darksnail_mode = bool(getattr(self.config, "surgical_darksnail_mode", False))

        # Audit Fix #5: Only run inline 64-D Callosal Bridge hook when explicitly enabled AND in darksnail_mode
        run_inline_hook = (
            bool(getattr(self.config, "surgical_enable_global_hook", False))
            and darksnail_mode
            and (req_depth_cfg is None or req_depth_cfg > 0)
            and mask_override is None
        )

        # Estimate past_len for fallback 2D RoPE cache during decode
        past_len = 0
        if past_key_value is not None:
            if hasattr(past_key_value, "get_seq_length"):
                try:
                    past_len = int(past_key_value.get_seq_length(self.layer_idx))
                except TypeError:
                    past_len = int(past_key_value.get_seq_length())
            elif isinstance(past_key_value, tuple) and len(past_key_value) == 2:
                past_len = int(past_key_value[0].shape[-2])

        # --- Step 1: Gemma 4 Q, K, V Projections & Per-Head RMSNorms ---
        q = self.q_proj(hidden_states).view(batch_size, seq_len, self.num_heads, self.head_dim)
        if self.q_norm is not None:
            q = self.q_norm(q)

        # Audit Fix #6: Support both HuggingFace 5.5 `past_key_value.shared_layers[kv_shared_layer_index]`
        # and dict-based `shared_kv_states[layer_type]`
        has_hf_shared_kv = (
            bool(self.is_kv_shared_layer)
            and past_key_value is not None
            and hasattr(past_key_value, "shared_layers")
            and self.kv_shared_layer_index in getattr(past_key_value, "shared_layers", {})
        )
        has_dict_shared_kv = (
            bool(self.is_kv_shared_layer)
            and shared_kv_states is not None
            and self.layer_type in shared_kv_states
        )
        is_kv_shared = has_hf_shared_kv or has_dict_shared_kv

        k_raw_log_norm: Optional[torch.Tensor] = None
        if not is_kv_shared:
            k_raw = self.k_proj(hidden_states).view(
                batch_size, seq_len, self.num_key_value_heads, self.head_dim
            )
            # VestigeKV (arXiv:2609.03949): capture pre-RMSNorm intrinsic amplitude before k_norm flattens sphere
            k_raw_log_norm = torch.log1p(
                torch.linalg.vector_norm(k_raw.detach().float(), ord=2, dim=-1)
            ).transpose(1, 2)  # (B, H_kv, seq_len)
            self._last_k_raw_log_norm = k_raw_log_norm
            if self.v_proj is not None:
                v_raw = self.v_proj(hidden_states).view(
                    batch_size, seq_len, self.num_key_value_heads, self.head_dim
                )
            else:
                v_raw = k_raw

            k = self.k_norm(k_raw) if self.k_norm is not None else k_raw
            v = self.v_norm(v_raw) if self.v_norm is not None else v_raw

            q = q.transpose(1, 2)
            k = k.transpose(1, 2)
            v = v.transpose(1, 2)
        else:
            q = q.transpose(1, 2)

        # --- Step 2: Gemma 4 Proportional RoPE (25% rotated, 75% unrotated) ---
        if position_embeddings is not None:
            cos, sin = position_embeddings
            q = apply_gemma4_prope(q, cos, sin, layout=self.prope_layout)
            if not is_kv_shared:
                k = apply_gemma4_prope(k, cos, sin, layout=self.prope_layout)
        else:
            needed_len = past_len + seq_len
            if self._rope_cache is None or self._rope_cache[0].shape[0] < needed_len:
                self._rope_cache = build_gemma4_prope_cache(
                    max(needed_len, 2048),
                    head_dim=self.head_dim,
                    theta=1000000.0,
                    partial_rotary_factor=self.p_rope_ratio,
                    device=hidden_states.device,
                    layout=self.prope_layout,
                )
            cos, sin = self._rope_cache
            q = apply_gemma4_prope(
                q, cos, sin, layout=self.prope_layout, position_ids=position_ids, position_offset=past_len
            )
            if not is_kv_shared:
                k = apply_gemma4_prope(
                    k, cos, sin, layout=self.prope_layout, position_ids=position_ids, position_offset=past_len
                )

        # --- Step 3: Optional Inline 64-D Callosal Bridge Residual Conditioning ---
        delta_h_bridge: Optional[torch.Tensor] = None
        if not is_kv_shared and self.global_hook is not None and run_inline_hook:
            _, _, h_bridged, _ = self.global_hook.forward_global_kv_hook(
                k_global=k,
                hidden_states=hidden_states,
                v_global=v,
                q_global=q,
                prope_layout=self.prope_layout,
            )
            delta_h_bridge = h_bridged - hidden_states

        # --- Step 4: KV Cache & Gemma 4 Shared-KV State Propagation ---
        if has_hf_shared_kv:
            k, v = past_key_value.shared_layers[self.kv_shared_layer_index]
            k = k.to(q.device)
            v = v.to(q.device)
        elif has_dict_shared_kv:
            k, v = shared_kv_states[self.layer_type]
            k = k.to(q.device)
            v = v.to(q.device)
        else:
            if past_key_value is not None:
                if hasattr(past_key_value, "update"):
                    cache_kwargs = {}
                    if kwargs.get("cache_position") is not None:
                        cache_kwargs["cache_position"] = kwargs["cache_position"]
                    try:
                        if cache_kwargs:
                            k, v = past_key_value.update(k, v, self.layer_idx, cache_kwargs)
                        else:
                            k, v = past_key_value.update(k, v, self.layer_idx)
                    except TypeError:
                        try:
                            k, v = past_key_value.update(k, v, self.layer_idx)
                        except TypeError:
                            k, v = past_key_value.update(k, v, self.layer_idx, {})
                elif isinstance(past_key_value, tuple):
                    k = torch.cat([past_key_value[0], k], dim=-2)
                    v = torch.cat([past_key_value[1], v], dim=-2)
                if self.store_full_length_kv:
                    if not hasattr(past_key_value, "shared_layers"):
                        try:
                            past_key_value.shared_layers = {}
                        except Exception:
                            pass
                    if hasattr(past_key_value, "shared_layers"):
                        past_key_value.shared_layers[self.layer_idx] = (k, v)
            if self.store_full_length_kv and shared_kv_states is not None:
                shared_kv_states[self.layer_type] = (k, v)

        # --- Step 5: Post-p-RoPE `k_nope` Ultrametric Routing & DarkSnail Outlier Shield ---
        # Determine sparse fast-paths BEFORE calling `_repeat_kv` so `block_sparse` prefill and
        # decode NEVER allocate or copy 8x expanded KV caches!
        # Use `eff_past_len = L_kv - seq_len` (0 for true prefill, even after `past_key_value.update()`
        # mutated the cache in Step 4 and on KV-shared layers!).
        L_kv = k.shape[-2]
        eff_past_len = int(L_kv - seq_len)
        use_block_sparse = self._block_sparse_prefill_eligible(
            hidden_states, attention_mask, past_key_value, past_len=eff_past_len
        )
        use_block_list = (not use_block_sparse) and self._block_list_eligible(
            hidden_states, attention_mask, past_key_value, past_len=eff_past_len
        )
        tau = float(getattr(self.config, "surgical_tau", 1.0))
        local_window = int(getattr(self.config, "surgical_local_window", 16))
        surgical_req_depth = req_depth_cfg if req_depth_cfg == 0 else getattr(self.config, "surgical_req_depth", None)
        use_block_sparse_decode = (
            seq_len == 1
            and L_kv > 1
            and getattr(self.config, "surgical_attention_backend", "eager") == "block_sparse"
            and mask_override is None
            and surgical_req_depth != 0
            and not bool(kwargs.get("output_attentions", False))
        )

        skip_routing = (
            ((surgical_req_depth == 0 and mask_override is None) or mask_override == "window")
            and not (self.training or self.router.training)
        )
        if skip_routing:
            self.current_penalty = hidden_states.new_zeros(()) if hasattr(hidden_states, "new_zeros") else torch.zeros(1)
            assignments = None
            block_assignments = None
        else:
            # Pass unexpanded `k` (H_kv) directly; skip L_kv token-assignment concat on block_sparse decode
            # and long-context block_sparse prefill (when router block size == surgical_route_block).
            cfg_rb_eff = int(getattr(self.config, "surgical_route_block", 128))
            rb_matches_cfg = (L_kv >= 8 * cfg_rb_eff) or (cfg_rb_eff <= 1)
            need_tok_assign = not (
                use_block_sparse_decode or (use_block_sparse and req_depth_cfg != 0 and rb_matches_cfg)
            )
            assignments, block_assignments, load_balance_loss = self._compute_qk_routing(
                q, k, tau=tau, past_key_value=past_key_value, need_token_assignments=need_tok_assign
            )
            self.current_penalty = load_balance_loss

        if darksnail_mode and seq_len > 1 and mask_override is None:
            self._update_darksnail_shield(q, k, k_kv=k, k_raw_log_norm=k_raw_log_norm)

        if use_block_sparse:
            if req_depth_cfg == 0:
                if getattr(self.config, "surgical_collect_stats", False):
                    S = q.shape[-2]
                    self.last_mean_allowed_keys = float((S + 1) / 2.0)
                    self.last_mean_causal_keys = float((S + 1) / 2.0)
                    self.last_block_density = 1.0
                k_exp = _repeat_kv(k, self.num_key_value_groups)
                v_exp = _repeat_kv(v, self.num_key_value_groups)
                out = F.scaled_dot_product_attention(q, k_exp, v_exp, is_causal=True, scale=self.scale)
            else:
                levels_p = block_assignments.shape[-2] if block_assignments is not None else assignments.shape[-2]
                r = req_depth_cfg if req_depth_cfg is not None else levels_p // 2
                out = self._block_sparse_prefill(
                    q, k, v, assignments, min(r, levels_p), block_assignments=block_assignments
                )
            out = out.transpose(1, 2).contiguous().view(batch_size, seq_len, -1)
            proj_out = self.o_proj(out)
            if delta_h_bridge is not None:
                proj_out = proj_out + delta_h_bridge
            return proj_out, None

        # Fast-path 6B-sparse: `attention_backend == "block_sparse"` single-token decode via `span_shielded_gemma4_decode`
        if use_block_sparse_decode:
            levels = (
                block_assignments.shape[-2]
                if block_assignments is not None
                else (assignments.shape[-2] if assignments is not None else 5)
            )
            r_dec = surgical_req_depth if surgical_req_depth is not None else (levels // 2)
            out = self._block_sparse_decode(
                q,
                k,
                v,
                assignments=assignments,
                r=r_dec,
                local_window=local_window,
                darksnail_mode=darksnail_mode,
                block_assignments=block_assignments,
            )
            out = out.transpose(1, 2).contiguous().view(batch_size, 1, -1)
            proj_out = self.o_proj(out)
            if delta_h_bridge is not None:
                proj_out = proj_out + delta_h_bridge
            return proj_out, None

        # Broadcast 4 KV heads -> 32 Query heads only for dense / block_list / eager paths
        k_exp = _repeat_kv(k, self.num_key_value_groups)
        v_exp = _repeat_kv(v, self.num_key_value_groups)

        if use_block_list:
            if req_depth_cfg == 0:
                if getattr(self.config, "surgical_collect_stats", False):
                    S = q.shape[-2]
                    self.last_mean_allowed_keys = float((S + 1) / 2.0)
                    self.last_mean_causal_keys = float((S + 1) / 2.0)
                    self.last_block_density = 1.0
                out = F.scaled_dot_product_attention(q, k_exp, v_exp, is_causal=True, scale=self.scale)
            else:
                r = req_depth_cfg if req_depth_cfg is not None else assignments.shape[-2] // 2
                out = self._block_list_prefill(
                    q, k_exp, v_exp, assignments, min(r, assignments.shape[-2]), block_assignments=block_assignments
                )
            out = out.transpose(1, 2).contiguous().view(batch_size, seq_len, -1)
            proj_out = self.o_proj(out)
            if delta_h_bridge is not None:
                proj_out = proj_out + delta_h_bridge
            return proj_out, None

        # --- Step 6: Memory-Efficient Chunked Ultrametric + Beltrami Masking ---
        want_attn_weights = bool(kwargs.get("output_attentions", False)) or (seq_len <= 64 and L_kv <= 128)

        # Fast-path 6A: Dense attention (`surgical_req_depth == 0` and `mask_override is None`)
        if surgical_req_depth == 0 and mask_override is None:
            if getattr(self.config, "surgical_collect_stats", False) and seq_len > 1:
                self.last_mean_allowed_keys = float((L_kv + 1) / 2.0)
                self.last_mean_causal_keys = float((L_kv + 1) / 2.0)
            no_pad = (
                attention_mask is None
                or (isinstance(attention_mask, torch.Tensor) and attention_mask.dim() >= 4)
                or (
                    isinstance(attention_mask, torch.Tensor)
                    and attention_mask.dim() == 2
                    and bool((attention_mask[:, :L_kv] != 0).all())
                )
            )
            if not want_attn_weights and no_pad:
                if seq_len == L_kv or seq_len == 1:
                    out = F.scaled_dot_product_attention(
                        q, k_exp, v_exp, is_causal=(seq_len > 1 and seq_len == L_kv), scale=self.scale
                    )
                else:
                    idx_q = torch.arange(L_kv - seq_len, L_kv, device=hidden_states.device)
                    idx_k = torch.arange(L_kv, device=hidden_states.device)
                    causal_2d = (idx_k.unsqueeze(0) <= idx_q.unsqueeze(1)).view(1, 1, seq_len, L_kv)
                    out = F.scaled_dot_product_attention(
                        q, k_exp, v_exp, attn_mask=causal_2d, is_causal=False, scale=self.scale
                    )
                out = out.transpose(1, 2).contiguous().view(batch_size, seq_len, -1)
                proj_out = self.o_proj(out)
                if delta_h_bridge is not None:
                    proj_out = proj_out + delta_h_bridge
                return proj_out, None

            scores = torch.matmul(q.to(torch.float32), k_exp.to(torch.float32).transpose(-2, -1)) * self.scale
            if isinstance(attention_mask, torch.Tensor):
                if attention_mask.dim() == 2:
                    pad_mask = (attention_mask[:, :L_kv] == 0).unsqueeze(1).unsqueeze(2)
                    scores.masked_fill_(pad_mask, float("-inf"))
                elif attention_mask.dim() >= 4:
                    mask_slice = attention_mask[..., :seq_len, :L_kv]
                    if mask_slice.dtype == torch.bool:
                        scores.masked_fill_(~mask_slice, float("-inf"))
                    else:
                        scores.add_(mask_slice)
            if seq_len > 1:
                idx_q = torch.arange(L_kv - seq_len, L_kv, device=hidden_states.device)
                idx_k = torch.arange(L_kv, device=hidden_states.device)
                scores.masked_fill_(idx_k.unsqueeze(0) > idx_q.unsqueeze(1), float("-inf"))
            attn_weights = F.softmax(scores, dim=-1, dtype=torch.float32).nan_to_num_(0.0).to(v_exp.dtype)
            del scores
            out = torch.matmul(attn_weights, v_exp)
            out = out.transpose(1, 2).contiguous().view(batch_size, seq_len, -1)
            proj_out = self.o_proj(out)
            if delta_h_bridge is not None:
                proj_out = proj_out + delta_h_bridge
            return proj_out, (attn_weights if want_attn_weights else None)

        # Fast-path 6B: Single-token autoregressive decode (`seq_len == 1` and `not want_attn_weights`)
        # Runs native bfloat16 GEMV (`< 2 MB` memory) and caches `branch_id` across decode tokens.
        if seq_len == 1 and not want_attn_weights:
            scores = torch.matmul(q, k_exp.transpose(-2, -1)) * self.scale
            if isinstance(attention_mask, torch.Tensor) and attention_mask.dim() == 2:
                pad_mask = (attention_mask[:, :L_kv] == 0).unsqueeze(1).unsqueeze(2)
                scores.masked_fill_(pad_mask, float("-inf"))

            if mask_override == "window":
                W = int(getattr(self.config, "surgical_window_size", 256) or 256)
                idx_k = torch.arange(L_kv, device=hidden_states.device)
                win_1d = idx_k > (L_kv - 1 - W)
                win_1d[0] = True
                um_mask_bool = win_1d.view(1, 1, 1, L_kv)
            else:
                levels = assignments.shape[-2] if assignments is not None else 5
                RB_eff = max(1, int(getattr(self.config, "surgical_route_block", 128)))
                r = self._resolve_effective_depth(surgical_req_depth, levels=levels, num_blocks=-(-L_kv // RB_eff))
                if assignments is not None:
                    powers = self.p ** torch.arange(r, device=assignments.device)
                    if (
                        self._cached_branch_id is not None
                        and self._cached_branch_r == r
                        and self._cached_branch_id.shape[2] == L_kv - 1
                    ):
                        new_b = (assignments[:, :, -1:, :r, :].argmax(dim=-1) * powers).sum(dim=-1)
                        branch_id = torch.cat([self._cached_branch_id, new_b], dim=-1)
                    else:
                        branch_id = (assignments[:, :, :L_kv, :r, :].argmax(dim=-1) * powers).sum(dim=-1)
                    self._cached_branch_id = branch_id
                    self._cached_branch_r = r
                    um_mask_bool = branch_id[:, :, -1:].unsqueeze(-1) == branch_id[:, :, :L_kv].unsqueeze(-2)
                    if local_window > 0:
                        um_mask_bool[..., :, max(0, L_kv - local_window) :] = True
                    um_mask_bool[..., :, 0] = True
                else:
                    um_mask_bool = torch.ones(
                        (batch_size, self.num_heads, 1, L_kv), dtype=torch.bool, device=hidden_states.device
                    )

                if darksnail_mode and mask_override is None:
                    sh_tokens = self._darksnail_shield_tokens
                    if sh_tokens is not None:
                        sh_idx = sh_tokens.unsqueeze(2).clamp(0, L_kv - 1)
                        um_mask_bool.scatter_(-1, sh_idx, True)
                    decode_k = min(int(getattr(self.config, "surgical_darksnail_decode_k", 64)), L_kv)
                    if decode_k > 0:
                        live_pool = F.max_pool1d(
                            scores.to(torch.float32).squeeze(2).reshape(batch_size * self.num_heads, 1, L_kv),
                            kernel_size=9,
                            stride=1,
                            padding=4,
                        ).reshape(batch_size, self.num_heads, 1, L_kv)
                        _, live_top = live_pool.topk(decode_k, dim=-1)
                        um_mask_bool.scatter_(-1, live_top, True)
                elif mask_override == "oracle":
                    W = int(getattr(self.config, "surgical_window_size", 256) or 256)
                    recent_w = min(128, W)
                    top_k = max(0, W - recent_w)
                    idx_k = torch.arange(L_kv, device=hidden_states.device)
                    band = (idx_k > (L_kv - 1 - recent_w)).view(1, 1, 1, L_kv)
                    um_mask_bool = band.expand(batch_size, self.num_heads, 1, L_kv).clone()
                    if top_k > 0:
                        oracle_scores = scores.to(torch.float32).masked_fill(band, float("-inf"))
                        _, topk_indices = oracle_scores.topk(min(top_k, L_kv), dim=-1)
                        um_mask_bool.scatter_(-1, topk_indices, True)
                    um_mask_bool[..., :, 0] = True

            scores.masked_fill_(~um_mask_bool, float("-inf"))
            w_dec = F.softmax(scores, dim=-1, dtype=torch.float32).nan_to_num_(0.0).to(v_exp.dtype)
            out = torch.matmul(w_dec, v_exp)
            out = out.transpose(1, 2).contiguous().view(batch_size, 1, -1)
            proj_out = self.o_proj(out)
            if delta_h_bridge is not None:
                proj_out = proj_out + delta_h_bridge
            return proj_out, None

        # Fast-path 6C: Head-chunked long-context prefill (`seq_len > 64` and `not want_attn_weights`)
        # Computes both `m_chunk` and `s_chunk` for `head_chunk = 2` heads at a time (`< 350 MB` peak VRAM).
        if not want_attn_weights:
            idx_q = torch.arange(L_kv - seq_len, L_kv, device=hidden_states.device)
            idx_k = torch.arange(L_kv, device=hidden_states.device)
            causal_2d = idx_k.unsqueeze(0) <= idx_q.unsqueeze(1)
            collect_stats = bool(getattr(self.config, "surgical_collect_stats", False))
            if collect_stats:
                self.last_mean_causal_keys = float(causal_2d.sum(-1).float().mean().item())

            win_2d: Optional[torch.Tensor] = None
            local_band_2d: Optional[torch.Tensor] = None
            branch_id: Optional[torch.Tensor] = None

            if mask_override == "window":
                W = int(getattr(self.config, "surgical_window_size", 256) or 256)
                win_2d = idx_k.unsqueeze(0) > (idx_q.unsqueeze(1) - W)
                win_2d[:, 0] = True
                win_2d &= causal_2d
                if collect_stats:
                    self.last_mean_allowed_keys = float(win_2d.sum(-1).float().mean().item())
            else:
                levels = assignments.shape[-2] if assignments is not None else 5
                RB_eff = max(1, int(getattr(self.config, "surgical_route_block", 128)))
                r = self._resolve_effective_depth(surgical_req_depth, levels=levels, num_blocks=-(-L_kv // RB_eff))
                if assignments is not None:
                    powers = self.p ** torch.arange(r, device=assignments.device)
                    branch_id = (assignments[:, :, :L_kv, :r, :].argmax(dim=-1) * powers).sum(dim=-1)
                    self._cached_branch_id = branch_id
                    self._cached_branch_r = r
                if local_window > 0:
                    local_band_2d = torch.abs(idx_q.unsqueeze(1) - idx_k.unsqueeze(0)) <= local_window

            cfg_w_q = int(getattr(self.config, "surgical_darksnail_query_window", 48))
            w_q = min(cfg_w_q, max(1, seq_len // 8))
            tail_start = seq_len - w_q
            donor_end = tail_start
            donor_start = max(1 + local_window, donor_end - max(96, 8 * w_q))
            n_donor = max(0, donor_end - donor_start)
            causal_tail = causal_2d[tail_start:, :].unsqueeze(0).unsqueeze(0)
            sh_tokens = self._darksnail_shield_tokens

            out = torch.empty_like(q)
            head_chunk = 2 if L_kv > 2048 else 4
            allowed_keys_sum = 0.0

            for h0 in range(0, self.num_heads, head_chunk):
                h1 = min(self.num_heads, h0 + head_chunk)
                hc = h1 - h0

                if win_2d is not None:
                    m_chunk = win_2d.unsqueeze(0).unsqueeze(0)
                else:
                    if branch_id is not None:
                        curr_b = branch_id[:, h0:h1, -seq_len:]
                        past_b = branch_id[:, h0:h1, :L_kv]
                        m_chunk = curr_b.unsqueeze(-1) == past_b.unsqueeze(-2)
                        if local_band_2d is not None:
                            m_chunk |= local_band_2d.unsqueeze(0).unsqueeze(0)
                        m_chunk[..., :, 0] = True
                    else:
                        m_chunk = torch.ones(
                            (batch_size, hc, seq_len, L_kv), dtype=torch.bool, device=hidden_states.device
                        )

                    if darksnail_mode and mask_override is None and sh_tokens is not None:
                        _apply_disjoint_shield_and_prune_inplace(
                            m_chunk,
                            sh_tokens[:, h0:h1, :],
                            causal_tail=causal_tail,
                            donor_start=donor_start,
                            n_donor=n_donor,
                            tail_start=tail_start,
                            w_q=w_q,
                            seq_len=seq_len,
                            L_kv=L_kv,
                            local_window=local_window,
                            extra_ratio=0.0,
                        )
                    elif mask_override == "oracle":
                        W = int(getattr(self.config, "surgical_window_size", 256) or 256)
                        recent_w = min(128, W)
                        top_k = max(0, W - recent_w)
                        band = (idx_k.unsqueeze(0) > (idx_q.unsqueeze(1) - recent_w)).unsqueeze(0).unsqueeze(0)
                        m_chunk = band.expand(batch_size, hc, seq_len, L_kv).clone()
                        if top_k > 0:
                            oracle_scores = (
                                torch.matmul(q[:, h0:h1], k_exp[:, h0:h1].transpose(-2, -1)) * self.scale
                            ).to(torch.float32)
                            oracle_scores.masked_fill_(band, float("-inf"))
                            oracle_scores.masked_fill_(~causal_2d.unsqueeze(0).unsqueeze(0), float("-inf"))
                            _, topk_indices = oracle_scores.topk(min(top_k, L_kv), dim=-1)
                            m_chunk.scatter_(-1, topk_indices, True)
                            del oracle_scores
                        m_chunk[..., :, 0] = True

                    m_chunk &= causal_2d.unsqueeze(0).unsqueeze(0)
                    if collect_stats:
                        allowed_keys_sum += float(m_chunk.sum(-1).float().sum().item())

                s_chunk = torch.matmul(q[:, h0:h1], k_exp[:, h0:h1].transpose(-2, -1)) * self.scale
                if isinstance(attention_mask, torch.Tensor):
                    if attention_mask.dim() == 2:
                        pad_mask = (attention_mask[:, :L_kv] == 0).unsqueeze(1).unsqueeze(2)
                        s_chunk.masked_fill_(pad_mask, float("-inf"))
                    elif attention_mask.dim() >= 4:
                        h_sl = slice(h0, h1) if attention_mask.shape[1] > 1 else slice(0, 1)
                        mask_slice = attention_mask[:, h_sl, :seq_len, :L_kv]
                        if mask_slice.dtype == torch.bool:
                            s_chunk.masked_fill_(~mask_slice, float("-inf"))
                        else:
                            s_chunk.add_(mask_slice.to(s_chunk.dtype))
                s_chunk.masked_fill_(~m_chunk, float("-inf"))
                w_chunk = F.softmax(s_chunk, dim=-1, dtype=torch.float32).nan_to_num_(0.0).to(v_exp.dtype)
                out[:, h0:h1] = torch.matmul(w_chunk, v_exp[:, h0:h1])
                del m_chunk, s_chunk, w_chunk

            if win_2d is None and collect_stats:
                self.last_mean_allowed_keys = allowed_keys_sum / float(batch_size * self.num_heads * seq_len)

            out = out.transpose(1, 2).contiguous().view(batch_size, seq_len, -1)
            proj_out = self.o_proj(out)
            if delta_h_bridge is not None:
                proj_out = proj_out + delta_h_bridge
            return proj_out, None

        # Short-sequence / `output_attentions=True` path (`seq_len <= 64 and L_kv <= 128`)
        levels = assignments.shape[-2] if assignments is not None else 5
        RB_eff = max(1, int(getattr(self.config, "surgical_route_block", 128)))
        r = self._resolve_effective_depth(surgical_req_depth, levels=levels, num_blocks=-(-L_kv // RB_eff))
        if assignments is not None:
            indices = assignments.argmax(dim=-1)[..., :r]
            powers = self.p ** torch.arange(r, device=indices.device)
            branch_id = (indices * powers).sum(dim=-1)
            self._cached_branch_id = branch_id
            self._cached_branch_r = r
            if seq_len == 1 and L_kv > 1:
                curr_branch = branch_id[:, :, -1:].unsqueeze(-1)     # (B, H, 1, 1)
                past_branches = branch_id[:, :, :L_kv].unsqueeze(-2)  # (B, H, 1, L_kv)
                um_mask_bool = curr_branch == past_branches
                if local_window > 0:
                    um_mask_bool[..., :, max(0, L_kv - local_window) :] = True
            else:
                curr_b = branch_id[:, :, -seq_len:]
                past_b = branch_id[:, :, :L_kv]
                um_mask_bool = curr_b.unsqueeze(-1) == past_b.unsqueeze(-2)
                if local_window > 0:
                    idx_q = torch.arange(L_kv - seq_len, L_kv, device=hidden_states.device)
                    idx_k = torch.arange(L_kv, device=hidden_states.device)
                    band = torch.abs(idx_q.unsqueeze(1) - idx_k.unsqueeze(0)) <= local_window
                    um_mask_bool |= band.unsqueeze(0).unsqueeze(0)
            um_mask_bool[..., :, 0] = True
        else:
            um_mask_bool = torch.ones(
                (batch_size, self.num_heads, seq_len, L_kv), dtype=torch.bool, device=hidden_states.device
            )

        if darksnail_mode and mask_override is None:
            sh_tokens = self._darksnail_shield_tokens
            if seq_len == 1 and L_kv > 1:
                if sh_tokens is not None:
                    sh_idx = sh_tokens.unsqueeze(2).clamp(0, L_kv - 1)
                    um_mask_bool.scatter_(-1, sh_idx, True)
                decode_k = min(int(getattr(self.config, "surgical_darksnail_decode_k", 64)), L_kv)
                if decode_k > 0:
                    dec_scores = (torch.matmul(q, k_exp.transpose(-2, -1)) * self.scale).to(torch.float32)
                    live_pool = F.max_pool1d(
                        dec_scores.squeeze(2).reshape(batch_size * self.num_heads, 1, L_kv),
                        kernel_size=9,
                        stride=1,
                        padding=4,
                    ).reshape(batch_size, self.num_heads, 1, L_kv)
                    _, live_top = live_pool.topk(decode_k, dim=-1)
                    um_mask_bool.scatter_(-1, live_top, True)
            elif seq_len > 1 and sh_tokens is not None:
                cfg_w_q = int(getattr(self.config, "surgical_darksnail_query_window", 48))
                w_q = min(cfg_w_q, max(1, seq_len // 8))
                tail_start = seq_len - w_q
                idx_q_tail = torch.arange(L_kv - w_q, L_kv, device=hidden_states.device)
                idx_k_all = torch.arange(L_kv, device=hidden_states.device)
                causal_tail = (idx_k_all.unsqueeze(0) <= idx_q_tail.unsqueeze(1)).unsqueeze(0).unsqueeze(0)
                donor_end = tail_start
                donor_start = max(1 + local_window, donor_end - max(96, 8 * w_q))
                n_donor = max(0, donor_end - donor_start)
                _apply_disjoint_shield_and_prune_inplace(
                    um_mask_bool,
                    sh_tokens,
                    causal_tail=causal_tail,
                    donor_start=donor_start,
                    n_donor=n_donor,
                    tail_start=tail_start,
                    w_q=w_q,
                    seq_len=seq_len,
                    L_kv=L_kv,
                    local_window=local_window,
                    extra_ratio=0.0,
                )

        if mask_override == "window":
            W = int(getattr(self.config, "surgical_window_size", 256) or 256)
            idx_q = torch.arange(L_kv - seq_len, L_kv, device=hidden_states.device)
            idx_k = torch.arange(L_kv, device=hidden_states.device)
            band = idx_k.unsqueeze(0) > (idx_q.unsqueeze(1) - W)
            um_mask_bool = band.unsqueeze(0).unsqueeze(0).expand(*um_mask_bool.shape).clone()
            um_mask_bool[..., :, 0] = True
        elif mask_override == "oracle":
            W = int(getattr(self.config, "surgical_window_size", 256) or 256)
            recent_w = min(128, W)
            top_k = max(0, W - recent_w)
            idx_q = torch.arange(L_kv - seq_len, L_kv, device=hidden_states.device)
            idx_k = torch.arange(L_kv, device=hidden_states.device)
            band = (idx_k.unsqueeze(0) > (idx_q.unsqueeze(1) - recent_w)).unsqueeze(0).unsqueeze(0)
            um_mask_bool = band.expand(*um_mask_bool.shape).clone()
            if top_k > 0:
                oracle_scores = (torch.matmul(q, k_exp.transpose(-2, -1)) * self.scale).to(torch.float32)
                oracle_scores.masked_fill_(band, float("-inf"))
                if seq_len > 1:
                    causal = (idx_k.unsqueeze(0) <= idx_q.unsqueeze(1)).unsqueeze(0).unsqueeze(0)
                    oracle_scores.masked_fill_(~causal, float("-inf"))
                _, topk_indices = oracle_scores.topk(min(top_k, L_kv), dim=-1)
                um_mask_bool.scatter_(-1, topk_indices, True)
                del oracle_scores
            um_mask_bool[..., :, 0] = True

        if seq_len > 1:
            idx_q = torch.arange(L_kv - seq_len, L_kv, device=hidden_states.device)
            idx_k = torch.arange(L_kv, device=hidden_states.device)
            causal_2d = idx_k.unsqueeze(0) <= idx_q.unsqueeze(1)
            um_mask_bool &= causal_2d.unsqueeze(0).unsqueeze(0)
            if getattr(self.config, "surgical_collect_stats", False):
                self.last_mean_allowed_keys = float(um_mask_bool.sum(-1).float().mean().item())
                self.last_mean_causal_keys = float(causal_2d.sum(-1).float().mean().item())

        scores = torch.matmul(q.to(torch.float32), k_exp.to(torch.float32).transpose(-2, -1)) * self.scale
        if isinstance(attention_mask, torch.Tensor):
            if attention_mask.dim() == 2:
                pad_mask = (attention_mask[:, :L_kv] == 0).unsqueeze(1).unsqueeze(2)
                scores.masked_fill_(pad_mask, float("-inf"))
            elif attention_mask.dim() >= 4:
                mask_slice = attention_mask[..., :seq_len, :L_kv]
                if mask_slice.dtype == torch.bool:
                    scores.masked_fill_(~mask_slice, float("-inf"))
                else:
                    scores.add_(mask_slice)
        scores.masked_fill_(~um_mask_bool, float("-inf"))
        is_all_neg_inf = (scores == float("-inf")).all(dim=-1, keepdim=True)
        scores.masked_fill_(is_all_neg_inf, 0.0)

        attn_weights = F.softmax(scores, dim=-1, dtype=torch.float32).nan_to_num_(0.0).to(v_exp.dtype)
        out = torch.matmul(attn_weights, v_exp)
        out = out.transpose(1, 2).contiguous().view(batch_size, seq_len, -1)
        proj_out = self.o_proj(out)
        if delta_h_bridge is not None:
            proj_out = proj_out + delta_h_bridge
        return proj_out, attn_weights


# ============================================================================
# 6. Model Patching, Layer-29 Beltrami Hook, KL Warmup & Sidecar I/O
# ============================================================================


def discover_gemma4_decoder_layers(model: nn.Module) -> nn.ModuleList:
    """
    Discovers the 60-layer decoder `ModuleList` across `Gemma4ForConditionalGeneration`,
    `Gemma4ForCausalLM`, `Gemma4TextModel`, or standalone PyTorch `Gemma4TextModel`.
    """
    if hasattr(model, "model"):
        m = model.model
        if hasattr(m, "language_model"):
            lm = m.language_model
            if hasattr(lm, "layers"):
                return lm.layers
            if hasattr(lm, "model") and hasattr(lm.model, "layers"):
                return lm.model.layers
        if hasattr(m, "layers"):
            return m.layers
    if hasattr(model, "language_model"):
        lm = model.language_model
        if hasattr(lm, "model") and hasattr(lm.model, "layers"):
            return lm.model.layers
        if hasattr(lm, "layers"):
            return lm.layers
    if hasattr(model, "layers"):
        return model.layers
    raise AttributeError(f"Could not locate decoder `.layers` on model of type {type(model).__name__}")


def is_gemma4_global_layer(layer: nn.Module, layer_idx: int, total_layers: int = 60) -> bool:
    attn = getattr(layer, "self_attn", None)
    if attn is not None:
        if hasattr(attn, "is_sliding"):
            return not bool(getattr(attn, "is_sliding"))
        l_type = getattr(attn, "layer_type", getattr(layer, "attention_type", None))
        if l_type is not None:
            return l_type == "full_attention" or l_type == "full"
    return Gemma4_31B_Spec.is_global_layer(layer_idx, num_layers=total_layers)


def patch_gemma4_model(
    model: nn.Module,
    tree_depth: int = 5,
    arity: int = 2,
    prime_arities: Sequence[int] = (2, 2),
    swin_shift: bool = True,
    route_stride: int = 1,
    d_shell: int = 8,
    init_mode: str = "haar_dct",
    enable_global_hook: bool = False,
    prope_nope_routing: bool = True,
    prope_layout: Literal["contiguous_prefix", "hf_split_half"] = "hf_split_half",
    only_global_layers: bool = True,
    kv_grouped_routing: bool = False,
    dlsa_min_blocks_per_leaf: int = 0,
    detach_shells: bool = True,
    **kwargs: Any,
) -> nn.Module:
    text_config = getattr(model.config, "text_config", model.config)
    configs = [model.config] if text_config is model.config else [model.config, text_config]

    for cfg in configs:
        setattr(cfg, "surgical_p", max(prime_arities) if prime_arities else arity)
        setattr(cfg, "surgical_tree_depth", tree_depth)
        setattr(cfg, "surgical_init_mode", init_mode)
        setattr(cfg, "surgical_qk_mode", True)
        setattr(cfg, "surgical_prime_arities", list(prime_arities) if prime_arities else None)
        setattr(cfg, "surgical_swin_shift", swin_shift)
        setattr(cfg, "surgical_route_stride", route_stride)
        setattr(cfg, "surgical_triad_mode", True)
        setattr(cfg, "surgical_d_shell", d_shell)
        setattr(cfg, "surgical_enable_global_hook", enable_global_hook)
        setattr(cfg, "surgical_kv_grouped_routing", bool(kv_grouped_routing))
        setattr(cfg, "surgical_dlsa_min_blocks_per_leaf", int(dlsa_min_blocks_per_leaf))
        setattr(cfg, "surgical_detach_shells", bool(detach_shells))
        for k_extra, v_extra in kwargs.items():
            setattr(cfg, f"surgical_{k_extra}", v_extra)

    model._surgical_route_cache = {}
    layers = discover_gemma4_decoder_layers(model)
    total_layers = len(layers)
    patched_count = 0

    for i, layer in enumerate(layers):
        if not hasattr(layer, "self_attn"):
            continue
        if only_global_layers and not is_gemma4_global_layer(layer, i, total_layers=total_layers):
            continue

        old_attn = layer.self_attn
        head_dim = int(getattr(old_attn, "head_dim", getattr(text_config, "global_head_dim", 512)))

        # Audit Fix #5: Read `in_features` / `out_features` before `.weight.shape` so 4-bit
        # `bitsandbytes` (`Params4bit` where `.weight.shape[1] == 1`) never miscomputes head counts!
        o_in = getattr(old_attn.o_proj, "in_features", None)
        if o_in is None:
            o_in = old_attn.o_proj.weight.shape[1]
        num_heads = int(
            getattr(
                old_attn,
                "num_heads",
                getattr(old_attn, "num_q_heads", getattr(text_config, "num_attention_heads", o_in // max(1, head_dim))),
            )
        )

        if hasattr(old_attn, "k_proj") and old_attn.k_proj is not None:
            k_out = getattr(old_attn.k_proj, "out_features", None)
            if k_out is None:
                k_out = old_attn.k_proj.weight.shape[0]
            num_kv_heads = int(k_out // max(1, head_dim))
        else:
            num_kv_heads = int(
                getattr(
                    old_attn,
                    "num_key_value_heads",
                    getattr(old_attn, "num_kv_heads", getattr(text_config, "num_global_key_value_heads", 4)),
                )
            )

        new_attn = SurgicalGemma4Attention(
            text_config,
            layer_idx=i,
            head_dim_override=head_dim,
            num_heads_override=num_heads,
            num_kv_heads_override=num_kv_heads,
            enable_global_hook=enable_global_hook,
            prope_nope_routing=prope_nope_routing,
            prope_layout=prope_layout,
            skip_proj_init=True,
        )
        new_attn.root_config = model.config
        new_attn.patched_layer_idx = patched_count
        new_attn._route_cache_ref = model._surgical_route_cache
        new_attn.is_kv_shared_layer = bool(getattr(old_attn, "is_kv_shared_layer", False))
        new_attn.kv_shared_layer_index = getattr(old_attn, "kv_shared_layer_index", None)
        new_attn.store_full_length_kv = bool(getattr(old_attn, "store_full_length_kv", False))
        new_attn.k_eq_v = getattr(old_attn, "v_proj", None) is None

        # Zero-copy submodule transfer (compatible with bfloat16, float16, and 4-bit bitsandbytes)
        new_attn.q_proj = old_attn.q_proj
        new_attn.k_proj = getattr(old_attn, "k_proj", None)
        new_attn.v_proj = getattr(old_attn, "v_proj", None)
        new_attn.o_proj = old_attn.o_proj
        new_attn.q_norm = getattr(old_attn, "q_norm", None)
        new_attn.k_norm = getattr(old_attn, "k_norm", None)
        new_attn.v_norm = getattr(old_attn, "v_norm", None)

        dev = old_attn.q_proj.weight.device
        new_attn.router.to(device=dev).float()
        new_attn.density_lambda = new_attn.density_lambda.to(device=dev)
        if new_attn.global_hook is not None:
            new_attn.global_hook.to(device=dev).float()

        layer.self_attn = new_attn
        patched_count += 1

    return model


def attach_gemma4_beltrami_hook(
    model: nn.Module,
    layer_idx: int = 29,
    bridge_to_callosal_4096: bool = True,
    enable_peekkv_gating: bool = False,
    peekkv_low_thresh: float = 0.35,
    peekkv_high_thresh: float = 0.65,
) -> Gemma4BeltramiCallosalShell:
    layers = discover_gemma4_decoder_layers(model)
    total_layers = len(layers)
    global_indices = [
        i for i in range(total_layers) if is_gemma4_global_layer(layers[i], i, total_layers=total_layers)
    ]
    target_idx = Gemma4_31B_Spec.snap_to_nearest_global_layer(layer_idx, global_indices=global_indices)
    text_cfg = getattr(model.config, "text_config", model.config)
    d_model = int(getattr(text_cfg, "hidden_size", 5376))

    if hasattr(model, "_darksnail_gemma4_hook_handle") and model._darksnail_gemma4_hook_handle is not None:
        model._darksnail_gemma4_hook_handle.remove()

    dev = next(model.parameters()).device
    shell = Gemma4BeltramiCallosalShell(
        d_model=d_model,
        callosal_cond_dim=4096,
        target_tokens=32,
        outlier_budget=16,
        condensed_budget=16,
        d_shell=16,
        shield_radius=2,
        hook_layer=target_idx,
        bridge_to_callosal_cond=bridge_to_callosal_4096,
    ).to(dev)
    shell.eval()

    model._darksnail_beltrami_shell = shell
    model._darksnail_layer29_telemetry = {
        "zeno_flux": 0.0,
        "contraction_ratio": 0.0,
        "lca_variance": 0.0,
        "peek_entropy": 0.0,
        "peekkv_depth_delta": 0,
        "hook_layer": target_idx,
    }
    model._darksnail_layer16_telemetry = model._darksnail_layer29_telemetry
    model._darksnail_last_prompt_hidden = None

    def _hook(module: nn.Module, inputs: Any, output: Any) -> None:
        h = output[0] if isinstance(output, tuple) else output
        if isinstance(h, torch.Tensor) and h.dim() == 3 and h.shape[1] > 1:
            with torch.no_grad():
                # Cache last prompt token hidden state h_{-1}^{(29)} for Wagner linear answerability probe
                model._darksnail_last_prompt_hidden = h[:, -1, :].detach().float()

                h_win = h[:, -min(256, h.shape[1]) :, :].detach()
                super_tokens, telemetry = shell(h_win, return_diagnostics=True)
                z_val = telemetry.get("zeno_flux", 0.0)
                l_val = telemetry.get("lca_variance", 0.0)
                rho = float(z_val.mean().item() if isinstance(z_val, torch.Tensor) else z_val)

                # PeekKV (arXiv:2610.23939) first-content-token attention entropy proxy in [0, 1]
                h_unit = F.normalize(h_win.float(), p=2, dim=-1, eps=1e-6)
                q_first = h_unit[:, :1, :]
                sim_first = torch.matmul(q_first, h_unit.transpose(-2, -1)).squeeze(1) * 4.0
                probs_first = F.softmax(sim_first, dim=-1).clamp(min=1e-8)
                ent = -(probs_first * probs_first.log()).sum(dim=-1)
                max_ent = max(math.log(max(2, h_win.shape[1])), 1e-6)
                peek_ent = float((ent / max_ent).mean().clamp(0.0, 1.0).item())

                gating_active = bool(
                    enable_peekkv_gating or getattr(model.config, "surgical_enable_peekkv_gating", False)
                )
                depth_delta = 0
                bridge_delta = 0
                if gating_active:
                    signal = 0.65 * rho + 0.35 * peek_ent
                    if signal > float(peekkv_high_thresh):
                        depth_delta = -1
                        bridge_delta = 2
                    elif signal < float(peekkv_low_thresh):
                        depth_delta = 1
                        bridge_delta = 0
                    for li in range(target_idx + 1, len(layers)):
                        attn_l = getattr(layers[li], "self_attn", None)
                        if isinstance(attn_l, SurgicalGemma4Attention):
                            attn_l._dynamic_req_depth_delta = depth_delta
                            attn_l._dynamic_bridge_blocks_delta = bridge_delta

                info = {
                    "zeno_flux": rho,
                    "contraction_ratio": rho,
                    "zeno_flux_raw": float(telemetry.get("zeno_flux_raw", rho)),
                    "lca_variance": float(l_val.mean().item() if isinstance(l_val, torch.Tensor) else l_val),
                    "peek_entropy": peek_ent,
                    "peekkv_depth_delta": depth_delta,
                    "hook_layer": target_idx,
                    "callosal_shell_shape": tuple(super_tokens.shape),
                }
                model._darksnail_layer29_telemetry = info
                model._darksnail_layer16_telemetry = info

    model._darksnail_gemma4_hook_handle = layers[target_idx].register_forward_hook(_hook)
    return shell


def save_gemma4_router_sidecar(model: nn.Module, path: Union[str, Path]) -> Dict[str, Any]:
    """Saves the 10 Global `SurgicalGemma4Attention` routers to a `.safetensors` sidecar."""
    path_str = str(path)
    os.makedirs(os.path.dirname(os.path.abspath(path_str)), exist_ok=True)
    layers = discover_gemma4_decoder_layers(model)
    tensors: Dict[str, torch.Tensor] = {}
    patched_indices: List[int] = []

    for i, layer in enumerate(layers):
        attn = getattr(layer, "self_attn", None)
        if attn is None or not hasattr(attn, "router"):
            continue
        patched_indices.append(i)
        for k, v in attn.router.state_dict().items():
            tensors[f"layers.{i}.self_attn.router.{k}"] = v.detach().contiguous().cpu()
        if hasattr(attn, "density_lambda") and isinstance(attn.density_lambda, torch.Tensor):
            tensors[f"layers.{i}.self_attn.density_lambda"] = attn.density_lambda.detach().contiguous().cpu()

    meta = {
        "format": "sparse-ai-router-sidecar-v4-gemma4",
        "model_type": "gemma4_text",
        "patched_layers": json.dumps(patched_indices),
    }
    try:
        from safetensors.torch import save_file

        save_file(tensors, path_str, metadata=meta)
    except Exception:
        torch.save({"tensors": tensors, "metadata": meta}, path_str)
    return meta


def load_gemma4_router_sidecar(model: nn.Module, path: Union[str, Path], strict: bool = False) -> int:
    """Loads pre-warmed router weights into the 10 Global `SurgicalGemma4Attention` layers."""
    path_str = str(path)
    try:
        from safetensors.torch import load_file

        tensors = load_file(path_str, device="cpu")
    except Exception:
        ckpt = torch.load(path_str, map_location="cpu", weights_only=False)
        tensors = ckpt.get("tensors", ckpt)

    layers = discover_gemma4_decoder_layers(model)
    loaded = 0
    for i, layer in enumerate(layers):
        attn = getattr(layer, "self_attn", None)
        if attn is None or not hasattr(attn, "router"):
            continue
        prefix = f"layers.{i}.self_attn.router."
        sd = {k[len(prefix) :]: v for k, v in tensors.items() if k.startswith(prefix)}
        if sd:
            try:
                attn.router.load_state_dict(sd, strict=strict)
                loaded += 1
            except Exception:
                pass
    return loaded


def warmup_gemma4_routers_kl(
    model: nn.Module,
    tokenizer: Any = None,
    calibration_texts: Optional[Sequence[str]] = None,
    *,
    calibration_input_ids: Optional[Sequence[torch.Tensor]] = None,
    steps: Optional[int] = None,
    num_steps: int = 40,
    lr: float = 2e-3,
    target_density: float = 0.25,
    max_seq_len: int = 6000,
    save_sidecar_path: Optional[Union[str, Path]] = None,
    bridge_aware: bool = True,
    bridge_aware_mode: str = "residual",
    supervise_depths: Sequence[int] = (2, 3, 4, 5),
    lambda_lr: float = 0.05,
    optimizer_type: str = "stiefel_adamw",
    detach_shells: bool = False,
    use_sas_loss: bool = True,
    sas_weight: float = 0.5,
    enable_headwise_budget_allocation: bool = True,
    head_budget_min: float = 0.10,
) -> Dict[str, Any]:
    """
    Self-supervised Multi-Depth Block-KL + SAS + Dual Lagrangian + Stiefel-AdamW warmup
    for the 10 Global `DynamicTopologyRouter` modules on `google/gemma-4-31B`
    (`O(NB^2 * D)` block distillation, zero backbone gradients).

    Dec-2026 Calibration Upgrades:
    - Supervises full target tree depths `r in supervise_depths` (default `(2, 3, 4, 5)`,
      not capped at `eff_req_depth = 2`) with optional end-to-end shell gradient flow
      (`detach_shells=False`).
    - Supports `max_seq_len >= 6000` (`NB >= 32` at `RB = 128`).
    - Activates Dual Lagrangian multiplier adaptation (`lambda_lr > 0`, default `0.05`).
    - Uses self-contained Riemannian `StiefelAdamW` (Cayley retraction on `shell_inject`,
      arXiv:2609.21039 / 2608.06218) + `SAS` differentiable inner `log softmax` ranking loss
      (arXiv:2609.13141) + coupled Simplex-Box per-head budget projection (`project_simplex_box`,
      arXiv:2609.02029).
    """
    total_steps = int(steps if steps is not None else num_steps)
    layers = discover_gemma4_decoder_layers(model)
    global_attns: List[SurgicalGemma4Attention] = [
        layer.self_attn for layer in layers if isinstance(getattr(layer, "self_attn", None), SurgicalGemma4Attention)
    ]
    if not global_attns:
        raise RuntimeError("No SurgicalGemma4Attention layers found on model.")

    tcfg = getattr(model.config, "text_config", model.config)
    configs = [model.config] if tcfg is model.config else [model.config, tcfg]
    prev_cfg_state = [
        (
            cfg,
            getattr(cfg, "surgical_req_depth", None),
            getattr(cfg, "surgical_route_stride", 1),
            getattr(cfg, "surgical_target_density", 0.25),
            getattr(cfg, "surgical_attention_backend", "eager"),
            getattr(cfg, "surgical_darksnail_bridge_aware", True),
            getattr(cfg, "surgical_darksnail_mode", False),
            getattr(cfg, "surgical_lambda_lr", 0.0),
            getattr(cfg, "surgical_use_sas_loss", False),
        )
        for cfg in configs
    ]
    for cfg in configs:
        cfg.surgical_req_depth = 0
        cfg.surgical_route_stride = 1
        cfg.surgical_target_density = float(target_density)
        cfg.surgical_attention_backend = "eager"
        cfg.surgical_darksnail_bridge_aware = bool(bridge_aware)
        cfg.surgical_darksnail_mode = bool(bridge_aware)
        cfg.surgical_lambda_lr = float(lambda_lr)
        cfg.surgical_use_sas_loss = bool(use_sas_loss)

    prev_detach_states: List[bool] = []
    for attn in global_attns:
        attn.target_density = float(target_density)
        attn.config.surgical_target_density = float(target_density)
        attn.config.surgical_lambda_lr = float(lambda_lr)
        prev_detach_states.append(bool(getattr(attn.router, "detach_shells", True)))
        if hasattr(attn.router, "detach_shells"):
            attn.router.detach_shells = bool(detach_shells)

    dev = next(model.parameters()).device

    # Build list of calibration input_ids tensors
    cal_batches: List[torch.Tensor] = []
    if calibration_input_ids is not None and len(calibration_input_ids) > 0:
        for item in calibration_input_ids:
            t_ids = item if isinstance(item, torch.Tensor) else torch.tensor(item, dtype=torch.long)
            if t_ids.dim() == 1:
                t_ids = t_ids.unsqueeze(0)
            cal_batches.append(t_ids[:, :max_seq_len].to(dev))
    else:
        if not calibration_texts:
            from darksnail.longbench import HAYSTACK_BASE

            calibration_texts = [HAYSTACK_BASE * 24]
        if tokenizer is None:
            raise ValueError("Either `calibration_input_ids` or `tokenizer` must be provided to warmup_gemma4_routers_kl.")
        for txt in calibration_texts:
            enc = tokenizer(txt, return_tensors="pt", truncation=True, max_length=max_seq_len)
            t_ids = enc["input_ids"] if isinstance(enc, dict) or hasattr(enc, "__getitem__") else enc
            cal_batches.append(t_ids.to(dev))

    # Cache exact dense teacher (q_blk, k_blk) per Global layer across calibration sequences
    cached_teacher_qk: List[List[Tuple[torch.Tensor, torch.Tensor]]] = []
    for attn in global_attns:
        attn.router.train()
    with torch.no_grad():
        for ids in cal_batches:
            if hasattr(model, "_surgical_route_cache") and isinstance(model._surgical_route_cache, dict):
                model._surgical_route_cache.clear()
            try:
                model(input_ids=ids, use_cache=False)
            except TypeError:
                model(ids)
            sample_qk: List[Tuple[torch.Tensor, torch.Tensor]] = []
            for attn in global_attns:
                if attn._cached_q_blk is not None and attn._cached_k_blk is not None:
                    sample_qk.append((attn._cached_q_blk.detach().clone(), attn._cached_k_blk.detach().clone()))
            if len(sample_qk) == len(global_attns):
                cached_teacher_qk.append(sample_qk)

    # Coupled Simplex-Box per-head budget allocation (HeadWiseKV arXiv:2609.02029)
    head_budget_map: Dict[int, List[float]] = {}
    if enable_headwise_budget_allocation and cached_teacher_qk:
        sens_list: List[torch.Tensor] = []
        counts_per_layer: List[int] = []
        with torch.no_grad():
            for l_i, attn in enumerate(global_attns):
                ent_acc = torch.zeros(attn.num_heads, dtype=torch.float32, device=dev)
                for sample_qk in cached_teacher_qk:
                    q_b, k_b = sample_qk[l_i]
                    NB_c = q_b.shape[2]
                    sc = torch.matmul(q_b.float(), k_b.float().transpose(-2, -1)) * attn.scale
                    idx_b = torch.arange(NB_c, device=q_b.device)
                    causal_c = (idx_b.unsqueeze(1) >= idx_b.unsqueeze(0)).unsqueeze(0).unsqueeze(0)
                    pr = F.softmax(sc.masked_fill(~causal_c, float("-inf")), dim=-1).nan_to_num(0.0).clamp(min=1e-8)
                    ent_h = -(pr * pr.log()).sum(dim=-1).mean(dim=(0, 2))  # (H,)
                    ent_acc += ent_h
                ent_mean = ent_acc / max(1, len(cached_teacher_qk))
                # Normalize entropy sensitivity around target_density
                ent_norm = (ent_mean - ent_mean.mean()) / (ent_mean.std(correction=0) + 1e-6)
                sens_list.append(torch.full_like(ent_mean, float(target_density)) + 0.08 * ent_norm)
                counts_per_layer.append(attn.num_heads)
        all_raw = torch.cat(sens_list, dim=0)
        total_h = int(all_raw.numel())
        lo_b = min(float(head_budget_min), float(target_density))
        projected_all = project_simplex_box(
            all_raw, lower=lo_b, upper=1.0, target_sum=float(total_h) * float(target_density)
        )
        offset = 0
        for attn, n_h in zip(global_attns, counts_per_layer):
            h_vec = projected_all[offset : offset + n_h].detach().clone()
            attn.head_target_densities = h_vec
            head_budget_map[attn.layer_idx] = [round(float(x), 4) for x in h_vec.cpu().tolist()]
            offset += n_h

    stiefel_params: List[nn.Parameter] = []
    euc_params: List[nn.Parameter] = []
    for attn in global_attns:
        attn.router.train()
        for name, p in attn.router.named_parameters():
            p.requires_grad_(True)
            if name == "shell_inject" and p.dim() >= 2:
                stiefel_params.append(p)
            else:
                euc_params.append(p)

    if optimizer_type == "stiefel_adamw":
        param_groups: List[Dict[str, Any]] = []
        if stiefel_params:
            param_groups.append({"params": stiefel_params, "stiefel": True, "weight_decay": 0.0})
        if euc_params:
            param_groups.append({"params": euc_params, "stiefel": False, "weight_decay": 0.01})
        optimizer: torch.optim.Optimizer = StiefelAdamW(param_groups, lr=lr)
    else:
        optimizer = torch.optim.AdamW(stiefel_params + euc_params, lr=lr, weight_decay=0.01)

    active_depths = [int(d) for d in supervise_depths if int(d) > 0]
    if not active_depths:
        active_depths = [2, 3, 4, 5]

    def _run_router_and_loss(attn: SurgicalGemma4Attention, q_b: torch.Tensor, k_b: torch.Tensor, tau_val: float) -> torch.Tensor:
        if attn.kv_grouped_routing and attn.router.num_heads == attn.num_key_value_heads and q_b.shape[1] > attn.num_key_value_heads:
            g_rep = max(1, q_b.shape[1] // max(1, attn.num_key_value_heads))
            q_r = q_b.view(q_b.shape[0], attn.num_key_value_heads, g_rep, q_b.shape[2], q_b.shape[3]).mean(dim=2)
            k_r = k_b[:, ::g_rep, :, :]
            qk_desc = torch.cat([q_r, k_r], dim=-1)
            blk_assign_raw, lb_loss = attn.router(qk_desc, tau_override=tau_val, detach_shells=detach_shells)
            blk_assign = blk_assign_raw.repeat_interleave(g_rep, dim=1)
        else:
            qk_desc = torch.cat([q_b, k_b], dim=-1)
            blk_assign, lb_loss = attn.router(qk_desc, tau_override=tau_val, detach_shells=detach_shells)

        max_lvl = blk_assign.shape[-2]
        valid_depths = sorted({min(max_lvl, d) for d in active_depths})
        depth_loss_acc = torch.zeros((), dtype=torch.float32, device=q_b.device)
        for r_d in valid_depths:
            depth_loss_acc = depth_loss_acc + attn._compute_block_kl_lagrangian_loss(
                q_b,
                k_b,
                blk_assign,
                block_assignments=blk_assign,
                bridge_aware=bridge_aware,
                bridge_aware_mode=bridge_aware_mode,
                req_depth_override=r_d,
                use_sas_loss=use_sas_loss,
                sas_weight=sas_weight,
            )
        return (depth_loss_acc / float(len(valid_depths))) + 0.01 * lb_loss

    losses: List[float] = []
    for step in range(total_steps):
        optimizer.zero_grad()
        tau = max(0.35, 1.5 - 1.15 * (step / max(1, total_steps - 1)))
        step_loss = torch.zeros((), dtype=torch.float32, device=dev)

        if cached_teacher_qk:
            sample_qk = cached_teacher_qk[step % len(cached_teacher_qk)]
            for attn, (q_b, k_b) in zip(global_attns, sample_qk):
                step_loss = step_loss + _run_router_and_loss(attn, q_b, k_b, tau)
        else:
            ids = cal_batches[step % len(cal_batches)]
            with torch.no_grad():
                try:
                    model(input_ids=ids, use_cache=False)
                except TypeError:
                    model(ids)
            for attn in global_attns:
                if attn._cached_q_blk is not None and attn._cached_k_blk is not None:
                    q_b = attn._cached_q_blk.detach()
                    k_b = attn._cached_k_blk.detach()
                    step_loss = step_loss + _run_router_and_loss(attn, q_b, k_b, tau)

        if step_loss.requires_grad:
            step_loss.backward()
            optimizer.step()
            losses.append(float(step_loss.detach().item()))

    densities = [float(attn.last_block_density) for attn in global_attns if attn.last_block_density is not None]
    mean_density = sum(densities) / len(densities) if densities else float(target_density)
    lambdas = [float(attn.density_lambda.item()) for attn in global_attns]
    mean_lambda = sum(lambdas) / len(lambdas) if lambdas else 5.0

    for attn, prev_det in zip(global_attns, prev_detach_states):
        if hasattr(attn.router, "detach_shells"):
            attn.router.detach_shells = prev_det
        attn.router.eval()
        for p in attn.router.parameters():
            p.requires_grad_(False)

    for (
        cfg,
        prev_depth,
        prev_stride,
        prev_td,
        prev_backend,
        prev_bridge_aware,
        prev_ds_mode,
        prev_lam_lr,
        prev_sas,
    ) in prev_cfg_state:
        cfg.surgical_req_depth = prev_depth
        cfg.surgical_route_stride = prev_stride
        cfg.surgical_target_density = prev_td
        cfg.surgical_attention_backend = prev_backend
        cfg.surgical_darksnail_bridge_aware = prev_bridge_aware
        cfg.surgical_darksnail_mode = prev_ds_mode
        cfg.surgical_lambda_lr = prev_lam_lr
        cfg.surgical_use_sas_loss = prev_sas

    if save_sidecar_path is not None:
        save_gemma4_router_sidecar(model, save_sidecar_path)

    return {
        "steps": total_steps,
        "num_steps": total_steps,
        "initial_loss": losses[0] if losses else 0.0,
        "final_loss": losses[-1] if losses else 0.0,
        "final_mean_block_density": mean_density,
        "final_mean_density_lambda": mean_lambda,
        "bridge_aware": bridge_aware,
        "bridge_aware_mode": bridge_aware_mode,
        "supervise_depths": active_depths,
        "optimizer_type": optimizer_type,
        "lambda_lr": float(lambda_lr),
        "use_sas_loss": bool(use_sas_loss),
        "detach_shells": bool(detach_shells),
        "head_target_densities": head_budget_map,
    }


def prepare_darksnail_gemma4_model(
    model: nn.Module,
    sidecar_path: Optional[Union[str, Path]] = None,
    attention_backend: str = "eager",
    enable_global_hook: bool = False,
    attach_callosal_shell_hook: bool = True,
    hook_layer: int = 29,
    router_init_mode: Optional[str] = None,
    prime_arities: Sequence[int] = (2, 2),
    route_stride: int = 1,
    kv_grouped_routing: bool = True,
    dlsa_min_blocks_per_leaf: int = 1,
    enable_peekkv_gating: bool = False,
    **kwargs: Any,
) -> nn.Module:
    """
    Drop-in Gemma 4 31B equivalent of `prepare_darksnail_llama_model`:
      1. Surgically patches only the 10 Global Full-Attention layers (`[5, 11, 17, 23, 29, 35, 41, 47, 53, 59]`)
         with binary `prime_arities=(2, 2)` and live `route_stride=1` (`swin_shift=True`),
         using `init_mode="haar_dct"` (or `"collapse"` if a trained Gemma 4 sidecar exists).
      2. Loads optional router `.safetensors` sidecar if present.
      3. Attaches the Global Layer-29 `Gemma4BeltramiCallosalShell` (`5376 -> 4096`) hook
         with scale-normalized `zeno_flux` and optional `PeekKV` late-layer depth gating.
    """
    has_sidecar = sidecar_path is not None and Path(sidecar_path).exists()
    if router_init_mode is not None:
        init_mode = "collapse" if has_sidecar else str(router_init_mode)
    else:
        init_mode = "collapse" if has_sidecar else "haar_dct"

    layers = discover_gemma4_decoder_layers(model)
    already_patched = any(isinstance(getattr(l, "self_attn", None), SurgicalGemma4Attention) for l in layers)
    if not already_patched:
        model = patch_gemma4_model(
            model,
            tree_depth=5,
            arity=2,
            prime_arities=prime_arities,
            swin_shift=True,
            route_stride=route_stride,
            d_shell=8,
            init_mode=init_mode,
            enable_global_hook=enable_global_hook,
            prope_nope_routing=True,
            only_global_layers=True,
            kv_grouped_routing=kv_grouped_routing,
            dlsa_min_blocks_per_leaf=dlsa_min_blocks_per_leaf,
            **kwargs,
        )

    if has_sidecar:
        loaded = load_gemma4_router_sidecar(model, str(sidecar_path), strict=False)
        if loaded == 0:
            # If the provided sidecar had incompatible shapes (e.g. Llama 128-D vs Gemma 384-D
            # or legacy ternary p=3 vs binary p=2), re-initialize with haar_dct spectral hyperplanes
            for layer in layers:
                attn = getattr(layer, "self_attn", None)
                if isinstance(attn, SurgicalGemma4Attention):
                    _init_router_haar_dct_spectral_hash(attn.router, seed=attn.layer_idx)

    tcfg = getattr(model.config, "text_config", model.config)
    for cfg in ([model.config] if tcfg is model.config else [model.config, tcfg]):
        cfg.use_cache = True
        cfg.surgical_attention_backend = attention_backend
        cfg.surgical_enable_peekkv_gating = bool(enable_peekkv_gating)
        if hasattr(cfg, "_attn_implementation") and getattr(cfg, "_attn_implementation", None) == "eager":
            cfg._attn_implementation = "sdpa"
    for layer in layers:
        attn = getattr(layer, "self_attn", None)
        if attn is not None and not isinstance(attn, SurgicalGemma4Attention):
            if hasattr(attn, "config") and getattr(attn.config, "_attn_implementation", None) == "eager":
                attn.config._attn_implementation = "sdpa"

    if attach_callosal_shell_hook:
        attach_gemma4_beltrami_hook(
            model,
            layer_idx=hook_layer,
            bridge_to_callosal_4096=True,
            enable_peekkv_gating=bool(enable_peekkv_gating),
        )

    model.eval()
    return model


__all__ = [
    "GLOBAL_LAYER_INDICES",
    "SLIDING_LAYER_INDICES",
    "Gemma4_31B_Spec",
    "GEMMA4_31B_SPEC",
    "Gemma4RMSNorm",
    "Gemma4RMSNormNoScale",
    "build_gemma4_prope_cache",
    "apply_gemma4_prope",
    "ProportionalRoPESubspaceSplitter",
    "DarkSnailGemma4GlobalHook",
    "Gemma4BeltramiCallosalShell",
    "project_simplex_box",
    "cayley_stiefel_step",
    "StiefelAdamW",
    "morse_mad_zscore",
    "swa_center_knope",
    "compute_topocompress_ppr_block_salience",
    "select_mmr_diverse_blocks",
    "select_mmr_diverse_blocks_batched",
    "quantize_keys_4bit_group",
    "score_blocks_4bit_max",
    "diagnose_blind_heads_ig",
    "compute_cobs_block_stats",
    "score_blocks_cobs",
    "SurgicalGemma4Attention",
    "discover_gemma4_decoder_layers",
    "is_gemma4_global_layer",
    "patch_gemma4_model",
    "attach_gemma4_beltrami_hook",
    "save_gemma4_router_sidecar",
    "load_gemma4_router_sidecar",
    "warmup_gemma4_routers_kl",
    "prepare_darksnail_gemma4_model",
    "TriadTopologyRouter",
]
