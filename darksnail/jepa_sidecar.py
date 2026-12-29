"""
darksnail.jepa_sidecar: Online Spherical Fork-JEPA + Slow SVReg + Causal-JEPA + Drift-JEPA + VL-JEPA Callosal Gate.

Self-contained PyTorch/NumPy JEPA sidecar for ARC-AGI-3 and synthetic 64x64 16-color grid-POMDPs:
  - `ObjectSlotTokenizer`: Fast 4-CC slot extractor mapping H_nope grids to deterministic unit-sphere
    slot vectors on S^{15} (d_slot=16, K_slots=16) with greedy IoU+color identity tracking and
    fast/ego-coupled vs. slow/dormant slot partitioning.
  - `ForkExperienceBuffer`: Zero-extra-action counterfactual fork harvester from:
      (a) 1-step branch forks (out_edges states with out-degree >= 2),
      (b) multi-step Tarjan-reset / GAME_OVER trajectories diverging from shared ancestor states,
      (c) ACTION7 undo forks.
  - `SphericalForkJEPASidecar`: Action-conditioned so(16) Cayley slot-rotor world model preserving
    exact unit-sphere norm (0.000e+00 radial drift via Cayley retraction) with:
      * Slow SVReg identity-biased gated residual (init gate c_0 = 0.1 on slow/dormant slots),
      * Fork-JEPA counterfactual difference loss ||(z_hat^(a1)-z_hat^(a2)) - (z^(a1)-z^(a2))||_2^2,
      * Slow SVReg sliced variance floor + slowness penalty + LeWM SIGReg isotropy regularizer,
      * Causal-JEPA object-slot masking exposing sparse (K_slots x K_slots) causal_influence_matrix,
      * DriftRecoveryPool (Drift-JEPA) multi-step geodesic angular drift tracking & rank-2 tangent recovery,
      * Planner methods: score_candidate_leverage, attribute_upstream_trap_forks, compute_slot_click_influence.
  - `VLJEPACallosalGate`: Compact (<1M param) MLP mapping fast H_R slot-transition features to a
    predicted Layer-29 semantic rule-shift score in [0, 1] with split-conformal wake threshold tau_wake.
  - `train_offline_fork_pairs`: Offline curriculum trainer for both SphericalForkJEPASidecar (online or
    ~5M-param wide backbone) and VLJEPACallosalGate with .safetensors / .pt checkpoint persistence.
"""

from __future__ import annotations

from collections import OrderedDict, deque
from dataclasses import dataclass, field
import hashlib
import math
from pathlib import Path
import time
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Set, Tuple, Union

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

try:
    from safetensors.torch import load_file as _safetensors_load_file
    from safetensors.torch import save_file as _safetensors_save_file

    _HAS_SAFETENSORS = True
except Exception:
    _safetensors_load_file = None
    _safetensors_save_file = None
    _HAS_SAFETENSORS = False


ActionKey = Union[int, Tuple[int, int, int]]


# ============================================================================
# Exact Spherical & Lie-Algebraic Primitives on S^{d-1} / SO(d)
# ============================================================================


def normalize_to_sphere(x: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    """Projects vectors onto the unit sphere S^{d-1} safely."""
    norm = torch.linalg.vector_norm(x, dim=-1, keepdim=True)
    safe_norm = torch.clamp(norm, min=eps)
    out = x / safe_norm
    # Replace near-zero vectors with canonical e_0 so norm is strictly 1.0
    zero_mask = norm < eps
    if zero_mask.any():
        e0 = torch.zeros_like(out)
        e0[..., 0] = 1.0
        out = torch.where(zero_mask, e0, out)
    return out


def make_skew_from_factors(u: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    """
    Constructs a strictly skew-symmetric generator A = U V^T - V U^T in so(d)
    from low-rank factors u, v of shape (..., d, r).
    """
    uv = torch.matmul(u, v.transpose(-1, -2))
    return uv - uv.transpose(-1, -2)


def cayley_rank2_action(z: torch.Tensor, u: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    """
    Exact closed-form Woodbury SO(d) Cayley rotor for rank-2 skew generator A = u v^T - v u^T:
        z_next = (I - 0.5 A)^{-1} (I + 0.5 A) z

    Determinant det = 1 + 0.25 * (||u||^2 ||v||^2 - <u, v>^2) >= 1 by Cauchy-Schwarz (never singular).
    Runs in O(d) with zero matrix inversions while conserving ||z_next||_2 == ||z||_2 to ~1e-7 float32.
    """
    uz = torch.sum(u * z, dim=-1, keepdim=True)
    vz = torch.sum(v * z, dim=-1, keepdim=True)
    y = z + 0.5 * (u * vz - v * uz)

    uv = torch.sum(u * v, dim=-1, keepdim=True)
    uu = torch.sum(u * u, dim=-1, keepdim=True)
    vv = torch.sum(v * v, dim=-1, keepdim=True)
    uy = torch.sum(u * y, dim=-1, keepdim=True)
    vy = torch.sum(v * y, dim=-1, keepdim=True)

    det = 1.0 + 0.25 * (uu * vv - uv * uv)
    r1 = 0.5 * vy
    r2 = -0.5 * uy
    alpha = ((1.0 + 0.5 * uv) * r1 + 0.5 * vv * r2) / det
    beta = (-0.5 * uu * r1 + (1.0 - 0.5 * uv) * r2) / det
    z_out = y + alpha * u + beta * v
    # 1-step quadratic Newton retraction polish eliminates float32 multi-step ULP accumulation
    sq_norm = torch.sum(z_out * z_out, dim=-1, keepdim=True)
    return z_out * (1.5 - 0.5 * sq_norm)


def cayley_so_action(z: torch.Tensor, skew: torch.Tensor) -> torch.Tensor:
    """
    Applies the exact SO(d) Cayley rotor R = (I - 0.5 A)^{-1} (I + 0.5 A) to unit vector(s) z.

    Since A^T = -A, R is strictly orthogonal (R^T R = I), conserving ||R z||_2 = ||z||_2
    with 0.000e+00 analytical radial drift (<= 1e-6 in float32 across multi-step rollouts).
    """
    d = z.shape[-1]
    skew_exact = 0.5 * (skew - skew.transpose(-1, -2))
    eye = torch.eye(d, dtype=z.dtype, device=z.device)
    lhs = eye - 0.5 * skew_exact
    rhs = z.unsqueeze(-1) + 0.5 * torch.matmul(skew_exact, z.unsqueeze(-1))
    z_next = torch.linalg.solve(lhs, rhs).squeeze(-1)
    return z_next


def geodesic_angle(z1: torch.Tensor, z2: torch.Tensor, eps: float = 1e-7) -> torch.Tensor:
    """Computes exact spherical geodesic angle arccos(<z1, z2>) in [0, pi]."""
    dot = torch.sum(z1 * z2, dim=-1).clamp(-1.0 + eps, 1.0 - eps)
    return torch.acos(dot)


def rank2_spherical_tangent_recovery(
    z_ar: torch.Tensor,
    tangent_dir: torch.Tensor,
    gain: Union[float, torch.Tensor] = 1.0,
) -> torch.Tensor:
    """
    Drift-JEPA rank-2 spherical tangent recovery rotor.

    Projects `tangent_dir` onto the tangent space T_{z_ar} S^{d-1}:
        d_tan = tangent_dir - <tangent_dir, z_ar> * z_ar   (<d_tan, z_ar> == 0)
    Constructs the rank-2 skew-symmetric generator:
        A = gain * (d_tan z_ar^T - z_ar d_tan^T) in so(d)
    and retracts via exact Cayley rotor `cayley_so_action(z_ar, A)`,
    preserving exact unit-sphere norm ||z_rec||_2 == ||z_ar||_2.
    """
    z_unit = z_ar
    proj = torch.sum(tangent_dir * z_unit, dim=-1, keepdim=True)
    d_tan = tangent_dir - proj * z_unit
    # Clamp tangent magnitude for numerical stability of Cayley retraction
    tan_norm = torch.linalg.vector_norm(d_tan, dim=-1, keepdim=True).clamp(min=1e-8)
    scale = torch.clamp(tan_norm, max=1.5) / tan_norm
    d_tan = d_tan * scale

    if isinstance(gain, torch.Tensor):
        g = gain
        while g.ndim < z_unit.ndim:
            g = g.unsqueeze(-1)
        d_tan = d_tan * g
    else:
        d_tan = d_tan * float(gain)

    return cayley_rank2_action(z_unit, d_tan, z_unit)


def compute_fork_difference_loss(
    z_hat_a1: torch.Tensor,
    z_hat_a2: torch.Tensor,
    z_true_a1: torch.Tensor,
    z_true_a2: torch.Tensor,
    mask: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """
    Fork-JEPA counterfactual difference loss:
        L_fork = || (z_hat^(a1) - z_hat^(a2)) - (z^(a1) - z^(a2)) ||_2^2

    Exact invariance to any shared additive state-dependent nuisance/background confound b(s):
    if z^(a1) = f(s, a1) + b(s) and z^(a2) = f(s, a2) + b(s), then z^(a1) - z^(a2) = f(s, a1) - f(s, a2).
    """
    diff_pred = z_hat_a1 - z_hat_a2
    diff_true = z_true_a1 - z_true_a2
    sq_err = (diff_pred - diff_true).pow(2).sum(dim=-1)
    if mask is not None:
        m = mask.to(dtype=sq_err.dtype, device=sq_err.device)
        return (sq_err * m).sum() / m.sum().clamp(min=1.0)
    return sq_err.mean()


def compute_slow_svreg_loss(
    z_pred: torch.Tensor,
    z_prev: torch.Tensor,
    slow_mask: torch.Tensor,
    active_mask: Optional[torch.Tensor] = None,
    *,
    variance_floor: float = 0.15,
    num_projections: int = 16,
    slowness_weight: float = 0.5,
    proj_directions: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, Dict[str, float]]:
    """
    Slow SVReg objective:
      1. Sliced variance floor along random unit projections u_m in S^{d-1} so slow/dormant
         slot embeddings do not collapse under repeated avatar motion.
      2. Slowness penalty discouraging spurious displacement on dormant slots.
    """
    device = z_pred.device
    dtype = z_pred.dtype
    d_slot = z_pred.shape[-1]

    eff_slow = slow_mask.bool()
    if active_mask is not None:
        eff_slow = eff_slow & active_mask.bool()

    if not eff_slow.any():
        zero = torch.zeros((), dtype=dtype, device=device)
        return zero, {"sliced_std_min": float(variance_floor), "sliced_std_mean": float(variance_floor), "slow_disp": 0.0}

    z_slow = z_pred[eff_slow]  # (N_slow, d)
    z_slow_prev = z_prev[eff_slow]  # (N_slow, d)

    # Slowness geodesic penalty on slow slots
    slow_disp = (1.0 - torch.sum(z_slow * z_slow_prev, dim=-1).clamp(-1.0, 1.0)).mean()

    if z_slow.shape[0] >= 2:
        if proj_directions is None:
            dirs = torch.randn(d_slot, num_projections, dtype=dtype, device=device)
            dirs = dirs / torch.linalg.vector_norm(dirs, dim=0, keepdim=True).clamp(min=1e-8)
        else:
            dirs = proj_directions.to(dtype=dtype, device=device)
        proj = torch.matmul(z_slow, dirs)  # (N_slow, M)
        stds = torch.sqrt(proj.var(dim=0, unbiased=False) + 1e-6)
        var_loss = F.relu(float(variance_floor) - stds).pow(2).mean()
        std_min = float(stds.min().item())
        std_mean = float(stds.mean().item())
    else:
        var_loss = torch.zeros((), dtype=dtype, device=device)
        std_min = float(variance_floor)
        std_mean = float(variance_floor)

    total = var_loss + float(slowness_weight) * slow_disp
    return total, {
        "sliced_std_min": std_min,
        "sliced_std_mean": std_mean,
        "slow_disp": float(slow_disp.item()),
    }


def compute_lewm_sigreg_loss(
    z: torch.Tensor,
    mask: Optional[torch.Tensor] = None,
    *,
    num_projections: int = 16,
    t_grid: Tuple[float, ...] = (0.5, 1.0, 2.0, 4.0),
    proj_directions: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """
    LeWM SIGReg (Sketched Isotropic Gaussian / Spherical Characteristic-Function Regularizer):
    Projects active embeddings along M random unit directions u_m in S^{d-1} and matches the
    empirical characteristic function phi_hat(t) against the isotropic spherical target
    phi_0(t) = exp(-0.5 * (1/d) * t^2) at quadrature nodes t in `t_grid`.
    """
    device = z.device
    dtype = z.dtype
    d_slot = z.shape[-1]

    if mask is not None:
        flat = z[mask.bool()]
    else:
        flat = z.reshape(-1, d_slot)

    if flat.shape[0] < 2:
        return torch.zeros((), dtype=dtype, device=device)

    if proj_directions is None:
        dirs = torch.randn(d_slot, num_projections, dtype=dtype, device=device)
        dirs = dirs / torch.linalg.vector_norm(dirs, dim=0, keepdim=True).clamp(min=1e-8)
    else:
        dirs = proj_directions.to(dtype=dtype, device=device)

    proj = torch.matmul(flat, dirs)  # (N, M)
    sigma2 = 1.0 / float(d_slot)
    t_vals = torch.tensor(t_grid, dtype=dtype, device=device)  # (T,)
    # angles: (N, M, T)
    angles = proj.unsqueeze(-1) * t_vals.view(1, 1, -1)
    phi_re = torch.cos(angles).mean(dim=0)  # (M, T)
    phi_im = torch.sin(angles).mean(dim=0)  # (M, T)
    target_re = torch.exp(-0.5 * sigma2 * t_vals.pow(2)).view(1, -1)  # (1, T)
    weights = torch.exp(-0.25 * sigma2 * t_vals.pow(2)).view(1, -1)
    err = ((phi_re - target_re).pow(2) + phi_im.pow(2)) * weights
    return err.mean()


# ============================================================================
# Action Encoding Utilities
# ============================================================================


def parse_action_key(
    action_key: ActionKey,
    frame_shape: Tuple[int, int] = (64, 64),
) -> Tuple[int, Tuple[float, float], bool]:
    """
    Normalizes an ARC-AGI-3 action key (int 0..7 or tuple (6, x, y)) into
    `(action_id, (norm_y, norm_x), is_click)`.
    """
    h, w = max(1, int(frame_shape[0])), max(1, int(frame_shape[1]))
    if isinstance(action_key, (tuple, list)) and len(action_key) >= 3:
        aid = int(action_key[0]) % 8
        cx = float(action_key[1])
        cy = float(action_key[2])
        ny = 2.0 * (cy / max(1.0, float(h - 1))) - 1.0
        nx = 2.0 * (cx / max(1.0, float(w - 1))) - 1.0
        return aid, (ny, nx), (aid == 6)
    aid = int(action_key) % 8
    return aid, (0.0, 0.0), False


def hash_grid_fast(frame: np.ndarray) -> str:
    """Deterministic 128-bit Blake2b digest (32 hex chars) matching `arc3._blake2b_grid`."""
    arr = np.ascontiguousarray(frame, dtype=np.int8)
    return hashlib.blake2b(arr.tobytes(), digest_size=16).hexdigest()


# ============================================================================
# 1. ObjectSlotTokenizer: Fast 4-CC -> S^{15} Unit-Sphere Slot Vectors
# ============================================================================


@dataclass
class SlotInfo:
    slot_id: int
    color: int
    bbox: Tuple[int, int, int, int]  # (y0, x0, y1, x1) inclusive
    centroid: Tuple[float, float]  # (cy, cx)
    area: int
    is_fast: bool = False
    active: bool = True
    motion_ema: float = 0.0
    last_seen_step: int = 0


@dataclass
class SlotTokenization:
    z: np.ndarray  # (K_slots, d_slot) float32 strictly on S^{d_slot - 1}
    mask: np.ndarray  # (K_slots,) bool
    fast_mask: np.ndarray  # (K_slots,) bool
    slow_mask: np.ndarray  # (K_slots,) bool
    slots: List[SlotInfo]
    frame_shape: Tuple[int, int]
    bg_color: int = 0


def _bbox_iou(b1: Tuple[int, int, int, int], b2: Tuple[int, int, int, int]) -> float:
    y0 = max(b1[0], b2[0])
    x0 = max(b1[1], b2[1])
    y1 = min(b1[2], b2[2])
    x1 = min(b1[3], b2[3])
    if y1 < y0 or x1 < x0:
        return 0.0
    inter = float((y1 - y0 + 1) * (x1 - x0 + 1))
    a1 = float((b1[2] - b1[0] + 1) * (b1[3] - b1[1] + 1))
    a2 = float((b2[2] - b2[0] + 1) * (b2[3] - b2[1] + 1))
    union = a1 + a2 - inter
    return inter / union if union > 0.0 else 0.0


def _fast_extract_4cc(
    grid: np.ndarray,
    max_components: int = 32,
    min_area: int = 1,
) -> Tuple[List[Tuple[int, int, int, int, int, int, float, float]], int]:
    """
    Ultra-fast pure-NumPy/Python 4-connected component extractor scanning ONLY foreground pixels.
    Returns `(components, bg_color)` where each component is:
    `(area, y0, x0, y1, x1, color, cy, cx)` sorted deterministically by `(-area, y0, x0, first_y, first_x)`
    for strict S_16 palette-permutation equivariance (zero raw color-ID tie-breaking).
    """
    arr = np.asarray(grid, dtype=np.int32)
    if arr.ndim == 3:
        arr = arr[-1]
    if arr.ndim != 2:
        raise ValueError(f"Expected 2D grid, got shape {arr.shape}")
    arr = np.clip(arr, 0, 15)
    h, w = int(arr.shape[0]), int(arr.shape[1])

    counts = np.bincount(arr.ravel(), minlength=16)
    bg_color = int(np.argmax(counts))
    fg_mask = arr != bg_color
    fg_ys, fg_xs = np.nonzero(fg_mask)
    if fg_ys.size == 0:
        return [], bg_color

    flat = arr.ravel().tolist()
    visited = bytearray(h * w)
    raw_comps: List[Tuple[int, int, int, int, int, int, float, float, int, int]] = []

    ys_list = fg_ys.tolist()
    xs_list = fg_xs.tolist()
    for y_start, x_start in zip(ys_list, xs_list):
        idx_start = y_start * w + x_start
        if visited[idx_start]:
            continue
        col = flat[idx_start]
        visited[idx_start] = 1
        stack = [idx_start]
        y0 = y1 = y_start
        x0 = x1 = x_start
        area = 0
        sum_y = 0
        sum_x = 0
        while stack:
            cur = stack.pop()
            cy = cur // w
            cx = cur - cy * w
            area += 1
            sum_y += cy
            sum_x += cx
            if cy < y0:
                y0 = cy
            if cy > y1:
                y1 = cy
            if cx < x0:
                x0 = cx
            if cx > x1:
                x1 = cx
            if cy > 0:
                nb = cur - w
                if not visited[nb] and flat[nb] == col:
                    visited[nb] = 1
                    stack.append(nb)
            if cy + 1 < h:
                nb = cur + w
                if not visited[nb] and flat[nb] == col:
                    visited[nb] = 1
                    stack.append(nb)
            if cx > 0:
                nb = cur - 1
                if not visited[nb] and flat[nb] == col:
                    visited[nb] = 1
                    stack.append(nb)
            if cx + 1 < w:
                nb = cur + 1
                if not visited[nb] and flat[nb] == col:
                    visited[nb] = 1
                    stack.append(nb)
        if area >= min_area:
            raw_comps.append(
                (area, y0, x0, y1, x1, col, sum_y / float(area), sum_x / float(area), y_start, x_start)
            )

    raw_comps.sort(key=lambda item: (-item[0], item[1], item[2], item[8], item[9]))
    return [item[:8] for item in raw_comps[:max_components]], bg_color


class ObjectSlotTokenizer:
    """
    Extracts top `k_slots` (default 16) 4-connected object components from an `H_nope`
    64x64 16-color grid into deterministic unit-sphere vectors in S^{d_slot-1} (d_slot=16):
      [0..3]:   4D Fourier color projection
      [4..5]:   normalized centroid (cy, cx) in [-1, 1]
      [6..7]:   normalized bbox (h, w)
      [8]:      log_area
      [9]:      normalized border_dist
      [10]:     solidity = area / (h * w)
      [11]:     ego_flag (1.0 if fast/ego-coupled else 0.0)
      [12..15]: deterministic local 1-px context hash (border density, border color cos/sin, spatial hash)

    Tracks slot identities across steps via greedy IoU + color + centroid matching and
    partitions active slots into fast/ego-coupled vs. slow/dormant slots.
    """

    def __init__(
        self,
        k_slots: int = 16,
        d_slot: int = 16,
        fast_motion_threshold: float = 0.22,
        motion_ema_decay: float = 0.72,
    ):
        self.k_slots = int(k_slots)
        self.d_slot = int(d_slot)
        self.fast_motion_threshold = float(fast_motion_threshold)
        self.motion_ema_decay = float(motion_ema_decay)
        self._tracked_slots: Dict[int, SlotInfo] = {}
        self._step_counter: int = 0
        self._color_basis = np.zeros((16, 4), dtype=np.float32)
        for c in range(16):
            ang1 = 2.0 * math.pi * float(c) / 16.0
            ang2 = 4.0 * math.pi * float(c) / 16.0
            self._color_basis[c] = np.array(
                [math.cos(ang1), math.sin(ang1), math.cos(ang2), math.sin(ang2)],
                dtype=np.float32,
            )

    def reset(self) -> None:
        self._tracked_slots.clear()
        self._step_counter = 0

    def _encode_component_vector(
        self,
        grid: np.ndarray,
        bg_color: int,
        area: int,
        y0: int,
        x0: int,
        y1: int,
        x1: int,
        col: int,
        cy: float,
        cx: float,
        is_fast: bool,
    ) -> np.ndarray:
        h, w = int(grid.shape[0]), int(grid.shape[1])
        bh = max(1, y1 - y0 + 1)
        bw = max(1, x1 - x0 + 1)

        # Fast O(1) 8-point dilated border context around bbox (avoids 2D patch slice + bincount)
        cy_i = int(round(cy))
        cx_i = int(round(cx))
        probe_pts = (
            (y0 - 1, cx_i),
            (y1 + 1, cx_i),
            (cy_i, x0 - 1),
            (cy_i, x1 + 1),
            (y0 - 1, x0 - 1),
            (y0 - 1, x1 + 1),
            (y1 + 1, x0 - 1),
            (y1 + 1, x1 + 1),
        )
        n_valid = 0
        n_non_bg = 0
        ctx_col = bg_color
        for py, px in probe_pts:
            if 0 <= py < h and 0 <= px < w:
                pv = int(grid[py, px])
                if pv != col:
                    n_valid += 1
                    if pv != bg_color:
                        n_non_bg += 1
                        ctx_col = pv
        if n_valid > 0:
            border_non_bg_frac = float(n_non_bg) / float(n_valid)
            ctx_ang = 2.0 * math.pi * float(ctx_col) / 16.0
            ctx_cos = math.cos(ctx_ang)
            ctx_sin = math.sin(ctx_ang)
        else:
            border_non_bg_frac = 0.0
            ctx_cos = 1.0
            ctx_sin = 0.0

        # Deterministic local context hash scalar in [-1, 1]
        h_int = ((col * 73856093) ^ (bh * 19349663) ^ (bw * 83492791) ^ (ctx_col * 2654435761)) & 0xFFFF
        ctx_hash = (float(h_int) / 32767.5) - 1.0

        feat = np.zeros(self.d_slot, dtype=np.float32)
        feat[0:4] = self._color_basis[col % 16]
        feat[4] = 2.0 * (cy / max(1.0, float(h - 1))) - 1.0
        feat[5] = 2.0 * (cx / max(1.0, float(w - 1))) - 1.0
        feat[6] = float(bh) / max(1.0, float(h))
        feat[7] = float(bw) / max(1.0, float(w))
        feat[8] = math.log1p(float(area)) / max(1e-6, math.log1p(float(h * w)))
        feat[9] = float(min(y0, x0, h - 1 - y1, w - 1 - x1)) / max(1.0, 0.5 * float(min(h, w)))
        feat[10] = float(area) / max(1.0, float(bh * bw))
        feat[11] = 1.0 if is_fast else 0.0
        if self.d_slot >= 16:
            feat[12] = border_non_bg_frac
            feat[13] = ctx_cos
            feat[14] = ctx_sin
            feat[15] = ctx_hash

        norm = float(np.linalg.norm(feat))
        if norm < 1e-8:
            feat[0] = 1.0
        else:
            feat /= norm
        return feat

    def tokenize(
        self,
        frame_nope: np.ndarray,
        *,
        update_tracker: bool = True,
        ego_colors: Optional[Set[int]] = None,
    ) -> SlotTokenization:
        """
        Extracts and tracks up to `k_slots` object components, returning unit-sphere vectors
        in S^{d_slot-1} and fast/slow masks.
        """
        grid = np.asarray(frame_nope, dtype=np.int32)
        if grid.ndim == 3:
            grid = grid[-1]
        grid = np.clip(grid, 0, 15)
        h, w = int(grid.shape[0]), int(grid.shape[1])

        comps, bg_color = _fast_extract_4cc(grid, max_components=self.k_slots)
        ego_set = set(int(c) for c in ego_colors) if ego_colors else set()

        # Greedy IoU + color + centroid matching against tracked slots
        prev_slots = self._tracked_slots
        assignments: Dict[int, int] = {}  # comp_idx -> slot_id
        used_slot_ids: Set[int] = set()

        if prev_slots and comps:
            scored_pairs: List[Tuple[float, int, int]] = []
            for c_idx, (area, y0, x0, y1, x1, col, cy, cx) in enumerate(comps):
                bbox = (y0, x0, y1, x1)
                for sid, pslot in prev_slots.items():
                    iou = _bbox_iou(bbox, pslot.bbox)
                    dist = math.hypot(cy - pslot.centroid[0], cx - pslot.centroid[1])
                    same_col = col == pslot.color
                    area_ratio = float(min(area, pslot.area)) / float(max(1, max(area, pslot.area)))
                    if iou >= 0.35:
                        # Stationary component (possibly toggling color like switch/door)
                        score = 3.0 * iou + (1.0 if same_col else 0.35) + 0.3 * area_ratio
                    elif same_col and dist <= 18.0:
                        # Translating object (avatar / pushed crate)
                        score = 1.2 + 1.1 / (1.0 + dist / 4.0) + 0.35 * area_ratio
                    elif dist <= 2.5 and area_ratio >= 0.5:
                        score = 0.75 + 0.25 * area_ratio
                    else:
                        continue
                    if score >= 0.45:
                        scored_pairs.append((score, c_idx, sid))
            scored_pairs.sort(key=lambda item: item[0], reverse=True)
            matched_comps: Set[int] = set()
            for _, c_idx, sid in scored_pairs:
                if c_idx in matched_comps or sid in used_slot_ids:
                    continue
                assignments[c_idx] = sid
                matched_comps.add(c_idx)
                used_slot_ids.add(sid)

        # Assign remaining unmatched components to free slot IDs (or oldest inactive slots)
        free_ids = [sid for sid in range(self.k_slots) if sid not in used_slot_ids and sid not in prev_slots]
        inactive_ids = sorted(
            [sid for sid in prev_slots.keys() if sid not in used_slot_ids],
            key=lambda sid: prev_slots[sid].last_seen_step,
        )
        recyclable = free_ids + inactive_ids
        rec_ptr = 0
        for c_idx in range(len(comps)):
            if c_idx in assignments:
                continue
            if rec_ptr < len(recyclable):
                sid = recyclable[rec_ptr]
                rec_ptr += 1
                assignments[c_idx] = sid
                used_slot_ids.add(sid)

        z = np.zeros((self.k_slots, self.d_slot), dtype=np.float32)
        z[:, 0] = 1.0  # canonical unit vector e_0 for inactive slots
        mask = np.zeros(self.k_slots, dtype=np.bool_)
        fast_mask = np.zeros(self.k_slots, dtype=np.bool_)
        slow_mask = np.zeros(self.k_slots, dtype=np.bool_)
        slots_out: List[SlotInfo] = []

        next_step = self._step_counter + (1 if update_tracker else 0)
        updated_tracker: Dict[int, SlotInfo] = dict(prev_slots) if update_tracker else {}

        for c_idx, (area, y0, x0, y1, x1, col, cy, cx) in enumerate(comps):
            if c_idx not in assignments:
                continue
            sid = assignments[c_idx]
            prev = prev_slots.get(sid)
            if prev is not None:
                disp = math.hypot(cy - prev.centroid[0], cx - prev.centroid[1])
                moved_sig = min(1.0, disp / 2.5)
                if prev.color != col and disp < 1.0:
                    # Stationary color-toggling object (switch/door) stays SLOW!
                    moved_sig = 0.05
                motion_ema = (
                    self.motion_ema_decay * prev.motion_ema
                    + (1.0 - self.motion_ema_decay) * moved_sig
                )
            else:
                motion_ema = 0.0

            is_fast = bool((col in ego_set) or (motion_ema >= self.fast_motion_threshold))
            vec = self._encode_component_vector(
                grid, bg_color, area, y0, x0, y1, x1, col, cy, cx, is_fast=is_fast
            )
            z[sid] = vec
            mask[sid] = True
            if is_fast:
                fast_mask[sid] = True
            else:
                slow_mask[sid] = True

            sinfo = SlotInfo(
                slot_id=sid,
                color=col,
                bbox=(y0, x0, y1, x1),
                centroid=(cy, cx),
                area=area,
                is_fast=is_fast,
                active=True,
                motion_ema=float(motion_ema),
                last_seen_step=next_step,
            )
            slots_out.append(sinfo)
            if update_tracker:
                updated_tracker[sid] = sinfo

        if update_tracker:
            # Decay motion_ema for temporarily unseen slots
            for sid, old_s in list(updated_tracker.items()):
                if sid not in used_slot_ids:
                    updated_tracker[sid] = SlotInfo(
                        slot_id=old_s.slot_id,
                        color=old_s.color,
                        bbox=old_s.bbox,
                        centroid=old_s.centroid,
                        area=old_s.area,
                        is_fast=old_s.is_fast,
                        active=False,
                        motion_ema=old_s.motion_ema * self.motion_ema_decay,
                        last_seen_step=old_s.last_seen_step,
                    )
            self._tracked_slots = updated_tracker
            self._step_counter = next_step

        slots_out.sort(key=lambda s: s.slot_id)
        return SlotTokenization(
            z=z,
            mask=mask,
            fast_mask=fast_mask,
            slow_mask=slow_mask,
            slots=slots_out,
            frame_shape=(h, w),
            bg_color=bg_color,
        )


# ============================================================================
# 2. ForkExperienceBuffer: Zero-Extra-Action Counterfactual Fork Harvester
# ============================================================================


@dataclass
class ForkPair:
    root_hash: str
    z_root: np.ndarray  # (K, d)
    mask_root: np.ndarray  # (K,) bool
    slow_mask_root: np.ndarray  # (K,) bool
    action_a: ActionKey
    z_next_a: np.ndarray  # (K, d)
    mask_next_a: np.ndarray  # (K,) bool
    action_b: ActionKey
    z_next_b: np.ndarray  # (K, d)
    mask_next_b: np.ndarray  # (K,) bool
    source: str = "branch_fork"
    frame_shape: Tuple[int, int] = (64, 64)
    horizon: int = 1
    actions_seq_a: Optional[List[ActionKey]] = None
    z_seq_a: Optional[List[np.ndarray]] = None
    actions_seq_b: Optional[List[ActionKey]] = None
    z_seq_b: Optional[List[np.ndarray]] = None


@dataclass
class TransitionSample:
    state_hash: str
    next_hash: str
    action_key: ActionKey
    z_prev: np.ndarray
    mask_prev: np.ndarray
    slow_mask_prev: np.ndarray
    z_next: np.ndarray
    mask_next: np.ndarray
    frame_shape: Tuple[int, int] = (64, 64)
    is_game_over: bool = False


class ForkExperienceBuffer:
    """
    Harvests exact counterfactual forks with ZERO extra environment actions from:
      (a) 1-step branch forks (`out_edges` states with out-degree >= 2),
      (b) multi-step Tarjan-reset / GAME_OVER trajectories diverging from shared ancestor states,
      (c) `ACTION7` undo forks.
    """

    def __init__(
        self,
        max_forks: int = 2048,
        max_transitions: int = 4096,
        max_archived_trajs: int = 32,
    ):
        self.max_forks = int(max_forks)
        self.max_transitions = int(max_transitions)
        self.max_archived_trajs = int(max_archived_trajs)
        self.forks: deque = deque(maxlen=self.max_forks)
        self.transitions: deque = deque(maxlen=self.max_transitions)

        # Per-root observed outgoing branches for 1-step fork harvesting:
        # root_hash -> {action_key: (z_next, mask_next, next_hash)}
        self._root_branches: Dict[str, Dict[ActionKey, Tuple[np.ndarray, np.ndarray, str]]] = {}
        self._root_toks: Dict[str, Tuple[np.ndarray, np.ndarray, np.ndarray, Tuple[int, int]]] = {}
        self._seen_fork_keys: Set[Tuple[str, ActionKey, ActionKey]] = set()

        # ACTION7 undo tracking: (parent_hash, parent_tok_tuple, undone_action, undone_z_next, undone_mask_next)
        self._last_non_undo: Optional[Tuple[str, SlotTokenization, ActionKey, SlotTokenization]] = None
        self._pending_undo: Optional[Tuple[str, SlotTokenization, ActionKey, SlotTokenization]] = None

        # Multi-step trajectory history for Tarjan-reset / GAME_OVER shared-ancestor forks
        self._current_traj: List[Tuple[str, SlotTokenization, ActionKey, str, SlotTokenization]] = []
        self._archived_trajs: deque = deque(maxlen=self.max_archived_trajs)

        self.num_branch_forks: int = 0
        self.num_undo_forks: int = 0
        self.num_reset_forks: int = 0
        self.num_offline_forks: int = 0

    def reset_level(self) -> None:
        self._root_branches.clear()
        self._root_toks.clear()
        self._seen_fork_keys.clear()
        self._last_non_undo = None
        self._pending_undo = None
        self._current_traj.clear()
        self._archived_trajs.clear()

    def add_fork_pair(self, pair: ForkPair) -> None:
        self.forks.append(pair)
        if pair.source == "branch_fork":
            self.num_branch_forks += 1
        elif pair.source == "action7_undo":
            self.num_undo_forks += 1
        elif pair.source in ("tarjan_reset", "game_over_fork"):
            self.num_reset_forks += 1
        else:
            self.num_offline_forks += 1

    def record_transition(
        self,
        state_hash: str,
        tok_prev: SlotTokenization,
        action_key: ActionKey,
        next_hash: str,
        tok_next: SlotTokenization,
        *,
        is_game_over: bool = False,
        is_undo: bool = False,
    ) -> List[ForkPair]:
        """
        Records a single observed transition and automatically harvests any newly formed
        1-step branch forks or ACTION7 undo forks.
        """
        harvested: List[ForkPair] = []
        act_id = int(action_key[0]) if isinstance(action_key, tuple) else int(action_key)
        effective_undo = bool(is_undo or act_id == 7)

        self.transitions.append(
            TransitionSample(
                state_hash=state_hash,
                next_hash=next_hash,
                action_key=action_key,
                z_prev=tok_prev.z.copy(),
                mask_prev=tok_prev.mask.copy(),
                slow_mask_prev=tok_prev.slow_mask.copy(),
                z_next=tok_next.z.copy(),
                mask_next=tok_next.mask.copy(),
                frame_shape=tok_prev.frame_shape,
                is_game_over=bool(is_game_over),
            )
        )

        # (c) ACTION7 undo fork harvesting
        if effective_undo:
            if (
                self._last_non_undo is not None
                and self._last_non_undo[0] == next_hash
            ):
                self._pending_undo = self._last_non_undo
            return harvested

        if self._pending_undo is not None:
            p_hash, p_tok, a_undone, undone_next_tok = self._pending_undo
            self._pending_undo = None
            if p_hash == state_hash and action_key != a_undone:
                fkey = (state_hash, a_undone, action_key)
                rkey = (state_hash, action_key, a_undone)
                if fkey not in self._seen_fork_keys and rkey not in self._seen_fork_keys:
                    self._seen_fork_keys.add(fkey)
                    fp = ForkPair(
                        root_hash=state_hash,
                        z_root=p_tok.z.copy(),
                        mask_root=p_tok.mask.copy(),
                        slow_mask_root=p_tok.slow_mask.copy(),
                        action_a=a_undone,
                        z_next_a=undone_next_tok.z.copy(),
                        mask_next_a=undone_next_tok.mask.copy(),
                        action_b=action_key,
                        z_next_b=tok_next.z.copy(),
                        mask_next_b=tok_next.mask.copy(),
                        source="action7_undo",
                        frame_shape=tok_prev.frame_shape,
                    )
                    self.add_fork_pair(fp)
                    harvested.append(fp)

        self._last_non_undo = (state_hash, tok_prev, action_key, tok_next)

        # Track current trajectory for multi-step reset fork harvesting
        if len(self._current_traj) < 256:
            self._current_traj.append((state_hash, tok_prev, action_key, next_hash, tok_next))

        # (a) 1-step branch fork harvesting (out-degree >= 2)
        branches = self._root_branches.setdefault(state_hash, {})
        if state_hash not in self._root_toks:
            self._root_toks[state_hash] = (
                tok_prev.z.copy(),
                tok_prev.mask.copy(),
                tok_prev.slow_mask.copy(),
                tok_prev.frame_shape,
            )
        if action_key not in branches:
            # Pair with up to 4 existing distinct branches at the same root
            existing_items = list(branches.items())[-4:]
            z_r, m_r, sm_r, fshape = self._root_toks[state_hash]
            for other_act, (other_z, other_mask, _) in existing_items:
                if other_act == action_key:
                    continue
                fkey = (state_hash, other_act, action_key)
                rkey = (state_hash, action_key, other_act)
                if fkey in self._seen_fork_keys or rkey in self._seen_fork_keys:
                    continue
                self._seen_fork_keys.add(fkey)
                fp = ForkPair(
                    root_hash=state_hash,
                    z_root=z_r.copy(),
                    mask_root=m_r.copy(),
                    slow_mask_root=sm_r.copy(),
                    action_a=other_act,
                    z_next_a=other_z.copy(),
                    mask_next_a=other_mask.copy(),
                    action_b=action_key,
                    z_next_b=tok_next.z.copy(),
                    mask_next_b=tok_next.mask.copy(),
                    source="branch_fork",
                    frame_shape=fshape,
                )
                self.add_fork_pair(fp)
                harvested.append(fp)
            branches[action_key] = (tok_next.z.copy(), tok_next.mask.copy(), next_hash)

        if is_game_over:
            harvested.extend(self.record_reset_trajectory(reason="game_over_fork"))

        return harvested

    def record_reset_trajectory(self, reason: str = "tarjan_reset") -> List[ForkPair]:
        """
        (b) Multi-step Tarjan-reset / GAME_OVER fork harvester:
        Finds shared ancestor states between the terminating trajectory and prior trajectories
        where actions diverged, harvesting multi-step counterfactual fork pairs.
        """
        harvested: List[ForkPair] = []
        traj = list(self._current_traj)
        self._current_traj.clear()
        self._last_non_undo = None
        self._pending_undo = None

        if not traj:
            return harvested

        # Map state_hash -> earliest index in current trajectory
        cur_index: Dict[str, int] = {}
        for idx, (sh, _, _, _, _) in enumerate(traj):
            if sh not in cur_index:
                cur_index[sh] = idx

        # Match against archived trajectories to find diverging shared ancestors
        for old_traj in list(self._archived_trajs)[-8:]:
            for old_idx, (sh_old, tok_old, act_old, _, next_old) in enumerate(old_traj):
                cur_idx = cur_index.get(sh_old)
                if cur_idx is None:
                    continue
                _, tok_cur, act_cur, _, next_cur = traj[cur_idx]
                if act_old == act_cur:
                    continue
                fkey = (sh_old, act_old, act_cur)
                rkey = (sh_old, act_cur, act_old)
                if fkey in self._seen_fork_keys or rkey in self._seen_fork_keys:
                    continue
                self._seen_fork_keys.add(fkey)

                # Extract up to 4-step rollout sequences from the shared ancestor
                h_max = 4
                sub_old = old_traj[old_idx : old_idx + h_max]
                sub_cur = traj[cur_idx : cur_idx + h_max]
                horizon = min(len(sub_old), len(sub_cur))

                fp = ForkPair(
                    root_hash=sh_old,
                    z_root=tok_cur.z.copy(),
                    mask_root=tok_cur.mask.copy(),
                    slow_mask_root=tok_cur.slow_mask.copy(),
                    action_a=act_old,
                    z_next_a=next_old.z.copy(),
                    mask_next_a=next_old.mask.copy(),
                    action_b=act_cur,
                    z_next_b=next_cur.z.copy(),
                    mask_next_b=next_cur.mask.copy(),
                    source=str(reason),
                    frame_shape=tok_cur.frame_shape,
                    horizon=max(1, horizon),
                    actions_seq_a=[step[2] for step in sub_old[:horizon]],
                    z_seq_a=[step[4].z.copy() for step in sub_old[:horizon]],
                    actions_seq_b=[step[2] for step in sub_cur[:horizon]],
                    z_seq_b=[step[4].z.copy() for step in sub_cur[:horizon]],
                )
                self.add_fork_pair(fp)
                harvested.append(fp)
                if len(harvested) >= 4:
                    break
            if len(harvested) >= 4:
                break

        self._archived_trajs.append(traj)
        return harvested

    def harvest_from_out_edges(
        self,
        out_edges: Mapping[str, Mapping[ActionKey, str]],
        state_tokenizations: Mapping[str, SlotTokenization],
        max_new: int = 8,
    ) -> int:
        """Harvests 1-step branch forks directly from an `out_edges` state graph."""
        added = 0
        for root_h, edge_map in out_edges.items():
            if len(edge_map) < 2 or root_h not in state_tokenizations:
                continue
            tok_r = state_tokenizations[root_h]
            items = [(ak, nh) for ak, nh in edge_map.items() if nh in state_tokenizations]
            if len(items) < 2:
                continue
            for i in range(len(items)):
                for j in range(i + 1, len(items)):
                    a1, nh1 = items[i]
                    a2, nh2 = items[j]
                    fkey = (root_h, a1, a2)
                    rkey = (root_h, a2, a1)
                    if fkey in self._seen_fork_keys or rkey in self._seen_fork_keys:
                        continue
                    self._seen_fork_keys.add(fkey)
                    tok1 = state_tokenizations[nh1]
                    tok2 = state_tokenizations[nh2]
                    self.add_fork_pair(
                        ForkPair(
                            root_hash=root_h,
                            z_root=tok_r.z.copy(),
                            mask_root=tok_r.mask.copy(),
                            slow_mask_root=tok_r.slow_mask.copy(),
                            action_a=a1,
                            z_next_a=tok1.z.copy(),
                            mask_next_a=tok1.mask.copy(),
                            action_b=a2,
                            z_next_b=tok2.z.copy(),
                            mask_next_b=tok2.mask.copy(),
                            source="branch_fork",
                            frame_shape=tok_r.frame_shape,
                        )
                    )
                    added += 1
                    if added >= max_new:
                        return added
        return added

    def sample_forks(
        self, batch_size: int, rng: Optional[np.random.RandomState] = None
    ) -> List[ForkPair]:
        n = len(self.forks)
        if n == 0:
            return []
        k = min(int(batch_size), n)
        if rng is None:
            idxs = np.random.choice(n, size=k, replace=False)
        else:
            idxs = rng.choice(n, size=k, replace=False)
        return [self.forks[int(i)] for i in idxs]

    def sample_transitions(
        self, batch_size: int, rng: Optional[np.random.RandomState] = None
    ) -> List[TransitionSample]:
        n = len(self.transitions)
        if n == 0:
            return []
        k = min(int(batch_size), n)
        if rng is None:
            idxs = np.random.choice(n, size=k, replace=False)
        else:
            idxs = rng.choice(n, size=k, replace=False)
        return [self.transitions[int(i)] for i in idxs]

    def get_current_trajectory_state_actions(self) -> List[Tuple[str, ActionKey]]:
        return [(step[0], step[2]) for step in self._current_traj]

    @property
    def num_forks(self) -> int:
        return len(self.forks)

    @property
    def num_transitions(self) -> int:
        return len(self.transitions)


# ============================================================================
# 3. DriftRecoveryPool (Drift-JEPA)
# ============================================================================


@dataclass
class DriftEvent:
    z_ar: np.ndarray
    z_true: np.ndarray
    action_key: ActionKey
    horizon: int
    theta_rad: float


class DriftRecoveryPool:
    """
    Drift-JEPA multi-step autoregressive geodesic angular drift tracker and risk estimator.

    Tracks theta_h = arccos(<z_hat_AR, z_true>) across rollout horizons h >= 1,
    estimates drift risk r_drift(z, a) in [0, 1], and provides rank-2 spherical tangent
    recovery via `rank2_spherical_tangent_recovery`.
    """

    def __init__(
        self,
        k_slots: int = 16,
        d_slot: int = 16,
        max_events: int = 256,
        ema_alpha: float = 0.25,
    ):
        self.k_slots = int(k_slots)
        self.d_slot = int(d_slot)
        self.ema_alpha = float(ema_alpha)
        self.events: deque = deque(maxlen=int(max_events))
        self.horizon_drift_ema: Dict[int, float] = {}
        self.action_drift_ema: Dict[int, float] = {}
        self.last_theta_rad: float = 0.0
        self.last_drift_risk: float = 0.0
        self.max_theta_rad: float = 0.0
        self.num_recorded: int = 0

    def reset_level(self) -> None:
        self.events.clear()
        self.horizon_drift_ema.clear()
        self.action_drift_ema.clear()
        self.last_theta_rad = 0.0
        self.last_drift_risk = 0.0
        self.max_theta_rad = 0.0

    @staticmethod
    def compute_geodesic_drift_np(
        z_ar: np.ndarray,
        z_true: np.ndarray,
        mask: Optional[np.ndarray] = None,
    ) -> float:
        dots = np.sum(z_ar * z_true, axis=-1)
        dots = np.clip(dots, -1.0, 1.0)
        angles = np.arccos(dots)
        if mask is not None and np.any(mask):
            return float(np.mean(angles[mask]))
        return float(np.mean(angles))

    def record_drift(
        self,
        z_ar: np.ndarray,
        z_true: np.ndarray,
        action_key: ActionKey,
        horizon: int = 1,
        mask: Optional[np.ndarray] = None,
    ) -> float:
        theta = self.compute_geodesic_drift_np(z_ar, z_true, mask=mask)
        h = max(1, int(horizon))
        aid = int(action_key[0]) if isinstance(action_key, tuple) else int(action_key)

        prev_h = self.horizon_drift_ema.get(h, theta)
        self.horizon_drift_ema[h] = (1.0 - self.ema_alpha) * prev_h + self.ema_alpha * theta

        prev_a = self.action_drift_ema.get(aid, theta)
        self.action_drift_ema[aid] = (1.0 - self.ema_alpha) * prev_a + self.ema_alpha * theta

        self.last_theta_rad = float(theta)
        if theta > self.max_theta_rad:
            self.max_theta_rad = float(theta)
        self.num_recorded += 1

        self.events.append(
            DriftEvent(
                z_ar=z_ar.copy(),
                z_true=z_true.copy(),
                action_key=action_key,
                horizon=h,
                theta_rad=float(theta),
            )
        )
        # Normalized drift risk in [0, 1] (theta = pi/3 ~ 1.05 rad -> high risk ~ 0.78)
        self.last_drift_risk = float(math.tanh(theta / 0.85))
        return float(theta)

    def estimate_drift_risk(
        self,
        action_key: ActionKey,
        *,
        predicted_disp: float = 0.0,
        uncertainty: float = 0.0,
        horizon: int = 1,
    ) -> float:
        aid = int(action_key[0]) if isinstance(action_key, tuple) else int(action_key)
        a_ema = self.action_drift_ema.get(aid, self.last_theta_rad)
        h_ema = self.horizon_drift_ema.get(max(1, int(horizon)), self.last_theta_rad)
        raw = 0.45 * a_ema + 0.25 * h_ema + 0.35 * float(uncertainty) + 0.15 * float(predicted_disp)
        return float(np.clip(math.tanh(max(0.0, raw) / 0.85), 0.0, 1.0))


# ============================================================================
# 4. VLJEPACallosalGate: Compact (<1M Param) Rule-Shift Predictor & Conformal Gate
# ============================================================================


class VLJEPACallosalGate(nn.Module):
    """
    Compact (<1M param) MLP mapping fast H_R slot-transition features (64-D) to a
    predicted Layer-29 semantic rule-shift score in [0, 1] with split-conformal
    wake threshold `tau_wake`.
    """

    FEATURE_DIM: int = 64

    def __init__(
        self,
        feature_dim: int = 64,
        hidden_dim: int = 256,
        tau_wake: float = 0.35,
        drift_risk_threshold: float = 0.45,
    ):
        super().__init__()
        self.feature_dim = int(feature_dim)
        self.hidden_dim = int(hidden_dim)
        with torch.random.fork_rng():
            torch.manual_seed(2026)
            self.in_norm = nn.LayerNorm(self.feature_dim)
            self.fc1 = nn.Linear(self.feature_dim, self.hidden_dim)
            self.fc2 = nn.Linear(self.hidden_dim, self.hidden_dim)
            self.fc3 = nn.Linear(self.hidden_dim, 64)
            self.out_head = nn.Linear(64, 1)
            self.register_buffer("tau_wake", torch.tensor(float(tau_wake), dtype=torch.float32))
            self.register_buffer(
                "drift_risk_threshold", torch.tensor(float(drift_risk_threshold), dtype=torch.float32)
            )
            # Initialize output bias mildly negative so untrained gate starts conservative (~0.15)
            nn.init.zeros_(self.out_head.weight)
            nn.init.constant_(self.out_head.bias, -1.75)

    def count_trainable_params(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    def count_total_params(self) -> int:
        return sum(p.numel() for p in self.parameters())

    @staticmethod
    def extract_transition_features(
        z_prev: np.ndarray,
        z_next: np.ndarray,
        action_key: ActionKey,
        *,
        mask_prev: Optional[np.ndarray] = None,
        mask_next: Optional[np.ndarray] = None,
        slow_mask: Optional[np.ndarray] = None,
        z_pred: Optional[np.ndarray] = None,
        drift_risk: float = 0.0,
        frame_shape: Tuple[int, int] = (64, 64),
    ) -> np.ndarray:
        """
        Deterministically extracts a 64-D fast H_R slot-transition feature vector
        for rule-shift prediction.
        """
        zp = np.asarray(z_prev, dtype=np.float32)
        zn = np.asarray(z_next, dtype=np.float32)
        k_slots, d_slot = zp.shape[0], zp.shape[1]

        mp = mask_prev.astype(np.bool_) if mask_prev is not None else np.ones(k_slots, dtype=np.bool_)
        mn = mask_next.astype(np.bool_) if mask_next is not None else np.ones(k_slots, dtype=np.bool_)
        active = mp | mn
        sm = slow_mask.astype(np.bool_) if slow_mask is not None else active
        fm = active & (~sm)

        dots_step = np.clip(np.sum(zp * zn, axis=-1), -1.0, 1.0)
        ang_step = np.arccos(dots_step)

        def _stats(vals: np.ndarray, m: np.ndarray) -> Tuple[float, float, float]:
            if not np.any(m):
                return 0.0, 0.0, 0.0
            sel = vals[m]
            return float(np.mean(sel)), float(np.max(sel)), float(np.std(sel))

        all_m, all_mx, all_sd = _stats(ang_step, active)
        fast_m, fast_mx, fast_sd = _stats(ang_step, fm)
        slow_m, slow_mx, slow_sd = _stats(ang_step, sm & active)

        if z_pred is not None:
            zpr = np.asarray(z_pred, dtype=np.float32)
            dots_pred = np.clip(np.sum(zpr * zn, axis=-1), -1.0, 1.0)
            ang_pred = np.arccos(dots_pred)
            pa_m, pa_mx, _ = _stats(ang_pred, active)
            pf_m, pf_mx, _ = _stats(ang_pred, fm)
            ps_m, ps_mx, _ = _stats(ang_pred, sm & active)
        else:
            pa_m = pa_mx = pf_m = pf_mx = ps_m = ps_mx = 0.0

        births = float(np.sum(mn & (~mp))) / max(1.0, float(k_slots))
        deaths = float(np.sum(mp & (~mn))) / max(1.0, float(k_slots))
        act_frac = float(np.sum(active)) / max(1.0, float(k_slots))
        slow_frac = float(np.sum(sm & active)) / max(1.0, float(np.sum(active)))

        aid, (ny, nx), _ = parse_action_key(action_key, frame_shape=frame_shape)
        act_oh = np.zeros(8, dtype=np.float32)
        act_oh[aid % 8] = 1.0

        delta_all = zn - zp
        mean_delta = np.mean(delta_all[active], axis=0) if np.any(active) else np.zeros(d_slot, dtype=np.float32)
        mean_slow_delta = (
            np.mean(delta_all[sm & active], axis=0)
            if np.any(sm & active)
            else np.zeros(d_slot, dtype=np.float32)
        )
        if d_slot < 16:
            mean_delta = np.pad(mean_delta, (0, 16 - d_slot))
            mean_slow_delta = np.pad(mean_slow_delta, (0, 16 - d_slot))
        else:
            mean_delta = mean_delta[:16]
            mean_slow_delta = mean_slow_delta[:16]

        q50 = float(np.median(ang_step[active])) if np.any(active) else 0.0
        q90 = float(np.quantile(ang_step[active], 0.9)) if np.any(active) else 0.0

        feat = np.zeros(VLJEPACallosalGate.FEATURE_DIM, dtype=np.float32)
        feat[0:9] = [all_m, all_mx, all_sd, fast_m, fast_mx, fast_sd, slow_m, slow_mx, slow_sd]
        feat[9:15] = [pa_m, pa_mx, pf_m, pf_mx, ps_m, ps_mx]
        feat[15:19] = [births, deaths, act_frac, slow_frac]
        feat[19:27] = act_oh
        feat[27:29] = [ny, nx]
        feat[29] = float(drift_risk)
        feat[30:46] = mean_delta
        feat[46:62] = mean_slow_delta
        feat[62:64] = [q50, q90]
        return feat

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        x = self.in_norm(features)
        h = F.silu(self.fc1(x))
        h = h + F.silu(self.fc2(h))
        h = F.silu(self.fc3(h))
        logits = self.out_head(h).squeeze(-1)
        return torch.sigmoid(logits)

    @torch.no_grad()
    def predict_shift_score(
        self,
        features: Union[np.ndarray, torch.Tensor],
    ) -> float:
        was_training = self.training
        self.eval()
        try:
            dev = next(self.parameters()).device
            if isinstance(features, np.ndarray):
                x = torch.from_numpy(features.astype(np.float32, copy=False)).to(dev)
            else:
                x = features.to(device=dev, dtype=torch.float32)
            if x.ndim == 1:
                x = x.unsqueeze(0)
            score = float(self.forward(x)[0].item())
        finally:
            if was_training:
                self.train()
        return float(np.clip(score, 0.0, 1.0))

    def calibrate_conformal_threshold(
        self,
        calibration_scores: Sequence[float],
        calibration_labels: Optional[Sequence[int]] = None,
        alpha: float = 0.10,
    ) -> float:
        """
        Split-conformal quantile calibration guaranteeing finite-sample false-alarm rate <= alpha
        on non-shift calibration transitions.
        """
        scores_arr = np.asarray(list(calibration_scores), dtype=np.float64)
        if calibration_labels is not None:
            labels_arr = np.asarray(list(calibration_labels), dtype=np.int32)
            neg_scores = scores_arr[labels_arr == 0]
            if neg_scores.size > 0:
                scores_arr = neg_scores
        if scores_arr.size == 0:
            return float(self.tau_wake.item())

        sorted_s = np.sort(scores_arr)
        n = sorted_s.size
        q_idx = min(n - 1, max(0, int(math.ceil((n + 1) * (1.0 - float(alpha)))) - 1))
        tau = float(np.clip(sorted_s[q_idx], 0.05, 0.99))
        self.tau_wake.fill_(tau)
        return tau

    def should_wake(
        self,
        features: Union[np.ndarray, torch.Tensor],
        drift_risk: float = 0.0,
    ) -> Tuple[bool, float, str]:
        score = self.predict_shift_score(features)
        tau = float(self.tau_wake.item())
        d_thr = float(self.drift_risk_threshold.item())
        if score >= tau:
            return True, score, "vljepa_callosal_shift"
        if float(drift_risk) >= d_thr:
            return True, score, "drift_jepa_risk"
        return False, score, "none"

    def save_checkpoint(self, path: Union[str, Path]) -> str:
        out_path = Path(path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        sd = {k: v.detach().cpu().contiguous() for k, v in self.state_dict().items()}
        meta = {
            "kind": "VLJEPACallosalGate",
            "feature_dim": str(self.feature_dim),
            "hidden_dim": str(self.hidden_dim),
            "tau_wake": f"{float(self.tau_wake.item()):.6f}",
            "drift_risk_threshold": f"{float(self.drift_risk_threshold.item()):.6f}",
        }
        if str(out_path).endswith(".safetensors") and _HAS_SAFETENSORS and _safetensors_save_file is not None:
            _safetensors_save_file(sd, str(out_path), metadata=meta)
        else:
            torch.save({"state_dict": sd, "metadata": meta}, str(out_path))
        return str(out_path)

    @classmethod
    def load_checkpoint(
        cls,
        path: Union[str, Path],
        map_location: Union[str, torch.device] = "cpu",
    ) -> "VLJEPACallosalGate":
        p = Path(path)
        if str(p).endswith(".safetensors") and _HAS_SAFETENSORS and _safetensors_load_file is not None:
            sd = _safetensors_load_file(str(p), device=str(map_location))
            fc1_w = sd.get("fc1.weight")
            hidden_dim = int(fc1_w.shape[0]) if fc1_w is not None else 256
            feat_dim = int(fc1_w.shape[1]) if fc1_w is not None else 64
            tau = float(sd["tau_wake"].item()) if "tau_wake" in sd else 0.35
            d_thr = float(sd["drift_risk_threshold"].item()) if "drift_risk_threshold" in sd else 0.45
            gate = cls(feature_dim=feat_dim, hidden_dim=hidden_dim, tau_wake=tau, drift_risk_threshold=d_thr)
            gate.load_state_dict(sd, strict=True)
            return gate
        payload = torch.load(str(p), map_location=map_location, weights_only=True)
        sd = payload["state_dict"] if isinstance(payload, dict) and "state_dict" in payload else payload
        meta = payload.get("metadata", {}) if isinstance(payload, dict) else {}
        fc1_w = sd.get("fc1.weight")
        hidden_dim = int(meta.get("hidden_dim", fc1_w.shape[0] if fc1_w is not None else 256))
        feat_dim = int(meta.get("feature_dim", fc1_w.shape[1] if fc1_w is not None else 64))
        tau = float(meta.get("tau_wake", sd["tau_wake"].item() if "tau_wake" in sd else 0.35))
        d_thr = float(
            meta.get(
                "drift_risk_threshold",
                sd["drift_risk_threshold"].item() if "drift_risk_threshold" in sd else 0.45,
            )
        )
        gate = cls(feature_dim=feat_dim, hidden_dim=hidden_dim, tau_wake=tau, drift_risk_threshold=d_thr)
        gate.load_state_dict(sd, strict=True)
        return gate


# ============================================================================
# 5. SphericalForkJEPASidecar: Online (<=64K) / Wide (~5M) Spherical Fork-JEPA
# ============================================================================


class _WideSlotTransformerBlock(nn.Module):
    """Pre-LN Transformer block used ONLY in optional ~5M-param offline `wide` backbone mode."""

    def __init__(self, d_model: int = 512, n_heads: int = 8, d_ffn: int = 1408):
        super().__init__()
        self.norm1 = nn.LayerNorm(d_model)
        self.attn = nn.MultiheadAttention(d_model, n_heads, batch_first=True)
        self.norm2 = nn.LayerNorm(d_model)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, d_ffn),
            nn.SiLU(),
            nn.Linear(d_ffn, d_model),
        )

    def forward(self, x: torch.Tensor, key_padding_mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        h = self.norm1(x)
        attn_out, _ = self.attn(h, h, h, key_padding_mask=key_padding_mask, need_weights=False)
        x = x + attn_out
        x = x + self.ffn(self.norm2(x))
        return x


class SphericalForkJEPASidecar(nn.Module):
    """
    Online Spherical Fork-JEPA + Slow SVReg + Causal-JEPA Slot Masking + Drift-JEPA Recovery Sidecar.

    Default `backbone_mode="online"` uses <= 64K trainable parameters (~33K) and runs < 2 ms/step on CPU.
    Optional `backbone_mode="wide"` uses ~5M trainable parameters for offline Phase-3b pretraining.
    """

    def __init__(
        self,
        k_slots: int = 16,
        d_slot: int = 16,
        num_actions: int = 8,
        backbone_mode: str = "online",
        slow_gate_init: float = 0.1,
        fast_gate_init: float = 0.9,
        variance_floor: float = 0.15,
        lr: float = 2e-3,
        online_update_every: int = 32,
        seed: int = 2026,
        enable_vljepa_gate: bool = False,
    ):
        super().__init__()
        if backbone_mode not in ("online", "wide"):
            raise ValueError(f"backbone_mode must be 'online' or 'wide', got '{backbone_mode}'")

        self.k_slots = int(k_slots)
        self.d_slot = int(d_slot)
        self.num_actions = int(num_actions)
        self.backbone_mode = str(backbone_mode)
        self.slow_gate_init = float(slow_gate_init)
        self.fast_gate_init = float(fast_gate_init)
        self.variance_floor = float(variance_floor)
        self.lr = float(lr)
        self.online_update_every = max(1, int(online_update_every))
        self.seed = int(seed)

        self.d_act = 16
        self.rank_skew = 1 if self.backbone_mode == "online" else 2

        with torch.random.fork_rng():
            torch.manual_seed(self.seed)

            self.action_emb = nn.Embedding(self.num_actions, self.d_act)
            self.click_proj = nn.Linear(4, self.d_act)

            # Identity-biased Slow SVReg per-slot gate logits:
            # sigmoid(slow_gate_logits) initialized strictly at c_0 = slow_gate_init (0.1)
            slow_logit = math.log(
                max(1e-4, self.slow_gate_init) / max(1e-4, 1.0 - self.slow_gate_init)
            )
            fast_logit = math.log(
                max(1e-4, self.fast_gate_init) / max(1e-4, 1.0 - self.fast_gate_init)
            )
            self.slow_gate_logits = nn.Parameter(torch.full((self.k_slots,), slow_logit))
            self.fast_gate_logits = nn.Parameter(torch.full((self.k_slots,), fast_logit))

            if self.backbone_mode == "online":
                self.d_ctx = 32
                self.d_hid = 64
                self.slot_q = nn.Linear(self.d_slot + self.d_act, self.d_ctx)
                self.slot_k = nn.Linear(self.d_slot, self.d_ctx)
                self.slot_v = nn.Linear(self.d_slot + self.d_act, self.d_ctx)
                self.rotor_in = nn.Linear(self.d_slot + self.d_ctx + self.d_act, self.d_hid)
                self.wide_in = None
                self.wide_blocks = None
            else:
                # ~5M param offline backbone
                self.d_ctx = 64
                self.d_hid = 512
                self.slot_q = None
                self.slot_k = None
                self.slot_v = None
                self.rotor_in = None
                self.wide_in = nn.Linear(self.d_slot + self.d_act, self.d_hid)
                self.wide_blocks = nn.ModuleList(
                    [
                        _WideSlotTransformerBlock(d_model=self.d_hid, n_heads=8, d_ffn=1408),
                        _WideSlotTransformerBlock(d_model=self.d_hid, n_heads=8, d_ffn=1408),
                    ]
                )

            # Primary so(d_slot) rank-4 Cayley rotor (2 composed exact rank-2 Woodbury rotors)
            self.rotor_head = nn.Linear(self.d_hid, 2 * self.d_slot * self.rank_skew)
            # Auxiliary single rank-2 rotor head for epistemic uncertainty estimation
            self.rotor_head_aux = nn.Linear(self.d_hid, 2 * self.d_slot)
            # Dynamic per-slot gate modulation (initialized to 0 so initial slow gate == exact c_0 = 0.1)
            self.gate_delta = nn.Linear(self.d_hid, 1)
            nn.init.zeros_(self.gate_delta.weight)
            nn.init.zeros_(self.gate_delta.bias)

            # Causal-JEPA object-slot masking predictor (masks target slot j, predicts delta_z_j from i != j)
            self.mask_token = nn.Parameter(torch.zeros(self.d_slot))
            cj_dim = 32 if self.backbone_mode == "online" else 128
            self.cjepa_q = nn.Linear(self.d_slot + self.d_act, cj_dim)
            self.cjepa_k = nn.Linear(self.d_slot + 2, cj_dim)
            self.cjepa_v = nn.Linear(self.d_slot + 2 + self.d_act, cj_dim)
            self.cjepa_head = nn.Sequential(
                nn.Linear(cj_dim + self.d_act, cj_dim + 16),
                nn.SiLU(),
                nn.Linear(cj_dim + 16, self.d_slot),
            )

            # Drift-JEPA lightweight rank-2 spherical tangent recovery head
            dr_hid = 32 if self.backbone_mode == "online" else 128
            self.drift_tangent_net = nn.Sequential(
                nn.Linear(self.d_slot + self.d_act + 1, dr_hid),
                nn.SiLU(),
                nn.Linear(dr_hid, self.d_slot),
            )
            nn.init.zeros_(self.drift_tangent_net[-1].weight)
            nn.init.zeros_(self.drift_tangent_net[-1].bias)
            self.drift_recovery_gain = nn.Parameter(torch.tensor(0.25, dtype=torch.float32))

            # Fixed random projection banks for deterministic fast SVReg & SIGReg
            proj_bank = torch.randn(self.d_slot, 16, dtype=torch.float32)
            proj_bank = proj_bank / torch.linalg.vector_norm(proj_bank, dim=0, keepdim=True).clamp(min=1e-8)
            self.register_buffer("svreg_proj_bank", proj_bank)

        # Non-nn stateful runtime components
        self.tokenizer = ObjectSlotTokenizer(k_slots=self.k_slots, d_slot=self.d_slot)
        self.fork_buffer = ForkExperienceBuffer(max_forks=2048, max_transitions=4096)
        self.drift_pool = DriftRecoveryPool(k_slots=self.k_slots, d_slot=self.d_slot)
        self.vljepa_gate: Optional[VLJEPACallosalGate] = (
            VLJEPACallosalGate() if enable_vljepa_gate else None
        )

        # Causal-JEPA sparse influence matrix M[i -> j] (row i = cause, col j = effect)
        self.causal_influence_matrix: np.ndarray = np.zeros(
            (self.k_slots, self.k_slots), dtype=np.float32
        )
        self._causal_src_active: np.ndarray = np.zeros(self.k_slots, dtype=np.float64)
        self._causal_tgt_changed: np.ndarray = np.zeros(self.k_slots, dtype=np.float64)
        self._causal_co_occur: np.ndarray = np.zeros((self.k_slots, self.k_slots), dtype=np.float64)
        self._causal_direct_co_occur: np.ndarray = np.zeros((self.k_slots, self.k_slots), dtype=np.float64)
        self._causal_total_steps: float = 0.0
        self._causal_epoch: int = 0

        # Online optimizer & caches (exclude vljepa_gate so calibrated conformal gate is never overwritten)
        self._optimizer = torch.optim.Adam(self._online_trainable_params(), lr=self.lr, foreach=False)
        self._np_weights_epoch: int = -1
        self._np_weights: Optional[Dict[str, np.ndarray]] = None
        self._rng = np.random.RandomState(self.seed)
        self._tok_cache: OrderedDict[str, SlotTokenization] = OrderedDict()
        self._spec_tok_cache: OrderedDict[Tuple[str, Tuple[int, ...], int], SlotTokenization] = OrderedDict()
        self._score_cache: Dict[Tuple[str, ActionKey, int], float] = {}
        self._click_infl_cache: Dict[Tuple[str, int], np.ndarray] = {}

        # Runtime diagnostics & AR rollout state
        self.num_steps_observed: int = 0
        self.num_online_updates: int = 0
        self._last_update_step: int = -100
        self.loaded_from_checkpoint: bool = False
        self.last_loss: float = 0.0
        self.last_fork_loss: float = 0.0
        self.last_svreg_loss: float = 0.0
        self.last_sigreg_loss: float = 0.0
        self.last_cjepa_loss: float = 0.0
        self.last_radial_drift: float = 0.0
        self.max_radial_drift: float = 0.0
        self.last_jepa_shift_score: float = 0.0
        self.last_drift_risk: float = 0.0
        self._total_step_ms: float = 0.0
        self._ar_z: Optional[np.ndarray] = None
        self._ar_horizon: int = 0

    def _online_trainable_params(self) -> List[nn.Parameter]:
        gate_param_ids = (
            {id(p) for p in self.vljepa_gate.parameters()}
            if getattr(self, "vljepa_gate", None) is not None
            else set()
        )
        return [
            p for p in self.parameters() if p.requires_grad and id(p) not in gate_param_ids
        ]

    def _rebuild_online_optimizer(self) -> None:
        params = self._online_trainable_params()
        if params:
            self._optimizer = torch.optim.Adam(params, lr=self.lr, foreach=False)
        else:
            self._optimizer = None

    def configure_online_adaptation(
        self,
        *,
        freeze_wide_backbone: bool = True,
        lr: Optional[float] = None,
        online_update_every: Optional[int] = None,
    ) -> None:
        """
        Configures conservative online test-time adaptation. When `backbone_mode == "wide"`
        and `freeze_wide_backbone=True`, freezes `wide_in` and `wide_blocks` so ONLY the
        lightweight `so(16)` Cayley rotor head & task heads adapt online (preventing
        catastrophic forgetting and keeping `_score_cache` hot).
        """
        if freeze_wide_backbone and self.backbone_mode == "wide":
            if self.wide_in is not None:
                for p in self.wide_in.parameters():
                    p.requires_grad_(False)
            if self.wide_blocks is not None:
                for p in self.wide_blocks.parameters():
                    p.requires_grad_(False)
        if lr is not None:
            self.lr = float(lr)
        if online_update_every is not None:
            self.online_update_every = max(1, int(online_update_every))
        self._np_weights = None
        self._rebuild_online_optimizer()

    def to(self, *args: Any, **kwargs: Any) -> "SphericalForkJEPASidecar":
        res = super().to(*args, **kwargs)
        self._np_weights = None
        if hasattr(self, "_optimizer"):
            self._rebuild_online_optimizer()
        return res

    def count_trainable_params(self) -> int:
        return sum(p.numel() for p in self._online_trainable_params())

    def count_total_params(self) -> int:
        gate_param_ids = (
            {id(p) for p in self.vljepa_gate.parameters()}
            if getattr(self, "vljepa_gate", None) is not None
            else set()
        )
        return sum(p.numel() for p in self.parameters() if id(p) not in gate_param_ids)

    def reset_level(self, preserve_weights: bool = True) -> None:
        """Resets episode/level tracking buffers while optionally preserving learned weights."""
        self.tokenizer.reset()
        self.fork_buffer.reset_level()
        self.drift_pool.reset_level()
        self._tok_cache.clear()
        self._spec_tok_cache.clear()
        self._score_cache.clear()
        self._click_infl_cache.clear()
        self.causal_influence_matrix.fill(0.0)
        self._causal_src_active.fill(0.0)
        self._causal_tgt_changed.fill(0.0)
        self._causal_co_occur.fill(0.0)
        self._causal_direct_co_occur.fill(0.0)
        self._causal_total_steps = 0.0
        self._causal_epoch += 1
        self._ar_z = None
        self._ar_horizon = 0
        self.last_jepa_shift_score = 0.0
        self.last_drift_risk = 0.0
        if not preserve_weights:
            self.num_online_updates = 0
            self.num_steps_observed = 0
            self._last_update_step = -100
            self._total_step_ms = 0.0
            self._np_weights = None
            self._np_weights_epoch = -1

    def attach_vljepa_gate(self, gate: VLJEPACallosalGate) -> None:
        self.vljepa_gate = gate

    # ------------------------------------------------------------------
    # Action encoding & Cayley rotor forward pass
    # ------------------------------------------------------------------

    def _refresh_np_weights(self) -> Dict[str, np.ndarray]:
        """Caches CPU float32 NumPy weight views for ultra-fast (<0.1 ms) online inference."""
        if self._np_weights is not None and self._np_weights_epoch == self.num_online_updates:
            return self._np_weights
        w: Dict[str, np.ndarray] = {
            "action_emb": self.action_emb.weight.detach().cpu().numpy(),
            "click_w": self.click_proj.weight.detach().cpu().numpy().T,
            "click_b": self.click_proj.bias.detach().cpu().numpy(),
            "slow_gate_logits": self.slow_gate_logits.detach().cpu().numpy(),
            "fast_gate_logits": self.fast_gate_logits.detach().cpu().numpy(),
            "slot_q_w": self.slot_q.weight.detach().cpu().numpy().T,
            "slot_q_b": self.slot_q.bias.detach().cpu().numpy(),
            "slot_k_w": self.slot_k.weight.detach().cpu().numpy().T,
            "slot_k_b": self.slot_k.bias.detach().cpu().numpy(),
            "slot_v_w": self.slot_v.weight.detach().cpu().numpy().T,
            "slot_v_b": self.slot_v.bias.detach().cpu().numpy(),
            "rotor_in_w": self.rotor_in.weight.detach().cpu().numpy().T,
            "rotor_in_b": self.rotor_in.bias.detach().cpu().numpy(),
            "rotor_head_w": self.rotor_head.weight.detach().cpu().numpy().T,
            "rotor_head_b": self.rotor_head.bias.detach().cpu().numpy(),
            "rotor_aux_w": self.rotor_head_aux.weight.detach().cpu().numpy().T,
            "rotor_aux_b": self.rotor_head_aux.bias.detach().cpu().numpy(),
            "gate_delta_w": self.gate_delta.weight.detach().cpu().numpy().T,
            "gate_delta_b": self.gate_delta.bias.detach().cpu().numpy(),
            "dr_w0": self.drift_tangent_net[0].weight.detach().cpu().numpy().T,
            "dr_b0": self.drift_tangent_net[0].bias.detach().cpu().numpy(),
            "dr_w2": self.drift_tangent_net[2].weight.detach().cpu().numpy().T,
            "dr_b2": self.drift_tangent_net[2].bias.detach().cpu().numpy(),
            "dr_gain": float(np.clip(self.drift_recovery_gain.detach().cpu().item(), 0.0, 1.0)),
        }
        self._np_weights = w
        self._np_weights_epoch = self.num_online_updates
        return w

    @staticmethod
    def _cayley_rank2_np(z: np.ndarray, u: np.ndarray, v: np.ndarray) -> np.ndarray:
        uz = np.sum(u * z, axis=-1, keepdims=True)
        vz = np.sum(v * z, axis=-1, keepdims=True)
        y = z + 0.5 * (u * vz - v * uz)
        uv = np.sum(u * v, axis=-1, keepdims=True)
        uu = np.sum(u * u, axis=-1, keepdims=True)
        vv = np.sum(v * v, axis=-1, keepdims=True)
        uy = np.sum(u * y, axis=-1, keepdims=True)
        vy = np.sum(v * y, axis=-1, keepdims=True)
        det = 1.0 + 0.25 * (uu * vv - uv * uv)
        r1 = 0.5 * vy
        r2 = -0.5 * uy
        alpha = ((1.0 + 0.5 * uv) * r1 + 0.5 * vv * r2) / det
        beta = (-0.5 * uu * r1 + (1.0 - 0.5 * uv) * r2) / det
        z_out = y + alpha * u + beta * v
        sq_norm = np.sum(z_out * z_out, axis=-1, keepdims=True)
        return z_out * (1.5 - 0.5 * sq_norm)

    def _predict_next_slots_np(
        self,
        z: np.ndarray,
        aid: int,
        ny: float,
        nx: float,
        is_clk: bool,
        slow_mask: np.ndarray,
        active_mask: np.ndarray,
        *,
        return_aux: bool = False,
        apply_drift_recovery: bool = False,
        drift_horizon: float = 1.0,
    ) -> Union[np.ndarray, Tuple[np.ndarray, np.ndarray]]:
        """Bit-identical NumPy fast-path for `online` CPU inference (<0.10 ms)."""
        w = self._refresh_np_weights()
        k_slots, d_slot = z.shape
        a_slot = np.broadcast_to(w["action_emb"][aid % self.num_actions], (k_slots, self.d_act)).copy()
        if is_clk:
            # Align click coordinate scale with L2-normalized S^{d_slot-1} slot centroid features z[:, 4:6]
            coord_scale = 1.0 / math.sqrt(float(self.d_slot) * 0.35)
            c_yx = np.array([ny * coord_scale, nx * coord_scale], dtype=np.float32)
            rel = z[:, 4:6] - c_yx[None, :]
            clk_in = np.concatenate([np.broadcast_to(c_yx, (k_slots, 2)), rel], axis=-1)
            a_slot = a_slot + (clk_in @ w["click_w"] + w["click_b"])

        za = np.concatenate([z, a_slot], axis=-1)
        q = za @ w["slot_q_w"] + w["slot_q_b"]
        k = z @ w["slot_k_w"] + w["slot_k_b"]
        v = za @ w["slot_v_w"] + w["slot_v_b"]
        logits = (q @ k.T) * (1.0 / math.sqrt(float(self.d_ctx)))
        if not np.all(active_mask):
            logits[:, ~active_mask] = -1e4
        logits = logits - np.max(logits, axis=-1, keepdims=True)
        ex = np.exp(logits)
        attn = ex / np.maximum(np.sum(ex, axis=-1, keepdims=True), 1e-8)
        ctx = attn @ v

        h_pre = np.concatenate([z, ctx, a_slot], axis=-1) @ w["rotor_in_w"] + w["rotor_in_b"]
        sig_h = 1.0 / (1.0 + np.exp(-np.clip(h_pre, -20.0, 20.0)))
        h = h_pre * sig_h

        g_mod = (h @ w["gate_delta_w"] + w["gate_delta_b"]).reshape(-1) * 0.5
        base_logit = np.where(slow_mask, w["slow_gate_logits"][:k_slots], w["fast_gate_logits"][:k_slots])
        gate = 1.0 / (1.0 + np.exp(-np.clip(base_logit + g_mod, -20.0, 20.0)))
        gate = np.where(active_mask, gate, 0.0).astype(np.float32)
        gate_u = gate[:, None]

        uv = (h @ w["rotor_head_w"] + w["rotor_head_b"]).reshape(k_slots, self.rank_skew, 2, d_slot)
        z_next = z
        for r_i in range(self.rank_skew):
            z_next = self._cayley_rank2_np(z_next, uv[:, r_i, 0, :] * gate_u, uv[:, r_i, 1, :])

        if apply_drift_recovery:
            h_f = np.full((k_slots, 1), float(drift_horizon) / 8.0, dtype=np.float32)
            dr_in = np.concatenate([z_next, a_slot, h_f], axis=-1)
            dh = dr_in @ w["dr_w0"] + w["dr_b0"]
            dh = dh * (1.0 / (1.0 + np.exp(-np.clip(dh, -20.0, 20.0))))
            tan_dir = dh @ w["dr_w2"] + w["dr_b2"]
            tan_dir = np.where(active_mask[:, None], tan_dir, 0.0)
            proj = np.sum(tan_dir * z_next, axis=-1, keepdims=True)
            d_tan = tan_dir - proj * z_next
            tn = np.maximum(np.linalg.norm(d_tan, axis=-1, keepdims=True), 1e-8)
            d_tan = d_tan * (np.minimum(tn, 1.5) / tn) * float(w["dr_gain"])
            z_next = self._cayley_rank2_np(z_next, d_tan, z_next)

        if not return_aux:
            return z_next

        uv_aux = (h @ w["rotor_aux_w"] + w["rotor_aux_b"]).reshape(k_slots, 2, d_slot)
        z_aux = self._cayley_rank2_np(z, uv_aux[:, 0, :] * gate_u, uv_aux[:, 1, :])
        return z_next, z_aux

    def _encode_action_per_slot(
        self,
        z: torch.Tensor,
        action_ids: torch.Tensor,
        click_coords: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """
        Produces per-slot action conditioning tensor of shape `(B, K, d_act)`.
        For click actions (`action_id == 6`), incorporates relative offset to each slot's
        normalized `(cy, cx)` coordinates (`z[..., 4:6]`).
        """
        bsz, k_slots, _ = z.shape
        a_base = self.action_emb(action_ids.long().clamp(0, self.num_actions - 1))  # (B, d_act)
        a_exp = a_base.unsqueeze(1).expand(bsz, k_slots, self.d_act)
        if click_coords is not None:
            # click_coords: (B, 3) -> [ny, nx, is_click]; scale to match L2-normalized slot centroid z[..., 4:6]
            cc = click_coords.to(dtype=z.dtype, device=z.device)
            is_clk = cc[:, 2:3].unsqueeze(1)  # (B, 1, 1)
            coord_scale = 1.0 / math.sqrt(float(self.d_slot) * 0.35)
            c_yx = cc[:, 0:2].unsqueeze(1) * coord_scale  # (B, 1, 2)
            slot_yx = z[..., 4:6]  # (B, K, 2)
            rel_yx = slot_yx - c_yx  # (B, K, 2)
            clk_in = torch.cat([c_yx.expand(bsz, k_slots, 2), rel_yx], dim=-1)
            a_exp = a_exp + is_clk * self.click_proj(clk_in)
        return a_exp

    def _backbone_features(
        self,
        z: torch.Tensor,
        a_slot: torch.Tensor,
        active_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        bsz, k_slots, _ = z.shape
        za = torch.cat([z, a_slot], dim=-1)  # (B, K, d_slot + d_act)
        if self.backbone_mode == "online":
            q = self.slot_q(za)  # (B, K, d_ctx)
            k = self.slot_k(z)  # (B, K, d_ctx)
            v = self.slot_v(za)  # (B, K, d_ctx)
            logits = torch.matmul(q, k.transpose(-1, -2)) / math.sqrt(float(self.d_ctx))
            if active_mask is not None:
                key_mask = (~active_mask.bool()).unsqueeze(1)  # (B, 1, K)
                logits = logits.masked_fill(key_mask, -1e4)
            attn = torch.softmax(logits, dim=-1)
            ctx = torch.matmul(attn, v)  # (B, K, d_ctx)
            h = F.silu(self.rotor_in(torch.cat([z, ctx, a_slot], dim=-1)))
            return h
        else:
            x = self.wide_in(za)
            kpm = (~active_mask.bool()) if active_mask is not None else None
            # Guard against all-padded rows in MultiheadAttention
            if kpm is not None and kpm.all(dim=-1).any():
                kpm = kpm.clone()
                all_pad = kpm.all(dim=-1)
                kpm[all_pad, 0] = False
            for blk in self.wide_blocks:
                x = blk(x, key_padding_mask=kpm)
            return F.silu(x)

    def predict_next_slots(
        self,
        z: torch.Tensor,
        action_ids: torch.Tensor,
        *,
        slow_mask: Optional[torch.Tensor] = None,
        active_mask: Optional[torch.Tensor] = None,
        click_coords: Optional[torch.Tensor] = None,
        return_aux: bool = False,
        apply_drift_recovery: bool = False,
        drift_horizon: float = 1.0,
    ) -> Union[torch.Tensor, Tuple[torch.Tensor, torch.Tensor, torch.Tensor]]:
        """
        Action-conditioned so(16) Cayley slot-rotor predictor on S^{15}.

        Applies Slow SVReg identity-biased gate g_k (initialized at c_0 = 0.1 on slow/dormant
        slots, 0.9 on fast slots) directly to the skew-symmetric Lie algebra generator:
            A_k^gated = g_k * (U_k V_k^T - V_k U_k^T) in so(16)
            z_next_k  = Cayley(A_k^gated) z_k in S^{15}

        Conserves exact unit-sphere norm (0.000e+00 analytical radial drift).
        """
        unbatched = z.ndim == 2
        if unbatched:
            z = z.unsqueeze(0)
            if action_ids.ndim == 0:
                action_ids = action_ids.unsqueeze(0)
            if slow_mask is not None and slow_mask.ndim == 1:
                slow_mask = slow_mask.unsqueeze(0)
            if active_mask is not None and active_mask.ndim == 1:
                active_mask = active_mask.unsqueeze(0)
            if click_coords is not None and click_coords.ndim == 1:
                click_coords = click_coords.unsqueeze(0)

        bsz, k_slots, d_slot = z.shape
        a_slot = self._encode_action_per_slot(z, action_ids, click_coords=click_coords)
        h = self._backbone_features(z, a_slot, active_mask=active_mask)

        # Primary so(d_slot) composed rank-2 Cayley rotors (exact SO(d) in O(d))
        uv = self.rotor_head(h).view(bsz, k_slots, self.rank_skew, 2, d_slot)

        # Slow SVReg identity-biased gate per slot
        g_slow_base = self.slow_gate_logits[:k_slots].view(1, k_slots)
        g_fast_base = self.fast_gate_logits[:k_slots].view(1, k_slots)
        g_mod = self.gate_delta(h).squeeze(-1) * 0.5  # bounded smooth modulation
        if slow_mask is not None:
            sm_f = slow_mask.to(dtype=z.dtype, device=z.device)
            base_logit = sm_f * g_slow_base + (1.0 - sm_f) * g_fast_base
        else:
            base_logit = g_slow_base.expand(bsz, k_slots)
        gate = torch.sigmoid(base_logit + g_mod)  # (B, K) in (0, 1)

        if active_mask is not None:
            gate = gate * active_mask.to(dtype=z.dtype, device=z.device)

        gate_u = gate.unsqueeze(-1)
        z_next = z
        for r_i in range(self.rank_skew):
            u_r = uv[:, :, r_i, 0, :] * gate_u
            v_r = uv[:, :, r_i, 1, :]
            z_next = cayley_rank2_action(z_next, u_r, v_r)

        if apply_drift_recovery:
            h_feat = torch.full((bsz, k_slots, 1), float(drift_horizon) / 8.0, dtype=z.dtype, device=z.device)
            tan_in = torch.cat([z_next, a_slot, h_feat], dim=-1)
            tan_dir = self.drift_tangent_net(tan_in)
            gain = torch.clamp(self.drift_recovery_gain, 0.0, 1.0)
            if active_mask is not None:
                tan_dir = tan_dir * active_mask.to(dtype=z.dtype, device=z.device).unsqueeze(-1)
            z_next = rank2_spherical_tangent_recovery(z_next, tan_dir, gain=gain)

        if not return_aux:
            return z_next.squeeze(0) if unbatched else z_next

        # Auxiliary rank-2 Cayley rotor head for epistemic uncertainty
        uv_aux = self.rotor_head_aux(h).view(bsz, k_slots, 2, d_slot)
        z_aux = cayley_rank2_action(z, uv_aux[:, :, 0, :] * gate_u, uv_aux[:, :, 1, :])

        if unbatched:
            return z_next.squeeze(0), z_aux.squeeze(0), gate.squeeze(0)
        return z_next, z_aux, gate

    def rollout(
        self,
        z_init: torch.Tensor,
        actions: Sequence[ActionKey],
        *,
        slow_mask: Optional[torch.Tensor] = None,
        active_mask: Optional[torch.Tensor] = None,
        frame_shape: Tuple[int, int] = (64, 64),
        apply_drift_recovery: bool = False,
    ) -> torch.Tensor:
        """
        Autoregressive multi-step rollout on S^{15}.
        Returns tensor of shape `(..., len(actions) + 1, K_slots, d_slot)` with exact unit norm.
        """
        unbatched = z_init.ndim == 2
        z_cur = z_init.unsqueeze(0) if unbatched else z_init
        sm = slow_mask.unsqueeze(0) if (unbatched and slow_mask is not None and slow_mask.ndim == 1) else slow_mask
        am = active_mask.unsqueeze(0) if (unbatched and active_mask is not None and active_mask.ndim == 1) else active_mask
        bsz = z_cur.shape[0]
        dev = z_cur.device
        dtype = z_cur.dtype

        traj = [z_cur]
        for step_idx, ak in enumerate(actions):
            aid, (ny, nx), is_clk = parse_action_key(ak, frame_shape=frame_shape)
            a_t = torch.full((bsz,), aid, dtype=torch.long, device=dev)
            c_t = torch.tensor([[ny, nx, 1.0 if is_clk else 0.0]], dtype=dtype, device=dev).expand(bsz, 3)
            z_cur = self.predict_next_slots(
                z_cur,
                a_t,
                slow_mask=sm,
                active_mask=am,
                click_coords=c_t,
                apply_drift_recovery=apply_drift_recovery,
                drift_horizon=float(step_idx + 1),
            )
            traj.append(z_cur)

        out = torch.stack(traj, dim=1)  # (B, T+1, K, d)
        return out.squeeze(0) if unbatched else out

    # ------------------------------------------------------------------
    # Causal-JEPA Object-Slot Masking & Sparse Causal Influence Matrix
    # ------------------------------------------------------------------

    def predict_masked_slot_deltas(
        self,
        z: torch.Tensor,
        action_ids: torch.Tensor,
        target_mask: torch.Tensor,
        *,
        active_mask: Optional[torch.Tensor] = None,
        source_activity: Optional[torch.Tensor] = None,
        click_coords: Optional[torch.Tensor] = None,
        exclude_source_idx: Optional[int] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Causal-JEPA masked slot predictor:
        Masks target slot(s) where `target_mask == True`, predicts post-action slot delta
        from unmasked source slots + action, and returns `(delta_z_hat, attn_weights)` where
        `attn_weights` has shape `(B, K, K)` (`attn[b, j, i]` = weight from source `i` to target `j`).
        """
        unbatched = z.ndim == 2
        if unbatched:
            z = z.unsqueeze(0)
            action_ids = action_ids.unsqueeze(0) if action_ids.ndim == 0 else action_ids
            target_mask = target_mask.unsqueeze(0)
            if active_mask is not None and active_mask.ndim == 1:
                active_mask = active_mask.unsqueeze(0)
            if source_activity is not None and source_activity.ndim == 2:
                source_activity = source_activity.unsqueeze(0)
            if click_coords is not None and click_coords.ndim == 1:
                click_coords = click_coords.unsqueeze(0)

        bsz, k_slots, d_slot = z.shape
        dev = z.device
        dtype = z.dtype
        a_slot = self._encode_action_per_slot(z, action_ids, click_coords=click_coords)

        if source_activity is None:
            src_act = torch.zeros((bsz, k_slots, 2), dtype=dtype, device=dev)
        else:
            src_act = source_activity.to(dtype=dtype, device=dev)

        # Mask target queries with learnable mask_token (retaining positional/identity cue softly)
        tm = target_mask.bool().unsqueeze(-1)
        z_q = torch.where(tm, self.mask_token.view(1, 1, d_slot).expand(bsz, k_slots, d_slot) + 0.15 * z, z)

        q = self.cjepa_q(torch.cat([z_q, a_slot], dim=-1))  # (B, K, cj)
        k = self.cjepa_k(torch.cat([z, src_act], dim=-1))  # (B, K, cj)
        v = self.cjepa_v(torch.cat([z, src_act, a_slot], dim=-1))  # (B, K, cj)

        scale = math.sqrt(float(q.shape[-1]))
        logits = torch.matmul(q, k.transpose(-1, -2)) / scale  # (B, K_tgt, K_src)

        # Strictly prevent self-attention (diagonal) and masked-target leakage as sources
        eye = torch.eye(k_slots, dtype=torch.bool, device=dev).unsqueeze(0)
        invalid_src = eye | target_mask.bool().unsqueeze(1)
        if active_mask is not None:
            invalid_src = invalid_src | (~active_mask.bool()).unsqueeze(1)
        if exclude_source_idx is not None and 0 <= exclude_source_idx < k_slots:
            ex = torch.zeros((1, 1, k_slots), dtype=torch.bool, device=dev)
            ex[:, :, exclude_source_idx] = True
            invalid_src = invalid_src | ex

        # Ensure at least 1 unmasked entry per row for numerical stability
        all_inv = invalid_src.all(dim=-1, keepdim=True)
        logits = logits.masked_fill(invalid_src & (~all_inv), -1e4)
        attn = torch.softmax(logits, dim=-1)
        attn = torch.where(all_inv, torch.zeros_like(attn), attn)

        ctx = torch.matmul(attn, v)  # (B, K, cj)
        delta_hat = self.cjepa_head(torch.cat([ctx, a_slot], dim=-1))  # (B, K, d_slot)

        if unbatched:
            return delta_hat.squeeze(0), attn.squeeze(0)
        return delta_hat, attn

    def _compute_source_activity_flags(
        self,
        tok_prev: SlotTokenization,
        tok_next: SlotTokenization,
        action_key: ActionKey,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Computes per-slot `(source_activity_features (K, 2), slot_changed_flags (K,))`:
          - col 0: whether slot i changed state or was clicked/contacted by a fast slot
          - col 1: whether action directly targeted slot i's bbox (click or ego overlap/adjacency)
        """
        k = self.k_slots
        src_feat = np.zeros((k, 2), dtype=np.float32)
        dots = np.clip(np.sum(tok_prev.z * tok_next.z, axis=-1), -1.0, 1.0)
        ang = np.arccos(dots)
        active = tok_prev.mask | tok_next.mask
        changed = active & ((ang > 0.035) | (tok_prev.mask != tok_next.mask))

        # Detect direct click hit or ego-adjacency/overlap
        is_click = isinstance(action_key, tuple) and len(action_key) == 3 and int(action_key[0]) == 6
        click_xy = (int(action_key[1]), int(action_key[2])) if is_click else None

        fast_bboxes = [s.bbox for s in tok_prev.slots if s.is_fast] + [
            s.bbox for s in tok_next.slots if s.is_fast
        ]

        slot_by_id: Dict[int, SlotInfo] = {s.slot_id: s for s in tok_prev.slots}
        for s in tok_next.slots:
            slot_by_id.setdefault(s.slot_id, s)

        for sid, sinfo in slot_by_id.items():
            y0, x0, y1, x1 = sinfo.bbox
            if changed[sid]:
                src_feat[sid, 0] = min(1.0, float(ang[sid]) / 0.5 + 0.5)
            if click_xy is not None:
                cx, cy = click_xy
                if (y0 - 1) <= cy <= (y1 + 1) and (x0 - 1) <= cx <= (x1 + 1):
                    src_feat[sid, 1] = 1.0
                    src_feat[sid, 0] = max(src_feat[sid, 0], 1.0)
            elif not sinfo.is_fast and fast_bboxes:
                # Check if any fast/ego slot touches or overlaps this non-fast slot (e.g., stepping on switch)
                for fy0, fx0, fy1, fx1 in fast_bboxes:
                    if (fy0 <= y1 + 1 and fy1 >= y0 - 1) and (fx0 <= x1 + 1 and fx1 >= x0 - 1):
                        src_feat[sid, 1] = 1.0
                        src_feat[sid, 0] = max(src_feat[sid, 0], 0.9)
                        break

        return src_feat, changed

    def _update_causal_influence_stats(
        self,
        tok_prev: SlotTokenization,
        tok_next: SlotTokenization,
        action_key: ActionKey,
        src_feat: np.ndarray,
        changed: np.ndarray,
        attn_weights: Optional[np.ndarray] = None,
    ) -> None:
        """
        Updates the sparse (K_slots x K_slots) `causal_influence_matrix` M[i -> j] by combining:
          1. Conditional causal lift P(Delta_j | Act_i) - P(Delta_j | ~Act_i) (which naturally
             downweights a constantly-moving avatar and ranks the specific switch #1 for a door!),
          2. Neural Causal-JEPA masked-slot attention / leave-one-out attribution.
        """
        k = self.k_slots
        self._causal_total_steps += 1.0
        src_direct = src_feat[:, 1] > 0.5
        src_act = (src_feat[:, 0] > 0.25) | src_direct
        tgt_chg = changed.copy()

        # Track unweighted binary co-occurrence so P(tgt | src) and P(tgt | ~src) stay strictly in [0, 1]
        src_bin = src_act.astype(np.float64)
        tgt_bin = tgt_chg.astype(np.float64)
        self._causal_src_active += src_bin
        self._causal_tgt_changed += tgt_bin
        self._causal_co_occur += np.outer(src_bin, tgt_bin)
        self._causal_direct_co_occur += np.outer(src_direct.astype(np.float64), tgt_bin)
        np.fill_diagonal(self._causal_co_occur, 0.0)
        np.fill_diagonal(self._causal_direct_co_occur, 0.0)

        # Compute conditional causal lift M_lift[i, j] = P(tgt_j | src_i) - P(tgt_j | ~src_i)
        n_tot = max(1.0, self._causal_total_steps)
        n_src = self._causal_src_active[:, None]  # (K, 1)
        n_not_src = np.maximum(1.0, n_tot - n_src)
        n_tgt = self._causal_tgt_changed[None, :]  # (1, K)

        co = self._causal_co_occur
        # Smooth Laplace denominator so 1-step noise doesn't saturate
        p_t_given_s = co / (n_src + 0.5)
        co_not = np.maximum(0.0, n_tgt - co)
        p_t_given_not_s = co_not / (n_not_src + 0.5)
        lift = np.maximum(0.0, p_t_given_s - p_t_given_not_s)

        # Bounded post-lift boost for direct click/ego-contact triggers, clamped to [0, 1]
        direct_frac = self._causal_direct_co_occur / np.maximum(1.0, co)
        direct_boost = 1.0 + 0.35 * np.clip(direct_frac, 0.0, 1.0)

        # Specificity scaling: penalize slots that fire constantly on non-target steps
        specificity = np.clip(1.0 - (n_src / (n_tot + 1.0)) * 0.65, 0.25, 1.0)
        m_stat = np.clip(lift * specificity * direct_boost, 0.0, 1.0).astype(np.float32)
        np.fill_diagonal(m_stat, 0.0)

        if attn_weights is not None and attn_weights.shape == (k, k):
            # attn_weights[j, i] is source i -> target j; transpose to M[i -> j]
            m_neural = np.clip(attn_weights.T, 0.0, 1.0).astype(np.float32)
            np.fill_diagonal(m_neural, 0.0)
            # Only inject neural attention onto targets that actually have observed variance
            tgt_has_signal = (self._causal_tgt_changed > 0.0).astype(np.float32)[None, :]
            m_comb = 0.75 * m_stat + 0.25 * (m_neural * tgt_has_signal)
        else:
            m_comb = m_stat

        # Sparsify small numerical noise and keep entries strictly bounded in [0, 1]
        m_comb = np.clip(m_comb, 0.0, 1.0)
        m_comb[m_comb < 0.02] = 0.0
        np.fill_diagonal(m_comb, 0.0)
        self.causal_influence_matrix = m_comb
        self._causal_epoch += 1

    # ------------------------------------------------------------------
    # Online Step & Observation API
    # ------------------------------------------------------------------

    def _get_cached_tokenization(
        self,
        frame_nope: np.ndarray,
        *,
        state_hash: Optional[str] = None,
        update_tracker: bool = False,
        ego_colors: Optional[Set[int]] = None,
    ) -> SlotTokenization:
        key = state_hash if state_hash else hash_grid_fast(frame_nope)
        if not update_tracker:
            # Keep speculative tokenizations strictly isolated from live tracked `_tok_cache`
            # so `observe_transition` is never poisoned by `update_tracker=False` / `ego_colors=None`.
            ego_key = tuple(sorted(int(c) for c in ego_colors)) if ego_colors else ()
            spec_key = (key, ego_key, self.tokenizer._step_counter)
            cached = self._spec_tok_cache.get(spec_key)
            if cached is not None:
                self._spec_tok_cache.move_to_end(spec_key)
                return cached
            tok = self.tokenizer.tokenize(frame_nope, update_tracker=False, ego_colors=ego_colors)
            self._spec_tok_cache[spec_key] = tok
            if len(self._spec_tok_cache) > 256:
                self._spec_tok_cache.popitem(last=False)
            return tok

        tok = self.tokenizer.tokenize(frame_nope, update_tracker=True, ego_colors=ego_colors)
        self._tok_cache[key] = tok
        if len(self._tok_cache) > 256:
            self._tok_cache.popitem(last=False)
        return tok

    def _batch_train_step(
        self,
        forks: Sequence[ForkPair],
        transitions: Sequence[TransitionSample],
        *,
        src_activity_override: Optional[np.ndarray] = None,
    ) -> Dict[str, float]:
        """Executes a single fast stacked-batch gradient step combining Fork-JEPA + Slow SVReg + SIGReg + C-JEPA."""
        dev = next(self.parameters()).device
        self.train()
        if self._optimizer is not None:
            self._optimizer.zero_grad(set_to_none=True)

        total_loss = torch.zeros((), dtype=torch.float32, device=dev)
        fork_loss_val = 0.0
        svreg_loss_val = 0.0
        sigreg_loss_val = 0.0
        cjepa_loss_val = 0.0

        # Stack all predictor inputs (forks branch A, forks branch B, transitions) into ONE forward call!
        z_in_parts: List[np.ndarray] = []
        m_in_parts: List[np.ndarray] = []
        sm_in_parts: List[np.ndarray] = []
        a_in_list: List[int] = []
        c_in_list: List[List[float]] = []

        n_f = len(forks)
        n_t = len(transitions)

        if n_f > 0:
            for f in forks:
                z_in_parts.append(f.z_root)
                m_in_parts.append(f.mask_root)
                sm_in_parts.append(f.slow_mask_root)
                id1, (ny1, nx1), ic1 = parse_action_key(f.action_a, f.frame_shape)
                a_in_list.append(id1)
                c_in_list.append([ny1, nx1, 1.0 if ic1 else 0.0])
            for f in forks:
                z_in_parts.append(f.z_root)
                m_in_parts.append(f.mask_root)
                sm_in_parts.append(f.slow_mask_root)
                id2, (ny2, nx2), ic2 = parse_action_key(f.action_b, f.frame_shape)
                a_in_list.append(id2)
                c_in_list.append([ny2, nx2, 1.0 if ic2 else 0.0])

        if n_t > 0:
            for t in transitions:
                z_in_parts.append(t.z_prev)
                m_in_parts.append(t.mask_prev)
                sm_in_parts.append(t.slow_mask_prev)
                aid, (ny, nx), ic = parse_action_key(t.action_key, t.frame_shape)
                a_in_list.append(aid)
                c_in_list.append([ny, nx, 1.0 if ic else 0.0])

        if z_in_parts:
            z_all = torch.from_numpy(np.stack(z_in_parts)).to(dev)
            m_all = torch.from_numpy(np.stack(m_in_parts)).to(dev)
            sm_all = torch.from_numpy(np.stack(sm_in_parts)).to(dev)
            a_all = torch.tensor(a_in_list, dtype=torch.long, device=dev)
            c_all = torch.tensor(c_in_list, dtype=torch.float32, device=dev)

            z_hat_all, z_aux_all, _ = self.predict_next_slots(
                z_all, a_all, slow_mask=sm_all, active_mask=m_all, click_coords=c_all, return_aux=True
            )

            # 1. Fork-JEPA counterfactual difference loss
            if n_f > 0:
                z_hat_a = z_hat_all[:n_f]
                z_hat_b = z_hat_all[n_f : 2 * n_f]
                z_aux_a = z_aux_all[:n_f]
                z_aux_b = z_aux_all[n_f : 2 * n_f]
                z_a = torch.from_numpy(np.stack([f.z_next_a for f in forks])).to(dev)
                z_b = torch.from_numpy(np.stack([f.z_next_b for f in forks])).to(dev)
                m_ab = torch.from_numpy(
                    np.stack([f.mask_root | f.mask_next_a | f.mask_next_b for f in forks])
                ).to(dev)

                l_fork = compute_fork_difference_loss(z_hat_a, z_hat_b, z_a, z_b, mask=m_ab)
                l_fork_aux = compute_fork_difference_loss(z_aux_a, z_aux_b, z_a, z_b, mask=m_ab)
                m_f = m_ab.to(dtype=torch.float32)
                denom = m_f.sum().clamp(min=1.0)
                l_geo = (
                    ((1.0 - (z_hat_a * z_a).sum(dim=-1)) * m_f).sum() / denom
                    + ((1.0 - (z_hat_b * z_b).sum(dim=-1)) * m_f).sum() / denom
                ) * 0.25

                total_loss = total_loss + l_fork + 0.25 * l_fork_aux + l_geo
                fork_loss_val = float(l_fork.item())

            # 2. Passive transition anchor + Causal-JEPA object-slot masking
            if n_t > 0:
                off = 2 * n_f
                z_p = z_all[off:]
                m_p = m_all[off:]
                sm_p = sm_all[off:]
                a_t = a_all[off:]
                c_t = c_all[off:]
                z_hat = z_hat_all[off:]
                z_aux = z_aux_all[off:]
                z_n = torch.from_numpy(np.stack([t.z_next for t in transitions])).to(dev)
                m_n = torch.from_numpy(np.stack([t.mask_next for t in transitions])).to(dev)
                m_act = m_p | m_n

                m_f = m_act.to(dtype=torch.float32)
                denom = m_f.sum().clamp(min=1.0)
                l_trans = ((1.0 - (z_hat * z_n).sum(dim=-1)) * m_f).sum() / denom
                l_trans_aux = ((1.0 - (z_aux * z_n).sum(dim=-1)) * m_f).sum() / denom

                tgt_mask = torch.zeros((n_t, self.k_slots), dtype=torch.bool, device=dev)
                for b_i in range(n_t):
                    cand_slow = torch.nonzero(sm_p[b_i] & m_act[b_i], as_tuple=False).flatten()
                    cand_any = torch.nonzero(m_act[b_i], as_tuple=False).flatten()
                    pool = cand_slow if cand_slow.numel() > 0 else cand_any
                    if pool.numel() > 0:
                        pick = pool[int(self._rng.randint(0, int(pool.numel())))]
                        tgt_mask[b_i, pick] = True

                true_delta = z_n - z_p
                delta_mag = torch.linalg.vector_norm(true_delta, dim=-1, keepdim=True).clamp(max=1.0)
                src_act_t = torch.cat([delta_mag, torch.zeros_like(delta_mag)], dim=-1)
                if src_activity_override is not None and n_t == 1:
                    src_act_t = torch.from_numpy(src_activity_override).to(dev).unsqueeze(0)

                delta_hat, attn_w = self.predict_masked_slot_deltas(
                    z_p,
                    a_t,
                    tgt_mask,
                    active_mask=m_act,
                    source_activity=src_act_t,
                    click_coords=c_t,
                )
                tm_f = tgt_mask.to(dtype=torch.float32)
                l_cjepa = (
                    ((delta_hat - true_delta).pow(2).sum(dim=-1) * tm_f).sum()
                    / tm_f.sum().clamp(min=1.0)
                )
                l_cjepa_sparse = 0.02 * attn_w.abs().mean()
                total_loss = total_loss + 0.45 * l_trans + 0.15 * l_trans_aux + 0.35 * (l_cjepa + l_cjepa_sparse)
                cjepa_loss_val = float(l_cjepa.item())

            # 3. Unified Slow SVReg + LeWM SIGReg across the stacked batch
            l_svreg, _ = compute_slow_svreg_loss(
                z_hat_all,
                z_all,
                sm_all,
                active_mask=m_all,
                variance_floor=self.variance_floor,
                proj_directions=self.svreg_proj_bank,
            )
            l_sigreg = compute_lewm_sigreg_loss(
                z_hat_all, mask=m_all, proj_directions=self.svreg_proj_bank
            )
            total_loss = total_loss + 0.30 * l_svreg + 0.12 * l_sigreg
            svreg_loss_val = float(l_svreg.item())
            sigreg_loss_val = float(l_sigreg.item())

        if total_loss.requires_grad and self._optimizer is not None:
            total_loss.backward()
            torch.nn.utils.clip_grad_norm_(self._online_trainable_params(), max_norm=2.0)
            self._optimizer.step()
            self.num_online_updates += 1
            self._last_update_step = self.num_steps_observed
            self._score_cache.clear()

        self.eval()
        self.last_loss = float(total_loss.item())
        self.last_fork_loss = fork_loss_val
        self.last_svreg_loss = svreg_loss_val
        self.last_sigreg_loss = sigreg_loss_val
        self.last_cjepa_loss = cjepa_loss_val
        return {
            "loss": self.last_loss,
            "fork_loss": fork_loss_val,
            "svreg_loss": svreg_loss_val,
            "sigreg_loss": sigreg_loss_val,
            "cjepa_loss": cjepa_loss_val,
        }

    def observe_transition(
        self,
        frame_prev_nope: np.ndarray,
        frame_next_nope: np.ndarray,
        action_key: ActionKey,
        *,
        state_hash_prev: str = "",
        state_hash_next: str = "",
        is_game_over: bool = False,
        is_undo: bool = False,
        ego_colors: Optional[Set[int]] = None,
        out_edges: Optional[Mapping[str, Mapping[ActionKey, str]]] = None,
        force_update: bool = False,
    ) -> Dict[str, Any]:
        """
        Full online JEPA sidecar observation step (<2 ms/step on CPU):
          1. Tokenize H_nope frames onto S^{15} with persistent slot tracking,
          2. Compute 1-step & multi-step AR geodesic drift via DriftRecoveryPool,
          3. Harvest counterfactual forks (1-step branch, ACTION7 undo, GAME_OVER reset),
          4. Update Causal-JEPA sparse causal_influence_matrix M[i -> j],
          5. Run lightweight online update (Fork-JEPA + Slow SVReg + SIGReg + C-JEPA),
          6. Evaluate VLJEPACallosalGate shift score & drift risk if enabled.
        """
        t0 = time.perf_counter()
        sh_prev = state_hash_prev or hash_grid_fast(frame_prev_nope)
        sh_next = state_hash_next or hash_grid_fast(frame_next_nope)

        # Reuse tracked prev tokenization when available & ego-consistent so tracker advances once per step
        tok_prev = self._tok_cache.get(sh_prev)
        if tok_prev is not None and ego_colors:
            ego_set_obs = {int(c) for c in ego_colors}
            if any(s.active and s.color in ego_set_obs and not s.is_fast for s in tok_prev.slots):
                tok_prev = None
        if tok_prev is None:
            tok_prev = self._get_cached_tokenization(
                frame_prev_nope, state_hash=sh_prev, update_tracker=True, ego_colors=ego_colors
            )
        tok_next = self._get_cached_tokenization(
            frame_next_nope, state_hash=sh_next, update_tracker=True, ego_colors=ego_colors
        )

        # Predict next slots (ultra-fast NumPy path for online CPU mode, exact PyTorch otherwise)
        dev = next(self.parameters()).device
        aid, (ny, nx), is_clk = parse_action_key(action_key, tok_prev.frame_shape)
        use_ar = self._ar_z is not None and not is_game_over and not is_undo
        z_in_np = self._ar_z if use_ar else tok_prev.z
        if self.backbone_mode == "online" and dev.type == "cpu":
            z_pred_np = self._predict_next_slots_np(
                z_in_np,
                aid,
                ny,
                nx,
                is_clk,
                tok_prev.slow_mask,
                tok_prev.mask,
                apply_drift_recovery=use_ar,
                drift_horizon=float(self._ar_horizon + 1) if use_ar else 1.0,
            )
        else:
            with torch.no_grad():
                z_p_t = torch.from_numpy(z_in_np).to(dev)
                m_p_t = torch.from_numpy(tok_prev.mask).to(dev)
                sm_p_t = torch.from_numpy(tok_prev.slow_mask).to(dev)
                a_t = torch.tensor(aid, dtype=torch.long, device=dev)
                c_t = torch.tensor([ny, nx, 1.0 if is_clk else 0.0], dtype=torch.float32, device=dev)
                z_pred_np = self.predict_next_slots(
                    z_p_t,
                    a_t,
                    slow_mask=sm_p_t,
                    active_mask=m_p_t,
                    click_coords=c_t,
                    apply_drift_recovery=use_ar,
                    drift_horizon=float(self._ar_horizon + 1) if use_ar else 1.0,
                ).cpu().numpy()

        # Check exact spherical norm conservation
        norms = np.linalg.norm(z_pred_np, axis=-1)
        rad_drift = float(np.max(np.abs(norms - 1.0)))
        self.last_radial_drift = rad_drift
        if rad_drift > self.max_radial_drift:
            self.max_radial_drift = rad_drift

        # Track multi-step AR geodesic drift
        if use_ar:
            self._ar_horizon += 1
            self.drift_pool.record_drift(
                z_pred_np,
                tok_next.z,
                action_key,
                horizon=self._ar_horizon,
                mask=(tok_prev.mask | tok_next.mask),
            )
            if self._ar_horizon >= 6 or self.drift_pool.last_theta_rad > 0.75:
                self._ar_z = tok_next.z.copy()
                self._ar_horizon = 0
            else:
                self._ar_z = z_pred_np
        else:
            self.drift_pool.record_drift(
                z_pred_np,
                tok_next.z,
                action_key,
                horizon=1,
                mask=(tok_prev.mask | tok_next.mask),
            )
            if is_game_over or is_undo:
                self._ar_z = None
                self._ar_horizon = 0
            else:
                self._ar_z = z_pred_np.copy()
                self._ar_horizon = 1

        # Harvest counterfactual forks
        harvested = self.fork_buffer.record_transition(
            sh_prev,
            tok_prev,
            action_key,
            sh_next,
            tok_next,
            is_game_over=is_game_over,
            is_undo=is_undo,
        )
        if out_edges is not None and len(harvested) == 0 and (self.num_steps_observed % 16 == 0):
            self.fork_buffer.harvest_from_out_edges(out_edges, self._tok_cache, max_new=2)

        # Causal-JEPA slot-change attribution & sparse causal_influence_matrix update
        src_feat, changed = self._compute_source_activity_flags(tok_prev, tok_next, action_key)
        attn_np: Optional[np.ndarray] = None
        if (
            self.backbone_mode != "online"
            and np.any(changed & tok_prev.slow_mask)
            and self.num_online_updates > 0
            and (self.num_steps_observed % 8 == 0)
        ):
            with torch.no_grad():
                tgt_m = torch.from_numpy(changed).to(dev)
                act_m = torch.from_numpy(tok_prev.mask | tok_next.mask).to(dev)
                src_t = torch.from_numpy(src_feat).to(dev)
                a_t_c = torch.tensor(aid, dtype=torch.long, device=dev)
                c_t_c = torch.tensor([ny, nx, 1.0 if is_clk else 0.0], dtype=torch.float32, device=dev)
                _, attn_t = self.predict_masked_slot_deltas(
                    torch.from_numpy(tok_prev.z).to(dev),
                    a_t_c,
                    tgt_m,
                    active_mask=act_m,
                    source_activity=src_t,
                    click_coords=c_t_c,
                )
                attn_np = attn_t.cpu().numpy()
        self._update_causal_influence_stats(
            tok_prev, tok_next, action_key, src_feat, changed, attn_weights=attn_np
        )

        # Lightweight online update (amortized < 2 ms/step on CPU; conservative for loaded wide ckpts)
        self.num_steps_observed += 1
        steps_since_upd = self.num_steps_observed - self._last_update_step
        fork_cooldown = 32 if (self.loaded_from_checkpoint and self.backbone_mode == "wide") else 24
        should_update = (
            force_update
            or (bool(harvested) and steps_since_upd >= fork_cooldown)
            or (steps_since_upd >= self.online_update_every)
        )
        train_diag: Dict[str, float] = {}
        if should_update:
            fork_batch = harvested[:2] if harvested else self.fork_buffer.sample_forks(2, rng=self._rng)
            trans_batch = (
                [self.fork_buffer.transitions[-1]] if self.fork_buffer.num_transitions > 0 else []
            )
            train_diag = self._batch_train_step(
                fork_batch,
                trans_batch,
                src_activity_override=src_feat if len(trans_batch) == 1 else None,
            )

        # VL-JEPA Callosal Gate evaluation
        self.last_drift_risk = float(self.drift_pool.last_drift_risk)
        if self.vljepa_gate is not None:
            feat64 = VLJEPACallosalGate.extract_transition_features(
                tok_prev.z,
                tok_next.z,
                action_key,
                mask_prev=tok_prev.mask,
                mask_next=tok_next.mask,
                slow_mask=tok_prev.slow_mask,
                z_pred=z_pred_np,
                drift_risk=self.last_drift_risk,
                frame_shape=tok_prev.frame_shape,
            )
            self.last_jepa_shift_score = self.vljepa_gate.predict_shift_score(feat64)
        else:
            # Lightweight zero-overhead fallback rule-shift proxy from slow-slot prediction surprise
            slow_act = tok_prev.slow_mask & (tok_prev.mask | tok_next.mask)
            if np.any(slow_act):
                err = np.arccos(np.clip(np.sum(z_pred_np[slow_act] * tok_next.z[slow_act], axis=-1), -1.0, 1.0))
                self.last_jepa_shift_score = float(np.clip(math.tanh(float(np.mean(err)) / 0.8), 0.0, 1.0))
            else:
                self.last_jepa_shift_score = 0.0

        step_ms = (time.perf_counter() - t0) * 1000.0
        self._total_step_ms += step_ms
        return {
            "step_ms": step_ms,
            "radial_drift": rad_drift,
            "num_forks_harvested": len(harvested),
            "total_forks": self.fork_buffer.num_forks,
            "jepa_shift_score": self.last_jepa_shift_score,
            "drift_risk": self.last_drift_risk,
            "geodesic_drift_rad": self.drift_pool.last_theta_rad,
            **train_diag,
        }

    def observe_reset_trajectory(
        self,
        trapped_traj_state_actions: Optional[Sequence[Tuple[str, ActionKey]]] = None,
        *,
        reason: str = "tarjan_reset",
        init_hash: Optional[str] = None,
        out_edges: Optional[Mapping[str, Mapping[ActionKey, str]]] = None,
    ) -> List[Tuple[str, ActionKey, float]]:
        """
        Called when a Tarjan trapped-SCC reset or GAME_OVER reset occurs:
        harvests multi-step shared-ancestor forks, runs a fast fork update if new forks
        were harvested, and returns upstream commitment-fork soft hazard penalties.
        """
        traj_sa = (
            list(trapped_traj_state_actions)
            if trapped_traj_state_actions is not None
            else self.fork_buffer.get_current_trajectory_state_actions()
        )
        harvested = self.fork_buffer.record_reset_trajectory(reason=reason)
        self._ar_z = None
        self._ar_horizon = 0
        if harvested:
            steps_since_upd = self.num_steps_observed - self._last_update_step
            if (not (self.loaded_from_checkpoint and self.backbone_mode == "wide")) or steps_since_upd >= 32:
                self._batch_train_step(harvested[:4], [])
        return self.attribute_upstream_trap_forks(
            traj_sa, init_hash=init_hash, out_edges=out_edges
        )

    # ------------------------------------------------------------------
    # Three Concrete Planner Methods
    # ------------------------------------------------------------------

    @torch.no_grad()
    def score_candidate_leverage(
        self,
        frame_nope: np.ndarray,
        action_key: ActionKey,
        *,
        state_hash: Optional[str] = None,
        slow_weight: float = 0.70,
        uncertainty_weight: float = 0.30,
    ) -> float:
        """
        Planner Method 1:
        Scores a candidate `(frame_nope, action_key)` in `[0.0, 1.0]` by prioritizing:
          - Predicted geodesic displacement on slow/dormant slots (switches/doors/latches),
          - Epistemic uncertainty (geodesic disagreement between primary & auxiliary Cayley rotors).
        """
        sh = state_hash or hash_grid_fast(frame_nope)
        cache_key = (sh, action_key, self.num_online_updates)
        cached_val = self._score_cache.get(cache_key)
        if cached_val is not None:
            return cached_val

        tok = self._get_cached_tokenization(frame_nope, state_hash=sh, update_tracker=False)
        if not np.any(tok.mask):
            self._score_cache[cache_key] = 0.0
            return 0.0

        dev = next(self.parameters()).device
        aid, (ny, nx), is_clk = parse_action_key(action_key, tok.frame_shape)
        if self.backbone_mode == "online" and dev.type == "cpu":
            z_pred_np, z_aux_np = self._predict_next_slots_np(
                tok.z, aid, ny, nx, is_clk, tok.slow_mask, tok.mask, return_aux=True
            )
            disp_all = np.arccos(np.clip(np.sum(z_pred_np * tok.z, axis=-1), -1.0, 1.0))
            uncert_all = np.arccos(np.clip(np.sum(z_pred_np * z_aux_np, axis=-1), -1.0, 1.0))
            slow_active = tok.slow_mask & tok.mask
            if np.any(slow_active):
                slow_disp = float(np.mean(disp_all[slow_active]))
                epistemic = float(np.mean(uncert_all[slow_active]))
            else:
                slow_disp = float(np.mean(disp_all[tok.mask]))
                epistemic = float(np.mean(uncert_all[tok.mask]))
        else:
            z_t = torch.from_numpy(tok.z).to(dev)
            m_t = torch.from_numpy(tok.mask).to(dev)
            sm_t = torch.from_numpy(tok.slow_mask).to(dev)
            a_t = torch.tensor(aid, dtype=torch.long, device=dev)
            c_t = torch.tensor([ny, nx, 1.0 if is_clk else 0.0], dtype=torch.float32, device=dev)

            z_pred, z_aux, _ = self.predict_next_slots(
                z_t, a_t, slow_mask=sm_t, active_mask=m_t, click_coords=c_t, return_aux=True
            )

            disp_all_t = geodesic_angle(z_pred, z_t)
            uncert_all_t = geodesic_angle(z_pred, z_aux)

            slow_active_t = sm_t & m_t
            if slow_active_t.any():
                slow_disp = float(disp_all_t[slow_active_t].mean().item())
                epistemic = float(uncert_all_t[slow_active_t].mean().item())
            else:
                slow_disp = float(disp_all_t[m_t].mean().item())
                epistemic = float(uncert_all_t[m_t].mean().item())

        raw_score = float(slow_weight) * slow_disp + float(uncertainty_weight) * epistemic
        score = float(np.clip(math.tanh(raw_score / 0.65), 0.0, 1.0))

        if len(self._score_cache) > 2048:
            self._score_cache.clear()
        self._score_cache[cache_key] = score
        return score

    def attribute_upstream_trap_forks(
        self,
        trapped_traj_state_actions: Sequence[Tuple[str, ActionKey]],
        *,
        init_hash: Optional[str] = None,
        out_edges: Optional[Mapping[str, Mapping[ActionKey, str]]] = None,
        lookback_min: int = 2,
        lookback_max: int = 15,
        max_penalty: float = 0.30,
    ) -> List[Tuple[str, ActionKey, float]]:
        """
        Planner Method 2:
        Identifies upstream commitment fork(s) 2-15 steps before a Tarjan trapped SCC
        and returns a list of `(state_hash, action_key, soft_hazard_penalty)` with bounded
        soft penalty in `(0, max_penalty]`.

        SAFETY INVARIANT: NEVER hard-bans or penalizes `init_hash` exits.
        """
        traj = list(trapped_traj_state_actions)
        n = len(traj)
        if n < lookback_min:
            return []

        start_idx = max(0, n - int(lookback_max))
        end_idx = max(0, n - int(lookback_min) + 1)
        window = traj[start_idx:end_idx]
        if not window:
            return []

        results: List[Tuple[str, ActionKey, float]] = []
        seen_pairs: Set[Tuple[str, ActionKey]] = set()

        for offset, (sh, ak) in enumerate(reversed(window)):
            # Never ban or penalize init_hash exits!
            if init_hash is not None and sh == init_hash:
                continue
            if (sh, ak) in seen_pairs:
                continue

            steps_back = int(lookback_min) + offset
            # Identify true commitment forks (out-degree >= 2 in out_edges or fork_buffer)
            out_deg = 0
            if out_edges is not None:
                out_deg = len(out_edges.get(sh, {}))
            if out_deg < 2:
                out_deg = max(out_deg, len(self.fork_buffer._root_branches.get(sh, {})))

            is_fork = out_deg >= 2
            decay = math.exp(-0.18 * float(steps_back - lookback_min))
            base_pen = (0.28 if is_fork else 0.12) * decay
            # Incorporate Drift-JEPA action risk
            d_risk = self.drift_pool.estimate_drift_risk(ak)
            pen = float(np.clip(base_pen * (0.75 + 0.5 * d_risk), 0.02, float(max_penalty)))

            seen_pairs.add((sh, ak))
            results.append((sh, ak, pen))

        # Prioritize true branch forks first, then highest soft hazard penalty
        results.sort(key=lambda item: item[2], reverse=True)
        return results[:6]

    def compute_slot_click_influence(
        self,
        frame_nope: np.ndarray,
        *,
        state_hash: Optional[str] = None,
        copy: bool = True,
    ) -> np.ndarray:
        """
        Planner Method 3:
        Projects the Causal-JEPA sparse causal influence matrix M[i -> j] onto object
        bounding boxes in an `(H, W)` float32 spatial influence map in `[0.0, 1.0]`
        for guiding ACTION6 click medoids.
        """
        arr = np.asarray(frame_nope)
        if arr.ndim == 3:
            arr = arr[-1]
        h, w = int(arr.shape[0]), int(arr.shape[1])

        sh = state_hash or hash_grid_fast(arr)
        cache_key = (sh, self._causal_epoch)
        cached = self._click_infl_cache.get(cache_key)
        if cached is not None and cached.shape == (h, w):
            return cached.copy() if copy else cached

        infl_map = np.zeros((h, w), dtype=np.float32)
        if float(np.max(self.causal_influence_matrix)) <= 1e-6:
            return infl_map

        tok = self._get_cached_tokenization(arr, state_hash=sh, update_tracker=False)
        # Weight outgoing causal influence toward slow/dormant targets higher
        tgt_weights = np.where(tok.slow_mask, 1.5, 0.5).astype(np.float32)
        outgoing = self.causal_influence_matrix @ tgt_weights  # (K_slots,)
        max_out = float(np.max(outgoing))
        if max_out <= 1e-6:
            return infl_map

        outgoing_norm = outgoing / max_out
        for sinfo in tok.slots:
            val = float(outgoing_norm[sinfo.slot_id])
            if val <= 1e-4:
                continue
            y0, x0, y1, x1 = sinfo.bbox
            y0_c, y1_c = max(0, y0), min(h - 1, y1)
            x0_c, x1_c = max(0, x0), min(w - 1, x1)
            infl_map[y0_c : y1_c + 1, x0_c : x1_c + 1] = np.maximum(
                infl_map[y0_c : y1_c + 1, x0_c : x1_c + 1], val
            )

        if len(self._click_infl_cache) > 128:
            self._click_infl_cache.clear()
        self._click_infl_cache[cache_key] = infl_map
        return infl_map.copy() if copy else infl_map

    def query_upstream_causal_slots(
        self,
        frame_nope: np.ndarray,
        target_colors: Iterable[int],
        *,
        ego_colors: Optional[Iterable[int]] = None,
        exclude_slots: Optional[Set[int]] = None,
        wall_colors: Optional[Iterable[int]] = None,
        state_hash: Optional[str] = None,
        top_k: int = 3,
    ) -> List[Tuple[float, SlotInfo]]:
        """
        Queries upstream causal slots driving active target slots of `target_colors` via
        1-hop + 2-hop transitive causal leverage `L = (M + 0.45 * (M @ M))[:, T].sum(axis=1)`.
        Adds a small deterministic dormant/slow-slot fallback signal (`0.15` weight when
        `max(L) < 0.05`, excluding known `wall_colors`) so untested upstream switches remain
        discoverable when `M` is sparse.
        """
        k_lim = max(0, int(top_k))
        if k_lim <= 0:
            return []

        arr = np.asarray(frame_nope)
        if arr.ndim == 3:
            arr = arr[-1]
        sh = state_hash or hash_grid_fast(arr)
        ego_set: Set[int] = {int(c) for c in ego_colors} if ego_colors is not None else set()
        target_set: Set[int] = {int(c) for c in target_colors} if target_colors is not None else set()
        excl_set: Set[int] = {int(s) for s in exclude_slots} if exclude_slots is not None else set()
        wall_set: Set[int] = {int(c) for c in wall_colors} if wall_colors is not None else set()

        tok = self._get_cached_tokenization(
            arr, state_hash=sh, update_tracker=False, ego_colors=(ego_set or None)
        )
        if not tok.slots:
            return []

        target_ids = sorted(
            {s.slot_id for s in tok.slots if s.active and s.color in target_set}
        )
        target_id_set = set(target_ids)

        eligible: List[SlotInfo] = []
        for sinfo in tok.slots:
            if not sinfo.active:
                continue
            if sinfo.slot_id in target_id_set or sinfo.slot_id in excl_set:
                continue
            if sinfo.color in ego_set:
                continue
            if not ego_set and sinfo.is_fast:
                continue
            eligible.append(sinfo)

        if not eligible:
            return []

        M = np.nan_to_num(
            np.asarray(self.causal_influence_matrix, dtype=np.float64),
            nan=0.0,
            posinf=0.0,
            neginf=0.0,
        )
        M = np.clip(M, 0.0, 1.0)
        np.fill_diagonal(M, 0.0)

        if target_ids:
            M_trans = M + 0.45 * (M @ M)
            L_vec = M_trans[:, target_ids].sum(axis=1)
        else:
            L_vec = np.zeros(self.k_slots, dtype=np.float64)

        max_lev = max((float(L_vec[s.slot_id]) for s in eligible), default=0.0)
        use_sparse_fallback = max_lev < 0.05

        ranked: List[Tuple[float, SlotInfo]] = []
        for sinfo in eligible:
            lev = float(L_vec[sinfo.slot_id])
            if (
                use_sparse_fallback
                and bool(tok.slow_mask[sinfo.slot_id])
                and not sinfo.is_fast
                and sinfo.color not in wall_set
            ):
                # Deterministic compactness-ordered dormant/slow-slot fallback (~0.15)
                area_tie = 1.0 - 0.05 * min(1.0, math.log1p(max(1, int(sinfo.area))) / 8.0)
                lev += 0.15 * area_tie
            if lev > 0.0:
                ranked.append((lev, sinfo))

        ranked.sort(key=lambda item: (-item[0], item[1].area, item[1].slot_id))
        return ranked[:k_lim]

    @torch.no_grad()
    def score_target_slot_rollout(
        self,
        frame_nope: np.ndarray,
        action_seq: Sequence[ActionKey],
        target_slot_ids: Optional[Sequence[int]] = None,
        *,
        state_hash: Optional[str] = None,
    ) -> float:
        """
        Scores a multi-step action sequence (`<= 6` steps) via spherical rollout on S^{15}
        with Drift-JEPA recovery, measuring mean geodesic displacement on `target_slot_ids`
        (fallback: active slow slots, then active slots), scaled via `tanh(disp / 0.85)`
        and discounted by `1.0 - 0.5 * mean_drift_risk`.
        """
        seq = list(action_seq)[:6]
        if not seq:
            return 0.0

        arr = np.asarray(frame_nope)
        if arr.ndim == 3:
            arr = arr[-1]
        sh = state_hash or hash_grid_fast(arr)
        tok = self._get_cached_tokenization(arr, state_hash=sh, update_tracker=False)
        if not np.any(tok.mask):
            return 0.0

        dev = next(self.parameters()).device
        z0 = torch.from_numpy(tok.z).to(dev)
        sm = torch.from_numpy(tok.slow_mask).to(dev)
        am = torch.from_numpy(tok.mask).to(dev)

        traj = self.rollout(
            z0,
            seq,
            slow_mask=sm,
            active_mask=am,
            frame_shape=tok.frame_shape,
            apply_drift_recovery=True,
        )
        z_end = traj[-1]
        ang = geodesic_angle(z0, z_end)

        valid_targets: List[int] = []
        if target_slot_ids is not None:
            for sid in target_slot_ids:
                idx_s = int(sid)
                if 0 <= idx_s < self.k_slots and bool(tok.mask[idx_s]):
                    valid_targets.append(idx_s)

        if valid_targets:
            t_idx = torch.tensor(valid_targets, dtype=torch.long, device=dev)
            disp = float(ang[t_idx].mean().item())
        else:
            slow_act = sm & am
            if slow_act.any():
                disp = float(ang[slow_act].mean().item())
            else:
                disp = float(ang[am].mean().item())

        risks = [
            float(self.drift_pool.estimate_drift_risk(ak, horizon=step_i + 1))
            for step_i, ak in enumerate(seq)
        ]
        mean_drift_risk = float(np.mean(risks)) if risks else 0.0
        score = math.tanh(max(0.0, disp) / 0.85) * (1.0 - 0.5 * mean_drift_risk)
        return float(np.clip(score, 0.0, 1.0))

    # ------------------------------------------------------------------
    # Diagnostics & Checkpoint Persistence
    # ------------------------------------------------------------------

    def get_confidence_weight(self) -> float:
        """
        Empirically calibrated, loss-gated confidence weight in [0, 1]:
          - Pretrained checkpoints (`loaded_from_checkpoint=True`) wait for brief in-game
            warmup (`steps_observed >= 48`, `forks >= 16`) so zero-shot domain shift never
            scrambles fast Level-1 corridor exploration, then ramp smoothly up to `0.14`
            weighted by empirical in-game geodesic accuracy (`last_theta_rad < 0.28`).
          - Cold-start online sidecars wait for `online_updates >= 10`, `forks >= 24`, and
            `last_theta_rad < 0.30`, capped conservatively at `0.10` as a bounded tie-breaker.
        """
        if self.loaded_from_checkpoint:
            if self.num_steps_observed < 48 or self.fork_buffer.num_forks < 16:
                return 0.0
            pred_quality = max(0.0, 1.0 - float(self.drift_pool.last_theta_rad) / 0.28)
            ramp = min(1.0, float(self.fork_buffer.num_forks) / 48.0)
            return float(np.clip(0.14 * ramp * pred_quality, 0.0, 0.14))
        if self.num_online_updates < 10 or self.fork_buffer.num_forks < 24:
            return 0.0
        pred_quality = max(0.0, 1.0 - float(self.drift_pool.last_theta_rad) / 0.30)
        ramp = min(1.0, float(self.fork_buffer.num_forks) / 64.0)
        return float(np.clip(0.10 * ramp * pred_quality, 0.0, 0.10))

    def get_diagnostics(self) -> Dict[str, Any]:
        avg_ms = (
            self._total_step_ms / float(max(1, self.num_steps_observed))
            if self.num_steps_observed > 0
            else 0.0
        )
        return {
            "backbone_mode": self.backbone_mode,
            "device": str(next(self.parameters()).device),
            "trainable_params": int(self.count_trainable_params()),
            "total_params": int(self.count_total_params()),
            "steps_observed": int(self.num_steps_observed),
            "online_updates": int(self.num_online_updates),
            "loaded_from_checkpoint": bool(self.loaded_from_checkpoint),
            "forks_total": int(self.fork_buffer.num_forks),
            "forks_branch": int(self.fork_buffer.num_branch_forks),
            "forks_action7_undo": int(self.fork_buffer.num_undo_forks),
            "forks_reset": int(self.fork_buffer.num_reset_forks),
            "forks_offline": int(self.fork_buffer.num_offline_forks),
            "last_loss": round(float(self.last_loss), 6),
            "last_fork_loss": round(float(self.last_fork_loss), 6),
            "last_svreg_loss": round(float(self.last_svreg_loss), 6),
            "last_sigreg_loss": round(float(self.last_sigreg_loss), 6),
            "last_cjepa_loss": round(float(self.last_cjepa_loss), 6),
            "max_radial_drift": float(self.max_radial_drift),
            "last_geodesic_drift_rad": round(float(self.drift_pool.last_theta_rad), 6),
            "last_drift_risk": round(float(self.last_drift_risk), 6),
            "last_jepa_shift_score": round(float(self.last_jepa_shift_score), 6),
            "causal_influence_nnz": int(np.sum(self.causal_influence_matrix > 0.02)),
            "avg_step_ms": round(float(avg_ms), 4),
            "vljepa_gate_enabled": bool(self.vljepa_gate is not None),
            "vljepa_tau_wake": (
                round(float(self.vljepa_gate.tau_wake.item()), 4)
                if self.vljepa_gate is not None
                else None
            ),
        }

    def save_checkpoint(self, path: Union[str, Path]) -> str:
        out_path = Path(path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        sd = {k: v.detach().cpu().contiguous() for k, v in self.state_dict().items()}
        meta = {
            "kind": "SphericalForkJEPASidecar",
            "k_slots": str(self.k_slots),
            "d_slot": str(self.d_slot),
            "num_actions": str(self.num_actions),
            "backbone_mode": self.backbone_mode,
            "slow_gate_init": f"{self.slow_gate_init:.6f}",
            "fast_gate_init": f"{self.fast_gate_init:.6f}",
            "variance_floor": f"{self.variance_floor:.6f}",
            "has_vljepa_gate": "1" if self.vljepa_gate is not None else "0",
        }
        if str(out_path).endswith(".safetensors") and _HAS_SAFETENSORS and _safetensors_save_file is not None:
            _safetensors_save_file(sd, str(out_path), metadata=meta)
        else:
            torch.save({"state_dict": sd, "metadata": meta}, str(out_path))
        return str(out_path)

    @classmethod
    def load_checkpoint(
        cls,
        path: Union[str, Path],
        map_location: Union[str, torch.device] = "cpu",
        *,
        enable_vljepa_gate: bool = False,
    ) -> "SphericalForkJEPASidecar":
        p = Path(path)
        if str(p).endswith(".safetensors") and _HAS_SAFETENSORS and _safetensors_load_file is not None:
            sd = _safetensors_load_file(str(p), device="cpu")
            meta: Dict[str, Any] = {}
        else:
            payload = torch.load(str(p), map_location="cpu", weights_only=True)
            sd = payload["state_dict"] if isinstance(payload, dict) and "state_dict" in payload else payload
            meta = payload.get("metadata", {}) if isinstance(payload, dict) else {}

        # Split optional embedded VLJEPACallosalGate weights
        gate_sd = {k[len("vljepa_gate.") :]: v for k, v in sd.items() if k.startswith("vljepa_gate.")}
        core_sd = {k: v for k, v in sd.items() if not k.startswith("vljepa_gate.")}

        # Auto-detect architecture from tensor shapes / metadata
        backbone_mode = str(meta.get("backbone_mode", "wide" if "wide_in.weight" in core_sd else "online"))
        k_slots = int(
            meta.get(
                "k_slots",
                core_sd["slow_gate_logits"].shape[0] if "slow_gate_logits" in core_sd else 16,
            )
        )
        d_slot = int(
            meta.get(
                "d_slot",
                core_sd["mask_token"].shape[0] if "mask_token" in core_sd else 16,
            )
        )
        num_actions = int(
            meta.get(
                "num_actions",
                core_sd["action_emb.weight"].shape[0] if "action_emb.weight" in core_sd else 8,
            )
        )

        sidecar = cls(
            k_slots=k_slots,
            d_slot=d_slot,
            num_actions=num_actions,
            backbone_mode=backbone_mode,
            slow_gate_init=float(meta.get("slow_gate_init", 0.1)),
            fast_gate_init=float(meta.get("fast_gate_init", 0.9)),
            variance_floor=float(meta.get("variance_floor", 0.15)),
            enable_vljepa_gate=bool(enable_vljepa_gate or gate_sd),
        )
        sidecar.load_state_dict(core_sd, strict=False)
        if gate_sd:
            fc1_w = gate_sd.get("fc1.weight")
            h_dim = int(fc1_w.shape[0]) if fc1_w is not None else 256
            f_dim = int(fc1_w.shape[1]) if fc1_w is not None else 64
            gate = VLJEPACallosalGate(feature_dim=f_dim, hidden_dim=h_dim)
            gate.load_state_dict(gate_sd, strict=True)
            sidecar.vljepa_gate = gate
        sidecar.loaded_from_checkpoint = True
        if str(map_location) != "cpu":
            sidecar = sidecar.to(map_location)
        if sidecar.backbone_mode == "wide":
            sidecar.configure_online_adaptation(
                freeze_wide_backbone=True,
                lr=1e-4,
                online_update_every=64,
            )
        else:
            sidecar._rebuild_online_optimizer()
        sidecar.eval()
        return sidecar


# ============================================================================
# 6. Offline Curriculum Training Helper (for Phase 3 Notebook)
# ============================================================================


def _coerce_fork_item_to_pair(
    item: Any,
    tokenizer: ObjectSlotTokenizer,
) -> Optional[ForkPair]:
    """
    Converts a `ForkCurriculumPair` dataclass, dict, or `ForkPair` into a tokenized `ForkPair`.
    Supports:
      - `ForkPair` (returned directly),
      - `ForkCurriculumPair` / dict with `root_frame`, `actions_a`, `frames_a`, `actions_b`, `frames_b`,
      - 1-step dict with `root_frame`, `action_a`, `next_frame_a`, `action_b`, `next_frame_b`.
    """
    if isinstance(item, ForkPair):
        return item

    def _get(obj: Any, key: str, default: Any = None) -> Any:
        if isinstance(obj, Mapping):
            return obj.get(key, default)
        return getattr(obj, key, default)

    root_frame = _get(item, "root_frame")
    if root_frame is None:
        frames_a = _get(item, "frames_a")
        if frames_a is not None and len(frames_a) > 0:
            root_frame = frames_a[0]
    if root_frame is None:
        return None

    root_arr = np.asarray(root_frame, dtype=np.int32)
    tokenizer.reset()
    tok_root = tokenizer.tokenize(root_arr, update_tracker=True)

    actions_a = _get(item, "actions_a")
    frames_a = _get(item, "frames_a")
    actions_b = _get(item, "actions_b")
    frames_b = _get(item, "frames_b")

    if actions_a is not None and frames_a is not None and actions_b is not None and frames_b is not None:
        # Multi-step cloned-state curriculum pair
        # frames_a may have length H+1 (starting with root) or length H (post-action frames)
        if len(frames_a) == len(actions_a) + 1:
            post_a = frames_a[1:]
        else:
            post_a = frames_a
        if len(frames_b) == len(actions_b) + 1:
            post_b = frames_b[1:]
        else:
            post_b = frames_b

        if len(post_a) == 0 or len(post_b) == 0 or len(actions_a) == 0 or len(actions_b) == 0:
            return None

        # Roll branch A from cloned root tracker
        saved_slots = dict(tokenizer._tracked_slots)
        saved_step = tokenizer._step_counter
        z_seq_a: List[np.ndarray] = []
        tok_next_a = None
        for fi, fr in enumerate(post_a):
            tk = tokenizer.tokenize(np.asarray(fr, dtype=np.int32), update_tracker=True)
            if fi == 0:
                tok_next_a = tk
            z_seq_a.append(tk.z.copy())

        # Restore exact root tracker state before rolling branch B
        tokenizer._tracked_slots = dict(saved_slots)
        tokenizer._step_counter = saved_step
        z_seq_b: List[np.ndarray] = []
        tok_next_b = None
        for fi, fr in enumerate(post_b):
            tk = tokenizer.tokenize(np.asarray(fr, dtype=np.int32), update_tracker=True)
            if fi == 0:
                tok_next_b = tk
            z_seq_b.append(tk.z.copy())

        assert tok_next_a is not None and tok_next_b is not None
        h_len = min(len(actions_a), len(actions_b), len(z_seq_a), len(z_seq_b))
        return ForkPair(
            root_hash=hash_grid_fast(root_arr),
            z_root=tok_root.z.copy(),
            mask_root=tok_root.mask.copy(),
            slow_mask_root=tok_root.slow_mask.copy(),
            action_a=actions_a[0],
            z_next_a=tok_next_a.z.copy(),
            mask_next_a=tok_next_a.mask.copy(),
            action_b=actions_b[0],
            z_next_b=tok_next_b.z.copy(),
            mask_next_b=tok_next_b.mask.copy(),
            source=str(_get(item, "source_tag", "offline_curriculum")),
            frame_shape=tok_root.frame_shape,
            horizon=h_len,
            actions_seq_a=list(actions_a[:h_len]),
            z_seq_a=z_seq_a[:h_len],
            actions_seq_b=list(actions_b[:h_len]),
            z_seq_b=z_seq_b[:h_len],
        )

    # Fallback: 1-step fork dict
    act_a = _get(item, "action_a")
    nf_a = _get(item, "next_frame_a")
    act_b = _get(item, "action_b")
    nf_b = _get(item, "next_frame_b")
    if act_a is None or nf_a is None or act_b is None or nf_b is None:
        return None
    saved_slots = dict(tokenizer._tracked_slots)
    saved_step = tokenizer._step_counter
    tok_a = tokenizer.tokenize(np.asarray(nf_a, dtype=np.int32), update_tracker=True)
    tokenizer._tracked_slots = dict(saved_slots)
    tokenizer._step_counter = saved_step
    tok_b = tokenizer.tokenize(np.asarray(nf_b, dtype=np.int32), update_tracker=True)
    return ForkPair(
        root_hash=hash_grid_fast(root_arr),
        z_root=tok_root.z.copy(),
        mask_root=tok_root.mask.copy(),
        slow_mask_root=tok_root.slow_mask.copy(),
        action_a=act_a,
        z_next_a=tok_a.z.copy(),
        mask_next_a=tok_a.mask.copy(),
        action_b=act_b,
        z_next_b=tok_b.z.copy(),
        mask_next_b=tok_b.mask.copy(),
        source="offline_curriculum",
        frame_shape=tok_root.frame_shape,
        horizon=1,
    )


def train_offline_fork_pairs(
    fork_pairs: Sequence[Any],
    sidecar: Optional[SphericalForkJEPASidecar] = None,
    *,
    backbone_mode: str = "wide",
    epochs: int = 5,
    batch_size: int = 32,
    lr: float = 3e-4,
    device: Optional[Union[str, torch.device]] = None,
    save_path: Optional[Union[str, Path]] = None,
    seed: int = 2026,
    max_pairs: Optional[int] = None,
    callosal_gate: Optional[VLJEPACallosalGate] = None,
    callosal_shift_targets: Optional[Sequence[float]] = None,
    gate_save_path: Optional[Union[str, Path]] = None,
    conformal_alpha: float = 0.10,
) -> Dict[str, Any]:
    """
    Offline Phase-3 training helper for `SphericalForkJEPASidecar` (supports both `"online"` <=64K
    and `"wide"` ~5M backbones) and optional `VLJEPACallosalGate` distillation + conformal calibration.

    Accepts `ForkCurriculumPair` objects from `darksnail.synthetic_pomdp_curriculum.generate_fork_curriculum`,
    `ForkPair` instances, or compatible dicts.
    """
    dev = (
        torch.device(device)
        if device is not None
        else torch.device("cuda" if torch.cuda.is_available() else "cpu")
    )
    if sidecar is None:
        sidecar = SphericalForkJEPASidecar(
            backbone_mode=backbone_mode,
            lr=lr,
            seed=seed,
            enable_vljepa_gate=(callosal_gate is not None),
        )
    sidecar = sidecar.to(dev)
    # Ensure full backbone is unfrozen for offline pretraining (excluding optional vljepa_gate)
    gate_ids_off = (
        {id(p) for p in sidecar.vljepa_gate.parameters()}
        if sidecar.vljepa_gate is not None
        else set()
    )
    offline_params = []
    for p in sidecar.parameters():
        if id(p) not in gate_ids_off:
            p.requires_grad_(True)
            offline_params.append(p)

    raw_items = list(fork_pairs[:max_pairs]) if max_pairs is not None else list(fork_pairs)
    tok = ObjectSlotTokenizer(k_slots=sidecar.k_slots, d_slot=sidecar.d_slot)
    tokenized: List[ForkPair] = []
    for item in raw_items:
        fp = _coerce_fork_item_to_pair(item, tok)
        if fp is not None:
            tokenized.append(fp)

    if not tokenized:
        raise ValueError("train_offline_fork_pairs received zero valid fork pairs.")

    n_epochs = max(1, int(epochs))
    opt = torch.optim.AdamW(offline_params, lr=float(lr), weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        opt, T_max=n_epochs, eta_min=float(lr) * 0.05
    )
    rng = np.random.RandomState(int(seed))
    epoch_losses: List[Dict[str, float]] = []
    best_loss: float = float("inf")
    best_epoch: int = 1
    best_state_dict: Optional[Dict[str, torch.Tensor]] = None

    sidecar.train()
    for ep in range(n_epochs):
        order = rng.permutation(len(tokenized))
        ep_tot = ep_fork = ep_sv = ep_sig = ep_cj = ep_drift = 0.0
        n_batches = 0

        for start in range(0, len(tokenized), max(1, int(batch_size))):
            batch = [tokenized[int(i)] for i in order[start : start + int(batch_size)]]
            opt.zero_grad(set_to_none=True)

            z_r = torch.from_numpy(np.stack([f.z_root for f in batch])).to(dev)
            m_r = torch.from_numpy(np.stack([f.mask_root for f in batch])).to(dev)
            sm_r = torch.from_numpy(np.stack([f.slow_mask_root for f in batch])).to(dev)
            z_a = torch.from_numpy(np.stack([f.z_next_a for f in batch])).to(dev)
            z_b = torch.from_numpy(np.stack([f.z_next_b for f in batch])).to(dev)
            m_ab = torch.from_numpy(
                np.stack([f.mask_root | f.mask_next_a | f.mask_next_b for f in batch])
            ).to(dev)

            a1_ids, c1_list, a2_ids, c2_list = [], [], [], []
            for f in batch:
                id1, (ny1, nx1), ic1 = parse_action_key(f.action_a, f.frame_shape)
                id2, (ny2, nx2), ic2 = parse_action_key(f.action_b, f.frame_shape)
                a1_ids.append(id1)
                c1_list.append([ny1, nx1, 1.0 if ic1 else 0.0])
                a2_ids.append(id2)
                c2_list.append([ny2, nx2, 1.0 if ic2 else 0.0])

            a1_t = torch.tensor(a1_ids, dtype=torch.long, device=dev)
            c1_t = torch.tensor(c1_list, dtype=torch.float32, device=dev)
            a2_t = torch.tensor(a2_ids, dtype=torch.long, device=dev)
            c2_t = torch.tensor(c2_list, dtype=torch.float32, device=dev)

            z_hat_a, z_aux_a, _ = sidecar.predict_next_slots(
                z_r, a1_t, slow_mask=sm_r, active_mask=m_r, click_coords=c1_t, return_aux=True
            )
            z_hat_b, z_aux_b, _ = sidecar.predict_next_slots(
                z_r, a2_t, slow_mask=sm_r, active_mask=m_r, click_coords=c2_t, return_aux=True
            )

            l_fork = compute_fork_difference_loss(z_hat_a, z_hat_b, z_a, z_b, mask=m_ab)
            l_fork_aux = compute_fork_difference_loss(z_aux_a, z_aux_b, z_a, z_b, mask=m_ab)

            m_f = m_ab.to(dtype=torch.float32)
            denom = m_f.sum().clamp(min=1.0)
            l_geo = (
                ((1.0 - (z_hat_a * z_a).sum(dim=-1)) * m_f).sum() / denom
                + ((1.0 - (z_hat_b * z_b).sum(dim=-1)) * m_f).sum() / denom
            ) * 0.25

            l_sv, _ = compute_slow_svreg_loss(
                z_hat_a,
                z_r,
                sm_r,
                active_mask=m_r,
                variance_floor=sidecar.variance_floor,
                proj_directions=sidecar.svreg_proj_bank,
            )
            l_sig = compute_lewm_sigreg_loss(
                torch.cat([z_hat_a, z_hat_b], dim=0),
                mask=torch.cat([m_r, m_r], dim=0),
                proj_directions=sidecar.svreg_proj_bank,
            )

            # Causal-JEPA object-slot masking loss on branch A
            bsz_cur = z_r.shape[0]
            tgt_m = torch.zeros((bsz_cur, sidecar.k_slots), dtype=torch.bool, device=dev)
            for bi in range(bsz_cur):
                pool = torch.nonzero(m_ab[bi], as_tuple=False).flatten()
                if pool.numel() > 0:
                    tgt_m[bi, pool[int(rng.randint(0, int(pool.numel())))]] = True
            true_delta_a = z_a - z_r
            d_mag = torch.linalg.vector_norm(true_delta_a, dim=-1, keepdim=True).clamp(max=1.0)
            src_act = torch.cat([d_mag, torch.zeros_like(d_mag)], dim=-1)
            delta_hat, attn_w = sidecar.predict_masked_slot_deltas(
                z_r, a1_t, tgt_m, active_mask=m_ab, source_activity=src_act, click_coords=c1_t
            )
            tm_f = tgt_m.to(dtype=torch.float32)
            l_cj = ((delta_hat - true_delta_a).pow(2).sum(dim=-1) * tm_f).sum() / tm_f.sum().clamp(min=1.0)
            l_cj = l_cj + 0.02 * attn_w.abs().mean()

            # Drift-JEPA multi-step AR recovery loss on pairs with horizon >= 2
            l_drift = torch.zeros((), dtype=torch.float32, device=dev)
            ms_indices = [
                bi
                for bi, f in enumerate(batch)
                if f.horizon >= 2 and f.actions_seq_a is not None and f.z_seq_a is not None
            ]
            if ms_indices:
                z_ar = z_hat_a[ms_indices]
                m_ms = m_r[ms_indices]
                sm_ms = sm_r[ms_indices]
                a2_ms, c2_ms, z_tgt2 = [], [], []
                for bi in ms_indices:
                    f = batch[bi]
                    id_n, (ny_n, nx_n), ic_n = parse_action_key(f.actions_seq_a[1], f.frame_shape)
                    a2_ms.append(id_n)
                    c2_ms.append([ny_n, nx_n, 1.0 if ic_n else 0.0])
                    z_tgt2.append(f.z_seq_a[1])
                z_ar2 = sidecar.predict_next_slots(
                    z_ar,
                    torch.tensor(a2_ms, dtype=torch.long, device=dev),
                    slow_mask=sm_ms,
                    active_mask=m_ms,
                    click_coords=torch.tensor(c2_ms, dtype=torch.float32, device=dev),
                    apply_drift_recovery=True,
                    drift_horizon=2.0,
                )
                z_t2 = torch.from_numpy(np.stack(z_tgt2)).to(dev)
                m_ms_f = m_ms.to(dtype=torch.float32)
                l_drift = ((1.0 - (z_ar2 * z_t2).sum(dim=-1)) * m_ms_f).sum() / m_ms_f.sum().clamp(min=1.0)

            loss = l_fork + 0.25 * l_fork_aux + l_geo + 0.30 * l_sv + 0.15 * l_sig + 0.35 * l_cj + 0.25 * l_drift
            loss.backward()
            torch.nn.utils.clip_grad_norm_(sidecar.parameters(), max_norm=2.0)
            opt.step()

            ep_tot += float(loss.item())
            ep_fork += float(l_fork.item())
            ep_sv += float(l_sv.item())
            ep_sig += float(l_sig.item())
            ep_cj += float(l_cj.item())
            ep_drift += float(l_drift.item())
            n_batches += 1

        inv_b = 1.0 / float(max(1, n_batches))
        ep_mean_loss = ep_tot * inv_b
        ep_lr = float(opt.param_groups[0]["lr"])
        epoch_losses.append(
            {
                "epoch": ep + 1,
                "lr": ep_lr,
                "loss": ep_mean_loss,
                "fork_loss": ep_fork * inv_b,
                "svreg_loss": ep_sv * inv_b,
                "sigreg_loss": ep_sig * inv_b,
                "cjepa_loss": ep_cj * inv_b,
                "drift_loss": ep_drift * inv_b,
            }
        )
        if ep_mean_loss < best_loss:
            best_loss = ep_mean_loss
            best_epoch = ep + 1
            best_state_dict = {
                k: v.detach().cpu().clone() for k, v in sidecar.state_dict().items()
            }
        scheduler.step()

    if best_state_dict is not None:
        sidecar.load_state_dict(
            {k: v.to(dev) for k, v in best_state_dict.items()}, strict=True
        )
    sidecar.eval()
    sidecar.loaded_from_checkpoint = True

    # Measure exact spherical norm conservation after training
    with torch.no_grad():
        sample_z = torch.from_numpy(tokenized[0].z_root).to(dev)
        roll_actions = tokenized[0].actions_seq_a or [tokenized[0].action_a] * 4
        roll_traj = sidecar.rollout(sample_z, roll_actions, frame_shape=tokenized[0].frame_shape)
        max_rad_drift = float(
            torch.abs(torch.linalg.vector_norm(roll_traj, dim=-1) - 1.0).max().item()
        )
        sidecar.max_radial_drift = max_rad_drift

    # Optional VLJEPACallosalGate distillation & split-conformal calibration
    gate_metrics: Dict[str, Any] = {}
    if callosal_gate is not None:
        callosal_gate = callosal_gate.to(dev)
        feats: List[np.ndarray] = []
        targets: List[float] = []
        with torch.no_grad():
            for idx_f, fp in enumerate(tokenized):
                z_r_t = torch.from_numpy(fp.z_root).to(dev)
                aid, (ny, nx), ic = parse_action_key(fp.action_a, fp.frame_shape)
                z_pr = sidecar.predict_next_slots(
                    z_r_t,
                    torch.tensor(aid, dtype=torch.long, device=dev),
                    slow_mask=torch.from_numpy(fp.slow_mask_root).to(dev),
                    active_mask=torch.from_numpy(fp.mask_root).to(dev),
                    click_coords=torch.tensor([ny, nx, 1.0 if ic else 0.0], dtype=torch.float32, device=dev),
                ).cpu().numpy()
                f64 = VLJEPACallosalGate.extract_transition_features(
                    fp.z_root,
                    fp.z_next_a,
                    fp.action_a,
                    mask_prev=fp.mask_root,
                    mask_next=fp.mask_next_a,
                    slow_mask=fp.slow_mask_root,
                    z_pred=z_pr,
                    frame_shape=fp.frame_shape,
                )
                feats.append(f64)
                if callosal_shift_targets is not None and idx_f < len(callosal_shift_targets):
                    targets.append(float(np.clip(callosal_shift_targets[idx_f], 0.0, 1.0)))
                else:
                    # Self-supervised proxy: slow-slot prediction surprise
                    sm = fp.slow_mask_root & (fp.mask_root | fp.mask_next_a)
                    if np.any(sm):
                        ang = np.arccos(np.clip(np.sum(z_pr[sm] * fp.z_next_a[sm], axis=-1), -1.0, 1.0))
                        targets.append(float(np.clip(math.tanh(float(np.mean(ang)) / 0.6), 0.0, 1.0)))
                    else:
                        targets.append(0.0)

        x_all = torch.from_numpy(np.stack(feats)).to(dev)
        y_all = torch.tensor(targets, dtype=torch.float32, device=dev)
        n_cal = max(1, len(feats) // 5)
        x_tr, y_tr = x_all[:-n_cal], y_all[:-n_cal]
        x_cal, y_cal = x_all[-n_cal:], y_all[-n_cal:]
        if x_tr.shape[0] == 0:
            x_tr, y_tr = x_all, y_all

        g_opt = torch.optim.AdamW(callosal_gate.parameters(), lr=1e-3, weight_decay=1e-4)
        callosal_gate.train()
        gate_loss_final = 0.0
        for _ in range(max(3, int(epochs) * 2)):
            g_opt.zero_grad(set_to_none=True)
            preds = callosal_gate(x_tr)
            gl = F.binary_cross_entropy(preds.clamp(1e-6, 1.0 - 1e-6), y_tr)
            gl.backward()
            g_opt.step()
            gate_loss_final = float(gl.item())

        callosal_gate.eval()
        with torch.no_grad():
            cal_preds = callosal_gate(x_cal).cpu().numpy()
        cal_labels = (y_cal.cpu().numpy() >= 0.5).astype(np.int32)
        tau = callosal_gate.calibrate_conformal_threshold(
            cal_preds.tolist(), cal_labels.tolist(), alpha=conformal_alpha
        )
        sidecar.attach_vljepa_gate(callosal_gate)
        gate_metrics = {
            "gate_trainable_params": int(callosal_gate.count_trainable_params()),
            "gate_final_bce": gate_loss_final,
            "tau_wake": float(tau),
        }
        if gate_save_path is not None:
            gate_metrics["gate_checkpoint_path"] = callosal_gate.save_checkpoint(gate_save_path)

    saved_to: Optional[str] = None
    if save_path is not None:
        saved_to = sidecar.save_checkpoint(save_path)

    return {
        "sidecar": sidecar,
        "callosal_gate": callosal_gate,
        "num_fork_pairs": len(tokenized),
        "backbone_mode": sidecar.backbone_mode,
        "trainable_params": int(sidecar.count_trainable_params()),
        "max_radial_drift": max_rad_drift,
        "epoch_history": epoch_losses,
        "final_loss": epoch_losses[-1]["loss"],
        "best_epoch": int(best_epoch),
        "best_loss": float(best_loss),
        "checkpoint_path": saved_to,
        "gate_metrics": gate_metrics,
    }


__all__ = [
    "ActionKey",
    "SlotInfo",
    "SlotTokenization",
    "ObjectSlotTokenizer",
    "ForkPair",
    "TransitionSample",
    "ForkExperienceBuffer",
    "DriftEvent",
    "DriftRecoveryPool",
    "VLJEPACallosalGate",
    "SphericalForkJEPASidecar",
    "normalize_to_sphere",
    "make_skew_from_factors",
    "cayley_rank2_action",
    "cayley_so_action",
    "geodesic_angle",
    "rank2_spherical_tangent_recovery",
    "compute_fork_difference_loss",
    "compute_slow_svreg_loss",
    "compute_lewm_sigreg_loss",
    "train_offline_fork_pairs",
]
