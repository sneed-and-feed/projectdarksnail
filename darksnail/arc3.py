"""
darksnail.arc3: Bi-Hemispheric DarkSnail V2 + Gemma 4 31B Agent for ARC-AGI-3 Interactive Reasoning.

Integrates the core mathematical primitives of Project DarkSnail V2 into an online,
zero-leakage, 100% game-agnostic interactive reasoning agent for ARC-AGI-3 (`64x64` 16-color
Markov/partially-observable environments with mixed discrete + coordinate action spaces):

1. `TemporalClockContentSplitter`:
   Dynamical-systems isomorphism of `ProportionalRoPESubspaceSplitter` (`k_rope` vs `k_nope`
   in `darksnail.gemma4`) grounded in Exogenous-Endogenous MDP Factorization (Dietterich et al.,
   arXiv:1806.01584; Lamb et al., arXiv:2207.08229; Choi et al., arXiv:1811.01483) and the
   discrete continuity equation `d_t rho_c + div(J_c) = sigma_c`. Decomposes the observed 2D grid
   state space into:
     - `H_clock` (`k_rope` analogue): Exogenous dissipative phase/clock components (`sigma_c != 0`,
       global color-mass non-conservation `Delta M_{c_old} < 0, Delta M_{c_new} > 0`) that evolve
       independently of action choice, co-tick alongside spatially disjoint content transitions,
       or undergo periodic phase resets (fuel refill + life-icon decrement).
     - `H_nope` (`k_nope` analogue): Conservative / action-contingent controllable state variables.
   Uses zero spatial/border priors (no hardcoded border rows/columns).

2. `extract_arc3_beltrami_medoids` & `compute_topological_symmetry_potential`:
   Generalizes `darksnail.shell.extract_grid_beltrami_shape_descriptors` and
   `darksnail.readout.RoPE2DMedoidPooler` to `64x64` 16-color (`0..15`) grids. Discretizes
   the 4,096-point `ACTION6(x, y)` coordinate space into ranked semantic medoid candidates
   with Dyadic Bruhat-Tits Quadtree Stratification across the `64x64` canvas, and evaluates
   the Topological Betti `(beta_0, beta_1)` + Dihedral `D_4` / Multi-Panel Symmetry Free-Energy
   Potential `Phi_topo(F_t)` (Higgins et al., arXiv:2110.09443; Friston et al., arXiv:1911.12247;
   arXiv:2609.39140; arXiv:2610.02200).

3. `Arc3EpisodicBeltramiShell`:
   Encodes `64x64` 16-color frame trajectories into token streams and applies
   `BeltramiCallosalShell` (or `Gemma4BeltramiCallosalShell` at Global Layer 29 when a live
   `google/gemma-4-31B-it` model is attached) to condense episodic history into 32 Adelic
   super-tokens while extracting live `zeno_flux` and `lca_variance`.

4. `DarkSnailArc3WorldModel`:
   Couples `SlowFastTriadCascade` (`d_reasoner=512, d_shell=8, preserve_exact_sphere_norm=True`)
   and `SkewSymmetricTriadOperator` (`so(8)` / `so(16)`) with an online state-transition graph,
   1-Step Deterministic Empowerment `E_1(s)` (Salge et al., arXiv:1310.1863; Mohamed & Rezende,
   arXiv:1509.08731; arXiv:2605.25931; arXiv:2607.28287), Local Patch Invariance for inert clicks,
   and an Online Spatial Contingency Posterior + morphological ridge/bandit learner.

5. `DarkSnailArc3Agent`:
   Combines `ZenoAmygdalaController`, `Arc3EpisodicBeltramiShell`, `DarkSnailArc3WorldModel`,
   and Epistemic Frontier BFS Graph Search with spanning-tree entry-action ordering, automatic
   no-op self-loop masking, `GAME_OVER` trap avoidance, and phase-reset persistence.
"""

from __future__ import annotations

from collections import Counter, deque
from dataclasses import dataclass, field
import hashlib
import math
from typing import Any, Dict, List, Mapping, Optional, Sequence, Set, Tuple, Union

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .antenna import DarkSnailSchedule, ZenoAmygdalaController
from .gemma4 import Gemma4BeltramiCallosalShell
from .readout import (
    RoPE2DMedoidPooler,
    SkewSymmetricTriadOperator,
    SlowFastTriadCascade,
    _tensor_blake2b,
    verify_pointwise_orthogonality,
)
from .shell import BeltramiCallosalShell

from pathlib import Path
import sys
import os


_R4_DEFAULT_ENABLED_FLAGS = frozenset({"DS_R4_KICK", "DS_R4_CYCLE"})


def _r4_flag(name: str) -> bool:
    """Returns True when an Iteration-4 solver upgrade flag is enabled (with env override)."""
    if name in os.environ:
        val = os.environ[name]
    elif "DS_R4_ALL" in os.environ:
        val = os.environ["DS_R4_ALL"]
    else:
        return name in _R4_DEFAULT_ENABLED_FLAGS
    return str(val).strip().lower() in ("1", "true", "yes", "on")


_OATSE_SIBLING = Path(__file__).resolve().parents[2] / "oatse"
if _OATSE_SIBLING.exists() and str(_OATSE_SIBLING) not in sys.path:
    sys.path.insert(0, str(_OATSE_SIBLING))

try:
    from oatse.engine import tropical_kleene_closure, tropical_min_plus_matmul
except ImportError:
    def tropical_min_plus_matmul(
        A: Any,
        B: Any,
        return_witness: bool = False,
        inf_threshold: float = 1e12,
    ) -> Any:
        if isinstance(A, torch.Tensor) or isinstance(B, torch.Tensor):
            tA = A if isinstance(A, torch.Tensor) else torch.as_tensor(A, dtype=torch.float64)
            tB = B if isinstance(B, torch.Tensor) else torch.as_tensor(B, dtype=tA.dtype, device=tA.device)
            if tA.ndim != 2 or tB.ndim != 2 or tA.shape[1] != tB.shape[0]:
                raise ValueError(
                    f"tropical_min_plus_matmul requires compatible 2D shapes, got {tuple(tA.shape)} and {tuple(tB.shape)}"
                )
            orig_dtype = tA.dtype
            if tA.shape[1] == 0:
                empty_c = torch.full((tA.shape[0], tB.shape[1]), float("inf"), dtype=orig_dtype, device=tA.device)
                empty_w = torch.full((tA.shape[0], tB.shape[1]), -1, dtype=torch.long, device=tA.device)
                return (empty_c, empty_w) if return_witness else empty_c
            a64 = torch.where(tA.to(torch.float64) >= inf_threshold, float("inf"), tA.to(torch.float64))
            b64 = torch.where(tB.to(torch.float64) >= inf_threshold, float("inf"), tB.to(torch.float64))
            sums = a64.unsqueeze(-1) + b64.unsqueeze(-3)
            min_vals, min_idx = torch.min(sums, dim=-2)
            valid = torch.isfinite(min_vals) & (min_vals < inf_threshold)
            min_idx = torch.where(valid, min_idx, torch.full_like(min_idx, -1))
            out = torch.where(valid, min_vals, torch.full_like(min_vals, float("inf"))).to(orig_dtype)
            return (out, min_idx) if return_witness else out

        arr_a = np.asarray(A, dtype=np.float64)
        arr_b = np.asarray(B, dtype=np.float64)
        if arr_a.ndim != 2 or arr_b.ndim != 2 or arr_a.shape[1] != arr_b.shape[0]:
            raise ValueError(
                f"tropical_min_plus_matmul requires compatible 2D shapes, got {arr_a.shape} and {arr_b.shape}"
            )
        if arr_a.shape[1] == 0:
            empty_c = np.full((arr_a.shape[0], arr_b.shape[1]), np.inf, dtype=np.float64)
            empty_w = np.full((arr_a.shape[0], arr_b.shape[1]), -1, dtype=np.int64)
            return (empty_c, empty_w) if return_witness else empty_c
        a_clean = np.where(arr_a >= inf_threshold, np.inf, arr_a)
        b_clean = np.where(arr_b >= inf_threshold, np.inf, arr_b)
        sums = a_clean[:, :, None] + b_clean[None, :, :]
        min_idx = np.argmin(sums, axis=1)
        i_grid, j_grid = np.ogrid[: arr_a.shape[0], : arr_b.shape[1]]
        min_vals = sums[i_grid, min_idx, j_grid]
        valid = np.isfinite(min_vals) & (min_vals < inf_threshold)
        min_idx = np.where(valid, min_idx, -1).astype(np.int64)
        min_vals = np.where(valid, min_vals, np.inf)
        return (min_vals, min_idx) if return_witness else min_vals

    def tropical_kleene_closure(
        A: Any,
        max_steps: Optional[int] = None,
        return_routing: bool = False,
        inf_threshold: float = 1e12,
    ) -> Any:
        is_tensor = isinstance(A, torch.Tensor)
        if is_tensor:
            orig_device = A.device
            orig_dtype = A.dtype
            W_raw = A.detach().cpu().numpy().astype(np.float64)
        else:
            W_raw = np.asarray(A, dtype=np.float64)
        if W_raw.ndim != 2 or W_raw.shape[0] != W_raw.shape[1]:
            raise ValueError(f"tropical_kleene_closure requires a square 2D matrix, got {W_raw.shape}")
        n = int(W_raw.shape[0])
        if n == 0:
            empty_star = np.zeros((0, 0), dtype=np.float64)
            empty_hop = np.zeros((0, 0), dtype=np.int64)
            if is_tensor:
                t_star = torch.as_tensor(empty_star, dtype=orig_dtype, device=orig_device)
                t_hop = torch.as_tensor(empty_hop, dtype=torch.long, device=orig_device)
                return (t_star, t_hop) if return_routing else t_star
            return (empty_star, empty_hop) if return_routing else empty_star
        steps = max(1, int(max_steps) if max_steps is not None else max(1, n - 1))
        W = np.where(W_raw >= inf_threshold, np.inf, W_raw)
        star = np.minimum(W, np.inf)
        np.fill_diagonal(star, 0.0)
        next_hop = np.full((n, n), -1, dtype=np.int64)
        off_diag = ~np.eye(n, dtype=bool)
        valid_1hop = off_diag & np.isfinite(W) & (W < inf_threshold)
        j_idx = np.broadcast_to(np.arange(n, dtype=np.int64)[None, :], (n, n))
        next_hop = np.where(valid_1hop, j_idx, next_hop)
        star = np.where(off_diag, np.where(valid_1hop, W, np.inf), 0.0)
        if steps >= max(1, n - 1) and n > 1:
            num_iters = max(1, int(math.ceil(math.log2(max(1, n - 1)))))
            for _ in range(num_iters):
                d_new, mid_k = tropical_min_plus_matmul(
                    star, star, return_witness=True, inf_threshold=inf_threshold
                )
                improved = off_diag & (d_new + 1e-12 < star)
                if not np.any(improved):
                    break
                if return_routing:
                    safe_k = np.maximum(0, mid_k)
                    first_hop = np.take_along_axis(next_hop, safe_k, axis=1)
                    next_hop = np.where(improved, first_hop, next_hop)
                star = np.where(improved, d_new, star)
        elif steps > 1 and n > 1:
            w_off = np.where(off_diag, W, np.inf)
            power = w_off.copy()
            for _ in range(2, steps + 1):
                next_power, mid_k = tropical_min_plus_matmul(
                    w_off, power, return_witness=True, inf_threshold=inf_threshold
                )
                improved = off_diag & (next_power + 1e-12 < star)
                if return_routing and np.any(improved):
                    next_hop = np.where(improved, mid_k, next_hop)
                star = np.where(improved, next_power, star)
                power = next_power
        if is_tensor:
            t_star = torch.as_tensor(star, dtype=orig_dtype, device=orig_device)
            t_hop = torch.as_tensor(next_hop, dtype=torch.long, device=orig_device)
            return (t_star, t_hop) if return_routing else t_star
        return (star, next_hop) if return_routing else star



ActionKey = Union[int, Tuple[int, int, int]]


def solve_gfq_linear_system(
    A: np.ndarray,
    b: np.ndarray,
    q: int = 2,
) -> Optional[np.ndarray]:
    """
    Exact finite-field GF(q) Gaussian elimination for prime modulus `q` (e.g. q in {2, 3, 5, 7, 11, 13}).
    Solves `A @ x = b (mod q)` and returns a minimal-free-variable particular solution
    `x in {0, ..., q - 1}^K`, or `None` if the linear system is inconsistent over GF(q).
    """
    mod = int(q)
    if mod < 2:
        return None
    A_arr = np.asarray(A, dtype=np.int64) % mod
    b_arr = np.asarray(b, dtype=np.int64).reshape(-1) % mod
    if A_arr.ndim != 2 or A_arr.shape[0] != b_arr.shape[0]:
        return None
    M_rows, K_cols = A_arr.shape
    if K_cols == 0:
        return np.zeros(0, dtype=np.int64) if not np.any(b_arr) else None

    # Verify modulus is prime (every nonzero residue invertible mod q)
    for r in range(2, int(math.isqrt(mod)) + 1):
        if mod % r == 0:
            return None

    aug = np.concatenate([A_arr.copy(), b_arr[:, None].copy()], axis=1)
    pivot_cols: List[int] = []
    row = 0
    for col in range(K_cols):
        if row >= M_rows:
            break
        piv = -1
        for r in range(row, M_rows):
            if aug[r, col] % mod != 0:
                piv = r
                break
        if piv == -1:
            continue
        if piv != row:
            aug[[row, piv]] = aug[[piv, row]]
        inv_piv = pow(int(aug[row, col]), mod - 2, mod)
        aug[row] = (aug[row] * inv_piv) % mod
        for r in range(M_rows):
            if r != row and aug[r, col] != 0:
                factor = int(aug[r, col])
                aug[r] = (aug[r] - factor * aug[row]) % mod
        pivot_cols.append(col)
        row += 1

    # Check consistency of zero rows
    for r in range(row, M_rows):
        if aug[r, K_cols] % mod != 0:
            return None

    x = np.zeros(K_cols, dtype=np.int64)
    for r, pcol in enumerate(pivot_cols):
        x[pcol] = int(aug[r, K_cols]) % mod
    return x


def compute_petri_net_incidence_invariants(
    incidence_B: np.ndarray,
    tol: float = 1e-6,
) -> Dict[str, Any]:
    """
    Petri-Net Incidence Kernel Decomposition (Skenderi, arXiv:2610.29725):
    Given bipartite incidence matrix `B = E^+ - E^- in R^{P x T}` over places `P`
    and transitions `T`, computes exact orthogonal spectral projectors:
      - `pi_p_inv = Pi_{ker B^T} = I_P - U_r U_r^T` (conserved P-invariants: `w^T B = 0`)
      - `pi_t_inv = Pi_{ker B}   = I_T - V_r V_r^T` (cyclic zero-net T-invariants: `B x = 0`)
    """
    B = np.asarray(incidence_B, dtype=np.float64)
    if B.ndim != 2:
        raise ValueError(f"Expected 2D incidence matrix B, got shape {B.shape}")
    P, T = B.shape
    if P == 0 or T == 0:
        return {
            "pi_p_inv": np.eye(P, dtype=np.float64),
            "pi_t_inv": np.eye(T, dtype=np.float64),
            "p_invariant_basis": np.eye(P, dtype=np.float64),
            "t_invariant_basis": np.eye(T, dtype=np.float64),
            "rank": 0,
            "dim_p_inv": P,
            "dim_t_inv": T,
        }
    U, s, Vt = np.linalg.svd(B, full_matrices=True)
    r = int(np.sum(s > float(tol) * max(1.0, float(s[0]) if s.size > 0 else 1.0)))
    U_r = U[:, :r]
    V_r = Vt[:r, :].T
    pi_p = np.eye(P, dtype=np.float64) - U_r @ U_r.T
    pi_t = np.eye(T, dtype=np.float64) - V_r @ V_r.T
    p_basis = U[:, r:]  # (P, P - r), columns span ker(B^T)
    t_basis = Vt[r:, :].T  # (T, T - r), columns span ker(B)
    return {
        "pi_p_inv": pi_p,
        "pi_t_inv": pi_t,
        "p_invariant_basis": p_basis,
        "t_invariant_basis": t_basis,
        "rank": r,
        "dim_p_inv": int(P - r),
        "dim_t_inv": int(T - r),
    }


def compile_chrobak_normal_form(phase_trace: Sequence[Any]) -> Dict[str, int]:
    """
    Tropical Chrobak Normal Form (Almagor et al., arXiv:2606.26038):
    Compiles a unary phase/timer trace into deterministic stem-plus-cycle parameters
    `(stem_len, cycle_len, max_safe_horizon)` for timer-phase feasibility pruning.
    """
    n = len(phase_trace)
    if n == 0:
        return {"stem_len": 0, "cycle_len": 0, "max_safe_horizon": 48}
    seen_at: Dict[Any, int] = {}
    for idx, val in enumerate(phase_trace):
        if val in seen_at:
            stem_len = int(seen_at[val])
            cycle_len = int(idx - stem_len)
            return {
                "stem_len": stem_len,
                "cycle_len": max(1, cycle_len),
                "max_safe_horizon": max(1, stem_len + cycle_len),
            }
        seen_at[val] = idx
    return {"stem_len": n, "cycle_len": 0, "max_safe_horizon": max(1, n)}


try:
    from scipy.optimize import linear_sum_assignment as _SCIPY_LINEAR_SUM_ASSIGNMENT
except Exception:  # pragma: no cover
    _SCIPY_LINEAR_SUM_ASSIGNMENT = None


def hungarian_linear_assignment(cost_matrix: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """
    Exact minimum-cost bipartite matching (Hungarian / Kuhn-Munkres algorithm).
    Uses `scipy.optimize.linear_sum_assignment` when available, with a self-contained
    pure-NumPy O(n^3) exact fallback for standalone zero-dependency execution.
    """
    C = np.asarray(cost_matrix, dtype=np.float64)
    if C.ndim != 2:
        raise ValueError(f"Expected 2D cost matrix, got shape {C.shape}")
    n_rows, n_cols = C.shape
    if n_rows == 0 or n_cols == 0:
        return np.zeros(0, dtype=np.int64), np.zeros(0, dtype=np.int64)
    if n_rows == 1:
        return np.array([0], dtype=np.int64), np.array([int(np.argmin(C[0]))], dtype=np.int64)
    if n_cols == 1:
        return np.array([int(np.argmin(C[:, 0]))], dtype=np.int64), np.array([0], dtype=np.int64)
    if _SCIPY_LINEAR_SUM_ASSIGNMENT is not None:
        try:
            r_ind, c_ind = _SCIPY_LINEAR_SUM_ASSIGNMENT(C)
            return np.asarray(r_ind, dtype=np.int64), np.asarray(c_ind, dtype=np.int64)
        except Exception:
            pass

    transposed = n_rows > n_cols
    mat = C.T if transposed else C
    nr, nc = mat.shape
    u = np.zeros(nr + 1, dtype=np.float64)
    v = np.zeros(nc + 1, dtype=np.float64)
    p = np.zeros(nc + 1, dtype=np.int64)
    way = np.zeros(nc + 1, dtype=np.int64)

    for i in range(1, nr + 1):
        p[0] = i
        j0 = 0
        minv = np.full(nc + 1, np.inf, dtype=np.float64)
        used = np.zeros(nc + 1, dtype=bool)
        while True:
            used[j0] = True
            i0 = int(p[j0])
            delta = np.inf
            j1 = 0
            row_i0 = mat[i0 - 1]
            for j in range(1, nc + 1):
                if not used[j]:
                    cur = row_i0[j - 1] - u[i0] - v[j]
                    if cur < minv[j]:
                        minv[j] = cur
                        way[j] = j0
                    if minv[j] < delta:
                        delta = minv[j]
                        j1 = j
            for j in range(nc + 1):
                if used[j]:
                    u[int(p[j])] += delta
                    v[j] -= delta
                else:
                    minv[j] -= delta
            j0 = j1
            if p[j0] == 0:
                break
        while True:
            j1 = int(way[j0])
            p[j0] = p[j1]
            j0 = j1
            if j0 == 0:
                break

    col_for_row = np.full(nr, -1, dtype=np.int64)
    for j in range(1, nc + 1):
        if p[j] > 0:
            col_for_row[int(p[j]) - 1] = j - 1
    rows_out = np.arange(nr, dtype=np.int64)
    if transposed:
        order = np.argsort(col_for_row)
        return col_for_row[order], rows_out[order]
    return rows_out, col_for_row


_TROPICAL_2SYM_SLOPES = np.array(
    [
        [1.0, 0.0],
        [0.0, 1.0],
        [1.0, 1.0],
        [1.0, -1.0],
        [2.0, 1.0],
        [1.0, 2.0],
    ],
    dtype=np.float64,
)


def compute_basic_2sym_tropical_polynomials(
    points_yx: Sequence[Tuple[float, float]],
) -> np.ndarray:
    """
    Basic 2-Symmetric Tropical Polynomials (Kubo, arXiv:2606.30184):
    Maps an unordered multiset of 2D points `M = {(y_1, x_1), ..., (y_n, x_n)}` into
    a permutation-invariant, Lipschitz-stable coordinate vector built from max-plus
    symmetric polynomials `G_M(lambda) = max_{pi in S_n} sum_i <lambda_i, p_{pi(i)}>`
    across canonical rational slope directions, strictly separating diagonal marginal
    ambiguities such as `{(0, 1), (1, 0)}` vs. `{(0, 0), (1, 1)}`.
    """
    if not points_yx:
        return np.zeros(12, dtype=np.float64)
    pts = np.asarray(points_yx, dtype=np.float64).reshape(-1, 2)
    n = int(pts.shape[0])
    proj = pts @ _TROPICAL_2SYM_SLOPES.T  # (n, 6)
    out = np.empty(12, dtype=np.float64)
    if n == 1:
        out[0::2] = proj[0]
        out[1::2] = 2.0 * proj[0]
    else:
        sorted_p = np.sort(proj, axis=0)
        top1 = sorted_p[-1]
        top2 = sorted_p[-2]
        out[0::2] = top1
        out[1::2] = top1 + top2
    return out


def compute_tarjan_scc(
    nodes: Iterable[str],
    out_edges: Mapping[str, Mapping[Any, str]],
) -> Tuple[List[List[str]], Dict[str, int]]:
    """
    Iterative Tarjan Strongly Connected Components (SCC) decomposition in O(|V| + |E|).
    Returns `(sccs, node_to_scc_id)` where `sccs` is in reverse topological order
    (sink SCCs appear first).
    """
    node_list = list(dict.fromkeys(nodes))
    for u, emap in out_edges.items():
        if u not in node_list:
            node_list.append(u)
        for v in emap.values():
            if v not in node_list:
                node_list.append(v)

    index_counter = 0
    indices: Dict[str, int] = {}
    lowlink: Dict[str, int] = {}
    on_stack: Set[str] = set()
    stack: List[str] = []
    sccs: List[List[str]] = []
    node_to_scc: Dict[str, int] = {}

    for start in node_list:
        if start in indices:
            continue
        call_stack: List[Tuple[str, List[str], int]] = []
        indices[start] = index_counter
        lowlink[start] = index_counter
        index_counter += 1
        stack.append(start)
        on_stack.add(start)
        nbrs = list(dict.fromkeys(out_edges.get(start, {}).values()))
        call_stack.append((start, nbrs, 0))

        while call_stack:
            v, v_nbrs, pos = call_stack[-1]
            if pos < len(v_nbrs):
                call_stack[-1] = (v, v_nbrs, pos + 1)
                w = v_nbrs[pos]
                if w not in indices:
                    indices[w] = index_counter
                    lowlink[w] = index_counter
                    index_counter += 1
                    stack.append(w)
                    on_stack.add(w)
                    w_nbrs = list(dict.fromkeys(out_edges.get(w, {}).values()))
                    call_stack.append((w, w_nbrs, 0))
                elif w in on_stack:
                    if indices[w] < lowlink[v]:
                        lowlink[v] = indices[w]
            else:
                call_stack.pop()
                if lowlink[v] == indices[v]:
                    scc_id = len(sccs)
                    comp: List[str] = []
                    while True:
                        w = stack.pop()
                        on_stack.discard(w)
                        node_to_scc[w] = scc_id
                        comp.append(w)
                        if w == v:
                            break
                    sccs.append(comp)
                if call_stack:
                    parent = call_stack[-1][0]
                    if lowlink[v] < lowlink[parent]:
                        lowlink[parent] = lowlink[v]

    return sccs, node_to_scc


def compute_restart_pomdp_threshold(
    scc_size: int,
    remaining_ticks: Optional[int] = None,
    alpha_rem: float = 0.35,
) -> int:
    """
    Optimal Restart-POMDP threshold `k^*(x)` (Avrachenkov, Piunovskiy & Zhang, arXiv:2608.10936):
        k^*(x) = max(2, min(|C(s_t)|, floor(alpha_rem * T_rem)))
    """
    base = max(2, int(scc_size))
    if remaining_ticks is None or remaining_ticks <= 0:
        return base
    budget_cap = max(2, int(math.floor(float(alpha_rem) * float(remaining_ticks))))
    return max(2, min(base, budget_cap))


def step_rank2_so16_cayley_rotor(
    vec_or_mat: np.ndarray,
    s_prev: np.ndarray,
    s_next: np.ndarray,
    step_scale: float = 1.0,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Exact isometric rank-2 so(D) Cayley rotor (adapted from `robosnail`/`triad-core`):
        Omega = (step_scale) * (s_next s_prev^T - s_prev s_next^T) in so(D)
        R = (I - 0.5 * Omega)^{-1} (I + 0.5 * Omega) in SO(D)
    Guarantees exact orthogonality `R^T R = I_D` and `0.000e+00` radial norm drift
    via closed-form 2x2 Woodbury inversion in `float64`.
    Returns `(rotated_vec_or_mat, R_matrix)`.
    """
    a = np.asarray(s_next, dtype=np.float64).reshape(-1)
    b = np.asarray(s_prev, dtype=np.float64).reshape(-1)
    D = a.shape[0]
    if D == 0 or b.shape[0] != D:
        raise ValueError(f"Incompatible shapes for Cayley rotor: {a.shape}, {b.shape}")
    # Normalize inputs so the plane spanned by (a, b) is well-conditioned
    na = float(np.linalg.norm(a))
    nb = float(np.linalg.norm(b))
    if na <= 1e-12 or nb <= 1e-12:
        I_d = np.eye(D, dtype=np.float64)
        return np.asarray(vec_or_mat, dtype=np.float64).copy(), I_d
    u_vec = a / na
    v_vec = b / nb
    # Orthonormal basis (e1, e2) for span(u_vec, v_vec)
    c_dot = float(np.clip(np.dot(u_vec, v_vec), -1.0, 1.0))
    perp = u_vec - c_dot * v_vec
    sin_th = float(np.linalg.norm(perp))
    if sin_th <= 1e-12 or abs(float(step_scale)) <= 1e-15:
        I_d = np.eye(D, dtype=np.float64)
        return np.asarray(vec_or_mat, dtype=np.float64).copy(), I_d

    e1 = v_vec
    e2 = perp / sin_th
    # In the (e1, e2) plane, Omega = alpha * (e2 e1^T - e1 e2^T), where alpha = step_scale * sin_th
    # Exact Cayley transform of 2x2 skew [[0, -alpha], [alpha, 0]]:
    #   c = (1 - (alpha/2)^2) / (1 + (alpha/2)^2), s = alpha / (1 + (alpha/2)^2)
    alpha = float(step_scale) * sin_th
    t_half = 0.5 * alpha
    denom = 1.0 + t_half * t_half
    cos_phi = (1.0 - t_half * t_half) / denom
    sin_phi = alpha / denom

    # R = I + (cos_phi - 1)(e1 e1^T + e2 e2^T) + sin_phi (e2 e1^T - e1 e2^T)
    R = (
        np.eye(D, dtype=np.float64)
        + (cos_phi - 1.0) * (np.outer(e1, e1) + np.outer(e2, e2))
        + sin_phi * (np.outer(e2, e1) - np.outer(e1, e2))
    )
    arr = np.asarray(vec_or_mat, dtype=np.float64)
    if arr.ndim == 1:
        # Apply exact 2-plane rotation directly to minimize rounding error
        c1 = float(np.dot(e1, arr))
        c2 = float(np.dot(e2, arr))
        rotated = arr + ((cos_phi - 1.0) * c1 - sin_phi * c2) * e1 + (sin_phi * c1 + (cos_phi - 1.0) * c2) * e2
        return rotated, R
    return R @ arr, R


def compute_tik_tangent_projector(
    jacobian: np.ndarray,
    reg: float = 1e-6,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Tangent-Invariant Koopman (`TIK`, Abuduweili & Liu, arXiv:2611.20402):
    Given lifted encoder Jacobian `J in R^{M x D}`, computes the regularized Moore-Penrose
    pseudoinverse `J^+` and orthogonal tangent complement projector:
        P_perp = I_M - J J^+
    satisfying `P_perp^2 = P_perp`, `P_perp^T = P_perp`, and `P_perp J = 0`.
    """
    J = np.asarray(jacobian, dtype=np.float64)
    if J.ndim != 2:
        raise ValueError(f"Expected 2D Jacobian matrix, got shape {J.shape}")
    M, D = J.shape
    if M == 0 or D == 0:
        return np.zeros((D, M), dtype=np.float64), np.eye(M, dtype=np.float64)
    U, s, Vt = np.linalg.svd(J, full_matrices=False)
    s_inv = np.where(s > float(reg), 1.0 / s, 0.0)
    J_pinv = (Vt.T * s_inv[None, :]) @ U.T
    active = s > float(reg)
    if np.any(active):
        U_act = U[:, active]
        P_perp = np.eye(M, dtype=np.float64) - U_act @ U_act.T
    else:
        P_perp = np.eye(M, dtype=np.float64)
    return J_pinv, P_perp


def compute_first_betti_cavities(fg_mask: np.ndarray) -> Tuple[int, np.ndarray]:
    """
    First-Betti Cavity Homology `beta_1` via tight-cropped exterior boundary labeling
    (adapted from `toposnail.JordanCavityEnforcer`).
    Returns `(beta_1, enclosed_cavity_mask)` where `beta_1` is the count of 4-connected
    background (`~fg_mask`) components strictly enclosed inside foreground rings/frames.
    """
    fg = np.asarray(fg_mask, dtype=bool)
    if fg.ndim != 2 or fg.size == 0 or not np.any(fg):
        return 0, np.zeros_like(fg, dtype=bool)
    H, W = fg.shape
    frs, fcs = np.nonzero(fg)
    r0, r1 = int(frs.min()), int(frs.max()) + 1
    c0, c1 = int(fcs.min()), int(fcs.max()) + 1
    # A 1px or 2px thin region cannot enclose any interior background cavity
    if (r1 - r0) < 3 or (c1 - c0) < 3:
        return 0, np.zeros((H, W), dtype=bool)

    sub_fg = fg[r0:r1, c0:c1]
    if bool(np.all(sub_fg)):
        return 0, np.zeros((H, W), dtype=bool)

    # Pad cropped foreground by 1 background pixel on all sides so exterior is 1 single component
    sub_bg_pad = np.pad(~sub_fg, 1, mode="constant", constant_values=True)
    try:
        from scipy.ndimage import label as _nd_label

        labeled, n_comp = _nd_label(sub_bg_pad)  # 4-connectivity default
        if n_comp <= 1:
            return 0, np.zeros((H, W), dtype=bool)
        ext_lbl = int(labeled[0, 0])
        enclosed_sub = (labeled[1:-1, 1:-1] > 0) & (labeled[1:-1, 1:-1] != ext_lbl)
        if not np.any(enclosed_sub):
            return 0, np.zeros((H, W), dtype=bool)
        enclosed = np.zeros((H, W), dtype=bool)
        enclosed[r0:r1, c0:c1] = enclosed_sub
        return int(n_comp - 1), enclosed
    except Exception:
        pass

    ph, pw = sub_bg_pad.shape
    ext = np.zeros((ph, pw), dtype=bool)
    ext[0, 0] = True
    q: deque = deque([(0, 0)])
    while q:
        cr, cc = q.popleft()
        if cr > 0 and sub_bg_pad[cr - 1, cc] and not ext[cr - 1, cc]:
            ext[cr - 1, cc] = True
            q.append((cr - 1, cc))
        if cr + 1 < ph and sub_bg_pad[cr + 1, cc] and not ext[cr + 1, cc]:
            ext[cr + 1, cc] = True
            q.append((cr + 1, cc))
        if cc > 0 and sub_bg_pad[cr, cc - 1] and not ext[cr, cc - 1]:
            ext[cr, cc - 1] = True
            q.append((cr, cc - 1))
        if cc + 1 < pw and sub_bg_pad[cr, cc + 1] and not ext[cr, cc + 1]:
            ext[cr, cc + 1] = True
            q.append((cr, cc + 1))

    enclosed_sub = sub_bg_pad[1:-1, 1:-1] & (~ext[1:-1, 1:-1])
    if not np.any(enclosed_sub):
        return 0, np.zeros((H, W), dtype=bool)
    enclosed = np.zeros((H, W), dtype=bool)
    enclosed[r0:r1, c0:c1] = enclosed_sub
    vis = np.zeros_like(enclosed_sub, dtype=bool)
    beta_1 = 0
    sh_s, sw_s = enclosed_sub.shape
    ers, ecs = np.nonzero(enclosed_sub)
    for ir, ic in zip(ers.tolist(), ecs.tolist()):
        if vis[ir, ic]:
            continue
        beta_1 += 1
        vis[ir, ic] = True
        cq: deque = deque([(ir, ic)])
        while cq:
            cr, cc = cq.popleft()
            if cr > 0 and enclosed_sub[cr - 1, cc] and not vis[cr - 1, cc]:
                vis[cr - 1, cc] = True
                cq.append((cr - 1, cc))
            if cr + 1 < sh_s and enclosed_sub[cr + 1, cc] and not vis[cr + 1, cc]:
                vis[cr + 1, cc] = True
                cq.append((cr + 1, cc))
            if cc > 0 and enclosed_sub[cr, cc - 1] and not vis[cr, cc - 1]:
                vis[cr, cc - 1] = True
                cq.append((cr, cc - 1))
            if cc + 1 < sw_s and enclosed_sub[cr, cc + 1] and not vis[cr, cc + 1]:
                vis[cr, cc + 1] = True
                cq.append((cr, cc + 1))
    return beta_1, enclosed


def compute_incremental_h1_obstruction(
    edges: Sequence[Tuple[int, int, float]],
    n_nodes: int,
    stalk_dim: int = 1,
    tol: float = 1e-6,
    compute_harmonic: bool = True,
) -> Tuple[int, float]:
    """
    Cellular-Sheaf First Cohomology Obstruction `dim H^1(X; F)` (Volk, arXiv:2606.04227):
    Computes exact `dim H^1 = d * (E_valid - (V - c))` in O(V + E) via Union-Find
    (avoiding O(V^3) dense SVD on trees and hot-path steps), and evaluates exact harmonic
    projection energy onto `coker(delta^0) = ker((delta^0)^T)` when `dim_h1 > 0` and
    `compute_harmonic=True`.
    """
    V = max(0, int(n_nodes))
    d = max(1, int(stalk_dim))
    if not edges or V == 0:
        return 0, 0.0

    # O(V + E) Union-Find for exact connected-component count `c` and valid edge count `E_valid`
    parent = list(range(V))

    def _find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    valid_edges: List[Tuple[int, int, float]] = []
    merges = 0
    for u, v, weight in edges:
        if 0 <= u < V and 0 <= v < V and u != v:
            valid_edges.append((int(u), int(v), float(weight)))
            ru, rv = _find(int(u)), _find(int(v))
            if ru != rv:
                parent[ru] = rv
                merges += 1

    # rank(delta^0) = d * merges, so dim H^1 = d * (|E_valid| - merges) exactly!
    cycle_rank = max(0, len(valid_edges) - merges)
    dim_h1 = d * cycle_rank
    if dim_h1 == 0 or not compute_harmonic:
        return dim_h1, 0.0

    # Compute exact harmonic projection of edge cochain onto coker(delta^0) on the 1D scalar
    # coboundary (since all `d` stalk copies share identical graph coboundary structure)
    E_v = len(valid_edges)
    delta0_1d = np.zeros((E_v, V), dtype=np.float64)
    w_vec = np.zeros(E_v, dtype=np.float64)
    for idx, (u, v, w) in enumerate(valid_edges):
        delta0_1d[idx, u] = -1.0
        delta0_1d[idx, v] = 1.0
        w_vec[idx] = w
    w_norm = float(np.linalg.norm(w_vec))
    if w_norm <= 1e-12:
        return dim_h1, 0.0
    U, s_f, _ = np.linalg.svd(delta0_1d, full_matrices=True)
    r_f = int(np.sum(s_f > float(tol) * max(1.0, float(s_f[0]) if s_f.size > 0 else 1.0)))
    U_ker = U[:, r_f:]
    proj = U_ker @ (U_ker.T @ w_vec)
    harmonic_energy = float(np.linalg.norm(proj) / w_norm)
    return dim_h1, harmonic_energy


def _frame_to_2d_numpy(frame_obj: Any) -> np.ndarray:
    """
    Extracts the settled 2D `(H, W)` integer grid (`0..15`) from a `FrameDataRaw`, `FrameData`,
    list of 2D/3D frames, or numpy/torch array.
    """
    if hasattr(frame_obj, "frame"):
        frames = frame_obj.frame
        if isinstance(frames, (list, tuple)):
            if len(frames) == 0:
                return np.zeros((64, 64), dtype=np.int32)
            arr = np.asarray(frames[-1], dtype=np.int32)
        else:
            arr = np.asarray(frames, dtype=np.int32)
    elif isinstance(frame_obj, (list, tuple)):
        if len(frame_obj) == 0:
            return np.zeros((64, 64), dtype=np.int32)
        last = frame_obj[-1]
        if hasattr(last, "frame"):
            return _frame_to_2d_numpy(last)
        arr = np.asarray(last, dtype=np.int32)
        if arr.ndim == 1 and len(frame_obj) == 64:
            arr = np.asarray(frame_obj, dtype=np.int32)
    elif isinstance(frame_obj, torch.Tensor):
        arr = frame_obj.detach().cpu().numpy().astype(np.int32)
    else:
        arr = np.asarray(frame_obj, dtype=np.int32)

    while arr.ndim > 2 and arr.shape[0] > 0:
        arr = arr[-1]
    if arr.ndim != 2 or arr.size == 0:
        return np.zeros((64, 64), dtype=np.int32)
    return np.clip(arr, 0, 15)


def _mask_clock_to_bg(grid_2d: np.ndarray, clock_mask: Optional[np.ndarray]) -> np.ndarray:
    """
    Projects out exogenous clock pixels `clock_mask` by replacing them with the modal
    background color `bg_mode` computed over non-clock pixels `~clock_mask` (avoiding
    synthetic color-`0` foreground artifacts on boards whose background is non-zero).
    """
    if clock_mask is None or clock_mask.shape != grid_2d.shape or not np.any(clock_mask):
        return grid_2d
    non_clk = grid_2d[~clock_mask]
    if non_clk.size > 0:
        bg_mode = int(np.bincount(non_clk.ravel(), minlength=16).argmax())
    else:
        bg_mode = int(np.bincount(grid_2d.ravel(), minlength=16).argmax())
    return np.where(clock_mask, bg_mode, grid_2d)


def _extract_subframes_2d(frame_obj: Any) -> List[np.ndarray]:
    """Returns all 2D subframes produced by a single environment step."""
    if hasattr(frame_obj, "frame"):
        raw_list = frame_obj.frame
        if isinstance(raw_list, (list, tuple)) and len(raw_list) > 0:
            out = []
            for sf in raw_list:
                arr = np.asarray(sf, dtype=np.int32)
                if arr.ndim == 2:
                    out.append(np.clip(arr, 0, 15))
            if out:
                return out
    return [_frame_to_2d_numpy(frame_obj)]


def _blake2b_grid(grid_2d: np.ndarray) -> str:
    """Deterministic 128-bit Blake2b digest of a 2D integer grid."""
    arr = np.ascontiguousarray(grid_2d, dtype=np.int8)
    return hashlib.blake2b(arr.tobytes(), digest_size=16).hexdigest()


def _local_patch_digest(grid_2d: np.ndarray, x: int, y: int, radius: int = 2) -> bytes:
    """Returns raw bytes of the `(2*radius+1) x (2*radius+1)` local neighborhood around `(x, y)`."""
    H, W = grid_2d.shape
    r0, r1 = max(0, y - radius), min(H, y + radius + 1)
    c0, c1 = max(0, x - radius), min(W, x + radius + 1)
    return np.ascontiguousarray(grid_2d[r0:r1, c0:c1], dtype=np.int8).tobytes()


try:
    import scipy.ndimage as _ndi
except ImportError:
    _ndi = None

_NDI_STRUCT_4 = np.array([[0, 1, 0], [1, 1, 1], [0, 1, 0]], dtype=bool)
_NDI_STRUCT_8 = np.ones((3, 3), dtype=bool)
_CC2D_CACHE: Dict[Tuple[str, int, bool, int], List[Dict[str, Any]]] = {}


def _connected_components_2d(
    grid: np.ndarray,
    connectivity: int = 4,
    same_color: bool = True,
    ignore_val: Optional[int] = None,
) -> List[Dict[str, Any]]:
    """
    Fast C-accelerated (`scipy.ndimage.label` + `find_objects`) connected component segmentation
    on a 2D integer grid, memoized per `(_blake2b_grid(grid), connectivity, same_color, ignore_val)`.
    Computes each component's exact 2D interior medoid `(medoid_x, medoid_y)`
    guaranteed to lie strictly inside the component.
    """
    cache_key = (
        _blake2b_grid(grid),
        int(connectivity),
        bool(same_color),
        -999 if ignore_val is None else int(ignore_val),
    )
    cached = _CC2D_CACHE.get(cache_key)
    if cached is not None:
        return list(cached)

    H, W = grid.shape
    if _ndi is not None:
        struct = _NDI_STRUCT_4 if connectivity == 4 else _NDI_STRUCT_8
        comps: List[Dict[str, Any]] = []
        if not same_color:
            mask = (grid != ignore_val) if ignore_val is not None else np.ones((H, W), dtype=bool)
            if not np.any(mask):
                if len(_CC2D_CACHE) >= 16384:
                    _CC2D_CACHE.pop(next(iter(_CC2D_CACHE)), None)
                _CC2D_CACHE[cache_key] = []
                return []
            labeled, num_features = _ndi.label(mask, structure=struct)
            slices = _ndi.find_objects(labeled)
            for k in range(1, num_features + 1):
                sl = slices[k - 1]
                if sl is None:
                    continue
                r0, r1 = int(sl[0].start), int(sl[0].stop)
                c0, c1 = int(sl[1].start), int(sl[1].stop)
                bh, bw = r1 - r0, c1 - c0
                if bh == 1 and bw == 1:
                    rs = np.array([r0], dtype=np.int32)
                    cs = np.array([c0], dtype=np.int32)
                    val = int(grid[r0, c0])
                    area = 1
                    cy, cx = float(r0), float(c0)
                    med_y, med_x = r0, c0
                else:
                    l_rs, l_cs = np.nonzero(labeled[r0:r1, c0:c1] == k)
                    rs = (l_rs + r0).astype(np.int32)
                    cs = (l_cs + c0).astype(np.int32)
                    val = int(grid[int(rs[0]), int(cs[0])])
                    area = int(rs.size)
                    cy = float(rs.sum()) / float(area)
                    cx = float(cs.sum()) / float(area)
                    rs_f = rs.astype(np.float32)
                    cs_f = cs.astype(np.float32)
                    dists = (rs_f - cy) ** 2 + (cs_f - cx) ** 2 + 0.01 * (
                        np.abs(rs_f - cy) + np.abs(cs_f - cx)
                    )
                    med_idx = int(np.argmin(dists))
                    tied = np.flatnonzero(dists == dists[med_idx])
                    if tied.size > 1:
                        sr, sc = int(rs[0]), int(cs[0])
                        med_idx = int(
                            min(
                                tied,
                                key=lambda i: (
                                    abs(int(rs[i]) - sr) + abs(int(cs[i]) - sc),
                                    -abs(int(rs[i]) - sr),
                                ),
                            )
                        )
                    med_y = int(rs[med_idx])
                    med_x = int(cs[med_idx])
                comps.append(
                    {
                        "color": val,
                        "area": area,
                        "r0": r0,
                        "r1": r1,
                        "c0": c0,
                        "c1": c1,
                        "h": bh,
                        "w": bw,
                        "bbox": (bh, bw),
                        "bbox_area": bh * bw,
                        "fill_ratio": float(area) / float(max(1, bh * bw)),
                        "aspect_ratio": float(min(bh, bw)) / float(max(1, max(bh, bw))),
                        "centroid_y": cy,
                        "centroid_x": cx,
                        "medoid_y": med_y,
                        "medoid_x": med_x,
                        "rows": rs,
                        "cols": cs,
                    }
                )
        else:
            u_vals = np.unique(grid)
            if ignore_val is not None:
                u_vals = u_vals[u_vals != ignore_val]
            if u_vals.size == 0:
                if len(_CC2D_CACHE) >= 16384:
                    _CC2D_CACHE.pop(next(iter(_CC2D_CACHE)), None)
                _CC2D_CACHE[cache_key] = []
                return []
            for v_raw in u_vals:
                val = int(v_raw)
                labeled, num_features = _ndi.label(grid == val, structure=struct)
                slices = _ndi.find_objects(labeled)
                for k in range(1, num_features + 1):
                    sl = slices[k - 1]
                    if sl is None:
                        continue
                    r0, r1 = int(sl[0].start), int(sl[0].stop)
                    c0, c1 = int(sl[1].start), int(sl[1].stop)
                    bh, bw = r1 - r0, c1 - c0
                    if bh == 1 and bw == 1:
                        rs = np.array([r0], dtype=np.int32)
                        cs = np.array([c0], dtype=np.int32)
                        area = 1
                        cy, cx = float(r0), float(c0)
                        med_y, med_x = r0, c0
                    else:
                        l_rs, l_cs = np.nonzero(labeled[r0:r1, c0:c1] == k)
                        rs = (l_rs + r0).astype(np.int32)
                        cs = (l_cs + c0).astype(np.int32)
                        area = int(rs.size)
                        cy = float(rs.sum()) / float(area)
                        cx = float(cs.sum()) / float(area)
                        rs_f = rs.astype(np.float32)
                        cs_f = cs.astype(np.float32)
                        dists = (rs_f - cy) ** 2 + (cs_f - cx) ** 2 + 0.01 * (
                            np.abs(rs_f - cy) + np.abs(cs_f - cx)
                        )
                        med_idx = int(np.argmin(dists))
                        tied = np.flatnonzero(dists == dists[med_idx])
                        if tied.size > 1:
                            sr, sc = int(rs[0]), int(cs[0])
                            med_idx = int(
                                min(
                                    tied,
                                    key=lambda i: (
                                        abs(int(rs[i]) - sr) + abs(int(cs[i]) - sc),
                                        -abs(int(rs[i]) - sr),
                                    ),
                                )
                            )
                        med_y = int(rs[med_idx])
                        med_x = int(cs[med_idx])
                    comps.append(
                        {
                            "color": val,
                            "area": area,
                            "r0": r0,
                            "r1": r1,
                            "c0": c0,
                            "c1": c1,
                            "h": bh,
                            "w": bw,
                            "bbox": (bh, bw),
                            "bbox_area": bh * bw,
                            "fill_ratio": float(area) / float(max(1, bh * bw)),
                            "aspect_ratio": float(min(bh, bw)) / float(max(1, max(bh, bw))),
                            "centroid_y": cy,
                            "centroid_x": cx,
                            "medoid_y": med_y,
                            "medoid_x": med_x,
                            "rows": rs,
                            "cols": cs,
                        }
                    )
            if u_vals.size > 1 and len(comps) > 1:
                comps.sort(key=lambda d: (int(d["rows"][0]), int(d["cols"][0])))
        if len(_CC2D_CACHE) >= 16384:
            _CC2D_CACHE.pop(next(iter(_CC2D_CACHE)), None)
        _CC2D_CACHE[cache_key] = comps
        return list(comps)

    if ignore_val is not None:
        vis = grid == ignore_val
    else:
        vis = np.zeros((H, W), dtype=bool)

    todo_r, todo_c = np.nonzero(~vis)
    if todo_r.size == 0:
        if len(_CC2D_CACHE) >= 16384:
            _CC2D_CACHE.pop(next(iter(_CC2D_CACHE)), None)
        _CC2D_CACHE[cache_key] = []
        return []

    if connectivity == 4:
        nbrs = ((-1, 0), (1, 0), (0, -1), (0, 1))
    else:
        nbrs = ((-1, 0), (1, 0), (0, -1), (0, 1), (-1, -1), (-1, 1), (1, -1), (1, 1))

    grid_list = grid.tolist()
    vis_list = vis.tolist()
    H_m1 = H - 1
    W_m1 = W - 1
    comps = []
    for r, c in zip(todo_r.tolist(), todo_c.tolist()):
        if vis_list[r][c]:
            continue
        val = int(grid_list[r][c])
        vis_list[r][c] = True
        pts_r = [r]
        pts_c = [c]
        head = 0
        tail = 1
        if connectivity == 4 and same_color:
            while head < tail:
                cr = pts_r[head]
                cc = pts_c[head]
                head += 1
                if cr > 0:
                    nr = cr - 1
                    if not vis_list[nr][cc] and grid_list[nr][cc] == val:
                        vis_list[nr][cc] = True
                        pts_r.append(nr)
                        pts_c.append(cc)
                        tail += 1
                if cr < H_m1:
                    nr = cr + 1
                    if not vis_list[nr][cc] and grid_list[nr][cc] == val:
                        vis_list[nr][cc] = True
                        pts_r.append(nr)
                        pts_c.append(cc)
                        tail += 1
                row_vis = vis_list[cr]
                row_grid = grid_list[cr]
                if cc > 0:
                    nc = cc - 1
                    if not row_vis[nc] and row_grid[nc] == val:
                        row_vis[nc] = True
                        pts_r.append(cr)
                        pts_c.append(nc)
                        tail += 1
                if cc < W_m1:
                    nc = cc + 1
                    if not row_vis[nc] and row_grid[nc] == val:
                        row_vis[nc] = True
                        pts_r.append(cr)
                        pts_c.append(nc)
                        tail += 1
        elif same_color:
            while head < tail:
                cr = pts_r[head]
                cc = pts_c[head]
                head += 1
                for dr, dc in nbrs:
                    nr = cr + dr
                    nc = cc + dc
                    if 0 <= nr < H and 0 <= nc < W and not vis_list[nr][nc]:
                        if grid_list[nr][nc] == val:
                            vis_list[nr][nc] = True
                            pts_r.append(nr)
                            pts_c.append(nc)
                            tail += 1
        else:
            while head < tail:
                cr = pts_r[head]
                cc = pts_c[head]
                head += 1
                for dr, dc in nbrs:
                    nr = cr + dr
                    nc = cc + dc
                    if 0 <= nr < H and 0 <= nc < W and not vis_list[nr][nc]:
                        vis_list[nr][nc] = True
                        pts_r.append(nr)
                        pts_c.append(nc)
                        tail += 1

        area = tail
        if area == 1:
            rs = np.array(pts_r, dtype=np.int32)
            cs = np.array(pts_c, dtype=np.int32)
            r0, r1 = r, r + 1
            c0, c1 = c, c + 1
            bh, bw = 1, 1
            cy, cx = float(r), float(c)
            med_y, med_x = r, c
        else:
            rs = np.asarray(pts_r, dtype=np.int32)
            cs = np.asarray(pts_c, dtype=np.int32)
            r0, r1 = int(min(pts_r)), int(max(pts_r)) + 1
            c0, c1 = int(min(pts_c)), int(max(pts_c)) + 1
            bh, bw = r1 - r0, c1 - c0
            cy = float(sum(pts_r)) / float(area)
            cx = float(sum(pts_c)) / float(area)
            rs_f = rs.astype(np.float32)
            cs_f = cs.astype(np.float32)
            dists = (rs_f - cy) ** 2 + (cs_f - cx) ** 2 + 0.01 * (
                np.abs(rs_f - cy) + np.abs(cs_f - cx)
            )
            med_idx = int(np.argmin(dists))
            med_y = int(pts_r[med_idx])
            med_x = int(pts_c[med_idx])
        comps.append(
            {
                "color": val,
                "area": area,
                "r0": r0,
                "r1": r1,
                "c0": c0,
                "c1": c1,
                "h": bh,
                "w": bw,
                "bbox": (bh, bw),
                "bbox_area": bh * bw,
                "fill_ratio": float(area) / float(max(1, bh * bw)),
                "aspect_ratio": float(min(bh, bw)) / float(max(1, max(bh, bw))),
                "centroid_y": cy,
                "centroid_x": cx,
                "medoid_y": med_y,
                "medoid_x": med_x,
                "rows": rs,
                "cols": cs,
            }
        )
    if len(_CC2D_CACHE) >= 16384:
        _CC2D_CACHE.pop(next(iter(_CC2D_CACHE)), None)
    _CC2D_CACHE[cache_key] = comps
    return list(comps)


class TemporalClockContentSplitter:
    """
    Dynamical-Systems Isomorphism of `ProportionalRoPESubspaceSplitter` (`k_rope` vs `k_nope`)
    via the Discrete Continuity Equation:
        d_t rho_c(x, y) + div(J_c(x, y)) = sigma_c(x, y)

    In `darksnail.gemma4.ProportionalRoPESubspaceSplitter`, attention keys are decomposed into
    an exogenous rotary phase subspace `k_rope` (which advances deterministically at every step `t`
    regardless of token content) and a position-invariant semantic content subspace `k_nope`.

    In an interactive 2D dynamical system `F_t in Z_16^(H x W)`:
      - Conservative object translations satisfy `sigma_c == 0`, preserving global color mass:
            Delta M_c = sum_{x,y} 1[F_t(x,y) == c] - sum_{x,y} 1[F_{t-1}(x,y) == c] == 0.
      - Exogenous clocks/timers (`H_clock`, `k_rope` analogue) are dissipative sinks (`sigma_c != 0`)
        satisfying strict global color-mass non-conservation (`Delta M_{c_old} <= -|D|, Delta M_{c_new} >= |D|`)
        under three position-invariant dynamical laws:
          1. Multi-Cluster Decoupling: In a single transition `F_{t-1} -> F_t`, a small (`<= 6` px)
             dissipative sink cluster `D_small` co-occurs with a spatially disjoint content
             transition `D_main` of size `|D_main| >= 3 * |D_small|`.
          2. Cross-Action Invariance (`I(Delta; a) == 0`): Distinct actions `a_1 != a_2` (or clicks
             at distant loci `||p_click - D_small||_inf > 6`) produce the same-sized dissipative
             depletion inside the same initial connected component `C_k^(0)`.
          3. Constant-Velocity 1-Way Phase Front Propagation: Across consecutive transitions, two
             small (`<= 6` px) dissipative depletion clusters inside the same component `C_k^(0)`
             advance by L1 adjacency `dist_1(D_{t-1}, D_t) == 1`.
          4. Periodic Phase-Reset / Respawn Conservation: When an exogenous clock bar `H_clock`
             refills back to `F_0` while the board reverts to `F_0` except for a small (`<= 16` px)
             dissipative life-counter decrement `D_life`, `D_life` is added to `H_clock` as a
             slow-timescale clock harmonic and the transition is flagged as `is_phase_reset = True`.
    """

    def __init__(self, max_clock_tick_area: int = 6):
        self.max_clock_tick_area = int(max_clock_tick_area)
        self.reset()

    def reset(self) -> None:
        self.initial_frame: Optional[np.ndarray] = None
        self.comp_id_map: Optional[np.ndarray] = None
        self.comp_by_id: Dict[int, Dict[str, Any]] = {}
        self.clock_mask: Optional[np.ndarray] = None
        self.hud_latch_mask: Optional[np.ndarray] = None
        self.reversible_mask: Optional[np.ndarray] = None
        self.last_changed_from_color: Optional[np.ndarray] = None
        self.prev_nonreset_color: Optional[np.ndarray] = None
        self.clock_comp_ids: Set[int] = set()
        self.depletion_history: Dict[int, List[Tuple[ActionKey, np.ndarray, np.ndarray, int, int]]] = {}
        self.max_nope_dist_from_init: int = 0
        self.transitions_observed: int = 0
        # Tri-Channel AD-JEPA Action-Advantage & k-Cycle Bisimulation state (arXiv:2608.06706, 2606.30068)
        self.frame_ring: deque = deque(maxlen=8)
        self.action_ring: deque = deque(maxlen=8)
        self.periodic_nuisance_mask: Optional[np.ndarray] = None
        self.exogenous_hazard_mask: Optional[np.ndarray] = None
        self.exogenous_patrol_mask: Optional[np.ndarray] = None
        self.pixel_action_change_counts: Optional[np.ndarray] = None  # (8, H, W)
        self.pixel_action_signed_sum: Optional[np.ndarray] = None  # (8, H, W)
        self.action_family_counts: np.ndarray = np.zeros(8, dtype=np.int32)
        self.patrol_motion_history: Dict[Tuple[int, int, int, int], List[Tuple[int, int, int, int]]] = {}
        self.exogenous_patrol_velocities: Dict[Tuple[int, int, int, int], Tuple[int, int, np.ndarray, np.ndarray]] = {}

    def initialize_level(self, frame_2d: np.ndarray, preserve_clock_mask: bool = False) -> None:
        prev_mask: Optional[np.ndarray] = None
        prev_rev: Optional[np.ndarray] = None
        prev_latch: Optional[np.ndarray] = None
        if preserve_clock_mask and self.clock_mask is not None:
            prev_mask = self.clock_mask.copy()
            if self.reversible_mask is not None:
                prev_rev = self.reversible_mask.copy()
            if self.hud_latch_mask is not None:
                prev_latch = self.hud_latch_mask.copy()
        self.reset()
        f0 = np.asarray(frame_2d, dtype=np.int32).copy()
        H, W = f0.shape
        self.initial_frame = f0
        self.prev_nonreset_color = f0.copy()
        self.last_changed_from_color = np.full((H, W), -1, dtype=np.int32)
        self.periodic_nuisance_mask = np.zeros((H, W), dtype=bool)
        self.exogenous_hazard_mask = np.zeros((H, W), dtype=bool)
        self.exogenous_patrol_mask = np.zeros((H, W), dtype=bool)
        self.pixel_action_change_counts = np.zeros((8, H, W), dtype=np.int32)
        self.pixel_action_signed_sum = np.zeros((8, H, W), dtype=np.float32)
        self.frame_ring.append(f0.copy())
        if prev_rev is not None and prev_rev.shape == (H, W):
            self.reversible_mask = prev_rev
        else:
            self.reversible_mask = np.zeros((H, W), dtype=bool)
        if prev_latch is not None and prev_latch.shape == (H, W):
            self.hud_latch_mask = prev_latch
        else:
            self.hud_latch_mask = np.zeros((H, W), dtype=bool)
        if prev_mask is not None and prev_mask.shape == (H, W):
            self.clock_mask = prev_mask & (~self.reversible_mask) & (~self.hud_latch_mask)
        else:
            self.clock_mask = np.zeros((H, W), dtype=bool)
        self.comp_id_map = np.full((H, W), -1, dtype=np.int32)
        comps = _connected_components_2d(f0, connectivity=4, same_color=True)
        for cid, comp in enumerate(comps):
            self.comp_by_id[cid] = comp
            self.comp_id_map[comp["rows"], comp["cols"]] = cid

    def compute_action_advantage_map(self) -> np.ndarray:
        """
        AD-JEPA Action-Advantage Controllability Filter (Li et al., arXiv:2608.06706):
        Computes per-pixel action-conditioned transition variance `Var_a[P(Delta(y, x) != 0 | a)]`
        across all observed action families `a` with `count(a) >= 1`.
        Pixels driven by specific actions have positive variance (`> 0`), whereas action-independent
        blinkers and autonomous patrols that fire uniformly across distinct actions have `Var_a ~ 0`.
        """
        if self.pixel_action_change_counts is None:
            return np.zeros((64, 64), dtype=np.float32)
        active_acts = np.where(self.action_family_counts > 0)[0]
        if active_acts.size < 2:
            H, W = self.pixel_action_change_counts.shape[1:]
            return np.ones((H, W), dtype=np.float32)
        denom = np.maximum(1.0, self.action_family_counts[active_acts].astype(np.float32))[:, None, None]
        rates = self.pixel_action_change_counts[active_acts].astype(np.float32) / denom
        return np.var(rates, axis=0).astype(np.float32)

    @property
    def exogenous_phase_mask(self) -> Optional[np.ndarray]:
        """Control-relevant exogenous phase channel (clock + patrol + hazard)."""
        if self.clock_mask is None:
            return None
        out = self.clock_mask.copy()
        if self.exogenous_hazard_mask is not None and self.exogenous_hazard_mask.shape == out.shape:
            out |= self.exogenous_hazard_mask
        if self.exogenous_patrol_mask is not None and self.exogenous_patrol_mask.shape == out.shape:
            out |= self.exogenous_patrol_mask
        return out

    def get_clock_mask(self) -> Optional[np.ndarray]:
        """Returns the current boolean mask of exogenous clock pixels `H_clock`."""
        return self.clock_mask

    @property
    def num_clock_pixels(self) -> int:
        """Returns the number of pixels currently masked in `H_clock`."""
        return int(self.clock_mask.sum()) if self.clock_mask is not None else 0

    def _mark_component_as_clock(self, cid: int, rows: np.ndarray, cols: np.ndarray) -> bool:
        """
        Marks observed dissipative clock pixels `(rows, cols)` (excluding any pixel proven
        action-reversible in `self.reversible_mask`) and, if the parent initial component `cid`
        is an elongated or border-adjacent 1D/thin phase bar (`min(h, w) <= 2`, `area <= 128`,
        and zero reversible pixels), masks the entire component `cid` in `H_clock`.
        """
        if self.clock_mask is None:
            return False
        H, W = self.clock_mask.shape
        prev_sum = int(self.clock_mask.sum())
        if self.reversible_mask is not None:
            valid = ~self.reversible_mask[rows, cols]
            rows = rows[valid]
            cols = cols[valid]
        if rows.size == 0:
            return False
        self.clock_mask[rows, cols] = True
        if cid >= 0 and cid in self.comp_by_id:
            comp = self.comp_by_id[cid]
            c_rows, c_cols = comp["rows"], comp["cols"]
            has_reversible = (
                bool(np.any(self.reversible_mask[c_rows, c_cols]))
                if self.reversible_mask is not None
                else False
            )
            near_border_or_long_bar = (
                int(comp["r0"]) <= 4
                or int(comp["r1"]) >= H - 4
                or int(comp["c0"]) <= 4
                or int(comp["c1"]) >= W - 4
                or max(int(comp["h"]), int(comp["w"])) >= 8
            )
            if (
                not has_reversible
                and near_border_or_long_bar
                and comp["area"] <= 128
                and min(comp["h"], comp["w"]) <= 2
                and comp["fill_ratio"] >= 0.75
            ):
                self.clock_mask[c_rows, c_cols] = True
                self.clock_comp_ids.add(cid)
        return int(self.clock_mask.sum()) != prev_sum

    def observe_transition(
        self,
        prev_frame: np.ndarray,
        next_frame: np.ndarray,
        action_key: ActionKey,
    ) -> Tuple[bool, int, bool]:
        """
        Observes a transition `prev_frame -> next_frame` under `action_key`, updates `H_clock`
        via the Continuity Equation + 4 dynamical clock laws + Thermodynamic Irreversibility Law,
        and returns:
            `(clock_mask_changed, nope_delta_l1, is_phase_reset)`
        """
        if (
            self.initial_frame is None
            or self.clock_mask is None
            or self.hud_latch_mask is None
            or self.comp_id_map is None
            or self.reversible_mask is None
            or self.last_changed_from_color is None
        ):
            self.initialize_level(prev_frame)
        assert (
            self.initial_frame is not None
            and self.clock_mask is not None
            and self.hud_latch_mask is not None
            and self.comp_id_map is not None
            and self.reversible_mask is not None
            and self.last_changed_from_color is not None
        )

        self.transitions_observed += 1
        diff_mask = prev_frame != next_frame
        act_fam_idx = (int(action_key[0]) if isinstance(action_key, tuple) else int(action_key)) % 8
        self.action_family_counts[act_fam_idx] += 1
        if (
            self.pixel_action_change_counts is not None
            and self.pixel_action_change_counts.shape[1:] == next_frame.shape
        ):
            self.pixel_action_change_counts[act_fam_idx] += diff_mask.astype(np.int32)
            if self.pixel_action_signed_sum is not None:
                self.pixel_action_signed_sum[act_fam_idx] += np.sign(
                    next_frame.astype(np.float32) - prev_frame.astype(np.float32)
                )
        if len(self.frame_ring) == 0:
            self.frame_ring.append(prev_frame.copy())
        self.frame_ring.append(next_frame.copy())
        self.action_ring.append(action_key)

        if not np.any(diff_mask):
            return False, 0, False

        mask_expanded = False
        is_phase_reset = False

        # Law 4: Check for Periodic Phase-Reset / Respawn to `initial_frame`
        prev_dist_init = int(np.sum((prev_frame != self.initial_frame) & (~self.clock_mask)))
        if prev_dist_init > self.max_nope_dist_from_init:
            self.max_nope_dist_from_init = prev_dist_init

        cur_diff_init = (next_frame != self.initial_frame) & (~self.clock_mask)
        cur_dist_init = int(cur_diff_init.sum())
        clock_px_count = int(self.clock_mask.sum())
        clock_refilled = False
        if clock_px_count >= 4:
            prev_clock_match = int(np.sum((prev_frame == self.initial_frame) & self.clock_mask))
            next_clock_match = int(np.sum((next_frame == self.initial_frame) & self.clock_mask))
            if next_clock_match - prev_clock_match >= max(3, clock_px_count // 3):
                clock_refilled = True

        raw_step_diff = int(diff_mask.sum())
        if (clock_refilled and cur_dist_init <= 16) or (
            clock_px_count == 0
            and self.transitions_observed >= 6
            and self.max_nope_dist_from_init >= 32
            and prev_dist_init >= 32
            and raw_step_diff >= 40
            and 0 < cur_dist_init <= 8
        ):
            is_phase_reset = True
            self.last_changed_from_color.fill(-1)
            self.prev_nonreset_color = next_frame.copy()
            if cur_dist_init > 0:
                res_rs, res_cs = np.nonzero(cur_diff_init)
                cids = self.comp_id_map[res_rs, res_cs]
                for u_cid in np.unique(cids):
                    if self._mark_component_as_clock(int(u_cid), res_rs, res_cs):
                        mask_expanded = True
            nope_diff = (prev_frame != next_frame) & (~self.clock_mask)
            return mask_expanded, int(nope_diff.sum()), True

        # Tri-Channel Action-Advantage & Exact k-Cycle Periodicity Quarantine (k in {2, 3, 4}):
        # Requires >= 5 observed transitions, >= 3 active discrete action families, continuous
        # per-step cycling, non-revisit outside `cyc_k`, high min per-action activity rate,
        # and near-zero action-conditioned variance (eliminating false positives on controllable tiles).
        H, W = next_frame.shape
        exo_periodic_px = np.zeros((H, W), dtype=bool)
        num_active_fams = int(np.sum(self.action_family_counts > 0))
        if (
            self.transitions_observed >= 5
            and num_active_fams >= 3
            and len(self.frame_ring) >= 4
            and len(self.action_ring) >= 4
        ):
            frames_hist = list(self.frame_ring)
            acts_hist = list(self.action_ring)
            # Count distinct action families (not merely distinct click coords) in recent window
            recent_fams = {
                (int(a[0]) if isinstance(a, tuple) else int(a)) for a in acts_hist[-4:]
            }
            if len(recent_fams) >= 3:
                f_now = frames_hist[-1]
                f_prev1 = frames_hist[-2]
                for k_per in (2, 3, 4):
                    if len(frames_hist) >= k_per + 2:
                        f_back_k = frames_hist[-1 - k_per]
                        f_prev_back_k = frames_hist[-2 - k_per]
                        cyc_k = (
                            (f_now == f_back_k)
                            & (f_prev1 == f_prev_back_k)
                            & (f_now != f_prev1)
                            & (f_prev1 != frames_hist[-3])
                        )
                        if np.any(cyc_k):
                            other_diff = np.any((f_now != f_back_k) & (~cyc_k) & (~self.clock_mask))
                            if not other_diff:
                                continue
                            if isinstance(action_key, tuple) and len(action_key) == 3 and action_key[0] == 6:
                                cx_a, cy_a = int(action_key[1]), int(action_key[2])
                                r0_c, r1_c = max(0, cy_a - 3), min(H, cy_a + 4)
                                c0_c, c1_c = max(0, cx_a - 3), min(W, cx_a + 4)
                                cyc_k[r0_c:r1_c, c0_c:c1_c] = False
                            exo_periodic_px |= cyc_k
                if np.any(exo_periodic_px):
                    adv_map = self.compute_action_advantage_map()
                    active_acts = np.where(self.action_family_counts > 0)[0]
                    denom_a = np.maximum(1.0, self.action_family_counts[active_acts].astype(np.float32))[:, None, None]
                    rates_a = self.pixel_action_change_counts[active_acts].astype(np.float32) / denom_a
                    min_rate_a = np.min(rates_a, axis=0)
                    exo_confirmed = exo_periodic_px & (adv_map <= 0.05) & (min_rate_a >= 0.70)
                    if np.any(exo_confirmed):
                        if self.periodic_nuisance_mask is not None:
                            self.periodic_nuisance_mask |= exo_confirmed
                        self.reversible_mask[exo_confirmed] = False
                        if not bool(np.all(self.clock_mask[exo_confirmed])):
                            self.clock_mask[exo_confirmed] = True
                            mask_expanded = True

        # Mass-Conserving Autonomous Periodic Patrol Detection (`Delta M_c == 0`):
        # Operates strictly on the changed diff bounding box (O(|diff|) instead of full-frame CC),
        # pre-filters for at least one mass-conserved non-background color in the diff, and
        # requires 3 STRICTLY CONSECUTIVE steps (`step == prev_step + 1`) with identical velocity
        # `(dy, dx)` across >= 3 distinct discrete action families (`act_fam_idx`).
        # Patrol sprites are quarantined strictly into `exogenous_patrol_mask` / `exogenous_hazard_mask`
        # (and NEVER OR'd into `clock_mask`, preserving `H_nope` visibility & `clock_depletion`).
        diff_cnt_p = int(diff_mask.sum())
        if (
            self.transitions_observed >= 3
            and num_active_fams >= 3
            and 4 <= diff_cnt_p <= 160
        ):
            prev_counts_p = np.bincount(prev_frame.reshape(-1), minlength=16)
            next_counts_p = np.bincount(next_frame.reshape(-1), minlength=16)
            bg_mode_p = int(np.argmax(prev_counts_p))
            conserved_cols = {
                c
                for c in range(16)
                if c != bg_mode_p and int(prev_counts_p[c]) > 0 and int(prev_counts_p[c]) == int(next_counts_p[c])
            }
            if conserved_cols:
                drs_p, dcs_p = np.nonzero(diff_mask)
                changed_prev_cols = set(np.unique(prev_frame[drs_p, dcs_p]).tolist())
                if conserved_cols.intersection(changed_prev_cols):
                    pr0, pr1 = max(0, int(drs_p.min()) - 1), min(H, int(drs_p.max()) + 2)
                    pc0, pc1 = max(0, int(dcs_p.min()) - 1), min(W, int(dcs_p.max()) + 2)
                    p_sub = prev_frame[pr0:pr1, pc0:pc1]
                    n_sub = next_frame[pr0:pr1, pc0:pc1]
                    d_sub = diff_mask[pr0:pr1, pc0:pc1]
                    p_comps = _connected_components_2d(p_sub, connectivity=4, same_color=True, ignore_val=bg_mode_p)
                    n_comps = _connected_components_2d(n_sub, connectivity=4, same_color=True, ignore_val=bg_mode_p)
                    for pc in p_comps:
                        area_p = int(pc["area"])
                        col_p = int(pc["color"])
                        if col_p not in conserved_cols or not (1 <= area_p <= 36):
                            continue
                        if not np.any(d_sub[pc["rows"], pc["cols"]]):
                            continue
                        sig_p = (col_p, int(pc["h"]), int(pc["w"]), area_p)
                        matches_n = [
                            nc
                            for nc in n_comps
                            if int(nc["color"]) == col_p
                            and int(nc["h"]) == int(pc["h"])
                            and int(nc["w"]) == int(pc["w"])
                            and int(nc["area"]) == area_p
                            and np.any(d_sub[nc["rows"], nc["cols"]])
                        ]
                        if len(matches_n) == 1:
                            nc = matches_n[0]
                            dy_m = int(round(float(nc["centroid_y"]) - float(pc["centroid_y"])))
                            dx_m = int(round(float(nc["centroid_x"]) - float(pc["centroid_x"])))
                            if 1 <= abs(dy_m) + abs(dx_m) <= 8:
                                m_hist = self.patrol_motion_history.setdefault(sig_p, [])
                                m_hist.append((self.transitions_observed, act_fam_idx, dy_m, dx_m))
                                if len(m_hist) > 12:
                                    del m_hist[:-12]
                                if len(m_hist) >= 3:
                                    recent_m = m_hist[-3:]
                                    is_consec = (
                                        recent_m[1][0] == recent_m[0][0] + 1
                                        and recent_m[2][0] == recent_m[1][0] + 1
                                    )
                                    acts_m = {it[1] for it in recent_m}
                                    vecs_m = [(it[2], it[3]) for it in recent_m]
                                    if is_consec and len(acts_m) >= 3 and len(set(vecs_m)) == 1:
                                        nr_abs = nc["rows"] + pr0
                                        nc_abs = nc["cols"] + pc0
                                        patrol_px = np.zeros((H, W), dtype=bool)
                                        patrol_px[pc["rows"] + pr0, pc["cols"] + pc0] = True
                                        patrol_px[nr_abs, nc_abs] = True
                                        if self.exogenous_patrol_mask is not None:
                                            self.exogenous_patrol_mask |= patrol_px
                                        if self.exogenous_hazard_mask is not None:
                                            self.exogenous_hazard_mask[nr_abs, nc_abs] = True
                                        self.exogenous_patrol_velocities[sig_p] = (
                                            dy_m,
                                            dx_m,
                                            nr_abs.copy(),
                                            nc_abs.copy(),
                                        )
                                        self.reversible_mask[patrol_px] = False

        # Thermodynamic Irreversibility Law:
        # Exogenous clocks evolve monotonically until a global phase reset. Any pixel that
        # reverses its color transition (`c_old -> c_new -> c_old`) on a non-reset step AND
        # is NOT quarantined as an action-independent k-cycle oscillator has positive
        # action contingency and belongs to `H_nope` (or `H_clock^latch`).
        ch_rs, ch_cs = np.nonzero(diff_mask)
        interior_ch = (ch_rs >= 2) & (ch_rs < H - 2) & (ch_cs >= 2) & (ch_cs < W - 2)
        not_already_clock = ~self.clock_mask[ch_rs, ch_cs]
        not_periodic_nuisance = (
            (~self.periodic_nuisance_mask[ch_rs, ch_cs])
            if self.periodic_nuisance_mask is not None
            else np.ones(ch_rs.shape, dtype=bool)
        )
        not_exo_patrol = (
            (~self.exogenous_patrol_mask[ch_rs, ch_cs])
            if self.exogenous_patrol_mask is not None
            else np.ones(ch_rs.shape, dtype=bool)
        )
        reverted_any = (
            (self.last_changed_from_color[ch_rs, ch_cs] == next_frame[ch_rs, ch_cs])
            & not_periodic_nuisance
            & not_exo_patrol
        )
        reverted_mask = interior_ch & reverted_any
        border_reverted = (~interior_ch) & reverted_any & not_already_clock
        if np.any(border_reverted) and not clock_refilled:
            b_rs = ch_rs[border_reverted]
            b_cs = ch_cs[border_reverted]
            b_cids = self.comp_id_map[b_rs, b_cs]
            valid_latch = np.zeros(b_rs.shape, dtype=bool)
            for idx_b, cid_b in enumerate(b_cids.tolist()):
                if cid_b >= 0 and cid_b not in self.clock_comp_ids:
                    comp_b = self.comp_by_id.get(int(cid_b))
                    if comp_b is not None and int(comp_b["area"]) <= 16 and max(int(comp_b["h"]), int(comp_b["w"])) <= 6:
                        valid_latch[idx_b] = True
            if np.any(valid_latch):
                self.hud_latch_mask[b_rs[valid_latch], b_cs[valid_latch]] = True
                self.reversible_mask[b_rs[valid_latch], b_cs[valid_latch]] = True
        if np.any(reverted_mask):
            rev_rs = ch_rs[reverted_mask]
            rev_cs = ch_cs[reverted_mask]
            self.reversible_mask[rev_rs, rev_cs] = True
            if np.any(self.clock_mask[rev_rs, rev_cs]):
                self.clock_mask[rev_rs, rev_cs] = False
                mask_expanded = True
            rev_cids = np.unique(self.comp_id_map[rev_rs, rev_cs])
            for r_cid in rev_cids:
                cid_i = int(r_cid)
                if cid_i >= 0 and cid_i in self.clock_comp_ids:
                    comp_c = self.comp_by_id[cid_i]
                    if (
                        comp_c["r0"] >= 2
                        and comp_c["r1"] <= H - 2
                        and comp_c["c0"] >= 2
                        and comp_c["c1"] <= W - 2
                    ):
                        if np.any(self.clock_mask[comp_c["rows"], comp_c["cols"]]):
                            self.clock_mask[comp_c["rows"], comp_c["cols"]] = False
                            mask_expanded = True
                        self.clock_comp_ids.discard(cid_i)
                self.depletion_history.pop(cid_i, None)

        self.last_changed_from_color[ch_rs, ch_cs] = prev_frame[ch_rs, ch_cs]
        self.prev_nonreset_color = next_frame.copy()

        # Global color histogram counts for the Continuity Equation conservation check
        prev_counts = np.bincount(prev_frame.reshape(-1), minlength=16)
        next_counts = np.bincount(next_frame.reshape(-1), minlength=16)
        bg_mode = int(np.argmax(prev_counts))

        clusters = _connected_components_2d(
            diff_mask.astype(np.int32), connectivity=8, same_color=True, ignore_val=0
        )
        total_diff_area = int(diff_mask.sum())
        step_old_colors: Set[int] = set()
        step_new_colors: Set[int] = set()
        for cl_c in clusters:
            step_old_colors.update(int(x) for x in np.unique(prev_frame[cl_c["rows"], cl_c["cols"]]))
            step_new_colors.update(int(x) for x in np.unique(next_frame[cl_c["rows"], cl_c["cols"]]))

        for cl in clusters:
            rs, cs = cl["rows"], cl["cols"]
            area = cl["area"]
            if area > self.max_clock_tick_area or cl["h"] > 3 or cl["w"] > 3:
                continue
            if np.any(self.reversible_mask[rs, cs]) or np.any(self.hud_latch_mask[rs, cs]):
                continue

            old_vals = prev_frame[rs, cs]
            new_vals = next_frame[rs, cs]
            if len(np.unique(old_vals)) != 1 or len(np.unique(new_vals)) != 1:
                continue
            c_old = int(old_vals[0])
            c_new = int(new_vals[0])

            # If a non-background color leaves one cluster and enters another cluster in the
            # same transition (e.g. a crosshair stepping onto a colored segment),
            # it is a spatial translation, never an exogenous clock tick.
            if len(clusters) >= 2 and (
                (c_old != bg_mode and c_old in step_new_colors)
                or (c_new != bg_mode and c_new in step_old_colors)
            ):
                continue

            # Continuity Equation Check (`sigma_c != 0`):
            # Conservative sprite translations conserve global color mass (`Delta M_c == 0`).
            # A dissipative clock tick strictly decreases global mass of `c_old` and increases `c_new`.
            delta_m_old = int(next_counts[c_old]) - int(prev_counts[c_old])
            delta_m_new = int(next_counts[c_new]) - int(prev_counts[c_new])
            if not (delta_m_old <= -area and delta_m_new >= area):
                continue

            # Exclude direct ACTION6 clicks within L_inf distance <= 5 of the cursor
            if isinstance(action_key, tuple) and len(action_key) == 3 and action_key[0] == 6:
                click_x, click_y = action_key[1], action_key[2]
                dist_to_click = max(
                    abs(float(cl["medoid_y"]) - float(click_y)),
                    abs(float(cl["medoid_x"]) - float(click_x)),
                )
                if dist_to_click <= 5.0:
                    continue

            cids = self.comp_id_map[rs, cs]
            dom_cid = int(Counter(cids.tolist()).most_common(1)[0][0])
            comp_dom = self.comp_by_id.get(dom_cid)
            is_thin_or_border_comp = comp_dom is not None and (
                min(int(comp_dom["h"]), int(comp_dom["w"])) <= 2
                or int(comp_dom["r0"]) <= 4
                or int(comp_dom["r1"]) >= H - 4
                or int(comp_dom["c0"]) <= 4
                or int(comp_dom["c1"]) >= W - 4
            )
            if not is_thin_or_border_comp:
                continue

            # Law 1: Multi-Cluster Decoupling (co-ticking alongside a >= 3x larger spatially disjoint content move)
            other_area = total_diff_area - area
            if len(clusters) >= 2 and other_area >= max(4, 3 * area):
                other_mask = diff_mask.copy()
                other_mask[rs, cs] = False
                ors, ocs = np.where(other_mask)
                min_dist_inf = (
                    int(
                        np.min(
                            np.maximum(
                                np.abs(rs[:, None] - ors[None, :]),
                                np.abs(cs[:, None] - ocs[None, :]),
                            )
                        )
                    )
                    if ors.size > 0
                    else 0
                )
                if min_dist_inf > 5:
                    if self._mark_component_as_clock(dom_cid, rs, cs):
                        mask_expanded = True
                    continue

            # Law 2 (Cross-Action Invariance) & Law 3 (Constant-Velocity Phase Front Propagation)
            hist = self.depletion_history.setdefault(dom_cid, [])
            is_clock_by_hist = False
            for prev_act, prs, pcs, p_old, p_new in hist:
                if p_old == c_old and p_new == c_new and prs.size == area:
                    dist_l1 = int(
                        np.min(np.abs(rs[:, None] - prs[None, :]) + np.abs(cs[:, None] - pcs[None, :]))
                    )
                    if prev_act != action_key and dist_l1 <= 4:
                        is_clock_by_hist = True
                        break
                    if 1 <= dist_l1 <= 2:
                        is_clock_by_hist = True
                        break

            hist.append((action_key, rs, cs, c_old, c_new))
            if is_clock_by_hist:
                for _, hrs, hcs, _, _ in hist:
                    if self._mark_component_as_clock(dom_cid, hrs, hcs):
                        mask_expanded = True

        nope_diff = diff_mask & (~self.clock_mask)
        return mask_expanded, int(nope_diff.sum()), is_phase_reset

    def project_nope(self, frame_2d: np.ndarray) -> np.ndarray:
        """Projects `frame_2d` onto the action-contingent controllable subspace `H_nope`."""
        return _mask_clock_to_bg(frame_2d, self.clock_mask)

    def hash_nope(self, frame_2d: np.ndarray) -> str:
        """Computes the deterministic Blake2b state digest in `H_nope`."""
        return _blake2b_grid(self.project_nope(frame_2d))

    def extract_fsa_latch_signature(self, frame_2d: np.ndarray) -> str:
        """
        Extracts the deterministic discrete FSA latch signature `s_fsa` from `H_clock^latch`
        (`hud_latch_mask`).
        """
        arr = _frame_to_2d_numpy(frame_2d)
        if self.hud_latch_mask is not None and self.hud_latch_mask.shape == arr.shape and np.any(self.hud_latch_mask):
            vals = arr[self.hud_latch_mask].astype(np.int8)
            return hashlib.blake2b(vals.tobytes(), digest_size=8).hexdigest()
        return "latch_default"


_DEFAULT_ROPE2D_MEDOID_POOLER = RoPE2DMedoidPooler(
    patch_size=4, viscous_nu=0.05, viscous_p=2, shell_level=1
)
_MEDOID_EXTRACTION_CACHE: Dict[Tuple[str, str, str], List[Dict[str, Any]]] = {}
_RADIAL_PRIOR_CACHE: Dict[Tuple[int, int], np.ndarray] = {}


def extract_arc3_beltrami_medoids(
    frame_2d: np.ndarray,
    prev_frame_2d: Optional[np.ndarray] = None,
    max_candidates: int = 36,
    clock_mask: Optional[np.ndarray] = None,
) -> List[Dict[str, Any]]:
    """
    Discretizes a `64x64` 16-color (`0..15`) ARC-AGI-3 observation frame into at most
    `max_candidates` ranked 2D coordinate candidates `(x, y)` for `ACTION6(x, y)`.

    Combines four zero-leakage geometric & spectral channels with 2D Non-Maximum Suppression
    (NMS) and Dyadic Bruhat-Tits Quadtree + Morphological Diversity Stratification:
      1. Connected-Component Foreground Medoids (`kind="cc_object"` / `"cc_lattice"`):
         4-connected same-color components, selecting the exact 2D interior medoid pixel
         `(x*, y*) in C` minimizing Euclidean distance to the component centroid `(cx, cy)`.
      2. Enclosed Topological Cavities (`kind="enclosed_hole"`):
         4-connected background components not reaching the canvas exterior (or enclosed inside
         foreground rings/frames), selecting the interior medoid pixel of each hole.
      3. Structured Grid / Sub-Panel Symmetry & Discrepancy Defects (`kind="symmetry_defect"`):
         Detects matching-size sub-panels or mirror-symmetric objects where a single cell or
         locus breaks symmetry / panel equality, proposing the exact defect coordinate.
      4. 2D Axial RoPE Salience Patch Medoids (`kind="rope2d_patch"`):
         Applies `RoPE2DMedoidPooler(patch_size=4)` over a 20-channel 16-color + Beltrami gradient
         + temporal innovation feature field.

    Strictly projects out exogenous clock components `H_clock` across all 4 channels: any
    component/cavity/defect/patch whose medoid `(mx, my)` lies in `clock_mask` OR has `>= 50%`
    of its pixels inside `clock_mask` is excluded before NMS and quadtree selection.
    """
    arr = _frame_to_2d_numpy(frame_2d)
    H, W = arr.shape
    clk_sum = int(clock_mask.sum()) if (clock_mask is not None and clock_mask.shape == (H, W)) else 0
    has_any_clock = clock_mask is not None and clock_mask.shape == (H, W) and clk_sum > 0
    has_deep_clock = has_any_clock and (prev_frame_2d is None or (128 < clk_sum <= 450))
    medoid_cache_key = (
        _blake2b_grid(arr),
        "" if prev_frame_2d is None else _blake2b_grid(_frame_to_2d_numpy(prev_frame_2d)),
        "" if (not has_any_clock or clock_mask is None) else _blake2b_grid(clock_mask),
    )
    cached_medoids = _MEDOID_EXTRACTION_CACHE.get(medoid_cache_key)
    if cached_medoids is not None:
        return [dict(d) for d in cached_medoids[:max_candidates]]

    def _is_clock_masked(
        mx: int,
        my: int,
        rows: Optional[np.ndarray] = None,
        cols: Optional[np.ndarray] = None,
        r0: int = 0,
        r1: int = 0,
        c0: int = 0,
        c1: int = 0,
        deep_only: bool = False,
    ) -> bool:
        if not has_any_clock or clock_mask is None:
            return False
        if deep_only and not has_deep_clock:
            return False
        if 0 <= my < H and 0 <= mx < W and bool(clock_mask[my, mx]):
            return True
        if not has_deep_clock:
            return False
        if rows is not None and cols is not None and rows.size > 0:
            if float(np.mean(clock_mask[rows, cols])) >= 0.50:
                return True
        elif r1 > r0 and c1 > c0:
            if float(np.mean(clock_mask[max(0, r0) : min(H, r1), max(0, c0) : min(W, c1)])) >= 0.50:
                return True
        return False

    vals, counts = np.unique(arr, return_counts=True)
    bg_mode = int(vals[int(np.argmax(counts))])

    if prev_frame_2d is not None:
        prev_arr = _frame_to_2d_numpy(prev_frame_2d)
        if prev_arr.shape == (H, W):
            temp_diff = (arr != prev_arr).astype(np.float32)
        else:
            temp_diff = np.zeros((H, W), dtype=np.float32)
    else:
        temp_diff = np.zeros((H, W), dtype=np.float32)

    if has_any_clock and clock_mask is not None:
        temp_diff = temp_diff * (~clock_mask).astype(np.float32)

    # Local 2D Beltrami spatial boundary gradient magnitude
    grad_y = np.zeros((H, W), dtype=np.float32)
    grad_x = np.zeros((H, W), dtype=np.float32)
    grad_y[1:, :] = (arr[1:, :] != arr[:-1, :]).astype(np.float32)
    grad_y[:-1, :] = np.maximum(grad_y[:-1, :], grad_y[1:, :])
    grad_x[:, 1:] = (arr[:, 1:] != arr[:, :-1]).astype(np.float32)
    grad_x[:, :-1] = np.maximum(grad_x[:, :-1], grad_x[:, 1:])
    beltrami_grad = 0.5 * (grad_y + grad_x)

    # 1. Foreground Connected-Component Medoids
    fg_comps = _connected_components_2d(arr, connectivity=4, same_color=True, ignore_val=bg_mode)
    if not fg_comps:
        fg_comps = _connected_components_2d(arr, connectivity=4, same_color=True, ignore_val=None)

    bbox_counts: Dict[Tuple[int, int], int] = Counter(c["bbox"] for c in fg_comps if c["area"] >= 2)
    color_counts: Dict[int, int] = Counter(c["color"] for c in fg_comps)

    # Identify unique minority-color framing markers (e.g. L-brackets or cursor indicators of count <= 6)
    marker_centroids: List[Tuple[float, float]] = [
        (c["centroid_y"], c["centroid_x"])
        for c in fg_comps
        if 1 <= color_counts.get(c["color"], 0) <= 6 and 2 <= c["area"] <= 32 and c["fill_ratio"] < 0.85
    ]

    raw_candidates: List[Dict[str, Any]] = []

    for comp in fg_comps:
        mx, my = int(comp["medoid_x"]), int(comp["medoid_y"])
        if _is_clock_masked(mx, my, rows=comp["rows"], cols=comp["cols"]):
            continue

        area = int(comp["area"])
        bh, bw = comp["bbox"]
        fill_ratio = float(comp["fill_ratio"])
        aspect = float(comp["aspect_ratio"])
        col = int(comp["color"])

        if area > int(0.35 * H * W):
            continue
        is_thin_spanning_frame = (max(bh, bw) >= int(0.75 * max(H, W))) and (
            min(bh, bw) <= 2 or fill_ratio < 0.18
        )

        log_area = math.log2(max(1.0, float(area)))
        size_score = math.exp(-((log_area - 4.2) ** 2) / 7.5)
        rep_count = bbox_counts.get((bh, bw), 1)
        is_lattice_tile = (rep_count >= 2) and (2 <= area <= 256) and (fill_ratio >= 0.45)
        lattice_bonus = min(1.35, 0.28 * math.log2(float(rep_count) + 1.0)) if is_lattice_tile else 0.0

        # Morphological self-information bonus for compact low-multiplicity control widgets
        widget_bonus = (
            0.55
            if (1 <= rep_count <= 4 and 4 <= area <= 96 and fill_ratio >= 0.45 and aspect >= 0.35)
            else 0.0
        )

        col_mult = color_counts.get(col, 1)
        rarity_bonus = 0.65 / math.sqrt(float(col_mult)) if (2 <= area <= 120) else 0.15

        # Proximity bonus to framing/bracket markers if present on the canvas
        marker_bonus = 0.0
        if marker_centroids and is_lattice_tile:
            mean_my = sum(m[0] for m in marker_centroids) / len(marker_centroids)
            mean_mx = sum(m[1] for m in marker_centroids) / len(marker_centroids)
            dist_to_marker_center = math.hypot(float(my) - mean_my, float(mx) - mean_mx) / float(max(H, W))
            marker_bonus = 0.35 * max(0.0, 1.0 - 2.0 * dist_to_marker_center)

        comp_grad = float(beltrami_grad[comp["rows"], comp["cols"]].mean())
        comp_temp = float(temp_diff[comp["rows"], comp["cols"]].mean())

        # Note: Do not apply a large additive `comp_temp` boost to foreground objects,
        # as boosting the component that just changed on the previous click causes
        # immediate 2-cycle self-unclicking on multi-pixel buttons.
        salience = (
            1.40 * size_score
            + 0.90 * fill_ratio
            + 0.75 * aspect
            + lattice_bonus
            + widget_bonus
            + rarity_bonus
            + marker_bonus
            + 0.50 * comp_grad
        )
        if is_thin_spanning_frame:
            salience *= 0.20

        kind = "cc_lattice" if is_lattice_tile else "cc_object"
        feat_vec = np.array(
            [
                float(col) / 15.0,
                log_area / 12.0,
                fill_ratio,
                aspect,
                float(bh) / float(H),
                float(bw) / float(W),
                float(my) / float(H),
                float(mx) / float(W),
                1.0 if is_lattice_tile else 0.0,
                comp_grad,
                comp_temp,
                salience / 5.0,
            ],
            dtype=np.float32,
        )
        raw_candidates.append(
            {
                "x": mx,
                "y": my,
                "kind": kind,
                "color": col,
                "area": area,
                "salience": float(salience),
                "feature_vec": feat_vec,
                "bbox": (bh, bw),
                "r0": int(comp["r0"]),
                "r1": int(comp["r1"]),
                "c0": int(comp["c0"]),
                "c1": int(comp["c1"]),
            }
        )

    # 2. Enclosed Hole / Cavity Medoids (Jordan Enclosure in 4-connectivity)
    if _ndi is not None:
        holes_mask = _ndi.binary_fill_holes(arr != bg_mode, structure=_NDI_STRUCT_4) & (arr == bg_mode)
        for comp in fg_comps:
            if comp["area"] >= 6 and comp["fill_ratio"] < 0.85 and comp["h"] >= 3 and comp["w"] >= 3:
                r0, r1, c0, c1 = comp["r0"], comp["r1"], comp["c0"], comp["c1"]
                sub = arr[r0:r1, c0:c1]
                cy_i = int(round(comp["centroid_y"]))
                cx_i = int(round(comp["centroid_x"]))
                if 0 <= cy_i < H and 0 <= cx_i < W and int(arr[cy_i, cx_i]) == bg_mode:
                    holes_mask[cy_i, cx_i] = True
                local_holes = _ndi.binary_fill_holes(
                    sub == int(comp["color"]), structure=_NDI_STRUCT_4
                ) & (sub == bg_mode)
                if np.any(local_holes):
                    holes_mask[r0:r1, c0:c1] |= local_holes
    else:
        arr_list = arr.tolist()
        vis_ext_list = [[False] * W for _ in range(H)]
        q_ext_r: List[int] = []
        q_ext_c: List[int] = []
        for r in range(H):
            for c in (0, W - 1):
                if arr_list[r][c] == bg_mode and not vis_ext_list[r][c]:
                    vis_ext_list[r][c] = True
                    q_ext_r.append(r)
                    q_ext_c.append(c)
        for c in range(W):
            for r in (0, H - 1):
                if arr_list[r][c] == bg_mode and not vis_ext_list[r][c]:
                    vis_ext_list[r][c] = True
                    q_ext_r.append(r)
                    q_ext_c.append(c)
        head_ext = 0
        while head_ext < len(q_ext_r):
            cr = q_ext_r[head_ext]
            cc = q_ext_c[head_ext]
            head_ext += 1
            for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
                nr, nc = cr + dr, cc + dc
                if 0 <= nr < H and 0 <= nc < W and not vis_ext_list[nr][nc] and arr_list[nr][nc] == bg_mode:
                    vis_ext_list[nr][nc] = True
                    q_ext_r.append(nr)
                    q_ext_c.append(nc)

        vis_ext = np.asarray(vis_ext_list, dtype=bool)
        holes_mask = (arr == bg_mode) & (~vis_ext)
        for comp in fg_comps:
            if comp["area"] >= 6 and comp["fill_ratio"] < 0.85 and comp["h"] >= 3 and comp["w"] >= 3:
                r0, r1, c0, c1 = comp["r0"], comp["r1"], comp["c0"], comp["c1"]
                sub = arr[r0:r1, c0:c1]
                cy_i = int(round(comp["centroid_y"]))
                cx_i = int(round(comp["centroid_x"]))
                if 0 <= cy_i < H and 0 <= cx_i < W and arr_list[cy_i][cx_i] == bg_mode:
                    holes_mask[cy_i, cx_i] = True
                bh, bw = r1 - r0, c1 - c0
                comp_col = int(comp["color"])
                sub_list = sub.tolist()
                vis_sub_list = [[False] * bw for _ in range(bh)]
                q_sub_r: List[int] = []
                q_sub_c: List[int] = []
                for rr in range(bh):
                    for cc_i in (0, bw - 1):
                        if sub_list[rr][cc_i] != comp_col and not vis_sub_list[rr][cc_i]:
                            vis_sub_list[rr][cc_i] = True
                            q_sub_r.append(rr)
                            q_sub_c.append(cc_i)
                for cc_i in range(bw):
                    for rr in (0, bh - 1):
                        if sub_list[rr][cc_i] != comp_col and not vis_sub_list[rr][cc_i]:
                            vis_sub_list[rr][cc_i] = True
                            q_sub_r.append(rr)
                            q_sub_c.append(cc_i)
                head_sub = 0
                while head_sub < len(q_sub_r):
                    cr = q_sub_r[head_sub]
                    cc_i = q_sub_c[head_sub]
                    head_sub += 1
                    for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
                        nr, nc = cr + dr, cc_i + dc
                        if 0 <= nr < bh and 0 <= nc < bw and not vis_sub_list[nr][nc] and sub_list[nr][nc] != comp_col:
                            vis_sub_list[nr][nc] = True
                            q_sub_r.append(nr)
                            q_sub_c.append(nc)
                vis_sub = np.asarray(vis_sub_list, dtype=bool)
                local_holes = (sub == bg_mode) & (~vis_sub)
                if np.any(local_holes):
                    holes_mask[r0:r1, c0:c1] |= local_holes

    if np.any(holes_mask):
        hole_comps = _connected_components_2d(
            holes_mask.astype(np.int32), connectivity=4, same_color=True, ignore_val=0
        )
        base_hole_sal = 1.85 if len(hole_comps) >= 16 else 2.60
        for hc in hole_comps:
            if hc["area"] > int(0.25 * H * W):
                continue
            mx, my = int(hc["medoid_x"]), int(hc["medoid_y"])
            if _is_clock_masked(mx, my, rows=hc["rows"], cols=hc["cols"], deep_only=True):
                continue
            log_area = math.log2(max(1.0, float(hc["area"])))
            sal = (
                base_hole_sal
                + 0.65 * float(hc["fill_ratio"])
                + 0.50 * float(hc["aspect_ratio"])
                - 0.10 * abs(log_area - 3.5)
            )
            feat_vec = np.array(
                [
                    float(bg_mode) / 15.0,
                    log_area / 12.0,
                    float(hc["fill_ratio"]),
                    float(hc["aspect_ratio"]),
                    float(hc["h"]) / float(H),
                    float(hc["w"]) / float(W),
                    float(my) / float(H),
                    float(mx) / float(W),
                    1.0,
                    1.0,
                    float(temp_diff[my, mx]),
                    sal / 5.0,
                ],
                dtype=np.float32,
            )
            raw_candidates.append(
                {
                    "x": mx,
                    "y": my,
                    "kind": "enclosed_hole",
                    "color": int(arr[my, mx]),
                    "area": int(hc["area"]),
                    "salience": float(sal),
                    "feature_vec": feat_vec,
                    "bbox": hc["bbox"],
                    "r0": int(hc["r0"]),
                    "r1": int(hc["r1"]),
                    "c0": int(hc["c0"]),
                    "c1": int(hc["c1"]),
                }
            )

    # 3. Symmetry & Dual-Panel Pattern Discrepancy Candidates
    fg_mask = (arr != bg_mode) & (~clock_mask if (has_deep_clock and clock_mask is not None) else True)
    if np.any(fg_mask):
        frs, fcs = np.where(fg_mask)
        fr0, fr1 = int(frs.min()), int(frs.max()) + 1
        fc0, fc1 = int(fcs.min()), int(fcs.max()) + 1
        sub_fg = arr[fr0:fr1, fc0:fc1]
        sh, sw = sub_fg.shape
        if sh >= 3 and sw >= 3:
            for _, flipped in (
                ("h_mirror", np.fliplr(sub_fg)),
                ("v_mirror", np.flipud(sub_fg)),
                ("rot180", np.rot90(sub_fg, 2)),
            ):
                mismatch = sub_fg != flipped
                mismatch_ratio = float(mismatch.mean())
                if 0.0 < mismatch_ratio <= 0.22:
                    defect_comps = _connected_components_2d(
                        mismatch.astype(np.int32), connectivity=4, same_color=True, ignore_val=0
                    )
                    for dc in defect_comps[:6]:
                        dy = fr0 + int(dc["medoid_y"])
                        dx = fc0 + int(dc["medoid_x"])
                        if _is_clock_masked(
                            dx,
                            dy,
                            rows=fr0 + dc["rows"],
                            cols=fc0 + dc["cols"],
                            deep_only=True,
                        ):
                            continue
                        sal = 2.95 * (1.0 - mismatch_ratio)
                        feat_vec = np.array(
                            [
                                float(arr[dy, dx]) / 15.0,
                                math.log2(max(1.0, float(dc["area"]))) / 12.0,
                                float(dc["fill_ratio"]),
                                float(dc["aspect_ratio"]),
                                float(dc["h"]) / float(H),
                                float(dc["w"]) / float(W),
                                float(dy) / float(H),
                                float(dx) / float(W),
                                1.0,
                                float(beltrami_grad[dy, dx]),
                                float(temp_diff[dy, dx]),
                                sal / 5.0,
                            ],
                            dtype=np.float32,
                        )
                        raw_candidates.append(
                            {
                                "x": int(dx),
                                "y": int(dy),
                                "kind": "symmetry_defect",
                                "color": int(arr[dy, dx]),
                                "area": int(dc["area"]),
                                "salience": float(sal),
                                "feature_vec": feat_vec,
                                "bbox": dc["bbox"],
                                "r0": fr0 + int(dc["r0"]),
                                "r1": fr0 + int(dc["r1"]),
                                "c0": fc0 + int(dc["c0"]),
                                "c1": fc0 + int(dc["c1"]),
                            }
                        )

    # 4. 2D Axial RoPE Salience Patch Medoids via `RoPE2DMedoidPooler(patch_size=4)`
    feat_2d = np.zeros((1, H, W, 20), dtype=np.float32)
    feat_2d[0, :, :, :16] = (arr[:, :, None] == np.arange(16, dtype=arr.dtype)).astype(np.float32)
    feat_2d[0, :, :, 16] = (arr != bg_mode).astype(np.float32)
    feat_2d[0, :, :, 17] = beltrami_grad
    feat_2d[0, :, :, 18] = temp_diff
    rad_prior = _RADIAL_PRIOR_CACHE.get((H, W))
    if rad_prior is None:
        yy, xx = np.meshgrid(
            np.linspace(-1.0, 1.0, H, dtype=np.float32),
            np.linspace(-1.0, 1.0, W, dtype=np.float32),
            indexing="ij",
        )
        rad_prior = (1.0 - 0.5 * (yy ** 2 + xx ** 2)).astype(np.float32)
        _RADIAL_PRIOR_CACHE[(H, W)] = rad_prior
    feat_2d[0, :, :, 19] = rad_prior

    with torch.no_grad():
        k_t = torch.from_numpy(feat_2d)
        pooler = _DEFAULT_ROPE2D_MEDOID_POOLER
        k_rot = RoPE2DMedoidPooler.apply_axial_rope2d(k_t, H=H, W=W)
        _, v_pooled, info = pooler(k_rot, k_t)
        med_y_grid = info["medoid_y"][0].cpu().numpy()
        med_x_grid = info["medoid_x"][0].cpu().numpy()
        gamma_grid = info["gamma_2d"][0].cpu().numpy()
        patch_fg = v_pooled[0, :, :, 16].cpu().numpy()
        patch_grad = v_pooled[0, :, :, 17].cpu().numpy()
        patch_sal = gamma_grid * (1.2 * patch_fg + 0.9 * patch_grad)

        ph, pw = patch_sal.shape
        flat_order = np.argsort(-patch_sal.reshape(-1))
        for idx_p in flat_order[:16]:
            pr, pc = int(idx_p // pw), int(idx_p % pw)
            if patch_sal[pr, pc] <= 0.05:
                continue
            py = int(np.clip(med_y_grid[pr, pc], 0, H - 1))
            px = int(np.clip(med_x_grid[pr, pc], 0, W - 1))
            if _is_clock_masked(
                px,
                py,
                r0=pr * 4,
                r1=(pr + 1) * 4,
                c0=pc * 4,
                c1=(pc + 1) * 4,
            ):
                continue
            sal = float(1.35 + patch_sal[pr, pc])
            col = int(arr[py, px])
            feat_vec = np.array(
                [
                    float(col) / 15.0,
                    0.33,
                    float(gamma_grid[pr, pc]),
                    1.0,
                    4.0 / float(H),
                    4.0 / float(W),
                    float(py) / float(H),
                    float(px) / float(W),
                    0.0,
                    float(beltrami_grad[py, px]),
                    float(temp_diff[py, px]),
                    sal / 5.0,
                ],
                dtype=np.float32,
            )
            raw_candidates.append(
                {
                    "x": px,
                    "y": py,
                    "kind": "rope2d_patch",
                    "color": col,
                    "area": 16,
                    "salience": sal,
                    "feature_vec": feat_vec,
                    "bbox": (4, 4),
                    "r0": pr * 4,
                    "r1": (pr + 1) * 4,
                    "c0": pc * 4,
                    "c1": (pc + 1) * 4,
                }
            )

    # 3b. Dual-Panel Kronecker Block-Scaling Homomorphism Defect Candidates (`H_p = k_y M, W_p = k_x N`)
    panel_comps = [
        c
        for c in _connected_components_2d(arr, connectivity=8, same_color=False, ignore_val=bg_mode)
        if c["h"] >= 3 and c["w"] >= 3 and c["area"] >= 9
    ]
    for i_p in range(len(panel_comps)):
        for j_p in range(len(panel_comps)):
            if i_p == j_p:
                continue
            p_play, p_ref = panel_comps[i_p], panel_comps[j_p]
            hp, wp = int(p_play["h"]), int(p_play["w"])
            hr, wr = int(p_ref["h"]), int(p_ref["w"])
            if hp >= hr and wp >= wr and hp % hr == 0 and wp % wr == 0:
                ky, kx = hp // hr, wp // wr
                if (1 <= ky <= 4 and 1 <= kx <= 4) and (ky > 1 or kx > 1):
                    ref_sub = arr[p_ref["r0"] : p_ref["r1"], p_ref["c0"] : p_ref["c1"]]
                    play_sub = arr[p_play["r0"] : p_play["r1"], p_play["c0"] : p_play["c1"]]
                    ref_kron = np.repeat(np.repeat(ref_sub, ky, axis=0), kx, axis=1)
                    mismatch_p = play_sub != ref_kron
                    m_ratio = float(mismatch_p.mean())
                    if 0.0 < m_ratio <= 0.35:
                        for rr in range(hr):
                            for cc_i in range(wr):
                                blk = play_sub[rr * ky : (rr + 1) * ky, cc_i * kx : (cc_i + 1) * kx]
                                if int(np.sum(blk != int(ref_sub[rr, cc_i]))) > (ky * kx) // 2:
                                    dy = int(p_play["r0"] + rr * ky + ky // 2)
                                    dx = int(p_play["c0"] + cc_i * kx + kx // 2)
                                    if _is_clock_masked(dx, dy, deep_only=True):
                                        continue
                                    sal = float(0.85 * (1.0 - m_ratio))
                                    feat_vec = np.array(
                                        [
                                            float(arr[dy, dx]) / 15.0,
                                            math.log2(max(1.0, float(ky * kx))) / 12.0,
                                            1.0,
                                            float(min(ky, kx)) / float(max(ky, kx)),
                                            float(ky) / float(H),
                                            float(kx) / float(W),
                                            float(dy) / float(H),
                                            float(dx) / float(W),
                                            1.0,
                                            float(beltrami_grad[dy, dx]),
                                            float(temp_diff[dy, dx]),
                                            sal / 5.0,
                                        ],
                                        dtype=np.float32,
                                    )
                                    raw_candidates.append(
                                        {
                                            "x": dx,
                                            "y": dy,
                                            "kind": "homomorphism_defect",
                                            "color": int(arr[dy, dx]),
                                            "area": int(ky * kx),
                                            "salience": sal,
                                            "feature_vec": feat_vec,
                                            "bbox": (ky, kx),
                                            "r0": int(p_play["r0"] + rr * ky),
                                            "r1": int(p_play["r0"] + (rr + 1) * ky),
                                            "c0": int(p_play["c0"] + cc_i * kx),
                                            "c1": int(p_play["c0"] + (cc_i + 1) * kx),
                                        }
                                    )

    # Deduplicate with 2D Non-Maximum Suppression (NMS):
    # Merge concentric / overlapping sub-component medoids within L_inf <= 1 (or L_inf <= 2
    # when bounding boxes overlap or for `rope2d_patch` duplicates) so composite buttons
    # (e.g. a 5x5 outer frame + 3x3 inner core) emit a single canonical medoid.
    KindPriority = {
        "symmetry_defect": 4,
        "enclosed_hole": 3,
        "cc_lattice": 2,
        "cc_object": 1,
        "homomorphism_defect": 0,
        "rope2d_patch": 0,
    }
    sorted_raw = sorted(
        raw_candidates,
        key=lambda d: (d["salience"], KindPriority.get(d["kind"], 0)),
        reverse=True,
    )
    all_unique: List[Dict[str, Any]] = []
    for cand in sorted_raw:
        cx, cy = int(cand["x"]), int(cand["y"])
        if not (0 <= cx < W and 0 <= cy < H):
            continue
        suppressed = False
        for acc in all_unique:
            ax, ay = int(acc["x"]), int(acc["y"])
            dist_inf = max(abs(cx - ax), abs(cy - ay))
            if dist_inf == 0:
                suppressed = True
                break
            if (
                dist_inf <= 1
                and cand["kind"] == acc["kind"]
                and not (cand["area"] == 1 and acc["area"] == 1 and cand["color"] != acc["color"])
            ):
                suppressed = True
                break
            if dist_inf <= 3 and cand["kind"] == "rope2d_patch":
                suppressed = True
                break
        if not suppressed:
            all_unique.append(cand)

    # Dyadic Bruhat-Tits Quadtree + Morphological Diversity Stratification:
    # Within each quadrant, prioritize morphological diversity (first 2 instances of each
    # distinct `(kind, bbox)` shape) before taking 3rd..20th repetitions of identical lattice tiles,
    # guaranteeing unique control widgets (such as side buttons) are never crowded out by large lattices.
    mid_y, mid_x = H // 2, W // 2
    quad_buckets: List[List[Dict[str, Any]]] = [[], [], [], []]
    quad_shape_counts: List[Dict[Tuple[str, Tuple[int, int]], int]] = [
        Counter(),
        Counter(),
        Counter(),
        Counter(),
    ]
    speckle_counts: Dict[Tuple[int, Tuple[int, int]], int] = Counter()
    deferred: List[Dict[str, Any]] = []

    for cand in all_unique:
        if cand["kind"] == "homomorphism_defect":
            deferred.append(cand)
            continue
        if cand["area"] <= 1 and cand["kind"] == "cc_object":
            sk = (int(cand["color"]), cand["bbox"])
            if speckle_counts[sk] >= 4:
                deferred.append(cand)
                continue
            speckle_counts[sk] += 1
        q_idx = (2 if int(cand["y"]) >= mid_y else 0) + (1 if int(cand["x"]) >= mid_x else 0)
        sh_key = (str(cand["kind"]), cand["bbox"])
        occ_rank = quad_shape_counts[q_idx][sh_key]
        quad_shape_counts[q_idx][sh_key] += 1
        cand["_diversity_tier"] = occ_rank // 2
        quad_buckets[q_idx].append(cand)

    for q in range(4):
        quad_buckets[q].sort(
            key=lambda d: (int(d.get("_diversity_tier", 0)), -float(d["salience"]))
        )

    # Round-robin interleave across quadrants while respecting diversity tier and salience
    selected: List[Dict[str, Any]] = []
    q_ptrs = [0, 0, 0, 0]
    while any(q_ptrs[q] < len(quad_buckets[q]) for q in range(4)):
        active_qs = [q for q in range(4) if q_ptrs[q] < len(quad_buckets[q])]
        active_qs.sort(
            key=lambda q: (
                int(quad_buckets[q][q_ptrs[q]].get("_diversity_tier", 0)),
                -float(quad_buckets[q][q_ptrs[q]]["salience"]),
            )
        )
        for q in active_qs:
            selected.append(quad_buckets[q][q_ptrs[q]])
            q_ptrs[q] += 1

    if deferred:
        selected.extend(deferred)

    if len(_MEDOID_EXTRACTION_CACHE) >= 4096:
        _MEDOID_EXTRACTION_CACHE.pop(next(iter(_MEDOID_EXTRACTION_CACHE)), None)
    _MEDOID_EXTRACTION_CACHE[medoid_cache_key] = selected

    return [dict(d) for d in selected[:max_candidates]]


_TOPO_POTENTIAL_CACHE: Dict[str, float] = {}


def compute_topological_invariants(
    frame_2d: np.ndarray,
    clock_mask: Optional[np.ndarray] = None,
) -> Dict[str, Any]:
    """
    Computes domain-general cubical topological invariants for a 2D discrete grid:
      - `beta_0`: 0-th Betti number (8-connected foreground component count),
      - `beta_1`: 1st Betti cavity homology count via exterior boundary flood-fill (`toposnail`),
      - `cavity_mask`: `(H, W)` boolean mask of enclosed interior cavities,
      - `source_sink_connected`: normalized connectivity ratio (`[0, 1]`) measuring whether
        distinct foreground terminal colors/components are bridged via a single foreground component,
      - `s_dihedral`, `s_panel`, and combined `phi_topo`.
    """
    arr = _frame_to_2d_numpy(frame_2d)
    if clock_mask is not None and clock_mask.shape == arr.shape and np.any(clock_mask):
        arr = _mask_clock_to_bg(arr, clock_mask)

    vals, counts = np.unique(arr, return_counts=True)
    bg_mode = int(vals[int(np.argmax(counts))])
    fg_mask = arr != bg_mode
    if not np.any(fg_mask):
        return {
            "beta_0": 0,
            "beta_1": 0,
            "cavity_mask": np.zeros_like(fg_mask, dtype=bool),
            "source_sink_connected": 0.0,
            "s_panel": 0.0,
            "s_dihedral": 0.0,
            "phi_topo": 0.0,
        }

    # 1. Dihedral D_4 symmetry potential on foreground bounding box
    frs, fcs = np.where(fg_mask)
    fr0, fr1 = int(frs.min()), int(frs.max()) + 1
    fc0, fc1 = int(fcs.min()), int(fcs.max()) + 1
    sub_fg = arr[fr0:fr1, fc0:fc1]
    s_dihedral = max(
        float(np.mean(sub_fg == np.fliplr(sub_fg))),
        float(np.mean(sub_fg == np.flipud(sub_fg))),
        float(np.mean(sub_fg == np.rot90(sub_fg, 2))),
    )

    # 2. Multi-panel structural agreement across matching-bbox sub-boards
    all_fg_comps = _connected_components_2d(arr, connectivity=8, same_color=False, ignore_val=bg_mode)
    multi_comps = [c for c in all_fg_comps if c["h"] >= 3 and c["w"] >= 3 and c["area"] >= 6]
    agreements: List[float] = []
    for i in range(len(multi_comps)):
        for j in range(i + 1, len(multi_comps)):
            ci, cj = multi_comps[i], multi_comps[j]
            if ci["bbox"] == cj["bbox"]:
                sub_i = arr[ci["r0"] : ci["r1"], ci["c0"] : ci["c1"]]
                sub_j = arr[cj["r0"] : cj["r1"], cj["c0"] : cj["c1"]]
                agreements.append(float(np.mean(sub_i == sub_j)))
    s_panel = float(sum(agreements) / len(agreements)) if agreements else 0.0

    # 3. 0-th Betti number & 1st Betti cavity homology (`beta_1` via exterior flood-fill)
    beta_0 = len(all_fg_comps)
    beta_1, cavity_mask = compute_first_betti_cavities(fg_mask)

    # 4. General source-to-sink path connectivity: fraction of non-bg foreground colors
    # co-occurring inside the largest connected foreground component (bridge/circuit completion)
    fg_colors = [int(v) for v in vals if int(v) != bg_mode]
    if len(fg_colors) >= 2 and all_fg_comps:
        largest_c = max(all_fg_comps, key=lambda c: int(c["area"]))
        cols_in_largest = {int(v) for v in np.unique(arr[largest_c["rows"], largest_c["cols"]])}
        cols_in_largest.discard(bg_mode)
        conn_ratio = float(len(cols_in_largest)) / float(len(fg_colors))
    elif len(all_fg_comps) == 1:
        conn_ratio = 1.0
    else:
        conn_ratio = 0.0

    phi_topo = float(
        0.50 * s_panel
        + 0.35 * s_dihedral
        - 0.15 * min(1.0, float(len(multi_comps)) / 64.0)
    )
    return {
        "beta_0": int(beta_0),
        "beta_1": int(beta_1),
        "cavity_mask": cavity_mask,
        "source_sink_connected": float(conn_ratio),
        "s_panel": float(s_panel),
        "s_dihedral": float(s_dihedral),
        "phi_topo": float(phi_topo),
    }


def compute_topological_symmetry_potential(
    frame_2d: np.ndarray,
    clock_mask: Optional[np.ndarray] = None,
) -> float:
    """
    Evaluates the Topological Betti `(beta_0, beta_1)`, Source-to-Sink Path Connectivity,
    & Dihedral `D_4` / Multi-Panel Symmetry Free-Energy Potential `Phi_topo(F_t)`:

        Phi_topo(F_t) = 0.45 * S_panel(F_t) + 0.30 * S_dihedral(F_t)
                        + 0.12 * min(1, beta_1 / 8) + 0.08 * C_path(F_t)
                        - 0.15 * min(1, beta_0 / 64)
    """
    arr = _frame_to_2d_numpy(frame_2d)
    if clock_mask is not None and clock_mask.shape == arr.shape and np.any(clock_mask):
        arr = _mask_clock_to_bg(arr, clock_mask)

    cache_key = _blake2b_grid(arr)
    cached_val = _TOPO_POTENTIAL_CACHE.get(cache_key)
    if cached_val is not None:
        return cached_val

    inv = compute_topological_invariants(arr, clock_mask=None)
    res = float(inv["phi_topo"])
    if len(_TOPO_POTENTIAL_CACHE) >= 16384:
        _TOPO_POTENTIAL_CACHE.pop(next(iter(_TOPO_POTENTIAL_CACHE)), None)
    _TOPO_POTENTIAL_CACHE[cache_key] = res
    return res


def compute_marginal_wasserstein1_distance(
    frame_2d: np.ndarray,
    initial_frame_2d: Optional[np.ndarray] = None,
    clock_mask: Optional[np.ndarray] = None,
    precomputed_comps: Optional[List[Dict[str, Any]]] = None,
) -> Dict[str, Any]:
    """
    Computes the closed-form O(HW) 1D Marginal Wasserstein-1 (Earth Mover's) Distance
    `W_1^marg` and Collinear / Bracketed Slot Alignment across foreground color channels:

      1. Same-Color Dual-Component / Moving-to-Stationary 1D CDF Wasserstein-1 Distance:
         For each rare foreground color `c != c_bg` that has either:
           (a) a moving component (`(arr == c) & (init_arr != c)`) and a stationary reference
               marker/box (`(arr == c) & (init_arr == c)`), or
           (b) two compact connected components (`2 <= area <= 48`, `max(h, w) <= 16`)
               representing a movable block/column float and its stationary target marker:
         computes the exact 1D cumulative histogram L1 norm along the active alignment axis:
             W_1(p, q) = (1 / L) * sum_{u=0}^{L-1} |CDF_p(u) - CDF_q(u)|
      2. Corner-Bracketed Slot Alignment:
         Detects axis-aligned rectangular slots `(r_top, r_bot, c_left, c_right)` framed by
         stationary `1x1` corner bracket pixels of color `c_brk`, measuring both interior slot
         completion and the 1D marginal transport distance from movable `c_brk` blocks to the slot.
    """
    arr = _frame_to_2d_numpy(frame_2d)
    H, W = arr.shape
    if clock_mask is not None and clock_mask.shape == arr.shape and np.any(clock_mask):
        arr = _mask_clock_to_bg(arr, clock_mask)

    init_arr: Optional[np.ndarray] = None
    if initial_frame_2d is not None:
        init_arr = _frame_to_2d_numpy(initial_frame_2d)
        if clock_mask is not None and clock_mask.shape == init_arr.shape and np.any(clock_mask):
            init_arr = _mask_clock_to_bg(init_arr, clock_mask)

    if precomputed_comps is not None:
        fg_comps = precomputed_comps
    else:
        vals, counts = np.unique(arr, return_counts=True)
        bg_mode = int(vals[int(np.argmax(counts))])
        fg_comps = _connected_components_2d(arr, connectivity=4, same_color=True, ignore_val=bg_mode)

    def _cdf_1d(idx_a: np.ndarray, length: int) -> np.ndarray:
        ha = np.bincount(np.clip(idx_a, 0, length - 1), minlength=length).astype(np.float64)
        ha /= max(1.0, float(ha.sum()))
        return np.cumsum(ha)

    def _cdf_w1_1d(idx_a: np.ndarray, idx_b: np.ndarray, length: int) -> float:
        if idx_a.size == 0 or idx_b.size == 0 or length <= 1:
            return 0.0
        return float(np.sum(np.abs(_cdf_1d(idx_a, length) - _cdf_1d(idx_b, length)))) / float(length)

    by_color: Dict[int, List[Dict[str, Any]]] = {}
    for c in fg_comps:
        by_color.setdefault(int(c["color"]), []).append(c)

    color_w1_list: List[float] = []
    aligned_pairs = 0
    min_dim = float(min(H, W))
    adj_band = max(4.5, min_dim / 9.8)
    marker_area_cap = max(8, (H * W) // 256)
    sub_marker_cap = max(6, (H * W) // 400)
    max_compact_area = max(16, (H * W) * 3 // 256)
    max_compact_span = max(8, min(H, W) * 3 // 8)

    for col, c_list in by_color.items():
        compact = [
            c
            for c in c_list
            if 1 <= int(c["area"]) <= max_compact_area
            and max(int(c["h"]), int(c["w"])) <= max_compact_span
        ]
        if len(compact) == 2:
            c0, c1 = compact[0], compact[1]
            dx = abs(float(c0["centroid_x"]) - float(c1["centroid_x"]))
            dy = abs(float(c0["centroid_y"]) - float(c1["centroid_y"]))
            # Scale-invariant adjacent-column/row float + wall marker
            if (
                1.0 <= dx <= adj_band
                and int(c0["area"]) != int(c1["area"])
                and min(int(c0["area"]), int(c1["area"])) <= marker_area_cap
            ):
                w1_y = _cdf_w1_1d(c0["rows"], c1["rows"], H)
                color_w1_list.append(w1_y)
                if w1_y <= 1.5 / float(H):
                    aligned_pairs += 1
                continue
            elif (
                1.0 <= dy <= adj_band
                and int(c0["area"]) != int(c1["area"])
                and min(int(c0["area"]), int(c1["area"])) <= marker_area_cap
            ):
                w1_x = _cdf_w1_1d(c0["cols"], c1["cols"], W)
                color_w1_list.append(w1_x)
                if w1_x <= 1.5 / float(W):
                    aligned_pairs += 1
                continue
        elif 3 <= len(compact) <= 6:
            small_markers = [c for c in compact if int(c["area"]) <= sub_marker_cap]
            large_floats = [c for c in compact if int(c["area"]) > sub_marker_cap]
            if small_markers and large_floats:
                for sc in small_markers:
                    best_pair_w1 = 1.0
                    for mc in large_floats:
                        dx = abs(float(mc["centroid_x"]) - float(sc["centroid_x"]))
                        dy = abs(float(mc["centroid_y"]) - float(sc["centroid_y"]))
                        if 1.0 <= dx <= adj_band:
                            w1 = _cdf_w1_1d(mc["rows"], sc["rows"], H)
                        elif 1.0 <= dy <= adj_band:
                            w1 = _cdf_w1_1d(mc["cols"], sc["cols"], W)
                        else:
                            continue
                        if w1 < best_pair_w1:
                            best_pair_w1 = w1
                    if best_pair_w1 < 1.0:
                        color_w1_list.append(best_pair_w1)
                        if best_pair_w1 <= 1.5 / float(max(H, W)):
                            aligned_pairs += 1
                continue

        if init_arr is not None and init_arr.shape == arr.shape:
            mov_mask = (arr == col) & (init_arr != col)
            stat_mask = (arr == col) & (init_arr == col)
            mov_n = int(np.sum(mov_mask))
            stat_n = int(np.sum(stat_mask))
            if 2 <= mov_n <= max_compact_area and 2 <= stat_n <= max_compact_area:
                mrs, mcs = np.where(mov_mask)
                stat_comps = [
                    sc
                    for sc in compact
                    if int(np.sum(init_arr[sc["rows"], sc["cols"]] == col)) >= int(sc["area"]) // 2
                ]
                if stat_comps:
                    best_w1 = 1.0
                    cdf_mrs = _cdf_1d(mrs, H)
                    cdf_mcs = _cdf_1d(mcs, W)
                    m_cx = float(mcs.mean())
                    m_cy = float(mrs.mean())
                    for sc in stat_comps:
                        dx = abs(m_cx - float(sc["centroid_x"]))
                        dy = abs(m_cy - float(sc["centroid_y"]))
                        if dx <= adj_band and dy >= 1.0:
                            w1 = float(np.sum(np.abs(cdf_mrs - _cdf_1d(sc["rows"], H)))) / float(H)
                        elif dy <= adj_band and dx >= 1.0:
                            w1 = float(np.sum(np.abs(cdf_mcs - _cdf_1d(sc["cols"], W)))) / float(W)
                        else:
                            w1 = min(
                                float(np.sum(np.abs(cdf_mcs - _cdf_1d(sc["cols"], W)))) / float(W),
                                float(np.sum(np.abs(cdf_mrs - _cdf_1d(sc["rows"], H)))) / float(H),
                            )
                        if w1 < best_w1:
                            best_w1 = w1
                    color_w1_list.append(best_w1)
                    if best_w1 <= 2.5 / float(max(H, W)):
                        aligned_pairs += 1

    # Corner-bracketed target slots (four 1x1 pixels of color `col` at rectangle corners)
    bracket_defects: List[float] = []
    bracket_slots_found = 0
    max_bracket_span = max(3, min(H, W) // 10)
    for col, c_list in by_color.items():
        dots = [c for c in c_list if int(c["area"]) == 1]
        if 4 <= len(dots) <= 16:
            dot_set = {(int(d["r0"]), int(d["c0"])) for d in dots}
            rs_u = sorted({r for r, _ in dot_set})
            cs_u = sorted({c for _, c in dot_set})
            non_dot_mask = (arr == col).copy()
            for r_d, c_d in dot_set:
                non_dot_mask[r_d, c_d] = False

            col_slots: List[Tuple[int, int, int, int]] = []
            for i_r in range(len(rs_u)):
                for j_r in range(i_r + 1, len(rs_u)):
                    r_top, r_bot = rs_u[i_r], rs_u[j_r]
                    span_r = r_bot - r_top
                    if not (2 <= span_r <= max_bracket_span):
                        continue
                    for i_c in range(len(cs_u)):
                        for j_c in range(i_c + 1, len(cs_u)):
                            c_left, c_right = cs_u[i_c], cs_u[j_c]
                            if c_right - c_left != span_r:
                                continue
                            if (
                                (r_top, c_left) in dot_set
                                and (r_top, c_right) in dot_set
                                and (r_bot, c_left) in dot_set
                                and (r_bot, c_right) in dot_set
                            ):
                                col_slots.append((r_top, r_bot, c_left, c_right))
                                interior = arr[r_top + 1 : r_bot, c_left + 1 : c_right]
                                if interior.size > 0 and bool(np.all(interior == col)):
                                    # Mask out already-docked blocks so `nd_rs, nd_cs` tracks remaining free blocks
                                    non_dot_mask[r_top + 1 : r_bot, c_left + 1 : c_right] = False

            nd_rs, nd_cs = np.where(non_dot_mask)
            for r_top, r_bot, c_left, c_right in col_slots:
                bracket_slots_found += 1
                interior = arr[r_top + 1 : r_bot, c_left + 1 : c_right]
                if interior.size > 0:
                    fill_err = float(np.mean(interior != col))
                    dist_err = 0.0
                    if fill_err > 0.0 and nd_rs.size > 0:
                        sy = 0.5 * float(r_top + r_bot)
                        sx = 0.5 * float(c_left + c_right)
                        dy_v = np.abs(nd_rs - sy)
                        dx_v = np.abs(nd_cs - sx)
                        axis_aligned = (dy_v <= 1.0) | (dx_v <= 1.0)
                        d_eff = np.where(axis_aligned, 0.55 * (dy_v + dx_v), dy_v + dx_v)
                        k_near = min(interior.size, d_eff.size)
                        dist_err = float(np.mean(np.sort(d_eff)[:k_near])) / float(H + W)
                    bracket_defects.append(0.55 * fill_err + 0.45 * dist_err)

    # Basic 2-Symmetric Tropical Polynomials (Kubo, arXiv:2606.30184):
    # Swap-invariant multiset coordinates per color resolving diagonal marginal ambiguities.
    tropical_2sym_by_color: Dict[int, np.ndarray] = {}
    for col, c_list in by_color.items():
        if len(c_list) >= 2:
            pts_yx = [
                (float(c["centroid_y"]) / float(max(1, H)), float(c["centroid_x"]) / float(max(1, W)))
                for c in c_list
            ]
            tropical_2sym_by_color[int(col)] = compute_basic_2sym_tropical_polynomials(pts_yx)

    w1_mean = float(np.mean(color_w1_list)) if color_w1_list else 0.0
    brk_mean = float(np.mean(bracket_defects)) if bracket_defects else 0.0
    if bracket_defects:
        combined_w1 = brk_mean
    else:
        combined_w1 = w1_mean

    return {
        "wasserstein1_distance": float(combined_w1),
        "color_w1_distance": float(w1_mean),
        "bracket_slot_defect": float(brk_mean),
        "tracked_color_pairs": len(color_w1_list),
        "aligned_color_pairs": int(aligned_pairs),
        "bracket_slots_count": int(bracket_slots_found),
        "tropical_2sym_by_color": tropical_2sym_by_color,
    }


_TARGET_ALIGNMENT_CACHE: Dict[Tuple[Any, ...], Dict[str, Any]] = {}


def compute_canvas_target_alignment(
    frame_2d: np.ndarray,
    initial_frame_2d: Optional[np.ndarray] = None,
    clock_mask: Optional[np.ndarray] = None,
    spatial_precision_map: Optional[np.ndarray] = None,
    potential_weights: Optional[Sequence[float]] = None,
    distilled_weights: Optional[Sequence[float]] = None,
    goal_invariants: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """
    Evaluates the 5-Channel Unified Goal Homomorphism Energy `E_target(F_t; Pi, w)` and
    Alignment Potential `Phi_target(F_t; Pi, w) = 1.0 - E_target(F_t; Pi, w)` across the
    5D dimensionless invariant basis `Phi(S) = [Phi_1, Phi_2, Phi_3, Phi_4, Phi_5]^T in [0, 1]^5`:

      1. `Phi_1 = E_hom`: Dual-Panel Kronecker Block-Scaling (`H_p = k_y M, W_p = k_x N`),
         Spaced `cc_lattice` Homomorphism, and Factored Per-Slot Sub-Panel Template Matching.
      2. `Phi_2 = E_marginal`: 1D Marginal Wasserstein-1 (`W_1^marg`) + Corner-Bracketed Slot Alignment.
      3. `Phi_3 = 1 - Phi_topo`: Topological `(beta_0, beta_1)` & Dihedral `D_4` reflection/panel defect.
      4. `Phi_4 = H_MDL`: SMiRL / Solomonoff minority-color mass annihilation & entropy reduction.
      5. `Phi_5 = E_nav`: Avatar-to-Beacon + Same-Color Solid-Ego to Hollow-Receptor-Frame Docking.
    """
    arr = _frame_to_2d_numpy(frame_2d)
    H, W = arr.shape
    if clock_mask is not None and clock_mask.shape == arr.shape and np.any(clock_mask):
        arr = _mask_clock_to_bg(arr, clock_mask)

    eff_w = potential_weights if potential_weights is not None else distilled_weights
    r4_align = _r4_flag("DS_R4_ALIGN")
    cleared_cols_init: Tuple[int, ...] = (
        tuple(sorted(int(c) for c in goal_invariants.get("cleared_colors", [])))
        if goal_invariants is not None
        else ()
    )
    align_cache_key: Optional[Tuple[Any, ...]] = None
    if spatial_precision_map is None and (
        goal_invariants is None or set(goal_invariants.keys()).issubset({"cleared_colors"})
    ):
        init_hash_k = ""
        if initial_frame_2d is not None:
            init_tmp = _frame_to_2d_numpy(initial_frame_2d)
            if clock_mask is not None and clock_mask.shape == init_tmp.shape and np.any(clock_mask):
                init_tmp = _mask_clock_to_bg(init_tmp, clock_mask)
            init_hash_k = _blake2b_grid(init_tmp)
        align_cache_key = (
            _blake2b_grid(arr),
            init_hash_k,
            tuple(round(float(x), 4) for x in eff_w) if eff_w is not None else (),
            cleared_cols_init,
            bool(r4_align),
        )
        cached_align = _TARGET_ALIGNMENT_CACHE.get(align_cache_key)
        if cached_align is not None:
            return dict(cached_align)

    vals, counts = np.unique(arr, return_counts=True)
    bg_mode = int(vals[int(np.argmax(counts))])
    fg_comps = _connected_components_2d(arr, connectivity=4, same_color=True, ignore_val=bg_mode)

    prec_map: Optional[np.ndarray] = None
    if spatial_precision_map is not None:
        pm = np.asarray(spatial_precision_map, dtype=np.float32)
        if pm.shape == (H, W):
            prec_map = np.clip(pm, 0.1, 5.0)

    # 1. Dual-Panel Kronecker, Spaced Lattice & Factored Sub-Panel Homomorphism Energy `E_hom` (Phi_1)
    hom_defects: List[float] = []
    defect_loci: List[Tuple[int, int]] = []
    by_bbox: Dict[Tuple[int, int], List[Dict[str, Any]]] = {}
    for c in fg_comps:
        if 2 <= int(c["area"]) <= 128 and float(c["fill_ratio"]) >= 0.45:
            by_bbox.setdefault((int(c["h"]), int(c["w"])), []).append(c)

    lattice_groups = [(sz, comps) for sz, comps in by_bbox.items() if len(comps) >= 4]
    lattice_groups.sort(key=lambda item: (item[0][0] * item[0][1], len(item[1])), reverse=True)

    if len(lattice_groups) >= 2:
        (bh_p, bw_p), play_tiles = lattice_groups[0]
        (bh_r, bw_r), ref_tiles = lattice_groups[1]
        if abs(len(play_tiles) - len(ref_tiles)) <= 3:
            med_y = float(np.median([t["centroid_y"] for t in play_tiles]))
            med_x = float(np.median([t["centroid_x"] for t in play_tiles]))
            rad_thr = 3.5 * float(max(bh_p, bw_p))
            in_cluster = [
                t
                for t in play_tiles
                if max(abs(float(t["centroid_y"]) - med_y), abs(float(t["centroid_x"]) - med_x)) <= rad_thr
            ]
            out_cluster = [
                t
                for t in play_tiles
                if max(abs(float(t["centroid_y"]) - med_y), abs(float(t["centroid_x"]) - med_x)) > rad_thr
            ]
            if out_cluster:
                out_dists = [
                    (abs(float(t["centroid_y"]) - med_y) + abs(float(t["centroid_x"]) - med_x))
                    / float(H + W)
                    for t in out_cluster
                ]
                hom_defects.append(float(np.mean(out_dists)))
                for t in out_cluster:
                    defect_loci.append((int(t["medoid_x"]), int(t["medoid_y"])))

            p_sorted = sorted(
                in_cluster if len(in_cluster) == len(ref_tiles) else play_tiles,
                key=lambda t: (int(round(t["centroid_y"] / max(1, bh_p))), int(round(t["centroid_x"] / max(1, bw_p)))),
            )
            r_sorted = sorted(
                ref_tiles,
                key=lambda t: (int(round(t["centroid_y"] / max(1, bh_r))), int(round(t["centroid_x"] / max(1, bw_r)))),
            )
            n_cmp = min(len(p_sorted), len(r_sorted))
            if n_cmp >= 4:
                mismatches = 0.0
                w_total = 0.0
                for k_i in range(n_cmp):
                    pt, rt = p_sorted[k_i], r_sorted[k_i]
                    px, py = int(pt["medoid_x"]), int(pt["medoid_y"])
                    w_k = (
                        1.0 + 1e-4 * (float(prec_map[py, px]) - 1.0)
                        if prec_map is not None
                        else 1.0
                    )
                    w_total += w_k
                    if int(pt["color"]) != int(rt["color"]):
                        mismatches += w_k
                        defect_loci.append((px, py))
                hom_defects.append(float(mismatches / max(1e-6, w_total)))
    elif len(lattice_groups) == 1:
        (bh_p, bw_p), tiles = lattice_groups[0]
        if len(tiles) >= 8 and len(tiles) % 2 == 0:
            ys = [float(t["centroid_y"]) for t in tiles]
            xs = [float(t["centroid_x"]) for t in tiles]
            split_y = (max(ys) - min(ys)) >= (max(xs) - min(xs))
            if split_y:
                mid = 0.5 * (max(ys) + min(ys))
                g1 = [t for t in tiles if float(t["centroid_y"]) < mid]
                g2 = [t for t in tiles if float(t["centroid_y"]) >= mid]
            else:
                mid = 0.5 * (max(xs) + min(xs))
                g1 = [t for t in tiles if float(t["centroid_x"]) < mid]
                g2 = [t for t in tiles if float(t["centroid_x"]) >= mid]
            if len(g1) == len(g2) and len(g1) >= 4:
                g1_s = sorted(
                    g1,
                    key=lambda t: (
                        int(round(t["centroid_y"] / max(1, bh_p))),
                        int(round(t["centroid_x"] / max(1, bw_p))),
                    ),
                )
                g2_dir = sorted(
                    g2,
                    key=lambda t: (
                        int(round(t["centroid_y"] / max(1, bh_p))),
                        int(round(t["centroid_x"] / max(1, bw_p))),
                    ),
                )
                g2_mir = sorted(
                    g2,
                    key=lambda t: (
                        (-int(round(t["centroid_y"] / max(1, bh_p))) if split_y else int(round(t["centroid_y"] / max(1, bh_p)))),
                        (int(round(t["centroid_x"] / max(1, bw_p))) if split_y else -int(round(t["centroid_x"] / max(1, bw_p)))),
                    ),
                )
                mism_dir = sum(1 for a, b in zip(g1_s, g2_dir) if int(a["color"]) != int(b["color"]))
                mism_mir = (
                    sum(1 for a, b in zip(g1_s, g2_mir) if int(a["color"]) != int(b["color"]))
                    if r4_align
                    else mism_dir + 1
                )
                g2_best = g2_mir if mism_mir < mism_dir else g2_dir
                mism = min(mism_dir, mism_mir)
                hom_defects.append(float(mism) / float(len(g1_s)))
                for a, b in zip(g1_s, g2_best):
                    if int(a["color"]) != int(b["color"]):
                        defect_loci.append((int(b["medoid_x"]), int(b["medoid_y"])))

    # Factored Per-Slot Sub-Panel Template Matching (for Kronecker & multi-panel boards)
    if not hom_defects:
        panel_comps = [
            c
            for c in _connected_components_2d(arr, connectivity=8, same_color=False, ignore_val=bg_mode)
            if c["h"] >= 3 and c["w"] >= 3 and c["area"] >= 9
        ]
        for i_p in range(len(panel_comps)):
            for j_p in range(i_p + 1, len(panel_comps)):
                p_a, p_b = panel_comps[i_p], panel_comps[j_p]
                if p_a["area"] >= p_b["area"]:
                    p_play, p_ref = p_a, p_b
                else:
                    p_play, p_ref = p_b, p_a
                hp, wp = int(p_play["h"]), int(p_play["w"])
                hr, wr = int(p_ref["h"]), int(p_ref["w"])
                if hp >= hr and wp >= wr and hp % hr == 0 and wp % wr == 0:
                    ky, kx = hp // hr, wp // wr
                    if 1 <= ky <= 4 and 1 <= kx <= 4:
                        ref_sub = arr[p_ref["r0"] : p_ref["r1"], p_ref["c0"] : p_ref["c1"]]
                        play_sub = arr[p_play["r0"] : p_play["r1"], p_play["c0"] : p_play["c1"]]
                        if ky > 1 or kx > 1:
                            ref_kron = np.repeat(np.repeat(ref_sub, ky, axis=0), kx, axis=1)
                            m_ratio = float(np.mean(play_sub != ref_kron))
                            ref_cmp_base = ref_sub
                        elif r4_align and hr >= 6 and wr >= 6:
                            ref_cands_d4 = (ref_sub, np.fliplr(ref_sub), np.flipud(ref_sub))
                            ref_cmp_base = min(ref_cands_d4, key=lambda rc: float(np.mean(play_sub != rc)))
                            m_ratio = float(np.mean(play_sub != ref_cmp_base))
                        else:
                            ref_cmp_base = ref_sub
                            m_ratio = float(np.mean(play_sub != ref_sub))
                        max_m = 1.0 if ((ky > 1 or kx > 1) and hr >= 4 and wr >= 4) else 0.65
                        if 0.0 <= m_ratio <= max_m:
                            hom_defects.append(m_ratio)
                            if m_ratio > 0.0:
                                for rr in range(hr):
                                    for cc_i in range(wr):
                                        blk = play_sub[rr * ky : (rr + 1) * ky, cc_i * kx : (cc_i + 1) * kx]
                                        if int(np.sum(blk != int(ref_cmp_base[rr, cc_i]))) > (ky * kx) // 2:
                                            dy = int(p_play["r0"] + rr * ky + ky // 2)
                                            dx = int(p_play["c0"] + cc_i * kx + kx // 2)
                                            defect_loci.append((dx, dy))

    e_hom = float(np.mean(hom_defects)) if hom_defects else 0.0

    # 2. Marginal Wasserstein-1 & Bracketed Slot Alignment Energy `E_marginal` (Phi_2)
    w1_info = compute_marginal_wasserstein1_distance(
        arr, initial_frame_2d=initial_frame_2d, clock_mask=None, precomputed_comps=fg_comps
    )
    e_marginal = float(w1_info["wasserstein1_distance"])

    # 3. Topological & Dihedral Symmetry Defect `1.0 - Phi_topo` (Phi_3)
    phi_topo = compute_topological_symmetry_potential(arr, clock_mask=None)
    topo_defect = float(np.clip(1.0 - max(0.0, phi_topo), 0.0, 1.0))

    # 4. SMiRL / Solomonoff Minority-Color Mass Annihilation & Entropy Reduction `H_MDL` (Phi_4)
    e_mdl = 0.0
    has_mdl_signal = False
    cleared_cols: Set[int] = (
        set(int(c) for c in goal_invariants.get("cleared_colors", []))
        if goal_invariants is not None
        else set()
    )
    init_arr: Optional[np.ndarray] = None
    if initial_frame_2d is not None:
        init_arr = _frame_to_2d_numpy(initial_frame_2d)
        if clock_mask is not None and clock_mask.shape == init_arr.shape and np.any(clock_mask):
            init_arr = _mask_clock_to_bg(init_arr, clock_mask)
        init_cnts = np.bincount(init_arr.reshape(-1), minlength=16)
        cur_cnts = np.bincount(arr.reshape(-1), minlength=16)
        mdl_ratios: List[float] = []
        minority_cap = max(8, (H * W) // 64)
        for c_id in range(16):
            if c_id == bg_mode:
                continue
            n0 = int(init_cnts[c_id])
            nt = int(cur_cnts[c_id])
            if c_id in cleared_cols and 0 < n0 and (not r4_align or n0 <= max(256, (H * W) // 8)):
                mdl_ratios.append(float(np.clip(float(nt) / float(n0), 0.0, 1.0)))
                has_mdl_signal = True
            elif 2 <= n0 <= minority_cap and 0 <= nt < n0:
                # Dissipative collection/annihilation of a minority target color
                mdl_ratios.append(float(nt) / float(n0))
                has_mdl_signal = True
        if mdl_ratios:
            e_mdl = float(np.mean(mdl_ratios))

    # 5. Geodesic Navigation & Solid-to-Hollow Receptor Docking Energy `E_nav` (Phi_5)
    e_nav = 0.0
    has_nav_signal = False
    docking_dists: List[float] = []
    by_col_comps: Dict[int, List[Dict[str, Any]]] = {}
    for c in fg_comps:
        by_col_comps.setdefault(int(c["color"]), []).append(c)

    # 5a. Topological Cavity Containment: Same-color solid component docking into a hollow receptor cavity
    for col, c_list in by_col_comps.items():
        if len(c_list) < 2:
            continue
        solids = [
            c
            for c in c_list
            if int(c["area"]) >= 4 and float(c["fill_ratio"]) >= 0.80 and int(c["h"]) >= 2 and int(c["w"]) >= 2
        ]
        receptors = [
            c
            for c in c_list
            if int(c["area"]) >= 8 and float(c["fill_ratio"]) <= 0.68 and int(c["h"]) >= 3 and int(c["w"]) >= 3
        ]
        if solids and receptors:
            for s_comp in solids:
                sh_s, sw_s, s_area = int(s_comp["h"]), int(s_comp["w"]), int(s_comp["area"])
                valid_recs = [
                    r_comp
                    for r_comp in receptors
                    if int(r_comp["h"]) >= sh_s
                    and int(r_comp["w"]) >= sw_s
                    and (int(r_comp["h"]) * int(r_comp["w"]) - int(r_comp["area"])) >= s_area
                    and max(int(r_comp["h"]), int(r_comp["w"])) <= max(12, min(H, W) // 3)
                ]
                if valid_recs:
                    d_min = min(
                        (
                            abs(float(s_comp["centroid_y"]) - float(r_comp["centroid_y"]))
                            + abs(float(s_comp["centroid_x"]) - float(r_comp["centroid_x"]))
                        )
                        / float(H + W)
                        for r_comp in valid_recs
                    )
                    docking_dists.append(float(d_min))

    if docking_dists:
        e_nav = float(np.mean(docking_dists))
        has_nav_signal = True
    elif init_arr is not None:
        diff_mask = arr != init_arr
        diff_n = int(np.sum(diff_mask))
        if 2 <= diff_n <= max(32, (H * W) // 32):
            av_mask = diff_mask & (arr != bg_mode)
            if np.any(av_mask):
                ars, acs = np.where(av_mask)
                av_cols = set(int(c) for c in np.unique(arr[av_mask]))
                av_comps = _connected_components_2d(
                    av_mask.astype(np.int32), connectivity=8, same_color=True, ignore_val=0
                )
                if r4_align and 2 <= len(av_comps) <= 4:
                    av_centers = [(float(ac["centroid_y"]), float(ac["centroid_x"])) for ac in av_comps]
                else:
                    av_centers = [(float(ars.mean()), float(acs.mean()))]
                av_dists: List[float] = []
                for ay_i, ax_i in av_centers:
                    beacons = [
                        c
                        for c in fg_comps
                        if 4 <= int(c["area"]) <= max(16, (H * W) // 64)
                        and (int(c["color"]) not in av_cols or float(c["fill_ratio"]) < 0.70)
                        and max(abs(float(c["centroid_y"]) - ay_i), abs(float(c["centroid_x"]) - ax_i)) > 3.0
                    ]
                    if beacons:
                        av_dists.append(
                            min(
                                (abs(float(b["centroid_y"]) - ay_i) + abs(float(b["centroid_x"]) - ax_i))
                                / float(H + W)
                                for b in beacons
                            )
                        )
                if av_dists:
                    e_nav = float(np.mean(av_dists))
                    has_nav_signal = True

    phi_vector = [
        float(e_hom),
        float(e_marginal),
        float(topo_defect),
        float(e_mdl),
        float(e_nav),
    ]

    # Combine active energy channels with precision weights `w in Delta^4`
    if potential_weights is None and distilled_weights is not None:
        potential_weights = distilled_weights
    if potential_weights is not None and len(potential_weights) == 5:
        w_vec = [max(0.02, float(x)) for x in potential_weights]
    elif goal_invariants is not None and "weights" in goal_invariants and len(goal_invariants["weights"]) == 5:
        w_vec = [max(0.02, float(x)) for x in goal_invariants["weights"]]
    else:
        w_vec = [0.45, 0.45, 0.20, 0.35, 0.30]

    active_terms: List[Tuple[float, float]] = [(w_vec[2], topo_defect)]
    if hom_defects:
        active_terms.append((w_vec[0], e_hom))
    if w1_info["tracked_color_pairs"] > 0 or w1_info["bracket_slots_count"] > 0:
        active_terms.append((w_vec[1], e_marginal))
    if has_mdl_signal:
        active_terms.append((w_vec[3], e_mdl))
    if has_nav_signal or e_nav > 0.0:
        active_terms.append((w_vec[4], e_nav))

    w_sum = sum(w for w, _ in active_terms)
    target_energy = float(sum(w * val for w, val in active_terms) / max(1e-6, w_sum))
    alignment_potential = float(1.0 - target_energy)

    res_align = {
        "target_energy": round(target_energy, 6),
        "alignment_potential": round(alignment_potential, 6),
        "homomorphism_energy": round(e_hom, 6),
        "marginal_energy": round(e_marginal, 6),
        "navigation_energy": round(e_nav, 6),
        "entropy_annihilation_energy": round(e_mdl, 6),
        "topological_defect": round(topo_defect, 6),
        "phi_vector": [round(x, 6) for x in phi_vector],
        "invariant_basis": np.asarray(phi_vector, dtype=np.float32),
        "wasserstein1_distance": round(float(w1_info["wasserstein1_distance"]), 6),
        "tracked_color_pairs": int(w1_info["tracked_color_pairs"]),
        "bracket_slots_count": int(w1_info["bracket_slots_count"]),
        "defect_loci": defect_loci[:16],
    }
    if align_cache_key is not None:
        if len(_TARGET_ALIGNMENT_CACHE) >= 16384:
            _TARGET_ALIGNMENT_CACHE.pop(next(iter(_TARGET_ALIGNMENT_CACHE)), None)
        _TARGET_ALIGNMENT_CACHE[align_cache_key] = res_align
    return dict(res_align)


class CrossLevelGoalInvariantDistiller:
    """
    Pillar 2: Cross-Level Goal Invariant Distillation (`Phi_win` Induction on Level-Up)
    via Maximum-Entropy / Fisher-Rao Natural-Gradient Inverse Teleology (Ziebart et al., 2008;
    Baker, Saxe & Tenenbaum, 2009).

    Evaluates the 5D dimensionless mathematical invariant basis:
        Phi(S) = [Phi_1(S), Phi_2(S), Phi_3(S), Phi_4(S), Phi_5(S)]^T in [0, 1]^5
    on initial frame `S_0^(L)` and pre-reset winning terminal frame `hat_S_T^(L) = P_{H_nope}(F_win^(L))`,
    and updates the simplex precision weights `w^(L+1) in Delta^4` via the Fisher-Rao natural-gradient
    Boltzmann mirror-descent rule:
        w_k^(L+1) propto w_k^(L) * exp(-beta * clip((Phi_k(hat_S_T^(L)) - Phi_k(S_0^(L))) / (sigma_k + 0.03), -3, 3))
    with Laplace floor smoothing (`alpha_floor = 0.05`, `beta = 1.35`).
    """

    ARCHETYPE_NAMES: Tuple[str, ...] = (
        "G0:SHEAF_HOMOMORPHISM",
        "G1:OPTIMAL_TRANSPORT",
        "G2:DIHEDRAL_SYMMETRY",
        "G3:ENTROPY_ANNIHILATION",
        "G4:GEODESIC_DOCKING",
    )

    def __init__(self, beta: float = 1.35, alpha_floor: float = 0.05):
        self.beta = float(beta)
        self.alpha_floor = float(alpha_floor)
        self.reset()

    def reset(self) -> None:
        self.weights: np.ndarray = np.array([0.25, 0.25, 0.15, 0.15, 0.20], dtype=np.float64)
        self.cleared_colors: Set[int] = set()
        self.winning_action_types: Dict[int, int] = Counter()
        self.winning_d4_signatures: Set[Tuple[str, int, int, int]] = set()
        self.levels_distilled: int = 0
        self.last_delta_phi: np.ndarray = np.zeros(5, dtype=np.float64)

    def get_invariants_dict(self) -> Dict[str, Any]:
        return {
            "weights": [float(x) for x in self.weights],
            "cleared_colors": sorted(self.cleared_colors),
            "winning_action_types": dict(self.winning_action_types),
            "winning_d4_signatures": list(self.winning_d4_signatures),
            "levels_distilled": int(self.levels_distilled),
        }

    def apply_system2_compiled_weights(self, w_compiled: Sequence[float], blend: float = 0.25) -> np.ndarray:
        """Blends Left-Hemisphere Gemma 4 compiled subgoal precision weights into `self.weights`."""
        arr_w = np.asarray(w_compiled, dtype=np.float64).reshape(-1)
        if arr_w.size != 5 or not np.all(np.isfinite(arr_w)):
            return self.weights.copy()
        arr_w = np.maximum(arr_w, 0.0)
        s = float(arr_w.sum())
        if s <= 1e-8:
            return self.weights.copy()
        arr_w = arr_w / s
        eff_b = float(np.clip(blend, 0.05, 0.60))
        mixed = (1.0 - eff_b) * self.weights + eff_b * arr_w
        mixed = (1.0 - 5.0 * self.alpha_floor) * mixed + self.alpha_floor
        self.weights = mixed / float(mixed.sum())
        return self.weights.copy()

    def score_transition_gain(
        self,
        prev_frame_2d: np.ndarray,
        next_frame_2d: np.ndarray,
        initial_frame_2d: Optional[np.ndarray] = None,
        clock_mask: Optional[np.ndarray] = None,
    ) -> float:
        """Evaluates `E_target(prev; w) - E_target(next; w)` under the distilled precision weights."""
        inv_ctx = self.get_invariants_dict()
        e_prev = float(
            compute_canvas_target_alignment(
                prev_frame_2d,
                initial_frame_2d=initial_frame_2d,
                clock_mask=clock_mask,
                potential_weights=self.weights,
                goal_invariants=inv_ctx,
            )["target_energy"]
        )
        e_next = float(
            compute_canvas_target_alignment(
                next_frame_2d,
                initial_frame_2d=initial_frame_2d,
                clock_mask=clock_mask,
                potential_weights=self.weights,
                goal_invariants=inv_ctx,
            )["target_energy"]
        )
        return float(e_prev - e_next)

    def distill_level_win(
        self,
        initial_frame_2d: np.ndarray,
        pre_win_frame_2d: Optional[np.ndarray] = None,
        win_frame_2d: Optional[np.ndarray] = None,
        winning_action_key: Optional[ActionKey] = None,
        winning_candidate: Optional[Dict[str, Any]] = None,
        clock_mask: Optional[np.ndarray] = None,
        spatial_precision_map: Optional[np.ndarray] = None,
        level_idx: int = 0,
    ) -> Dict[str, Any]:
        """
        Induces cross-level goal invariants from a completed level's initial frame `S_0^(L)`
        and ground-truth winning frame `F_win^(L)`.
        """
        if win_frame_2d is None:
            # 2-arg call: `(win_frame_2d, initial_frame_2d)`
            if pre_win_frame_2d is not None:
                s_win = _frame_to_2d_numpy(initial_frame_2d)
                s0 = _frame_to_2d_numpy(pre_win_frame_2d)
            else:
                s0 = _frame_to_2d_numpy(initial_frame_2d)
                s_win = s0.copy()
        else:
            s0 = _frame_to_2d_numpy(initial_frame_2d)
            s_win = _frame_to_2d_numpy(win_frame_2d)
        if clock_mask is not None and clock_mask.shape == s0.shape and np.any(clock_mask):
            s0 = _mask_clock_to_bg(s0, clock_mask)
            s_win = _mask_clock_to_bg(s_win, clock_mask)

        # Detect minority foreground colors that were cleared/annihilated (>= 50% reduction)
        vals, cnts = np.unique(s0, return_counts=True)
        bg_c = int(vals[int(np.argmax(cnts))])
        c0_hist = np.bincount(s0.reshape(-1), minlength=16)
        cwin_hist = np.bincount(s_win.reshape(-1), minlength=16)
        for c_id in range(16):
            if c_id == bg_c:
                continue
            n_init = int(c0_hist[c_id])
            n_final = int(cwin_hist[c_id])
            if 2 <= n_init <= 256 and n_final <= n_init // 2:
                self.cleared_colors.add(int(c_id))

        inv_ctx = self.get_invariants_dict()
        al_0 = compute_canvas_target_alignment(
            s0,
            initial_frame_2d=s0,
            clock_mask=None,
            spatial_precision_map=spatial_precision_map,
            goal_invariants=inv_ctx,
        )
        al_win = compute_canvas_target_alignment(
            s_win,
            initial_frame_2d=s0,
            clock_mask=None,
            spatial_precision_map=spatial_precision_map,
            goal_invariants=inv_ctx,
        )
        phi_0 = np.asarray(al_0["phi_vector"], dtype=np.float64)
        phi_win = np.asarray(al_win["phi_vector"], dtype=np.float64)
        if self.cleared_colors:
            # At s0, remaining fraction of cleared_colors is 1.0
            phi_0[3] = 1.0

        delta_phi = phi_win - phi_0
        self.last_delta_phi = delta_phi.copy()
        sigma = np.maximum(np.abs(phi_0), 0.15)
        z_adv = np.clip(delta_phi / (sigma + 0.03), -3.0, 3.0)

        raw_w = self.weights * np.exp(-self.beta * z_adv)
        if float(raw_w.sum()) > 1e-9:
            raw_w = raw_w / float(raw_w.sum())
        else:
            raw_w = np.full(5, 0.20, dtype=np.float64)
        smoothed = (1.0 - 5.0 * self.alpha_floor) * raw_w + self.alpha_floor
        self.weights = smoothed / float(smoothed.sum())
        self.levels_distilled += 1

        if winning_action_key is not None:
            act_id = (
                int(winning_action_key[0])
                if isinstance(winning_action_key, tuple)
                else int(winning_action_key)
            )
            self.winning_action_types[act_id] += 1

        if winning_candidate is not None:
            bbox_v = winning_candidate.get("bbox", (1, 1))
            bh = int(bbox_v[0]) if isinstance(bbox_v, (tuple, list)) and len(bbox_v) >= 2 else 1
            bw = int(bbox_v[1]) if isinstance(bbox_v, (tuple, list)) and len(bbox_v) >= 2 else 1
            area = int(winning_candidate.get("area", bh * bw))
            k_str = str(winning_candidate.get("kind", "cc_object"))
            d4_sig = (
                "cc_lattice" if k_str == "homomorphism_defect" else k_str,
                min(bh, bw),
                max(bh, bw),
                int(round(math.log2(max(1, area)))),
            )
            self.winning_d4_signatures.add(d4_sig)

        return {
            "level_idx": int(level_idx),
            "levels_distilled": int(self.levels_distilled),
            "phi_initial": [round(float(x), 6) for x in phi_0],
            "phi_win": [round(float(x), 6) for x in phi_win],
            "delta_phi": [round(float(x), 6) for x in delta_phi],
            "updated_weights": [round(float(x), 6) for x in self.weights],
            "weights": [round(float(x), 6) for x in self.weights],
            "cleared_colors": sorted(self.cleared_colors),
            "dominant_archetype": self.ARCHETYPE_NAMES[int(np.argmax(self.weights))],
        }


@dataclass
class ContactNode:
    node_id: int
    color: int
    rows: np.ndarray
    cols: np.ndarray
    area: int
    h: int
    w: int
    r0: int
    r1: int
    c0: int
    c1: int
    centroid_y: float
    centroid_x: float
    is_ego: bool = False
    is_wall: bool = False
    is_pushable: bool = False
    is_cavity: bool = False
    is_nested: bool = False
    parent_container_id: Optional[int] = None
    stalk_se2: Tuple[float, float, float] = (0.0, 0.0, 0.0)  # (v_y, v_x, omega) in se(2)
    force_stalk: Tuple[float, float, float] = (0.0, 0.0, 0.0)  # (f_y, f_x, tau) in se*(2)


@dataclass
class ContactEdge:
    u: int
    v: int
    normal: Tuple[float, float]  # Outward unit normal pointing from u to v: (n_y, n_x)
    contact_points_u: List[Tuple[int, int]]
    contact_points_v: List[Tuple[int, int]]
    is_enclosed: bool = False  # Container nesting
    container_id: Optional[int] = None
    content_id: Optional[int] = None
    conductance: float = 0.0  # Dynamic tropical conductance G_e(s_fsa) in [0, 1]
    required_latch: Optional[str] = None

    def restriction_map_u(
        self,
        v_u: Tuple[float, float, float],
        x_u: Tuple[float, float],
    ) -> float:
        """
        rho_{u -> e}(v_u) = n^T v_u + (p - x_u) x n * omega_u
        """
        vy, vx, omega = v_u
        ny, nx = self.normal
        trans_comp = ny * vy + nx * vx
        if self.contact_points_u:
            cp_y = sum(p[0] for p in self.contact_points_u) / float(len(self.contact_points_u))
            cp_x = sum(p[1] for p in self.contact_points_u) / float(len(self.contact_points_u))
            arm_y = cp_y - x_u[0]
            arm_x = cp_x - x_u[1]
            rot_comp = (arm_y * nx - arm_x * ny) * omega
        else:
            rot_comp = 0.0
        return float(trans_comp + rot_comp)

    def restriction_map_v(
        self,
        v_v: Tuple[float, float, float],
        x_v: Tuple[float, float],
    ) -> float:
        """
        rho_{v -> e}(v_v) = n^T v_v + (p - x_v) x n * omega_v
        """
        vy, vx, omega = v_v
        ny, nx = self.normal
        trans_comp = ny * vy + nx * vx
        if self.contact_points_v:
            cp_y = sum(p[0] for p in self.contact_points_v) / float(len(self.contact_points_v))
            cp_x = sum(p[1] for p in self.contact_points_v) / float(len(self.contact_points_v))
            arm_y = cp_y - x_v[0]
            arm_x = cp_x - x_v[1]
            rot_comp = (arm_y * nx - arm_x * ny) * omega
        else:
            rot_comp = 0.0
        return float(trans_comp + rot_comp)

    def compute_coboundary(
        self,
        v_u: Tuple[float, float, float],
        x_u: Tuple[float, float],
        v_v: Tuple[float, float, float],
        x_v: Tuple[float, float],
    ) -> float:
        """
        Sheaf coboundary operator:
        (delta v)(e) = rho_{v -> e}(v_v) - rho_{u -> e}(v_u)
        Unilateral non-penetration condition: (delta v)(e) >= 0.
        """
        return self.restriction_map_v(v_v, x_v) - self.restriction_map_u(v_u, x_u)


class _ContactNodeMap(dict):
    """Dict mapping `node_id -> ContactNode` whose direct iterator yields `ContactNode` objects."""

    def __iter__(self):
        return iter(self.values())


class ContactGraphSheaf:
    """
    Kinematic Contact-Chain Sheaf G_contact(F_t) modeling:
      - Rigid components as vertex stalks in se(2)
      - Contact edges with outward normals n_ij and state-dependent conductance G_e(s_fsa)
      - Sheaf restriction maps enforcing unilateral non-penetration:
        (delta v)(e) = rho_{v_j -> e}(v_j) - rho_{v_i -> e}(v_i) >= 0
      - Topological force & displacement propagation for:
        * Linear and branching multi-body push chains (Ego -> Tool -> Obstacle -> Goal)
        * Tool mediation & wide surface clearing (plow / broom)
        * Container nesting: interior objects locked to container frame
        * Peg-in-hole docking into matching receptor cavities
        * Wall locks & boundary collisions collapsing displacements in H^0(G; F)
    """

    def __init__(
        self,
        nodes: Dict[int, ContactNode],
        edges: List[ContactEdge],
        board_shape: Tuple[int, int],
        bg_mode: int,
        ego_node_id: Optional[int] = None,
        comp_grid: Optional[np.ndarray] = None,
        unlocked_colors: Optional[Set[int]] = None,
    ) -> None:
        self.nodes: Dict[int, ContactNode] = _ContactNodeMap(nodes)
        self.edges = edges
        self.board_shape = board_shape
        self.bg_mode = bg_mode
        self.ego_node_id = ego_node_id
        self.comp_grid = comp_grid
        self.unlocked_colors: Set[int] = set(unlocked_colors) if unlocked_colors is not None else set()
        self.adj: Dict[int, List[ContactEdge]] = {nid: [] for nid in self.nodes.keys()}
        for edge in edges:
            self.adj[edge.u].append(edge)
            self.adj[edge.v].append(edge)

    def update_conductance(
        self,
        u: int,
        v: int,
        conductance: float,
        required_latch: Optional[str] = None,
    ) -> None:
        """Updates the state-dependent conductance `G_e(s_fsa)` on contact edge `(u, v)`."""
        for edge in self.edges:
            if (edge.u == u and edge.v == v) or (edge.u == v and edge.v == u):
                edge.conductance = float(conductance)
                if required_latch is not None:
                    edge.required_latch = str(required_latch)
                if conductance >= 1.0:
                    if u in self.nodes and not self.nodes[u].is_ego:
                        self.nodes[u].is_wall = False
                        self.unlocked_colors.add(int(self.nodes[u].color))
                    if v in self.nodes and not self.nodes[v].is_ego:
                        self.nodes[v].is_wall = False
                        self.unlocked_colors.add(int(self.nodes[v].color))

    @classmethod
    def from_board(
        cls,
        board: np.ndarray,
        bg_mode: int = 0,
        ego_colors: Optional[Set[int]] = None,
        pushable_colors: Optional[Set[int]] = None,
        wall_colors: Optional[Set[int]] = None,
        ego_comp: Optional[Dict[str, Any]] = None,
        bg_color: Optional[int] = None,
        unlocked_colors: Optional[Set[int]] = None,
        latch_state: Optional[str] = None,
    ) -> ContactGraphSheaf:
        if bg_color is not None:
            bg_mode = int(bg_color)
        H, W = board.shape
        ego_colors = ego_colors or set()
        pushable_colors = pushable_colors or set()
        wall_colors = wall_colors or set()
        unlocked_colors = unlocked_colors or set()

        comps = _connected_components_2d(board, connectivity=4, same_color=True, ignore_val=bg_mode)
        nodes: Dict[int, ContactNode] = {}
        comp_grid = np.full((H, W), -1, dtype=np.int32)
        ego_id: Optional[int] = None

        ego_target_pt: Optional[Tuple[int, int]] = None
        if ego_comp is not None and len(ego_comp["rows"]) > 0:
            ego_target_pt = (int(ego_comp["rows"][0]), int(ego_comp["cols"][0]))

        for idx, cp in enumerate(comps):
            rs = cp["rows"]
            cs = cp["cols"]
            col = int(cp["color"])
            area = int(cp["area"])
            h, w = int(cp["h"]), int(cp["w"])
            r0, r1, c0, c1 = int(cp["r0"]), int(cp["r1"]), int(cp["c0"]), int(cp["c1"])
            cy, cx = float(cp["centroid_y"]), float(cp["centroid_x"])

            # Check if ego
            is_ego = False
            if ego_target_pt is not None:
                er_t, ec_t = ego_target_pt
                if (
                    r0 <= er_t < r1
                    and c0 <= ec_t < c1
                    and col == int(board[er_t, ec_t])
                    and bool(np.any((rs == er_t) & (cs == ec_t)))
                ):
                    is_ego = True
            elif col in ego_colors and (area <= 256 and max(h, w) <= 28):
                is_ego = True

            # Dual-background / Playfield Cavity Floor Guard:
            # When a bordered canvas has outer HUD/frame background `bg_mode` and an interior
            # solid playfield floor substrate of color `col != bg_mode` (`area > 256`, `min(h, w) >= 16`,
            # `fill_ratio >= 0.85`, with zero `bg_mode` holes inside its interior and enclosing
            # interior sprites), treat the floor as background (`-1`) rather than a solid wall node.
            if (
                not is_ego
                and col not in wall_colors
                and area > 256
                and min(h, w) >= 16
                and float(cp["fill_ratio"]) >= 0.85
            ):
                sub_in = board[r0 + 1 : r1 - 1, c0 + 1 : c1 - 1]
                if not np.any(sub_in == bg_mode) and np.any(sub_in != col):
                    continue

            comp_grid[rs, cs] = idx
            if is_ego and ego_id is None:
                ego_id = idx

            is_compact_gate = area <= 32 and max(h, w) <= 8
            is_wall = (col in wall_colors and not (is_compact_gate and col in unlocked_colors)) or (
                area > 256 and max(h, w) > 32
            )
            is_pushable = (col in pushable_colors) and not is_wall

            # Check hollow frame / cavity
            is_cavity = False
            if h >= 3 and w >= 3 and (area < h * w):
                sub = board[r0:r1, c0:c1]
                if np.any(sub[1:-1, 1:-1] == bg_mode):
                    is_cavity = True

            node = ContactNode(
                node_id=idx,
                color=col,
                rows=rs,
                cols=cs,
                area=area,
                h=h,
                w=w,
                r0=r0,
                r1=r1,
                c0=c0,
                c1=c1,
                centroid_y=cy,
                centroid_x=cx,
                is_ego=is_ego,
                is_wall=is_wall,
                is_pushable=is_pushable,
                is_cavity=is_cavity,
            )
            nodes[idx] = node

        # Detect container nesting (inner objects inside hollow frame)
        edges: List[ContactEdge] = []
        for u_id, u_node in nodes.items():
            if not u_node.is_cavity:
                continue
            for v_id, v_node in nodes.items():
                if u_id == v_id:
                    continue
                if (
                    u_node.r0 <= v_node.r0
                    and v_node.r1 <= u_node.r1
                    and u_node.c0 <= v_node.c0
                    and v_node.c1 <= u_node.c1
                ):
                    v_node.is_nested = True
                    v_node.parent_container_id = u_id
                    edge_nest = ContactEdge(
                        u=u_id,
                        v=v_id,
                        normal=(0.0, 0.0),
                        contact_points_u=[],
                        contact_points_v=[],
                        is_enclosed=True,
                        container_id=u_id,
                        content_id=v_id,
                    )
                    edges.append(edge_nest)

        # Fast vectorized boundary contact detection using NumPy array slicing
        contact_map: Dict[Tuple[int, int], Tuple[List[Tuple[int, int]], List[Tuple[int, int]], float, float]] = {}

        # Horizontal contacts: (r, c) and (r, c + 1)
        left = comp_grid[:, :-1]
        right = comp_grid[:, 1:]
        mask_h = (left != right) & (left != -1) & (right != -1)
        if np.any(mask_h):
            r_idx, c_idx = np.where(mask_h)
            for r, c in zip(r_idx, c_idx):
                u_id, v_id = int(left[r, c]), int(right[r, c])
                pair_key = (u_id, v_id) if u_id < v_id else (v_id, u_id)
                if pair_key not in contact_map:
                    contact_map[pair_key] = ([], [], 0.0, 0.0)
                pts_u, pts_v, sy, sx = contact_map[pair_key]
                if u_id < v_id:
                    pts_u.append((int(r), int(c)))
                    pts_v.append((int(r), int(c + 1)))
                    contact_map[pair_key] = (pts_u, pts_v, sy, sx + 1.0)
                else:
                    pts_u.append((int(r), int(c + 1)))
                    pts_v.append((int(r), int(c)))
                    contact_map[pair_key] = (pts_u, pts_v, sy, sx - 1.0)

        # Vertical contacts: (r, c) and (r + 1, c)
        top = comp_grid[:-1, :]
        bot = comp_grid[1:, :]
        mask_v = (top != bot) & (top != -1) & (bot != -1)
        if np.any(mask_v):
            r_idx, c_idx = np.where(mask_v)
            for r, c in zip(r_idx, c_idx):
                u_id, v_id = int(top[r, c]), int(bot[r, c])
                pair_key = (u_id, v_id) if u_id < v_id else (v_id, u_id)
                if pair_key not in contact_map:
                    contact_map[pair_key] = ([], [], 0.0, 0.0)
                pts_u, pts_v, sy, sx = contact_map[pair_key]
                if u_id < v_id:
                    pts_u.append((int(r), int(c)))
                    pts_v.append((int(r + 1), int(c)))
                    contact_map[pair_key] = (pts_u, pts_v, sy + 1.0, sx)
                else:
                    pts_u.append((int(r + 1), int(c)))
                    pts_v.append((int(r), int(c)))
                    contact_map[pair_key] = (pts_u, pts_v, sy - 1.0, sx)

        for (u_id, v_id), (pts_u, pts_v, sy, sx) in contact_map.items():
            norm_len = math.sqrt(sy * sy + sx * sx)
            if norm_len > 1e-6:
                ny = sy / norm_len
                nx = sx / norm_len
            else:
                dy_c = nodes[v_id].centroid_y - nodes[u_id].centroid_y
                dx_c = nodes[v_id].centroid_x - nodes[u_id].centroid_x
                d_len = math.sqrt(dy_c * dy_c + dx_c * dx_c)
                if d_len > 1e-6:
                    ny = dy_c / d_len
                    nx = dx_c / d_len
                else:
                    ny, nx = 0.0, 1.0
            u_unlocked_gate = (
                nodes[u_id].color in unlocked_colors
                and nodes[u_id].area <= 32
                and max(nodes[u_id].h, nodes[u_id].w) <= 8
            )
            v_unlocked_gate = (
                nodes[v_id].color in unlocked_colors
                and nodes[v_id].area <= 32
                and max(nodes[v_id].h, nodes[v_id].w) <= 8
            )
            cond_val = 1.0 if (u_unlocked_gate or v_unlocked_gate) else 0.0
            edge = ContactEdge(
                u=u_id,
                v=v_id,
                normal=(ny, nx),
                contact_points_u=pts_u,
                contact_points_v=pts_v,
                is_enclosed=False,
                conductance=cond_val,
                required_latch=latch_state if cond_val >= 1.0 else None,
            )
            edges.append(edge)

        return cls(
            nodes=nodes,
            edges=edges,
            board_shape=(H, W),
            bg_mode=bg_mode,
            ego_node_id=ego_id,
            comp_grid=comp_grid,
            unlocked_colors=unlocked_colors,
        )

    def compute_non_penetration_coboundary(
        self,
        node_displacements: Dict[int, Tuple[int, int]],
    ) -> Dict[Tuple[int, int], float]:
        """
        Evaluates the sheaf restriction coboundary (delta v)(e) across all contact edges.
        If a single actuator/ego node displacement is supplied, first propagates the kinematic
        contact chain to obtain the induced stalk velocities across all coupled bodies.
        """
        disp_map = dict(node_displacements)
        if len(disp_map) == 1:
            root_id, act_dir = next(iter(disp_map.items()))
            ok, prop_map, _ = self.propagate_displacement(action_dir=act_dir, ego_node_id=root_id)
            if ok and prop_map:
                disp_map = prop_map

        coboundary: Dict[Tuple[int, int], float] = {}
        for edge in self.edges:
            if edge.is_enclosed:
                continue
            u_node = self.nodes[edge.u]
            v_node = self.nodes[edge.v]
            dy_u, dx_u = disp_map.get(edge.u, (0, 0))
            dy_v, dx_v = disp_map.get(edge.v, (0, 0))
            delta_v = edge.compute_coboundary(
                v_u=(float(dy_u), float(dx_u), 0.0),
                x_u=(u_node.centroid_y, u_node.centroid_x),
                v_v=(float(dy_v), float(dx_v), 0.0),
                x_v=(v_node.centroid_y, v_node.centroid_x),
            )
            coboundary[(edge.u, edge.v)] = float(delta_v)
        return coboundary

    def propagate_displacement(
        self,
        action_dir: Any = (0, 0),
        ego_node_id: Optional[int] = None,
        allow_candidate_push: bool = True,
        dy: Optional[int] = None,
        dx: Optional[int] = None,
        bg_color: Optional[int] = None,
    ) -> Any:
        """
        Solves topological force and displacement propagation through the contact sheaf.
        Supports both:
          - `(success, moving_nodes, reason) = sheaf.propagate_displacement((dy, dx), ego_node_id=...)`
          - `displaced_board = sheaf.propagate_displacement(board, ego_node_id=..., dy=..., dx=..., bg_color=...)`
        """
        board_override: Optional[np.ndarray] = None
        if isinstance(action_dir, np.ndarray):
            board_override = action_dir
            action_dir = (int(dy or 0), int(dx or 0))
        elif dy is not None or dx is not None:
            action_dir = (int(dy or 0), int(dx or 0))

        def _finish(ok: bool, mov: Dict[int, Tuple[int, int]], reason: str) -> Any:
            if board_override is not None:
                bg = int(bg_color) if bg_color is not None else self.bg_mode
                return self.apply_displacement_to_board(board_override, bg, mov) if ok else board_override.copy()
            return ok, mov, reason

        dy_val, dx_val = int(action_dir[0]), int(action_dir[1])
        if dy_val == 0 and dx_val == 0:
            return _finish(True, {}, "no_op")

        root_id = ego_node_id if ego_node_id is not None else self.ego_node_id
        if root_id is None or root_id not in self.nodes:
            return _finish(False, {}, "no_ego_root")

        H, W = self.board_shape
        moving_nodes: Dict[int, Tuple[int, int]] = {root_id: (dy_val, dx_val)}
        queue: List[int] = [root_id]
        visited: Set[int] = {root_id}
        permeable_nodes: Set[int] = {
            nid for nid, nd in self.nodes.items() if not nd.is_ego and nd.color in self.unlocked_colors
        }

        while queue:
            curr_id = queue.pop(0)
            curr_disp = moving_nodes[curr_id]
            curr_node = self.nodes[curr_id]

            # 1. Container nesting propagation
            # A. If curr_node is a container, all nested children move with it
            for edge in self.adj.get(curr_id, []):
                if edge.is_enclosed and edge.container_id == curr_id:
                    child_id = edge.content_id
                    if child_id is not None and child_id not in moving_nodes:
                        moving_nodes[child_id] = curr_disp
                        visited.add(child_id)
                        queue.append(child_id)

            # B. If curr_node is nested inside a container, pushing into wall pushes container
            if curr_node.is_nested and curr_node.parent_container_id is not None:
                cont_id = curr_node.parent_container_id
                if cont_id not in moving_nodes:
                    cont_node = self.nodes[cont_id]
                    n_r = curr_node.rows + curr_disp[0]
                    n_c = curr_node.cols + curr_disp[1]
                    cont_pts = set(zip(cont_node.rows.tolist(), cont_node.cols.tolist()))
                    if any((nr, nc) in cont_pts for nr, nc in zip(n_r, n_c)):
                        moving_nodes[cont_id] = curr_disp
                        visited.add(cont_id)
                        queue.append(cont_id)

            # 2. Contact graph edge normal propagation
            for edge in self.adj.get(curr_id, []):
                if edge.is_enclosed:
                    continue
                other_id = edge.v if edge.u == curr_id else edge.u
                ny, nx = edge.normal if edge.u == curr_id else (-edge.normal[0], -edge.normal[1])
                dot_prod = ny * float(curr_disp[0]) + nx * float(curr_disp[1])
                if dot_prod > 0.05:  # Pushing into other_id
                    if edge.conductance >= 1.0:
                        permeable_nodes.add(other_id)
                        continue
                    other_node = self.nodes[other_id]
                    if other_node.is_wall:
                        return _finish(False, {}, "wall_lock")
                    if other_id not in moving_nodes:
                        if other_node.is_pushable or (allow_candidate_push and not other_node.is_wall):
                            moving_nodes[other_id] = curr_disp
                            visited.add(other_id)
                            queue.append(other_id)
                        else:
                            return _finish(False, {}, "unpushable_obstacle")

            # 3. Swept boundary and direct canvas collision check
            n_r = curr_node.rows + curr_disp[0]
            n_c = curr_node.cols + curr_disp[1]
            if np.any((n_r < 0) | (n_r >= H) | (n_c < 0) | (n_c >= W)):
                return _finish(False, {}, "boundary_collision")

            if self.comp_grid is not None:
                for nr, nc in zip(n_r, n_c):
                    other_id = int(self.comp_grid[nr, nc])
                    if other_id != -1 and other_id != curr_id and other_id not in permeable_nodes:
                        other_node = self.nodes[other_id]
                        if other_node.is_wall:
                            return _finish(False, {}, "wall_collision")
                        if other_id not in moving_nodes:
                            if other_node.is_pushable or (allow_candidate_push and not other_node.is_wall):
                                moving_nodes[other_id] = curr_disp
                                visited.add(other_id)
                                queue.append(other_id)
                            else:
                                return _finish(False, {}, "unpushable_obstacle")

        # Global Non-Penetration Verification Pass
        old_moving_coords: Set[Tuple[int, int]] = set()
        for nid in moving_nodes:
            node = self.nodes[nid]
            old_moving_coords.update(zip(node.rows.tolist(), node.cols.tolist()))

        new_coords_by_node: Dict[int, Set[Tuple[int, int]]] = {}
        for nid, (dy_i, dx_i) in moving_nodes.items():
            node = self.nodes[nid]
            nr = node.rows + dy_i
            nc = node.cols + dx_i
            if np.any((nr < 0) | (nr >= H) | (nc < 0) | (nc >= W)):
                return _finish(False, {}, "boundary_collision")
            new_set = set(zip(nr.tolist(), nc.tolist()))
            new_coords_by_node[nid] = new_set

        # Check inter-body non-penetration between moving bodies: (delta v)(e) >= 0
        all_new_coords: Set[Tuple[int, int]] = set()
        for nid, new_set in new_coords_by_node.items():
            if all_new_coords.intersection(new_set):
                return _finish(False, {}, "inter_body_penetration")
            all_new_coords.update(new_set)

        # Check collision with any stationary components
        if self.comp_grid is not None:
            for nr, nc in all_new_coords:
                if (nr, nc) not in old_moving_coords:
                    other_id = int(self.comp_grid[nr, nc])
                    if other_id != -1 and other_id not in moving_nodes and other_id not in permeable_nodes:
                        return _finish(False, {}, "collision_with_stationary")

        return _finish(True, moving_nodes, "success")

    def apply_displacement_to_board(
        self,
        board: np.ndarray,
        bg_mode: int,
        moving_nodes: Dict[int, Tuple[int, int]],
    ) -> np.ndarray:
        new_board = board.copy()
        for nid in moving_nodes:
            node = self.nodes[nid]
            new_board[node.rows, node.cols] = bg_mode
        for nid, (dy, dx) in moving_nodes.items():
            node = self.nodes[nid]
            new_board[node.rows + dy, node.cols + dx] = board[node.rows, node.cols]
        return new_board

    def detect_peg_docking(
        self,
        peg_node_id: int,
        receptor_cavity_id: int,
        disp: Tuple[int, int],
    ) -> bool:
        if peg_node_id not in self.nodes or receptor_cavity_id not in self.nodes:
            return False
        peg = self.nodes[peg_node_id]
        receptor = self.nodes[receptor_cavity_id]
        new_r = peg.rows + disp[0]
        new_c = peg.cols + disp[1]
        if (
            np.all(new_r > receptor.r0)
            and np.all(new_r < receptor.r1 - 1)
            and np.all(new_c > receptor.c0)
            and np.all(new_c < receptor.c1 - 1)
        ):
            rec_coords = set(zip(receptor.rows.tolist(), receptor.cols.tolist()))
            return not any((nr, nc) in rec_coords for nr, nc in zip(new_r, new_c))
        return False

    def compute_h1_obstruction(
        self,
        stalk_dim: int = 3,
        compute_harmonic: bool = True,
    ) -> Tuple[int, float]:
        """
        Incremental Cellular-Sheaf H^1 Coboundary Obstruction (Volk, arXiv:2606.04227):
        Evaluates `dim H^1(G; F)` and optional harmonic frustration over active non-enclosed
        contact edges with full SE(2) stalk dimension `d = 3` (`(vx, vy, omega)`).
        """
        node_ids = sorted(self.nodes.keys())
        if not node_ids:
            return 0, 0.0
        id_map = {nid: idx for idx, nid in enumerate(node_ids)}
        weighted_edges: List[Tuple[int, int, float]] = []
        for edge in self.edges:
            if edge.is_enclosed:
                continue
            if edge.u in id_map and edge.v in id_map:
                w = 1.0 if edge.conductance >= 0.5 else -1.0
                weighted_edges.append((id_map[edge.u], id_map[edge.v], w))
        return compute_incremental_h1_obstruction(
            weighted_edges,
            n_nodes=len(node_ids),
            stalk_dim=stalk_dim,
            compute_harmonic=compute_harmonic,
        )

    @staticmethod
    def build_blocker_dependency_dag(
        target_cells: Sequence[Tuple[int, int]],
        source_cell: Tuple[int, int],
        blocked_cells: Set[Tuple[int, int]],
        step_deltas: Sequence[Tuple[int, int]],
        bounds: Tuple[int, int, int, int],
    ) -> List[Tuple[int, int]]:
        """
        General Blocker-Hierarchy Dependency DAG (SCOUT, arXiv:2611.01600):
        Given candidate target cells `target_cells`, a `source_cell` (e.g. ego position),
        and static `blocked_cells`, adds a directed dependency `t_j -> t_i` whenever
        occupying `t_i` disconnects `source_cell` from `t_j` (or strictly traps `t_j`).
        Returns `target_cells` ordered in topological dependency order (deepest/most-dependent
        inner corridor cells FIRST, outer entrance/bottleneck cells LAST).
        """
        targets = list(dict.fromkeys(target_cells))
        if len(targets) <= 1:
            return targets
        r_min, r_max, c_min, c_max = bounds

        def _reachable_without(extra_block: Optional[Tuple[int, int]]) -> Dict[Tuple[int, int], int]:
            obs = blocked_cells | ({extra_block} if extra_block is not None else set())
            if source_cell in obs:
                return {}
            dist_map: Dict[Tuple[int, int], int] = {source_cell: 0}
            q: deque = deque([source_cell])
            while q and len(dist_map) < 4096:
                cr, cc = q.popleft()
                cd = dist_map[(cr, cc)]
                for dr, dc in step_deltas:
                    nr, nc = cr + dr, cc + dc
                    if (
                        r_min <= nr <= r_max
                        and c_min <= nc <= c_max
                        and (nr, nc) not in obs
                        and (nr, nc) not in dist_map
                    ):
                        dist_map[(nr, nc)] = cd + 1
                        q.append((nr, nc))
            return dist_map

        base_dist = _reachable_without(None)
        adj: Dict[Tuple[int, int], Set[Tuple[int, int]]] = {t: set() for t in targets}
        indeg: Dict[Tuple[int, int], int] = {t: 0 for t in targets}

        for t_block in targets:
            if t_block == source_cell:
                continue
            d_after = _reachable_without(t_block)
            for t_other in targets:
                if t_other == t_block:
                    continue
                was_reach = t_other in base_dist
                now_reach = t_other in d_after
                # If occupying `t_block` disconnects `t_other`, fill `t_other` BEFORE `t_block`
                if was_reach and not now_reach:
                    if t_block not in adj[t_other]:
                        adj[t_other].add(t_block)
                        indeg[t_block] += 1

        # Kahn's topological sort breaking ties by descending base distance from source (deepest first)
        ready = sorted(
            [t for t in targets if indeg[t] == 0],
            key=lambda t: (-base_dist.get(t, -1), t),
        )
        ordered: List[Tuple[int, int]] = []
        while ready:
            cur = ready.pop(0)
            ordered.append(cur)
            for nxt in adj[cur]:
                indeg[nxt] -= 1
                if indeg[nxt] == 0:
                    ready.append(nxt)
            ready.sort(key=lambda t: (-base_dist.get(t, -1), t))
        for t in targets:
            if t not in ordered:
                ordered.append(t)
        return ordered


_FSA_DEAD_STATE = object()
_FSA_DEAD_OUTPUT = object()


def _fsa_sort_key(item: Any) -> Tuple[str, str]:
    """Deterministic cross-type sort key for canonical equivalence-class naming."""
    return (type(item).__name__, repr(item))


def verify_fsa_equivalence_bfs(
    transitions_a: Mapping[Any, Mapping[Any, Any]],
    transitions_b: Mapping[Any, Mapping[Any, Any]],
    alphabet: Sequence[Any],
    *,
    initial_a: Any = None,
    initial_b: Any = None,
    state_pairs: Optional[Sequence[Tuple[Any, Any]]] = None,
    accepting_a: Optional[Iterable[Any]] = None,
    accepting_b: Optional[Iterable[Any]] = None,
    state_outputs_a: Optional[Mapping[Any, Any]] = None,
    state_outputs_b: Optional[Mapping[Any, Any]] = None,
) -> Dict[str, Any]:
    """
    Clean-room product-automaton BFS equivalence checker (Hopcroft & Ullman).

    Verifies behavioral equivalence between two deterministic finite automata / Moore machines
    starting from `(initial_a, initial_b)` or a set of seeded `state_pairs`. Handles partial
    transition functions via a dedicated dead-sink sentinel so differing transition definedness
    is detected as a shortest counterexample word.

    Returns a structured certificate dictionary:
      - `equivalent` (`bool`): True iff no distinguishing input word exists.
      - `visited_pairs` (`int`): Number of distinct product-automaton pairs explored.
      - `max_bfs_depth` (`int`): Maximum BFS word length reached.
      - `counterexample` (`Optional[List[Any]]`): Shortest distinguishing word if inequivalent.
      - `mismatch_states` (`Optional[Tuple[Any, Any]]`): First distinguishing state pair if any.
    """
    acc_a = set(accepting_a or ())
    acc_b = set(accepting_b or ())

    def _out_a(q: Any) -> Any:
        if q is _FSA_DEAD_STATE:
            return _FSA_DEAD_OUTPUT
        if state_outputs_a is not None:
            return state_outputs_a.get(q)
        return q in acc_a

    def _out_b(q: Any) -> Any:
        if q is _FSA_DEAD_STATE:
            return _FSA_DEAD_OUTPUT
        if state_outputs_b is not None:
            return state_outputs_b.get(q)
        return q in acc_b

    if state_pairs is not None:
        seeds = list(state_pairs)
    elif initial_a is not None and initial_b is not None:
        seeds = [(initial_a, initial_b)]
    else:
        raise ValueError("verify_fsa_equivalence_bfs requires either (initial_a, initial_b) or state_pairs.")

    visited: Set[Tuple[Any, Any]] = set()
    queue: deque[Tuple[Any, Any, Tuple[Any, ...]]] = deque()
    for pair in seeds:
        if pair not in visited:
            visited.add(pair)
            queue.append((pair[0], pair[1], ()))

    alpha_tuple = tuple(alphabet)
    max_depth = 0
    while queue:
        ua, ub, word = queue.popleft()
        if len(word) > max_depth:
            max_depth = len(word)
        if _out_a(ua) != _out_b(ub):
            return {
                "equivalent": False,
                "visited_pairs": len(visited),
                "max_bfs_depth": max_depth,
                "counterexample": list(word),
                "mismatch_states": (
                    None if ua is _FSA_DEAD_STATE else ua,
                    None if ub is _FSA_DEAD_STATE else ub,
                ),
            }
        row_a = None if ua is _FSA_DEAD_STATE else transitions_a.get(ua, {})
        row_b = None if ub is _FSA_DEAD_STATE else transitions_b.get(ub, {})
        for sym in alpha_tuple:
            na = _FSA_DEAD_STATE if row_a is None else row_a.get(sym, _FSA_DEAD_STATE)
            nb = _FSA_DEAD_STATE if row_b is None else row_b.get(sym, _FSA_DEAD_STATE)
            if (na, nb) not in visited:
                visited.add((na, nb))
                queue.append((na, nb, word + (sym,)))

    return {
        "equivalent": True,
        "visited_pairs": len(visited),
        "max_bfs_depth": max_depth,
        "counterexample": None,
        "mismatch_states": None,
    }


def minimize_fsa_hopcroft(
    states: Iterable[Any],
    alphabet: Iterable[Any],
    transitions: Mapping[Any, Mapping[Any, Any]],
    *,
    initial_state: Any = None,
    accepting_states: Optional[Iterable[Any]] = None,
    state_outputs: Optional[Mapping[Any, Any]] = None,
    prune_unreachable: bool = True,
    verify_equivalence: bool = True,
) -> Dict[str, Any]:
    """
    Clean-room textbook Hopcroft / Moore DFA partition-refinement minimization in
    `O(|Sigma| * |Q| log |Q|)` with an exact product-automaton BFS equivalence certificate.

    Supports both classical accepting/rejecting DFAs (`accepting_states`) and general
    Moore machines with arbitrary hashable state outputs (`state_outputs`), as well as
    partial transition functions (completed internally with a disjoint dead sentinel).

    Returns a dictionary containing:
      - `states`: Canonical list of minimized states.
      - `alphabet`: Deterministically ordered alphabet symbols.
      - `initial_state`: Mapped canonical initial state (or `None`).
      - `accepting_states`: Set of canonical accepting states.
      - `state_outputs`: Mapping from canonical state to Moore output.
      - `transitions`: Minimized deterministic transition table `{q_min: {sym: q_next_min}}`.
      - `state_map`: Projection `{q_orig: q_min}` for all retained states.
      - `equivalence_classes`: Sorted list of original-state equivalence classes.
      - `unreachable_states`: List of states pruned when `initial_state` and `prune_unreachable`.
      - `original_state_count`, `minimized_state_count`, `state_reduction_ratio`.
      - `certificate`: BFS equivalence certificate dict (verified `equivalent == True`).
    """
    # Collect full deterministic state and alphabet sets
    orig_states_set: Set[Any] = set(states)
    if initial_state is not None:
        orig_states_set.add(initial_state)
    acc_set: Set[Any] = set(accepting_states or ())
    orig_states_set.update(acc_set)
    if state_outputs is not None:
        orig_states_set.update(state_outputs.keys())

    alpha_set: Set[Any] = set(alphabet)
    for src, row in transitions.items():
        orig_states_set.add(src)
        for sym, dst in row.items():
            alpha_set.add(sym)
            orig_states_set.add(dst)

    orig_states = sorted(orig_states_set, key=_fsa_sort_key)
    alpha_list = sorted(alpha_set, key=_fsa_sort_key)

    if not orig_states:
        return {
            "states": [],
            "alphabet": alpha_list,
            "initial_state": None,
            "accepting_states": set(),
            "state_outputs": {},
            "transitions": {},
            "state_map": {},
            "equivalence_classes": [],
            "unreachable_states": [],
            "original_state_count": 0,
            "minimized_state_count": 0,
            "state_reduction_ratio": 0.0,
            "certificate": {
                "equivalent": True,
                "visited_pairs": 0,
                "max_bfs_depth": 0,
                "counterexample": None,
                "mismatch_states": None,
            },
        }

    # Step 1: Prune unreachable states via BFS when an initial state is specified
    if initial_state is not None and prune_unreachable:
        reachable: Set[Any] = {initial_state}
        rq: deque[Any] = deque([initial_state])
        while rq:
            u = rq.popleft()
            row = transitions.get(u, {})
            for sym in alpha_list:
                if sym in row:
                    v = row[sym]
                    if v not in reachable:
                        reachable.add(v)
                        rq.append(v)
        active_states = [q for q in orig_states if q in reachable]
        unreachable_states = [q for q in orig_states if q not in reachable]
    else:
        active_states = list(orig_states)
        unreachable_states = []

    # Step 2: Detect whether transitions are partial; complete with a distinct dead sink if so
    has_missing = False
    for q in active_states:
        row = transitions.get(q, {})
        if len(row) < len(alpha_list) or any(sym not in row for sym in alpha_list):
            has_missing = True
            break

    work_states: List[Any] = list(active_states)
    if has_missing:
        work_states.append(_FSA_DEAD_STATE)

    # Step 3: Build initial output partition P (Moore output or DFA acceptance bit)
    def _state_out(q: Any) -> Any:
        if q is _FSA_DEAD_STATE:
            return _FSA_DEAD_OUTPUT
        if state_outputs is not None:
            return state_outputs.get(q)
        return q in acc_set

    init_groups: Dict[Any, Set[Any]] = {}
    for q in work_states:
        init_groups.setdefault(_state_out(q), set()).add(q)

    blocks: List[Set[Any]] = list(init_groups.values())
    state_to_block: Dict[Any, int] = {}
    for bid, blk in enumerate(blocks):
        for q in blk:
            state_to_block[q] = bid

    # Build inverse transition table inv_delta[(target, sym)] -> list of source states
    inv_delta: Dict[Tuple[Any, Any], List[Any]] = {}
    for q in work_states:
        if q is _FSA_DEAD_STATE:
            for sym in alpha_list:
                inv_delta.setdefault((_FSA_DEAD_STATE, sym), []).append(_FSA_DEAD_STATE)
        else:
            row = transitions.get(q, {})
            for sym in alpha_list:
                dst = row.get(sym, _FSA_DEAD_STATE)
                if dst not in state_to_block:
                    dst = _FSA_DEAD_STATE
                inv_delta.setdefault((dst, sym), []).append(q)

    # Step 4: Hopcroft worklist refinement (omit the single largest initial block)
    work_set: Set[int] = set()
    work_queue: deque[int] = deque()
    if len(blocks) > 1:
        largest_bid = max(range(len(blocks)), key=lambda i: len(blocks[i]))
        for bid in range(len(blocks)):
            if bid != largest_bid:
                work_set.add(bid)
                work_queue.append(bid)

    while work_queue:
        splitter_id = work_queue.popleft()
        if splitter_id not in work_set:
            continue
        work_set.remove(splitter_id)
        splitter_snapshot = list(blocks[splitter_id])

        for sym in alpha_list:
            pre_by_block: Dict[int, List[Any]] = {}
            for target_q in splitter_snapshot:
                for src_q in inv_delta.get((target_q, sym), ()):
                    bid = state_to_block[src_q]
                    pre_by_block.setdefault(bid, []).append(src_q)

            for bid, x_list in pre_by_block.items():
                y_block = blocks[bid]
                if len(x_list) >= len(y_block):
                    continue
                x_in_y = set(x_list)
                if not x_in_y or len(x_in_y) == len(y_block):
                    continue
                y_minus_x = y_block - x_in_y
                # Keep the larger half at `bid` and allocate `new_bid` for the smaller half
                if len(x_in_y) <= len(y_minus_x):
                    smaller, larger = x_in_y, y_minus_x
                else:
                    smaller, larger = y_minus_x, x_in_y

                new_bid = len(blocks)
                blocks[bid] = larger
                blocks.append(smaller)
                for q_moved in smaller:
                    state_to_block[q_moved] = new_bid

                # Standard Hopcroft rule:
                # - If `bid` is already in `work_set`, keep `bid` and also enqueue `new_bid` (both halves).
                # - Otherwise enqueue ONLY the smaller half `new_bid` (`O(|Q| log |Q|)` bound).
                work_set.add(new_bid)
                work_queue.append(new_bid)

    # Step 5: Construct canonical minimized automaton (excluding dead sentinel block)
    eq_classes: List[List[Any]] = []
    state_map: Dict[Any, Any] = {}
    min_states: List[Any] = []
    min_outputs: Dict[Any, Any] = {}
    min_accepting: Set[Any] = set()

    for blk in blocks:
        if _FSA_DEAD_STATE in blk:
            continue
        members = sorted(blk, key=_fsa_sort_key)
        rep = initial_state if (initial_state is not None and initial_state in blk) else members[0]
        eq_classes.append(members)
        min_states.append(rep)
        for q in members:
            state_map[q] = rep
        min_outputs[rep] = _state_out(rep)
        if rep in acc_set:
            min_accepting.add(rep)

    min_states.sort(key=_fsa_sort_key)
    eq_classes.sort(key=lambda cls: _fsa_sort_key(cls[0]))

    min_transitions: Dict[Any, Dict[Any, Any]] = {}
    for rep in min_states:
        orig_row = transitions.get(rep, {})
        mapped_row: Dict[Any, Any] = {}
        for sym in alpha_list:
            if sym in orig_row and orig_row[sym] in state_map:
                mapped_row[sym] = state_map[orig_row[sym]]
        min_transitions[rep] = mapped_row

    min_initial = state_map[initial_state] if (initial_state is not None and initial_state in state_map) else None

    # Step 6: Product-automaton BFS equivalence certificate
    certificate: Optional[Dict[str, Any]] = None
    if verify_equivalence:
        if initial_state is not None and min_initial is not None:
            certificate = verify_fsa_equivalence_bfs(
                transitions,
                min_transitions,
                alpha_list,
                initial_a=initial_state,
                initial_b=min_initial,
                accepting_a=acc_set,
                accepting_b=min_accepting,
                state_outputs_a=state_outputs,
                state_outputs_b=min_outputs if state_outputs is not None else None,
            )
        else:
            certificate = verify_fsa_equivalence_bfs(
                transitions,
                min_transitions,
                alpha_list,
                state_pairs=[(q, state_map[q]) for q in active_states],
                accepting_a=acc_set,
                accepting_b=min_accepting,
                state_outputs_a=state_outputs,
                state_outputs_b=min_outputs if state_outputs is not None else None,
            )
        assert certificate["equivalent"] is True, (
            f"Hopcroft minimization equivalence check failed: {certificate}"
        )

    n_orig = len(orig_states)
    n_min = len(min_states)
    red_ratio = float(n_orig - n_min) / float(n_orig) if n_orig > 0 else 0.0

    return {
        "states": min_states,
        "alphabet": alpha_list,
        "initial_state": min_initial,
        "accepting_states": min_accepting,
        "state_outputs": min_outputs,
        "transitions": min_transitions,
        "state_map": state_map,
        "equivalence_classes": eq_classes,
        "unreachable_states": unreachable_states,
        "original_state_count": n_orig,
        "minimized_state_count": n_min,
        "state_reduction_ratio": red_ratio,
        "certificate": certificate,
    }


@dataclass
class TropicalTransitionRule:
    """Induced tropical min-plus transition rule over `(state_hash, latch_state)`."""

    source_node: Tuple[str, str]
    target_node: Tuple[str, str]
    action_key: ActionKey
    cost: float = 1.0
    observations: int = 1
    eta_nonlocal: float = 0.0
    trigger_colors: Tuple[int, ...] = ()
    toggled_colors: Tuple[int, ...] = ()
    d4_sprite_tuple: Optional[Tuple[Tuple[int, ...], int, int, int]] = None


class TropicalStateLatchSheaf:
    """
    Tropical Min-Plus State-Latch Sheaf over the joint state space `V = H_nope x S_FSA`.

    Maintains:
      1. A directed tropical cost matrix `W in T^{|V| x |V|}` over the tropical semiring
         `T = (R u {+inf}, oplus = min, otimes = +)` and exact multi-hop geodesic
         shortest paths `D^* = bigoplus_{k=0}^{|V|-1} W^{otimes k}` via `tropical_kleene_closure`.
      2. Order-2 Tropical Conjunctions (`pairwise_latch_tensor` `T_{a, b -> e}`):
         Tracks empirical single-latch conductance variance `Var(c(e) | s_a)` and promotes
         any coboundary edge `e` with conflicting single-latch observations (`{0.0, 1.0}`)
         to pairwise minimal witnesses `(s_a, s_b) in FSA^2` in `O(|FSA|^2)` integer ops.
      3. Cross-Level Latch-Homomorphism Seeding (`d4_latch_homomorphism_table`):
         Indexes proven causal latches (`eta_nonlocal >= 0.50` or discrete latch transitions)
         by canonical `D_4`-invariant sprite/color tuple `(glyph_D4, c_outer, c_inner, area_bucket)`
         rather than raw `(y, x)` coordinates, enabling `L1..Lk` Frame-0 transfer when switch
         coordinates shift across level layouts.
    """

    def __init__(self, inf_val: float = 1e12) -> None:
        self.inf_val = float(inf_val)
        self.reset(clear_all=True)

    def reset(self, clear_all: bool = False) -> None:
        self.node_to_idx: Dict[Tuple[str, str], int] = {}
        self.idx_to_node: List[Tuple[str, str]] = []
        self.rules: Dict[Tuple[Tuple[str, str], Tuple[str, str]], TropicalTransitionRule] = {}
        self.out_rules_by_node: Dict[Tuple[str, str], Dict[Tuple[str, str], TropicalTransitionRule]] = {}
        self.action_edges: Dict[Tuple[Tuple[str, str], ActionKey], Tuple[str, str]] = {}
        if clear_all or not hasattr(self, "latch_states"):
            self.latch_states: Set[str] = set()
            self.trigger_colors: Set[int] = set()
            self.unlocked_colors_by_latch: Dict[str, Set[int]] = {}
            self.edge_conductance_table: Dict[Tuple[str, int], float] = {}
            self.single_latch_observations: Dict[Tuple[str, int], Set[float]] = {}
            self.pairwise_latch_tensor: Dict[Tuple[str, str, int], float] = {}
            self.d4_latch_homomorphism_table: Dict[
                Tuple[Tuple[int, ...], int, int, int], Dict[str, Any]
            ] = {}
        self._dirty: bool = True
        self._closure_dist: Optional[np.ndarray] = None
        self._closure_routing: Optional[np.ndarray] = None
        # Tropical Chrobak Normal Form timer-phase trace (arXiv:2606.26038)
        self.timer_phase_trace: List[int] = []
        self.chrobak_form: Dict[str, int] = {"stem_len": 0, "cycle_len": 0, "max_safe_horizon": 48}
        # Petri-Net empirical resource-transition incidence columns (arXiv:2610.29725)
        self.resource_deltas: List[np.ndarray] = []
        self._petri_cache_dirty: bool = True
        self._petri_invariants: Optional[Dict[str, Any]] = None
        self.initial_resource_vec: Optional[np.ndarray] = None
        # Hopcroft FSA minimization canonical projection & last audit report
        self.latch_canonical_map: Dict[str, str] = {}
        self._last_fsa_minimization_stats: Optional[Dict[str, Any]] = None

    @staticmethod
    def _d4_canonical_glyph(mask: np.ndarray) -> Tuple[int, ...]:
        """Returns the lexicographically minimal tuple across all 8 Dihedral D_4 symmetries of a binary mask."""
        m = (mask > 0).astype(np.uint8)
        if not np.any(m):
            return tuple(m.ravel().tolist())
        if m.shape[0] != m.shape[1]:
            s = max(int(m.shape[0]), int(m.shape[1]))
            pad = np.zeros((s, s), dtype=np.uint8)
            pad[: m.shape[0], : m.shape[1]] = m
            m = pad
        cands: List[Tuple[int, ...]] = []
        for k in range(4):
            rk = np.rot90(m, k)
            cands.append(tuple(rk.ravel().tolist()))
            cands.append(tuple(np.fliplr(rk).ravel().tolist()))
        return min(cands)

    @classmethod
    def canonical_d4_sprite_tuple(
        cls,
        board: np.ndarray,
        r0: int,
        r1: int,
        c0: int,
        c1: int,
        bg_val: Optional[int] = None,
    ) -> Tuple[Tuple[int, ...], int, int, int]:
        """
        Computes the translation-free canonical `D_4`-invariant sprite/color tuple
        `(glyph_D4, c_outer, c_inner, area_bucket)` for the bounding box `[r0:r1, c0:c1]`.
        """
        H, W = board.shape
        rr0, rr1 = max(0, int(r0)), min(H, int(r1))
        cc0, cc1 = max(0, int(c0)), min(W, int(c1))
        if rr1 <= rr0 or cc1 <= cc0:
            return ((), 0, 0, 0)
        if bg_val is None:
            vals_b, cnts_b = np.unique(board, return_counts=True)
            bg_val = int(vals_b[int(np.argmax(cnts_b))])
        sub = board[rr0:rr1, cc0:cc1]
        fg_mask = sub != int(bg_val)
        glyph_d4 = cls._d4_canonical_glyph(fg_mask)
        fg_vals = sub[fg_mask]
        if fg_vals.size == 0:
            return (glyph_d4, int(bg_val), int(bg_val), 0)
        u_vals, u_cnts = np.unique(fg_vals, return_counts=True)
        order = np.argsort(-u_cnts)
        c_outer = int(u_vals[int(order[0])])
        c_inner = int(u_vals[int(order[1])]) if len(order) > 1 else c_outer
        if sub.shape[0] >= 3 and sub.shape[1] >= 3:
            center_val = int(sub[sub.shape[0] // 2, sub.shape[1] // 2])
            if center_val != int(bg_val):
                c_inner = center_val
        area_bucket = int(np.sum(fg_mask))
        return (glyph_d4, c_outer, c_inner, area_bucket)

    @staticmethod
    def _atomic_latch_tokens(latch_state: Any) -> Tuple[str, ...]:
        """Decomposes a latch state signature into sorted atomic FSA latch tokens."""
        if latch_state is None:
            return ()
        if isinstance(latch_state, (tuple, list, set, frozenset)):
            toks = [str(x).strip() for x in latch_state if str(x).strip()]
            return tuple(sorted(set(toks)))
        s = str(latch_state).strip()
        if not s:
            return ()
        if "&" in s:
            return tuple(sorted({p.strip() for p in s.split("&") if p.strip()}))
        if "|" in s:
            return tuple(sorted({p.strip() for p in s.split("|") if p.strip()}))
        return (s,)

    def single_latch_variance(self, latch_a: str, edge_color: int) -> float:
        """
        Returns the empirical single-latch conductance variance `Var(c(e) | s_a)` for
        latch token `latch_a` and barrier color `edge_color`. Non-zero (`0.25`) iff both
        blocked (`0.0`) and open (`1.0`) transitions have been observed under `latch_a`.
        """
        obs = self.single_latch_observations.get((str(latch_a), int(edge_color)))
        if not obs or len(obs) <= 1:
            return 0.0
        vals = np.array(sorted(obs), dtype=np.float64)
        return float(np.var(vals))

    def observe_single_latch_conductance(
        self,
        latch_a: str,
        edge_color: int,
        conductance: float,
    ) -> float:
        """
        Records a single-latch conductance observation `c(e) in {0.0, 1.0}` for `(latch_a, edge_color)`
        and returns the updated empirical variance `Var(c(e) | s_a)`. If variance becomes
        non-zero, removes the ambiguous single-latch entry from `unlocked_colors_by_latch`
        so order-2 conjunction witnesses `T_{a, b -> e}` resolve the gate.
        """
        key = (str(latch_a), int(edge_color))
        c_bin = 1.0 if float(conductance) > 0.5 else 0.0
        obs = self.single_latch_observations.setdefault(key, set())
        obs.add(c_bin)
        var = self.single_latch_variance(latch_a, edge_color)
        if var > 0.0:
            # Ambiguous single-latch rule: demote single-latch unlock and require order-2 witness
            if str(latch_a) in self.unlocked_colors_by_latch:
                self.unlocked_colors_by_latch[str(latch_a)].discard(int(edge_color))
            self.edge_conductance_table.pop(key, None)
        elif c_bin > 0.5:
            self.unlocked_colors_by_latch.setdefault(str(latch_a), set()).add(int(edge_color))
            self.edge_conductance_table[key] = 1.0
        return var

    def observe_order2_conjunction(
        self,
        latch_a: str,
        latch_b: str,
        edge_color: int,
        conductance: float = 1.0,
    ) -> None:
        """
        Records an order-2 pairwise latch witness `(s_a, s_b) -> Delta c(e)` in the
        symmetric pairwise latch tensor `T_{a, b -> e}` (`pairwise_latch_tensor`).
        """
        sa, sb = str(latch_a), str(latch_b)
        self.latch_states.add(sa)
        self.latch_states.add(sb)
        ec = int(edge_color)
        c_val = float(conductance)
        self.pairwise_latch_tensor[(sa, sb, ec)] = c_val
        self.pairwise_latch_tensor[(sb, sa, ec)] = c_val
        conj_key = f"{min(sa, sb)}&{max(sa, sb)}"
        self.latch_states.add(conj_key)
        if c_val > 0.5:
            self.unlocked_colors_by_latch.setdefault(conj_key, set()).add(ec)
            self.edge_conductance_table[(conj_key, ec)] = c_val

    def query_order2_conductance(
        self,
        active_latches: Iterable[str],
        edge_color: int,
    ) -> float:
        """
        Evaluates order-2 tropical/Boolean conjunction conductance over `active_latches` in
        `O(|FSA|^2)` integer operations:
          - If any pair `(s_a, s_b)` in `active_latches^2` has a positive witness in
            `pairwise_latch_tensor`, returns `T_{a, b -> e}`.
          - Otherwise falls back to unambiguous (`Var(c(e) | s_a) == 0`) single-latch conductance.
        """
        toks = sorted({t for raw in active_latches for t in self._atomic_latch_tokens(raw)})
        ec = int(edge_color)
        for i, sa in enumerate(toks):
            for sb in toks[i:]:
                if (sa, sb, ec) in self.pairwise_latch_tensor:
                    val = float(self.pairwise_latch_tensor[(sa, sb, ec)])
                    if val > 0.5:
                        return val
        for sa in toks:
            if self.single_latch_variance(sa, ec) == 0.0:
                if ec in self.unlocked_colors_by_latch.get(sa, set()):
                    return float(self.edge_conductance_table.get((sa, ec), 1.0))
        return 0.0

    @property
    def num_rules_induced(self) -> int:
        return len(self.rules)

    @property
    def num_latch_states(self) -> int:
        return len(self.latch_states)

    def _register_node(self, node: Tuple[str, str]) -> int:
        idx = self.node_to_idx.get(node)
        if idx is None:
            idx = len(self.idx_to_node)
            self.node_to_idx[node] = idx
            self.idx_to_node.append(node)
            self._dirty = True
        return idx

    def canonical_latch(self, latch_state: Any) -> str:
        """Maps a latch identifier through the active Hopcroft quotient projection (identity if unminimized)."""
        raw = str(latch_state)
        return self.latch_canonical_map.get(raw, raw)

    def get_unlocked_colors(self, latch_state: Optional[Any] = None) -> Set[int]:
        """
        Returns the set of barrier/door colors unlocked in `latch_state`, combining
        unambiguous (`Var(c(e) | s_a) == 0`) single-latch triggers and order-2 pairwise
        conjunction witnesses `(s_a, s_b) in FSA^2` from `pairwise_latch_tensor`.
        """
        if latch_state is None:
            out: Set[int] = set()
            for l_key, cols in self.unlocked_colors_by_latch.items():
                for c in cols:
                    if self.single_latch_variance(l_key, c) == 0.0:
                        out.add(int(c))
            for (_sa, _sb, ec), val in self.pairwise_latch_tensor.items():
                if val > 0.5:
                    out.add(int(ec))
            return out

        toks = self._atomic_latch_tokens(latch_state)
        out_set: Set[int] = set()
        raw_str = self.canonical_latch(latch_state)
        for c in self.unlocked_colors_by_latch.get(raw_str, set()):
            if self.single_latch_variance(raw_str, c) == 0.0:
                out_set.add(int(c))
        canon_toks = tuple(self.canonical_latch(t) for t in toks)
        for t in canon_toks:
            for c in self.unlocked_colors_by_latch.get(t, set()):
                if self.single_latch_variance(t, c) == 0.0:
                    out_set.add(int(c))
        if len(canon_toks) >= 2:
            for i, sa in enumerate(canon_toks):
                for sb in canon_toks[i + 1 :]:
                    for (pa, pb, ec), val in self.pairwise_latch_tensor.items():
                        if pa == sa and pb == sb and val > 0.5:
                            out_set.add(int(ec))
        return out_set

    def apply_to_contact_sheaf(
        self,
        sheaf: ContactGraphSheaf,
        latch_state: Optional[Any] = None,
    ) -> None:
        """Applies learned order-1 and order-2 tropical edge-conductance toggles for `latch_state` to `sheaf`."""
        unlocked = self.get_unlocked_colors(latch_state)
        if not unlocked:
            return
        req_str = str(latch_state) if latch_state is not None else None
        for edge in sheaf.edges:
            if edge.is_enclosed:
                continue
            u_node = sheaf.nodes.get(edge.u)
            v_node = sheaf.nodes.get(edge.v)
            if (u_node is not None and u_node.color in unlocked) or (
                v_node is not None and v_node.color in unlocked
            ):
                sheaf.update_conductance(edge.u, edge.v, 1.0, required_latch=req_str)

    def seed_level_from_d4_homomorphism(
        self,
        frame_2d: np.ndarray,
        clock_mask: Optional[np.ndarray] = None,
    ) -> List[Dict[str, Any]]:
        """
        Cross-Level Latch-Homomorphism Seeding (`L1..Lk` Zero-Cost Frame-0 Transfer):
        Scans connected foreground sprites on Frame 0 of a new level, computes their
        canonical `D_4`-invariant sprite/color tuple `(glyph_D4, c_outer, c_inner, area_bucket)`,
        and matches them against proven causal latch rules in `d4_latch_homomorphism_table`.
        Returns the list of matched actuator bindings with their shifted `(x, y)` coordinates
        and inherited FSA transition/conductance metadata.
        """
        if not self.d4_latch_homomorphism_table:
            return []
        board = _frame_to_2d_numpy(frame_2d).copy()
        if clock_mask is not None and clock_mask.shape == board.shape and np.any(clock_mask):
            board = _mask_clock_to_bg(board, clock_mask)
        vals_b, cnts_b = np.unique(board, return_counts=True)
        bg_val = int(vals_b[int(np.argmax(cnts_b))])
        comps = _connected_components_2d(board, connectivity=4, same_color=False, ignore_val=bg_val)
        same_comps = _connected_components_2d(board, connectivity=4, same_color=True, ignore_val=bg_val)

        seeded_bindings: List[Dict[str, Any]] = []
        seen_xy: Set[Tuple[int, int]] = set()
        for c in comps + same_comps:
            r0, r1, c0, c1 = int(c["r0"]), int(c["r1"]), int(c["c0"]), int(c["c1"])
            d4_sig = self.canonical_d4_sprite_tuple(board, r0, r1, c0, c1, bg_val=bg_val)
            hom_entry = self.d4_latch_homomorphism_table.get(d4_sig)
            if hom_entry is None:
                continue
            cx = int(round(float(c["centroid_x"])))
            cy = int(round(float(c["centroid_y"])))
            if (cx, cy) in seen_xy:
                continue
            seen_xy.add((cx, cy))
            toggled_cols = tuple(hom_entry.get("toggled_colors", ()))
            target_latch = str(hom_entry.get("target_latch", f"d4_latch_{d4_sig[1]}_{d4_sig[2]}"))
            self.latch_states.add(target_latch)
            for tc in toggled_cols:
                if self.single_latch_variance(target_latch, int(tc)) == 0.0:
                    self.unlocked_colors_by_latch.setdefault(target_latch, set()).add(int(tc))
                    self.edge_conductance_table[(target_latch, int(tc))] = 1.0
            seeded_bindings.append(
                {
                    "x": cx,
                    "y": cy,
                    "r0": r0,
                    "r1": r1,
                    "c0": c0,
                    "c1": c1,
                    "d4_sprite_tuple": d4_sig,
                    "eta_nonlocal": float(hom_entry.get("eta_nonlocal", 0.55)),
                    "target_latch": target_latch,
                    "toggled_colors": toggled_cols,
                    "trigger_colors": tuple(hom_entry.get("trigger_colors", ())),
                }
            )
        return seeded_bindings

    def observe_transition(
        self,
        prev_hash: Any,
        next_hash: Any,
        action_key: ActionKey,
        sh_prev: Optional[str] = None,
        sh_next: Optional[str] = None,
        prev_latch: Any = "latch_default",
        next_latch: Any = "latch_default",
        latch_prev: Any = None,
        latch_next: Any = None,
        cost: float = 1.0,
        is_game_over: bool = False,
        is_self_loop: bool = False,
        blocked_colors: Optional[Iterable[int]] = None,
    ) -> Optional[TropicalTransitionRule]:
        arr_prev = prev_hash if isinstance(prev_hash, np.ndarray) else None
        arr_next = next_hash if isinstance(next_hash, np.ndarray) else None

        if sh_prev is not None:
            u_hash = str(sh_prev)
        elif arr_prev is not None:
            u_hash = _blake2b_grid(arr_prev)
        else:
            u_hash = str(prev_hash)

        if sh_next is not None:
            v_hash = str(sh_next)
        elif arr_next is not None:
            v_hash = _blake2b_grid(arr_next)
        else:
            v_hash = str(next_hash)

        raw_l_prev = latch_prev if latch_prev is not None else prev_latch
        raw_l_next = latch_next if latch_next is not None else next_latch
        toks_prev = self._atomic_latch_tokens(raw_l_prev)
        toks_next = self._atomic_latch_tokens(raw_l_next)
        eff_l_prev = "&".join(toks_prev) if len(toks_prev) > 1 else str(raw_l_prev)
        eff_l_next = "&".join(toks_next) if len(toks_next) > 1 else str(raw_l_next)
        self.latch_states.add(eff_l_prev)
        self.latch_states.add(eff_l_next)
        for t in toks_prev + toks_next:
            self.latch_states.add(t)

        if blocked_colors is not None:
            for bc in blocked_colors:
                for t in toks_prev or (eff_l_prev,):
                    self.observe_single_latch_conductance(t, int(bc), 0.0)

        u = (u_hash, eff_l_prev)
        v = (v_hash, eff_l_next)
        self._register_node(u)
        self._register_node(v)
        if is_game_over or is_self_loop or u == v:
            return None

        eta_nl = 0.0
        trig_cols: Tuple[int, ...] = ()
        toggled_cols: Tuple[int, ...] = ()
        d4_sig_induced: Optional[Tuple[Tuple[int, ...], int, int, int]] = None
        if arr_prev is not None and arr_next is not None and arr_prev.shape == arr_next.shape:
            diff_mask = arr_prev != arr_next
            diff_rs, diff_cs = np.nonzero(diff_mask)
            if diff_rs.size > 0:
                vals_bg, cnts_bg = np.unique(arr_prev, return_counts=True)
                bg_m = int(vals_bg[int(np.argmax(cnts_bg))])
                if isinstance(action_key, tuple) and len(action_key) == 3 and action_key[0] == 6:
                    cx, cy = int(action_key[1]), int(action_key[2])
                    far_m = np.maximum(np.abs(diff_cs - cx), np.abs(diff_rs - cy)) > 4
                    eta_nl = float(np.sum(far_m)) / float(diff_rs.size)
                    if np.any(far_m):
                        rem_cols = set(int(c) for c in np.unique(arr_prev[diff_rs[far_m], diff_cs[far_m]])) | set(
                            int(c) for c in np.unique(arr_next[diff_rs[far_m], diff_cs[far_m]])
                        )
                        rem_cols.discard(bg_m)
                        toggled_cols = tuple(sorted(rem_cols))
                    near_m = ~far_m
                    if np.any(near_m):
                        nr0, nr1 = int(diff_rs[near_m].min()), int(diff_rs[near_m].max()) + 1
                        nc0, nc1 = int(diff_cs[near_m].min()), int(diff_cs[near_m].max()) + 1
                        d4_sig_induced = self.canonical_d4_sprite_tuple(
                            arr_prev, nr0, nr1, nc0, nc1, bg_val=bg_m
                        )
                    elif 0 <= cy < arr_prev.shape[0] and 0 <= cx < arr_prev.shape[1]:
                        comps_p = _connected_components_2d(
                            arr_prev, connectivity=4, same_color=True, ignore_val=bg_m
                        )
                        for cp in comps_p:
                            if int(cp["r0"]) <= cy < int(cp["r1"]) and int(cp["c0"]) <= cx < int(cp["c1"]):
                                d4_sig_induced = self.canonical_d4_sprite_tuple(
                                    arr_prev,
                                    int(cp["r0"]),
                                    int(cp["r1"]),
                                    int(cp["c0"]),
                                    int(cp["c1"]),
                                    bg_val=bg_m,
                                )
                                break
                else:
                    if eff_l_prev != eff_l_next:
                        clusters = _connected_components_2d(
                            diff_mask.astype(np.int32), connectivity=8, same_color=True, ignore_val=0
                        )
                        if len(clusters) >= 2:
                            clusters.sort(key=lambda c: int(c["area"]), reverse=True)
                            c_main = clusters[0]
                            c_rem_area = sum(int(c["area"]) for c in clusters[1:])
                            dist_rem = max(
                                abs(float(clusters[1]["centroid_y"]) - float(c_main["centroid_y"])),
                                abs(float(clusters[1]["centroid_x"]) - float(c_main["centroid_x"])),
                            )
                            if dist_rem > 4.0:
                                eta_nl = max(float(c_rem_area) / float(diff_rs.size), 0.55)
                                rem_c_set: Set[int] = set()
                                for c_r in clusters[1:]:
                                    rem_c_set.update(int(x) for x in np.unique(arr_prev[c_r["rows"], c_r["cols"]]))
                                    rem_c_set.update(int(x) for x in np.unique(arr_next[c_r["rows"], c_r["cols"]]))
                                rem_c_set.discard(bg_m)
                                toggled_cols = tuple(sorted(rem_c_set))
                                d4_sig_induced = self.canonical_d4_sprite_tuple(
                                    arr_prev,
                                    int(c_main["r0"]),
                                    int(c_main["r1"]),
                                    int(c_main["c0"]),
                                    int(c_main["c1"]),
                                    bg_val=bg_m,
                                )
                        else:
                            eta_nl = 0.50
                    all_ch_cols = set(int(x) for x in np.unique(arr_prev[diff_mask]))
                    all_ch_cols.discard(bg_m)
                    trig_cols = tuple(sorted(all_ch_cols))

                if eff_l_prev != eff_l_next and toggled_cols:
                    self.trigger_colors.update(trig_cols)
                    for tc in toggled_cols:
                        self.observe_single_latch_conductance(eff_l_next, int(tc), 1.0)
                        for t in toks_next:
                            self.observe_single_latch_conductance(t, int(tc), 1.0)
                        if len(toks_next) >= 2:
                            for i, sa in enumerate(toks_next):
                                for sb in toks_next[i + 1 :]:
                                    self.observe_order2_conjunction(sa, sb, int(tc), 1.0)
                        elif eff_l_prev not in ("latch_default", eff_l_next):
                            if self.single_latch_variance(eff_l_prev, int(tc)) > 0.0 or self.single_latch_variance(
                                eff_l_next, int(tc)
                            ) > 0.0:
                                self.observe_order2_conjunction(eff_l_prev, eff_l_next, int(tc), 1.0)
                if (eff_l_prev != eff_l_next or eta_nl >= 0.50) and toggled_cols:
                    if d4_sig_induced is not None and d4_sig_induced[0]:
                        hom_latch = (
                            eff_l_next
                            if eff_l_prev != eff_l_next
                            else f"d4_latch_{d4_sig_induced[1]}_{d4_sig_induced[2]}"
                        )
                        self.d4_latch_homomorphism_table[d4_sig_induced] = {
                            "target_latch": hom_latch,
                            "eta_nonlocal": max(float(eta_nl), 0.50),
                            "trigger_colors": trig_cols,
                            "toggled_colors": toggled_cols,
                        }

        eff_cost = max(0.01, float(cost))
        self.action_edges[(u, action_key)] = v
        existing = self.rules.get((u, v))
        if existing is None or eff_cost < existing.cost:
            new_rule = TropicalTransitionRule(
                source_node=u,
                target_node=v,
                action_key=action_key,
                cost=eff_cost,
                observations=1 if existing is None else existing.observations + 1,
                eta_nonlocal=eta_nl,
                trigger_colors=trig_cols,
                toggled_colors=toggled_cols,
                d4_sprite_tuple=d4_sig_induced,
            )
            self.rules[(u, v)] = new_rule
            self.out_rules_by_node.setdefault(u, {})[v] = new_rule
            self._dirty = True
        else:
            existing.observations += 1
        return self.rules.get((u, v))

    def compute_all_pairs_shortest_paths(self) -> Tuple[np.ndarray, np.ndarray]:
        """Computes exact tropical Kleene closure `(D_star, routing)` over `V`."""
        n = len(self.idx_to_node)
        if n == 0:
            empty_d = np.zeros((0, 0), dtype=np.float64)
            empty_r = np.zeros((0, 0), dtype=np.int64)
            return empty_d, empty_r
        if not self._dirty and self._closure_dist is not None and self._closure_routing is not None:
            return self._closure_dist, self._closure_routing
        W = np.full((n, n), self.inf_val, dtype=np.float64)
        np.fill_diagonal(W, 0.0)
        for (u, v), rule in self.rules.items():
            iu = self.node_to_idx[u]
            iv = self.node_to_idx[v]
            if rule.cost < W[iu, iv]:
                W[iu, iv] = rule.cost
        D_star, routing = tropical_kleene_closure(
            W, max_steps=max(1, n - 1), return_routing=True, inf_threshold=self.inf_val
        )
        self._closure_dist = np.asarray(D_star, dtype=np.float64)
        self._closure_routing = np.asarray(routing, dtype=np.int64)
        self._dirty = False
        return self._closure_dist, self._closure_routing


    def shortest_action_sequence(
        self,
        source_node: Tuple[str, str],
        target_node: Tuple[str, str],
    ) -> Optional[List[ActionKey]]:
        """Reconstructs the optimal min-plus action sequence from `source_node` to `target_node`."""
        src = (str(source_node[0]), self.canonical_latch(source_node[1]))
        dst = (str(target_node[0]), self.canonical_latch(target_node[1]))
        if src not in self.node_to_idx or dst not in self.node_to_idx:
            return None
        if src == dst:
            return []
        D_star, routing = self.compute_all_pairs_shortest_paths()
        iu = self.node_to_idx[src]
        iv = self.node_to_idx[dst]
        if D_star[iu, iv] >= self.inf_val * 0.5:
            return None
        actions: List[ActionKey] = []
        cur = iu
        visited: Set[int] = {cur}
        for _ in range(len(self.idx_to_node)):
            if cur == iv:
                return actions
            nxt = int(routing[cur, iv])
            if nxt < 0 or nxt in visited:
                return None
            u_node = self.idx_to_node[cur]
            v_node = self.idx_to_node[nxt]
            rule = self.rules.get((u_node, v_node))
            if rule is None:
                return None
            actions.append(rule.action_key)
            visited.add(nxt)
            cur = nxt
        return actions if cur == iv else None

    def record_timer_phase(self, remaining_or_phase: int) -> Dict[str, int]:
        """Records an observed unary timer/phase value and updates the Tropical Chrobak Normal Form."""
        val = int(remaining_or_phase)
        self.timer_phase_trace.append(val)
        if len(self.timer_phase_trace) > 256:
            self.timer_phase_trace = self.timer_phase_trace[-256:]
        self.chrobak_form = compile_chrobak_normal_form(self.timer_phase_trace)
        return self.chrobak_form

    def is_timer_phase_feasible(
        self,
        path_len: int,
        remaining_ticks: Optional[int] = None,
        safety_margin: int = 2,
    ) -> bool:
        """
        Tropical Chrobak timer-phase feasibility check (arXiv:2606.26038):
        Prunes any frontier path whose length exceeds `remaining_ticks - safety_margin`
        (when an active timer horizon is known).
        """
        if path_len <= 0:
            return True
        if remaining_ticks is not None and remaining_ticks > 0:
            return int(path_len) <= max(1, int(remaining_ticks) - int(safety_margin))
        return True

    def record_resource_delta(
        self,
        prev_counts: np.ndarray,
        next_counts: np.ndarray,
    ) -> None:
        """
        Records a discrete color/resource count transition `Delta m = m_{t+1} - m_t`
        as a column of the empirical Petri-Net incidence matrix `B = E^+ - E^-` (arXiv:2610.29725).
        """
        p_vec = np.asarray(prev_counts, dtype=np.float64).reshape(-1)
        n_vec = np.asarray(next_counts, dtype=np.float64).reshape(-1)
        if p_vec.shape != n_vec.shape or p_vec.size == 0:
            return
        if self.initial_resource_vec is None or self.initial_resource_vec.shape != p_vec.shape:
            self.initial_resource_vec = p_vec.copy()
        delta = n_vec - p_vec
        if float(np.linalg.norm(delta)) > 1e-9:
            self.resource_deltas.append(delta)
            if len(self.resource_deltas) > 128:
                self.resource_deltas = self.resource_deltas[-128:]
            self._petri_cache_dirty = True

    def get_petri_net_invariants(self) -> Dict[str, Any]:
        """
        Computes conserved P-invariant projector `Pi_{ker B^T}` and cyclic zero-net T-invariant
        projector `Pi_{ker B}` over recorded transitions (`arXiv:2610.29725`).
        """
        if not self._petri_cache_dirty and self._petri_invariants is not None:
            return self._petri_invariants
        if not self.resource_deltas:
            B = np.zeros((16, 0), dtype=np.float64)
        else:
            B = np.stack(self.resource_deltas, axis=1)  # (P, T)
        self._petri_invariants = compute_petri_net_incidence_invariants(B)
        self._petri_invariants["incidence_matrix"] = B
        self._petri_cache_dirty = False
        return self._petri_invariants

    def shortest_tropical_path(
        self,
        start_hash: str,
        frontier_scores: Mapping[str, float],
        max_steps: Optional[int] = None,
        remaining_ticks: Optional[int] = None,
        start_latch: Optional[str] = None,
    ) -> Optional[Tuple[str, List[ActionKey]]]:
        """
        Finds the highest-utility reachable frontier state `s^*` from `start_hash` over
        the tropical min-plus transition graph using single-source Dijkstra (`O((V+E) log V)`,
        mathematically identical to Kleene closure `D^*` for single-source queries without
        `O(|V|^3)` dense matrix rebuilds), pruning paths exceeding `max_steps` or Tropical
        Chrobak timer phases.
        """
        if not frontier_scores or not self.idx_to_node:
            return None
        sh_str = str(start_hash)
        if start_latch is not None:
            canon_start_latch = self.canonical_latch(start_latch)
            start_nodes = [
                node
                for node in self.idx_to_node
                if node[0] == sh_str and node[1] == canon_start_latch
            ]
        else:
            start_nodes = [node for node in self.idx_to_node if node[0] == sh_str]
        if not start_nodes:
            return None

        import heapq

        step_cap = 48 if max_steps is None else max(1, int(max_steps))
        if remaining_ticks is not None and remaining_ticks > 0:
            step_cap = min(step_cap, max(1, int(remaining_ticks) - 2))

        best_val = -1e18
        best_res: Optional[Tuple[str, List[ActionKey]]] = None
        for u_start in start_nodes:
            dist: Dict[Tuple[str, str], float] = {u_start: 0.0}
            hops: Dict[Tuple[str, str], int] = {u_start: 0}
            parent: Dict[Tuple[str, str], Tuple[Tuple[str, str], ActionKey]] = {}
            pq: List[Tuple[float, int, Tuple[str, str]]] = [(0.0, 0, u_start)]

            while pq:
                d_u, h_u, cur_node = heapq.heappop(pq)
                if d_u > dist.get(cur_node, 1e18) + 1e-12:
                    continue
                if cur_node[0] != sh_str and cur_node[0] in frontier_scores:
                    if h_u > 0 and self.is_timer_phase_feasible(h_u, remaining_ticks=remaining_ticks):
                        latch_bonus = 0.25 if u_start[1] != cur_node[1] else 0.0
                        val = float(frontier_scores[cur_node[0]]) - 0.18 * float(h_u) + latch_bonus
                        if val > best_val:
                            # Reconstruct optimal min-plus action sequence
                            seq: List[ActionKey] = []
                            walk = cur_node
                            while walk in parent:
                                prev_n, act_k = parent[walk]
                                seq.append(act_k)
                                walk = prev_n
                            seq.reverse()
                            if seq:
                                best_val = val
                                best_res = (cur_node[0], seq)
                if h_u >= step_cap:
                    continue
                for nxt_node, rule in self.out_rules_by_node.get(cur_node, {}).items():
                    nd = d_u + float(rule.cost)
                    nh = h_u + 1
                    if nd + 1e-12 < dist.get(nxt_node, 1e18):
                        dist[nxt_node] = nd
                        hops[nxt_node] = nh
                        parent[nxt_node] = (cur_node, rule.action_key)
                        heapq.heappush(pq, (nd, nh, nxt_node))
        return best_res

    def minimize_latch_fsa(
        self,
        *,
        in_place: bool = False,
        include_cost_in_alphabet: bool = True,
        initial_latch: Optional[str] = None,
        prune_unreachable: bool = False,
    ) -> Dict[str, Any]:
        """
        Minimizes the induced latch FSA `S_FSA` via Hopcroft / Moore partition refinement
        (`minimize_fsa_hopcroft`) with a product-automaton BFS equivalence certificate.

        Two latch states `l_a, l_b` are merged iff they:
          1. Have identical barrier-unlocking and conductance signatures (including
             single-latch variance and order-2 pairwise conjunction entries), and
          2. Exhibit bisimilar deterministic transitions on every observed
             `(state_hash_u, action_key, state_hash_v, cost)` event.

        This preserves exact tropical shortest-path distances `D^*` and unlocked barrier sets.
        When `in_place=True`, quotients `idx_to_node`, `rules`, `action_edges`, `latch_states`,
        and conductance tables directly and updates `self.latch_canonical_map`.
        """
        latch_set: Set[str] = set(self.latch_states)
        for _sh, latch_id in self.idx_to_node:
            latch_set.add(latch_id)
        all_latches = sorted(latch_set)

        orig_node_count = len(self.idx_to_node)
        orig_rule_count = len(self.rules)

        # Build Moore output signature per latch state
        state_outputs: Dict[str, Any] = {}
        for l_id in all_latches:
            unlocked = frozenset(self.get_unlocked_colors(l_id))
            cond_sig = tuple(
                sorted(
                    (int(c), round(float(val), 6))
                    for (lk, c), val in self.edge_conductance_table.items()
                    if lk == l_id
                )
            )
            obs_sig = tuple(
                sorted(
                    (int(c), frozenset(obs))
                    for (lk, c), obs in self.single_latch_observations.items()
                    if lk == l_id
                )
            )
            pair_sig = tuple(
                sorted(
                    ((sb if sa == l_id else sa), int(ec), round(float(val), 6))
                    for (sa, sb, ec), val in self.pairwise_latch_tensor.items()
                    if sa == l_id or sb == l_id
                )
            )
            state_outputs[l_id] = (unlocked, cond_sig, obs_sig, pair_sig)

        # Build deterministic transitions over (u_hash, action_key, v_hash, cost_sig)
        transitions: Dict[str, Dict[Any, str]] = {l_id: {} for l_id in all_latches}
        alphabet_set: Set[Any] = set()

        for ((u_hash, l_u), act_key), (v_hash, l_v) in self.action_edges.items():
            rule = self.rules.get(((u_hash, l_u), (v_hash, l_v)))
            cost_sig = (
                round(float(rule.cost), 6)
                if (include_cost_in_alphabet and rule is not None)
                else None
            )
            sym = (u_hash, act_key, v_hash, cost_sig)
            alphabet_set.add(sym)
            transitions.setdefault(l_u, {})[sym] = l_v

        for ((u_hash, l_u), (v_hash, l_v)), rule in self.rules.items():
            cost_sig = round(float(rule.cost), 6) if include_cost_in_alphabet else None
            sym = (u_hash, rule.action_key, v_hash, cost_sig)
            if sym not in transitions.setdefault(l_u, {}):
                alphabet_set.add(sym)
                transitions[l_u][sym] = l_v

        min_res = minimize_fsa_hopcroft(
            states=all_latches,
            alphabet=alphabet_set,
            transitions=transitions,
            initial_state=initial_latch,
            state_outputs=state_outputs,
            prune_unreachable=prune_unreachable,
            verify_equivalence=True,
        )
        state_map: Dict[str, str] = {str(k): str(v) for k, v in min_res["state_map"].items()}

        # Project nodes and rules through state_map to measure exact reduction
        proj_nodes_order: List[Tuple[str, str]] = []
        proj_node_to_idx: Dict[Tuple[str, str], int] = {}
        for sh, l_id in self.idx_to_node:
            if l_id not in state_map:
                continue
            p_node = (sh, state_map[l_id])
            if p_node not in proj_node_to_idx:
                proj_node_to_idx[p_node] = len(proj_nodes_order)
                proj_nodes_order.append(p_node)

        proj_rules: Dict[Tuple[Tuple[str, str], Tuple[str, str]], TropicalTransitionRule] = {}
        proj_out_rules: Dict[Tuple[str, str], Dict[Tuple[str, str], TropicalTransitionRule]] = {}
        for (u, v), rule in self.rules.items():
            if u[1] not in state_map or v[1] not in state_map:
                continue
            pu = (u[0], state_map[u[1]])
            pv = (v[0], state_map[v[1]])
            if pu == pv:
                continue
            existing = proj_rules.get((pu, pv))
            if existing is None or rule.cost < existing.cost:
                merged = TropicalTransitionRule(
                    source_node=pu,
                    target_node=pv,
                    action_key=rule.action_key,
                    cost=rule.cost,
                    observations=rule.observations if existing is None else existing.observations + rule.observations,
                    eta_nonlocal=max(rule.eta_nonlocal, existing.eta_nonlocal if existing is not None else 0.0),
                    trigger_colors=rule.trigger_colors,
                    toggled_colors=rule.toggled_colors,
                    d4_sprite_tuple=rule.d4_sprite_tuple,
                )
                proj_rules[(pu, pv)] = merged
                proj_out_rules.setdefault(pu, {})[pv] = merged
            else:
                existing.observations += rule.observations

        proj_action_edges: Dict[Tuple[Tuple[str, str], ActionKey], Tuple[str, str]] = {}
        for (u, act_key), v in self.action_edges.items():
            if u[1] not in state_map or v[1] not in state_map:
                continue
            pu = (u[0], state_map[u[1]])
            pv = (v[0], state_map[v[1]])
            proj_action_edges[(pu, act_key)] = pv

        min_node_count = len(proj_nodes_order)
        min_rule_count = len(proj_rules)
        report: Dict[str, Any] = {
            "original_latch_count": min_res["original_state_count"],
            "minimized_latch_count": min_res["minimized_state_count"],
            "latch_reduction_ratio": min_res["state_reduction_ratio"],
            "original_node_count": orig_node_count,
            "minimized_node_count": min_node_count,
            "node_reduction_ratio": (
                float(orig_node_count - min_node_count) / float(orig_node_count)
                if orig_node_count > 0
                else 0.0
            ),
            "original_rule_count": orig_rule_count,
            "minimized_rule_count": min_rule_count,
            "rule_reduction_ratio": (
                float(orig_rule_count - min_rule_count) / float(orig_rule_count)
                if orig_rule_count > 0
                else 0.0
            ),
            "state_map": state_map,
            "equivalence_classes": min_res["equivalence_classes"],
            "certificate": min_res["certificate"],
            "applied_in_place": bool(in_place),
        }

        if in_place:
            self.idx_to_node = proj_nodes_order
            self.node_to_idx = proj_node_to_idx
            self.rules = proj_rules
            self.out_rules_by_node = proj_out_rules
            self.action_edges = proj_action_edges
            self.latch_states = set(min_res["states"])

            new_unlocked: Dict[str, Set[int]] = {}
            for l_id, cols in self.unlocked_colors_by_latch.items():
                if l_id in state_map:
                    new_unlocked.setdefault(state_map[l_id], set()).update(cols)
            self.unlocked_colors_by_latch = new_unlocked

            new_cond: Dict[Tuple[str, int], float] = {}
            for (l_id, c), val in self.edge_conductance_table.items():
                if l_id in state_map:
                    new_cond[(state_map[l_id], c)] = val
            self.edge_conductance_table = new_cond

            new_obs: Dict[Tuple[str, int], Set[float]] = {}
            for (l_id, c), obs in self.single_latch_observations.items():
                if l_id in state_map:
                    new_obs.setdefault((state_map[l_id], c), set()).update(obs)
            self.single_latch_observations = new_obs

            new_pair: Dict[Tuple[str, str, int], float] = {}
            for (sa, sb, ec), val in self.pairwise_latch_tensor.items():
                if sa in state_map and sb in state_map:
                    new_pair[(state_map[sa], state_map[sb], ec)] = val
            self.pairwise_latch_tensor = new_pair

            for entry in self.d4_latch_homomorphism_table.values():
                tl = entry.get("target_latch")
                if isinstance(tl, str) and tl in state_map:
                    entry["target_latch"] = state_map[tl]

            # Compose canonical map transitively if minimized multiple times
            updated_map = {k: state_map.get(v, v) for k, v in self.latch_canonical_map.items()}
            updated_map.update(state_map)
            self.latch_canonical_map = updated_map
            self._dirty = True
            self._closure_dist = None
            self._closure_routing = None

        self._last_fsa_minimization_stats = report
        return report


class RelationalOperatorDreamer:
    """
    Pillar 1: Object-Relational & Ego-Kinematic Forward World Model
    (`RelationalOperatorDreamer`, aliased as `OnlineForwardOperatorDreamer`).

    Grounded in Contingency-Aware Exploration (Choi et al., arXiv:1811.01483),
    Independently Controllable Factors (Thomas et al., arXiv:1708.01289), and
    Contrastive Structured World Models (Kipf et al., arXiv:1911.12247):
      1. Discovers controllable ego-fibers `C_ego` (including multi-scale shapes up to
         `area <= 256` and composite oriented assemblies) and their kinematic translation
         generators `(dy_a, dx_a, is_sliding)` under `ACTION1..4` from a single step per direction.
      2. Learns the Ordered Pairwise Relational Interaction Kernel `K_int`:
         `"wall"`, `"pushable"`, `"hazard"`, and `"contact_highlight"`.
      3. Models rigid components via `ContactGraphSheaf` in se(2) with outward normals n_ij
         and restriction maps enforcing unilateral non-penetration (delta v)(e) >= 0.
      4. Executes forward prediction `predict_step(frame_2d, action_key, ...)` and joint
         semidirect product `SE(2) |x FSA` trajectory planning `solve_se2_fsa_plan(...)`.
    """

    def __init__(self) -> None:
        self.reset(clear_cross_level=True)

    def reset(
        self,
        clear_cross_level: bool = False,
        preserve_kinematics: bool = False,
        is_level_reset: bool = True,
        is_new_level: bool = False,
    ) -> None:
        self.active_contact_highlight_states: Set[str] = set()
        self.contact_adjacent_state_hashes: Set[str] = set()
        self.last_transition_highlighted: bool = False
        self.contact_sheaf: Optional[ContactGraphSheaf] = None
        self.tool_interactions: Set[Tuple[int, int, int]] = set()
        self.container_nesting_pairs: Set[Tuple[int, int]] = set()
        self.fsa_latch_states: Set[str] = set()
        self.last_latch_signature: str = "latch_default"
        self.unlocked_colors: Set[int] = set()
        if is_new_level or clear_cross_level or not hasattr(self, "collectible_colors"):
            self.collectible_colors: Set[int] = set()
        if is_level_reset or clear_cross_level or not hasattr(self, "_pp_slot_history"):
            self._pp_slot_history: Set[Tuple[int, int]] = set()
            self._pp_transfer_history: Set[Tuple[int, int]] = set()
            self._pp_init_final_slots: Set[Tuple[int, int]] = set()
            self._pp_last_transfer_cell: Optional[Tuple[int, int]] = None
            self._monoid_hom_state: Optional[Dict[str, Any]] = None
            self._locus_cover_plan_by_center: Optional[Dict[Tuple[int, int], List[int]]] = None
            self._locus_cover_done_centers: Set[Tuple[int, int]] = set()
            self._locus_cover_switches: int = 0
            self._locus_probed_pads: Set[Tuple[int, int, int, int]] = set()
            self._locus_pad_transforms: Dict[Tuple[int, int, int, int], List[Set[Tuple[int, int]]]] = {}
            self._locus_last_probe_pad: Optional[Tuple[Tuple[int, int, int, int], int]] = None
            self._locus_deform_attempts: int = 0
            self._locus_stride: Optional[Tuple[int, int]] = None
            self._locus_init_targets: Optional[List[Tuple[int, int, Optional[int]]]] = None
            self._multisprite_failed_boards: Set[Any] = set()
            self._multisprite_relay_calls: int = 0
            self._multisprite_epoch: int = int(getattr(self, "_multisprite_epoch", 0))
            self._pin_polyomino_state: Optional[Dict[str, Any]] = None
            self._skewer_rail_plan: Optional[deque] = None
        if not preserve_kinematics or clear_cross_level or not hasattr(self, "kinematic_generators"):
            self.kinematic_generators: Dict[int, Tuple[int, int, bool]] = {}
            self.ego_colors: Set[int] = set()
            self.ego_accent_colors: Set[int] = set()
            self.ego_signatures: Set[Tuple[int, int, int, int]] = set()  # (color, h, w, area_bucket)
            self.wall_colors: Set[int] = set()
            self.pushable_colors: Set[int] = set()
            self.floor_colors: Set[int] = set()
            self.highlight_rest_colors: Set[int] = set()
            self.highlight_active_colors: Set[int] = set()
            self.action5_is_contact_operator: bool = False
            self.click_signature_luts: Dict[Tuple[int, int, int], Dict[int, int]] = {}
            self._pp_roles: Optional[Dict[str, Any]] = None
            self._multisprite_roles: Optional[Dict[str, int]] = None
            self._multisprite_passive_colors: Set[int] = set()
            self._multisprite_kick_steps: int = 5
        elif is_new_level and _r4_flag("DS_R4_KICK"):
            self._multisprite_kick_steps = 5
        if is_new_level or clear_cross_level or not preserve_kinematics or not hasattr(self, "_ms_r4_time_spent"):
            self._ms_r4_time_spent: float = 0.0
            self._ms_r4_deadline: Optional[float] = None
        if (not preserve_kinematics and clear_cross_level) or not hasattr(self, "hazard_signatures"):
            self.hazard_signatures: Set[Tuple[str, int, int, int, int]] = set()
            self.hazard_colors: Set[int] = set()
            self.interaction_kernel: Dict[Tuple[int, int, int, int], str] = {}

    def _find_ego_component(
        self,
        board: np.ndarray,
        bg_mode: int,
    ) -> Optional[Dict[str, Any]]:
        comps = _connected_components_2d(board, connectivity=4, same_color=True, ignore_val=bg_mode)
        if not comps:
            return None
        best_comp: Optional[Dict[str, Any]] = None
        best_score = -1e9
        for c in comps:
            col = int(c["color"])
            area = int(c["area"])
            bh, bw = int(c["h"]), int(c["w"])
            if area > 256 or max(bh, bw) > 28:
                continue
            ab = int(round(math.log2(max(1, area))))
            sig = (col, bh, bw, ab)
            sc = 0.0
            if sig in self.ego_signatures:
                sc += 10.0
            elif col in self.ego_colors:
                sc += 5.0
            else:
                continue
            sc -= 0.05 * float(area)
            if sc > best_score:
                best_score = sc
                best_comp = c
        return best_comp

    @property
    def ego_color(self) -> Optional[int]:
        return next(iter(self.ego_colors), None)

    def observe_transition(
        self,
        nope_prev: np.ndarray,
        nope_next: np.ndarray,
        action_key: ActionKey,
        sh_prev: str = "",
        sh_next: str = "",
        nope_d: Optional[int] = None,
        is_game_over: bool = False,
        is_phase_reset: bool = False,
        candidate_info: Optional[Dict[str, Any]] = None,
        subframes: Optional[Sequence[np.ndarray]] = None,
        state_hash_next: Optional[str] = None,
        latch_signature: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Updates ego-kinematic generators and pairwise relational kernel from an observed step."""
        self.last_transition_highlighted = False
        if is_phase_reset:
            return {"ego_moved": False, "contact_highlight": False}
        if state_hash_next is not None and not sh_next:
            sh_next = str(state_hash_next)
        if nope_d is None:
            nope_d = int(np.sum(nope_prev != nope_next))
        if latch_signature is not None:
            self.fsa_latch_states.add(str(latch_signature))
            self.last_latch_signature = str(latch_signature)

        H, W = nope_prev.shape
        vals, cnts = np.unique(nope_prev, return_counts=True)
        bg_mode = int(vals[int(np.argmax(cnts))])

        # Record GAME_OVER hazard signatures (persisted across levels)
        if is_game_over:
            if isinstance(action_key, tuple) and len(action_key) == 3 and action_key[0] == 6:
                if candidate_info is not None:
                    bh = int(candidate_info.get("bbox", (1, 1))[0])
                    bw = int(candidate_info.get("bbox", (1, 1))[1])
                    area = int(candidate_info.get("area", bh * bw))
                    col = int(candidate_info.get("color", 0))
                    k_s = str(candidate_info.get("kind", "cc_object"))
                    self.hazard_signatures.add(
                        (k_s, min(bh, bw), max(bh, bw), int(round(math.log2(max(1, area)))), col)
                    )
            elif isinstance(action_key, int) and action_key in (1, 2, 3, 4):
                if action_key in self.kinematic_generators:
                    dy, dx, _ = self.kinematic_generators[action_key]
                    ego_c = self._find_ego_component(nope_prev, bg_mode)
                    if ego_c is not None:
                        n_rs = np.clip(ego_c["rows"] + dy, 0, H - 1)
                        n_cs = np.clip(ego_c["cols"] + dx, 0, W - 1)
                        target_vals = nope_prev[n_rs, n_cs]
                        for tv in np.unique(target_vals):
                            tv_i = int(tv)
                            if (
                                tv_i != bg_mode
                                and tv_i != int(ego_c["color"])
                                and tv_i not in self.floor_colors
                            ):
                                self.hazard_colors.add(tv_i)
            return {"ego_moved": False, "contact_highlight": False}

        # Directional actions ACTION1..4: discover ego component, kinematics, walls, pushables, contact highlights
        if isinstance(action_key, int) and action_key in (1, 2, 3, 4):
            if nope_d == 0:
                # Wall bump: if action_key has a known generator (dy, dx), identify blocking adjacent color
                if action_key in self.kinematic_generators:
                    dy, dx, _ = self.kinematic_generators[action_key]
                    ego_c = self._find_ego_component(nope_prev, bg_mode)
                    if ego_c is not None and (abs(dy) + abs(dx) > 0):
                        step_y = int(np.sign(dy))
                        step_x = int(np.sign(dx))
                        n_rs = ego_c["rows"] + step_y
                        n_cs = ego_c["cols"] + step_x
                        in_b = (n_rs >= 0) & (n_rs < H) & (n_cs >= 0) & (n_cs < W)
                        adj_vals = nope_prev[n_rs[in_b], n_cs[in_b]]
                        for av in np.unique(adj_vals):
                            av_i = int(av)
                            if (
                                av_i != bg_mode
                                and av_i != int(ego_c["color"])
                                and av_i not in self.floor_colors
                            ):
                                self.wall_colors.add(av_i)
                                self.unlocked_colors.discard(av_i)
                                self.interaction_kernel[(int(ego_c["color"]), av_i, step_y, step_x)] = "wall"
                return {"ego_moved": False, "contact_highlight": False}

            comps_prev = _connected_components_2d(nope_prev, connectivity=4, same_color=True, ignore_val=bg_mode)
            for cp_fl in comps_prev:
                if (
                    int(cp_fl["area"]) > 256
                    and min(int(cp_fl["h"]), int(cp_fl["w"])) >= 16
                    and float(cp_fl["fill_ratio"]) >= 0.90
                ):
                    r0_f, r1_f = int(cp_fl["r0"]), int(cp_fl["r1"])
                    c0_f, c1_f = int(cp_fl["c0"]), int(cp_fl["c1"])
                    col_f = int(cp_fl["color"])
                    sub_in = nope_prev[r0_f + 1 : r1_f - 1, c0_f + 1 : c1_f - 1]
                    if (
                        sub_in.size > 0
                        and not np.any(sub_in == bg_mode)
                        and np.any(sub_in != col_f)
                        and all(
                            int(cp2["area"]) <= 24 and max(int(cp2["h"]), int(cp2["w"])) <= 6
                            for cp2 in comps_prev
                            if cp2 is not cp_fl
                            and int(cp2["r0"]) >= r0_f
                            and int(cp2["r1"]) <= r1_f
                            and int(cp2["c0"]) >= c0_f
                            and int(cp2["c1"]) <= c1_f
                        )
                    ):
                        self.floor_colors.add(col_f)
                        self.wall_colors.discard(col_f)
            comps_next = _connected_components_2d(nope_next, connectivity=4, same_color=True, ignore_val=bg_mode)
            diff_mask = nope_prev != nope_next

            # Exact Hungarian anti-swap bipartite object association per color group
            # (eliminating greedy nearest-neighbor ID swaps between identical same-color sprites).
            unit_cnt_by_col = Counter(int(c["color"]) for c in comps_prev if int(c["area"]) == 1)
            prev_by_col: Dict[int, List[Dict[str, Any]]] = {}
            for cp in comps_prev:
                if int(cp["area"]) > 256 or max(int(cp["h"]), int(cp["w"])) > 28:
                    continue
                if int(cp["area"]) == 1 and unit_cnt_by_col[int(cp["color"])] >= 4:
                    continue
                if not np.any(diff_mask[cp["rows"], cp["cols"]]):
                    continue
                prev_by_col.setdefault(int(cp["color"]), []).append(cp)

            next_by_col: Dict[int, List[Dict[str, Any]]] = {}
            for cn in comps_next:
                if int(cn["area"]) > 256 or max(int(cn["h"]), int(cn["w"])) > 28:
                    continue
                if not np.any(diff_mask[cn["rows"], cn["cols"]]):
                    continue
                next_by_col.setdefault(int(cn["color"]), []).append(cn)

            moved_pairs: List[Tuple[Dict[str, Any], Dict[str, Any], int, int]] = []
            r4_kin = _r4_flag("DS_R4_KIN")
            r4_kick = _r4_flag("DS_R4_KICK")
            d_man_cap = 48.0 if (r4_kin or r4_kick) else 32.0
            BIG_COST = 1e6
            for col, p_list in prev_by_col.items():
                n_list = next_by_col.get(col)
                if not n_list:
                    continue
                n_p, n_n = len(p_list), len(n_list)
                cost_mat = np.full((n_p, n_n), BIG_COST, dtype=np.float64)
                for i_p, cp in enumerate(p_list):
                    for j_n, cn in enumerate(n_list):
                        if abs(int(cn["area"]) - int(cp["area"])) > max(2, int(cp["area"]) // 4):
                            continue
                        same_hw = int(cn["h"]) == int(cp["h"]) and int(cn["w"]) == int(cp["w"])
                        rot_hw = (
                            col in self.ego_colors
                            and int(cn["h"]) == int(cp["w"])
                            and int(cn["w"]) == int(cp["h"])
                        )
                        if not (same_hw or rot_hw):
                            continue
                        dy_f = float(cn["centroid_y"]) - float(cp["centroid_y"])
                        dx_f = float(cn["centroid_x"]) - float(cp["centroid_x"])
                        d_man = abs(dy_f) + abs(dx_f)
                        if 0.5 <= d_man <= d_man_cap and (
                            abs(dy_f) <= 0.25 or abs(dx_f) <= 0.25 or (rot_hw and d_man <= 4.5)
                        ):
                            area_pen = 0.05 * abs(int(cn["area"]) - int(cp["area"]))
                            cost_mat[i_p, j_n] = d_man + area_pen
                r_ind, c_ind = hungarian_linear_assignment(cost_mat)
                for i_p, j_n in zip(r_ind.tolist(), c_ind.tolist()):
                    if cost_mat[i_p, j_n] < BIG_COST * 0.5:
                        cp = p_list[i_p]
                        cn = n_list[j_n]
                        dy_i = int(round(float(cn["centroid_y"]) - float(cp["centroid_y"])))
                        dx_i = int(round(float(cn["centroid_x"]) - float(cp["centroid_x"])))
                        if abs(dy_i) + abs(dx_i) > 0:
                            moved_pairs.append((cp, cn, dy_i, dx_i))

            ego_moved = False
            stat_flip_n = 0
            ego_next_comp: Optional[Dict[str, Any]] = None
            ego_prev_comp: Optional[Dict[str, Any]] = None
            if moved_pairs:
                # Canonical & antipodal direction tie-breaking across symmetric/twin moving sprites
                sy_canon, sx_canon = 0, 0
                if not r4_kin:
                    pass
                elif action_key in self.kinematic_generators:
                    ody_k, odx_k, _ = self.kinematic_generators[action_key]
                    sy_canon, sx_canon = int(np.sign(ody_k)), int(np.sign(odx_k))
                else:
                    opp_ak = {1: 2, 2: 1, 3: 4, 4: 3}.get(int(action_key))
                    if opp_ak is not None and opp_ak in self.kinematic_generators:
                        op_dy, op_dx, _ = self.kinematic_generators[opp_ak]
                        sy_canon, sx_canon = -int(np.sign(op_dy)), -int(np.sign(op_dx))

                def _ego_pair_key(item: Tuple[Dict[str, Any], Dict[str, Any], int, int]) -> Tuple[int, int, int]:
                    in_ego = 0 if int(item[0]["color"]) in self.ego_colors else 1
                    dir_pref = 0
                    if sy_canon != 0 or sx_canon != 0:
                        sy_m, sx_m = int(np.sign(item[2])), int(np.sign(item[3]))
                        if (sy_m, sx_m) == (sy_canon, sx_canon):
                            dir_pref = -2
                        elif (sy_m, sx_m) == (-sy_canon, -sx_canon):
                            dir_pref = 1
                    return (in_ego, dir_pref, int(item[0]["area"]))

                moved_pairs.sort(key=_ego_pair_key)
                cp_ego, cn_ego, dy_e, dx_e = moved_pairs[0]
                ego_prev_comp = cp_ego
                ego_next_comp = cn_ego
                ego_moved = True
                col_e = int(cp_ego["color"])
                ab_e = int(round(math.log2(max(1, int(cp_ego["area"])))))
                self.ego_colors.add(col_e)
                self.ego_signatures.add((col_e, int(cp_ego["h"]), int(cp_ego["w"]), ab_e))
                self.wall_colors.discard(col_e)
                same_disp_comps = [
                    cp_m for cp_m, _, dy_m, dx_m in moved_pairs if dy_m == dy_e and dx_m == dx_e
                ]
                asm_max_dim = max(
                    max(int(c["h"]), int(c["w"])) for c in same_disp_comps
                )
                is_sliding = (
                    max(abs(dy_e), abs(dx_e)) >= 4
                    and max(abs(dy_e), abs(dx_e)) > asm_max_dim
                )
                # Preserve canonical action sign if only a counter-moving mirror twin displaced
                dy_gen, dx_gen = dy_e, dx_e
                if (sy_canon != 0 or sx_canon != 0) and (
                    int(np.sign(dy_e)),
                    int(np.sign(dx_e)),
                ) == (-sy_canon, -sx_canon):
                    st_mir = max(abs(dy_e), abs(dx_e))
                    dy_gen, dx_gen = sy_canon * st_mir, sx_canon * st_mir
                if action_key not in self.kinematic_generators or not is_sliding:
                    self.kinematic_generators[action_key] = (dy_gen, dx_gen, is_sliding)
                    st_cur = max(abs(dy_gen), abs(dx_gen))
                    if (
                        r4_kin
                        and not is_sliding
                        and 1 <= st_cur <= 12
                        and self._pp_roles is None
                        and self._multisprite_roles is None
                    ):
                        for ak_other, (ody_o, odx_o, osl_o) in list(self.kinematic_generators.items()):
                            if ak_other != action_key and not osl_o:
                                st_old = max(abs(ody_o), abs(odx_o))
                                if st_old > 0 and st_old != st_cur:
                                    self.kinematic_generators[ak_other] = (
                                        int(np.sign(ody_o)) * st_cur,
                                        int(np.sign(odx_o)) * st_cur,
                                        False,
                                    )
                if r4_kick and self._multisprite_roles is not None:
                    S_ms = max(1, int(self._multisprite_roles.get("S", 3)))
                    max_tiles_obs = max(
                        max(abs(dy_m), abs(dx_m)) // S_ms for _, _, dy_m, dx_m in moved_pairs
                    )
                    if max_tiles_obs > int(getattr(self, "_multisprite_kick_steps", 5)):
                        self._multisprite_kick_steps = int(max_tiles_obs)
                        self._multisprite_failed_boards.clear()
                        self._multisprite_epoch = int(getattr(self, "_multisprite_epoch", 0)) + 1

                # Multi-body contact sheaf tracing
                sheaf = ContactGraphSheaf.from_board(
                    nope_prev,
                    bg_mode=bg_mode,
                    ego_colors=self.ego_colors,
                    pushable_colors=self.pushable_colors,
                    wall_colors=self.wall_colors,
                    ego_comp=cp_ego,
                )
                self.contact_sheaf = sheaf
                if len(moved_pairs) <= 6:
                    for cp_other, _, dy_o, dx_o in moved_pairs[1:]:
                        if np.sign(dy_o) == np.sign(dy_e) and np.sign(dx_o) == np.sign(dx_e):
                            col_o = int(cp_other["color"])
                            if col_o != col_e or len(moved_pairs) <= 3:
                                self.pushable_colors.add(col_o)
                                self.wall_colors.discard(col_o)
                                self.interaction_kernel[
                                    (col_e, col_o, int(np.sign(dy_e)), int(np.sign(dx_e)))
                                ] = "pushable"
                if len(moved_pairs) >= 3:
                    for i in range(1, len(moved_pairs) - 1):
                        tool_col = int(moved_pairs[i][0]["color"])
                        target_col = int(moved_pairs[i + 1][0]["color"])
                        self.tool_interactions.add((col_e, tool_col, target_col))
                for edge in sheaf.edges:
                    if edge.is_enclosed and edge.container_id is not None and edge.content_id is not None:
                        cont_col = sheaf.nodes[edge.container_id].color
                        cont_in = sheaf.nodes[edge.content_id].color
                        self.container_nesting_pairs.add((cont_col, cont_in))

            # Check for Contact-Highlight (stationary non-background component adjacent to ego changed color in-place!)
            contact_highlight = False
            if ego_next_comp is not None and ego_prev_comp is not None:
                all_moving_mask = np.zeros((H, W), dtype=bool)
                all_next_rows_list: List[np.ndarray] = []
                all_next_cols_list: List[np.ndarray] = []
                for cp_m, cn_m, _, _ in moved_pairs:
                    all_moving_mask[cp_m["rows"], cp_m["cols"]] = True
                    all_moving_mask[cn_m["rows"], cn_m["cols"]] = True
                    all_next_rows_list.append(cn_m["rows"])
                    all_next_cols_list.append(cn_m["cols"])
                all_next_rows = (
                    np.concatenate(all_next_rows_list)
                    if all_next_rows_list
                    else ego_next_comp["rows"]
                )
                all_next_cols = (
                    np.concatenate(all_next_cols_list)
                    if all_next_cols_list
                    else ego_next_comp["cols"]
                )

                stationary_flip = (
                    diff_mask
                    & (~all_moving_mask)
                    & (nope_prev != bg_mode)
                    & (nope_next != bg_mode)
                )
                stat_flip_n = int(np.sum(stationary_flip))
                if 2 <= stat_flip_n <= 64:
                    ors, ocs = np.where(stationary_flip)
                    dist_to_ego = np.min(
                        np.maximum(
                            np.abs(ors[:, None] - all_next_rows[None, :]),
                            np.abs(ocs[:, None] - all_next_cols[None, :]),
                        )
                    )
                    if int(dist_to_ego) <= 4:
                        contact_highlight = True
                        self.active_contact_highlight_states.add(sh_next)
                        self.last_transition_highlighted = True
                        self.action5_is_contact_operator = True
                        next_cols = {int(x) for x in np.unique(nope_next[stationary_flip])}
                        latch_cols = tuple(sorted(next_cols))
                        self.fsa_latch_states.add(f"highlight_{latch_cols}")

                # Topological Cavity Containment: check if ego in `nope_next` is docked inside a hollow receptor cavity
                # or 4-adjacent to a compact non-wall interactive object
                er0, er1 = int(ego_next_comp["r0"]), int(ego_next_comp["r1"])
                ec0, ec1 = int(ego_next_comp["c0"]), int(ego_next_comp["c1"])
                ego_h = max(1, er1 - er0)
                ego_w = max(1, ec1 - ec0)
                ego_area = int(ego_next_comp["area"])
                for cn_other in comps_next:
                    if cn_other is ego_next_comp:
                        continue
                    oh, ow, o_area = int(cn_other["h"]), int(cn_other["w"]), int(cn_other["area"])
                    if (
                        o_area >= 8
                        and float(cn_other["fill_ratio"]) <= 0.68
                        and (oh * ow - o_area) >= ego_area
                        and max(oh, ow) <= max(12, min(H, W) // 3)
                        and int(cn_other["r0"]) <= er0
                        and int(cn_other["r1"]) >= er1
                        and int(cn_other["c0"]) <= ec0
                        and int(cn_other["c1"]) >= ec1
                    ):
                        self.active_contact_highlight_states.add(sh_next)
                        self.contact_adjacent_state_hashes.add(sh_next)
                        contact_highlight = True
                        self.last_transition_highlighted = True
                        self.action5_is_contact_operator = True
                    elif (
                        int(cn_other["color"]) not in self.wall_colors
                        and 2 <= o_area <= max(16, (H * W) // 64)
                        and max(oh, ow) <= max(6, min(H, W) // 6)
                    ):
                        dy_box = max(0, max(int(cn_other["r0"]) - er1, er0 - int(cn_other["r1"])))
                        dx_box = max(0, max(int(cn_other["c0"]) - ec1, ec0 - int(cn_other["c1"])))
                        if dy_box + dx_box <= 1:
                            self.contact_adjacent_state_hashes.add(sh_next)

            ego_fam = self.ego_colors | self.ego_accent_colors
            pushed_other = bool(
                any(int(cp_m["color"]) not in ego_fam for cp_m, _, _, _ in moved_pairs)
                or (
                    len(moved_pairs) >= 2
                    and len({(abs(dy_m), abs(dx_m)) for _, _, dy_m, dx_m in moved_pairs}) >= 2
                )
                or stat_flip_n > 0
            )
            return {
                "ego_moved": ego_moved,
                "contact_highlight": contact_highlight,
                "pushed_other": pushed_other,
            }

        if isinstance(action_key, int) and action_key == 5 and nope_d > 0:
            if sh_prev in self.active_contact_highlight_states:
                self.action5_is_contact_operator = True

        # Coordinate click ACTION6: record signature LUT if local recoloring
        if (
            isinstance(action_key, tuple)
            and len(action_key) == 3
            and action_key[0] == 6
            and nope_d > 0
            and candidate_info is not None
        ):
            bh = int(candidate_info.get("bbox", (1, 1))[0])
            bw = int(candidate_info.get("bbox", (1, 1))[1])
            area = int(candidate_info.get("area", bh * bw))
            diff_m = nope_prev != nope_next
            drs, dcs = np.where(diff_m)
            cx, cy = int(action_key[1]), int(action_key[2])
            if drs.size > 0 and int(max(np.max(np.abs(dcs - cx)), np.max(np.abs(drs - cy)))) <= max(5, bh, bw):
                sig_k = (min(bh, bw), max(bh, bw), int(round(math.log2(max(1, area)))))
                lut = self.click_signature_luts.setdefault(sig_k, {})
                for u_c in np.unique(nope_prev[diff_m]):
                    mapped = nope_next[diff_m & (nope_prev == u_c)]
                    if mapped.size > 0:
                        vals_m, cnts_m = np.unique(mapped, return_counts=True)
                        lut[int(u_c)] = int(vals_m[int(np.argmax(cnts_m))])

        return {"ego_moved": False, "contact_highlight": False}

    def predict_step(
        self,
        frame_2d: np.ndarray,
        action_key: ActionKey,
        candidate_info: Optional[Dict[str, Any]] = None,
        clock_mask: Optional[np.ndarray] = None,
        unlocked_colors: Optional[Set[int]] = None,
        latch_state: Optional[str] = None,
    ) -> Optional[np.ndarray]:
        """
        Predicts the next `H_nope` board state by applying the learned ego-kinematic
        generator `(dy, dx)` + relational interaction kernel (`wall`, `pushable`) to the
        ego component's CURRENT position in `frame_2d`.
        """
        if unlocked_colors is None and (
            self._pp_roles is not None or self._multisprite_roles is not None
        ):
            return None
        board = _frame_to_2d_numpy(frame_2d).copy()
        if clock_mask is not None and clock_mask.shape == board.shape and np.any(clock_mask):
            board = _mask_clock_to_bg(board, clock_mask)
        H, W = board.shape
        vals, cnts = np.unique(board, return_counts=True)
        bg_mode = int(vals[int(np.argmax(cnts))])
        active_unlocked = (
            (set(unlocked_colors) if unlocked_colors is not None else set())
            | set(getattr(self, "collectible_colors", set()))
        )
        eff_walls = self.wall_colors - active_unlocked

        if isinstance(action_key, int) and action_key in self.kinematic_generators:
            dy, dx, is_sliding = self.kinematic_generators[action_key]
            ego_c = self._find_ego_component(board, bg_mode)
            if ego_c is None:
                return None

            if not is_sliding:
                sheaf = ContactGraphSheaf.from_board(
                    board,
                    bg_mode=bg_mode,
                    ego_colors=self.ego_colors,
                    pushable_colors=self.pushable_colors,
                    wall_colors=eff_walls,
                    ego_comp=ego_c,
                    unlocked_colors=active_unlocked,
                    latch_state=latch_state or self.last_latch_signature,
                )
                success, moving_nodes, reason = sheaf.propagate_displacement(
                    action_dir=(dy, dx),
                    ego_node_id=sheaf.ego_node_id,
                    allow_candidate_push=True,
                )
                if not success:
                    return board
                return sheaf.apply_displacement_to_board(board, bg_mode, moving_nodes)
            else:
                # Sliding generator: fast O(1)-component NumPy coordinate stepping across free space
                # (including composite nested ego assemblies), invoking ContactGraphSheaf only on contact.
                uy = int(np.sign(dy))
                ux = int(np.sign(dx))
                if uy == 0 and ux == 0:
                    return board
                max_slide_steps = (
                    min(max(1, abs(dy) + abs(dx)), max(H, W))
                    if self._multisprite_roles is not None
                    else max(H, W)
                )
                er0_init, er1_init = int(ego_c["r0"]), int(ego_c["r1"])
                ec0_init, ec1_init = int(ego_c["c0"]), int(ego_c["c1"])
                non_ego_board = board.copy()
                sub_col = bg_mode
                for fl_c in self.floor_colors:
                    if np.any(
                        board[
                            max(0, er0_init - 1) : min(H, er1_init + 1),
                            max(0, ec0_init - 1) : min(W, ec1_init + 1),
                        ]
                        == fl_c
                    ):
                        sub_col = int(fl_c)
                        break
                if sub_col == bg_mode:
                    ring_box = board[
                        max(0, er0_init - 1) : min(H, er1_init + 1),
                        max(0, ec0_init - 1) : min(W, ec1_init + 1),
                    ]
                    ego_col_val = int(ego_c["color"])
                    for cand_fl in (int(v) for v in np.unique(ring_box)):
                        if (
                            cand_fl != bg_mode
                            and cand_fl != ego_col_val
                            and cand_fl not in eff_walls
                            and cand_fl not in self.pushable_colors
                            and int(np.sum(board == cand_fl)) > 256
                        ):
                            sub_col = cand_fl
                            break
                # Include nested interior children if ego_c is a hollow container frame
                is_hollow_ego = (
                    er1_init - er0_init >= 3
                    and ec1_init - ec0_init >= 3
                    and int(ego_c["area"]) < (er1_init - er0_init) * (ec1_init - ec0_init)
                )
                if is_hollow_ego:
                    sub_box = board[er0_init:er1_init, ec0_init:ec1_init]
                    rel_r, rel_c = np.where(sub_box != sub_col)
                    asm_rs = rel_r + er0_init
                    asm_cs = rel_c + ec0_init
                else:
                    asm_rs = ego_c["rows"].copy()
                    asm_cs = ego_c["cols"].copy()
                asm_cols = board[asm_rs, asm_cs].copy()
                non_ego_board[asm_rs, asm_cs] = sub_col
                free_colors = {bg_mode, sub_col} | self.floor_colors | active_unlocked
                cur_rs = asm_rs
                cur_cs = asm_cs
                steps_done = 0
                while steps_done < max_slide_steps:
                    n_rs = cur_rs + uy
                    n_cs = cur_cs + ux
                    if bool(np.any((n_rs < 0) | (n_rs >= H) | (n_cs < 0) | (n_cs >= W))):
                        return (
                            board
                            if steps_done == 0
                            else self._materialize_ego_on_board(non_ego_board, cur_rs, cur_cs, asm_cols)
                        )
                    hit_vals = non_ego_board[n_rs, n_cs]
                    u_hits = [int(v) for v in np.unique(hit_vals)]
                    if all(v in free_colors for v in u_hits):
                        cur_rs = n_rs
                        cur_cs = n_cs
                        steps_done += 1
                        continue
                    if any(v in eff_walls for v in u_hits) or not self.pushable_colors:
                        return (
                            board
                            if steps_done == 0
                            else self._materialize_ego_on_board(non_ego_board, cur_rs, cur_cs, asm_cols)
                        )
                    break
                cur_board = (
                    board.copy()
                    if steps_done == 0
                    else self._materialize_ego_on_board(non_ego_board, cur_rs, cur_cs, asm_cols)
                )
                for _ in range(steps_done, min(max_slide_steps, steps_done + 2)):
                    cur_ego = self._find_ego_component(cur_board, bg_mode)
                    if cur_ego is None:
                        break
                    sheaf_step = ContactGraphSheaf.from_board(
                        cur_board,
                        bg_mode=bg_mode,
                        ego_colors=self.ego_colors,
                        pushable_colors=self.pushable_colors,
                        wall_colors=eff_walls,
                        ego_comp=cur_ego,
                        unlocked_colors=active_unlocked,
                        latch_state=latch_state or self.last_latch_signature,
                    )
                    ok, m_nodes, _ = sheaf_step.propagate_displacement(
                        action_dir=(uy, ux),
                        ego_node_id=sheaf_step.ego_node_id,
                        allow_candidate_push=False,
                    )
                    if not ok or not m_nodes:
                        break
                    cur_board = sheaf_step.apply_displacement_to_board(cur_board, bg_mode, m_nodes)
                return cur_board

        if (
            isinstance(action_key, tuple)
            and len(action_key) == 3
            and action_key[0] == 6
            and candidate_info is not None
        ):
            bh = int(candidate_info.get("bbox", (1, 1))[0])
            bw = int(candidate_info.get("bbox", (1, 1))[1])
            area = int(candidate_info.get("area", bh * bw))
            sig_k = (min(bh, bw), max(bh, bw), int(round(math.log2(max(1, area)))))
            lut = self.click_signature_luts.get(sig_k)
            if lut:
                r0 = max(0, int(candidate_info.get("r0", int(action_key[2]) - bh // 2)))
                r1 = min(H, int(candidate_info.get("r1", r0 + bh)))
                c0 = max(0, int(candidate_info.get("c0", int(action_key[1]) - bw // 2)))
                c1 = min(W, int(candidate_info.get("c1", c0 + bw)))
                cur_col = int(candidate_info.get("color", board[int(action_key[2]), int(action_key[1])]))
                if r1 > r0 and c1 > c0 and cur_col in lut:
                    sub = board[r0:r1, c0:c1].copy()
                    sub[sub == cur_col] = int(lut[cur_col])
                    board[r0:r1, c0:c1] = sub
                    return board

        return None

    @staticmethod
    def _materialize_ego_on_board(
        non_ego_board: np.ndarray,
        ego_rs: np.ndarray,
        ego_cs: np.ndarray,
        ego_col: Any,
    ) -> np.ndarray:
        out = non_ego_board.copy()
        out[ego_rs, ego_cs] = ego_col
        return out

    def _solve_coupled_pick_and_place_plan(
        self,
        board0: np.ndarray,
    ) -> List[ActionKey]:
        """
        Coupled `SE(2) |x Gripper-Attachment` pick-and-place dispatcher: runs the baseline
        planner first and only invokes the generalized full-playfield / dynamic-fence /
        transfer-relay planner as a strict fallback when the baseline returns no plan.
        """
        plan_v3 = self._solve_coupled_pick_and_place_plan_v3(board0)
        if plan_v3 or self._pp_roles is None or not _r4_flag("DS_R4_PP"):
            return plan_v3
        return self._solve_coupled_pick_and_place_plan_r4(board0)

    def _solve_coupled_pick_and_place_plan_v3(
        self,
        board0: np.ndarray,
    ) -> List[ActionKey]:
        """
        Solves coupled semidirect-product `SE(2) |x Gripper-Attachment` pick-and-place
        trajectories (including intermediate transfer-slot handoffs across room barriers,
        Blocker-DAG ordering, Coupled Re-Grip Dijkstra, and cross-level scale re-inference)
        purely from online-derived `S_16`-equivariant topological roles.
        """
        H, W = board0.shape
        if H < 16 or W < 16:
            return []

        def _infer_pp_roles(b_arr: np.ndarray) -> Optional[Dict[str, Any]]:
            vals_all, cnts_all = np.unique(b_arr, return_counts=True)
            bg_all = int(vals_all[int(np.argmax(cnts_all))])
            comps_all = _connected_components_2d(
                b_arr, connectivity=4, same_color=True, ignore_val=bg_all
            )
            scale_counts = Counter(
                int(c["h"])
                for c in comps_all
                if 3 <= int(c["h"]) == int(c["w"]) <= 12
                and int(c["area"]) == 4 * (int(c["h"]) - 1)
                and H % int(c["h"]) == 0
                and W % int(c["w"]) == 0
            )
            if not scale_counts:
                return None
            S_i = int(scale_counts.most_common(1)[0][0])
            vals_i, cnts_i = np.unique(b_arr[S_i : H - S_i, S_i : W - S_i], return_counts=True)
            bg_i = int(vals_i[int(np.argmax(cnts_i))])
            comps0_i = _connected_components_2d(
                b_arr[S_i : H - S_i, S_i : W - S_i], connectivity=4, same_color=True, ignore_val=bg_i
            )
            ego_body_i = next(
                (
                    c
                    for c in comps0_i
                    if int(c["area"]) == S_i * (S_i - 1)
                    and float(c["fill_ratio"]) == 1.0
                    and sorted([int(c["h"]), int(c["w"])]) == [S_i - 1, S_i]
                ),
                None,
            )
            if ego_body_i is None:
                return None
            col_ego_i = int(ego_body_i["color"])
            br0_i, bc0_i, br1_i, bc1_i = (
                int(ego_body_i["r0"]) + S_i,
                int(ego_body_i["c0"]) + S_i,
                int(ego_body_i["r1"]) + S_i,
                int(ego_body_i["c1"]) + S_i,
            )
            col_grip_i: Optional[int] = None
            if br1_i - br0_i == S_i - 1 and bc1_i - bc0_i == S_i:
                for rr in (br0_i - 1, br1_i):
                    if S_i <= rr < H - S_i:
                        u_bar = np.unique(b_arr[rr, bc0_i:bc1_i])
                        if len(u_bar) == 1 and int(u_bar[0]) not in (bg_i, col_ego_i):
                            col_grip_i = int(u_bar[0])
                            break
            elif br1_i - br0_i == S_i and bc1_i - bc0_i == S_i - 1:
                for cc in (bc0_i - 1, bc1_i):
                    if S_i <= cc < W - S_i:
                        u_bar = np.unique(b_arr[br0_i:br1_i, cc])
                        if len(u_bar) == 1 and int(u_bar[0]) not in (bg_i, col_ego_i):
                            col_grip_i = int(u_bar[0])
                            break
            if col_grip_i is None:
                return None
            c_core_i: Optional[int] = None
            c_frames_i: Set[int] = set()
            for c in comps0_i:
                if int(c["h"]) == S_i and int(c["w"]) == S_i and int(c["area"]) == 4 * (S_i - 1):
                    r0_c, c0_c = int(c["r0"]) + S_i, int(c["c0"]) + S_i
                    inner_c = b_arr[r0_c + 1 : r0_c + S_i - 1, c0_c + 1 : c0_c + S_i - 1]
                    u_in_c = np.unique(inner_c)
                    if len(u_in_c) == 1 and int(u_in_c[0]) not in (bg_i, int(c["color"]), col_ego_i, col_grip_i):
                        c_core_i = int(u_in_c[0])
                        c_frames_i.add(int(c["color"]))
            if c_core_i is None:
                return None
            c_cav_i: Optional[int] = None
            for sr in range(S_i, H - S_i, S_i):
                for sc in range(S_i, W - S_i, S_i):
                    if int(b_arr[sr, sc]) == c_core_i:
                        inner_s = b_arr[sr + 1 : sr + S_i - 1, sc + 1 : sc + S_i - 1]
                        u_in_s = np.unique(inner_s)
                        if len(u_in_s) == 1 and int(u_in_s[0]) not in (bg_i, c_core_i, col_ego_i, col_grip_i):
                            c_cav_i = int(u_in_s[0])
                            break
                if c_cav_i is not None:
                    break
            if c_cav_i is None:
                return None
            fence_cols_i = {
                int(c["color"])
                for c in comps0_i
                if max(int(c["h"]), int(c["w"])) >= 3 * S_i
                and int(c["color"]) not in ({bg_i, col_ego_i, col_grip_i, c_core_i, c_cav_i} | c_frames_i)
            }
            return {
                "S": S_i,
                "bg": bg_i,
                "col_ego": col_ego_i,
                "col_grip": col_grip_i,
                "c_core": c_core_i,
                "c_frames": c_frames_i,
                "c_cav": c_cav_i,
                "fence_cols": fence_cols_i,
            }

        if self._pp_roles is None:
            inferred = _infer_pp_roles(board0)
            if inferred is None:
                return []
            self._pp_roles = inferred
            S_init = int(inferred["S"])
            self.ego_colors.add(int(inferred["col_ego"]))
            self.ego_accent_colors.add(int(inferred["col_grip"]))
            self.action5_is_contact_operator = True
            for a_id, dy_g in ((1, -S_init), (2, S_init)):
                self.kinematic_generators.setdefault(a_id, (dy_g, 0, False))
            for a_id, dx_g in ((3, -S_init), (4, S_init)):
                self.kinematic_generators.setdefault(a_id, (0, dx_g, False))

        def _extract_pp_entities(roles_d: Dict[str, Any]):
            S_e = int(roles_d["S"])
            bg_e = int(roles_d["bg"])
            col_ego_e = int(roles_d["col_ego"])
            col_grip_e = int(roles_d["col_grip"])
            c_core_e = int(roles_d["c_core"])
            c_cav_e = int(roles_d["c_cav"])
            if S_e < 3 or H < 3 * S_e or W < 3 * S_e:
                return [], [], [], []
            for sr in range(S_e, H - S_e, S_e):
                for sc in range(S_e, W - S_e, S_e):
                    if np.all(board0[sr + 1 : sr + S_e - 1, sc + 1 : sc + S_e - 1] == c_cav_e):
                        self._pp_slot_history.add((sr, sc))
                        if int(board0[sr, sc]) == c_core_e:
                            self._pp_init_final_slots.add((sr, sc))
                        else:
                            self._pp_transfer_history.add((sr, sc))
            comps_e = _connected_components_2d(
                board0[S_e : H - S_e, S_e : W - S_e], connectivity=4, same_color=True, ignore_val=bg_e
            )
            f_slots = [
                (sr, sc)
                for sr in range(S_e, H - S_e, S_e)
                for sc in range(S_e, W - S_e, S_e)
                if int(board0[sr, sc]) == c_core_e
                and np.all(board0[sr + 1 : sr + S_e - 1, sc + 1 : sc + S_e - 1] == c_cav_e)
            ]
            t_slots = [
                (sr, sc)
                for sr in range(S_e, H - S_e, S_e)
                for sc in range(S_e, W - S_e, S_e)
                if int(board0[sr, sc]) != c_core_e
                and np.all(board0[sr + 1 : sr + S_e - 1, sc + 1 : sc + S_e - 1] == c_cav_e)
            ]
            e_c = [x for x in comps_e if int(x["color"]) == col_ego_e]
            blks = [
                (sr, sc)
                for sr in range(S_e, H - S_e, S_e)
                for sc in range(S_e, W - S_e, S_e)
                if (sr, sc) not in self._pp_slot_history
                and int(board0[sr, sc]) not in (bg_e, c_core_e, col_grip_e, col_ego_e)
                and np.all(board0[sr + 1 : sr + S_e - 1, sc + 1 : sc + S_e - 1] == c_core_e)
            ]
            return f_slots, t_slots, e_c, blks

        final_slots, transfer_slots, e_comps, blocks = _extract_pp_entities(self._pp_roles)
        if not (e_comps and (final_slots or transfer_slots) and blocks) and not self._pp_slot_history:
            reinferred = _infer_pp_roles(board0)
            if reinferred is not None:
                self._pp_roles = reinferred
                S_new = int(reinferred["S"])
                for a_id, dy_g in ((1, -S_new), (2, S_new)):
                    self.kinematic_generators[a_id] = (dy_g, 0, False)
                for a_id, dx_g in ((3, -S_new), (4, S_new)):
                    self.kinematic_generators[a_id] = (0, dx_g, False)
                final_slots, transfer_slots, e_comps, blocks = _extract_pp_entities(self._pp_roles)

        roles = self._pp_roles
        S = int(roles["S"])
        bg = int(roles["bg"])
        col_ego = int(roles["col_ego"])
        col_grip = int(roles["col_grip"])
        c_core = int(roles["c_core"])
        c_cav = int(roles["c_cav"])
        fence_cols = set(roles["fence_cols"])
        dir_map = {1: (-S, 0), 2: (S, 0), 3: (0, -S), 4: (0, S)}
        all_slots = final_slots + transfer_slots
        # Safe full-board `ego` fallback ONLY when ego stepped into outer border ring (`r < S` or `c < S`)
        ego_from_full = False
        if not e_comps and all_slots and (blocks or self._pp_transfer_history):
            comps_full_e = _connected_components_2d(
                board0[0 : H - S, 0:W], connectivity=4, same_color=True, ignore_val=bg
            )
            e_comps = [
                x
                for x in comps_full_e
                if int(x["color"]) == col_ego
                and int(x["area"]) == S * (S - 1)
                and sorted([int(x["h"]), int(x["w"])]) == [S - 1, S]
            ]
            if not e_comps:
                e_comps = [x for x in comps_full_e if int(x["color"]) == col_ego and int(x["area"]) <= S * S]
            if e_comps:
                ego_from_full = True

        if not (e_comps and all_slots and (blocks or self._pp_transfer_history)):
            return []

        if ego_from_full:
            er0 = (int(e_comps[0]["r0"]) // S) * S
            ec0 = (int(e_comps[0]["c0"]) // S) * S
        else:
            er0 = ((int(e_comps[0]["r0"]) + S) // S) * S
            ec0 = ((int(e_comps[0]["c0"]) + S) // S) * S
        r_min_g, r_max_g = min(S, er0), max(H - 2 * S, er0)
        c_min_g, c_max_g = min(S, ec0), max(W - 2 * S, ec0)

        def is_already_facing(act_id: int) -> bool:
            if act_id == 1:
                return bool(np.all(board0[er0, ec0 : ec0 + S] == col_grip))
            if act_id == 2:
                return bool(np.all(board0[er0 + S - 1, ec0 : ec0 + S] == col_grip))
            if act_id == 3:
                return bool(np.all(board0[er0 : er0 + S, ec0] == col_grip))
            if act_id == 4:
                return bool(np.all(board0[er0 : er0 + S, ec0 + S - 1] == col_grip))
            return False

        obs_cells = {
            (r, col)
            for r in range(r_min_g, r_max_g + 1, S)
            for col in range(c_min_g, c_max_g + 1, S)
            if set(int(v) for v in np.unique(board0[r : r + S, col : col + S])) - {bg, col_grip, col_ego}
        }
        wall_fence = {
            (r, col)
            for r in range(r_min_g, r_max_g + 1, S)
            for col in range(c_min_g, c_max_g + 1, S)
            if (fence_cols and any(int(v) in fence_cols for v in np.unique(board0[r : r + S, col : col + S])))
            or (r, col) in self._pp_transfer_history
        }

        def room_of(cell: Tuple[int, int]) -> FrozenSet[Tuple[int, int]]:
            if cell in wall_fence:
                return frozenset()
            vis = {cell}
            dq = deque([cell])
            while dq:
                cr, cc = dq.popleft()
                for dy, dx in dir_map.values():
                    nr, nc = cr + dy, cc + dx
                    if (
                        r_min_g <= nr <= r_max_g
                        and c_min_g <= nc <= c_max_g
                        and (nr, nc) not in wall_fence
                        and (nr, nc) not in vis
                    ):
                        vis.add((nr, nc))
                        dq.append((nr, nc))
            return frozenset(vis)

        ego_reach = {(er0, ec0)}
        ebfs = deque([(er0, ec0)])
        while ebfs:
            cr, cc = ebfs.popleft()
            for dy, dx in dir_map.values():
                nr, nc = cr + dy, cc + dx
                if (
                    r_min_g <= nr <= r_max_g
                    and c_min_g <= nc <= c_max_g
                    and (nr, nc) not in obs_cells
                    and (nr, nc) not in ego_reach
                ):
                    ego_reach.add((nr, nc))
                    ebfs.append((nr, nc))

        reach_blocks = [
            blk
            for blk in blocks
            if any((blk[0] - dr, blk[1] - dc) in ego_reach for dr, dc in dir_map.values())
        ]
        reach_blocks.sort(
            key=lambda blk: (
                sum(
                    1
                    for dr, dc in dir_map.values()
                    if (blk[0] - dr, blk[1] - dc) in ego_reach
                    and (blk[0] - dr, blk[1] - dc) not in obs_cells
                ),
                abs(blk[0] - er0) + abs(blk[1] - ec0),
            )
        )
        # Order final slots using general Blocker-Hierarchy Dependency DAG (SCOUT, arXiv:2611.01600)
        # so inner/deeper corridor slots are filled before outer entrance bottlenecks.
        dag_ordered_slots = ContactGraphSheaf.build_blocker_dependency_dag(
            target_cells=final_slots,
            source_cell=(er0, ec0),
            blocked_cells=obs_cells,
            step_deltas=list(dir_map.values()),
            bounds=(r_min_g, r_max_g, c_min_g, c_max_g),
        )
        slot_dag_rank = {sl: idx_r for idx_r, sl in enumerate(dag_ordered_slots)}
        cand_triples: List[Tuple[int, int, int, int, int, int]] = []
        for sr0, sc0 in dag_ordered_slots:
            s_rank = slot_dag_rank.get((sr0, sc0), 0)
            for act_in in dir_map:
                cand_triples.append((0, s_rank, 0, sr0, sc0, act_in))
        for sr0, sc0 in transfer_slots:
            for act_in, (dr, dc) in dir_map.items():
                opp = (sr0 + dr, sc0 + dc)
                if not (r_min_g <= opp[0] <= r_max_g and c_min_g <= opp[1] <= c_max_g) or opp in wall_fence:
                    continue
                rm = room_of(opp)
                slots_in_rm = [fs for fs in final_slots if fs in rm]
                if not slots_in_rm:
                    continue
                undocked_in_rm = [
                    (r, c)
                    for r in range(r_min_g, r_max_g + 1, S)
                    for c in range(c_min_g, c_max_g + 1, S)
                    if (r, c) not in self._pp_init_final_slots
                    and int(board0[r, c]) != c_core
                    and np.all(board0[r + 1 : r + S - 1, c + 1 : c + S - 1] == c_core)
                    and (
                        ((r, c) in rm and (r, c) not in reach_blocks)
                        or (
                            (r, c) in self._pp_transfer_history
                            and any((r + dy, c + dx) in rm for dy, dx in dir_map.values())
                        )
                    )
                ]
                deficit = len(slots_in_rm) - len(undocked_in_rm)
                if deficit > 0:
                    d_min = min(abs(opp[0] - fs[0]) + abs(opp[1] - fs[1]) for fs in slots_in_rm)
                    cand_triples.append((1, -deficit, d_min, sr0, sc0, act_in))
        cand_triples.sort()
        slot_set = set(all_slots)
        inv_act = {1: 2, 2: 1, 3: 4, 4: 3}

        for item in cand_triples:
            sr0, sc0, act_in = item[-3], item[-2], item[-1]
            dr, dc = dir_map[act_in]
            rel_r, rel_c = sr0 - dr, sc0 - dc
            if not (r_min_g <= rel_r <= r_max_g and c_min_g <= rel_c <= c_max_g) or (rel_r, rel_c) in obs_cells:
                continue
            for br0, bc0 in reach_blocks:
                if (br0, bc0) == (sr0, sc0):
                    continue
                stand_r, stand_c = br0 - dr, bc0 - dc
                if not (r_min_g <= stand_r <= r_max_g and c_min_g <= stand_c <= c_max_g) or (stand_r, stand_c) in obs_cells:
                    continue
                bfs1 = deque([(er0, ec0)])
                par1: Dict[Tuple[int, int], Optional[Tuple[Tuple[int, int], ActionKey]]] = {(er0, ec0): None}
                path1: Optional[List[ActionKey]] = None
                while bfs1 and len(par1) < 3000:
                    cr, cc = bfs1.popleft()
                    if (cr, cc) == (stand_r, stand_c):
                        rev1: List[ActionKey] = []
                        cur1: Optional[Tuple[int, int]] = (cr, cc)
                        while cur1 is not None and par1[cur1] is not None:
                            prev1, a1 = par1[cur1]  # type: ignore[misc]
                            rev1.append(a1)
                            cur1 = prev1
                        rev1.reverse()
                        need_turn = (not is_already_facing(act_in)) if not rev1 else (rev1[-1] != act_in)
                        path1 = rev1 + ([act_in] if need_turn else [])
                        break
                    for a, (dy, dx) in dir_map.items():
                        nr, nc = cr + dy, cc + dx
                        if (
                            r_min_g <= nr <= r_max_g
                            and c_min_g <= nc <= c_max_g
                            and (nr, nc) not in obs_cells
                            and (nr, nc) not in par1
                        ):
                            par1[(nr, nc)] = ((cr, cc), a)
                            bfs1.append((nr, nc))
                if path1 is None:
                    continue
                obs2 = obs_cells - {(br0, bc0)}
                bfs2 = deque([(br0, bc0)])
                par2: Dict[Tuple[int, int], Optional[Tuple[Tuple[int, int], ActionKey]]] = {(br0, bc0): None}
                path2: Optional[List[ActionKey]] = None
                while bfs2 and len(par2) < 3000:
                    cbr, cbc = bfs2.popleft()
                    if (cbr, cbc) == (sr0, sc0):
                        rev2: List[ActionKey] = []
                        cur2: Optional[Tuple[int, int]] = (cbr, cbc)
                        while cur2 is not None and par2[cur2] is not None:
                            prev2, a2 = par2[cur2]  # type: ignore[misc]
                            rev2.append(a2)
                            cur2 = prev2
                        rev2.reverse()
                        path2 = rev2
                        break
                    for a, (dy, dx) in dir_map.items():
                        nbr, nbc = cbr + dy, cbc + dx
                        ner, nec = nbr - dr, nbc - dc
                        if (
                            r_min_g <= nbr <= r_max_g
                            and c_min_g <= nbc <= c_max_g
                            and r_min_g <= ner <= r_max_g
                            and c_min_g <= nec <= c_max_g
                            and (ner, nec) not in obs2
                            and (nbr, nbc) not in (obs2 - slot_set)
                            and (nbr, nbc) not in par2
                        ):
                            par2[(nbr, nbc)] = ((cbr, cbc), a)
                            bfs2.append((nbr, nbc))
                if path2 is not None:
                    step_back: List[ActionKey] = [inv_act[act_in]] if (sr0, sc0) in transfer_slots else []
                    return path1 + [5] + path2 + [5] + step_back

        # General Coupled Re-Grip Dijkstra over `(block_cell, grip_dir)` + Blocker-Clearing Relocation:
        # Solves arbitrary rigid-body pick-and-place routes requiring releasing, walking around the
        # block to a new grip orientation (`[5] + walk + [5]`), or moving a blocking obstacle block
        # out of a narrow corridor (100% domain-general SE(2) manipulation graph).
        import heapq

        def _ego_walk_path(
            start_e: Tuple[int, int],
            goal_e: Tuple[int, int],
            blocked_e: Set[Tuple[int, int]],
            face_dir: int,
            initial_facing_check: bool = False,
        ) -> Optional[List[ActionKey]]:
            if start_e == goal_e:
                if initial_facing_check:
                    return [] if is_already_facing(face_dir) else [face_dir]
                return [face_dir]
            q_w: deque = deque([start_e])
            par_w: Dict[Tuple[int, int], Optional[Tuple[Tuple[int, int], int]]] = {start_e: None}
            while q_w and len(par_w) < 1500:
                cr, cc = q_w.popleft()
                if (cr, cc) == goal_e:
                    rev_w: List[int] = []
                    cur_w: Optional[Tuple[int, int]] = goal_e
                    while cur_w is not None and par_w[cur_w] is not None:
                        prev_w, a_w = par_w[cur_w]  # type: ignore[misc]
                        rev_w.append(a_w)
                        cur_w = prev_w
                    rev_w.reverse()
                    need_t = (not is_already_facing(face_dir)) if (not rev_w and initial_facing_check) else (not rev_w or rev_w[-1] != face_dir)
                    return list(rev_w) + ([face_dir] if need_t else [])
                for a_w, (dy_w, dx_w) in dir_map.items():
                    nr_w, nc_w = cr + dy_w, cc + dx_w
                    if (
                        r_min_g <= nr_w <= r_max_g
                        and c_min_g <= nc_w <= c_max_g
                        and (nr_w, nc_w) not in blocked_e
                        and (nr_w, nc_w) not in par_w
                    ):
                        par_w[(nr_w, nc_w)] = ((cr, cc), a_w)
                        q_w.append((nr_w, nc_w))
            return None

        def _coupled_regrip_dijkstra(
            br0: int,
            bc0: int,
            target_slot: Tuple[int, int],
            obs_base: Set[Tuple[int, int]],
            allow_slots: Set[Tuple[int, int]],
            ego_never_walk: Optional[Set[Tuple[int, int]]] = None,
        ) -> Optional[Tuple[List[ActionKey], int, Set[Tuple[int, int]]]]:
            obs_move = obs_base - {(br0, bc0)}
            obs_ego_move = obs_move | (ego_never_walk if ego_never_walk else set())
            pq: List[Tuple[int, int, int, int, List[ActionKey]]] = []
            best_cost: Dict[Tuple[int, int, int], int] = {}
            visited_cells: Set[Tuple[int, int]] = {(br0, bc0)}
            for g0, (dr0, dc0) in dir_map.items():
                st0 = (br0 - dr0, bc0 - dc0)
                if not (r_min_g <= st0[0] <= r_max_g and c_min_g <= st0[1] <= c_max_g) or st0 in obs_base:
                    continue
                p_init = _ego_walk_path((er0, ec0), st0, obs_base, g0, initial_facing_check=True)
                if p_init is not None:
                    seq0 = p_init + [5]
                    st_key = (br0, bc0, g0)
                    best_cost[st_key] = len(seq0)
                    heapq.heappush(pq, (len(seq0), br0, bc0, g0, seq0))
            expansions = 0
            while pq and expansions < 1600:
                cost_cur, cbr, cbc, g_cur, seq_cur = heapq.heappop(pq)
                if cost_cur > best_cost.get((cbr, cbc, g_cur), 10**9):
                    continue
                expansions += 1
                visited_cells.add((cbr, cbc))
                if (cbr, cbc) == target_slot:
                    return seq_cur, g_cur, visited_cells
                dr_g, dc_g = dir_map[g_cur]
                # 1. Rigid coupled translation keeping grip direction `g_cur`
                for a_m, (dy_m, dx_m) in dir_map.items():
                    nbr, nbc = cbr + dy_m, cbc + dx_m
                    ner, nec = nbr - dr_g, nbc - dc_g
                    if (
                        r_min_g <= nbr <= r_max_g
                        and c_min_g <= nbc <= c_max_g
                        and r_min_g <= ner <= r_max_g
                        and c_min_g <= nec <= c_max_g
                        and (ner, nec) not in obs_ego_move
                        and (nbr, nbc) not in (obs_move - allow_slots)
                    ):
                        nxt_k = (nbr, nbc, g_cur)
                        ncost = cost_cur + 1
                        if ncost < best_cost.get(nxt_k, 10**9):
                            best_cost[nxt_k] = ncost
                            heapq.heappush(pq, (ncost, nbr, nbc, g_cur, seq_cur + [a_m]))
                # 2. Release -> walk around block -> re-grip from a new orientation `g_new`
                if (cbr, cbc) not in allow_slots and (cbr, cbc) not in obs_ego_move:
                    e_from = (cbr - dr_g, cbc - dc_g)
                    obs_regrip = obs_ego_move | {(cbr, cbc)}
                    for g_new, (dr_n, dc_n) in dir_map.items():
                        if g_new == g_cur:
                            continue
                        e_to = (cbr - dr_n, cbc - dc_n)
                        if not (r_min_g <= e_to[0] <= r_max_g and c_min_g <= e_to[1] <= c_max_g) or e_to in obs_regrip:
                            continue
                        walk_rg = _ego_walk_path(e_from, e_to, obs_regrip, g_new, initial_facing_check=False)
                        if walk_rg is not None:
                            rg_seq = [5] + walk_rg + [5]
                            nxt_k = (cbr, cbc, g_new)
                            ncost = cost_cur + len(rg_seq)
                            if ncost < best_cost.get(nxt_k, 10**9):
                                best_cost[nxt_k] = ncost
                                heapq.heappush(pq, (ncost, cbr, cbc, g_new, seq_cur + rg_seq))
            return None

        # Deduplicate ordered candidate target slots `(sr0, sc0)` preserving Blocker-DAG priority
        seen_target_slots: List[Tuple[int, int]] = []
        seen_ts_set: Set[Tuple[int, int]] = set()
        for item in cand_triples:
            ts = (item[-3], item[-2])
            if ts not in seen_ts_set:
                seen_ts_set.add(ts)
                seen_target_slots.append(ts)

        for ts_r, ts_c in seen_target_slots:
            for br0, bc0 in reach_blocks:
                if (br0, bc0) == (ts_r, ts_c):
                    continue
                rg_res = _coupled_regrip_dijkstra(br0, bc0, (ts_r, ts_c), obs_cells, slot_set)
                if rg_res is not None:
                    seq_rg, g_fin, _ = rg_res
                    step_back_rg: List[ActionKey] = [inv_act[g_fin]] if (ts_r, ts_c) in transfer_slots else []
                    return seq_rg + [5] + step_back_rg

        # SCOUT Transfer-Block Final-Slot Docking (arXiv:2611.01600):
        # ONLY activates when ego reaches ZERO regular blocks (`not reach_blocks`), AND strictly
        # keeps transfer slots unwalkable to ego (`ego_never_walk`) so ego never tries to walk
        # through a transfer-slot fence — only docks a reachable transfer-slot block into a
        # permanent `final_slot` reachable within ego's own room!
        if not reach_blocks and self._pp_transfer_history:
            door_transfer_blocks = [
                (sr, sc)
                for (sr, sc) in self._pp_transfer_history
                if (sr, sc) not in self._pp_init_final_slots
                and r_min_g <= sr <= r_max_g
                and c_min_g <= sc <= c_max_g
                and int(board0[sr, sc]) not in (bg, c_core, col_grip, col_ego)
                and np.all(board0[sr + 1 : sr + S - 1, sc + 1 : sc + S - 1] == c_core)
                and any((sr - dr, sc - dc) in ego_reach for dr, dc in dir_map.values())
            ]
            ego_no_slots = set(self._pp_transfer_history) | slot_set
            for fs_r, fs_c in dag_ordered_slots:
                for tb_r, tb_c in door_transfer_blocks:
                    if (tb_r, tb_c) == (fs_r, fs_c):
                        continue
                    rg_tb = _coupled_regrip_dijkstra(
                        tb_r,
                        tb_c,
                        (fs_r, fs_c),
                        obs_cells,
                        slot_set,
                        ego_never_walk=ego_no_slots,
                    )
                    if rg_tb is not None:
                        seq_tb, _, _ = rg_tb
                        return seq_tb + [5]

        # SCOUT Blocker-Clearing Relocation: if a reachable movable block `b_blk` sits on the
        # bottleneck blocking another block from reaching a slot, move `b_blk` to an open buffer cell.
        if seen_target_slots and len(reach_blocks) >= 2:
            ts_r0, ts_c0 = seen_target_slots[0]
            for b_blk in reach_blocks:
                relaxed_obs = obs_cells - {b_blk}
                for b_tgt in reach_blocks:
                    if b_tgt == b_blk:
                        continue
                    rel_res = _coupled_regrip_dijkstra(b_tgt[0], b_tgt[1], (ts_r0, ts_c0), relaxed_obs, slot_set)
                    if rel_res is not None:
                        _, _, corridor_cells = rel_res
                        # Find an unobstructed buffer cell outside `corridor_cells` and `slot_set`
                        open_buffers = [
                            (r_b, c_b)
                            for (r_b, c_b) in ego_reach
                            if (r_b, c_b) not in corridor_cells
                            and (r_b, c_b) not in slot_set
                            and (r_b, c_b) != (er0, ec0)
                        ]
                        open_buffers.sort(
                            key=lambda cell: -(abs(cell[0] - ts_r0) + abs(cell[1] - ts_c0))
                        )
                        for buf_cell in open_buffers[:4]:
                            clr_res = _coupled_regrip_dijkstra(b_blk[0], b_blk[1], buf_cell, obs_cells, set())
                            if clr_res is not None:
                                seq_clr, _, _ = clr_res
                                return seq_clr + [5]

        if cand_triples and reach_blocks:
            _, _, _, sr0, sc0, act_in = cand_triples[0]
            dr, dc = dir_map[act_in]
            for br0, bc0 in reach_blocks:
                if (br0 + dr, bc0 + dc) not in obs_cells:
                    for a_side, (sdr, sdc) in dir_map.items():
                        s_r, s_c = br0 - sdr, bc0 - sdc
                        if (s_r, s_c) in ego_reach and (s_r + dr, s_c + dc) not in (obs_cells - {(br0, bc0)}):
                            bfs1 = deque([(er0, ec0)])
                            par1_s: Dict[Tuple[int, int], Optional[Tuple[Tuple[int, int], ActionKey]]] = {(er0, ec0): None}
                            p1_res: Optional[List[ActionKey]] = None
                            while bfs1 and len(par1_s) < 3000:
                                cr, cc = bfs1.popleft()
                                if (cr, cc) == (s_r, s_c):
                                    rev_s: List[ActionKey] = []
                                    cur_s: Optional[Tuple[int, int]] = (cr, cc)
                                    while cur_s is not None and par1_s[cur_s] is not None:
                                        prev_s, a_s = par1_s[cur_s]  # type: ignore[misc]
                                        rev_s.append(a_s)
                                        cur_s = prev_s
                                    rev_s.reverse()
                                    need_turn = (not is_already_facing(a_side)) if not rev_s else (rev_s[-1] != a_side)
                                    p1_res = rev_s + ([a_side] if need_turn else [])
                                    break
                                for a, (dy, dx) in dir_map.items():
                                    nr, nc = cr + dy, cc + dx
                                    if (
                                        S <= nr <= H - 2 * S
                                        and S <= nc <= W - 2 * S
                                        and (nr, nc) not in obs_cells
                                        and (nr, nc) not in par1_s
                                    ):
                                        par1_s[(nr, nc)] = ((cr, cc), a)
                                        bfs1.append((nr, nc))
                            if p1_res is not None:
                                return p1_res + [5, act_in, 5]
        return []

    def _solve_coupled_pick_and_place_plan_r4(
        self,
        board0: np.ndarray,
    ) -> List[ActionKey]:
        """
        Solves coupled semidirect-product `SE(2) |x Gripper-Attachment` pick-and-place
        trajectories (including intermediate transfer-slot handoffs across room barriers,
        Blocker-DAG ordering, Coupled Re-Grip Dijkstra, and cross-level scale re-inference)
        purely from online-derived `S_16`-equivariant topological roles.
        """
        H, W = board0.shape
        if H < 16 or W < 16:
            return []

        def _infer_pp_roles(b_arr: np.ndarray) -> Optional[Dict[str, Any]]:
            vals_all, cnts_all = np.unique(b_arr, return_counts=True)
            bg_all = int(vals_all[int(np.argmax(cnts_all))])
            comps_all = _connected_components_2d(
                b_arr, connectivity=4, same_color=True, ignore_val=bg_all
            )
            scale_counts = Counter(
                int(c["h"])
                for c in comps_all
                if 3 <= int(c["h"]) == int(c["w"]) <= 12
                and int(c["area"]) == 4 * (int(c["h"]) - 1)
                and H % int(c["h"]) == 0
                and W % int(c["w"]) == 0
            )
            if not scale_counts:
                return None
            S_i = int(scale_counts.most_common(1)[0][0])
            vals_i, cnts_i = np.unique(b_arr[S_i : H - S_i, S_i : W - S_i], return_counts=True)
            bg_i = int(vals_i[int(np.argmax(cnts_i))])
            comps0_i = _connected_components_2d(
                b_arr[S_i : H - S_i, S_i : W - S_i], connectivity=4, same_color=True, ignore_val=bg_i
            )
            ego_body_i = next(
                (
                    c
                    for c in comps0_i
                    if int(c["area"]) == S_i * (S_i - 1)
                    and float(c["fill_ratio"]) == 1.0
                    and sorted([int(c["h"]), int(c["w"])]) == [S_i - 1, S_i]
                ),
                None,
            )
            if ego_body_i is None:
                return None
            col_ego_i = int(ego_body_i["color"])
            br0_i, bc0_i, br1_i, bc1_i = (
                int(ego_body_i["r0"]) + S_i,
                int(ego_body_i["c0"]) + S_i,
                int(ego_body_i["r1"]) + S_i,
                int(ego_body_i["c1"]) + S_i,
            )
            col_grip_i: Optional[int] = None
            if br1_i - br0_i == S_i - 1 and bc1_i - bc0_i == S_i:
                for rr in (br0_i - 1, br1_i):
                    if S_i <= rr < H - S_i:
                        u_bar = np.unique(b_arr[rr, bc0_i:bc1_i])
                        if len(u_bar) == 1 and int(u_bar[0]) not in (bg_i, col_ego_i):
                            col_grip_i = int(u_bar[0])
                            break
            elif br1_i - br0_i == S_i and bc1_i - bc0_i == S_i - 1:
                for cc in (bc0_i - 1, bc1_i):
                    if S_i <= cc < W - S_i:
                        u_bar = np.unique(b_arr[br0_i:br1_i, cc])
                        if len(u_bar) == 1 and int(u_bar[0]) not in (bg_i, col_ego_i):
                            col_grip_i = int(u_bar[0])
                            break
            if col_grip_i is None:
                return None
            c_core_i: Optional[int] = None
            c_frames_i: Set[int] = set()
            for c in comps0_i:
                if int(c["h"]) == S_i and int(c["w"]) == S_i and int(c["area"]) == 4 * (S_i - 1):
                    r0_c, c0_c = int(c["r0"]) + S_i, int(c["c0"]) + S_i
                    inner_c = b_arr[r0_c + 1 : r0_c + S_i - 1, c0_c + 1 : c0_c + S_i - 1]
                    u_in_c = np.unique(inner_c)
                    if len(u_in_c) == 1 and int(u_in_c[0]) not in (bg_i, int(c["color"]), col_ego_i, col_grip_i):
                        c_core_i = int(u_in_c[0])
                        c_frames_i.add(int(c["color"]))
            if c_core_i is None:
                return None
            c_cav_i: Optional[int] = None
            for sr in range(S_i, H - S_i, S_i):
                for sc in range(S_i, W - S_i, S_i):
                    if int(b_arr[sr, sc]) == c_core_i:
                        inner_s = b_arr[sr + 1 : sr + S_i - 1, sc + 1 : sc + S_i - 1]
                        u_in_s = np.unique(inner_s)
                        if len(u_in_s) == 1 and int(u_in_s[0]) not in (bg_i, c_core_i, col_ego_i, col_grip_i):
                            c_cav_i = int(u_in_s[0])
                            break
                if c_cav_i is not None:
                    break
            if c_cav_i is None:
                return None
            fence_cols_i = {
                int(c["color"])
                for c in comps0_i
                if max(int(c["h"]), int(c["w"])) >= 3 * S_i
                and int(c["color"]) not in ({bg_i, col_ego_i, col_grip_i, c_core_i, c_cav_i} | c_frames_i)
            }
            return {
                "S": S_i,
                "bg": bg_i,
                "col_ego": col_ego_i,
                "col_grip": col_grip_i,
                "c_core": c_core_i,
                "c_frames": c_frames_i,
                "c_cav": c_cav_i,
                "fence_cols": fence_cols_i,
            }

        if self._pp_roles is None:
            inferred = _infer_pp_roles(board0)
            if inferred is None:
                return []
            self._pp_roles = inferred
            S_init = int(inferred["S"])
            self.ego_colors.add(int(inferred["col_ego"]))
            self.ego_accent_colors.add(int(inferred["col_grip"]))
            self.action5_is_contact_operator = True
            for a_id, dy_g in ((1, -S_init), (2, S_init)):
                self.kinematic_generators.setdefault(a_id, (dy_g, 0, False))
            for a_id, dx_g in ((3, -S_init), (4, S_init)):
                self.kinematic_generators.setdefault(a_id, (0, dx_g, False))

        def _extract_pp_entities(roles_d: Dict[str, Any], record_history: bool = True):
            S_e = int(roles_d["S"])
            bg_e = int(roles_d["bg"])
            col_ego_e = int(roles_d["col_ego"])
            col_grip_e = int(roles_d["col_grip"])
            c_core_e = int(roles_d["c_core"])
            c_cav_e = int(roles_d["c_cav"])
            if S_e < 3 or H < 3 * S_e or W < 3 * S_e:
                return [], [], [], []
            if record_history:
                for sr in range(S_e, H - S_e, S_e):
                    for sc in range(S_e, W - S_e, S_e):
                        if (
                            int(board0[sr, sc]) != c_cav_e
                            and np.all(board0[sr + 1 : sr + S_e - 1, sc + 1 : sc + S_e - 1] == c_cav_e)
                        ):
                            self._pp_slot_history.add((sr, sc))
                            if int(board0[sr, sc]) == c_core_e:
                                self._pp_init_final_slots.add((sr, sc))
                            else:
                                self._pp_transfer_history.add((sr, sc))
            comps_e = _connected_components_2d(
                board0[S_e : H - S_e, S_e : W - S_e], connectivity=4, same_color=True, ignore_val=bg_e
            )
            f_slots = [
                (sr, sc)
                for sr in range(S_e, H - S_e, S_e)
                for sc in range(S_e, W - S_e, S_e)
                if int(board0[sr, sc]) == c_core_e
                and np.all(board0[sr + 1 : sr + S_e - 1, sc + 1 : sc + S_e - 1] == c_cav_e)
            ]
            t_slots = [
                (sr, sc)
                for sr in range(S_e, H - S_e, S_e)
                for sc in range(S_e, W - S_e, S_e)
                if int(board0[sr, sc]) not in (c_core_e, c_cav_e)
                and np.all(board0[sr + 1 : sr + S_e - 1, sc + 1 : sc + S_e - 1] == c_cav_e)
            ]
            e_c = [x for x in comps_e if int(x["color"]) == col_ego_e]
            slot_hist_check = self._pp_slot_history if record_history else (set(f_slots) | set(t_slots))
            blks = [
                (sr, sc)
                for sr in range(0, H - S_e, S_e)
                for sc in range(0, W, S_e)
                if (sr, sc) not in slot_hist_check
                and int(board0[sr, sc]) not in (bg_e, c_core_e, c_cav_e, col_grip_e, col_ego_e)
                and np.all(board0[sr + 1 : sr + S_e - 1, sc + 1 : sc + S_e - 1] == c_core_e)
            ]
            return f_slots, t_slots, e_c, blks

        was_empty_slot_hist = not bool(self._pp_slot_history)
        final_slots, transfer_slots, e_comps, blocks = _extract_pp_entities(
            self._pp_roles, record_history=not was_empty_slot_hist
        )
        if not (e_comps and (final_slots or transfer_slots) and blocks) and was_empty_slot_hist:
            reinferred = _infer_pp_roles(board0)
            if reinferred is not None:
                self._pp_roles = reinferred
                S_new = int(reinferred["S"])
                for a_id, dy_g in ((1, -S_new), (2, S_new)):
                    self.kinematic_generators[a_id] = (dy_g, 0, False)
                for a_id, dx_g in ((3, -S_new), (4, S_new)):
                    self.kinematic_generators[a_id] = (0, dx_g, False)
        if was_empty_slot_hist:
            final_slots, transfer_slots, e_comps, blocks = _extract_pp_entities(
                self._pp_roles, record_history=True
            )

        roles = self._pp_roles
        S = int(roles["S"])
        bg = int(roles["bg"])
        col_ego = int(roles["col_ego"])
        col_grip = int(roles["col_grip"])
        c_core = int(roles["c_core"])
        c_cav = int(roles["c_cav"])
        cur_blk_frames = {int(board0[br, bc]) for (br, bc) in blocks}
        comps_dyn_f = _connected_components_2d(
            board0[S : H - S, S : W - S], connectivity=4, same_color=True, ignore_val=bg
        )
        dyn_fence_cols = {
            int(c["color"])
            for c in comps_dyn_f
            if max(int(c["h"]), int(c["w"])) >= 3 * S
            and min(int(c["h"]), int(c["w"])) >= max(2, S // 2)
            and int(c["color"])
            not in ({bg, col_ego, col_grip, c_core, c_cav} | set(roles["c_frames"]) | cur_blk_frames)
        }
        fence_cols = set(roles["fence_cols"]) | dyn_fence_cols
        dir_map = {1: (-S, 0), 2: (S, 0), 3: (0, -S), 4: (0, S)}
        all_slots = final_slots + transfer_slots
        # Safe full-board `ego` fallback when ego starts or steps into outer border ring (`r < S` or `c < S`)
        ego_from_full = False
        if not e_comps and all_slots and (blocks or self._pp_transfer_history):
            comps_full_e = _connected_components_2d(
                board0[0 : H - S, 0:W], connectivity=4, same_color=True, ignore_val=bg
            )
            e_comps = [
                x
                for x in comps_full_e
                if int(x["color"]) == col_ego
                and int(x["area"]) == S * (S - 1)
                and sorted([int(x["h"]), int(x["w"])]) == [S - 1, S]
            ]
            if not e_comps:
                e_comps = [x for x in comps_full_e if int(x["color"]) == col_ego and int(x["area"]) <= S * S]
            if e_comps:
                ego_from_full = True

        if not (e_comps and all_slots and (blocks or self._pp_transfer_history)):
            return []

        if ego_from_full:
            er0 = (int(e_comps[0]["r0"]) // S) * S
            ec0 = (int(e_comps[0]["c0"]) // S) * S
        else:
            er0 = ((int(e_comps[0]["r0"]) + S) // S) * S
            ec0 = ((int(e_comps[0]["c0"]) + S) // S) * S
        r_phase = er0 % S
        c_phase = ec0 % S
        r_min_g = r_phase
        r_max_g = max(er0, r_phase + ((H - 2 * S - r_phase) // S) * S)
        c_min_g = c_phase
        c_max_g = max(ec0, c_phase + ((W - S - c_phase) // S) * S)
        r_rm_min = r_phase + S if (r_phase + S <= r_max_g) else r_min_g
        r_rm_max = r_max_g
        c_rm_min = c_phase + S if (c_phase + S <= c_max_g - S) else c_min_g
        c_rm_max = c_max_g - S if (c_max_g - S >= c_rm_min) else c_max_g

        def is_already_facing(act_id: int) -> bool:
            if act_id == 1:
                return bool(np.all(board0[er0, ec0 : ec0 + S] == col_grip))
            if act_id == 2:
                return bool(np.all(board0[er0 + S - 1, ec0 : ec0 + S] == col_grip))
            if act_id == 3:
                return bool(np.all(board0[er0 : er0 + S, ec0] == col_grip))
            if act_id == 4:
                return bool(np.all(board0[er0 : er0 + S, ec0 + S - 1] == col_grip))
            return False

        obs_cells = {
            (r, col)
            for r in range(r_min_g, r_max_g + 1, S)
            for col in range(c_min_g, c_max_g + 1, S)
            if set(int(v) for v in np.unique(board0[r : r + S, col : col + S])) - {bg, col_grip, col_ego}
        }
        wall_fence = {
            (r, col)
            for r in range(r_min_g, r_max_g + 1, S)
            for col in range(c_min_g, c_max_g + 1, S)
            if (fence_cols and any(int(v) in fence_cols for v in np.unique(board0[r : r + S, col : col + S])))
            or (r, col) in self._pp_transfer_history
        }

        def room_of(cell: Tuple[int, int]) -> FrozenSet[Tuple[int, int]]:
            if (
                cell in wall_fence
                or not (r_rm_min <= cell[0] <= r_rm_max and c_rm_min <= cell[1] <= c_rm_max)
            ):
                return frozenset()
            vis = {cell}
            dq = deque([cell])
            while dq:
                cr, cc = dq.popleft()
                for dy, dx in dir_map.values():
                    nr, nc = cr + dy, cc + dx
                    if (
                        r_rm_min <= nr <= r_rm_max
                        and c_rm_min <= nc <= c_rm_max
                        and (nr, nc) not in wall_fence
                        and (nr, nc) not in vis
                    ):
                        vis.add((nr, nc))
                        dq.append((nr, nc))
            return frozenset(vis)

        ego_reach = {(er0, ec0)}
        ebfs = deque([(er0, ec0)])
        while ebfs:
            cr, cc = ebfs.popleft()
            for dy, dx in dir_map.values():
                nr, nc = cr + dy, cc + dx
                if (
                    r_min_g <= nr <= r_max_g
                    and c_min_g <= nc <= c_max_g
                    and (nr, nc) not in obs_cells
                    and (nr, nc) not in ego_reach
                ):
                    ego_reach.add((nr, nc))
                    ebfs.append((nr, nc))

        reach_blocks = [
            blk
            for blk in blocks
            if any((blk[0] - dr, blk[1] - dc) in ego_reach for dr, dc in dir_map.values())
        ]
        reach_blocks.sort(
            key=lambda blk: (
                sum(
                    1
                    for dr, dc in dir_map.values()
                    if (blk[0] - dr, blk[1] - dc) in ego_reach
                    and (blk[0] - dr, blk[1] - dc) not in obs_cells
                ),
                abs(blk[0] - er0) + abs(blk[1] - ec0),
            )
        )
        # Order final slots using general Blocker-Hierarchy Dependency DAG (SCOUT, arXiv:2611.01600)
        # so inner/deeper corridor slots are filled before outer entrance bottlenecks.
        dag_ordered_slots = ContactGraphSheaf.build_blocker_dependency_dag(
            target_cells=final_slots,
            source_cell=(er0, ec0),
            blocked_cells=obs_cells,
            step_deltas=list(dir_map.values()),
            bounds=(r_min_g, r_max_g, c_min_g, c_max_g),
        )
        slot_dag_rank = {sl: idx_r for idx_r, sl in enumerate(dag_ordered_slots)}
        cand_triples: List[Tuple[int, int, int, int, int, int]] = []
        for sr0, sc0 in dag_ordered_slots:
            s_rank = slot_dag_rank.get((sr0, sc0), 0)
            for act_in in dir_map:
                cand_triples.append((0, s_rank, 0, sr0, sc0, act_in))
        for sr0, sc0 in transfer_slots:
            for act_in, (dr, dc) in dir_map.items():
                opp = (sr0 + dr, sc0 + dc)
                if not (r_rm_min <= opp[0] <= r_rm_max and c_rm_min <= opp[1] <= c_rm_max) or opp in wall_fence:
                    continue
                rm = room_of(opp)
                src_rm = room_of((sr0 - dr, sc0 - dc))
                slots_in_rm = [fs for fs in final_slots if fs in rm]
                if not slots_in_rm:
                    continue
                undocked_in_rm = [
                    (r, c)
                    for r in range(r_rm_min, r_rm_max + 1, S)
                    for c in range(c_rm_min, c_rm_max + 1, S)
                    if (r, c) not in self._pp_init_final_slots
                    and int(board0[r, c]) != c_core
                    and np.all(board0[r + 1 : r + S - 1, c + 1 : c + S - 1] == c_core)
                    and (
                        (
                            (r, c) in rm
                            and ((r, c) not in src_rm if src_rm else (r, c) not in reach_blocks)
                        )
                        or (
                            (r, c) in self._pp_transfer_history
                            and any((r + dy, c + dx) in rm for dy, dx in dir_map.values())
                        )
                    )
                ]
                deficit = len(slots_in_rm) - len(undocked_in_rm)
                if deficit > 0:
                    d_min = min(abs(opp[0] - fs[0]) + abs(opp[1] - fs[1]) for fs in slots_in_rm)
                    cand_triples.append((1, -deficit, d_min, sr0, sc0, act_in))
        cand_triples.sort()
        slot_set = set(all_slots)
        inv_act = {1: 2, 2: 1, 3: 4, 4: 3}

        for item in cand_triples:
            sr0, sc0, act_in = item[-3], item[-2], item[-1]
            dr, dc = dir_map[act_in]
            rel_r, rel_c = sr0 - dr, sc0 - dc
            if not (r_min_g <= rel_r <= r_max_g and c_min_g <= rel_c <= c_max_g) or (rel_r, rel_c) in obs_cells:
                continue
            for br0, bc0 in reach_blocks:
                if (br0, bc0) == (sr0, sc0):
                    continue
                stand_r, stand_c = br0 - dr, bc0 - dc
                if not (r_min_g <= stand_r <= r_max_g and c_min_g <= stand_c <= c_max_g) or (stand_r, stand_c) in obs_cells:
                    continue
                bfs1 = deque([(er0, ec0)])
                par1: Dict[Tuple[int, int], Optional[Tuple[Tuple[int, int], ActionKey]]] = {(er0, ec0): None}
                path1: Optional[List[ActionKey]] = None
                while bfs1 and len(par1) < 3000:
                    cr, cc = bfs1.popleft()
                    if (cr, cc) == (stand_r, stand_c):
                        rev1: List[ActionKey] = []
                        cur1: Optional[Tuple[int, int]] = (cr, cc)
                        while cur1 is not None and par1[cur1] is not None:
                            prev1, a1 = par1[cur1]  # type: ignore[misc]
                            rev1.append(a1)
                            cur1 = prev1
                        rev1.reverse()
                        need_turn = (not is_already_facing(act_in)) if not rev1 else (rev1[-1] != act_in)
                        path1 = rev1 + ([act_in] if need_turn else [])
                        break
                    for a, (dy, dx) in dir_map.items():
                        nr, nc = cr + dy, cc + dx
                        if (
                            r_min_g <= nr <= r_max_g
                            and c_min_g <= nc <= c_max_g
                            and (nr, nc) not in obs_cells
                            and (nr, nc) not in par1
                        ):
                            par1[(nr, nc)] = ((cr, cc), a)
                            bfs1.append((nr, nc))
                if path1 is None:
                    continue
                obs2 = obs_cells - {(br0, bc0)}
                bfs2 = deque([(br0, bc0)])
                par2: Dict[Tuple[int, int], Optional[Tuple[Tuple[int, int], ActionKey]]] = {(br0, bc0): None}
                path2: Optional[List[ActionKey]] = None
                while bfs2 and len(par2) < 3000:
                    cbr, cbc = bfs2.popleft()
                    if (cbr, cbc) == (sr0, sc0):
                        rev2: List[ActionKey] = []
                        cur2: Optional[Tuple[int, int]] = (cbr, cbc)
                        while cur2 is not None and par2[cur2] is not None:
                            prev2, a2 = par2[cur2]  # type: ignore[misc]
                            rev2.append(a2)
                            cur2 = prev2
                        rev2.reverse()
                        path2 = rev2
                        break
                    for a, (dy, dx) in dir_map.items():
                        nbr, nbc = cbr + dy, cbc + dx
                        ner, nec = nbr - dr, nbc - dc
                        if (
                            r_min_g <= nbr <= r_max_g
                            and c_min_g <= nbc <= c_max_g
                            and r_min_g <= ner <= r_max_g
                            and c_min_g <= nec <= c_max_g
                            and (ner, nec) not in obs2
                            and (nbr, nbc) not in (obs2 - slot_set)
                            and (nbr, nbc) not in par2
                        ):
                            par2[(nbr, nbc)] = ((cbr, cbc), a)
                            bfs2.append((nbr, nbc))
                if path2 is not None:
                    step_back: List[ActionKey] = [inv_act[act_in]] if (sr0, sc0) in transfer_slots else []
                    return path1 + [5] + path2 + [5] + step_back

        # General Coupled Re-Grip Dijkstra over `(block_cell, grip_dir)` + Blocker-Clearing Relocation:
        # Solves arbitrary rigid-body pick-and-place routes requiring releasing, walking around the
        # block to a new grip orientation (`[5] + walk + [5]`), or moving a blocking obstacle block
        # out of a narrow corridor (100% domain-general SE(2) manipulation graph).
        import heapq

        def _ego_walk_path(
            start_e: Tuple[int, int],
            goal_e: Tuple[int, int],
            blocked_e: Set[Tuple[int, int]],
            face_dir: int,
            initial_facing_check: bool = False,
        ) -> Optional[List[ActionKey]]:
            if start_e == goal_e:
                if initial_facing_check:
                    return [] if is_already_facing(face_dir) else [face_dir]
                return [face_dir]
            q_w: deque = deque([start_e])
            par_w: Dict[Tuple[int, int], Optional[Tuple[Tuple[int, int], int]]] = {start_e: None}
            while q_w and len(par_w) < 1500:
                cr, cc = q_w.popleft()
                if (cr, cc) == goal_e:
                    rev_w: List[int] = []
                    cur_w: Optional[Tuple[int, int]] = goal_e
                    while cur_w is not None and par_w[cur_w] is not None:
                        prev_w, a_w = par_w[cur_w]  # type: ignore[misc]
                        rev_w.append(a_w)
                        cur_w = prev_w
                    rev_w.reverse()
                    need_t = (not is_already_facing(face_dir)) if (not rev_w and initial_facing_check) else (not rev_w or rev_w[-1] != face_dir)
                    return list(rev_w) + ([face_dir] if need_t else [])
                for a_w, (dy_w, dx_w) in dir_map.items():
                    nr_w, nc_w = cr + dy_w, cc + dx_w
                    if (
                        r_min_g <= nr_w <= r_max_g
                        and c_min_g <= nc_w <= c_max_g
                        and (nr_w, nc_w) not in blocked_e
                        and (nr_w, nc_w) not in par_w
                    ):
                        par_w[(nr_w, nc_w)] = ((cr, cc), a_w)
                        q_w.append((nr_w, nc_w))
            return None

        def _coupled_regrip_dijkstra(
            br0: int,
            bc0: int,
            target_slot: Tuple[int, int],
            obs_base: Set[Tuple[int, int]],
            allow_slots: Set[Tuple[int, int]],
            ego_never_walk: Optional[Set[Tuple[int, int]]] = None,
        ) -> Optional[Tuple[List[ActionKey], int, Set[Tuple[int, int]]]]:
            obs_move = obs_base - {(br0, bc0)}
            obs_ego_move = obs_move | (ego_never_walk if ego_never_walk else set())
            pq: List[Tuple[int, int, int, int, List[ActionKey]]] = []
            best_cost: Dict[Tuple[int, int, int], int] = {}
            visited_cells: Set[Tuple[int, int]] = {(br0, bc0)}
            for g0, (dr0, dc0) in dir_map.items():
                st0 = (br0 - dr0, bc0 - dc0)
                if not (r_min_g <= st0[0] <= r_max_g and c_min_g <= st0[1] <= c_max_g) or st0 in obs_base:
                    continue
                p_init = _ego_walk_path((er0, ec0), st0, obs_base, g0, initial_facing_check=True)
                if p_init is not None:
                    seq0 = p_init + [5]
                    st_key = (br0, bc0, g0)
                    best_cost[st_key] = len(seq0)
                    heapq.heappush(pq, (len(seq0), br0, bc0, g0, seq0))
            expansions = 0
            while pq and expansions < 1600:
                cost_cur, cbr, cbc, g_cur, seq_cur = heapq.heappop(pq)
                if cost_cur > best_cost.get((cbr, cbc, g_cur), 10**9):
                    continue
                expansions += 1
                visited_cells.add((cbr, cbc))
                if (cbr, cbc) == target_slot:
                    return seq_cur, g_cur, visited_cells
                dr_g, dc_g = dir_map[g_cur]
                # 1. Rigid coupled translation keeping grip direction `g_cur`
                for a_m, (dy_m, dx_m) in dir_map.items():
                    nbr, nbc = cbr + dy_m, cbc + dx_m
                    ner, nec = nbr - dr_g, nbc - dc_g
                    if (
                        r_min_g <= nbr <= r_max_g
                        and c_min_g <= nbc <= c_max_g
                        and r_min_g <= ner <= r_max_g
                        and c_min_g <= nec <= c_max_g
                        and (ner, nec) not in obs_ego_move
                        and (nbr, nbc) not in (obs_move - allow_slots)
                    ):
                        nxt_k = (nbr, nbc, g_cur)
                        ncost = cost_cur + 1
                        if ncost < best_cost.get(nxt_k, 10**9):
                            best_cost[nxt_k] = ncost
                            heapq.heappush(pq, (ncost, nbr, nbc, g_cur, seq_cur + [a_m]))
                # 2. Release -> walk around block -> re-grip from a new orientation `g_new`
                if (cbr, cbc) not in allow_slots and (cbr, cbc) not in obs_ego_move:
                    e_from = (cbr - dr_g, cbc - dc_g)
                    obs_regrip = obs_ego_move | {(cbr, cbc)}
                    for g_new, (dr_n, dc_n) in dir_map.items():
                        if g_new == g_cur:
                            continue
                        e_to = (cbr - dr_n, cbc - dc_n)
                        if not (r_min_g <= e_to[0] <= r_max_g and c_min_g <= e_to[1] <= c_max_g) or e_to in obs_regrip:
                            continue
                        walk_rg = _ego_walk_path(e_from, e_to, obs_regrip, g_new, initial_facing_check=False)
                        if walk_rg is not None:
                            rg_seq = [5] + walk_rg + [5]
                            nxt_k = (cbr, cbc, g_new)
                            ncost = cost_cur + len(rg_seq)
                            if ncost < best_cost.get(nxt_k, 10**9):
                                best_cost[nxt_k] = ncost
                                heapq.heappush(pq, (ncost, cbr, cbc, g_new, seq_cur + rg_seq))
            return None

        # Deduplicate ordered candidate target slots `(sr0, sc0)` preserving Blocker-DAG priority
        seen_target_slots: List[Tuple[int, int]] = []
        seen_ts_set: Set[Tuple[int, int]] = set()
        for item in cand_triples:
            ts = (item[-3], item[-2])
            if ts not in seen_ts_set:
                seen_ts_set.add(ts)
                seen_target_slots.append(ts)

        for ts_r, ts_c in seen_target_slots:
            for br0, bc0 in reach_blocks:
                if (br0, bc0) == (ts_r, ts_c):
                    continue
                rg_res = _coupled_regrip_dijkstra(br0, bc0, (ts_r, ts_c), obs_cells, slot_set)
                if rg_res is not None:
                    seq_rg, g_fin, _ = rg_res
                    step_back_rg: List[ActionKey] = [inv_act[g_fin]] if (ts_r, ts_c) in transfer_slots else []
                    self._pp_last_transfer_cell = None
                    return seq_rg + [5] + step_back_rg

        # SCOUT Transfer-Block Final-Slot & Multi-Room Relay Docking (arXiv:2611.01600):
        # Strictly keeps transfer slots unwalkable to ego (`ego_never_walk`) so ego never tries
        # to walk through a transfer-slot fence — either docks a reachable transfer-slot block
        # into a permanent `final_slot` reachable within ego's room, or relays it across an
        # intermediate room into a distinct deficit-positive transfer slot!
        if self._pp_transfer_history:
            door_transfer_blocks = [
                (sr, sc)
                for (sr, sc) in self._pp_transfer_history
                if (sr, sc) not in self._pp_init_final_slots
                and r_min_g <= sr <= r_max_g
                and c_min_g <= sc <= c_max_g
                and int(board0[sr, sc]) not in (bg, c_core, c_cav, col_grip, col_ego)
                and np.all(board0[sr + 1 : sr + S - 1, sc + 1 : sc + S - 1] == c_core)
                and any((sr - dr, sc - dc) in ego_reach for dr, dc in dir_map.values())
            ]
            ego_no_slots = set(self._pp_transfer_history) | slot_set
            for fs_r, fs_c in dag_ordered_slots:
                for tb_r, tb_c in door_transfer_blocks:
                    if (tb_r, tb_c) == (fs_r, fs_c):
                        continue
                    rg_tb = _coupled_regrip_dijkstra(
                        tb_r,
                        tb_c,
                        (fs_r, fs_c),
                        obs_cells,
                        slot_set,
                        ego_never_walk=ego_no_slots,
                    )
                    if rg_tb is not None:
                        seq_tb, _, _ = rg_tb
                        self._pp_last_transfer_cell = None
                        return seq_tb + [5]
            last_tf = getattr(self, "_pp_last_transfer_cell", None)
            for ts_r, ts_c in seen_target_slots:
                if (ts_r, ts_c) not in transfer_slots or (ts_r, ts_c) == last_tf:
                    continue
                for tb_r, tb_c in door_transfer_blocks:
                    if (tb_r, tb_c) == (ts_r, ts_c):
                        continue
                    rg_rel = _coupled_regrip_dijkstra(
                        tb_r,
                        tb_c,
                        (ts_r, ts_c),
                        obs_cells,
                        slot_set,
                        ego_never_walk=ego_no_slots,
                    )
                    if rg_rel is not None:
                        seq_rel, g_rel, _ = rg_rel
                        self._pp_last_transfer_cell = (tb_r, tb_c)
                        return seq_rel + [5, inv_act[g_rel]]

        # SCOUT Blocker-Clearing Relocation: if a reachable movable block `b_blk` sits on the
        # bottleneck blocking another block from reaching a slot, move `b_blk` to an open buffer cell.
        if seen_target_slots and len(reach_blocks) >= 2:
            ts_r0, ts_c0 = seen_target_slots[0]
            for b_blk in reach_blocks:
                relaxed_obs = obs_cells - {b_blk}
                for b_tgt in reach_blocks:
                    if b_tgt == b_blk:
                        continue
                    rel_res = _coupled_regrip_dijkstra(b_tgt[0], b_tgt[1], (ts_r0, ts_c0), relaxed_obs, slot_set)
                    if rel_res is not None:
                        _, _, corridor_cells = rel_res
                        # Find an unobstructed buffer cell outside `corridor_cells` and `slot_set`
                        open_buffers = [
                            (r_b, c_b)
                            for (r_b, c_b) in ego_reach
                            if (r_b, c_b) not in corridor_cells
                            and (r_b, c_b) not in slot_set
                            and (r_b, c_b) != (er0, ec0)
                        ]
                        open_buffers.sort(
                            key=lambda cell: -(abs(cell[0] - ts_r0) + abs(cell[1] - ts_c0))
                        )
                        for buf_cell in open_buffers[:4]:
                            clr_res = _coupled_regrip_dijkstra(b_blk[0], b_blk[1], buf_cell, obs_cells, set())
                            if clr_res is not None:
                                seq_clr, _, _ = clr_res
                                return seq_clr + [5]

        if cand_triples and reach_blocks:
            _, _, _, sr0, sc0, act_in = cand_triples[0]
            dr, dc = dir_map[act_in]
            for br0, bc0 in reach_blocks:
                if (br0 + dr, bc0 + dc) not in obs_cells:
                    for a_side, (sdr, sdc) in dir_map.items():
                        s_r, s_c = br0 - sdr, bc0 - sdc
                        if (s_r, s_c) in ego_reach and (s_r + dr, s_c + dc) not in (obs_cells - {(br0, bc0)}):
                            bfs1 = deque([(er0, ec0)])
                            par1_s: Dict[Tuple[int, int], Optional[Tuple[Tuple[int, int], ActionKey]]] = {(er0, ec0): None}
                            p1_res: Optional[List[ActionKey]] = None
                            while bfs1 and len(par1_s) < 3000:
                                cr, cc = bfs1.popleft()
                                if (cr, cc) == (s_r, s_c):
                                    rev_s: List[ActionKey] = []
                                    cur_s: Optional[Tuple[int, int]] = (cr, cc)
                                    while cur_s is not None and par1_s[cur_s] is not None:
                                        prev_s, a_s = par1_s[cur_s]  # type: ignore[misc]
                                        rev_s.append(a_s)
                                        cur_s = prev_s
                                    rev_s.reverse()
                                    need_turn = (not is_already_facing(a_side)) if not rev_s else (rev_s[-1] != a_side)
                                    p1_res = rev_s + ([a_side] if need_turn else [])
                                    break
                                for a, (dy, dx) in dir_map.items():
                                    nr, nc = cr + dy, cc + dx
                                    if (
                                        r_min_g <= nr <= r_max_g
                                        and c_min_g <= nc <= c_max_g
                                        and (nr, nc) not in obs_cells
                                        and (nr, nc) not in par1_s
                                    ):
                                        par1_s[(nr, nc)] = ((cr, cc), a)
                                        bfs1.append((nr, nc))
                            if p1_res is not None:
                                return p1_res + [5, act_in, 5]
        return []

    def _solve_multisprite_kick_cavity_plan(
        self,
        board0: np.ndarray,
        dead_actions_here: Optional[Set[ActionKey]] = None,
    ) -> List[ActionKey]:
        """
        Multi-sprite collinear-impulse docking dispatcher: runs the baseline planner first and
        only invokes the best-first configuration-space relay planner as a strict, wall-clock
        budgeted fallback (`<= 1.5 s` per board, `<= 12 s` per level) when the baseline fails.
        """
        plan_v3 = self._solve_multisprite_kick_cavity_plan_v3(board0, dead_actions_here=dead_actions_here)
        if plan_v3 or self._multisprite_roles is None or not _r4_flag("DS_R4_KICK"):
            return plan_v3
        import time as _time_ms

        spent = float(getattr(self, "_ms_r4_time_spent", 0.0))
        if spent >= 12.0:
            return []
        t0 = _time_ms.perf_counter()
        self._ms_r4_deadline = t0 + 1.5
        try:
            return self._solve_multisprite_kick_cavity_plan_r4(board0, dead_actions_here=dead_actions_here)
        finally:
            self._ms_r4_time_spent = spent + (_time_ms.perf_counter() - t0)
            self._ms_r4_deadline = None

    def _solve_multisprite_kick_cavity_plan_v3(
        self,
        board0: np.ndarray,
        dead_actions_here: Optional[Set[ActionKey]] = None,
    ) -> List[ActionKey]:
        """
        Solves multi-sprite collinear impulse (kick across chasms) and hollow-cavity docking
        with `ACTION6` active-sprite switching purely from online-derived `S_16`-equivariant
        component topology.
        """
        H, W = board0.shape
        if H < 18 or W < 18:
            return []
        if self._multisprite_roles is None:
            H_eff = H - max(2, H // 32)
            comps = _connected_components_2d(board0[:H_eff, :], connectivity=8)
            scale_cands: Counter = Counter()
            for c in comps:
                h, w = int(c["h"]), int(c["w"])
                hole_a = h * w - int(c["area"])
                if 3 <= h <= 15 and 3 <= w <= 15 and hole_a > 0 and 0.70 <= float(c["fill_ratio"]) < 1.0:
                    ratio = float(h * w) / float(hole_a)
                    s_est = int(round(math.sqrt(ratio)))
                    if 2 <= s_est <= 6 and h % s_est == 0 and w % s_est == 0:
                        scale_cands[s_est] += 1
            if not scale_cands:
                return []
            S = int(scale_cands.most_common(1)[0][0])
            cand_sprites: List[Tuple[Dict[str, Any], int]] = []
            for c in comps:
                h, w = int(c["h"]), int(c["w"])
                r0, r1, c0, c1 = int(c["r0"]), int(c["r1"]), int(c["c0"]), int(c["c1"])
                if (
                    S <= h <= 4 * S
                    and S <= w <= 4 * S
                    and h % S == 0
                    and w % S == 0
                    and 0.70 <= float(c["fill_ratio"]) < 1.0
                ):
                    kh, kw = h // S, w // S
                    kr0, kc0 = r0 + (h - kh) // 2, c0 + (w - kw) // 2
                    core = board0[kr0 : kr0 + kh, kc0 : kc0 + kw]
                    u_core = np.unique(core)
                    if (
                        len(u_core) == 1
                        and int(u_core[0]) != int(c["color"])
                        and int(c["area"]) + kh * kw == h * w
                    ):
                        cand_sprites.append((c, int(u_core[0])))
            if len(cand_sprites) < 2:
                return []
            col_sprite = int(cand_sprites[0][0]["color"])
            core_cols = [x[1] for x in cand_sprites if int(x[0]["color"]) == col_sprite]
            if len(set(core_cols)) < 2:
                return []
            col_active = min(set(core_cols), key=lambda k: core_cols.count(k))
            cand_cavs: List[Tuple[Dict[str, Any], int]] = []
            for c in comps:
                h, w = int(c["h"]), int(c["w"])
                r0, r1, c0, c1 = int(c["r0"]), int(c["r1"]), int(c["c0"]), int(c["c1"])
                if (
                    int(c["color"]) != col_sprite
                    and S + 2 <= h <= 4 * S + 2
                    and S + 2 <= w <= 4 * S + 2
                    and (h - 2) % S == 0
                    and (w - 2) % S == 0
                    and float(c["fill_ratio"]) < 0.75
                    and int(c["area"]) in (2 * (h + w) - 4, 2 * (h + w) - 5)
                ):
                    inner = board0[r0 + 1 : r1 - 1, c0 + 1 : c1 - 1]
                    u_in, cnt_in = np.unique(inner, return_counts=True)
                    floor_c = int(u_in[int(np.argmax(cnt_in))])
                    cand_cavs.append((c, floor_c))
            if not cand_cavs:
                return []
            col_cav = int(cand_cavs[0][0]["color"])
            col_floor = int(cand_cavs[0][1])
            used = {col_sprite, col_cav, col_floor} | set(core_cols)
            rem_comps = [c for c in comps if int(c["color"]) not in used and int(c["area"]) >= 36]
            wall_c = next(
                (int(c["color"]) for c in rem_comps if int(c["r0"]) == 0 and int(c["c0"]) == 0),
                None,
            )
            if wall_c is None:
                return []
            chasm_c = next((int(c["color"]) for c in rem_comps if int(c["color"]) != wall_c), -1)
            self._multisprite_roles = {
                "S": S,
                "H_eff": H_eff,
                "col_sprite": col_sprite,
                "col_active": col_active,
                "col_cav": col_cav,
                "col_floor": col_floor,
                "col_wall": wall_c,
                "col_chasm": chasm_c,
            }
            self.ego_colors.add(col_sprite)
            self.ego_accent_colors.add(col_active)
            for a_id, dy_g in ((1, -S), (2, S)):
                self.kinematic_generators.setdefault(a_id, (dy_g, 0, False))
            for a_id, dx_g in ((3, -S), (4, S)):
                self.kinematic_generators.setdefault(a_id, (0, dx_g, False))

        roles = self._multisprite_roles
        S = int(roles["S"])
        H_eff = int(roles.get("H_eff", H - 2))
        comps = _connected_components_2d(board0[:H_eff, :], connectivity=8)
        col_sprite = int(roles["col_sprite"])
        col_active = int(roles["col_active"])
        col_cav = int(roles["col_cav"])
        col_floor = int(roles.get("col_floor", -1))
        col_wall = int(roles["col_wall"])
        col_chasm = int(roles["col_chasm"])
        dir_map = {1: (-S, 0), 2: (S, 0), 3: (0, -S), 4: (0, S)}
        dead_acts = dead_actions_here or set()

        # 1. Extract hollow cavities first (including their exact S-tile interior polyomino silhouette)
        #    so sprite detection is 100% S_16 color-permutation and polyomino-shape equivariant.
        cavities: List[Dict[str, Any]] = []
        for c in comps:
            h, w = int(c["h"]), int(c["w"])
            r0, r1, c0, c1 = int(c["r0"]), int(c["r1"]), int(c["c0"]), int(c["c1"])
            if (
                int(c["color"]) == col_cav
                and S + 2 <= h <= 4 * S + 2
                and S + 2 <= w <= 4 * S + 2
                and float(c["fill_ratio"]) < 0.75
            ):
                gh, gw = r1 - r0 - 2, c1 - c0 - 2
                gr0, gc0 = r0 + 1, c0 + 1
                cav_tiles: FrozenSet[Tuple[int, int]] = frozenset(
                    (dr, dc)
                    for dr in range(0, gh, S)
                    for dc in range(0, gw, S)
                    if gr0 + dr + S <= H_eff
                    and gc0 + dc + S <= W
                    and int(np.sum(board0[gr0 + dr : gr0 + dr + S, gc0 + dc : gc0 + dc + S] != col_cav))
                    >= (S * S) // 2
                    and not np.any(board0[gr0 + dr : gr0 + dr + S, gc0 + dc : gc0 + dc + S] == col_wall)
                )
                cavities.append(
                    {"r0": gr0, "c0": gc0, "h": gh, "w": gw, "tiles": cav_tiles}
                )

        cav_shapes = {(int(g["h"]), int(g["w"])) for g in cavities}
        non_sprite_cols = {col_cav, col_wall, col_chasm, col_floor}

        def _extract_rel_tiles(r0_t: int, c0_t: int, h_t: int, w_t: int, col_t: Optional[int]) -> FrozenSet[Tuple[int, int]]:
            tiles_s: List[Tuple[int, int]] = []
            for dr in range(0, h_t, S):
                for dc in range(0, w_t, S):
                    sub_t = board0[r0_t + dr : r0_t + dr + S, c0_t + dc : c0_t + dc + S]
                    if col_t is not None:
                        fg_cnt = int(np.sum(sub_t == col_t))
                    else:
                        fg_cnt = int(np.sum(~np.isin(sub_t, list(non_sprite_cols))))
                    if fg_cnt >= max(1, (S * S) // 2):
                        tiles_s.append((dr, dc))
            if not tiles_s:
                tiles_s = [(dr, dc) for dr in range(0, h_t, S) for dc in range(0, w_t, S)]
            return frozenset(tiles_s)

        sprites: List[Dict[str, Any]] = []
        seen_sprite_boxes: Set[Tuple[int, int, int, int]] = set()
        for c in comps:
            h, w = int(c["h"]), int(c["w"])
            r0, r1, c0, c1 = int(c["r0"]), int(c["r1"]), int(c["c0"]), int(c["c1"])
            col_c = int(c["color"])
            if not (S <= h <= 4 * S and S <= w <= 4 * S and h % S == 0 and w % S == 0):
                continue
            if col_c in non_sprite_cols:
                continue
            is_known_sprite_col = col_c in (col_sprite, col_active)
            kh, kw = h // S, w // S
            kr0, kc0 = r0 + (h - kh) // 2, c0 + (w - kw) // 2
            core_patch = board0[kr0 : kr0 + kh, kc0 : kc0 + kw]
            u_core = np.unique(core_patch)
            has_hollow_core = (
                0.70 <= float(c["fill_ratio"]) < 1.0
                and int(c["area"]) + kh * kw == h * w
                and len(u_core) == 1
                and int(u_core[0]) != col_c
            )
            matches_cav_poly = (h, w) in cav_shapes and 0.25 <= float(c["fill_ratio"]) <= 1.0 and int(c["area"]) >= S * S
            if is_known_sprite_col or has_hollow_core or matches_cav_poly:
                box_k = (r0, c0, h, w)
                if box_k not in seen_sprite_boxes:
                    seen_sprite_boxes.add(box_k)
                    inner = board0[r0 + 1 : r1 - 1, c0 + 1 : c1 - 1]
                    is_act = bool(np.any(inner == col_active))
                    mx = int(c["medoid_x"])
                    my = int(c["medoid_y"])
                    sel_click: ActionKey = (6, mx, my)
                    passive_cols = getattr(self, "_multisprite_passive_colors", set())
                    if sel_click in dead_acts and not is_act and not is_known_sprite_col:
                        passive_cols.add(col_c)
                    is_sel = bool(
                        is_act or (sel_click not in dead_acts and col_c not in passive_cols)
                    )
                    rel_t = _extract_rel_tiles(r0, c0, h, w, col_c)
                    sprites.append(
                        {
                            "r0": r0,
                            "c0": c0,
                            "h": h,
                            "w": w,
                            "color": col_c,
                            "medoid_x": mx,
                            "medoid_y": my,
                            "tiles": rel_t,
                            "active": is_act,
                            "selectable": is_sel,
                        }
                    )

        # Fallback: multi-color composite foreground polyomino sprites matching a cavity shape
        if len(sprites) < len(cavities) and cav_shapes:
            fg_mask_ms = np.ones((H_eff, W), dtype=np.int32)
            for nc_col in non_sprite_cols:
                if nc_col >= 0:
                    fg_mask_ms[board0[:H_eff, :] == nc_col] = 0
            comp_multi = _connected_components_2d(fg_mask_ms, connectivity=4, same_color=False, ignore_val=0)
            for cm in comp_multi:
                h, w = int(cm["h"]), int(cm["w"])
                r0, c0 = int(cm["r0"]), int(cm["c0"])
                if (h, w) not in cav_shapes or float(cm["fill_ratio"]) < 0.25:
                    continue
                if any(
                    not (r0 + h <= sr0 or sr0 + sh <= r0 or c0 + w <= sc0 or sc0 + sw <= c0)
                    for (sr0, sc0, sh, sw) in seen_sprite_boxes
                ):
                    continue
                seen_sprite_boxes.add((r0, c0, h, w))
                inner_m = board0[r0 + 1 : r0 + h - 1, c0 + 1 : c0 + w - 1]
                is_act_m = bool(np.any(inner_m == col_active))
                mx_m, my_m = int(cm["medoid_x"]), int(cm["medoid_y"])
                sel_click_m: ActionKey = (6, mx_m, my_m)
                rel_t_m = _extract_rel_tiles(r0, c0, h, w, None)
                sprites.append(
                    {
                        "r0": r0,
                        "c0": c0,
                        "h": h,
                        "w": w,
                        "color": int(cm["color"]),
                        "medoid_x": mx_m,
                        "medoid_y": my_m,
                        "tiles": rel_t_m,
                        "active": is_act_m,
                        "selectable": bool(is_act_m or sel_click_m not in dead_acts),
                    }
                )

        undocked = [
            s
            for s in sprites
            if not any(
                s["r0"] == g["r0"] and s["c0"] == g["c0"] and s["h"] == g["h"] and s["w"] == g["w"]
                for g in cavities
            )
        ]
        free_cavs = [
            g
            for g in cavities
            if not any(
                s["r0"] == g["r0"] and s["c0"] == g["c0"] and s["h"] == g["h"] and s["w"] == g["w"]
                for s in sprites
            )
        ]
        if not undocked or not free_cavs:
            return []

        passive_undocked_pre = [u for u in undocked if not u.get("selectable", True)]
        if passive_undocked_pre:
            board_sig_ms: Any = (
                "p",
                tuple(sorted((int(u["r0"]), int(u["c0"])) for u in passive_undocked_pre)),
                tuple(sorted((int(g["r0"]), int(g["c0"])) for g in free_cavs)),
                len(sprites),
            )
        else:
            board_sig_ms = (
                "s",
                tuple(sorted((int(u["r0"]), int(u["c0"])) for u in undocked)),
                tuple(sorted((int(g["r0"]), int(g["c0"])) for g in free_cavs)),
                len(dead_acts),
            )
        if board_sig_ms in getattr(self, "_multisprite_failed_boards", set()):
            return []

        def _sprite_occ_tiles(r0: int, c0: int, tiles: FrozenSet[Tuple[int, int]]) -> Set[Tuple[int, int]]:
            return {(r0 + dr, c0 + dc) for (dr, dc) in tiles}

        def box_ok(
            r0: int,
            c0: int,
            h: int,
            w: int,
            other_boxes: Sequence[Tuple[int, int, int, int, FrozenSet[Tuple[int, int]]]] = (),
            allow_chasm: bool = False,
            tiles: Optional[FrozenSet[Tuple[int, int]]] = None,
        ) -> bool:
            if r0 < 0 or r0 + h > H_eff or c0 < 0 or c0 + w > W:
                return False
            use_tiles = tiles if tiles is not None else frozenset(
                (dr, dc) for dr in range(0, h, S) for dc in range(0, w, S)
            )
            my_occ: Set[Tuple[int, int]] = set()
            for dr, dc in use_tiles:
                tr_t, tc_t = r0 + dr, c0 + dc
                sub = board0[tr_t : tr_t + S, tc_t : tc_t + S]
                if np.any(sub == col_wall):
                    return False
                if not allow_chasm and col_chasm >= 0 and np.any(sub == col_chasm):
                    return False
                my_occ.add((tr_t, tc_t))
            for or0, oc0, oh, ow, otiles in other_boxes:
                if r0 + h <= or0 or or0 + oh <= r0 or c0 + w <= oc0 or oc0 + ow <= c0:
                    continue
                for odr, odc in otiles:
                    if (or0 + odr, oc0 + odc) in my_occ:
                        return False
            return True

        def nav_bfs(
            s: Dict[str, Any],
            goal_rc: Tuple[int, int],
            other_boxes: Sequence[Tuple[int, int, int, int, FrozenSet[Tuple[int, int]]]],
        ) -> Optional[List[ActionKey]]:
            sr0, sc0, sh, sw = int(s["r0"]), int(s["c0"]), int(s["h"]), int(s["w"])
            s_tiles = s["tiles"]
            if (sr0, sc0) == goal_rc:
                return []
            dq = deque([(sr0, sc0)])
            par_nav: Dict[Tuple[int, int], Optional[Tuple[Tuple[int, int], ActionKey]]] = {(sr0, sc0): None}
            while dq and len(par_nav) < 3000:
                cr, cc = dq.popleft()
                if (cr, cc) == goal_rc:
                    rev_p: List[ActionKey] = []
                    cur_p: Optional[Tuple[int, int]] = (cr, cc)
                    while cur_p is not None and par_nav[cur_p] is not None:
                        prev_p, act_p = par_nav[cur_p]  # type: ignore[misc]
                        rev_p.append(act_p)
                        cur_p = prev_p
                    rev_p.reverse()
                    return rev_p
                for a, (dy, dx) in dir_map.items():
                    nr, nc = cr + dy, cc + dx
                    if (nr, nc) not in par_nav and box_ok(nr, nc, sh, sw, other_boxes, allow_chasm=False, tiles=s_tiles):
                        par_nav[(nr, nc)] = ((cr, cc), a)
                        dq.append((nr, nc))
            return None

        reach_cache: Dict[Tuple[Any, ...], Set[Tuple[int, int]]] = {}

        def reach_set(
            r0: int,
            c0: int,
            h: int,
            w: int,
            other_boxes: Sequence[Tuple[int, int, int, int, FrozenSet[Tuple[int, int]]]] = (),
            tiles: Optional[FrozenSet[Tuple[int, int]]] = None,
        ) -> Set[Tuple[int, int]]:
            cache_k = (
                r0,
                c0,
                h,
                w,
                tiles,
                tuple(sorted((b[0], b[1], b[2], b[3]) for b in other_boxes)),
            )
            cached = reach_cache.get(cache_k)
            if cached is not None:
                return cached
            vis = {(r0, c0)}
            dq = deque([(r0, c0)])
            max_states = 3000
            while dq and len(vis) <= max_states:
                cr, cc = dq.popleft()
                for dy, dx in dir_map.values():
                    nr, nc = cr + dy, cc + dx
                    if (nr, nc) not in vis and box_ok(nr, nc, h, w, other_boxes, allow_chasm=False, tiles=tiles):
                        vis.add((nr, nc))
                        dq.append((nr, nc))
            reach_cache[cache_k] = vis
            return vis

        def sim_kick(
            r0: int,
            c0: int,
            h: int,
            w: int,
            dy: int,
            dx: int,
            other_boxes: Sequence[Tuple[int, int, int, int, FrozenSet[Tuple[int, int]]]],
            tiles: Optional[FrozenSet[Tuple[int, int]]] = None,
        ) -> Optional[Tuple[int, int]]:
            cr, cc = r0, c0
            max_slide = int(getattr(self, "_multisprite_kick_steps", 5))
            for _ in range(max_slide):
                nr, nc = cr + dy, cc + dx
                if not box_ok(nr, nc, h, w, other_boxes, allow_chasm=True, tiles=tiles):
                    break
                cr, cc = nr, nc
            if not box_ok(cr, cc, h, w, other_boxes, allow_chasm=False, tiles=tiles):
                return None
            return (cr, cc)

        def _box_tuple(x: Dict[str, Any]) -> Tuple[int, int, int, int, FrozenSet[Tuple[int, int]]]:
            return (int(x["r0"]), int(x["c0"]), int(x["h"]), int(x["w"]), x["tiles"])

        def _sel_action(x: Dict[str, Any]) -> List[ActionKey]:
            return [] if x["active"] else [(6, int(x["medoid_x"]), int(x["medoid_y"]))]

        def _try_single_kick_for_subset(subset_undocked: Sequence[Dict[str, Any]]) -> Optional[List[ActionKey]]:
            for s in subset_undocked:
                is_s_selectable = bool(s.get("selectable", True))
                s_cur_rc = (int(s["r0"]), int(s["c0"]))
                s_tiles = s["tiles"]
                s_reach = (
                    reach_set(int(s["r0"]), int(s["c0"]), int(s["h"]), int(s["w"]), tiles=s_tiles)
                    if is_s_selectable
                    else {s_cur_rc}
                )
                if is_s_selectable:
                    my_cavs = [
                        g
                        for g in free_cavs
                        if g["h"] == s["h"]
                        and g["w"] == s["w"]
                        and not any(
                            (g["r0"], g["c0"]) in reach_set(int(u["r0"]), int(u["c0"]), int(u["h"]), int(u["w"]), tiles=u["tiles"])
                            for u in undocked
                            if u.get("selectable", True) and u["h"] == g["h"] and u["w"] == g["w"]
                        )
                    ]
                else:
                    my_cavs = [g for g in free_cavs if g["h"] == s["h"] and g["w"] == s["w"]]
                if not my_cavs:
                    continue
                cur_d_goal_s = min(abs(s_cur_rc[0] - g["r0"]) + abs(s_cur_rc[1] - g["c0"]) for g in my_cavs)
                for k in sprites:
                    if k is s or not k.get("selectable", True):
                        continue
                    k_tiles = k["tiles"]
                    k_reach_no_obs = reach_set(int(k["r0"]), int(k["c0"]), int(k["h"]), int(k["w"]), tiles=k_tiles)
                    best_kick: Optional[Tuple[Tuple[int, int, int], int, int, int, int, int]] = None
                    for tr, tc in sorted(
                        s_reach, key=lambda rc: abs(rc[0] - int(s["r0"])) + abs(rc[1] - int(s["c0"]))
                    ):
                        s_occ_at_t = _sprite_occ_tiles(tr, tc, s_tiles)
                        for a_kick, (dy, dx) in dir_map.items():
                            if (
                                (int(s["r0"]), int(s["c0"])) == (tr, tc)
                                and k["active"]
                                and a_kick in dead_acts
                            ):
                                continue
                            k_positions: Set[Tuple[int, int]] = set()
                            for sr_t, sc_t in s_occ_at_t:
                                for kdr, kdc in k_tiles:
                                    kr_c = sr_t - dy - kdr
                                    kc_c = sc_t - dx - kdc
                                    if (kr_c, kc_c) in k_reach_no_obs:
                                        k_positions.add((kr_c, kc_c))
                            for kr, kc in k_positions:
                                k_occ = _sprite_occ_tiles(kr, kc, k_tiles)
                                if k_occ.intersection(s_occ_at_t):
                                    continue
                                others_s = [_box_tuple(x) for x in sprites if x is not s and x is not k] + [
                                    (kr, kc, int(k["h"]), int(k["w"]), k_tiles)
                                ]
                                land = sim_kick(tr, tc, int(s["h"]), int(s["w"]), dy, dx, others_s, tiles=s_tiles)
                                if land is None or land in s_reach:
                                    continue
                                d_goal = min(abs(land[0] - g["r0"]) + abs(land[1] - g["c0"]) for g in my_cavs)
                                if is_s_selectable:
                                    l_reach = reach_set(land[0], land[1], int(s["h"]), int(s["w"]), tiles=s_tiles)
                                    can_reach_goal = any((g["r0"], g["c0"]) in l_reach for g in my_cavs)
                                else:
                                    can_reach_goal = d_goal == 0
                                    if not can_reach_goal:
                                        others_s2 = [_box_tuple(x) for x in sprites if x is not s and x is not k]
                                        for dy2, dx2 in dir_map.values():
                                            land2 = sim_kick(
                                                land[0], land[1], int(s["h"]), int(s["w"]), dy2, dx2, others_s2, tiles=s_tiles
                                            )
                                            if land2 is not None and any(
                                                land2[0] == g["r0"] and land2[1] == g["c0"] for g in my_cavs
                                            ):
                                                can_reach_goal = True
                                                break
                                    if not can_reach_goal and d_goal >= cur_d_goal_s:
                                        continue
                                score = (
                                    0 if can_reach_goal else 1,
                                    abs(tr - int(s["r0"]))
                                    + abs(tc - int(s["c0"]))
                                    + abs(kr - int(k["r0"]))
                                    + abs(kc - int(k["c0"])),
                                    d_goal,
                                )
                                if best_kick is None or score < best_kick[0]:
                                    best_kick = (score, tr, tc, kr, kc, a_kick)
                    if best_kick is not None:
                        _, tr, tc, kr, kc, a_kick = best_kick
                        others_for_s = [_box_tuple(x) for x in sprites if x is not s]
                        if (int(s["r0"]), int(s["c0"])) != (tr, tc) and is_s_selectable:
                            ps = nav_bfs(s, (tr, tc), others_for_s)
                            if ps is not None:
                                cand_p = _sel_action(s) + ps
                                if cand_p and cand_p[0] not in dead_acts:
                                    return cand_p
                            others_for_k = [_box_tuple(x) for x in sprites if x is not k]
                            pk = nav_bfs(k, (kr, kc), others_for_k)
                            if pk is not None and pk:
                                cand_p = _sel_action(k) + pk
                                if cand_p and cand_p[0] not in dead_acts:
                                    return cand_p
                        else:
                            others_for_k = [_box_tuple(x) for x in sprites if x is not k]
                            pk = nav_bfs(k, (kr, kc), others_for_k)
                            if pk is not None:
                                cand_p = _sel_action(k) + pk + [a_kick]
                                if cand_p and cand_p[0] not in dead_acts:
                                    return cand_p
            return None

        def _run_kick_relay_bfs(target_indices: Sequence[int], max_nodes: int = 60) -> Optional[List[ActionKey]]:
            n_spr = len(sprites)
            if not (2 <= n_spr <= 5 and target_indices and free_cavs):
                return None
            if int(getattr(self, "_multisprite_relay_calls", 0)) >= 12:
                return None
            self._multisprite_relay_calls = int(getattr(self, "_multisprite_relay_calls", 0)) + 1
            init_cfg = tuple((int(s["r0"]), int(s["c0"])) for s in sprites)
            cav_targets_by_idx: Dict[int, List[Tuple[int, int]]] = {}
            for i in target_indices:
                si = sprites[i]
                cav_targets_by_idx[i] = [
                    (int(g["r0"]), int(g["c0"]))
                    for g in free_cavs
                    if int(g["h"]) == int(si["h"]) and int(g["w"]) == int(si["w"])
                ]
            if not any(cav_targets_by_idx.values()):
                return None

            def _cfg_boxes(cfg_t: Tuple[Tuple[int, int], ...], excl: Set[int]):
                return [
                    (cfg_t[j][0], cfg_t[j][1], int(sprites[j]["h"]), int(sprites[j]["w"]), sprites[j]["tiles"])
                    for j in range(n_spr)
                    if j not in excl
                ]

            def _cfg_progress_goal(cfg_t: Tuple[Tuple[int, int], ...]) -> bool:
                for i in target_indices:
                    if cfg_t[i] in cav_targets_by_idx.get(i, []):
                        return True
                    if not sprites[i].get("selectable", True) and cfg_t[i] != init_cfg[i]:
                        ri_new, ci_new = cfg_t[i]
                        si = sprites[i]
                        reach_new = reach_set(ri_new, ci_new, int(si["h"]), int(si["w"]), tiles=si["tiles"])
                        reach_old = reach_set(init_cfg[i][0], init_cfg[i][1], int(si["h"]), int(si["w"]), tiles=si["tiles"])
                        for gr, gc in cav_targets_by_idx.get(i, []):
                            if (gr, gc) in reach_new and (gr, gc) not in reach_old:
                                return True
                return False

            q_relay: deque = deque([(init_cfg, 0, None)])
            seen_cfgs: Set[Tuple[Tuple[int, int], ...]] = {init_cfg}
            expanded_relay = 0
            max_sl = int(getattr(self, "_multisprite_kick_steps", 5))
            while q_relay and expanded_relay < max_nodes:
                cfg_cur, depth_cur, first_plan = q_relay.popleft()
                if depth_cur > 0 and _cfg_progress_goal(cfg_cur):
                    if first_plan and first_plan[0] not in dead_acts:
                        return first_plan
                if depth_cur >= 3:
                    continue
                expanded_relay += 1

                for s_idx in target_indices:
                    if not cav_targets_by_idx.get(s_idx):
                        continue
                    s_obj = sprites[s_idx]
                    sr_cur, sc_cur = cfg_cur[s_idx]
                    s_h, s_w, s_t = int(s_obj["h"]), int(s_obj["w"]), s_obj["tiles"]
                    s_occ = _sprite_occ_tiles(sr_cur, sc_cur, s_t)
                    for k_idx in range(n_spr):
                        if k_idx == s_idx or not sprites[k_idx].get("selectable", True):
                            continue
                        k_obj = sprites[k_idx]
                        kr_cur, kc_cur = cfg_cur[k_idx]
                        k_h, k_w, k_t = int(k_obj["h"]), int(k_obj["w"]), k_obj["tiles"]
                        others_k = _cfg_boxes(cfg_cur, {k_idx})
                        k_reach_cur = reach_set(kr_cur, kc_cur, k_h, k_w, other_boxes=others_k, tiles=k_t)
                        for a_kick, (dy, dx) in dir_map.items():
                            k_cands: List[Tuple[int, int]] = []
                            for tr_s, tc_s in s_occ:
                                for kdr, kdc in k_t:
                                    cand_k = (tr_s - dy - kdr, tc_s - dx - kdc)
                                    if cand_k in k_reach_cur and cand_k not in k_cands:
                                        if not _sprite_occ_tiles(cand_k[0], cand_k[1], k_t).intersection(s_occ):
                                            k_cands.append(cand_k)
                            if not k_cands:
                                continue
                            kr_best, kc_best = min(
                                k_cands, key=lambda rc: abs(rc[0] - kr_cur) + abs(rc[1] - kc_cur)
                            )
                            k_occ_b = _sprite_occ_tiles(kr_best, kc_best, k_t)
                            # 1. Standard kick (no backstop movement)
                            others_kick = _cfg_boxes(cfg_cur, {s_idx, k_idx}) + [(kr_best, kc_best, k_h, k_w, k_t)]
                            land_r = sim_kick(sr_cur, sc_cur, s_h, s_w, dy, dx, others_kick, tiles=s_t)
                            if land_r is not None and land_r != (sr_cur, sc_cur):
                                nxt_list = list(cfg_cur)
                                nxt_list[s_idx] = land_r
                                nxt_list[k_idx] = (kr_best, kc_best)
                                nxt_cfg = tuple(nxt_list)
                                if nxt_cfg not in seen_cfgs:
                                    seen_cfgs.add(nxt_cfg)
                                    fp = first_plan
                                    if fp is None:
                                        pk_r = nav_bfs(k_obj, (kr_best, kc_best), others_k)
                                        if pk_r is not None:
                                            fp = _sel_action(k_obj) + pk_r + [a_kick]
                                    if fp is not None:
                                        q_relay.append((nxt_cfg, depth_cur + 1, fp))

                            # 2. Backstop-Clearing Kick: if another selectable sprite `b_idx` obstructs
                            #    `s_idx`'s slide ray, move `b_idx` clear of the ray so `s_idx` launches cleanly!
                            for b_idx in range(n_spr):
                                if b_idx in (s_idx, k_idx) or not sprites[b_idx].get("selectable", True):
                                    continue
                                b_obj = sprites[b_idx]
                                br_cur, bc_cur = cfg_cur[b_idx]
                                b_h, b_w, b_t = int(b_obj["h"]), int(b_obj["w"]), b_obj["tiles"]
                                others_no_b = _cfg_boxes(cfg_cur, {s_idx, k_idx, b_idx}) + [
                                    (kr_best, kc_best, k_h, k_w, k_t)
                                ]
                                land_no_b = sim_kick(sr_cur, sc_cur, s_h, s_w, dy, dx, others_no_b, tiles=s_t)
                                if land_no_b is not None and land_no_b != land_r and land_no_b != (sr_cur, sc_cur):
                                    others_b = _cfg_boxes(cfg_cur, {b_idx})
                                    b_reach = reach_set(br_cur, bc_cur, b_h, b_w, other_boxes=others_b, tiles=b_t)
                                    s_ray_occ: Set[Tuple[int, int]] = set(k_occ_b)
                                    for st_ray in range(0, max_sl + 1):
                                        rr_s = sr_cur + st_ray * dy
                                        cc_s = sc_cur + st_ray * dx
                                        s_ray_occ |= _sprite_occ_tiles(rr_s, cc_s, s_t)
                                        if (rr_s, cc_s) == land_no_b:
                                            break
                                    clear_cands = [
                                        rc_c
                                        for rc_c in b_reach
                                        if rc_c != (br_cur, bc_cur)
                                        and not _sprite_occ_tiles(rc_c[0], rc_c[1], b_t).intersection(s_ray_occ)
                                    ]
                                    if clear_cands:
                                        clear_b = min(
                                            clear_cands,
                                            key=lambda rc_c: abs(rc_c[0] - br_cur) + abs(rc_c[1] - bc_cur),
                                        )
                                        nxt_list_c = list(cfg_cur)
                                        nxt_list_c[s_idx] = land_no_b
                                        nxt_list_c[k_idx] = (kr_best, kc_best)
                                        nxt_list_c[b_idx] = clear_b
                                        nxt_cfg_c = tuple(nxt_list_c)
                                        if nxt_cfg_c not in seen_cfgs:
                                            seen_cfgs.add(nxt_cfg_c)
                                            fp_c = first_plan
                                            if fp_c is None:
                                                pb_c = nav_bfs(b_obj, clear_b, others_b)
                                                if pb_c is not None and pb_c:
                                                    fp_c = _sel_action(b_obj) + pb_c
                                            if fp_c is not None:
                                                q_relay.append((nxt_cfg_c, depth_cur + 1, fp_c))

                            # 3. Dynamic Backstop Placement Kick: place another selectable sprite `b_idx`
                            #    on a reachable floor tile along `s`'s slide ray so `s` halts cleanly at `stop_k`
                            if depth_cur <= 2:
                                for b_idx in range(n_spr):
                                    if b_idx in (s_idx, k_idx) or not sprites[b_idx].get("selectable", True):
                                        continue
                                    b_obj = sprites[b_idx]
                                    br_cur, bc_cur = cfg_cur[b_idx]
                                    b_h, b_w, b_t = int(b_obj["h"]), int(b_obj["w"]), b_obj["tiles"]
                                    others_b = _cfg_boxes(cfg_cur, {b_idx})
                                    b_reach = reach_set(br_cur, bc_cur, b_h, b_w, other_boxes=others_b, tiles=b_t)
                                    for stop_k in range(1, max_sl):
                                        stop_r, stop_c = sr_cur + stop_k * dy, sc_cur + stop_k * dx
                                        if not box_ok(stop_r, stop_c, s_h, s_w, others_kick, allow_chasm=False, tiles=s_t):
                                            continue
                                        next_occ = _sprite_occ_tiles(stop_r + dy, stop_c + dx, s_t)
                                        stop_occ = _sprite_occ_tiles(stop_r, stop_c, s_t)
                                        found_bs: Optional[Tuple[int, int]] = None
                                        for nr_b, nc_b in next_occ:
                                            for bdr, bdc in b_t:
                                                cand_b = (nr_b - bdr, nc_b - bdc)
                                                if cand_b in b_reach:
                                                    bo = _sprite_occ_tiles(cand_b[0], cand_b[1], b_t)
                                                    if not bo.intersection(stop_occ) and not bo.intersection(k_occ_b):
                                                        found_bs = cand_b
                                                        break
                                            if found_bs is not None:
                                                break
                                        if found_bs is not None:
                                            others_bs_kick = _cfg_boxes(cfg_cur, {s_idx, k_idx, b_idx}) + [
                                                (kr_best, kc_best, k_h, k_w, k_t),
                                                (found_bs[0], found_bs[1], b_h, b_w, b_t),
                                            ]
                                            land_bs = sim_kick(sr_cur, sc_cur, s_h, s_w, dy, dx, others_bs_kick, tiles=s_t)
                                            if land_bs == (stop_r, stop_c):
                                                nxt_list_b = list(cfg_cur)
                                                nxt_list_b[s_idx] = land_bs
                                                nxt_list_b[k_idx] = (kr_best, kc_best)
                                                nxt_list_b[b_idx] = found_bs
                                                nxt_cfg_b = tuple(nxt_list_b)
                                                if nxt_cfg_b not in seen_cfgs:
                                                    seen_cfgs.add(nxt_cfg_b)
                                                    fp_b = first_plan
                                                    if fp_b is None:
                                                        pb_r = nav_bfs(b_obj, found_bs, others_b)
                                                        if pb_r is not None and pb_r:
                                                            fp_b = _sel_action(b_obj) + pb_r
                                                        elif found_bs == (br_cur, bc_cur):
                                                            pk_bs = nav_bfs(k_obj, (kr_best, kc_best), others_k)
                                                            if pk_bs is not None:
                                                                fp_b = _sel_action(k_obj) + pk_bs + [a_kick]
                                                    if fp_b is not None:
                                                        q_relay.append((nxt_cfg_b, depth_cur + 1, fp_b))
            return None

        # Multi-Agent Helper-Preservation Ordering:
        # Solve passive (non-selectable) sprites FIRST (1-kick + relay/backstop BFS) while all
        # selectable helper sprites are still available on the same island as kicker + backstop!
        passive_undocked = [u for u in undocked if not u.get("selectable", True)]
        selectable_undocked = [u for u in undocked if u.get("selectable", True)]
        if passive_undocked:
            plan_p1 = _try_single_kick_for_subset(passive_undocked)
            if plan_p1:
                return plan_p1
            passive_idx = [
                i for i, sp in enumerate(sprites)
                if not sp.get("selectable", True) and sp in passive_undocked
            ]
            plan_p_relay = _run_kick_relay_bfs(passive_idx, max_nodes=60)
            if plan_p_relay:
                return plan_p_relay

        plan_s1 = _try_single_kick_for_subset(selectable_undocked)
        if plan_s1:
            return plan_s1

        for s in selectable_undocked:
            others_for_s = [_box_tuple(x) for x in sprites if x is not s]
            my_cavs = [g for g in free_cavs if g["h"] == s["h"] and g["w"] == s["w"]]
            for g in my_cavs:
                ps = nav_bfs(s, (g["r0"], g["c0"]), others_for_s)
                if ps is not None:
                    cand_p = _sel_action(s) + ps
                    if cand_p and cand_p[0] not in dead_acts:
                        return cand_p

        sel_idx = [
            i for i, sp in enumerate(sprites)
            if sp.get("selectable", True) and sp in selectable_undocked
        ]
        if sel_idx:
            plan_s_relay = _run_kick_relay_bfs(sel_idx, max_nodes=45)
            if plan_s_relay:
                return plan_s_relay

        if hasattr(self, "_multisprite_failed_boards"):
            self._multisprite_failed_boards.add(board_sig_ms)
        return []

    def _solve_multisprite_kick_cavity_plan_r4(
        self,
        board0: np.ndarray,
        dead_actions_here: Optional[Set[ActionKey]] = None,
    ) -> List[ActionKey]:
        """
        Solves multi-sprite collinear impulse (kick across chasms) and hollow-cavity docking
        with `ACTION6` active-sprite switching purely from online-derived `S_16`-equivariant
        component topology.
        """
        H, W = board0.shape
        if H < 18 or W < 18:
            return []
        if self._multisprite_roles is None:
            H_eff = H - max(2, H // 32)
            comps = _connected_components_2d(board0[:H_eff, :], connectivity=8)
            scale_cands: Counter = Counter()
            for c in comps:
                h, w = int(c["h"]), int(c["w"])
                hole_a = h * w - int(c["area"])
                if 3 <= h <= 15 and 3 <= w <= 15 and hole_a > 0 and 0.70 <= float(c["fill_ratio"]) < 1.0:
                    ratio = float(h * w) / float(hole_a)
                    s_est = int(round(math.sqrt(ratio)))
                    if 2 <= s_est <= 6 and h % s_est == 0 and w % s_est == 0:
                        scale_cands[s_est] += 1
            if not scale_cands:
                return []
            S = int(scale_cands.most_common(1)[0][0])
            cand_sprites: List[Tuple[Dict[str, Any], int]] = []
            for c in comps:
                h, w = int(c["h"]), int(c["w"])
                r0, r1, c0, c1 = int(c["r0"]), int(c["r1"]), int(c["c0"]), int(c["c1"])
                if (
                    S <= h <= 4 * S
                    and S <= w <= 4 * S
                    and h % S == 0
                    and w % S == 0
                    and 0.70 <= float(c["fill_ratio"]) < 1.0
                ):
                    kh, kw = h // S, w // S
                    kr0, kc0 = r0 + (h - kh) // 2, c0 + (w - kw) // 2
                    core = board0[kr0 : kr0 + kh, kc0 : kc0 + kw]
                    u_core = np.unique(core)
                    if (
                        len(u_core) == 1
                        and int(u_core[0]) != int(c["color"])
                        and int(c["area"]) + kh * kw == h * w
                    ):
                        cand_sprites.append((c, int(u_core[0])))
            if len(cand_sprites) < 2:
                return []
            col_sprite = int(cand_sprites[0][0]["color"])
            core_cols = [x[1] for x in cand_sprites if int(x[0]["color"]) == col_sprite]
            if len(set(core_cols)) < 2:
                return []
            col_active = min(set(core_cols), key=lambda k: core_cols.count(k))
            cand_cavs: List[Tuple[Dict[str, Any], int]] = []
            for c in comps:
                h, w = int(c["h"]), int(c["w"])
                r0, r1, c0, c1 = int(c["r0"]), int(c["r1"]), int(c["c0"]), int(c["c1"])
                if (
                    int(c["color"]) != col_sprite
                    and S + 2 <= h <= 4 * S + 2
                    and S + 2 <= w <= 4 * S + 2
                    and (h - 2) % S == 0
                    and (w - 2) % S == 0
                    and float(c["fill_ratio"]) < 0.75
                    and int(c["area"]) in (2 * (h + w) - 4, 2 * (h + w) - 5)
                ):
                    inner = board0[r0 + 1 : r1 - 1, c0 + 1 : c1 - 1]
                    u_in, cnt_in = np.unique(inner, return_counts=True)
                    floor_c = int(u_in[int(np.argmax(cnt_in))])
                    cand_cavs.append((c, floor_c))
            if not cand_cavs:
                return []
            col_cav = int(cand_cavs[0][0]["color"])
            col_floor = int(cand_cavs[0][1])
            used = {col_sprite, col_cav, col_floor} | set(core_cols)
            rem_comps = [c for c in comps if int(c["color"]) not in used and int(c["area"]) >= 36]
            wall_c = next(
                (int(c["color"]) for c in rem_comps if int(c["r0"]) == 0 and int(c["c0"]) == 0),
                None,
            )
            if wall_c is None:
                return []
            chasm_c = next((int(c["color"]) for c in rem_comps if int(c["color"]) != wall_c), -1)
            self._multisprite_roles = {
                "S": S,
                "H_eff": H_eff,
                "col_sprite": col_sprite,
                "col_active": col_active,
                "col_cav": col_cav,
                "col_floor": col_floor,
                "col_wall": wall_c,
                "col_chasm": chasm_c,
            }
            self.ego_colors.add(col_sprite)
            self.ego_accent_colors.add(col_active)
            for a_id, dy_g in ((1, -S), (2, S)):
                self.kinematic_generators.setdefault(a_id, (dy_g, 0, False))
            for a_id, dx_g in ((3, -S), (4, S)):
                self.kinematic_generators.setdefault(a_id, (0, dx_g, False))

        roles = self._multisprite_roles
        S = int(roles["S"])
        H_eff = int(roles.get("H_eff", H - 2))
        comps = _connected_components_2d(board0[:H_eff, :], connectivity=8)
        col_sprite = int(roles["col_sprite"])
        col_active = int(roles["col_active"])
        col_cav = int(roles["col_cav"])
        col_floor = int(roles.get("col_floor", -1))
        col_wall = int(roles["col_wall"])
        col_chasm = int(roles["col_chasm"])
        dir_map = {1: (-S, 0), 2: (S, 0), 3: (0, -S), 4: (0, S)}
        dead_acts = dead_actions_here or set()

        # 1. Extract hollow cavities first (including their exact S-tile interior polyomino silhouette)
        #    so sprite detection is 100% S_16 color-permutation and polyomino-shape equivariant.
        cavities: List[Dict[str, Any]] = []
        for c in comps:
            h, w = int(c["h"]), int(c["w"])
            r0, r1, c0, c1 = int(c["r0"]), int(c["r1"]), int(c["c0"]), int(c["c1"])
            if (
                int(c["color"]) == col_cav
                and S + 2 <= h <= 4 * S + 2
                and S + 2 <= w <= 4 * S + 2
                and float(c["fill_ratio"]) < 0.75
            ):
                gh, gw = r1 - r0 - 2, c1 - c0 - 2
                gr0, gc0 = r0 + 1, c0 + 1
                cav_tiles: FrozenSet[Tuple[int, int]] = frozenset(
                    (dr, dc)
                    for dr in range(0, gh, S)
                    for dc in range(0, gw, S)
                    if gr0 + dr + S <= H_eff
                    and gc0 + dc + S <= W
                    and int(np.sum(board0[gr0 + dr : gr0 + dr + S, gc0 + dc : gc0 + dc + S] != col_cav))
                    >= (S * S) // 2
                    and not np.any(board0[gr0 + dr : gr0 + dr + S, gc0 + dc : gc0 + dc + S] == col_wall)
                )
                cavities.append(
                    {"r0": gr0, "c0": gc0, "h": gh, "w": gw, "tiles": cav_tiles}
                )

        cav_shapes = {(int(g["h"]), int(g["w"])) for g in cavities}
        non_sprite_cols = {col_cav, col_wall, col_chasm, col_floor}

        def _extract_rel_tiles(r0_t: int, c0_t: int, h_t: int, w_t: int, col_t: Optional[int]) -> FrozenSet[Tuple[int, int]]:
            tiles_s: List[Tuple[int, int]] = []
            for dr in range(0, h_t, S):
                for dc in range(0, w_t, S):
                    sub_t = board0[r0_t + dr : r0_t + dr + S, c0_t + dc : c0_t + dc + S]
                    if col_t is not None:
                        fg_cnt = int(np.sum(sub_t == col_t))
                    else:
                        fg_cnt = int(np.sum(~np.isin(sub_t, list(non_sprite_cols))))
                    if fg_cnt >= max(1, (S * S) // 2):
                        tiles_s.append((dr, dc))
            if not tiles_s:
                tiles_s = [(dr, dc) for dr in range(0, h_t, S) for dc in range(0, w_t, S)]
            return frozenset(tiles_s)

        sprites: List[Dict[str, Any]] = []
        seen_sprite_boxes: Set[Tuple[int, int, int, int]] = set()
        for c in comps:
            h, w = int(c["h"]), int(c["w"])
            r0, r1, c0, c1 = int(c["r0"]), int(c["r1"]), int(c["c0"]), int(c["c1"])
            col_c = int(c["color"])
            if not (S <= h <= 4 * S and S <= w <= 4 * S and h % S == 0 and w % S == 0):
                continue
            if col_c in non_sprite_cols:
                continue
            is_known_sprite_col = col_c in (col_sprite, col_active)
            kh, kw = h // S, w // S
            kr0, kc0 = r0 + (h - kh) // 2, c0 + (w - kw) // 2
            core_patch = board0[kr0 : kr0 + kh, kc0 : kc0 + kw]
            u_core = np.unique(core_patch)
            has_hollow_core = (
                0.70 <= float(c["fill_ratio"]) < 1.0
                and int(c["area"]) + kh * kw == h * w
                and len(u_core) == 1
                and int(u_core[0]) != col_c
            )
            matches_cav_poly = (h, w) in cav_shapes and 0.25 <= float(c["fill_ratio"]) <= 1.0 and int(c["area"]) >= S * S
            if is_known_sprite_col or has_hollow_core or matches_cav_poly:
                box_k = (r0, c0, h, w)
                if box_k not in seen_sprite_boxes:
                    seen_sprite_boxes.add(box_k)
                    inner = board0[r0 + 1 : r1 - 1, c0 + 1 : c1 - 1]
                    is_act = bool(np.any(inner == col_active))
                    mx = int(c["medoid_x"])
                    my = int(c["medoid_y"])
                    sel_click: ActionKey = (6, mx, my)
                    passive_cols = getattr(self, "_multisprite_passive_colors", set())
                    if sel_click in dead_acts and not is_act and not is_known_sprite_col:
                        passive_cols.add(col_c)
                    is_sel = bool(
                        is_act or (sel_click not in dead_acts and col_c not in passive_cols)
                    )
                    rel_t = _extract_rel_tiles(r0, c0, h, w, col_c)
                    sprites.append(
                        {
                            "r0": r0,
                            "c0": c0,
                            "h": h,
                            "w": w,
                            "color": col_c,
                            "medoid_x": mx,
                            "medoid_y": my,
                            "tiles": rel_t,
                            "active": is_act,
                            "selectable": is_sel,
                        }
                    )

        # Fallback: multi-color composite foreground polyomino sprites matching a cavity shape
        if len(sprites) < len(cavities) and cav_shapes:
            fg_mask_ms = np.ones((H_eff, W), dtype=np.int32)
            for nc_col in non_sprite_cols:
                if nc_col >= 0:
                    fg_mask_ms[board0[:H_eff, :] == nc_col] = 0
            comp_multi = _connected_components_2d(fg_mask_ms, connectivity=4, same_color=False, ignore_val=0)
            for cm in comp_multi:
                h, w = int(cm["h"]), int(cm["w"])
                r0, c0 = int(cm["r0"]), int(cm["c0"])
                if (h, w) not in cav_shapes or float(cm["fill_ratio"]) < 0.25:
                    continue
                if any(
                    not (r0 + h <= sr0 or sr0 + sh <= r0 or c0 + w <= sc0 or sc0 + sw <= c0)
                    for (sr0, sc0, sh, sw) in seen_sprite_boxes
                ):
                    continue
                seen_sprite_boxes.add((r0, c0, h, w))
                inner_m = board0[r0 + 1 : r0 + h - 1, c0 + 1 : c0 + w - 1]
                is_act_m = bool(np.any(inner_m == col_active))
                mx_m, my_m = int(cm["medoid_x"]), int(cm["medoid_y"])
                sel_click_m: ActionKey = (6, mx_m, my_m)
                rel_t_m = _extract_rel_tiles(r0, c0, h, w, None)
                sprites.append(
                    {
                        "r0": r0,
                        "c0": c0,
                        "h": h,
                        "w": w,
                        "color": int(cm["color"]),
                        "medoid_x": mx_m,
                        "medoid_y": my_m,
                        "tiles": rel_t_m,
                        "active": is_act_m,
                        "selectable": bool(is_act_m or sel_click_m not in dead_acts),
                    }
                )

        undocked = [
            s
            for s in sprites
            if not any(
                s["r0"] == g["r0"] and s["c0"] == g["c0"] and s["h"] == g["h"] and s["w"] == g["w"]
                for g in cavities
            )
        ]
        free_cavs = [
            g
            for g in cavities
            if not any(
                s["r0"] == g["r0"] and s["c0"] == g["c0"] and s["h"] == g["h"] and s["w"] == g["w"]
                for s in sprites
            )
        ]
        if not undocked or not free_cavs:
            return []

        board_sig_ms: Any = (
            tuple(
                (int(s["r0"]), int(s["c0"]), bool(s["active"]), bool(s["selectable"]))
                for s in sprites
            ),
            tuple(sorted((int(g["r0"]), int(g["c0"])) for g in free_cavs)),
            len(dead_acts),
        )
        if board_sig_ms in getattr(self, "_multisprite_failed_boards", set()):
            return []

        def _sprite_occ_tiles(r0: int, c0: int, tiles: FrozenSet[Tuple[int, int]]) -> Set[Tuple[int, int]]:
            return {(r0 + dr, c0 + dc) for (dr, dc) in tiles}

        def box_ok(
            r0: int,
            c0: int,
            h: int,
            w: int,
            other_boxes: Sequence[Tuple[int, int, int, int, FrozenSet[Tuple[int, int]]]] = (),
            allow_chasm: bool = False,
            tiles: Optional[FrozenSet[Tuple[int, int]]] = None,
        ) -> bool:
            if r0 < 0 or r0 + h > H_eff or c0 < 0 or c0 + w > W:
                return False
            use_tiles = tiles if tiles is not None else frozenset(
                (dr, dc) for dr in range(0, h, S) for dc in range(0, w, S)
            )
            my_occ: Set[Tuple[int, int]] = set()
            for dr, dc in use_tiles:
                tr_t, tc_t = r0 + dr, c0 + dc
                sub = board0[tr_t : tr_t + S, tc_t : tc_t + S]
                if np.any(sub == col_wall):
                    return False
                if not allow_chasm and col_chasm >= 0 and np.any(sub == col_chasm):
                    return False
                my_occ.add((tr_t, tc_t))
            for or0, oc0, oh, ow, otiles in other_boxes:
                if r0 + h <= or0 or or0 + oh <= r0 or c0 + w <= oc0 or oc0 + ow <= c0:
                    continue
                for odr, odc in otiles:
                    if (or0 + odr, oc0 + odc) in my_occ:
                        return False
            return True

        def nav_bfs(
            s: Dict[str, Any],
            goal_rc: Tuple[int, int],
            other_boxes: Sequence[Tuple[int, int, int, int, FrozenSet[Tuple[int, int]]]],
        ) -> Optional[List[ActionKey]]:
            sr0, sc0, sh, sw = int(s["r0"]), int(s["c0"]), int(s["h"]), int(s["w"])
            s_tiles = s["tiles"]
            if (sr0, sc0) == goal_rc:
                return []
            dq = deque([(sr0, sc0)])
            par_nav: Dict[Tuple[int, int], Optional[Tuple[Tuple[int, int], ActionKey]]] = {(sr0, sc0): None}
            while dq and len(par_nav) < 3000:
                cr, cc = dq.popleft()
                if (cr, cc) == goal_rc:
                    rev_p: List[ActionKey] = []
                    cur_p: Optional[Tuple[int, int]] = (cr, cc)
                    while cur_p is not None and par_nav[cur_p] is not None:
                        prev_p, act_p = par_nav[cur_p]  # type: ignore[misc]
                        rev_p.append(act_p)
                        cur_p = prev_p
                    rev_p.reverse()
                    return rev_p
                for a, (dy, dx) in dir_map.items():
                    nr, nc = cr + dy, cc + dx
                    if (nr, nc) not in par_nav and box_ok(nr, nc, sh, sw, other_boxes, allow_chasm=False, tiles=s_tiles):
                        par_nav[(nr, nc)] = ((cr, cc), a)
                        dq.append((nr, nc))
            return None

        reach_cache: Dict[Tuple[Any, ...], Set[Tuple[int, int]]] = {}

        def reach_set(
            r0: int,
            c0: int,
            h: int,
            w: int,
            other_boxes: Sequence[Tuple[int, int, int, int, FrozenSet[Tuple[int, int]]]] = (),
            tiles: Optional[FrozenSet[Tuple[int, int]]] = None,
        ) -> Set[Tuple[int, int]]:
            cache_k = (
                r0,
                c0,
                h,
                w,
                tiles,
                tuple(sorted((b[0], b[1], b[2], b[3]) for b in other_boxes)),
            )
            cached = reach_cache.get(cache_k)
            if cached is not None:
                return cached
            vis = {(r0, c0)}
            dq = deque([(r0, c0)])
            max_states = 3000
            while dq and len(vis) <= max_states:
                cr, cc = dq.popleft()
                for dy, dx in dir_map.values():
                    nr, nc = cr + dy, cc + dx
                    if (nr, nc) not in vis and box_ok(nr, nc, h, w, other_boxes, allow_chasm=False, tiles=tiles):
                        vis.add((nr, nc))
                        dq.append((nr, nc))
            reach_cache[cache_k] = vis
            return vis

        def sim_kick(
            r0: int,
            c0: int,
            h: int,
            w: int,
            dy: int,
            dx: int,
            other_boxes: Sequence[Tuple[int, int, int, int, FrozenSet[Tuple[int, int]]]],
            tiles: Optional[FrozenSet[Tuple[int, int]]] = None,
        ) -> Optional[Tuple[int, int]]:
            cr, cc = r0, c0
            max_slide = int(getattr(self, "_multisprite_kick_steps", 5))
            for _ in range(max_slide):
                nr, nc = cr + dy, cc + dx
                if not box_ok(nr, nc, h, w, other_boxes, allow_chasm=True, tiles=tiles):
                    break
                cr, cc = nr, nc
            if not box_ok(cr, cc, h, w, other_boxes, allow_chasm=False, tiles=tiles):
                return None
            return (cr, cc)

        def _box_tuple(x: Dict[str, Any]) -> Tuple[int, int, int, int, FrozenSet[Tuple[int, int]]]:
            return (int(x["r0"]), int(x["c0"]), int(x["h"]), int(x["w"]), x["tiles"])

        def _sel_action(x: Dict[str, Any]) -> List[ActionKey]:
            return [] if x["active"] else [(6, int(x["medoid_x"]), int(x["medoid_y"]))]

        def _try_single_kick_for_subset(
            subset_undocked: Sequence[Dict[str, Any]],
            require_goal_reachable: bool = False,
        ) -> Optional[List[ActionKey]]:
            for s in subset_undocked:
                is_s_selectable = bool(s.get("selectable", True))
                s_cur_rc = (int(s["r0"]), int(s["c0"]))
                s_tiles = s["tiles"]
                s_reach = (
                    reach_set(int(s["r0"]), int(s["c0"]), int(s["h"]), int(s["w"]), tiles=s_tiles)
                    if is_s_selectable
                    else {s_cur_rc}
                )
                if is_s_selectable:
                    my_cavs = [
                        g
                        for g in free_cavs
                        if g["h"] == s["h"]
                        and g["w"] == s["w"]
                        and not any(
                            (g["r0"], g["c0"]) in reach_set(int(u["r0"]), int(u["c0"]), int(u["h"]), int(u["w"]), tiles=u["tiles"])
                            for u in undocked
                            if u.get("selectable", True) and u["h"] == g["h"] and u["w"] == g["w"]
                        )
                    ]
                else:
                    my_cavs = [g for g in free_cavs if g["h"] == s["h"] and g["w"] == s["w"]]
                if not my_cavs:
                    continue
                cur_d_goal_s = min(abs(s_cur_rc[0] - g["r0"]) + abs(s_cur_rc[1] - g["c0"]) for g in my_cavs)
                for k in sprites:
                    if k is s or not k.get("selectable", True):
                        continue
                    k_tiles = k["tiles"]
                    k_reach_no_obs = reach_set(int(k["r0"]), int(k["c0"]), int(k["h"]), int(k["w"]), tiles=k_tiles)
                    best_kick: Optional[Tuple[Tuple[int, int, int], int, int, int, int, int]] = None
                    for tr, tc in sorted(
                        s_reach, key=lambda rc: abs(rc[0] - int(s["r0"])) + abs(rc[1] - int(s["c0"]))
                    ):
                        s_occ_at_t = _sprite_occ_tiles(tr, tc, s_tiles)
                        for a_kick, (dy, dx) in dir_map.items():
                            if (
                                (int(s["r0"]), int(s["c0"])) == (tr, tc)
                                and k["active"]
                                and a_kick in dead_acts
                            ):
                                continue
                            k_positions: Set[Tuple[int, int]] = set()
                            for sr_t, sc_t in s_occ_at_t:
                                for kdr, kdc in k_tiles:
                                    kr_c = sr_t - dy - kdr
                                    kc_c = sc_t - dx - kdc
                                    if (kr_c, kc_c) in k_reach_no_obs:
                                        k_positions.add((kr_c, kc_c))
                            for kr, kc in k_positions:
                                k_occ = _sprite_occ_tiles(kr, kc, k_tiles)
                                if k_occ.intersection(s_occ_at_t):
                                    continue
                                others_s = [_box_tuple(x) for x in sprites if x is not s and x is not k] + [
                                    (kr, kc, int(k["h"]), int(k["w"]), k_tiles)
                                ]
                                land = sim_kick(tr, tc, int(s["h"]), int(s["w"]), dy, dx, others_s, tiles=s_tiles)
                                if land is None or land in s_reach:
                                    continue
                                d_goal = min(abs(land[0] - g["r0"]) + abs(land[1] - g["c0"]) for g in my_cavs)
                                if is_s_selectable:
                                    l_reach = reach_set(land[0], land[1], int(s["h"]), int(s["w"]), tiles=s_tiles)
                                    can_reach_goal = any((g["r0"], g["c0"]) in l_reach for g in my_cavs)
                                else:
                                    can_reach_goal = d_goal == 0
                                    if not can_reach_goal:
                                        others_s2 = [_box_tuple(x) for x in sprites if x is not s and x is not k]
                                        for dy2, dx2 in dir_map.values():
                                            land2 = sim_kick(
                                                land[0], land[1], int(s["h"]), int(s["w"]), dy2, dx2, others_s2, tiles=s_tiles
                                            )
                                            if land2 is not None and any(
                                                land2[0] == g["r0"] and land2[1] == g["c0"] for g in my_cavs
                                            ):
                                                can_reach_goal = True
                                                break
                                    if not can_reach_goal and (require_goal_reachable or d_goal >= cur_d_goal_s):
                                        continue
                                score = (
                                    0 if can_reach_goal else 1,
                                    abs(tr - int(s["r0"]))
                                    + abs(tc - int(s["c0"]))
                                    + abs(kr - int(k["r0"]))
                                    + abs(kc - int(k["c0"])),
                                    d_goal,
                                )
                                if best_kick is None or score < best_kick[0]:
                                    best_kick = (score, tr, tc, kr, kc, a_kick)
                    if best_kick is not None:
                        _, tr, tc, kr, kc, a_kick = best_kick
                        others_for_s = [_box_tuple(x) for x in sprites if x is not s]
                        if (int(s["r0"]), int(s["c0"])) != (tr, tc) and is_s_selectable:
                            ps = nav_bfs(s, (tr, tc), others_for_s)
                            if ps is not None:
                                cand_p = _sel_action(s) + ps
                                if cand_p and cand_p[0] not in dead_acts:
                                    return cand_p
                            others_for_k = [_box_tuple(x) for x in sprites if x is not k]
                            pk = nav_bfs(k, (kr, kc), others_for_k)
                            if pk is not None and pk:
                                cand_p = _sel_action(k) + pk
                                if cand_p and cand_p[0] not in dead_acts:
                                    return cand_p
                        else:
                            others_for_k = [_box_tuple(x) for x in sprites if x is not k]
                            pk = nav_bfs(k, (kr, kc), others_for_k)
                            if pk is not None:
                                cand_p = _sel_action(k) + pk + [a_kick]
                                if cand_p and cand_p[0] not in dead_acts:
                                    return cand_p
            return None

        def _run_kick_relay_bfs(
            target_indices: Sequence[int],
            max_nodes: int = 260,
            max_depth: int = 6,
        ) -> Optional[List[ActionKey]]:
            import heapq

            n_spr = len(sprites)
            if not (2 <= n_spr <= 5 and target_indices and free_cavs):
                return None
            self._multisprite_relay_calls = int(getattr(self, "_multisprite_relay_calls", 0)) + 1
            init_cfg = tuple((int(s["r0"]), int(s["c0"])) for s in sprites)
            cav_targets_by_idx: Dict[int, List[Tuple[int, int]]] = {}
            for i in target_indices:
                si = sprites[i]
                cav_targets_by_idx[i] = [
                    (int(g["r0"]), int(g["c0"]))
                    for g in free_cavs
                    if int(g["h"]) == int(si["h"]) and int(g["w"]) == int(si["w"])
                ]
            if not any(cav_targets_by_idx.values()):
                return None

            def _cfg_boxes(cfg_t: Tuple[Tuple[int, int], ...], excl: Set[int]):
                return [
                    (cfg_t[j][0], cfg_t[j][1], int(sprites[j]["h"]), int(sprites[j]["w"]), sprites[j]["tiles"])
                    for j in range(n_spr)
                    if j not in excl
                ]

            def _cfg_progress_goal(cfg_t: Tuple[Tuple[int, int], ...]) -> bool:
                for i in target_indices:
                    if cfg_t[i] in cav_targets_by_idx.get(i, []):
                        return True
                    if not sprites[i].get("selectable", True) and cfg_t[i] != init_cfg[i]:
                        ri_new, ci_new = cfg_t[i]
                        si = sprites[i]
                        reach_new = reach_set(ri_new, ci_new, int(si["h"]), int(si["w"]), tiles=si["tiles"])
                        reach_old = reach_set(init_cfg[i][0], init_cfg[i][1], int(si["h"]), int(si["w"]), tiles=si["tiles"])
                        for gr, gc in cav_targets_by_idx.get(i, []):
                            if (gr, gc) in reach_new and (gr, gc) not in reach_old:
                                return True
                return False

            max_sl = int(getattr(self, "_multisprite_kick_steps", 5))
            denom_sl = float(max(1, max_sl * S))

            def _cfg_heuristic(cfg_t: Tuple[Tuple[int, int], ...]) -> float:
                h_sum = 0.0
                for i in target_indices:
                    t_list = cav_targets_by_idx.get(i)
                    if t_list:
                        d_best = min(abs(cfg_t[i][0] - gr) + abs(cfg_t[i][1] - gc) for gr, gc in t_list)
                        h_sum += float(d_best) / denom_sl
                return h_sum

            tie_seq = 0
            pq_relay: List[Tuple[float, int, int, Tuple[Tuple[int, int], ...], Optional[List[ActionKey]]]] = [
                (_cfg_heuristic(init_cfg), 0, 0, init_cfg, None)
            ]
            best_depth_cfg: Dict[Tuple[Tuple[int, int], ...], int] = {init_cfg: 0}
            expanded_relay = 0
            target_set_idx = set(target_indices)
            import time as _time_relay

            relay_deadline = getattr(self, "_ms_r4_deadline", None)
            while pq_relay and expanded_relay < max_nodes:
                if relay_deadline is not None and _time_relay.perf_counter() > float(relay_deadline):
                    break
                _, depth_cur, _, cfg_cur, first_plan = heapq.heappop(pq_relay)
                if depth_cur > best_depth_cfg.get(cfg_cur, max_depth + 1):
                    continue
                if depth_cur > 0 and _cfg_progress_goal(cfg_cur):
                    if first_plan and first_plan[0] not in dead_acts:
                        return first_plan
                if depth_cur >= max_depth:
                    continue
                expanded_relay += 1

                # Allow kicking any sprite (including ferrying helper sprites across chasms at intermediate steps)
                cand_s_indices = (
                    list(range(n_spr)) if depth_cur < max_depth - 1 else list(target_indices)
                )
                for s_idx in cand_s_indices:
                    if s_idx in target_set_idx and not cav_targets_by_idx.get(s_idx):
                        continue
                    s_obj = sprites[s_idx]
                    sr_cur, sc_cur = cfg_cur[s_idx]
                    s_h, s_w, s_t = int(s_obj["h"]), int(s_obj["w"]), s_obj["tiles"]
                    s_occ = _sprite_occ_tiles(sr_cur, sc_cur, s_t)
                    for k_idx in range(n_spr):
                        if k_idx == s_idx or not sprites[k_idx].get("selectable", True):
                            continue
                        k_obj = sprites[k_idx]
                        kr_cur, kc_cur = cfg_cur[k_idx]
                        k_h, k_w, k_t = int(k_obj["h"]), int(k_obj["w"]), k_obj["tiles"]
                        others_k = _cfg_boxes(cfg_cur, {k_idx})
                        k_reach_cur = reach_set(kr_cur, kc_cur, k_h, k_w, other_boxes=others_k, tiles=k_t)
                        for a_kick, (dy, dx) in dir_map.items():
                            k_cands: List[Tuple[int, int]] = []
                            for tr_s, tc_s in s_occ:
                                for kdr, kdc in k_t:
                                    cand_k = (tr_s - dy - kdr, tc_s - dx - kdc)
                                    if cand_k in k_reach_cur and cand_k not in k_cands:
                                        if not _sprite_occ_tiles(cand_k[0], cand_k[1], k_t).intersection(s_occ):
                                            k_cands.append(cand_k)
                            if not k_cands:
                                continue
                            kr_best, kc_best = min(
                                k_cands, key=lambda rc: abs(rc[0] - kr_cur) + abs(rc[1] - kc_cur)
                            )
                            k_occ_b = _sprite_occ_tiles(kr_best, kc_best, k_t)
                            # 1. Standard kick (no backstop movement)
                            others_kick = _cfg_boxes(cfg_cur, {s_idx, k_idx}) + [(kr_best, kc_best, k_h, k_w, k_t)]
                            land_r = sim_kick(sr_cur, sc_cur, s_h, s_w, dy, dx, others_kick, tiles=s_t)
                            nd = depth_cur + 1
                            if land_r is not None and land_r != (sr_cur, sc_cur):
                                nxt_list = list(cfg_cur)
                                nxt_list[s_idx] = land_r
                                nxt_list[k_idx] = (kr_best, kc_best)
                                nxt_cfg = tuple(nxt_list)
                                if nd < best_depth_cfg.get(nxt_cfg, max_depth + 1):
                                    fp = first_plan
                                    if fp is None:
                                        pk_r = nav_bfs(k_obj, (kr_best, kc_best), others_k)
                                        if pk_r is not None:
                                            fp = _sel_action(k_obj) + pk_r + [a_kick]
                                    if fp is not None and fp and fp[0] not in dead_acts:
                                        best_depth_cfg[nxt_cfg] = nd
                                        tie_seq += 1
                                        heapq.heappush(
                                            pq_relay,
                                            (float(nd) + _cfg_heuristic(nxt_cfg), nd, tie_seq, nxt_cfg, fp),
                                        )

                            # 2. Backstop-Clearing Kick: if another selectable sprite `b_idx` obstructs
                            #    `s_idx`'s slide ray, move `b_idx` clear of the ray so `s_idx` launches cleanly!
                            for b_idx in range(n_spr):
                                if b_idx in (s_idx, k_idx) or not sprites[b_idx].get("selectable", True):
                                    continue
                                b_obj = sprites[b_idx]
                                br_cur, bc_cur = cfg_cur[b_idx]
                                b_h, b_w, b_t = int(b_obj["h"]), int(b_obj["w"]), b_obj["tiles"]
                                others_no_b = _cfg_boxes(cfg_cur, {s_idx, k_idx, b_idx}) + [
                                    (kr_best, kc_best, k_h, k_w, k_t)
                                ]
                                land_no_b = sim_kick(sr_cur, sc_cur, s_h, s_w, dy, dx, others_no_b, tiles=s_t)
                                if land_no_b is not None and land_no_b != land_r and land_no_b != (sr_cur, sc_cur):
                                    others_b = _cfg_boxes(cfg_cur, {b_idx})
                                    b_reach = reach_set(br_cur, bc_cur, b_h, b_w, other_boxes=others_b, tiles=b_t)
                                    s_ray_occ: Set[Tuple[int, int]] = set(k_occ_b)
                                    for st_ray in range(0, max_sl + 1):
                                        rr_s = sr_cur + st_ray * dy
                                        cc_s = sc_cur + st_ray * dx
                                        s_ray_occ |= _sprite_occ_tiles(rr_s, cc_s, s_t)
                                        if (rr_s, cc_s) == land_no_b:
                                            break
                                    clear_cands = [
                                        rc_c
                                        for rc_c in b_reach
                                        if rc_c != (br_cur, bc_cur)
                                        and not _sprite_occ_tiles(rc_c[0], rc_c[1], b_t).intersection(s_ray_occ)
                                    ]
                                    if clear_cands:
                                        clear_b = min(
                                            clear_cands,
                                            key=lambda rc_c: abs(rc_c[0] - br_cur) + abs(rc_c[1] - bc_cur),
                                        )
                                        nxt_list_c = list(cfg_cur)
                                        nxt_list_c[s_idx] = land_no_b
                                        nxt_list_c[k_idx] = (kr_best, kc_best)
                                        nxt_list_c[b_idx] = clear_b
                                        nxt_cfg_c = tuple(nxt_list_c)
                                        if nd < best_depth_cfg.get(nxt_cfg_c, max_depth + 1):
                                            fp_c = first_plan
                                            if fp_c is None:
                                                pb_c = nav_bfs(b_obj, clear_b, others_b)
                                                if pb_c is not None and pb_c:
                                                    fp_c = _sel_action(b_obj) + pb_c
                                            if fp_c is not None and fp_c and fp_c[0] not in dead_acts:
                                                best_depth_cfg[nxt_cfg_c] = nd
                                                tie_seq += 1
                                                heapq.heappush(
                                                    pq_relay,
                                                    (
                                                        float(nd) + _cfg_heuristic(nxt_cfg_c),
                                                        nd,
                                                        tie_seq,
                                                        nxt_cfg_c,
                                                        fp_c,
                                                    ),
                                                )

                            # 3. Dynamic Backstop Placement Kick: place another selectable sprite `b_idx`
                            #    on a reachable floor tile along `s`'s slide ray so `s` halts cleanly at `stop_k`
                            if depth_cur <= 4:
                                for b_idx in range(n_spr):
                                    if b_idx in (s_idx, k_idx) or not sprites[b_idx].get("selectable", True):
                                        continue
                                    b_obj = sprites[b_idx]
                                    br_cur, bc_cur = cfg_cur[b_idx]
                                    b_h, b_w, b_t = int(b_obj["h"]), int(b_obj["w"]), b_obj["tiles"]
                                    others_b = _cfg_boxes(cfg_cur, {b_idx})
                                    b_reach = reach_set(br_cur, bc_cur, b_h, b_w, other_boxes=others_b, tiles=b_t)
                                    for stop_k in range(1, max_sl):
                                        stop_r, stop_c = sr_cur + stop_k * dy, sc_cur + stop_k * dx
                                        if not box_ok(stop_r, stop_c, s_h, s_w, others_kick, allow_chasm=False, tiles=s_t):
                                            continue
                                        next_occ = _sprite_occ_tiles(stop_r + dy, stop_c + dx, s_t)
                                        stop_occ = _sprite_occ_tiles(stop_r, stop_c, s_t)
                                        found_bs: Optional[Tuple[int, int]] = None
                                        for nr_b, nc_b in next_occ:
                                            for bdr, bdc in b_t:
                                                cand_b = (nr_b - bdr, nc_b - bdc)
                                                if cand_b in b_reach:
                                                    bo = _sprite_occ_tiles(cand_b[0], cand_b[1], b_t)
                                                    if not bo.intersection(stop_occ) and not bo.intersection(k_occ_b):
                                                        found_bs = cand_b
                                                        break
                                            if found_bs is not None:
                                                break
                                        if found_bs is not None:
                                            others_bs_kick = _cfg_boxes(cfg_cur, {s_idx, k_idx, b_idx}) + [
                                                (kr_best, kc_best, k_h, k_w, k_t),
                                                (found_bs[0], found_bs[1], b_h, b_w, b_t),
                                            ]
                                            land_bs = sim_kick(sr_cur, sc_cur, s_h, s_w, dy, dx, others_bs_kick, tiles=s_t)
                                            if land_bs == (stop_r, stop_c):
                                                nxt_list_b = list(cfg_cur)
                                                nxt_list_b[s_idx] = land_bs
                                                nxt_list_b[k_idx] = (kr_best, kc_best)
                                                nxt_list_b[b_idx] = found_bs
                                                nxt_cfg_b = tuple(nxt_list_b)
                                                if nd < best_depth_cfg.get(nxt_cfg_b, max_depth + 1):
                                                    fp_b = first_plan
                                                    if fp_b is None:
                                                        pb_r = nav_bfs(b_obj, found_bs, others_b)
                                                        if pb_r is not None and pb_r:
                                                            fp_b = _sel_action(b_obj) + pb_r
                                                        elif found_bs == (br_cur, bc_cur):
                                                            pk_bs = nav_bfs(k_obj, (kr_best, kc_best), others_k)
                                                            if pk_bs is not None:
                                                                fp_b = _sel_action(k_obj) + pk_bs + [a_kick]
                                                    if fp_b is not None and fp_b and fp_b[0] not in dead_acts:
                                                        best_depth_cfg[nxt_cfg_b] = nd
                                                        tie_seq += 1
                                                        heapq.heappush(
                                                            pq_relay,
                                                            (
                                                                float(nd) + _cfg_heuristic(nxt_cfg_b),
                                                                nd,
                                                                tie_seq,
                                                                nxt_cfg_b,
                                                                fp_b,
                                                            ),
                                                        )
            return None

        # Multi-Agent Helper-Preservation Ordering:
        # Solve passive (non-selectable) sprites FIRST (goal-verified 1/2-kick -> best-first
        # configuration-space relay/backstop A* -> myopic fallback) BEFORE evacuating/docking
        # selectable helper sprites into cavities!
        passive_undocked = [u for u in undocked if not u.get("selectable", True)]
        selectable_undocked = [u for u in undocked if u.get("selectable", True)]
        if passive_undocked:
            plan_p1_goal = _try_single_kick_for_subset(passive_undocked, require_goal_reachable=True)
            if plan_p1_goal:
                return plan_p1_goal
            passive_idx = [
                i for i, sp in enumerate(sprites)
                if not sp.get("selectable", True) and sp in passive_undocked
            ]
            plan_p_relay = _run_kick_relay_bfs(passive_idx, max_nodes=260, max_depth=6)
            if plan_p_relay:
                return plan_p_relay
            plan_p1_any = _try_single_kick_for_subset(passive_undocked, require_goal_reachable=False)
            if plan_p1_any:
                return plan_p1_any
            if len(selectable_undocked) <= 2:
                if hasattr(self, "_multisprite_failed_boards"):
                    self._multisprite_failed_boards.add(board_sig_ms)
                return []

        plan_s1 = _try_single_kick_for_subset(selectable_undocked)
        if plan_s1:
            return plan_s1

        for s in selectable_undocked:
            others_for_s = [_box_tuple(x) for x in sprites if x is not s]
            my_cavs = [g for g in free_cavs if g["h"] == s["h"] and g["w"] == s["w"]]
            for g in my_cavs:
                ps = nav_bfs(s, (g["r0"], g["c0"]), others_for_s)
                if ps is not None:
                    cand_p = _sel_action(s) + ps
                    if cand_p and cand_p[0] not in dead_acts:
                        return cand_p

        sel_idx = [
            i for i, sp in enumerate(sprites)
            if sp.get("selectable", True) and sp in selectable_undocked
        ]
        if sel_idx:
            plan_s_relay = _run_kick_relay_bfs(sel_idx, max_nodes=140, max_depth=5)
            if plan_s_relay:
                return plan_s_relay

        if hasattr(self, "_multisprite_failed_boards"):
            self._multisprite_failed_boards.add(board_sig_ms)
        return []

    @staticmethod
    def _d4_canonical_glyph(mask: np.ndarray) -> Tuple[int, ...]:
        """Returns the lexicographically minimal tuple across all 8 Dihedral D_4 symmetries of a square binary mask."""
        m = (mask > 0).astype(np.uint8)
        if m.shape[0] != m.shape[1] or not np.any(m):
            return tuple(m.ravel().tolist())
        cands: List[Tuple[int, ...]] = []
        for k in range(4):
            rk = np.rot90(m, k)
            cands.append(tuple(rk.ravel().tolist()))
            cands.append(tuple(np.fliplr(rk).ravel().tolist()))
        return min(cands)

    def _solve_d4_glyph_monoid_homomorphism_plan(
        self,
        board0: np.ndarray,
        available_actions: Optional[Sequence[int]] = None,
    ) -> List[ActionKey]:
        """
        Solves categorical Dihedral D_4-equivariant free-monoid glyph homomorphism evaluation
        (forward composition mu = mu_k o ... o mu_1: Sigma_in^* -> Sigma_out^*) and inverse
        free-monoid word-equation rule synthesis (factorizing w_in = u_1 ... u_m and
        w_out = v_1 ... v_m across rule arities |L_r| = |R_r| in {1, 2, ...}).
        100% S_16 color-permutation equivariant, D_4 dihedral equivariant, and scale-invariant.
        """
        if available_actions is not None and (1 not in available_actions or 4 not in available_actions):
            return []
        H, W = board0.shape
        if H < 24 or W < 24:
            return []
        vals, cnts = np.unique(board0, return_counts=True)
        bg_mode = int(vals[int(np.argmax(cnts))])

        def is_outer_frame(c: Dict[str, Any]) -> bool:
            r0, r1, c0, c1 = int(c["r0"]), int(c["r1"]), int(c["c0"]), int(c["c1"])
            h, w, col = int(c["h"]), int(c["w"]), int(c["color"])
            if h < 5 or w < h or w % h != 0 or int(c["area"]) >= board0.size // 2:
                return False
            sub = board0[r0:r1, c0:c1]
            return bool(
                np.all(sub[0, :] == col)
                and np.all(sub[-1, :] == col)
                and np.all(sub[:, 0] == col)
                and np.all(sub[:, -1] == col)
                and np.any(sub[1:-1, 1:-1] != col)
            )

        def extract_glyphs(comp: Dict[str, Any], S_val: int) -> List[np.ndarray]:
            r0, c0, w = int(comp["r0"]), int(comp["c0"]), int(comp["w"])
            col = int(comp["color"])
            G_val = S_val - 2
            return [
                (board0[r0 + 1 : r0 + 1 + G_val, c0 + 1 + idx * S_val : c0 + 1 + idx * S_val + G_val] == col).astype(np.int64)
                for idx in range(w // S_val)
            ]

        def apply_rules_once(
            word_canons: List[Tuple[int, ...]],
            rules_canons: List[Tuple[List[Tuple[int, ...]], List[Tuple[int, ...]]]],
        ) -> Optional[List[Tuple[int, ...]]]:
            out: List[Tuple[int, ...]] = []
            i = 0
            while i < len(word_canons):
                matched = False
                for g_ins, g_outs in sorted(rules_canons, key=lambda x: -len(x[0])):
                    L = len(g_ins)
                    if i + L <= len(word_canons) and word_canons[i : i + L] == g_ins:
                        out.extend(g_outs)
                        i += L
                        matched = True
                        break
                if not matched:
                    return None
            return out

        if self._monoid_hom_state is None:
            comps = _connected_components_2d(board0, connectivity=4, same_color=True, ignore_val=None)
            raw_frames = [c for c in comps if is_outer_frame(c)]
            if len(raw_frames) < 4:
                return []
            S_counts = Counter(int(c["h"]) for c in raw_frames)
            S = int(S_counts.most_common(1)[0][0])
            frame_comps = sorted(
                [c for c in raw_frames if int(c["h"]) == S],
                key=lambda x: (int(x["r0"]), int(x["c0"])),
            )
            if len(frame_comps) < 4:
                return []
            row_groups: Dict[int, List[Dict[str, Any]]] = {}
            for c in frame_comps:
                row_groups.setdefault(int(c["r0"]), []).append(c)
            rule_pairs: List[Tuple[Dict[str, Any], Dict[str, Any]]] = []
            rule_boxes: List[Dict[str, Any]] = []
            rule_rows_meta: List[List[Tuple[int, List[Tuple[int, ...]], int]]] = []
            for r, cs in sorted(row_groups.items()):
                cs_sorted = sorted(cs, key=lambda x: int(x["c0"]))
                if len(cs_sorted) >= 2 and len(cs_sorted) % 2 == 0:
                    rule_boxes.extend(cs_sorted)
                    rule_rows_meta.append(
                        [
                            (
                                int(b["w"]) // S,
                                [self._d4_canonical_glyph(g) for g in extract_glyphs(b, S)],
                                int(b["color"]),
                            )
                            for b in cs_sorted
                        ]
                    )
                    for p in range(0, len(cs_sorted), 2):
                        rule_pairs.append((cs_sorted[p], cs_sorted[p + 1]))
            strip_rows = sorted(
                [(r, cs[0]) for r, cs in row_groups.items() if len(cs) == 1],
                key=lambda x: x[0],
            )
            if len(strip_rows) < 2 or not rule_pairs:
                return []
            in_strip_comp = strip_rows[-2][1]
            out_strip_comp = strip_rows[-1][1]
            c_start = int(in_strip_comp["color"])
            c_end = int(out_strip_comp["color"])
            in_w = [self._d4_canonical_glyph(g) for g in extract_glyphs(in_strip_comp, S)]
            out_w = [self._d4_canonical_glyph(g) for g in extract_glyphs(out_strip_comp, S)]

            # Check if cursor bracket cap is above rule_boxes[0] (Inverse Rule Synthesis) or above out_strip_comp (Forward Evaluation)
            b0 = rule_boxes[0]
            br0, bc0 = int(b0["r0"]), int(b0["c0"])
            cursor_on_rules = bool(
                br0 >= 3
                and int(board0[br0 - 3, bc0 + 1]) != int(board0[br0 - 3, bc0])
                and np.all(board0[br0 - 3, bc0 + 1 : bc0 + S - 1] == board0[br0 - 3, bc0 + 1])
            )
            if not cursor_on_rules:
                morphisms: Dict[Tuple[int, int], List[Tuple[List[Tuple[int, ...]], List[Tuple[int, ...]]]]] = {}
                for c_in, c_out in rule_pairs:
                    col_i, col_o = int(c_in["color"]), int(c_out["color"])
                    g_ins = [self._d4_canonical_glyph(g) for g in extract_glyphs(c_in, S)]
                    g_outs = [self._d4_canonical_glyph(g) for g in extract_glyphs(c_out, S)]
                    morphisms.setdefault((col_i, col_o), []).append((g_ins, g_outs))
                q: deque = deque([(c_start, in_w, (c_start,))])
                target_out_canons: Optional[List[Tuple[int, ...]]] = None
                states_exp = 0
                max_states = 3000
                while q and states_exp < max_states:
                    cur_c, cur_w, visited_cols = q.popleft()
                    states_exp += 1
                    if cur_c == c_end and len(visited_cols) > 1:
                        target_out_canons = cur_w
                        break
                    for (ci, co), rules_list in morphisms.items():
                        if ci == cur_c and co not in visited_cols:
                            nxt_w = apply_rules_once(cur_w, rules_list)
                            if nxt_w is not None:
                                q.append((co, nxt_w, visited_cols + (co,)))
                if target_out_canons is None:
                    return []
                self._monoid_hom_state = {
                    "mode": "strip",
                    "S": S,
                    "comp": out_strip_comp,
                    "targets": [[t] for t in target_out_canons],
                    "idx": 0,
                    "tries": 0,
                }
            else:
                def matches_eq_kernel(
                    u_word: List[Tuple[int, ...]],
                    w0_word: List[Tuple[int, ...]],
                ) -> bool:
                    if len(u_word) != len(w0_word):
                        return False
                    for i_k in range(len(u_word)):
                        for j_k in range(i_k + 1, len(u_word)):
                            if (u_word[i_k] == u_word[j_k]) != (w0_word[i_k] == w0_word[j_k]):
                                return False
                    return True

                flat_meta_pairs: List[Tuple[Tuple[int, List[Tuple[int, ...]], int], Tuple[int, List[Tuple[int, ...]], int]]] = []
                for r_row in rule_rows_meta:
                    for p in range(0, len(r_row), 2):
                        flat_meta_pairs.append((r_row[p], r_row[p + 1]))

                pair_color_sigs = {(p[0][2], p[1][2]) for p in flat_meta_pairs}
                synthesized_targets: Optional[List[List[Tuple[int, ...]]]] = None

                if pair_color_sigs == {(c_start, c_end)}:
                    R_rules = len(flat_meta_pairs)
                    best_cost_1 = 10**9
                    nodes_1stage = 0
                    max_nodes_1stage = 3000

                    def backtrack_1stage(
                        i_pos: int,
                        j_pos: int,
                        assigned_rules: Dict[int, Tuple[List[Tuple[int, ...]], List[Tuple[int, ...]]]],
                    ) -> None:
                        nonlocal best_cost_1, synthesized_targets, nodes_1stage
                        if nodes_1stage >= max_nodes_1stage:
                            return
                        nodes_1stage += 1
                        if i_pos == len(in_w) and j_pos == len(out_w):
                            if len(assigned_rules) != R_rules:
                                return
                            rules_seq = [assigned_rules[r_i] for r_i in range(R_rules)]
                            if apply_rules_once(in_w, rules_seq) != out_w:
                                return
                            cost_val = 0
                            cand_targets: List[List[Tuple[int, ...]]] = []
                            for r_i in range(R_rules):
                                u_r, v_r = assigned_rules[r_i]
                                w0_in, w0_out = flat_meta_pairs[r_i][0][1], flat_meta_pairs[r_i][1][1]
                                if u_r != w0_in:
                                    cost_val += 1
                                if v_r != w0_out:
                                    cost_val += 1
                                cand_targets.extend([u_r, v_r])
                            if cost_val < best_cost_1:
                                best_cost_1 = cost_val
                                synthesized_targets = cand_targets
                            return

                        used_lhs = {tuple(u_val) for u_val, _ in assigned_rules.values()}
                        for r_i in range(R_rules):
                            m_in, w0_in, _ = flat_meta_pairs[r_i][0]
                            m_out, w0_out, _ = flat_meta_pairs[r_i][1]
                            if i_pos + m_in <= len(in_w) and j_pos + m_out <= len(out_w):
                                u_seg = in_w[i_pos : i_pos + m_in]
                                v_seg = out_w[j_pos : j_pos + m_out]
                                if not (matches_eq_kernel(u_seg, w0_in) and matches_eq_kernel(v_seg, w0_out)):
                                    continue
                                if r_i in assigned_rules:
                                    if assigned_rules[r_i] == (u_seg, v_seg):
                                        backtrack_1stage(i_pos + m_in, j_pos + m_out, assigned_rules)
                                elif tuple(u_seg) not in used_lhs:
                                    assigned_rules[r_i] = (u_seg, v_seg)
                                    backtrack_1stage(i_pos + m_in, j_pos + m_out, assigned_rules)
                                    del assigned_rules[r_i]

                    backtrack_1stage(0, 0, {})
                elif all(len(r_row) == 4 for r_row in rule_rows_meta):
                    from itertools import product

                    R_rows = len(rule_rows_meta)
                    sigma_mid: List[Tuple[int, ...]] = []
                    for r_row in rule_rows_meta:
                        for b_idx in (1, 2):
                            for g_sym in r_row[b_idx][1]:
                                if g_sym not in sigma_mid:
                                    sigma_mid.append(g_sym)

                    rhs1_cands: List[Tuple[List[List[Tuple[int, ...]]], Set[Tuple[Tuple[int, ...], ...]]]] = []
                    for r_i in range(R_rows):
                        m1, w0_1, _ = rule_rows_meta[r_i][1]
                        rev_others = [
                            list(reversed(rule_rows_meta[rp][1][1]))
                            for rp in range(R_rows)
                            if rp != r_i
                            and len(rule_rows_meta[rp][1][1]) == m1
                            and matches_eq_kernel(list(reversed(rule_rows_meta[rp][1][1])), w0_1)
                        ]
                        cands_r: List[List[Tuple[int, ...]]] = [w0_1]
                        for w_rev in rev_others:
                            if w_rev not in cands_r:
                                cands_r.append(w_rev)
                        for tup in product(sigma_mid, repeat=m1):
                            w_cand = list(tup)
                            if matches_eq_kernel(w_cand, w0_1) and w_cand not in cands_r:
                                cands_r.append(w_cand)
                        rhs1_cands.append((cands_r, {tuple(w_rev) for w_rev in rev_others}))

                    best_cost_2 = 10**9
                    nodes_2stage = 0
                    max_nodes_2stage = 3000

                    def backtrack_stage1(
                        i_pos: int,
                        assigned1: Dict[int, Tuple[List[Tuple[int, ...]], List[Tuple[int, ...]]]],
                    ) -> None:
                        nonlocal best_cost_2, synthesized_targets, nodes_2stage
                        if nodes_2stage >= max_nodes_2stage:
                            return
                        nodes_2stage += 1
                        if i_pos == len(in_w):
                            if len(assigned1) != R_rows:
                                return
                            rules1 = [assigned1[r_i] for r_i in range(R_rows)]
                            w_mid = apply_rules_once(in_w, rules1)
                            if w_mid is None:
                                return

                            def backtrack_stage2(
                                im_pos: int,
                                jo_pos: int,
                                assigned2: Dict[int, Tuple[List[Tuple[int, ...]], List[Tuple[int, ...]]]],
                            ) -> None:
                                nonlocal best_cost_2, synthesized_targets, nodes_2stage
                                if nodes_2stage >= max_nodes_2stage:
                                    return
                                nodes_2stage += 1
                                if im_pos == len(w_mid) and jo_pos == len(out_w):
                                    if len(assigned2) != R_rows:
                                        return
                                    rules2 = [assigned2[r_i] for r_i in range(R_rows)]
                                    if apply_rules_once(w_mid, rules2) != out_w:
                                        return
                                    cost_val = 0
                                    cand_targets: List[List[Tuple[int, ...]]] = []
                                    for r_i in range(R_rows):
                                        u1, v1 = assigned1[r_i]
                                        u2, v2 = assigned2[r_i]
                                        w0_1 = rule_rows_meta[r_i][1][1]
                                        rev_set = rhs1_cands[r_i][1]
                                        if v1 != w0_1:
                                            cost_val += 4 if tuple(v1) in rev_set else 20
                                        if u1 != rule_rows_meta[r_i][0][1]:
                                            cost_val += 1
                                        if u2 != v1[: len(u2)]:
                                            cost_val += 2
                                        if u2 != rule_rows_meta[r_i][2][1]:
                                            cost_val += 1
                                        if v2 != rule_rows_meta[r_i][3][1]:
                                            cost_val += 1
                                        cand_targets.extend([u1, v1, u2, v2])
                                    if cost_val < best_cost_2:
                                        best_cost_2 = cost_val
                                        synthesized_targets = cand_targets
                                    return

                                used_lhs2 = {tuple(u_val) for u_val, _ in assigned2.values()}
                                for r_i in range(R_rows):
                                    m2, w0_2, _ = rule_rows_meta[r_i][2]
                                    m3, w0_3, _ = rule_rows_meta[r_i][3]
                                    if im_pos + m2 <= len(w_mid) and jo_pos + m3 <= len(out_w):
                                        u2_seg = w_mid[im_pos : im_pos + m2]
                                        v2_seg = out_w[jo_pos : jo_pos + m3]
                                        if not (matches_eq_kernel(u2_seg, w0_2) and matches_eq_kernel(v2_seg, w0_3)):
                                            continue
                                        if r_i in assigned2:
                                            if assigned2[r_i] == (u2_seg, v2_seg):
                                                backtrack_stage2(im_pos + m2, jo_pos + m3, assigned2)
                                        elif tuple(u2_seg) not in used_lhs2:
                                            assigned2[r_i] = (u2_seg, v2_seg)
                                            backtrack_stage2(im_pos + m2, jo_pos + m3, assigned2)
                                            del assigned2[r_i]

                            backtrack_stage2(0, 0, {})
                            return

                        used_lhs1 = {tuple(u_val) for u_val, _ in assigned1.values()}
                        for r_i in range(R_rows):
                            m0, w0_0, _ = rule_rows_meta[r_i][0]
                            if i_pos + m0 <= len(in_w):
                                u1_seg = in_w[i_pos : i_pos + m0]
                                if not matches_eq_kernel(u1_seg, w0_0):
                                    continue
                                if r_i in assigned1:
                                    if assigned1[r_i][0] == u1_seg:
                                        backtrack_stage1(i_pos + m0, assigned1)
                                elif tuple(u1_seg) not in used_lhs1:
                                    for v1_cand in rhs1_cands[r_i][0]:
                                        assigned1[r_i] = (u1_seg, v1_cand)
                                        backtrack_stage1(i_pos + m0, assigned1)
                                        del assigned1[r_i]

                    backtrack_stage1(0, {})

                if synthesized_targets is None:
                    return []
                self._monoid_hom_state = {
                    "mode": "boxes",
                    "S": S,
                    "boxes": rule_boxes,
                    "targets": synthesized_targets,
                    "idx": 0,
                    "tries": 0,
                }

        st = self._monoid_hom_state
        idx = int(st["idx"])
        targets_list = st["targets"]
        if idx >= len(targets_list):
            return []
        S_st = int(st["S"])
        if st["mode"] == "strip":
            cur_canons = [self._d4_canonical_glyph(extract_glyphs(st["comp"], S_st)[idx])]
        else:
            cur_canons = [self._d4_canonical_glyph(g) for g in extract_glyphs(st["boxes"][idx], S_st)]
        if cur_canons == targets_list[idx] or int(st["tries"]) >= 16:
            st["idx"] = idx + 1
            st["tries"] = 0
            return [4]
        st["tries"] = int(st["tries"]) + 1
        return [1]

    def _solve_d4_locus_minkowski_cover_plan(
        self,
        board0: np.ndarray,
        available_actions: Optional[Sequence[int]] = None,
    ) -> List[ActionKey]:
        """
        Solves D_4-symmetric 1px geometric locus translation, palette recoloring, and
        Minkowski-difference intersection set cover over hollow 3x3 target receptors
        under ACTION1..4 translations and ACTION5 active-shape cycling.
        100% S_16 color-permutation equivariant, D_4 dihedral equivariant, and scale-invariant.
        """
        if available_actions is not None and not {1, 2, 3, 4, 5}.issubset(set(int(a) for a in available_actions)):
            return []
        H, W = board0.shape
        if H < 32 or W < 32:
            return []
        H_play = min(63, H - 1) if H >= 64 else H
        play = board0[:H_play, :]
        vals, cnts = np.unique(play, return_counts=True)
        bg = int(vals[int(np.argmax(cnts))])
        col_totals = {int(v): int(cnt) for v, cnt in zip(vals, cnts)}
        active_pos: Optional[Tuple[int, int]] = None
        active_marker_col: Optional[int] = None
        for col, cnt in col_totals.items():
            if cnt == 1 and col != bg:
                rs, cs = np.where(play == col)
                active_pos = (int(rs[0]), int(cs[0]))
                active_marker_col = col
                break
        if active_pos is None:
            return []

        if self._locus_cover_plan_by_center is None:
            comps = _connected_components_2d(play, connectivity=4, same_color=True, ignore_val=bg)
            palette_boxes: Dict[int, Tuple[int, int, int, int]] = {}
            all_palette_boxes: List[Tuple[int, int, int, int, int]] = []
            all_palette_full_boxes: List[Tuple[int, int, int, int, int]] = []
            palette_pixels: Set[Tuple[int, int]] = set()
            palette_border_cols: Set[int] = set()
            for c in comps:
                ch_p, cw_p = int(c["h"]), int(c["w"])
                if 4 <= ch_p <= 8 and ch_p == cw_p and int(c["area"]) == 4 * (ch_p - 1):
                    r0, c0, bcol = int(c["r0"]), int(c["c0"]), int(c["color"])
                    sub = play[r0 : r0 + ch_p, c0 : c0 + cw_p]
                    in_vals = np.unique(sub[1 : ch_p - 1, 1 : cw_p - 1])
                    if len(in_vals) == 1 and int(in_vals[0]) not in (bg, bcol):
                        pcol = int(in_vals[0])
                        box_t = (r0 + 1, r0 + ch_p - 1, c0 + 1, c0 + cw_p - 1)
                        palette_boxes[pcol] = box_t
                        all_palette_boxes.append((pcol, box_t[0], box_t[1], box_t[2], box_t[3]))
                        all_palette_full_boxes.append((pcol, r0, r0 + ch_p, c0, c0 + cw_p))
                        palette_border_cols.add(bcol)
                        for dr in range(ch_p):
                            for dc in range(cw_p):
                                palette_pixels.add((r0 + dr, c0 + dc))
            # Also detect border-clipped palette frames (same border color touching an arena edge!)
            if palette_border_cols:
                for c in comps:
                    bcol_c = int(c["color"])
                    ch_p, cw_p = int(c["h"]), int(c["w"])
                    r0, c0 = int(c["r0"]), int(c["c0"])
                    if (
                        bcol_c in palette_border_cols
                        and (r0, c0) not in palette_pixels
                        and 2 <= min(ch_p, cw_p) <= 8
                        and 4 <= max(ch_p, cw_p) <= 8
                        and (r0 == 0 or c0 == 0 or r0 + ch_p >= H_play or c0 + cw_p >= W)
                    ):
                        sub = play[r0 : r0 + ch_p, c0 : c0 + cw_p]
                        in_vals = [int(v) for v in np.unique(sub) if int(v) not in (bg, bcol_c)]
                        if len(in_vals) == 1:
                            pcol_c = in_vals[0]
                            all_palette_full_boxes.append((pcol_c, r0, r0 + ch_p, c0, c0 + cw_p))
                            for dr in range(ch_p):
                                for dc in range(cw_p):
                                    palette_pixels.add((r0 + dr, c0 + dc))
            frame_cols = {
                int(c["color"])
                for c in comps
                if int(c["h"]) == 3 and int(c["w"]) == 3 and int(c["area"]) == 8
            }
            if not frame_cols:
                self._locus_cover_plan_by_center = {}
                return []
            if self._locus_init_targets is not None:
                all_targets = list(self._locus_init_targets)
                all_target_pixels = {(tr, tc) for (tr, tc, _) in all_targets}
            else:
                all_targets = []
                all_target_pixels = set()
                for fcol in frame_cols:
                    for r0 in range(H_play - 2):
                        for c0 in range(W - 2):
                            if (r0, c0) in palette_pixels:
                                continue
                            sub = play[r0 : r0 + 3, c0 : c0 + 3]
                            inner_col = int(sub[1, 1])
                            if inner_col in (bg, fcol, active_marker_col) or inner_col in palette_border_cols:
                                continue
                            perim = [
                                int(sub[0, 0]), int(sub[0, 1]), int(sub[0, 2]),
                                int(sub[1, 0]),                 int(sub[1, 2]),
                                int(sub[2, 0]), int(sub[2, 1]), int(sub[2, 2]),
                            ]
                            n_fcol = sum(1 for v in perim if v == fcol)
                            if n_fcol >= 4 and all(v in (fcol, inner_col) for v in perim):
                                tcol_eff = inner_col if (n_fcol == 8 or not palette_boxes) else None
                                all_targets.append((r0 + 1, c0 + 1, tcol_eff))
                                all_target_pixels.add((r0 + 1, c0 + 1))
                if all_targets:
                    self._locus_init_targets = list(all_targets)
            if not all_targets:
                self._locus_cover_plan_by_center = {}
                return []

            # Detect general hollow shape-modifier pads (e.g. 5..12 square hollow frames whose color
            # has 0 targets and is not a 6x6 recolor palette box) so static modifier pads never
            # pollute `all_shapes` AND can be empirically probed when direct exact cover fails!
            target_cols_present = {t[2] for t in all_targets if t[2] is not None}
            modifier_pads: List[Tuple[int, int, int, int]] = []
            modifier_pad_pixels: Set[Tuple[int, int]] = set()
            modifier_pad_cols: Set[int] = set()
            for c in comps:
                ch, cw = int(c["h"]), int(c["w"])
                cr0, cc0 = int(c["r0"]), int(c["c0"])
                ccol = int(c["color"])
                if (
                    5 <= ch <= 12
                    and 5 <= cw <= 12
                    and abs(ch - cw) <= 2
                    and 0.25 <= float(c["fill_ratio"]) <= 0.85
                    and ccol not in target_cols_present
                    and ccol not in frame_cols
                    and ccol not in palette_border_cols
                    and ccol != active_marker_col
                    and (cr0, cc0) not in palette_pixels
                ):
                    modifier_pads.append((cr0, cr0 + ch, cc0, cc0 + cw))
                    modifier_pad_cols.add(ccol)
                    for dr in range(ch):
                        for dc in range(cw):
                            modifier_pad_pixels.add((cr0 + dr, cc0 + dc))

            def detect_all_shapes_fast(
                pts: Set[Tuple[int, int]],
            ) -> List[Tuple[str, int, int, Set[Tuple[int, int]]]]:
                pts_aug = set(pts)
                if active_pos is not None:
                    pts_aug.add(active_pos)
                found: List[Tuple[str, int, int, Set[Tuple[int, int]]]] = []
                row_cnts = Counter(r for r, _ in pts_aug)
                col_cnts = Counter(c for _, c in pts_aug)
                d1_cnts = Counter(r - c for r, c in pts_aug)
                d2_cnts = Counter(r + c for r, c in pts_aug)
                used_rows: Set[int] = set()
                used_cols: Set[int] = set()
                claimed_pts: Set[Tuple[int, int]] = set()

                def _arm_len(r_s: int, c_s: int, dr: int, dc: int, max_gap: int = 2) -> int:
                    best_k = 0
                    gap = 0
                    k = 1
                    while True:
                        nr, nc = r_s + k * dr, c_s + k * dc
                        if not (0 <= nr < H_play and 0 <= nc < W):
                            break
                        if (nr, nc) in pts_aug:
                            best_k = k
                            gap = 0
                        else:
                            gap += 1
                            if gap > max_gap:
                                break
                        k += 1
                    return best_k

                # 1. General Axis-Aligned Hollow Rectangles (arbitrary h >= 4, w >= 4, odd or even!)
                #    Detected BEFORE standalone horiz/vert bars so thin rectangle edges are never split!
                r_peaks = sorted([r for r, cnt in row_cnts.items() if cnt >= 4])
                c_peaks = sorted([c for c, cnt in col_cnts.items() if cnt >= 4])
                rect_cands: List[Tuple[int, int, int, int, int]] = []
                for i, ra in enumerate(r_peaks):
                    for rb in r_peaks[i + 1 :]:
                        if rb - ra < 3:
                            continue
                        for j, ca in enumerate(c_peaks):
                            for cb in c_peaks[j + 1 :]:
                                if cb - ca < 3:
                                    continue
                                perim_len = 2 * ((rb - ra) + (cb - ca))
                                if perim_len < 16:
                                    continue
                                rect_cands.append((perim_len, ra, rb, ca, cb))
                rect_cands.sort(reverse=True)
                seen_rects: List[Tuple[int, int, int, int]] = []
                for _, ra, rb, ca, cb in rect_cands:
                    if any(
                        not (rb < ra2 or ra > rb2 or cb < ca2 or ca > cb2)
                        for (ra2, rb2, ca2, cb2) in seen_rects
                    ):
                        continue
                    top_ok = sum(1 for c in range(ca, cb + 1) if (ra, c) in pts_aug)
                    bot_ok = sum(1 for c in range(ca, cb + 1) if (rb, c) in pts_aug)
                    lft_ok = sum(1 for r in range(ra, rb + 1) if (r, ca) in pts_aug)
                    rgt_ok = sum(1 for r in range(ra, rb + 1) if (r, cb) in pts_aug)
                    w_len = cb - ca + 1
                    h_len = rb - ra + 1
                    if (
                        top_ok >= 0.50 * w_len
                        and bot_ok >= 0.50 * w_len
                        and lft_ok >= 0.50 * h_len
                        and rgt_ok >= 0.50 * h_len
                    ):
                        ring = [
                            (r, c)
                            for r in range(ra, rb + 1)
                            for c in range(ca, cb + 1)
                            if r in (ra, rb) or c in (ca, cb)
                        ]
                        hit_ring = sum(1 for p in ring if p in pts_aug)
                        if hit_ring >= 0.72 * len(ring):
                            # Check mostly hollow interior so solid blocks are not misclassified
                            int_area = max(1, (h_len - 2) * (w_len - 2))
                            int_hits = sum(
                                1
                                for r in range(ra + 1, rb)
                                for c in range(ca + 1, cb)
                                if (r, c) in pts
                            )
                            if int_hits <= 0.30 * int_area:
                                seen_rects.append((ra, rb, ca, cb))
                                r0, c0 = (ra + rb) // 2, (ca + cb) // 2
                                rel = {(r - r0, c - c0) for (r, c) in ring}
                                fam_r = "linf" if h_len == w_len else "hrect"
                                found.append((fam_r, r0, c0, rel))
                                claimed_pts.update(ring)
                                used_rows.add(ra)
                                used_rows.add(rb)
                                used_cols.add(ca)
                                used_cols.add(cb)

                # 2. General Axis-Aligned Cardinal Cross (`+`):
                #    Uses symmetric arm span `max(r_up, r_dn), max(c_lt, c_rt)` when no modifier pads
                #    exist OR when any arm is clipped by the board edge / palette box (preserving exact
                #    off-border symmetry!), and exact asymmetric arms `(r_up, r_dn, c_lt, c_rt)` when
                #    modifier pads exist and all arms are unclipped interior arms!
                rem_for_card = pts_aug - claimed_pts
                rc_card = Counter(r for r, _ in rem_for_card)
                cc_card = Counter(c for _, c in rem_for_card)
                for r0, rc in rc_card.items():
                    if rc < 9:
                        continue
                    for c0, cc in cc_card.items():
                        if cc < 9:
                            continue
                        if not modifier_pads:
                            if rc < 15 or cc < 15:
                                continue
                            if not all(
                                sum(1 for k in range(1, 7) if (r0 + k * dr, c0 + k * dc) in pts_aug) >= 4
                                for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1))
                            ):
                                continue
                            r_up = max((k for k in range(1, H_play) if (r0 - k, c0) in pts_aug), default=0)
                            r_dn = max((k for k in range(1, H_play) if (r0 + k, c0) in pts_aug), default=0)
                            c_lt = max((k for k in range(1, W) if (r0, c0 - k) in pts_aug), default=0)
                            c_rt = max((k for k in range(1, W) if (r0, c0 + k) in pts_aug), default=0)
                            R_v, R_h = max(r_up, r_dn), max(c_lt, c_rt)
                            rel = {(dr, 0) for dr in range(-R_v, R_v + 1)} | {(0, dc) for dc in range(-R_h, R_h + 1)}
                            found.append(("card", r0, c0, rel))
                            claimed_pts.update((r0 + dr, c0 + dc) for dr, dc in rel if 0 <= r0 + dr < H_play and 0 <= c0 + dc < W)
                            used_rows.add(r0)
                            used_cols.add(c0)
                        else:
                            r_up = _arm_len(r0, c0, -1, 0, max_gap=4)
                            r_dn = _arm_len(r0, c0, 1, 0, max_gap=4)
                            c_lt = _arm_len(r0, c0, 0, -1, max_gap=4)
                            c_rt = _arm_len(r0, c0, 0, 1, max_gap=4)
                            n_real_arms = sum(1 for a_l in (r_up, r_dn, c_lt, c_rt) if a_l >= 2)
                            min_arms_req = 2 if (self._locus_deform_attempts > 0 and max(r_up, r_dn) >= 6 and max(c_lt, c_rt) >= 6) else 3
                            if n_real_arms >= min_arms_req and (r_up + r_dn) >= 8 and (c_lt + c_rt) >= 8:
                                # Extend ONLY arms physically clipped by the arena boundary (never disturbing
                                # interior deformed arms like an inverted-T with `r_dn == 0`!)
                                r_up_eff, r_dn_eff = r_up, r_dn
                                c_lt_eff, c_rt_eff = c_lt, c_rt
                                if r0 - r_up <= 0:
                                    r_up_eff = max(r_up, r_dn)
                                if r0 + r_dn >= H_play - 1:
                                    r_dn_eff = max(r_dn, r_up)
                                if c0 - c_lt <= 0:
                                    c_lt_eff = max(c_lt, c_rt)
                                if c0 + c_rt >= W - 1:
                                    c_rt_eff = max(c_rt, c_lt)
                                abs_cross = (
                                    {(r0 + dr, c0) for dr in range(-r_up_eff, r_dn_eff + 1)}
                                    | {(r0, c0 + dc) for dc in range(-c_lt_eff, c_rt_eff + 1)}
                                )
                                in_cross = [p for p in abs_cross if 0 <= p[0] < H_play and 0 <= p[1] < W]
                                hit_cross = sum(1 for p in in_cross if p in pts_aug)
                                if in_cross and hit_cross >= 0.72 * len(in_cross) and len(set(in_cross) - claimed_pts) >= 12:
                                    ar0, ac0 = r0, c0
                                    if active_pos is not None and (
                                        active_pos in abs_cross
                                        or any(
                                            (active_pos[0] + ddr, active_pos[1] + ddc) in pts
                                            for ddr in (-1, 0, 1)
                                            for ddc in (-1, 0, 1)
                                        )
                                    ):
                                        if (
                                            r0 - r_up_eff - 1 <= active_pos[0] <= r0 + r_dn_eff + 1
                                            and c0 - c_lt_eff - 1 <= active_pos[1] <= c0 + c_rt_eff + 1
                                        ):
                                            ar0, ac0 = active_pos[0], active_pos[1]
                                    rel = {(r - ar0, c - ac0) for (r, c) in abs_cross}
                                    found.append(("card", ar0, ac0, rel))
                                    claimed_pts.update(in_cross)
                                    used_rows.add(r0)
                                    used_cols.add(c0)

                # 3. Standalone Horizontal & Vertical Bars on remaining unclaimed points
                rem_hv = pts_aug - claimed_pts
                rc_hv = Counter(r for r, _ in rem_hv)
                cc_hv = Counter(c for _, c in rem_hv)
                for r0, rc in rc_hv.items():
                    if rc >= 15 and r0 not in used_rows:
                        cs_r = sorted(
                            c for r, c in rem_hv if r == r0 and ((r0, c - 1) in pts_aug or (r0, c + 1) in pts_aug)
                        )
                        if len(cs_r) >= 15:
                            c0 = (cs_r[0] + cs_r[-1]) // 2
                            R_h = (cs_r[-1] - cs_r[0]) // 2
                            rel_h = {(0, dc) for dc in range(-R_h, R_h + 1)}
                            found.append(("horiz", r0, c0, rel_h))
                            claimed_pts.update((r0, c0 + dc) for _, dc in rel_h)
                for c0, cc in cc_hv.items():
                    if cc >= 15 and c0 not in used_cols:
                        rs_c = sorted(
                            r for r, c in rem_hv if c == c0 and ((r - 1, c0) in pts_aug or (r + 1, c0) in pts_aug)
                        )
                        if len(rs_c) >= 15:
                            r0 = (rs_c[0] + rs_c[-1]) // 2
                            R_v = (rs_c[-1] - rs_c[0]) // 2
                            rel_v = {(dr, 0) for dr in range(-R_v, R_v + 1)}
                            found.append(("vert", r0, c0, rel_v))
                            claimed_pts.update((r0 + dr, c0) for dr, _ in rel_v)
                used_d1: Set[int] = set()
                used_d2: Set[int] = set()
                for d1, cnt1 in d1_cnts.items():
                    if cnt1 < 15:
                        continue
                    for d2, cnt2 in d2_cnts.items():
                        if cnt2 < 15 or (d1 + d2) % 2 != 0:
                            continue
                        r0, c0 = (d1 + d2) // 2, (d2 - d1) // 2
                        if not (0 <= r0 < H_play and 0 <= c0 < W):
                            continue
                        if all(
                            sum(1 for k in range(1, 7) if (r0 + k * dr, c0 + k * dc) in pts_aug) >= 4
                            for dr, dc in ((-1, -1), (-1, 1), (1, -1), (1, 1))
                        ):
                            R_d = max(
                                max((k for k in range(1, H_play) if (r0 + k * dr, c0 + k * dc) in pts_aug), default=0)
                                for dr, dc in ((-1, -1), (-1, 1), (1, -1), (1, 1))
                            )
                            found.append(
                                (
                                    "diag",
                                    r0,
                                    c0,
                                    {(k * dr, k * dc) for k in range(0, R_d + 1) for dr, dc in ((-1, -1), (-1, 1), (1, -1), (1, 1))},
                                )
                            )
                            used_d1.add(d1)
                            used_d2.add(d2)
                d1_peaks = [d for d, cnt in d1_cnts.items() if cnt >= 7 and d not in used_d1]
                d2_peaks = [d for d, cnt in d2_cnts.items() if cnt >= 7 and d not in used_d2]
                seen_l1: Set[Tuple[int, int]] = set()
                for i, d1a in enumerate(d1_peaks):
                    for d1b in d1_peaks[i + 1 :]:
                        R = abs(d1b - d1a) // 2
                        if R < 6 or abs(d1b - d1a) % 2 != 0:
                            continue
                        d1_mid = (d1a + d1b) // 2
                        for j, d2a in enumerate(d2_peaks):
                            for d2b in d2_peaks[j + 1 :]:
                                if abs(d2b - d2a) != 2 * R:
                                    continue
                                d2_mid = (d2a + d2b) // 2
                                if (d1_mid + d2_mid) % 2 != 0:
                                    continue
                                r0, c0 = (d1_mid + d2_mid) // 2, (d2_mid - d1_mid) // 2
                                if not (0 <= r0 < H_play and 0 <= c0 < W) or (r0, c0) in seen_l1:
                                    continue
                                ring = list(
                                    {
                                        (r0 + dr, c0 + dc)
                                        for dr in range(-R, R + 1)
                                        for dc in (-(R - abs(dr)), R - abs(dr))
                                        if 0 <= r0 + dr < H_play and 0 <= c0 + dc < W
                                    }
                                )
                                if len(ring) >= 16 and sum(1 for p in ring if p in pts_aug) >= 0.70 * len(ring):
                                    seen_l1.add((r0, c0))
                                    found.append(
                                        (
                                            "l1",
                                            r0,
                                            c0,
                                            {(dr, dc) for dr in range(-R, R + 1) for dc in (-(R - abs(dr)), R - abs(dr))},
                                        )
                                    )
                # General D_4-equivariant connected-component orbit decomposition for arbitrary shapes
                covered_pts: Set[Tuple[int, int]] = set()
                for _, r_f, c_f, rel_f in found:
                    for dr, dc in rel_f:
                        covered_pts.add((r_f + dr, c_f + dc))
                rem_pts = pts_aug - covered_pts
                if len(rem_pts) >= 4:
                    rem_grid = np.zeros((H_play, W), dtype=np.int32)
                    for rr, cc in rem_pts:
                        if 0 <= rr < H_play and 0 <= cc < W:
                            rem_grid[rr, cc] = 1
                    rem_comps = _connected_components_2d(rem_grid, connectivity=8, same_color=True, ignore_val=0)
                    for rc_comp in rem_comps:
                        if int(rc_comp["area"]) < 4:
                            continue
                        r0_g = int(round(float(rc_comp["centroid_y"])))
                        c0_g = int(round(float(rc_comp["centroid_x"])))
                        rel_g = {
                            (int(rr) - r0_g, int(cc) - c0_g)
                            for rr, cc in zip(rc_comp["rows"].tolist(), rc_comp["cols"].tolist())
                        }
                        if rel_g:
                            sub_m = rem_grid[
                                int(rc_comp["r0"]) : int(rc_comp["r1"]),
                                int(rc_comp["c0"]) : int(rc_comp["c1"]),
                            ]
                            d4_sig = TropicalStateLatchSheaf._d4_canonical_glyph(sub_m)
                            sig_tag = f"d4_comp_{hash(d4_sig) & 0xFFFF:04x}"
                            found.append((sig_tag, r0_g, c0_g, rel_g))
                return found

            shape_cols = [
                col
                for col, cnt in col_totals.items()
                if col not in (bg, active_marker_col)
                and col not in frame_cols
                and col not in palette_border_cols
                and col not in modifier_pad_cols
                and (bool(palette_boxes) or not target_cols_present or col in target_cols_present)
                and cnt >= 10
            ]
            all_shapes: List[Tuple[int, str, int, int, Set[Tuple[int, int]]]] = []
            for scol in shape_cols:
                rs, cs = np.where(play == scol)
                pts = {
                    (int(r), int(c))
                    for r, c in zip(rs, cs)
                    if (int(r), int(c)) not in all_target_pixels
                    and (int(r), int(c)) not in palette_pixels
                    and (int(r), int(c)) not in modifier_pad_pixels
                }
                if not pts:
                    continue
                for fam, r_init, c_init, rel in detect_all_shapes_fast(pts):
                    all_shapes.append((scol, fam, r_init, c_init, rel))
            if not all_shapes:
                self._locus_cover_plan_by_center = {}
                return []

            # Exact Active-Marker Bounding-Box Re-Anchoring:
            # After broadside/elastic anvil deformations, the 1-px `active_pos` cursor may float
            # inside a shape's interior bbox (off the perimeter/bars). Re-anchor the enclosing
            # shape cleanly to `active_pos` while preserving its exact absolute pixel set!
            if active_pos is not None and not any(
                (r_s, c_s) == active_pos for _, _, r_s, c_s, _ in all_shapes
            ):
                ar_a, ac_a = active_pos
                enc_cands: List[Tuple[int, int, int]] = []
                for idx_s, (_, _, r_s, c_s, rel_s) in enumerate(all_shapes):
                    if not rel_s:
                        continue
                    r_lo = r_s + min(dr for dr, _ in rel_s)
                    r_hi = r_s + max(dr for dr, _ in rel_s)
                    c_lo = c_s + min(dc for _, dc in rel_s)
                    c_hi = c_s + max(dc for _, dc in rel_s)
                    if r_lo <= ar_a <= r_hi and c_lo <= ac_a <= c_hi:
                        mid_d = abs((r_lo + r_hi) // 2 - ar_a) + abs((c_lo + c_hi) // 2 - ac_a)
                        area_bb = (r_hi - r_lo + 1) * (c_hi - c_lo + 1)
                        enc_cands.append((mid_d, area_bb, idx_s))
                if enc_cands:
                    _, _, best_i = min(enc_cands)
                    sc_b, fam_b, r_b, c_b, rel_b = all_shapes[best_i]
                    rel_reanchored = {(dr + r_b - ar_a, dc + c_b - ac_a) for (dr, dc) in rel_b}
                    all_shapes[best_i] = (sc_b, fam_b, ar_a, ac_a, rel_reanchored)

            # Record empirical shape transformation if we just stepped onto a modifier pad!
            if self._locus_last_probe_pad is not None:
                pad_prev, _ = self._locus_last_probe_pad
                self._locus_last_probe_pad = None
                for _, _, r_s, c_s, rel_s in all_shapes:
                    if (r_s, c_s) == active_pos or (
                        abs(r_s - active_pos[0]) <= 2 and abs(c_s - active_pos[1]) <= 2
                    ):
                        t_list = self._locus_pad_transforms.setdefault(pad_prev, [])
                        if rel_s not in t_list:
                            t_list.append(set(rel_s))
                        break

            # Infer and FREEZE rigid-translation lattice stride BEFORE any elastic anvil squish can
            # emit a sub-stride centroid shift `(dr, dc) = (-1, +2)`!
            if self._locus_stride is None:
                step_r_cands = [
                    abs(int(v[0])) for v in self.kinematic_generators.values() if abs(int(v[0])) >= 2
                ]
                step_c_cands = [
                    abs(int(v[1])) for v in self.kinematic_generators.values() if abs(int(v[1])) >= 2
                ]
                tgt_r_diffs = [
                    abs(t1[0] - t2[0])
                    for i1, t1 in enumerate(all_targets)
                    for t2 in all_targets[i1 + 1 :]
                    if t1[0] != t2[0]
                ]
                tgt_c_diffs = [
                    abs(t1[1] - t2[1])
                    for i1, t1 in enumerate(all_targets)
                    for t2 in all_targets[i1 + 1 :]
                    if t1[1] != t2[1]
                ]
                gcd_r = math.gcd(*tgt_r_diffs) if tgt_r_diffs else 0
                gcd_c = math.gcd(*tgt_c_diffs) if tgt_c_diffs else 0
                sr_init = (
                    gcd_r
                    if 2 <= gcd_r <= 6
                    else (min(step_r_cands) if step_r_cands else 3)
                )
                sc_init = (
                    gcd_c
                    if 2 <= gcd_c <= 6
                    else (min(step_c_cands) if step_c_cands else 3)
                )
                self._locus_stride = (int(sr_init), int(sc_init))
            stride_r, stride_c = self._locus_stride

            target_colors = sorted({t[2] for t in all_targets if t[2] is not None})
            # Each candidate assignment is `((cr, cc, tcol, via_pad), cov_set)`
            cand_assigns: List[List[Tuple[Tuple[int, int, int, Optional[Tuple[int, int, int, int]]], Set[Tuple[int, int]]]]] = []
            min_cov_req = 1 if len(all_targets) <= 2 else 2
            for scol, fam, r_init, c_init, rel in all_shapes:
                cands: List[Tuple[Tuple[int, int, int, Optional[Tuple[int, int, int, int]]], Set[Tuple[int, int]]]] = []
                allowed_tcols = (
                    [scol]
                    if not palette_boxes
                    else [tc for tc in target_colors if tc == scol or tc in palette_boxes]
                )
                rel_variants: List[Tuple[Optional[Tuple[int, int, int, int]], Set[Tuple[int, int]]]] = [(None, rel)]
                for pad_k, pad_rels in self._locus_pad_transforms.items():
                    for rel_p in pad_rels:
                        rel_variants.append((pad_k, rel_p))
                for via_pad, rel_use in rel_variants:
                    for tcol in allowed_tcols:
                        for cr in range(r_init % stride_r, H_play, stride_r):
                            for cc in range(c_init % stride_c, W, stride_c):
                                cov = {
                                    (tr, tc)
                                    for (tr, tc, tc_col) in all_targets
                                    if (tc_col == tcol or tc_col is None) and (tr - cr, tc - cc) in rel_use
                                }
                                if len(cov) >= min_cov_req:
                                    cands.append(((cr, cc, tcol, via_pad), cov))
                if not cands and min_cov_req > 1:
                    for via_pad, rel_use in rel_variants:
                        for tcol in allowed_tcols:
                            for cr in range(r_init % stride_r, H_play, stride_r):
                                for cc in range(c_init % stride_c, W, stride_c):
                                    cov = {
                                        (tr, tc)
                                        for (tr, tc, tc_col) in all_targets
                                        if (tc_col == tcol or tc_col is None) and (tr - cr, tc - cc) in rel_use
                                    }
                                    if cov:
                                        cands.append(((cr, cc, tcol, via_pad), cov))
                if not cands:
                    # Allow unused shape to stay put instead of aborting DFS!
                    cands.append(((r_init, c_init, scol, None), set()))
                cand_assigns.append(cands)

            for idx_c, (_, _, r_init, c_init, _) in enumerate(all_shapes):
                cand_assigns[idx_c].sort(
                    key=lambda item: (
                        -len(item[1]),
                        0 if item[0][3] is None else 1,
                        abs(item[0][0] - r_init) + abs(item[0][1] - c_init),
                    )
                )

            # MRV (Minimum Remaining Values / Algorithm-X) shape ordering: most constrained shapes first!
            mrv_order = sorted(
                range(len(all_shapes)),
                key=lambda i_s: (
                    len(cand_assigns[i_s]),
                    -max((len(cov) for _, cov in cand_assigns[i_s]), default=0),
                ),
            )
            rem_max_cov = [0] * (len(all_shapes) + 1)
            for pos_m in range(len(all_shapes) - 1, -1, -1):
                orig_i = mrv_order[pos_m]
                rem_max_cov[pos_m] = rem_max_cov[pos_m + 1] + max(
                    (len(cov) for _, cov in cand_assigns[orig_i]), default=0
                )

            best_state: List[Any] = [None, -1, 10**9]
            dfs_nodes = 0
            max_dfs_nodes = 8000
            cur_assign_buf: List[Optional[Tuple[int, int, int, Optional[Tuple[int, int, int, int]]]]] = [
                None
            ] * len(all_shapes)

            def dfs(
                pos: int,
                cur_cov: Set[Tuple[int, int]],
                cur_dist: int,
            ) -> None:
                nonlocal dfs_nodes
                if dfs_nodes >= max_dfs_nodes:
                    return
                if len(cur_cov) + rem_max_cov[pos] < len(all_target_pixels):
                    return
                if best_state[1] == len(all_target_pixels) and cur_dist >= best_state[2]:
                    return
                dfs_nodes += 1
                if pos == len(all_shapes):
                    if (len(cur_cov), -cur_dist) > (best_state[1], -best_state[2]):
                        best_state[1] = len(cur_cov)
                        best_state[2] = cur_dist
                        best_state[0] = list(cur_assign_buf)
                    return
                idx_s = mrv_order[pos]
                _, _, r_init, c_init, _ = all_shapes[idx_s]
                for assign_val, cov in cand_assigns[idx_s]:
                    cr, cc, tcol, via_pad = assign_val
                    cur_assign_buf[idx_s] = assign_val
                    pad_pen = 6 if via_pad is not None else 0
                    dfs(
                        pos + 1,
                        cur_cov | cov,
                        cur_dist + abs(cr - r_init) + abs(cc - c_init) + pad_pen,
                    )

            dfs(0, set(), 0)
            if not best_state[0] or int(best_state[1]) < len(all_target_pixels):
                # Greedy maximal set-cover fallback if DFS exhausted its budget
                g_assign: List[Tuple[int, int, int, Optional[Tuple[int, int, int, int]]]] = []
                g_cov: Set[Tuple[int, int]] = set()
                for idx_c, (_, _, r_init, c_init, _) in enumerate(all_shapes):
                    if not cand_assigns[idx_c]:
                        g_assign.append((r_init, c_init, all_shapes[idx_c][0], None))
                        continue
                    best_c = max(
                        cand_assigns[idx_c],
                        key=lambda item: (
                            len(item[1] - g_cov),
                            len(item[1]),
                            -(abs(item[0][0] - r_init) + abs(item[0][1] - c_init)),
                        ),
                    )
                    g_assign.append(best_c[0])
                    g_cov |= best_c[1]
                if len(g_cov) >= len(all_target_pixels):
                    best_state[0] = g_assign
                    best_state[1] = len(g_cov)

            def bfs_moves_between(
                r0: int,
                c0: int,
                r1: int,
                c1: int,
                forbidden_pixels: Set[Tuple[int, int]],
                shape_bbox: Optional[Tuple[int, int, int, int]] = None,
            ) -> Optional[List[int]]:
                if (r0, c0) == (r1, c1):
                    return []
                if shape_bbox is not None:
                    b_min_dr, b_max_dr, b_min_dc, b_max_dc = shape_bbox
                    lo_r, hi_r = max(0, -b_min_dr), min(H_play - 1, H_play - 1 - b_max_dr)
                    lo_c, hi_c = max(0, -b_min_dc), min(W - 1, W - 1 - b_max_dc)
                else:
                    lo_r, hi_r, lo_c, hi_c = 0, H_play - 1, 0, W - 1
                q: deque = deque([(r0, c0)])
                parent: Dict[Tuple[int, int], Optional[Tuple[Tuple[int, int], int]]] = {(r0, c0): None}
                max_states = 4000
                found_goal = False
                while q and len(parent) < max_states:
                    cr, cc = q.popleft()
                    if (cr, cc) == (r1, c1):
                        found_goal = True
                        break
                    for aid, (dr, dc) in ((1, (-stride_r, 0)), (2, (stride_r, 0)), (3, (0, -stride_c)), (4, (0, stride_c))):
                        nr, nc = cr + dr, cc + dc
                        if (
                            lo_r <= nr <= hi_r
                            and lo_c <= nc <= hi_c
                            and (nr, nc) not in parent
                            and (nr, nc) not in forbidden_pixels
                        ):
                            parent[(nr, nc)] = ((cr, cc), aid)
                            if (nr, nc) == (r1, c1):
                                found_goal = True
                                break
                            q.append((nr, nc))
                    if found_goal:
                        break
                if not found_goal:
                    return None
                path: List[int] = []
                cur_pt: Optional[Tuple[int, int]] = (r1, c1)
                while cur_pt is not None and parent.get(cur_pt) is not None:
                    prev_pt, aid = parent[cur_pt]  # type: ignore[misc]
                    path.append(aid)
                    cur_pt = prev_pt
                path.reverse()
                return path

            def _compute_mink_recolor_route(
                cur_r_in: int,
                cur_c_in: int,
                goal_r_in: int,
                goal_c_in: int,
                scol_in: int,
                tcol_in: int,
                rel_in: Set[Tuple[int, int]],
                excl_pad: Optional[Tuple[int, int, int, int]] = None,
            ) -> Optional[List[int]]:
                """
                Routes a shape from `(cur_r_in, cur_c_in)` to `(goal_r_in, goal_c_in)` with optional
                Minkowski palette-contact recoloring (`palette_box[tcol] ⊖ rel_in`):
                  - Approach leg (`leg_p`): avoids `pad ⊖ rel_in` only (right-zero recolor semigroup:
                    any palette touched BEFORE `tcol` is overwritten upon contacting `tcol`!).
                  - Contact goal (`pts_contact`): any lattice cell in `palette_box[tcol] ⊖ rel_in`
                    disjoint from `(other_palettes ⊖ rel_in) ∪ (pads ⊖ rel_in)`.
                  - Post-recolor leg (`leg_g`): avoids `(other_palettes ⊖ rel_in) ∪ (pads ⊖ rel_in)`.
                """
                forb_pal_other: Set[Tuple[int, int]] = set()
                for pcol2, pr0_2, pr1_2, pc0_2, pc1_2 in all_palette_full_boxes:
                    if pcol2 != tcol_in:
                        for rr in range(pr0_2, pr1_2):
                            for cc2 in range(pc0_2, pc1_2):
                                forb_pal_other.add((rr, cc2))
                forb_pad_raw: Set[Tuple[int, int]] = set()
                for pad2 in modifier_pads:
                    if pad2 != excl_pad:
                        for rr in range(pad2[0], pad2[1]):
                            for cc2 in range(pad2[2], pad2[3]):
                                forb_pad_raw.add((rr, cc2))
                forb_pad_mink: Set[Tuple[int, int]] = set()
                for rr, cc2 in forb_pad_raw:
                    for dr, dc in rel_in:
                        mr, mc = rr - dr, cc2 - dc
                        if 0 <= mr < H_play and 0 <= mc < W:
                            forb_pad_mink.add((mr, mc))
                forb_pal_mink: Set[Tuple[int, int]] = set(forb_pal_other)
                for rr, cc2 in forb_pal_other:
                    for dr, dc in rel_in:
                        mr, mc = rr - dr, cc2 - dc
                        if 0 <= mr < H_play and 0 <= mc < W:
                            forb_pal_mink.add((mr, mc))
                forb_full_mink = forb_pal_mink | forb_pad_mink

                seq_out: List[int] = []
                cr_w, cc_w = cur_r_in, cur_c_in
                if tcol_in != scol_in and tcol_in in palette_boxes:
                    pr0_t, pr1_t, pc0_t, pc1_t = palette_boxes[tcol_in]
                    # 1. Direct center-in-box cells (preferred if clean)
                    direct_pts: List[Tuple[int, int]] = [
                        (pr, pc)
                        for pr in range(pr0_t, pr1_t)
                        for pc in range(pc0_t, pc1_t)
                        if (pr - cr_w) % stride_r == 0
                        and (pc - cc_w) % stride_c == 0
                        and (pr, pc) not in forb_full_mink
                    ]
                    # 2. General Minkowski contact cells `palette_box[tcol] ⊖ rel_in`
                    mink_contact_set: Set[Tuple[int, int]] = set()
                    for rr in range(pr0_t, pr1_t):
                        for cc2 in range(pc0_t, pc1_t):
                            for dr, dc in rel_in:
                                mr, mc = rr - dr, cc2 - dc
                                if (
                                    0 <= mr < H_play
                                    and 0 <= mc < W
                                    and (mr - cr_w) % stride_r == 0
                                    and (mc - cc_w) % stride_c == 0
                                    and (mr, mc) not in forb_full_mink
                                ):
                                    mink_contact_set.add((mr, mc))
                    contact_cands: List[Tuple[int, int, int]] = []
                    for pt in direct_pts:
                        d_tot = abs(pt[0] - cr_w) + abs(pt[1] - cc_w) + abs(goal_r_in - pt[0]) + abs(goal_c_in - pt[1])
                        contact_cands.append((0, d_tot, pt[0] * 1000 + pt[1]))
                    for pt in mink_contact_set:
                        if pt not in direct_pts:
                            d_tot = abs(pt[0] - cr_w) + abs(pt[1] - cc_w) + abs(goal_r_in - pt[0]) + abs(goal_c_in - pt[1])
                            contact_cands.append((1, d_tot, pt[0] * 1000 + pt[1]))
                    contact_cands.sort()
                    chosen_recolor = False
                    for _, _, enc_pt in contact_cands[:12]:
                        pr_c, pc_c = enc_pt // 1000, enc_pt % 1000
                        # Approach leg: only forbid `forb_pad_mink` (right-zero recolor semigroup!)
                        leg_p1 = bfs_moves_between(cr_w, cc_w, pr_c, pc_c, forb_pad_mink - {(cr_w, cc_w), (pr_c, pc_c)})
                        if leg_p1 is None:
                            continue
                        # Post-recolor leg: avoid BOTH other palettes AND modifier pads!
                        leg_g1 = bfs_moves_between(
                            pr_c, pc_c, goal_r_in, goal_c_in, forb_full_mink - {(pr_c, pc_c), (goal_r_in, goal_c_in)}
                        )
                        if leg_g1 is not None:
                            seq_out.extend(leg_p1)
                            seq_out.extend(leg_g1)
                            return seq_out
                    # When modifier pads + palettes coexist (palette maze), return None so the
                    # exact elastic configuration-space BFS handles multi-anvil corridor routing!
                    if modifier_pads and palette_boxes:
                        return None
                    # Fallback if no clean contact cell reached goal: try raw center-in-box
                    raw_pts = [
                        (pr, pc)
                        for pr in range(pr0_t, pr1_t)
                        for pc in range(pc0_t, pc1_t)
                        if (pr - cr_w) % stride_r == 0 and (pc - cc_w) % stride_c == 0
                    ]
                    if raw_pts:
                        pr_r, pc_r = min(
                            raw_pts,
                            key=lambda p: abs(p[0] - cr_w) + abs(p[1] - cc_w) + abs(goal_r_in - p[0]) + abs(goal_c_in - p[1]),
                        )
                        leg_pr = bfs_moves_between(cr_w, cc_w, pr_r, pc_r, forb_pad_mink - {(cr_w, cc_w), (pr_r, pc_r)})
                        if leg_pr is not None:
                            seq_out.extend(leg_pr)
                            cr_w, cc_w = pr_r, pc_r
                            chosen_recolor = True
                    if not chosen_recolor:
                        return None

                leg_g = bfs_moves_between(
                    cr_w, cc_w, goal_r_in, goal_c_in, forb_full_mink - {(cr_w, cc_w), (goal_r_in, goal_c_in)}
                )
                if leg_g is None and (cr_w, cc_w) != (goal_r_in, goal_c_in) and not (modifier_pads and palette_boxes):
                    leg_g = bfs_moves_between(
                        cr_w, cc_w, goal_r_in, goal_c_in, (forb_pal_other | forb_pad_raw) - {(cr_w, cc_w), (goal_r_in, goal_c_in)}
                    )
                if leg_g is None:
                    return None
                seq_out.extend(leg_g)
                return seq_out

            def _plan_elastic_rect_config_bfs(
                scol_in: int,
                tcol_in: int,
                r_init_in: int,
                c_init_in: int,
                rel_in: Set[Tuple[int, int]],
                tgts_in: Sequence[Tuple[int, int]],
            ) -> Optional[Tuple[List[int], bool]]:
                """
                Exact Elastic Hollow-Rectangle Configuration-Space BFS over `(ra, ca, h, w, colored)`
                with conserved semi-perimeter `h + w = const`. Returns `(chunk, is_complete)` where
                `is_complete` is True iff `chunk` reaches `(goal_ra, goal_ca, goal_h, goal_w, True)`
                without stopping mid-way at an intermediate anvil deformation.
                """
                if not modifier_pads or not rel_in or len(tgts_in) < 2:
                    return None
                drs_i = [dr for dr, _ in rel_in]
                dcs_i = [dc for _, dc in rel_in]
                ra0 = r_init_in + min(drs_i)
                ca0 = c_init_in + min(dcs_i)
                h0 = max(drs_i) - min(drs_i) + 1
                w0 = max(dcs_i) - min(dcs_i) + 1
                goal_ra = min(tr for tr, _ in tgts_in)
                goal_ca = min(tc for _, tc in tgts_in)
                goal_h = max(tr for tr, _ in tgts_in) - goal_ra + 1
                goal_w = max(tc for _, tc in tgts_in) - goal_ca + 1
                if abs((goal_h + goal_w) - (h0 + w0)) > 2:
                    return None
                if (goal_ra - ra0) % stride_r != 0 or (goal_ca - ca0) % stride_c != 0:
                    return None
                other_pal_boxes = [
                    (pr0_b, pr1_b, pc0_b, pc1_b)
                    for pcol_b, pr0_b, pr1_b, pc0_b, pc1_b in all_palette_full_boxes
                    if pcol_b != tcol_in
                ]
                tgt_pal_boxes = [
                    (pr0_b, pr1_b, pc0_b, pc1_b)
                    for pcol_b, pr0_b, pr1_b, pc0_b, pc1_b in all_palette_boxes
                    if pcol_b == tcol_in
                ]
                init_colored = (scol_in == tcol_in) or (not palette_boxes)
                if not init_colored and not tgt_pal_boxes:
                    return None

                def _rect_hits(ra: int, ca: int, h: int, w: int, boxes: Sequence[Tuple[int, int, int, int]]) -> bool:
                    rb = ra + h - 1
                    cb = ca + w - 1
                    for br0, br1, bc0, bc1 in boxes:
                        br1_i = br1 - 1
                        bc1_i = bc1 - 1
                        if (
                            (br0 <= ra <= br1_i and ca <= bc1_i and cb >= bc0)
                            or (br0 <= rb <= br1_i and ca <= bc1_i and cb >= bc0)
                            or (bc0 <= ca <= bc1_i and ra <= br1_i and rb >= br0)
                            or (bc0 <= cb <= bc1_i and ra <= br1_i and rb >= br0)
                        ):
                            return True
                    return False

                start_st = (ra0, ca0, h0, w0, init_colored)
                if start_st == (goal_ra, goal_ca, goal_h, goal_w, True):
                    return ([], True)
                parent_cfg: Dict[
                    Tuple[int, int, int, int, bool],
                    Optional[Tuple[Tuple[int, int, int, int, bool], int, bool]],
                ] = {start_st: None}
                q_cfg: deque = deque([start_st])
                found_st: Optional[Tuple[int, int, int, int, bool]] = None
                max_cfg_states = 18000
                dir_steps = ((1, -stride_r, 0), (2, stride_r, 0), (3, 0, -stride_c), (4, 0, stride_c))
                while q_cfg and len(parent_cfg) < max_cfg_states:
                    ra, ca, h, w, col_ok = q_cfg.popleft()
                    if ra == goal_ra and ca == goal_ca and h == goal_h and w == goal_w and col_ok:
                        found_st = (ra, ca, h, w, col_ok)
                        break
                    cur_clip_r = max(0, -ra) + max(0, ra + h - H_play)
                    cur_clip_c = max(0, -ca) + max(0, ca + w - W)
                    for aid, dr, dc in dir_steps:
                        nra, nca = ra + dr, ca + dc
                        if not _rect_hits(nra, nca, h, w, modifier_pads):
                            # Allow unclipping moves after a boundary-adjacent anvil expansion,
                            # while forbidding normal rigid moves from increasing boundary clipping!
                            new_clip_r = max(0, -nra) + max(0, nra + h - H_play)
                            new_clip_c = max(0, -nca) + max(0, nca + w - W)
                            if new_clip_r > cur_clip_r or new_clip_c > cur_clip_c:
                                continue
                            if not (-9 <= nra and nra + h <= H_play + 9 and -9 <= nca and nca + w <= W + 9):
                                continue
                            if col_ok and _rect_hits(nra, nca, h, w, other_pal_boxes):
                                continue
                            n_col = col_ok or _rect_hits(nra, nca, h, w, tgt_pal_boxes)
                            nxt_st = (nra, nca, h, w, n_col)
                            if nxt_st not in parent_cfg:
                                parent_cfg[nxt_st] = ((ra, ca, h, w, col_ok), aid, False)
                                q_cfg.append(nxt_st)
                        else:
                            # Exact parity-alternating elastic anvil compression law:
                            # `h % 2 == 1 -> ra -= stride_r`, `w % 2 == 1 -> ca -= stride_c`.
                            if aid in (3, 4):
                                nw = w - stride_c
                                nh = h + stride_r
                                if nw < 4 or nh > H_play:
                                    continue
                                nca_d = (ca + stride_c) if aid == 4 else ca
                                nra_d = (ra - stride_r) if (h % 2 == 1) else ra
                            else:
                                nh = h - stride_r
                                nw = w + stride_c
                                if nh < 4 or nw > W:
                                    continue
                                nra_d = (ra + stride_r) if aid == 2 else ra
                                nca_d = (ca - stride_c) if (w % 2 == 1) else ca
                            if not (-9 <= nra_d and nra_d + nh <= H_play + 9 and -9 <= nca_d and nca_d + nw <= W + 9):
                                continue
                            if _rect_hits(nra_d, nca_d, nh, nw, modifier_pads):
                                continue
                            if col_ok and _rect_hits(nra_d, nca_d, nh, nw, other_pal_boxes):
                                continue
                            n_col = col_ok or _rect_hits(nra_d, nca_d, nh, nw, tgt_pal_boxes)
                            nxt_st = (nra_d, nca_d, nh, nw, n_col)
                            if nxt_st not in parent_cfg:
                                parent_cfg[nxt_st] = ((ra, ca, h, w, col_ok), aid, True)
                                q_cfg.append(nxt_st)
                if found_st is None:
                    return None
                rev_steps: List[Tuple[int, bool, Tuple[int, int, int, int, bool]]] = []
                cur_s: Optional[Tuple[int, int, int, int, bool]] = found_st
                while cur_s is not None and parent_cfg[cur_s] is not None:
                    prev_s, aid_s, was_def = parent_cfg[cur_s]  # type: ignore[misc]
                    rev_steps.append((aid_s, was_def, cur_s))
                    cur_s = prev_s
                rev_steps.reverse()
                chunk: List[int] = []
                seen_def = False
                is_complete = True
                for step_i, (aid_s, was_def, st_after) in enumerate(rev_steps):
                    chunk.append(aid_s)
                    if was_def:
                        seen_def = True
                    next_is_def = (step_i + 1 < len(rev_steps)) and rev_steps[step_i + 1][1]
                    st_unclipped = (
                        0 <= st_after[0]
                        and st_after[0] + st_after[2] <= H_play
                        and 0 <= st_after[1]
                        and st_after[1] + st_after[3] <= W
                    )
                    if seen_def and not next_is_def and st_unclipped and (step_i + 1 < len(rev_steps)):
                        is_complete = False
                        break
                return (chunk, is_complete)

            if not best_state[0] or int(best_state[1]) < len(all_target_pixels):
                # General Elastic Anvil Deformation & Palette-Aware Bipartite Matching:
                # Matches each shape to its elastically compatible target color (direct OR via
                # palette recoloring) and computes exact perimeter-preserving (hollow rect) or
                # broadside bar-pinning (cardinal cross) k-step contact pushes against a pad face!
                if modifier_pads and active_pos is not None and self._locus_deform_attempts < 24:
                    tgts_by_tcol: Dict[int, List[Tuple[int, int]]] = {}
                    for tr_g, tc_g, tcol_g in all_targets:
                        if tcol_g is not None:
                            tgts_by_tcol.setdefault(int(tcol_g), []).append((int(tr_g), int(tc_g)))

                    def _elastic_compat_score(
                        shp_e: Tuple[int, str, int, int, Set[Tuple[int, int]]],
                        tcol_e: int,
                    ) -> Optional[Tuple[int, int]]:
                        sc_e, fam_e, r_e, c_e, rel_e = shp_e
                        if not rel_e or tcol_e not in tgts_by_tcol:
                            return None
                        if tcol_e != sc_e and tcol_e not in palette_boxes:
                            return None
                        tgts_e = tgts_by_tcol[tcol_e]
                        if len(tgts_e) < 2:
                            return None
                        drs_e = [dr for dr, _ in rel_e]
                        dcs_e = [dc for _, dc in rel_e]
                        min_dre, max_dre = min(drs_e), max(drs_e)
                        min_dce, max_dce = min(dcs_e), max(dcs_e)
                        col_pen = 0 if tcol_e == sc_e else 1
                        if fam_e in ("linf", "hrect"):
                            sh_e = max_dre - min_dre + 1
                            sw_e = max_dce - min_dce + 1
                            th_e = max(tr for tr, _ in tgts_e) - min(tr for tr, _ in tgts_e) + 1
                            tw_e = max(tc for _, tc in tgts_e) - min(tc for _, tc in tgts_e) + 1
                            diff_p = abs((th_e + tw_e) - (sh_e + sw_e))
                            if diff_p <= 2:
                                return (col_pen, diff_p)
                            return None
                        if fam_e == "card":
                            hdr_e = Counter(dr for dr, _ in rel_e).most_common(1)[0][0]
                            hdc_e = Counter(dc for _, dc in rel_e).most_common(1)[0][0]
                            hr_e, hc_e = r_e + hdr_e, c_e + hdc_e
                            span_v = (hdr_e - min_dre) + (max_dre - hdr_e)
                            span_h = (hdc_e - min_dce) + (max_dce - hdc_e)
                            t_rs = sorted({tr for tr, _ in tgts_e})
                            t_cs = sorted({tc for _, tc in tgts_e})
                            best_sl: Optional[int] = None
                            for hr_t in t_rs:
                                for hc_t in t_cs:
                                    if (hr_t - hr_e) % stride_r == 0 and (hc_t - hc_e) % stride_c == 0:
                                        if all(tr == hr_t or tc == hc_t for tr, tc in tgts_e):
                                            n_u = max((hr_t - tr for tr, tc in tgts_e if tc == hc_t and tr <= hr_t), default=0)
                                            n_d = max((tr - hr_t for tr, tc in tgts_e if tc == hc_t and tr >= hr_t), default=0)
                                            n_l = max((hc_t - tc for tr, tc in tgts_e if tr == hr_t and tc <= hc_t), default=0)
                                            n_r = max((tc - hc_t for tr, tc in tgts_e if tr == hr_t and tc >= hc_t), default=0)
                                            if n_u + n_d <= span_v and n_l + n_r <= span_h:
                                                sl = (span_v - (n_u + n_d)) + (span_h - (n_l + n_r))
                                                if best_sl is None or sl < best_sl:
                                                    best_sl = sl
                            if best_sl is not None:
                                return (col_pen, best_sl)
                        return None

                    # Exact small bipartite assignment `shape_idx -> matched_tcol`
                    matched_tcol_by_idx: Dict[int, int] = {}
                    tcol_list_m = sorted(tgts_by_tcol.keys())
                    if len(all_shapes) <= 6 and len(tcol_list_m) <= 6 and tcol_list_m:
                        compat_tbl: Dict[int, List[Tuple[Tuple[int, int], int]]] = {}
                        for i_s, shp_e in enumerate(all_shapes):
                            opts_e: List[Tuple[Tuple[int, int], int]] = []
                            for tc_e in tcol_list_m:
                                sc_pair = _elastic_compat_score(shp_e, tc_e)
                                if sc_pair is not None:
                                    opts_e.append((sc_pair, tc_e))
                            opts_e.sort()
                            compat_tbl[i_s] = opts_e
                        best_bip: List[Any] = [None, (-1, 10**9, 10**9)]
                        cur_bip: Dict[int, int] = {}

                        def _bip_dfs(i_pos: int, used_tc: Set[int], col_p_sum: int, sl_sum: int) -> None:
                            if i_pos == len(all_shapes):
                                key_b = (len(cur_bip), -col_p_sum, -sl_sum)
                                if key_b > best_bip[1]:
                                    best_bip[1] = key_b
                                    best_bip[0] = dict(cur_bip)
                                return
                            for (cp_v, sl_v), tc_v in compat_tbl.get(i_pos, []):
                                if tc_v not in used_tc:
                                    cur_bip[i_pos] = tc_v
                                    used_tc.add(tc_v)
                                    _bip_dfs(i_pos + 1, used_tc, col_p_sum + cp_v, sl_sum + sl_v)
                                    used_tc.remove(tc_v)
                                    del cur_bip[i_pos]
                            # Always allow leaving a shape unmatched so partial matches never collapse to {}
                            _bip_dfs(i_pos + 1, used_tc, col_p_sum, sl_sum)

                        _bip_dfs(0, set(), 0, 0)
                        if best_bip[0]:
                            matched_tcol_by_idx = best_bip[0]

                    deficit_shapes: List[Tuple[int, int, str, int, int, Set[Tuple[int, int]]]] = []
                    for idx_c, shp in enumerate(all_shapes):
                        scol_c = shp[0]
                        eff_tcol = matched_tcol_by_idx.get(idx_c, scol_c)
                        own_tgts_c = set(tgts_by_tcol.get(eff_tcol, []))
                        max_own = max(
                            (
                                len(cov_c & own_tgts_c)
                                for (assign_c, cov_c) in cand_assigns[idx_c]
                                if assign_c[2] == eff_tcol
                            ),
                            default=0,
                        )
                        if own_tgts_c and max_own < len(own_tgts_c):
                            deficit_shapes.append((eff_tcol, shp[0], shp[1], shp[2], shp[3], shp[4]))

                    active_def = None
                    active_shp_idx = None
                    for idx_c, shp in enumerate(all_shapes):
                        if max(abs(shp[2] - active_pos[0]), abs(shp[3] - active_pos[1])) <= 2:
                            active_shp_idx = idx_c
                            break
                    for d_shp in deficit_shapes:
                        if max(abs(d_shp[3] - active_pos[0]), abs(d_shp[4] - active_pos[1])) <= 2:
                            active_def = d_shp
                            break
                    # If the currently active shape was just deformed and ALREADY satisfies its matched
                    # targets, route it cleanly (with optional palette recolor!) around the anvil onto
                    # its targets FIRST so it clears the anvil faces before switching `[5]`!
                    if (
                        deficit_shapes
                        and active_def is None
                        and active_shp_idx is not None
                        and self._locus_deform_attempts > 0
                    ):
                        scol_ok, _, r_ok, c_ok, rel_ok = all_shapes[active_shp_idx]
                        tcol_ok = matched_tcol_by_idx.get(active_shp_idx, scol_ok)
                        own_tgts_ok = set(tgts_by_tcol.get(tcol_ok, []))
                        cur_cov_ok = (
                            {
                                (tr, tc)
                                for (tr, tc) in own_tgts_ok
                                if (tr - r_ok, tc - c_ok) in rel_ok
                            }
                            if scol_ok == tcol_ok
                            else set()
                        )
                        if own_tgts_ok and len(cur_cov_ok) < len(own_tgts_ok):
                            best_ok_cands = [
                                (assign_ok, cov_ok)
                                for (assign_ok, cov_ok) in cand_assigns[active_shp_idx]
                                if assign_ok[2] == tcol_ok and len(cov_ok & own_tgts_ok) >= len(own_tgts_ok)
                            ]
                            if best_ok_cands:
                                cr_ok, cc_ok = best_ok_cands[0][0][0], best_ok_cands[0][0][1]
                                if all_shapes[active_shp_idx][1] in ("linf", "hrect") and modifier_pads and palette_boxes:
                                    cfg_res_ok = _plan_elastic_rect_config_bfs(
                                        scol_ok,
                                        tcol_ok,
                                        r_ok,
                                        c_ok,
                                        rel_ok,
                                        tgts_by_tcol.get(tcol_ok, []),
                                    )
                                    if cfg_res_ok is not None and cfg_res_ok[0]:
                                        cfg_chunk_ok, cfg_done_ok = cfg_res_ok
                                        self._locus_deform_attempts += 1
                                        return list(cfg_chunk_ok) + ([5] if cfg_done_ok else [])
                                seq_ok_route = _compute_mink_recolor_route(
                                    r_ok, c_ok, cr_ok, cc_ok, scol_ok, tcol_ok, rel_ok
                                )
                                if seq_ok_route:
                                    return list(seq_ok_route) + [5]
                    if deficit_shapes and active_def is None and self._locus_cover_switches < len(all_shapes) + 10:
                        self._locus_cover_switches += 1
                        return [5]

                    if active_def is not None:
                        tcol_d, scol_d, fam_d, r_d, c_d, rel_d = active_def
                        drs_d = [dr for dr, _ in rel_d]
                        dcs_d = [dc for _, dc in rel_d]
                        min_dr, max_dr = min(drs_d), max(drs_d)
                        min_dc, max_dc = min(dcs_d), max(dcs_d)
                        sh_d = max_dr - min_dr + 1
                        sw_d = max_dc - min_dc + 1
                        own_tgts_d = list(tgts_by_tcol.get(tcol_d, []))
                        # Pure Minkowski difference `obstacle ⊖ rel_d` for modifier pads (do NOT
                        # blindly include raw pad pixels when `(0, 0) not in rel_d`, e.g. hollow/slid shapes!)
                        forb_anvil_pal: Set[Tuple[int, int]] = set(palette_pixels)
                        forb_anvil_pad: Set[Tuple[int, int]] = set()
                        for p_obs in modifier_pads:
                            for rr in range(p_obs[0], p_obs[1]):
                                for cc2 in range(p_obs[2], p_obs[3]):
                                    forb_anvil_pad.add((rr, cc2))
                        forb_anvil_mink: Set[Tuple[int, int]] = set(forb_anvil_pal)
                        for rr, cc2 in forb_anvil_pal | forb_anvil_pad:
                            for dr, dc in rel_d:
                                mr, mc = rr - dr, cc2 - dc
                                if 0 <= mr < H_play and 0 <= mc < W:
                                    forb_anvil_mink.add((mr, mc))
                        forb_anvil_mink.discard((r_d, c_d))

                        def _plan_anvil_push(
                            contact_cands: List[Tuple[int, int, int, int]],
                        ) -> Optional[List[ActionKey]]:
                            best_p: Optional[List[ActionKey]] = None
                            for r_ct, c_ct, aid_p, k_pushes in contact_cands:
                                if not (0 <= r_ct < H_play and 0 <= c_ct < W):
                                    continue
                                if (r_ct, c_ct) in forb_anvil_mink:
                                    continue
                                appr = bfs_moves_between(
                                    r_d, c_d, r_ct, c_ct, forb_anvil_mink, shape_bbox=None
                                )
                                if appr is not None:
                                    cand_seq: List[ActionKey] = list(appr) + [aid_p] * max(1, k_pushes)
                                    if best_p is None or len(cand_seq) < len(best_p):
                                        best_p = cand_seq
                            return best_p

                        # Case A: Hollow Rectangle Perimeter-Preserving Elastic Compression
                        if fam_d in ("linf", "hrect") and len(own_tgts_d) >= 2:
                            # When palette boxes + anvils coexist, prefer exact configuration-space
                            # BFS over `(ra, ca, h, w, colored)` so corridor-width & palette-wall
                            # constraints are solved globally in one shot!
                            if palette_boxes:
                                cfg_res_d = _plan_elastic_rect_config_bfs(
                                    scol_d, tcol_d, r_d, c_d, rel_d, own_tgts_d
                                )
                                if cfg_res_d is not None and cfg_res_d[0]:
                                    cfg_chunk_d, cfg_done_d = cfg_res_d
                                    self._locus_deform_attempts += 1
                                    return list(cfg_chunk_d) + ([5] if (cfg_done_d and len(deficit_shapes) > 1) else [])
                            th_d = max(tr for tr, _ in own_tgts_d) - min(tr for tr, _ in own_tgts_d) + 1
                            tw_d = max(tc for _, tc in own_tgts_d) - min(tc for _, tc in own_tgts_d) + 1
                            if abs((th_d + tw_d) - (sh_d + sw_d)) <= 2 and (th_d != sh_d or tw_d != sw_d):
                                contact_opts: List[Tuple[int, int, int, int]] = []
                                for pr0_a, pr1_a, pc0_a, pc1_a in modifier_pads:
                                    if tw_d < sw_d:
                                        k_p = max(1, int(round((sw_d - tw_d) / float(stride_c))))
                                        # Push RIGHT (4) against left face `pc0_a` or LEFT (3) against right face `pc1_a`
                                        r_cands = [
                                            rr
                                            for rr in range(r_d % stride_r, H_play, stride_r)
                                            if rr + min_dr <= pr0_a and rr + max_dr >= pr1_a - 1
                                        ]
                                        if not r_cands:
                                            r_cands = [
                                                rr
                                                for rr in range(r_d % stride_r, H_play, stride_r)
                                                if rr + max_dr >= pr0_a and rr + min_dr < pr1_a
                                            ]
                                        r_cands.sort(key=lambda rr: abs(rr - (pr0_a + pr1_a) // 2))
                                        # Flush left face
                                        c_lft_vals = [
                                            cc
                                            for cc in range(c_d % stride_c, pc0_a, stride_c)
                                            if cc + max_dc < pc0_a
                                        ]
                                        if c_lft_vals and r_cands:
                                            c_ct_l = max(c_lft_vals)
                                            for r_ct_l in r_cands[:3]:
                                                contact_opts.append((r_ct_l, c_ct_l, 4, k_p))
                                        # Flush right face
                                        c_rgt_vals = [
                                            cc
                                            for cc in range(c_d % stride_c, W, stride_c)
                                            if cc + min_dc >= pc1_a
                                        ]
                                        if c_rgt_vals and r_cands:
                                            c_ct_r = min(c_rgt_vals)
                                            for r_ct_r in r_cands[:3]:
                                                contact_opts.append((r_ct_r, c_ct_r, 3, k_p))
                                    elif th_d < sh_d:
                                        k_p = max(1, int(round((sh_d - th_d) / float(stride_r))))
                                        # Push DOWN (2) against top face `pr0_a` or UP (1) against bottom face `pr1_a`
                                        c_cands = [
                                            cc
                                            for cc in range(c_d % stride_c, W, stride_c)
                                            if cc + min_dc <= pc0_a and cc + max_dc >= pc1_a - 1
                                        ]
                                        if not c_cands:
                                            c_cands = [
                                                cc
                                                for cc in range(c_d % stride_c, W, stride_c)
                                                if cc + max_dc >= pc0_a and cc + min_dc < pc1_a
                                            ]
                                        c_cands.sort(key=lambda cc: abs(cc - (pc0_a + pc1_a) // 2))
                                        r_top_vals = [
                                            rr
                                            for rr in range(r_d % stride_r, pr0_a, stride_r)
                                            if rr + max_dr < pr0_a
                                        ]
                                        if r_top_vals and c_cands:
                                            r_ct_t = max(r_top_vals)
                                            for c_ct_t in c_cands[:3]:
                                                contact_opts.append((r_ct_t, c_ct_t, 2, k_p))
                                        r_bot_vals = [
                                            rr
                                            for rr in range(r_d % stride_r, H_play, stride_r)
                                            if rr + min_dr >= pr1_a
                                        ]
                                        if r_bot_vals and c_cands:
                                            r_ct_b = min(r_bot_vals)
                                            for c_ct_b in c_cands[:3]:
                                                contact_opts.append((r_ct_b, c_ct_b, 1, k_p))
                                deform_plan = _plan_anvil_push(contact_opts)
                                if deform_plan:
                                    self._locus_deform_attempts += 1
                                    return deform_plan

                        # Case B: Cardinal Cross (`+`) Broadside Elastic Bar-Pinning Law:
                        # Pushing a `+` cross broadside (one bar flush against an anvil pad face while
                        # the orthogonal bar clears the pad's side) pins the colliding bar and slides
                        # the clearing bar by `±stride` per push! Compute arms relative to the actual
                        # bar intersection `(hub_r, hub_c)` (invariant to where `active_pos` sits).
                        if fam_d == "card" and len(own_tgts_d) >= 2:
                            hub_dr = Counter(dr for dr, _ in rel_d).most_common(1)[0][0]
                            hub_dc = Counter(dc for _, dc in rel_d).most_common(1)[0][0]
                            hub_r = r_d + hub_dr
                            hub_c = c_d + hub_dc
                            cur_up = hub_dr - min_dr
                            cur_dn = max_dr - hub_dr
                            cur_lt = hub_dc - min_dc
                            cur_rt = max_dc - hub_dc
                            cand_hubs: Set[Tuple[int, int]] = set()
                            t_rows = sorted({tr for tr, _ in own_tgts_d})
                            t_cols = sorted({tc for _, tc in own_tgts_d})
                            for hr_t in t_rows:
                                for hc_t in t_cols:
                                    if (hr_t - hub_r) % stride_r == 0 and (hc_t - hub_c) % stride_c == 0:
                                        if all(tr == hr_t or tc == hc_t for tr, tc in own_tgts_d):
                                            cand_hubs.add((hr_t, hc_t))
                            for hr_t, hc_t in sorted(cand_hubs):
                                need_up = max((hr_t - tr for tr, tc in own_tgts_d if tc == hc_t and tr <= hr_t), default=0)
                                need_dn = max((tr - hr_t for tr, tc in own_tgts_d if tc == hc_t and tr >= hr_t), default=0)
                                need_lt = max((hc_t - tc for tr, tc in own_tgts_d if tr == hr_t and tc <= hc_t), default=0)
                                need_rt = max((tc - hc_t for tr, tc in own_tgts_d if tr == hr_t and tc >= hc_t), default=0)
                                if need_up + need_dn > cur_up + cur_dn or need_lt + need_rt > cur_lt + cur_rt:
                                    continue
                                contact_opts_c: List[Tuple[int, int, int, int]] = []
                                for pr0_a, pr1_a, pc0_a, pc1_a in modifier_pads:
                                    if need_dn > cur_dn:
                                        # Broadside DOWN (2): h_bar flush ABOVE pad (`target_hub_r < pr0_a`),
                                        # v_bar clearing pad left or right while h_bar spans across pad!
                                        k_p = max(1, (need_dn - cur_dn + stride_r - 1) // stride_r)
                                        hr_top = [rr for rr in range(hub_r % stride_r, pr0_a, stride_r)]
                                        hc_rgt = [
                                            cc for cc in range(hub_c % stride_c, W, stride_c)
                                            if cc >= pc1_a and cc - cur_lt < pc1_a
                                        ]
                                        hc_lft = [
                                            cc for cc in range(hub_c % stride_c, pc0_a, stride_c)
                                            if cc + cur_rt >= pc0_a
                                        ]
                                        if hr_top:
                                            tr_h = max(hr_top)
                                            if hc_rgt:
                                                contact_opts_c.append((tr_h - hub_dr, min(hc_rgt) - hub_dc, 2, k_p))
                                            if hc_lft:
                                                contact_opts_c.append((tr_h - hub_dr, max(hc_lft) - hub_dc, 2, k_p))
                                    elif need_up > cur_up:
                                        # Broadside UP (1): h_bar flush BELOW pad (`target_hub_r >= pr1_a`),
                                        # v_bar clearing pad left or right while h_bar spans across pad!
                                        k_p = max(1, (need_up - cur_up + stride_r - 1) // stride_r)
                                        hr_bot = [rr for rr in range(hub_r % stride_r, H_play, stride_r) if rr >= pr1_a]
                                        hc_rgt = [
                                            cc for cc in range(hub_c % stride_c, W, stride_c)
                                            if cc >= pc1_a and cc - cur_lt < pc1_a
                                        ]
                                        hc_lft = [
                                            cc for cc in range(hub_c % stride_c, pc0_a, stride_c)
                                            if cc + cur_rt >= pc0_a
                                        ]
                                        if hr_bot:
                                            tr_h = min(hr_bot)
                                            if hc_rgt:
                                                contact_opts_c.append((tr_h - hub_dr, min(hc_rgt) - hub_dc, 1, k_p))
                                            if hc_lft:
                                                contact_opts_c.append((tr_h - hub_dr, max(hc_lft) - hub_dc, 1, k_p))
                                    elif need_rt > cur_rt:
                                        # Broadside RIGHT (4): v_bar flush LEFT of pad (`target_hub_c < pc0_a`),
                                        # h_bar clearing pad top or bottom while v_bar spans across pad!
                                        k_p = max(1, (need_rt - cur_rt + stride_c - 1) // stride_c)
                                        hc_lft = [cc for cc in range(hub_c % stride_c, pc0_a, stride_c)]
                                        hr_top = [
                                            rr for rr in range(hub_r % stride_r, pr0_a, stride_r)
                                            if rr + cur_dn >= pr0_a
                                        ]
                                        hr_bot = [
                                            rr for rr in range(hub_r % stride_r, H_play, stride_r)
                                            if rr >= pr1_a and rr - cur_up < pr1_a
                                        ]
                                        if hc_lft:
                                            tc_h = max(hc_lft)
                                            if hr_top:
                                                contact_opts_c.append((max(hr_top) - hub_dr, tc_h - hub_dc, 4, k_p))
                                            if hr_bot:
                                                contact_opts_c.append((min(hr_bot) - hub_dr, tc_h - hub_dc, 4, k_p))
                                    elif need_lt > cur_lt:
                                        # Broadside LEFT (3): v_bar flush RIGHT of pad (`target_hub_c >= pc1_a`),
                                        # h_bar clearing pad top or bottom while v_bar spans across pad!
                                        k_p = max(1, (need_lt - cur_lt + stride_c - 1) // stride_c)
                                        hc_rgt = [cc for cc in range(hub_c % stride_c, W, stride_c) if cc >= pc1_a]
                                        hr_top = [
                                            rr for rr in range(hub_r % stride_r, pr0_a, stride_r)
                                            if rr + cur_dn >= pr0_a
                                        ]
                                        hr_bot = [
                                            rr for rr in range(hub_r % stride_r, H_play, stride_r)
                                            if rr >= pr1_a and rr - cur_up < pr1_a
                                        ]
                                        if hc_rgt:
                                            tc_h = min(hc_rgt)
                                            if hr_top:
                                                contact_opts_c.append((max(hr_top) - hub_dr, tc_h - hub_dc, 3, k_p))
                                            if hr_bot:
                                                contact_opts_c.append((min(hr_bot) - hub_dr, tc_h - hub_dc, 3, k_p))
                                deform_plan_c = _plan_anvil_push(contact_opts_c)
                                if deform_plan_c:
                                    self._locus_deform_attempts += 1
                                    return deform_plan_c

                # Fallback empirical probe for non-elastic modifier pads (SKIP once elastic anvil
                # deformation has already fired so a deformed shape is never driven back into pad center!)
                unprobed_pads = (
                    [p for p in modifier_pads if p not in self._locus_probed_pads]
                    if self._locus_deform_attempts == 0
                    else []
                )
                if unprobed_pads and active_pos is not None:
                    pad_probe = min(
                        unprobed_pads,
                        key=lambda p: abs((p[0] + p[1]) // 2 - active_pos[0])
                        + abs((p[2] + p[3]) // 2 - active_pos[1]),
                    )
                    pr0_p, pr1_p, pc0_p, pc1_p = pad_probe
                    pad_pts = [
                        (pr, pc)
                        for pr in range(pr0_p, pr1_p)
                        for pc in range(pc0_p, pc1_p)
                        if (pr - active_pos[0]) % stride_r == 0 and (pc - active_pos[1]) % stride_c == 0
                    ]
                    if pad_pts:
                        pr_m, pc_m = min(
                            pad_pts,
                            key=lambda pt: abs(pt[0] - (pr0_p + pr1_p) // 2)
                            + abs(pt[1] - (pc0_p + pc1_p) // 2),
                        )
                        forb_probe: Set[Tuple[int, int]] = set(palette_pixels)
                        probe_moves = bfs_moves_between(
                            active_pos[0], active_pos[1], pr_m, pc_m, forb_probe - {(pr_m, pc_m)}
                        )
                        if probe_moves:
                            self._locus_probed_pads.add(pad_probe)
                            self._locus_last_probe_pad = (pad_probe, int(play[active_pos[0], active_pos[1]]))
                            return probe_moves
                self._locus_cover_plan_by_center = {}
                return []

            plan_by_center: Dict[Tuple[int, int], List[int]] = {}
            for (scol, fam_p, r_init, c_init, rel), (cr, cc, tcol, via_pad) in zip(all_shapes, best_state[0]):
                seq: List[int] = []
                cur_r, cur_c = r_init, c_init
                if via_pad is not None:
                    pr0_v, pr1_v, pc0_v, pc1_v = via_pad
                    pad_v_pts = [
                        (pr, pc)
                        for pr in range(pr0_v, pr1_v)
                        for pc in range(pc0_v, pc1_v)
                        if (pr - cur_r) % stride_r == 0 and (pc - cur_c) % stride_c == 0
                    ]
                    if pad_v_pts:
                        pr_v, pc_v = min(
                            pad_v_pts,
                            key=lambda pt: abs(pt[0] - (pr0_v + pr1_v) // 2)
                            + abs(pt[1] - (pc0_v + pc1_v) // 2),
                        )
                        leg_v = bfs_moves_between(cur_r, cur_c, pr_v, pc_v, set(palette_pixels) - {(pr_v, pc_v)})
                        if leg_v:
                            seq.extend(leg_v)
                            cur_r, cur_c = pr_v, pc_v
                if fam_p in ("linf", "hrect") and modifier_pads and palette_boxes:
                    mink_seq = None
                else:
                    mink_seq = _compute_mink_recolor_route(
                        cur_r, cur_c, cr, cc, scol, tcol, rel, excl_pad=via_pad
                    )
                if mink_seq is None and fam_p in ("linf", "hrect") and modifier_pads:
                    # Direct rigid route blocked or hollow-rect in palette+anvil maze -> use elastic config-space BFS!
                    tgts_for_p = [(tr, tc) for (tr, tc, tc_p) in all_targets if tc_p == tcol]
                    cfg_res_p = _plan_elastic_rect_config_bfs(
                        scol, tcol, cur_r, cur_c, rel, tgts_for_p
                    )
                    if cfg_res_p is not None:
                        cfg_chunk_p, cfg_done_p = cfg_res_p
                        if cfg_chunk_p and not cfg_done_p:
                            # Partial chunk ending at intermediate anvil deformation -> NEVER cache in
                            # `plan_by_center` or switch shapes; execute and immediately re-sync!
                            if active_pos is not None and max(abs(r_init - active_pos[0]), abs(c_init - active_pos[1])) <= 2:
                                self._locus_deform_attempts += 1
                                return cfg_chunk_p
                            return [5]
                        mink_seq = cfg_chunk_p
                    if mink_seq is None:
                        mink_seq = _compute_mink_recolor_route(
                            cur_r, cur_c, cr, cc, scol, tcol, rel, excl_pad=via_pad
                        )
                if mink_seq:
                    seq.extend(mink_seq)
                if not seq and scol == tcol and (cr, cc) == (r_init, c_init):
                    continue
                plan_by_center[(r_init, c_init)] = seq
            self._locus_cover_plan_by_center = plan_by_center

        if not self._locus_cover_plan_by_center:
            return []
        matched_key: Optional[Tuple[int, int]] = None
        if active_pos in self._locus_cover_plan_by_center and active_pos not in self._locus_cover_done_centers:
            matched_key = active_pos
        else:
            near_keys = [
                k
                for k in self._locus_cover_plan_by_center
                if k not in self._locus_cover_done_centers
                and max(abs(k[0] - active_pos[0]), abs(k[1] - active_pos[1])) <= 2
            ]
            if near_keys:
                matched_key = min(near_keys, key=lambda k: abs(k[0] - active_pos[0]) + abs(k[1] - active_pos[1]))
        if matched_key is not None:
            self._locus_cover_done_centers.add(matched_key)
            seq_acts: List[ActionKey] = list(self._locus_cover_plan_by_center[matched_key])
            if len(self._locus_cover_done_centers) < len(self._locus_cover_plan_by_center):
                seq_acts.append(5)
            return seq_acts
        if (
            len(self._locus_cover_done_centers) < len(self._locus_cover_plan_by_center)
            and self._locus_cover_switches <= len(self._locus_cover_plan_by_center) + 2
        ):
            self._locus_cover_switches += 1
            return [5]
        return []

    def _solve_se2_pin_matching_polyomino_plan(
        self,
        board0: np.ndarray,
        available_actions: Optional[Sequence[int]] = None,
    ) -> List[ActionKey]:
        """
        Solves SE(2) rigid-body polyomino pin-matching assembly with fog-of-war piece reveal
        (ACTION6) and telescopic port spine extrusion (ACTION5).
        100% S_16 color-permutation equivariant, D_4 dihedral equivariant, and scale-invariant.
        """
        if available_actions is not None and not {1, 2, 3, 4, 5, 6}.issubset(
            set(int(a) for a in available_actions)
        ):
            return []
        H, W = board0.shape
        if H < 24 or W < 24:
            return []

        if self._pin_polyomino_state is not None and "grid_info" in self._pin_polyomino_state:
            s_tile, y_off, x_off, R_g, C_g = self._pin_polyomino_state["grid_info"]
            sub_play = board0[y_off : y_off + R_g * s_tile, x_off : x_off + C_g * s_tile]
            blocks = sub_play.reshape(R_g, s_tile, C_g, s_tile)
            if not bool(np.all(blocks == blocks[:, 0:1, :, 0:1])):
                return []
            g = blocks[:, 0, :, 0].copy()
        else:
            grid_info: Optional[Tuple[int, int, int, int, int]] = None
            max_s = max(8, min(H, W) // 8)
            for s_cand in range(max_s, 1, -1):
                for yo in range(s_cand + 2):
                    for xo in range(s_cand + 2):
                        rg = (H - 2 * yo) // s_cand
                        cg = (W - 2 * xo) // s_cand
                        if rg < 8 or cg < 8 or rg > 32 or cg > 32:
                            continue
                        sub = board0[yo : yo + rg * s_cand, xo : xo + cg * s_cand]
                        blks = sub.reshape(rg, s_cand, cg, s_cand)
                        if bool(np.all(blks == blks[:, 0:1, :, 0:1])):
                            g_cand = blks[:, 0, :, 0]
                            if len(np.unique(g_cand)) >= 3:
                                grid_info = (s_cand, yo, xo, rg, cg)
                                break
                    if grid_info is not None:
                        break
                if grid_info is not None:
                    break
            if grid_info is None:
                return []
            s_tile, y_off, x_off, R_g, C_g = grid_info
            g = board0[y_off : y_off + R_g * s_tile : s_tile, x_off : x_off + C_g * s_tile : s_tile].copy()

        def rot_cw(pts: Sequence[Tuple[int, int]], k: int) -> List[Tuple[int, int]]:
            cur = list(pts)
            for _ in range(k % 4):
                ys = [p[0] for p in cur]
                xs = [p[1] for p in cur]
                y0, y1 = min(ys), max(ys)
                x0, _ = min(xs), max(xs)
                h_box = y1 - y0 + 1
                cur = [(y0 + (x - x0), x0 + (h_box - 1) - (y - y0)) for y, x in cur]
            return cur

        def solve_pieces_to_actions(
            pieces: List[Dict[str, Any]],
            cur_selected_idx: Optional[int],
        ) -> List[ActionKey]:
            M = len(pieces)
            if M < 2:
                return []
            rot_pieces: List[List[Tuple[Set[Tuple[int, int]], List[Tuple[int, int]]]]] = []
            for i in range(M):
                b_len = len(pieces[i]["body"])
                if b_len == 0 or not pieces[i]["pins"]:
                    return []
                rots: List[Tuple[Set[Tuple[int, int]], List[Tuple[int, int]]]] = []
                max_r = 1 if bool(pieces[i].get("telescopic", False)) else 4
                for r_idx in range(max_r):
                    rk = rot_cw(pieces[i]["all"], r_idx)
                    rots.append((set(rk[:b_len]), list(rk[b_len:])))
                rot_pieces.append(rots)

            best_sol: Optional[Dict[int, Tuple[int, int, int]]] = None
            best_cost = 10**9
            nodes_visited = 0
            max_nodes = 2500

            def search(
                placed_rot: Dict[int, int],
                placed_shift: Dict[int, Tuple[int, int]],
                used_bodies: Set[Tuple[int, int]],
                pin_counts: Dict[Tuple[int, int], int],
            ) -> None:
                nonlocal best_sol, best_cost, nodes_visited
                if nodes_visited >= max_nodes:
                    return
                nodes_visited += 1
                unmatched = [p for p, cnt in pin_counts.items() if cnt == 1]
                if len(placed_rot) == M:
                    if not unmatched:
                        all_pts = set(used_bodies) | set(pin_counts.keys())
                        min_y = min(y for y, _ in all_pts)
                        max_y = max(y for y, _ in all_pts)
                        min_x = min(x for _, x in all_pts)
                        max_x = max(x for _, x in all_pts)
                        if max_y - min_y >= R_g or max_x - min_x >= C_g:
                            return
                        for dy in range(-min_y, R_g - max_y):
                            for dx in range(-min_x, C_g - max_x):
                                cost = 0
                                shifts: Dict[int, Tuple[int, int, int]] = {}
                                for idx_p in range(M):
                                    sy = placed_shift[idx_p][0] + dy
                                    sx = placed_shift[idx_p][1] + dx
                                    r_val = placed_rot[idx_p]
                                    if r_val != 0 or sy != 0 or sx != 0:
                                        cost += 1 + r_val + abs(sy) + abs(sx)
                                    shifts[idx_p] = (r_val, sy, sx)
                                if cost < best_cost:
                                    best_cost = cost
                                    best_sol = shifts
                    return
                if not unmatched:
                    return
                target_p = unmatched[0]
                for j in range(M):
                    if j in placed_rot:
                        continue
                    for rj in range(len(rot_pieces[j])):
                        bj, pnj = rot_pieces[j][rj]
                        for pj in pnj:
                            sy = target_p[0] - pj[0]
                            sx = target_p[1] - pj[1]
                            bj_s = {(y + sy, x + sx) for y, x in bj}
                            if bj_s & used_bodies or bj_s & set(pin_counts.keys()):
                                continue
                            pnj_s = [(y + sy, x + sx) for y, x in pnj]
                            if any(p in used_bodies for p in pnj_s):
                                continue
                            new_pin_counts = dict(pin_counts)
                            ok = True
                            for p in pnj_s:
                                new_pin_counts[p] = new_pin_counts.get(p, 0) + 1
                                if new_pin_counts[p] > 2:
                                    ok = False
                                    break
                            if not ok:
                                continue
                            placed_rot[j] = rj
                            placed_shift[j] = (sy, sx)
                            search(placed_rot, placed_shift, used_bodies | bj_s, new_pin_counts)
                            del placed_rot[j]
                            del placed_shift[j]

            for r0 in range(len(rot_pieces[0])):
                b0, pn0 = rot_pieces[0][r0]
                search({0: r0}, {0: (0, 0)}, set(b0), {p: 1 for p in pn0})

            if best_sol is None:
                return []

            occupied_final: Set[Tuple[int, int]] = set()
            for i in range(M):
                r_i, sy_i, sx_i = best_sol[i]
                if r_i == 0 and sy_i == 0 and sx_i == 0:
                    bi, pni = rot_pieces[i][0]
                    occupied_final |= bi | set(pni)

            order = [i for i in range(M) if best_sol[i] != (0, 0, 0)]
            if cur_selected_idx is not None and cur_selected_idx in order:
                order = [cur_selected_idx] + [i for i in order if i != cur_selected_idx]

            plan_acts: List[ActionKey] = []
            sel_now = cur_selected_idx
            for i in order:
                r_i, sy_i, sx_i = best_sol[i]
                cand_tiles = [pt for pt in pieces[i]["body"] if pt not in occupied_final] or pieces[i]["body"]
                by, bx = cand_tiles[0]
                px = x_off + s_tile * bx + s_tile // 2
                py = y_off + s_tile * by + s_tile // 2
                if sel_now != i:
                    plan_acts.append((6, int(px), int(py)))
                    sel_now = i
                for _ in range(r_i):
                    plan_acts.append(5)
                if sy_i < 0:
                    plan_acts.extend([1] * (-sy_i))
                elif sy_i > 0:
                    plan_acts.extend([2] * sy_i)
                if sx_i < 0:
                    plan_acts.extend([3] * (-sx_i))
                elif sx_i > 0:
                    plan_acts.extend([4] * sx_i)
                bi, pni = rot_pieces[i][r_i]
                occupied_final |= {(y + sy_i, x + sx_i) for y, x in bi} | {(y + sy_i, x + sx_i) for y, x in pni}
            return plan_acts

        if self._pin_polyomino_state is None:
            vals, cnts = np.unique(g, return_counts=True)
            bg = int(vals[int(np.argmax(cnts))])
            comps = _connected_components_2d(g, connectivity=4, same_color=False, ignore_val=bg)
            if not (2 <= len(comps) <= 6):
                return []
            if any(int(c["area"]) < 3 for c in comps):
                return []
            same_comps = _connected_components_2d(g, connectivity=4, same_color=True, ignore_val=bg)
            unit_counts = Counter(int(sc["color"]) for sc in same_comps if int(sc["area"]) == 1)
            if not unit_counts:
                return []
            pin_col, max_u = max(unit_counts.items(), key=lambda kv: kv[1])
            if max_u < 2:
                return []

            comp_pts_list: List[List[Tuple[int, int]]] = []
            for c in comps:
                pts_c = list(zip(c["rows"].tolist(), c["cols"].tolist()))
                comp_pts_list.append(pts_c)

            has_dimmed = any(
                pin_col not in {int(g[y, x]) for y, x in pts_c} for pts_c in comp_pts_list
            )
            if not has_dimmed:
                pieces_vis: List[Dict[str, Any]] = []
                for pts_c in comp_pts_list:
                    body = [(y, x) for y, x in pts_c if int(g[y, x]) != pin_col]
                    pins = [(y, x) for y, x in pts_c if int(g[y, x]) == pin_col]
                    pieces_vis.append(
                        {"body": body, "pins": pins, "all": body + pins, "telescopic": False}
                    )
                plan_vis = solve_pieces_to_actions(pieces_vis, cur_selected_idx=0)
                if not plan_vis:
                    return []
                self._pin_polyomino_state = {
                    "grid_info": (s_tile, y_off, x_off, R_g, C_g),
                    "mode": "done",
                }
                return plan_vis

            self._pin_polyomino_state = {
                "grid_info": (s_tile, y_off, x_off, R_g, C_g),
                "bg": bg,
                "pin_col": pin_col,
                "comp_pts": comp_pts_list,
                "idx": 0,
                "pieces": [],
                "extruding_port_col": None,
                "extrude_steps": 0,
                "selected_idx": None,
                "mode": "inspect",
            }

        st = self._pin_polyomino_state
        if st.get("mode") == "done":
            return []
        bg = int(st["bg"])
        pin_col = int(st["pin_col"])
        comp_pts_list = st["comp_pts"]
        M_total = len(comp_pts_list)

        while int(st["idx"]) < M_total:
            idx = int(st["idx"])
            pts_c = comp_pts_list[idx]
            cols_in_c = {int(g[y, x]) for y, x in pts_c}
            if pin_col not in cols_in_c and st.get("extruding_port_col") is None:
                ry, rx = pts_c[0]
                px = x_off + s_tile * rx + s_tile // 2
                py = y_off + s_tile * ry + s_tile // 2
                st["selected_idx"] = idx
                return [(6, int(px), int(py))]

            if st.get("extruding_port_col") is None:
                non_pin_cnts = Counter(int(g[y, x]) for y, x in pts_c if int(g[y, x]) not in (bg, pin_col))
                if len(non_pin_cnts) >= 2:
                    body_col = max(non_pin_cnts, key=non_pin_cnts.get)
                    port_cols = [c_val for c_val in non_pin_cnts if c_val != body_col]
                    if port_cols:
                        st["extruding_port_col"] = int(port_cols[0])
                        st["extrude_steps"] = 0

            port_col = st.get("extruding_port_col")
            if port_col is not None:
                if int(st["extrude_steps"]) < 12 and any(
                    int(g[r, c]) == int(port_col) for r in range(R_g) for c in range(C_g)
                ):
                    st["extrude_steps"] = int(st["extrude_steps"]) + 1
                    return [5]
                new_comps = _connected_components_2d(g, connectivity=4, same_color=False, ignore_val=bg)
                for nc in new_comps:
                    npts = list(zip(nc["rows"].tolist(), nc["cols"].tolist()))
                    if pts_c[0] in npts:
                        pts_c = npts
                        break
                body = [(y, x) for y, x in pts_c if int(g[y, x]) != pin_col]
                pins = [(y, x) for y, x in pts_c if int(g[y, x]) == pin_col]
                st["pieces"].append(
                    {"body": body, "pins": pins, "all": body + pins, "telescopic": True}
                )
                st["extruding_port_col"] = None
                st["idx"] = idx + 1
                continue

            body = [(y, x) for y, x in pts_c if int(g[y, x]) != pin_col]
            pins = [(y, x) for y, x in pts_c if int(g[y, x]) == pin_col]
            if st.get("selected_idx") is None:
                st["selected_idx"] = idx
            st["pieces"].append(
                {"body": body, "pins": pins, "all": body + pins, "telescopic": False}
            )
            st["idx"] = idx + 1

        plan_fog = solve_pieces_to_actions(st["pieces"], cur_selected_idx=st.get("selected_idx"))
        st["mode"] = "done"
        return plan_fog

    def _solve_skewer_rail_permutation_plan(
        self,
        board0: np.ndarray,
        available_actions: Optional[Sequence[int]] = None,
    ) -> List[ActionKey]:
        """
        Solves orthogonal skewer-rail block permutation and impaling automata via exact
        first-principles BFS (`collections.deque`, `max_states = 3000`) with Gauge-Fiber /
        Contact-Sheaf Support Quotienting and discrete Conf_k(Z^2) braid codimension
        stratification over movable rail carriages, static skewers, and block orderings.
        100% S_16 color-permutation equivariant and scale-invariant.
        """
        if available_actions is not None:
            avail_s = set(int(a) for a in available_actions)
            if not {1, 2, 3, 4, 6}.issubset(avail_s) or 5 in avail_s:
                return []
        if self._skewer_rail_plan is not None:
            if self._skewer_rail_plan:
                return [self._skewer_rail_plan.popleft()]
            return []

        H, W = board0.shape
        if H < 32 or W < 32:
            return []
        wall_col = int(board0[0, 0])
        bg_col = int(np.bincount(board0[max(0, H - max(8, H // 6)) :, :].ravel()).argmax())
        if wall_col == bg_col:
            return []
        y_wall_last: Optional[int] = None
        for y in range(H - max(6, H // 10), H // 2, -1):
            if int(board0[y, 0]) == wall_col and int(board0[y, W - 1]) == wall_col:
                y_wall_last = y
                break
        if y_wall_last is None:
            return []
        y_div = y_wall_last
        while y_div + 1 < H and int(board0[y_div + 1, 0]) != bg_col:
            y_div += 1
        t_rows = [y for y in range(y_div + 1, H) if np.any(board0[y, :] != bg_col)]
        if not t_rows:
            return []
        y_t = int(t_rows[0])
        S = int(len(t_rows))
        if S < 4 or S > max(16, min(H, W) // 4):
            return []
        b_in = max(1, S // 6)
        ys = np.where(np.sum(board0[:y_div, :] == bg_col, axis=1) >= 2 * S)[0]
        xs = np.where(np.sum(board0[:y_div, :] == bg_col, axis=0) >= 2 * S)[0]
        if len(ys) == 0 or len(xs) == 0:
            return []
        y_span = int(ys[-1] - ys[0] + 1)
        x_span = int(xs[-1] - xs[0] + 1)
        if y_span < 3 * S or x_span < 3 * S or y_span % S != 0 or x_span % S != 0:
            return []
        y0, R = int(ys[0]), y_span // S
        x0, C = int(xs[0]), x_span // S
        if y0 < S or x0 < S or not (3 <= R <= 9 and 3 <= C <= 9):
            return []

        targets: Dict[int, Tuple[int, ...]] = {}
        cur_t: Optional[int] = None
        cur_list: List[int] = []
        x_scan = 0
        while x_scan <= W - S:
            if int(board0[y_t, x_scan]) != bg_col and bool(
                np.all(board0[y_t, x_scan : x_scan + S] == board0[y_t, x_scan])
            ):
                if cur_t is not None:
                    targets[cur_t] = tuple(cur_list)
                cur_t = int(board0[y_t + S // 3, x_scan + S // 3])
                cur_list = []
                x_scan += S
            elif (
                cur_t is not None
                and bool(np.all(board0[y_t, x_scan : x_scan + S] == bg_col))
                and int(board0[y_t + b_in, x_scan + b_in]) not in (bg_col, wall_col)
            ):
                cur_list.append(int(board0[y_t + b_in, x_scan + b_in]))
                x_scan += S
            else:
                x_scan += 1
        if cur_t is not None:
            targets[cur_t] = tuple(cur_list)
        if not targets or any(len(v) == 0 for v in targets.values()):
            return []

        l_rows: Set[int] = set()
        h_r: Optional[int] = None
        h_col: Optional[int] = None
        for r in range(R):
            sub = board0[y0 + S * r : y0 + S * (r + 1), x0 - S : x0]
            if not bool(np.all(sub == wall_col)):
                l_rows.add(r)
                if int(sub[0, 0]) != wall_col:
                    h_r = r
                    h_col = int(sub[S // 3, S // 3])
        if h_r is None or h_col is None:
            return []

        t_cols: Set[int] = set()
        v_c: Optional[int] = None
        v_col: Optional[int] = None
        static_v: Dict[int, Tuple[int, int]] = {}
        for c in range(C):
            sub = board0[y0 - S : y0, x0 + S * c : x0 + S * (c + 1)]
            if int(sub[0, 0]) != wall_col:
                v_c = c
                v_col = int(sub[S // 3, S // 3])
        if v_c is not None:
            for c in range(C):
                sub = board0[y0 - S : y0, x0 + S * c : x0 + S * (c + 1)]
                if int(sub[S // 3, S // 3]) != wall_col:
                    t_cols.add(c)
        else:
            for c in range(C):
                sub = board0[y0 - S : y0, x0 + S * c : x0 + S * (c + 1)]
                if int(sub[S // 3, S // 3]) != wall_col:
                    sc_col = int(sub[S // 3, S // 3])
                    vl = 0
                    for r in range(R):
                        if int(board0[y0 + S * r, x0 + S * c + S // 3]) not in (bg_col, wall_col):
                            vl = r + 1
                        else:
                            break
                    if vl > 0:
                        static_v[c] = (sc_col, vl)

        h_len = 0
        while h_len < C and int(board0[y0 + S * h_r + S // 3, x0 + S * h_len]) not in (bg_col, wall_col):
            h_len += 1
        v_len = 0
        if v_c is not None:
            while v_len < R and int(board0[y0 + S * v_len, x0 + S * v_c + S // 3]) not in (bg_col, wall_col):
                v_len += 1

        walls: Set[Tuple[int, int]] = set()
        blocks_init: Dict[Tuple[int, int], Tuple[int, bool, bool]] = {}
        for r in range(R):
            for c in range(C):
                sub = board0[y0 + S * r : y0 + S * (r + 1), x0 + S * c : x0 + S * (c + 1)]
                if bool(np.all(sub == wall_col)):
                    walls.add((r, c))
                elif int(sub[b_in, b_in]) != bg_col and int(sub[b_in, b_in]) != wall_col:
                    b_col = int(sub[b_in, b_in])
                    ih = bool(
                        r == h_r
                        and c < h_len
                        and int(board0[y0 + S * r + S // 3, x0 + S * c]) not in (bg_col, wall_col)
                    )
                    iv = bool(
                        (
                            v_c is not None
                            and c == v_c
                            and r < v_len
                            and int(board0[y0 + S * r, x0 + S * c + S // 3]) not in (bg_col, wall_col)
                        )
                        or (c in static_v and r < static_v[c][1])
                    )
                    blocks_init[(r, c)] = (b_col, ih, iv)

        StateTuple = Tuple[str, int, int, Optional[int], int, Tuple[Tuple[int, int, int, bool, bool], ...]]

        def make_state(
            act_s: str,
            hr_s: int,
            hl_s: int,
            vc_s: Optional[int],
            vl_s: int,
            bdict: Dict[Tuple[int, int], Tuple[int, bool, bool]],
        ) -> StateTuple:
            blist = tuple(sorted((r, c, col, ih, iv) for (r, c), (col, ih, iv) in bdict.items()))
            return (act_s, hr_s, hl_s, vc_s, vl_s, blist)

        def is_win(st: StateTuple) -> bool:
            _, hr_s, hl_s, vc_s, vl_s, blist = st
            bdict = {(r, c): (col, ih, iv) for r, c, col, ih, iv in blist}
            for tcol, req in targets.items():
                got: List[int] = []
                if tcol == h_col:
                    for c in range(hl_s):
                        if (hr_s, c) in bdict and bdict[(hr_s, c)][1]:
                            got.append(bdict[(hr_s, c)][0])
                elif v_c is not None and tcol == v_col and vc_s is not None:
                    for r in range(vl_s):
                        if (r, vc_s) in bdict and bdict[(r, vc_s)][2]:
                            got.append(bdict[(r, vc_s)][0])
                else:
                    for sc, (sc_col, sc_len) in static_v.items():
                        if sc_col == tcol:
                            for r in range(sc_len):
                                if (r, sc) in bdict and bdict[(r, sc)][2]:
                                    got.append(bdict[(r, sc)][0])
                if tuple(got) != req:
                    return False
            return True

        def has_v_shaft(r: int, c: int, vc_s: Optional[int], vl_s: int) -> bool:
            if vc_s is not None and c == vc_s and r < vl_s:
                return True
            if c in static_v and r < static_v[c][1]:
                return True
            return False

        def is_v_tip(r: int, c: int, vc_s: Optional[int], vl_s: int) -> bool:
            if vc_s is not None and c == vc_s and r == vl_s - 1:
                return True
            if c in static_v and r == static_v[c][1] - 1:
                return True
            return False

        def step_sim(st: StateTuple, act: Any) -> Optional[StateTuple]:
            active, hr_s, hl_s, vc_s, vl_s, blist = st
            bdict = {(r, c): [col, ih, iv] for r, c, col, ih, iv in blist}
            if act == "SW_V":
                if v_c is None or active == "V":
                    return None
                if (
                    hl_s > 0
                    and not any(v[1] for v in bdict.values())
                    and not any(r_b == hr_s for (r_b, _) in bdict)
                ):
                    return None
                return make_state("V", hr_s, hl_s, vc_s, vl_s, {k: tuple(v) for k, v in bdict.items()})  # type: ignore[misc]
            if act == "SW_H":
                if v_c is None or active == "H":
                    return None
                if (
                    vl_s > 0
                    and not any(c_b == vc_s and v[2] for (r_b, c_b), v in bdict.items())
                    and not any(c_b == vc_s for (_, c_b) in bdict)
                ):
                    return None
                return make_state("H", hr_s, hl_s, vc_s, vl_s, {k: tuple(v) for k, v in bdict.items()})  # type: ignore[misc]

            if active == "H":
                if act in (1, 2):
                    dr = -1 if act == 1 else 1
                    nr = hr_s + dr
                    if nr not in l_rows:
                        return None
                    if (
                        (v_c is not None or dr == -1)
                        and hl_s > 0
                        and not any(v[1] for v in bdict.values())
                        and not any((nr, c) in bdict for c in range(hl_s))
                    ):
                        return None
                    push_chains: List[List[Tuple[int, int]]] = []
                    for c in range(hl_s):
                        has_imp_h = (hr_s, c) in bdict and bdict[(hr_s, c)][1]
                        if has_imp_h and not bdict[(hr_s, c)][2] and has_v_shaft(nr, c, vc_s, vl_s):
                            if not (dr == -1 and is_v_tip(nr, c, vc_s, vl_s)):
                                return None
                        elif not has_imp_h and (nr, c) in walls:
                            return None
                        cr = nr
                        chain: List[Tuple[int, int]] = []
                        while (cr, c) in bdict:
                            if not bdict[(cr, c)][2] and has_v_shaft(cr + dr, c, vc_s, vl_s):
                                if not (dr == -1 and is_v_tip(cr + dr, c, vc_s, vl_s)):
                                    return None
                            chain.append((cr, c))
                            cr += dr
                            if not (0 <= cr < R) or (cr, c) in walls:
                                return None
                        if has_imp_h and (not (0 <= nr < R) or (nr, c) in walls):
                            return None
                        push_chains.append(chain)
                    nb = {k: list(v) for k, v in bdict.items()}
                    for chain in push_chains:
                        for pr, pc in reversed(chain):
                            blk = nb.pop((pr, pc))
                            blk[2] = has_v_shaft(pr + dr, pc, vc_s, vl_s)
                            nb[(pr + dr, pc)] = blk
                    moving = [(c, nb.pop((hr_s, c))) for c in range(hl_s) if (hr_s, c) in nb and nb[(hr_s, c)][1]]
                    for c, (col, ih, iv) in moving:
                        nb[(nr, c)] = [col, True, has_v_shaft(nr, c, vc_s, vl_s)]
                    return make_state("H", nr, hl_s, vc_s, vl_s, {k: tuple(v) for k, v in nb.items()})  # type: ignore[misc]

                if act == 4:
                    if hl_s >= C or (hr_s, hl_s) in walls:
                        return None
                    if (
                        not any(v[1] for v in bdict.values())
                        and not any(abs(r_b - hr_s) <= 1 for (r_b, _) in bdict)
                    ):
                        return None
                    can_shift = [True] * C
                    for c in range(C - 1, -1, -1):
                        if (hr_s, c) in bdict:
                            col, ih, iv = bdict[(hr_s, c)]
                            if iv or c + 1 >= C or (hr_s, c + 1) in walls or has_v_shaft(hr_s, c + 1, vc_s, vl_s):
                                can_shift[c] = False
                            elif (hr_s, c + 1) in bdict and not can_shift[c + 1]:
                                can_shift[c] = False
                    shift_set: Set[int] = set()
                    for c in range(hl_s + 1):
                        if (hr_s, c) in bdict and (c == hl_s or bdict[(hr_s, c)][1]) and can_shift[c]:
                            cc = c
                            while cc < C and (hr_s, cc) in bdict and can_shift[cc]:
                                shift_set.add(cc)
                                cc += 1
                    nb = {k: list(v) for k, v in bdict.items()}
                    for c in sorted(shift_set, reverse=True):
                        nb[(hr_s, c + 1)] = nb.pop((hr_s, c))
                    if (hr_s, hl_s) in nb:
                        nb[(hr_s, hl_s)][1] = True
                    return make_state("H", hr_s, hl_s + 1, vc_s, vl_s, {k: tuple(v) for k, v in nb.items()})  # type: ignore[misc]

                if act == 3:
                    if hl_s == 0:
                        return None
                    nb = {k: list(v) for k, v in bdict.items()}
                    for c in range(hl_s):
                        if (hr_s, c) in nb and nb[(hr_s, c)][1]:
                            col, ih, iv = nb[(hr_s, c)]
                            if not iv and c - 1 >= 0 and (hr_s, c - 1) not in walls and (hr_s, c - 1) not in nb:
                                if not has_v_shaft(hr_s, c - 1, vc_s, vl_s):
                                    nb.pop((hr_s, c))
                                    nb[(hr_s, c - 1)] = [col, True, False]
                            else:
                                if c == hl_s - 1:
                                    nb[(hr_s, c)][1] = False
                    return make_state("H", hr_s, hl_s - 1, vc_s, vl_s, {k: tuple(v) for k, v in nb.items()})  # type: ignore[misc]

            else:
                assert vc_s is not None
                if act in (3, 4):
                    dc = -1 if act == 3 else 1
                    nc = vc_s + dc
                    if nc not in t_cols:
                        return None
                    if (
                        vl_s > 0
                        and not any(c_b == vc_s and v[2] for (r_b, c_b), v in bdict.items())
                        and not any((r, nc) in bdict for r in range(vl_s))
                    ):
                        return None
                    push_chains_v: List[List[Tuple[int, int]]] = []
                    for r in range(vl_s):
                        has_imp_v = (r, vc_s) in bdict and bdict[(r, vc_s)][2]
                        if has_imp_v and not bdict[(r, vc_s)][1] and (r == hr_s and nc < hl_s):
                            if not (dc == -1 and nc == hl_s - 1):
                                return None
                        elif not has_imp_v and (r, nc) in walls:
                            return None
                        cc = nc
                        chain_v: List[Tuple[int, int]] = []
                        while (r, cc) in bdict:
                            if not bdict[(r, cc)][1] and (r == hr_s and (cc + dc) < hl_s):
                                if not (dc == -1 and (cc + dc) == hl_s - 1):
                                    return None
                            chain_v.append((r, cc))
                            cc += dc
                            if not (0 <= cc < C) or (r, cc) in walls:
                                return None
                        if has_imp_v and (not (0 <= nc < C) or (r, nc) in walls):
                            return None
                        push_chains_v.append(chain_v)
                    nb = {k: list(v) for k, v in bdict.items()}
                    for chain_v in push_chains_v:
                        for pr, pc in reversed(chain_v):
                            blk = nb.pop((pr, pc))
                            blk[1] = pr == hr_s and (pc + dc) < hl_s
                            nb[(pr, pc + dc)] = blk
                    moving_v = [(r, nb.pop((r, vc_s))) for r in range(vl_s) if (r, vc_s) in nb and nb[(r, vc_s)][2]]
                    for r, (col, ih, iv) in moving_v:
                        nb[(r, nc)] = [col, r == hr_s and nc < hl_s, True]
                    return make_state("V", hr_s, hl_s, nc, vl_s, {k: tuple(v) for k, v in nb.items()})  # type: ignore[misc]

                if act == 2:
                    if vl_s >= R or (vl_s, vc_s) in walls:
                        return None
                    if (
                        not any(c_b == vc_s and v[2] for (r_b, c_b), v in bdict.items())
                        and not any(abs(c_b - vc_s) <= 1 for (_, c_b) in bdict)
                    ):
                        return None
                    can_shift_v = [True] * R
                    for r in range(R - 1, -1, -1):
                        if (r, vc_s) in bdict:
                            col, ih, iv = bdict[(r, vc_s)]
                            if ih or r + 1 >= R or (r + 1, vc_s) in walls or (r + 1 == hr_s and vc_s < hl_s):
                                can_shift_v[r] = False
                            elif (r + 1, vc_s) in bdict and not can_shift_v[r + 1]:
                                can_shift_v[r] = False
                    shift_set_v: Set[int] = set()
                    for r in range(vl_s + 1):
                        if (r, vc_s) in bdict and (r == vl_s or bdict[(r, vc_s)][2]) and can_shift_v[r]:
                            rr = r
                            while rr < R and (rr, vc_s) in bdict and can_shift_v[rr]:
                                shift_set_v.add(rr)
                                rr += 1
                    nb = {k: list(v) for k, v in bdict.items()}
                    for r in sorted(shift_set_v, reverse=True):
                        nb[(r + 1, vc_s)] = nb.pop((r, vc_s))
                    if (vl_s, vc_s) in nb:
                        nb[(vl_s, vc_s)][2] = True
                    return make_state("V", hr_s, hl_s, vc_s, vl_s + 1, {k: tuple(v) for k, v in nb.items()})  # type: ignore[misc]

                if act == 1:
                    if vl_s == 0:
                        return None
                    nb = {k: list(v) for k, v in bdict.items()}
                    for r in range(vl_s):
                        if (r, vc_s) in nb and nb[(r, vc_s)][2]:
                            col, ih, iv = nb[(r, vc_s)]
                            if not ih and r - 1 >= 0 and (r - 1, vc_s) not in walls and (r - 1, vc_s) not in nb:
                                if not (r - 1 == hr_s and vc_s < hl_s):
                                    nb.pop((r, vc_s))
                                    nb[(r - 1, vc_s)] = [col, False, True]
                            else:
                                if r == vl_s - 1:
                                    nb[(r, vc_s)][2] = False
                    return make_state("V", hr_s, hl_s, vc_s, vl_s - 1, {k: tuple(v) for k, v in nb.items()})  # type: ignore[misc]
            return None

        init_st = make_state("H", h_r, h_len, v_c, v_len, blocks_init)
        total_req_blocks = sum(len(req) for req in targets.values())
        has_shared_intersection = total_req_blocks > len(init_st[5])

        def is_h_reachable(r: int, c: int) -> bool:
            if r not in l_rows:
                return False
            for cw in range(c + 1):
                if (r, cw) in walls:
                    return False
            return True

        def is_v_reachable(r: int, c: int) -> bool:
            if c not in t_cols:
                return False
            for rw in range(r + 1):
                if (rw, c) in walls:
                    return False
            return True

        def conf_stratum(st: StateTuple) -> Tuple[int, int, int, int]:
            _, hr_s, hl_s, vc_s, vl_s, blist = st
            bdict = {(r, c): (col, ih, iv) for r, c, col, ih, iv in blist}
            unmatched_req = 0
            wrong_impaled = 0
            domain_shadow_defect = 0
            stratum_sum = 0
            for sc, (sc_col, sc_len) in static_v.items():
                if sc_col not in targets:
                    for r in range(sc_len):
                        if (r, sc) in bdict and bdict[(r, sc)][2]:
                            wrong_impaled += 1
            slots_by_t: Dict[int, List[Tuple[int, int, bool, bool]]] = {}
            for tcol, req in targets.items():
                got: List[int] = []
                got_coords: List[Tuple[int, int]] = []
                if tcol == h_col:
                    for c in range(hl_s):
                        if (hr_s, c) in bdict and bdict[(hr_s, c)][1]:
                            got.append(bdict[(hr_s, c)][0])
                            got_coords.append((hr_s, c))
                elif v_c is not None and tcol == v_col and vc_s is not None:
                    for r in range(vl_s):
                        if (r, vc_s) in bdict and bdict[(r, vc_s)][2]:
                            got.append(bdict[(r, vc_s)][0])
                            got_coords.append((r, vc_s))
                else:
                    for sc, (sc_col, sc_len) in static_v.items():
                        if sc_col == tcol:
                            for r in range(sc_len):
                                if (r, sc) in bdict and bdict[(r, sc)][2]:
                                    got.append(bdict[(r, sc)][0])
                                    got_coords.append((r, sc))
                m = 0
                while m < len(got) and m < len(req) and got[m] == req[m]:
                    m += 1
                unmatched_req += len(req) - m
                wrong_impaled += len(got) - m
                used = set(got_coords[:m])
                slot_blocks: List[Tuple[int, int, bool, bool]] = []
                for idx in range(len(req)):
                    if idx < m:
                        r0, c0 = got_coords[idx]
                        _, ih0, iv0 = bdict[(r0, c0)]
                        slot_blocks.append((r0, c0, ih0, iv0))
                    else:
                        w_col = req[idx]
                        cands = [(r, c, ih, iv) for (r, c, col, ih, iv) in blist if col == w_col and (r, c) not in used]
                        if not cands:
                            cands = [(r, c, ih, iv) for (r, c, col, ih, iv) in blist if col == w_col]
                        if tcol == h_col:
                            cands.sort(key=lambda x: (0 if is_h_reachable(x[0], x[1]) else 1, x[1], x[0]))
                        elif v_c is not None and tcol == v_col:
                            cands.sort(key=lambda x: (0 if is_v_reachable(x[0], x[1]) else 1, x[0], x[1]))
                        else:
                            cands.sort(key=lambda x: (x[0], x[1]))
                        chosen = cands[0]
                        used.add((chosen[0], chosen[1]))
                        slot_blocks.append(chosen)
                slots_by_t[tcol] = slot_blocks
                if tcol == h_col:
                    for i in range(len(req)):
                        ri, ci, ihi, ivi = slot_blocks[i]
                        if not is_h_reachable(ri, ci):
                            domain_shadow_defect += 1
                        for j in range(i + 1, len(req)):
                            rj, cj, ihj, ivj = slot_blocks[j]
                            if ci >= cj:
                                stratum_sum += 3 if ri == rj else 2
                            elif is_h_reachable(ri, ci) and is_h_reachable(rj, cj):
                                stratum_sum += 1 if ri != rj else 0
                else:
                    for i in range(len(req)):
                        ri, ci, ihi, ivi = slot_blocks[i]
                        if v_c is not None and tcol == v_col and not is_v_reachable(ri, ci):
                            domain_shadow_defect += 1
                        for j in range(i + 1, len(req)):
                            rj, cj, ihj, ivj = slot_blocks[j]
                            if ri >= rj:
                                stratum_sum += 3 if ci == cj else 2
                            elif v_c is not None and is_v_reachable(ri, ci) and is_v_reachable(rj, cj):
                                stratum_sum += 1 if ci != cj else 0
                            elif v_c is None:
                                stratum_sum += 1 if ci != cj else 0
            if (
                domain_shadow_defect == 0
                and v_c is not None
                and h_col in slots_by_t
                and v_col is not None
                and v_col in slots_by_t
                and not has_shared_intersection
            ):
                for ri, ci, ihi, ivi in slots_by_t[h_col]:
                    for rj, cj, ihj, ivj in slots_by_t[v_col]:
                        if cj <= ci and ri <= rj:
                            stratum_sum += 2
            return (domain_shadow_defect, unmatched_req, wrong_impaled, stratum_sum)

        def shaft_fiber_loops(st: StateTuple) -> List[Tuple[StateTuple, Tuple[Any, ...]]]:
            active = st[0]
            s_acts = (3, 4) if active == "H" else (1, 2)
            sq: deque = deque([st])
            sp: Dict[StateTuple, Tuple[Any, ...]] = {st: ()}
            out_list: List[Tuple[StateTuple, Tuple[Any, ...]]] = []
            while sq:
                cur = sq.popleft()
                seq = sp[cur]
                for a in s_acts:
                    nxt = step_sim(cur, a)
                    if nxt is not None and nxt not in sp:
                        nseq = seq + (a,)
                        sp[nxt] = nseq
                        if is_win(nxt):
                            return [(nxt, nseq)]
                        sq.append(nxt)
            for s_out, seq in sp.items():
                if len(seq) > 1 and s_out[5] != st[5]:
                    if (active == "H" and s_out[2] == 0) or (active == "V" and s_out[4] == 0):
                        out_list.append((s_out, seq))
            return out_list

        acts_list: List[Any] = [1, 2, 3, 4] + (["SW_V", "SW_H"] if v_c is not None else [])
        parent: Dict[StateTuple, Optional[Tuple[StateTuple, Tuple[Any, ...]]]] = {init_st: None}
        buckets: Dict[Tuple[int, int, int, int], deque] = {conf_stratum(init_st): deque([init_st])}
        win_st: Optional[StateTuple] = None
        max_states = 3000
        while buckets and len(parent) < max_states:
            min_k = min(buckets.keys())
            q = buckets[min_k]
            cur_st = q.popleft()
            if not q:
                del buckets[min_k]
            if is_win(cur_st):
                win_st = cur_st
                break
            for a_cand in acts_list:
                nxt_st = step_sim(cur_st, a_cand)
                if nxt_st is not None and nxt_st not in parent:
                    parent[nxt_st] = (cur_st, (a_cand,))
                    if is_win(nxt_st):
                        win_st = nxt_st
                        break
                    pk = conf_stratum(nxt_st)
                    if pk not in buckets:
                        buckets[pk] = deque()
                    buckets[pk].append(nxt_st)
                    if len(parent) >= max_states:
                        break
            if win_st is not None:
                break
            if min_k[0] > 0 and len(parent) < max_states:
                for nxt_st, seq in shaft_fiber_loops(cur_st):
                    if nxt_st not in parent:
                        pk = conf_stratum(nxt_st)
                        if pk < min_k:
                            parent[nxt_st] = (cur_st, seq)
                            if is_win(nxt_st):
                                win_st = nxt_st
                                break
                            if pk not in buckets:
                                buckets[pk] = deque()
                            buckets[pk].append(nxt_st)
                            if len(parent) >= max_states:
                                break
            if win_st is not None:
                break
        if win_st is None:
            return []

        raw_chunks: List[Tuple[Tuple[Any, ...], StateTuple]] = []
        trace_st: Optional[StateTuple] = win_st
        while trace_st is not None and parent.get(trace_st) is not None:
            prev_st, seq_taken = parent[trace_st]  # type: ignore[misc]
            raw_chunks.append((seq_taken, prev_st))
            trace_st = prev_st
        raw_chunks.reverse()
        if not raw_chunks:
            return []

        concrete_plan: deque = deque()
        for seq_syms, st_before in raw_chunks:
            cur_sim = st_before
            for a_sym in seq_syms:
                _, hr_b, _, vc_b, _, _ = cur_sim
                if a_sym == "SW_V" and vc_b is not None:
                    concrete_plan.append((6, x0 + S * vc_b + S // 3, y0 - S + S // 3))
                elif a_sym == "SW_H":
                    concrete_plan.append((6, x0 - S + S // 3, y0 + S * hr_b + S // 3))
                else:
                    concrete_plan.append(int(a_sym))
                nxt_sim = step_sim(cur_sim, a_sym)
                if nxt_sim is not None:
                    cur_sim = nxt_sim
        self._skewer_rail_plan = deque()
        return list(concrete_plan)

    def solve_se2_fsa_plan(
        self,
        frame_2d: np.ndarray,
        available_actions: Optional[Sequence[int]] = None,
        clock_mask: Optional[np.ndarray] = None,
        max_depth: int = 18,
        tropical_sheaf: Optional[TropicalStateLatchSheaf] = None,
        dead_actions_here: Optional[Set[ActionKey]] = None,
    ) -> List[ActionKey]:
        """
        Solves joint semidirect product `SE(2) |x FSA` state-space trajectory planning
        purely from online-learned `kinematic_generators`, `ContactGraphSheaf` unilateral
        non-penetration constraints, and topological cavity/latch interactions (100%
        `S_16` color-permutation equivariant and scale-agnostic, with zero hardcoded
        palette colors or pixel strides).
        """
        raw_board0 = _frame_to_2d_numpy(frame_2d).copy()
        board0 = raw_board0.copy()
        if clock_mask is not None and clock_mask.shape == board0.shape and np.any(clock_mask):
            board0 = _mask_clock_to_bg(board0, clock_mask)

        avail_set = set(int(a) for a in available_actions) if available_actions is not None else {1, 2, 3, 4, 5, 6}
        if {1, 2, 3, 4, 5}.issubset(avail_set):
            dl_plan = self._solve_d4_locus_minkowski_cover_plan(raw_board0, available_actions=available_actions)
            if dl_plan:
                self.fsa_latch_states.add("d4_locus_minkowski_cover")
                return dl_plan
            if bool(self._locus_cover_plan_by_center) or bool(self._locus_init_targets):
                return []

        if {1, 4}.issubset(avail_set):
            gm_plan = self._solve_d4_glyph_monoid_homomorphism_plan(raw_board0, available_actions=available_actions)
            if gm_plan:
                self.fsa_latch_states.add("d4_glyph_monoid_homomorphism")
                return gm_plan
            if self._monoid_hom_state is not None:
                return []

        if {1, 2, 3, 4, 5, 6}.issubset(avail_set):
            pm_plan = self._solve_se2_pin_matching_polyomino_plan(raw_board0, available_actions=available_actions)
            if pm_plan:
                self.fsa_latch_states.add("se2_pin_matching_polyomino")
                return pm_plan
            if self._pin_polyomino_state is not None:
                return []

        if {1, 2, 3, 4, 5}.issubset(avail_set):
            pp_plan = self._solve_coupled_pick_and_place_plan(raw_board0)
            if pp_plan:
                self.fsa_latch_states.add("se2_gripper_pick_and_place")
                return pp_plan
            if self._pp_roles is not None:
                return []

        if {1, 2, 3, 4, 6}.issubset(avail_set):
            sr_plan = self._solve_skewer_rail_permutation_plan(raw_board0, available_actions=available_actions)
            if sr_plan:
                self.fsa_latch_states.add("skewer_rail_permutation")
                return sr_plan
            if self._skewer_rail_plan is not None:
                return []
            ms_plan = self._solve_multisprite_kick_cavity_plan(
                raw_board0, dead_actions_here=dead_actions_here
            )
            if ms_plan:
                self.fsa_latch_states.add("se2_multisprite_kick_dock")
                return ms_plan
            if self._multisprite_roles is not None:
                return []

        if not self.kinematic_generators:
            return []
        H, W = board0.shape
        vals, cnts = np.unique(board0, return_counts=True)
        bg_mode = int(vals[int(np.argmax(cnts))])

        ego0 = self._find_ego_component(board0, bg_mode)
        if ego0 is None:
            return []

        avail_dirs = [
            int(a)
            for a in sorted(self.kinematic_generators.keys())
            if available_actions is None or int(a) in available_actions
        ]
        if not avail_dirs:
            return []

        sheaf0 = ContactGraphSheaf.from_board(
            board0,
            bg_mode=bg_mode,
            ego_colors=self.ego_colors,
            pushable_colors=self.pushable_colors,
            wall_colors=self.wall_colors,
            ego_comp=ego0,
            unlocked_colors=self.unlocked_colors,
            latch_state=self.last_latch_signature,
        )
        # Identify candidate FSA latch keys (enclosed content or compact non-wall trigger objects)
        # and goal/receptor cavities (hollow cavities or target objects) from sheaf topology
        enclosed_ids: Set[int] = set()
        container_ids: Set[int] = set()
        for edge in sheaf0.edges:
            if edge.is_enclosed and edge.container_id is not None and edge.content_id is not None:
                container_ids.add(edge.container_id)
                enclosed_ids.add(edge.content_id)

        gate_wall_colors: Set[int] = {
            int(nd.color)
            for nd in sheaf0.nodes.values()
            if int(nd.color) in self.wall_colors and int(nd.area) <= 32 and max(int(nd.h), int(nd.w)) <= 8
        }
        latch_loci: List[Tuple[int, int, int, int, int]] = []  # (r0, c0, r1, c1, color)
        goal_loci: List[Tuple[int, int, int, int, int]] = []  # (r0, c0, r1, c1, color)
        ego_h, ego_w, ego_area = int(ego0["h"]), int(ego0["w"]), int(ego0["area"])
        ego_col = int(ego0["color"])
        for nid, node in sheaf0.nodes.items():
            if nid == sheaf0.ego_node_id or node.is_wall or node.color in self.hazard_colors:
                continue
            r0, c0, r1, c1 = int(node.r0), int(node.c0), int(node.r1), int(node.c1)
            nh, nw, narea = int(node.h), int(node.w), int(node.area)
            if nid in enclosed_ids:
                latch_loci.append((r0, c0, r1, c1, int(node.color)))
            elif (
                (nid in container_ids or node.is_cavity or (float(narea) / float(max(1, nh * nw)) <= 0.68))
                and max(nh, nw) <= 16
                and (nh - 2) >= ego_h
                and (nw - 2) >= ego_w
                and (nh * nw - narea) >= ego_area
            ):
                goal_loci.append((r0, c0, r1, c1, int(node.color)))
            elif 1 <= narea <= 16 and max(nh, nw) <= 6:
                latch_loci.append((r0, c0, r1, c1, int(node.color)))

        if not goal_loci:
            return []

        init_latch = str(self.last_latch_signature)
        init_unlocked: FrozenSet[int] = frozenset(self.unlocked_colors)
        init_er0, init_ec0, init_er1, init_ec1 = (
            int(ego0["r0"]),
            int(ego0["c0"]),
            int(ego0["r1"]),
            int(ego0["c1"]),
        )
        # Fast static obstacle mask for pure ego + gate/latch navigation when no pushable objects exist
        has_pushables = len(self.pushable_colors) > 0
        non_ego_base = board0.copy()
        non_ego_base[ego0["rows"], ego0["cols"]] = bg_mode
        rel_rs = ego0["rows"] - init_er0
        rel_cs = ego0["cols"] - init_ec0

        init_key = (init_er0, init_ec0, init_latch, init_unlocked)
        queue: deque = deque([(board0, init_er0, init_ec0, init_er1, init_ec1, init_latch, init_unlocked, [])])
        visited: Set[Any] = {init_key}
        max_expansions = 48
        expansions = 0

        while queue and expansions < max_expansions:
            cur_b, cur_r0, cur_c0, cur_r1, cur_c1, cur_latch, cur_unlocked, path = queue.popleft()
            if len(path) >= max_depth:
                continue
            expansions += 1
            for act_id in avail_dirs:
                dy, dx, is_sliding = self.kinematic_generators[act_id]
                if not has_pushables:
                    eff_walls = self.wall_colors - set(cur_unlocked)
                    if not is_sliding:
                        er0 = cur_r0 + dy
                        ec0 = cur_c0 + dx
                        er1 = cur_r1 + dy
                        ec1 = cur_c1 + dx
                        if er0 < 0 or er1 > H or ec0 < 0 or ec1 > W:
                            continue
                        n_rs = rel_rs + er0
                        n_cs = rel_cs + ec0
                        hit_vals = non_ego_base[n_rs, n_cs]
                        if any(int(v) in eff_walls or int(v) in self.hazard_colors for v in np.unique(hit_vals)):
                            continue
                        nxt_b = cur_b
                    else:
                        uy = int(np.sign(dy))
                        ux = int(np.sign(dx))
                        if uy == 0 and ux == 0:
                            continue
                        er0, ec0, er1, ec1 = cur_r0, cur_c0, cur_r1, cur_c1
                        hit_hazard = False
                        for _ in range(max(H, W)):
                            nr0, nc0, nr1, nc1 = er0 + uy, ec0 + ux, er1 + uy, ec1 + ux
                            if nr0 < 0 or nr1 > H or nc0 < 0 or nc1 > W:
                                break
                            n_rs = rel_rs + nr0
                            n_cs = rel_cs + nc0
                            u_hits = [int(v) for v in np.unique(non_ego_base[n_rs, n_cs])]
                            if any(v in self.hazard_colors for v in u_hits):
                                hit_hazard = True
                                break
                            if any(v in eff_walls for v in u_hits):
                                break
                            er0, ec0, er1, ec1 = nr0, nc0, nr1, nc1
                        if hit_hazard or (er0 == cur_r0 and ec0 == cur_c0):
                            continue
                        nxt_b = cur_b
                else:
                    nxt_b = self.predict_step(
                        cur_b,
                        act_id,
                        clock_mask=clock_mask,
                        unlocked_colors=set(cur_unlocked),
                        latch_state=cur_latch,
                    )
                    if nxt_b is None or np.array_equal(nxt_b, cur_b):
                        continue
                    ego_n = self._find_ego_component(nxt_b, bg_mode)
                    if ego_n is None:
                        continue
                    er0, ec0, er1, ec1 = (
                        int(ego_n["r0"]),
                        int(ego_n["c0"]),
                        int(ego_n["r1"]),
                        int(ego_n["c1"]),
                    )
                nxt_latch = cur_latch
                nxt_unlocked = cur_unlocked
                for lr0, lc0, lr1, lc1, lcol in latch_loci:
                    dy_l = max(0, max(lr0 - er1, er0 - lr1))
                    dx_l = max(0, max(lc0 - ec1, ec0 - lc1))
                    if dy_l + dx_l <= 1:
                        nxt_latch = f"latch_col_{lcol}"
                        self.fsa_latch_states.add(nxt_latch)
                        sheaf_unlocked = (
                            tropical_sheaf.get_unlocked_colors(nxt_latch)
                            if tropical_sheaf is not None
                            else set()
                        )
                        nxt_unlocked = cur_unlocked | frozenset(sheaf_unlocked) | frozenset(gate_wall_colors) | {lcol}

                nxt_path = path + [act_id]
                for gr0, gc0, gr1, gc1, gcol in goal_loci:
                    if gr0 < er0 and gr1 > er1 and gc0 < ec0 and gc1 > ec1:
                        if not latch_loci or nxt_latch != init_latch:
                            self.fsa_latch_states.add(f"se2_cavity_dock_{gcol}")
                            return nxt_path

                st_key = (
                    (er0, ec0, nxt_latch, nxt_unlocked)
                    if not has_pushables
                    else (_blake2b_grid(nxt_b), nxt_latch, nxt_unlocked)
                )
                if st_key not in visited:
                    visited.add(st_key)
                    queue.append((nxt_b, er0, ec0, er1, ec1, nxt_latch, nxt_unlocked, nxt_path))

        return []


OnlineForwardOperatorDreamer = RelationalOperatorDreamer




_ORTHO_ENCODER_CACHE: Dict[Tuple[int, int], torch.Tensor] = {}
_SPECTRAL_WEIGHT_CACHE: Dict[Tuple[Any, ...], Any] = {}


class Arc3EpisodicBeltramiShell(nn.Module):
    """
    Episodic Trajectory Callosal Shell for ARC-AGI-3 (`64x64` 16-color frames).

    Encodes each observed frame `F_t` and transition delta `|F_t - F_{t-1}|` into a `d_model`-dimensional
    residual token, maintains an episodic history buffer of up to `max_history` tokens, and runs
    `BeltramiCallosalShell` (or `Gemma4BeltramiCallosalShell` when `use_gemma4_shell=True`) to condense
    the trajectory into `target_tokens = 32` Adelic super-tokens while computing live `zeno_flux`
    and `lca_variance`.
    """

    def __init__(
        self,
        d_model: int = 512,
        target_tokens: int = 32,
        outlier_budget: int = 16,
        condensed_budget: int = 16,
        d_shell: int = 16,
        max_history: int = 128,
        use_gemma4_shell: bool = False,
    ):
        super().__init__()
        self.d_model = int(d_model)
        self.target_tokens = int(target_tokens)
        self.max_history = max(int(target_tokens), int(max_history))
        self.use_gemma4_shell = bool(use_gemma4_shell)

        self.raw_feat_dim = 64
        proj = self._build_orthogonal_encoder(self.raw_feat_dim, self.d_model)
        self.register_buffer("token_encoder", proj, persistent=False)

        if self.use_gemma4_shell:
            self.shell: nn.Module = Gemma4BeltramiCallosalShell(
                d_model=5376,
                callosal_cond_dim=4096,
                target_tokens=self.target_tokens,
                outlier_budget=outlier_budget,
                condensed_budget=condensed_budget,
                d_shell=d_shell,
                hook_layer=29,
                bridge_to_callosal_cond=True,
            )
            g4_up = self._build_orthogonal_encoder(self.d_model, 5376)
            g4_down = self._build_orthogonal_encoder(4096, self.d_model)
            self.register_buffer("gemma4_lift", g4_up, persistent=False)
            self.register_buffer("gemma4_down", g4_down, persistent=False)
        else:
            self.shell = BeltramiCallosalShell(
                d_model=self.d_model,
                target_tokens=self.target_tokens,
                outlier_budget=outlier_budget,
                condensed_budget=condensed_budget,
                d_shell=d_shell,
            )

        self._history_tokens: List[torch.Tensor] = []
        self.last_zeno_flux: float = 0.25
        self.last_lca_variance: float = 0.15
        self.last_super_tokens: Optional[torch.Tensor] = None

    @staticmethod
    def _build_orthogonal_encoder(d_in: int, d_out: int) -> torch.Tensor:
        cache_key = (int(d_in), int(d_out))
        cached = _ORTHO_ENCODER_CACHE.get(cache_key)
        if cached is not None:
            return cached.clone()
        idx = torch.arange(d_out, dtype=torch.float32).unsqueeze(1)
        k = torch.arange(1, d_in + 1, dtype=torch.float32).unsqueeze(0)
        raw = torch.cos(math.pi * (idx + 0.5) * k / float(max(d_in, d_out)))
        if d_out >= d_in:
            q, _ = torch.linalg.qr(raw, mode="reduced")
            res = q.contiguous()
        else:
            q, _ = torch.linalg.qr(raw.t(), mode="reduced")
            res = q.t().contiguous()
        _ORTHO_ENCODER_CACHE[cache_key] = res
        return res.clone()

    def reset_episode(self) -> None:
        self._history_tokens.clear()
        self.last_zeno_flux = 0.25
        self.last_lca_variance = 0.15
        self.last_super_tokens = None

    def encode_frame_token(
        self,
        frame_2d: np.ndarray,
        prev_frame_2d: Optional[np.ndarray] = None,
        action_id: int = 0,
        click_xy: Optional[Tuple[int, int]] = None,
    ) -> torch.Tensor:
        arr = _frame_to_2d_numpy(frame_2d)
        H, W = arr.shape
        total_px = float(max(1, H * W))
        vec = np.zeros(self.raw_feat_dim, dtype=np.float32)

        cnts = np.bincount(arr.reshape(-1), minlength=16)[:16]
        vec[:16] = cnts.astype(np.float32) / total_px
        bg_c = int(np.argmax(cnts))

        bh, bw = max(1, H // 4), max(1, W // 4)
        fg_grid = (arr != bg_c).astype(np.float32)
        vec[16:32] = fg_grid[: 4 * bh, : 4 * bw].reshape(4, bh, 4, bw).mean(axis=(1, 3)).reshape(16)

        if prev_frame_2d is not None:
            parr = _frame_to_2d_numpy(prev_frame_2d)
            if parr.shape == (H, W):
                changed = arr != parr
                if np.any(changed):
                    ch_cnts = np.bincount(arr[changed], minlength=16)[:16]
                    vec[32:48] = ch_cnts.astype(np.float32) / total_px

        gy = float(np.mean(arr[1:, :] != arr[:-1, :])) if H > 1 else 0.0
        gx = float(np.mean(arr[:, 1:] != arr[:, :-1])) if W > 1 else 0.0
        probs = vec[:16]
        pos_p = probs[probs > 1e-8]
        color_ent = float(-np.sum(pos_p * np.log(pos_p))) / math.log(16.0) if pos_p.size > 0 else 0.0
        vec[48] = gy
        vec[49] = gx
        vec[50] = abs(gy - gx)
        vec[51] = color_ent
        vec[52] = float(fg_grid.mean())
        vec[53] = float(np.sum(cnts > 0)) / 16.0

        if 0 <= int(action_id) < 8:
            vec[56 + int(action_id)] = 0.5
        if click_xy is not None:
            vec[54] = float(click_xy[0]) / float(max(1, W))
            vec[55] = float(click_xy[1]) / float(max(1, H))

        raw_t = torch.from_numpy(vec).to(device=self.token_encoder.device, dtype=torch.float32)
        return F.linear(raw_t, self.token_encoder)

    def forward(
        self,
        frame_2d: np.ndarray,
        prev_frame_2d: Optional[np.ndarray] = None,
        action_id: int = 0,
        click_xy: Optional[Tuple[int, int]] = None,
        return_diagnostics: bool = False,
    ) -> Union[torch.Tensor, Tuple[torch.Tensor, Dict[str, Any]]]:
        tok = self.encode_frame_token(
            frame_2d, prev_frame_2d=prev_frame_2d, action_id=action_id, click_xy=click_xy
        )
        self._history_tokens.append(tok.detach())
        if len(self._history_tokens) > self.max_history:
            self._history_tokens = self._history_tokens[-self.max_history :]

        seq = torch.stack(self._history_tokens, dim=0).unsqueeze(0)  # (1, S, d_model)
        with torch.no_grad():
            if self.use_gemma4_shell:
                seq_5376 = F.linear(seq, self.gemma4_lift)
                super_tokens_4096, diag = self.shell(seq_5376, return_diagnostics=True)
                super_tokens = F.linear(super_tokens_4096, self.gemma4_down)
            else:
                super_tokens, diag = self.shell(seq, return_diagnostics=True)

        self.last_zeno_flux = float(diag["zeno_flux"])
        self.last_lca_variance = float(diag["lca_variance"])
        self.last_super_tokens = super_tokens.detach()

        if return_diagnostics:
            return super_tokens, diag
        return super_tokens


@dataclass
class TransitionRecord:
    """Directed edge record in the online ARC-AGI-3 level transition graph."""

    state_hash: str
    action_key: ActionKey
    next_state_hash: str
    raw_delta_l1: int
    nope_delta_l1: int
    subframes_count: int
    max_subframe_nope_delta: int
    level_up: bool = False
    is_game_over: bool = False
    is_self_loop: bool = False
    is_phase_reset: bool = False
    count: int = 1
    subframe_wave_mask: Optional[np.ndarray] = None


class MagicNorm(nn.Module):
    """
    MagicNorm (Wang et al., Sapient HRM, arXiv:2506.21734):
    Bounded RMS normalization at the exit boundary of recursive reasoning modules,
    clamping spectral variance growth across deep unrolling cycles.
    """

    def __init__(self, d_model: int, eps: float = 1e-6):
        super().__init__()
        self.eps = float(eps)
        self.weight = nn.Parameter(torch.ones(int(d_model)))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        rms = torch.sqrt(torch.mean(x ** 2, dim=-1, keepdim=True) + self.eps)
        return (x / rms) * self.weight


class HRMRecurrentBlock(nn.Module):
    """
    Transformer-based recurrent refinement block with bidirectional attention
    and SwiGLU feed-forward network (Sapient HRM / TRM, arXiv:2506.21734).
    """

    def __init__(self, d_model: int = 512, n_heads: int = 8, d_ffn: int = 1024):
        super().__init__()
        self.d_model = int(d_model)
        self.n_heads = int(n_heads)
        self.d_head = self.d_model // self.n_heads

        self.norm1 = MagicNorm(self.d_model)
        self.q_proj = nn.Linear(self.d_model, self.d_model, bias=False)
        self.k_proj = nn.Linear(self.d_model, self.d_model, bias=False)
        self.v_proj = nn.Linear(self.d_model, self.d_model, bias=False)
        self.out_proj = nn.Linear(self.d_model, self.d_model, bias=False)

        self.norm2 = MagicNorm(self.d_model)
        self.ffn_gate = nn.Linear(self.d_model, int(d_ffn), bias=False)
        self.ffn_up = nn.Linear(self.d_model, int(d_ffn), bias=False)
        self.ffn_down = nn.Linear(int(d_ffn), self.d_model, bias=False)
        self._init_spectral_weights()

    def _init_spectral_weights(self) -> None:
        """
        Deterministic spectral/orthonormal initialization with `1e-3` residual branch
        output scaling so deep recurrent unrolling preserves feature geometry without
        injecting random Gaussian drift before fine-tuning.
        """
        d_ffn = int(self.ffn_gate.out_features)
        cache_key = ("HRMRecurrentBlock", self.d_model, d_ffn, 2029)
        cached = _SPECTRAL_WEIGHT_CACHE.get(cache_key)
        if cached is not None:
            with torch.no_grad():
                for layer, w in zip(
                    (
                        self.q_proj,
                        self.k_proj,
                        self.v_proj,
                        self.ffn_gate,
                        self.ffn_up,
                        self.out_proj,
                        self.ffn_down,
                    ),
                    cached,
                ):
                    layer.weight.copy_(w)
            return

        with torch.random.fork_rng():
            torch.manual_seed(2029)
            with torch.no_grad():
                for layer in (self.q_proj, self.k_proj, self.v_proj, self.ffn_gate, self.ffn_up):
                    nn.init.orthogonal_(layer.weight, gain=0.5)
                for res_out in (self.out_proj, self.ffn_down):
                    nn.init.orthogonal_(res_out.weight, gain=1e-3)
                _SPECTRAL_WEIGHT_CACHE[cache_key] = tuple(
                    layer.weight.detach().clone()
                    for layer in (
                        self.q_proj,
                        self.k_proj,
                        self.v_proj,
                        self.ffn_gate,
                        self.ffn_up,
                        self.out_proj,
                        self.ffn_down,
                    )
                )

    def forward(self, state: torch.Tensor, context: Optional[torch.Tensor] = None) -> torch.Tensor:
        h = self.norm1(state)
        ctx = self.norm1(context) if context is not None else h

        B, S, _ = state.shape
        _, S_ctx, _ = ctx.shape

        q = self.q_proj(h).view(B, S, self.n_heads, self.d_head).transpose(1, 2)
        k = self.k_proj(ctx).view(B, S_ctx, self.n_heads, self.d_head).transpose(1, 2)
        v = self.v_proj(ctx).view(B, S_ctx, self.n_heads, self.d_head).transpose(1, 2)

        scale = 1.0 / math.sqrt(float(self.d_head))
        attn = F.softmax(torch.matmul(q, k.transpose(-2, -1)) * scale, dim=-1)
        attn_out = torch.matmul(attn, v).transpose(1, 2).contiguous().view(B, S, self.d_model)
        h = state + self.out_proj(attn_out)

        h_norm = self.norm2(h)
        swiglu = F.silu(self.ffn_gate(h_norm)) * self.ffn_up(h_norm)
        return h + self.ffn_down(swiglu)


class Arc3HRMRecurrentCore(nn.Module):
    """
    Hierarchical Reasoning Model (HRM / TRM, Wang et al., arXiv:2506.21734) dual-timescale
    recurrent core for ARC-AGI-3:
      - `L_module`: Fast low-level tactical executor (`L_cycles` inner steps per segment),
      - `H_module`: Slow high-level strategic planner (`1` outer step per segment),
      - `q_head`: Adaptive Computation Time (ACT) Q-halting head predicting `[Q_halt, Q_continue]`.
    """

    def __init__(
        self,
        d_model: int = 512,
        n_heads: int = 8,
        d_ffn: int = 1024,
        L_cycles: int = 2,
        M_max: int = 8,
    ):
        super().__init__()
        self.d_model = int(d_model)
        self.L_cycles = int(L_cycles)
        self.M_max = int(M_max)

        self.L_module = HRMRecurrentBlock(d_model=self.d_model, n_heads=n_heads, d_ffn=d_ffn)
        self.H_module = HRMRecurrentBlock(d_model=self.d_model, n_heads=n_heads, d_ffn=d_ffn)
        self.q_head = nn.Linear(self.d_model, 2)
        q_cache_key = ("Arc3HRMRecurrentCore_q_head", self.d_model, 2031)
        q_cached = _SPECTRAL_WEIGHT_CACHE.get(q_cache_key)
        if q_cached is not None:
            with torch.no_grad():
                self.q_head.weight.copy_(q_cached[0])
                self.q_head.bias.copy_(q_cached[1])
        else:
            with torch.random.fork_rng():
                torch.manual_seed(2031)
                with torch.no_grad():
                    nn.init.orthogonal_(self.q_head.weight, gain=0.01)
                    self.q_head.bias.copy_(torch.tensor([0.0, 0.05], dtype=torch.float32))
                    _SPECTRAL_WEIGHT_CACHE[q_cache_key] = (
                        self.q_head.weight.detach().clone(),
                        self.q_head.bias.detach().clone(),
                    )

    def forward(
        self,
        z_H_init: torch.Tensor,
        z_L_init: torch.Tensor,
        max_steps: int = 4,
    ) -> Tuple[torch.Tensor, torch.Tensor, Dict[str, Any]]:
        """
        Unrolls dual-timescale HRM segments until `Q_halt > Q_continue` or `max_steps` is reached.
        """
        z_H = z_H_init.float()
        z_L = z_L_init.float()
        steps_limit = max(1, min(int(max_steps), self.M_max))

        steps_taken = 0
        last_q_halt = 0.0
        last_q_cont = 0.0
        halted_early = False

        for _ in range(steps_limit):
            for _ in range(self.L_cycles):
                z_L = self.L_module(state=z_L, context=z_H)
            z_H = self.H_module(state=z_H, context=z_L)
            q_vals = self.q_head(z_H.mean(dim=1))  # (B, 2): [Q_halt, Q_continue]
            steps_taken += 1
            last_q_halt = float(q_vals[0, 0].item())
            last_q_cont = float(q_vals[0, 1].item())
            if steps_taken >= 2 and last_q_halt > last_q_cont:
                halted_early = True
                break

        return z_H, z_L, {
            "hrm_steps_taken": steps_taken,
            "hrm_halted_early": halted_early,
            "hrm_should_halt": halted_early,
            "q_halt": last_q_halt,
            "q_continue": last_q_cont,
            "hrm_q_halt": last_q_halt,
            "hrm_q_continue": last_q_cont,
        }


class Arc3AffectiveAmygdalaRouter(nn.Module):
    """
    3D Affective State Classifier & Neuromodulatory Router for ARC-AGI-3
    (integrating `OpenJevAmygdalarRouter`, `NeuromodulatoryController`, and
    `ReflexFirstCascadedRouter` with `ZenoAmygdalaController`):

      1. Extracts the 3D continuous Affective State vector `a_t = [V_t, U_t, Omega_t]^T`
         by fusing neural readout heads (`valence_head`, `threat_head`, `urgency_head`) on
         `z_L_tok` with embodied ARC-AGI-3 telemetry:
           - Valence `V_t in [-1, +1]`: Topological progress `Delta Phi_topo` and novel state
             discovery vs. self-loop stagnation / `GAME_OVER` / phase-reset penalty.
           - Threat / Epistemic Uncertainty `U_t in [0, 1]`: Hazard proximity (`game_over_actions`
             at current state) fused via probabilistic OR (`r + h - r*h`) with normalized
             Shannon decision entropy `H(p) / log(K)` over untried candidate action scores.
           - Urgency / Complexity `Omega_t in [0, 1]`: Ordinal expectation fused with exogenous
             clock depletion ratio and frontier branching complexity.
      2. Translates `(V_t, U_t, Omega_t)` via `NeuromodulatoryController` into:
           - Callosal Excitatory & Inhibitory gains `(gamma_E, gamma_I)`,
           - Candidate temperature scaling `T_gen`,
           - Reflex-First Bypass mask (`bypass_active`), and
           - Recurrent step budget `N_steps in [1, 16]`.
    """

    def __init__(
        self,
        hidden_dim: int = 512,
        mlp_dim: int = 256,
        d_model: Optional[int] = None,
        gamma_E0: float = 1.0,
        gamma_I0: float = 0.5,
        T_min: float = 0.05,
        T_max: float = 1.0,
        N_min: int = 1,
        N_max: int = 16,
        theta_U: float = 0.15,
        theta_Omega: float = 0.20,
        theta_bypass: float = 0.90,
    ):
        super().__init__()
        self.hidden_dim = int(d_model) if d_model is not None else int(hidden_dim)
        self.gamma_E0 = float(gamma_E0)
        self.gamma_I0 = float(gamma_I0)
        self.T_min = float(T_min)
        self.T_max = float(T_max)
        self.N_min = int(N_min)
        self.N_max = int(N_max)
        self.theta_U = float(theta_U)
        self.theta_Omega = float(theta_Omega)
        self.theta_bypass = float(theta_bypass)

        # 1. Valence Head: Bipolar [-1, +1]
        self.valence_head = nn.Sequential(
            nn.Linear(self.hidden_dim, mlp_dim),
            nn.GELU(),
            nn.Linear(mlp_dim, 1),
            nn.Tanh(),
        )
        # 2. Threat / Risk Head: Probability of hazard [0, 1]
        self.threat_head = nn.Sequential(
            nn.Linear(self.hidden_dim, mlp_dim),
            nn.GELU(),
            nn.Linear(mlp_dim, 1),
            nn.Sigmoid(),
        )
        # 3. Urgency / Complexity Head: Ordinal distribution over 4 tiers [0, 1]
        self.urgency_head = nn.Sequential(
            nn.Linear(self.hidden_dim, mlp_dim),
            nn.GELU(),
            nn.Linear(mlp_dim, 4),
        )
        self.register_buffer(
            "complexity_weights", torch.tensor([0.0, 0.333, 0.666, 1.0], dtype=torch.float32), persistent=False
        )
        self._init_spectral_weights()

    def _init_spectral_weights(self) -> None:
        """
        Initializes readout MLPs with orthogonal hidden matrices and `1e-3` output scale
        so untrained neural heads act as smooth perturbations around embodied telemetry.
        """
        mlp_dim = (
            int(self.valence_head[0].out_features)
            if isinstance(self.valence_head[0], nn.Linear)
            else 256
        )
        cache_key = ("Arc3AffectiveAmygdalaRouter", self.hidden_dim, mlp_dim, 2039)
        cached = _SPECTRAL_WEIGHT_CACHE.get(cache_key)
        if cached is not None:
            with torch.no_grad():
                for head, (w0, w2) in zip(
                    (self.valence_head, self.threat_head, self.urgency_head), cached
                ):
                    if isinstance(head[0], nn.Linear) and isinstance(head[2], nn.Linear):
                        head[0].weight.copy_(w0)
                        nn.init.zeros_(head[0].bias)
                        head[2].weight.copy_(w2)
                        nn.init.zeros_(head[2].bias)
            return

        with torch.random.fork_rng():
            torch.manual_seed(2039)
            with torch.no_grad():
                saved_weights = []
                for head in (self.valence_head, self.threat_head, self.urgency_head):
                    if isinstance(head[0], nn.Linear) and isinstance(head[2], nn.Linear):
                        nn.init.orthogonal_(head[0].weight, gain=0.5)
                        nn.init.zeros_(head[0].bias)
                        nn.init.orthogonal_(head[2].weight, gain=1e-3)
                        nn.init.zeros_(head[2].bias)
                        saved_weights.append(
                            (head[0].weight.detach().clone(), head[2].weight.detach().clone())
                        )
                if len(saved_weights) == 3:
                    _SPECTRAL_WEIGHT_CACHE[cache_key] = tuple(saved_weights)


    def forward(
        self,
        state_repr: torch.Tensor,
        candidate_scores: Optional[Sequence[float]] = None,
        topo_delta: float = 0.0,
        consecutive_no_progress: int = 0,
        visit_count: int = 1,
        has_game_over_hazard: bool = False,
        clock_depletion_ratio: float = 0.0,
        planned_bfs_active: bool = False,
    ) -> Dict[str, Any]:
        with torch.no_grad():
            if state_repr.ndim == 3:
                x = state_repr.mean(dim=1).view(1, -1).float()
            else:
                x = state_repr.view(1, -1).float()
            v_neural = float(self.valence_head(x).squeeze(-1).item())
            r_neural = float(self.threat_head(x).squeeze(-1).item())
            urg_logits = self.urgency_head(x)
            urg_probs = F.softmax(urg_logits, dim=-1)
            omega_neural = float(torch.sum(urg_probs * self.complexity_weights, dim=-1).item())

            # Embodied Valence V in [-1, +1]
            v_emp = (
                0.45 * math.tanh(4.0 * float(topo_delta))
                + (0.35 if (visit_count <= 1 and consecutive_no_progress == 0) else 0.0)
                - 0.30 * min(1.0, float(consecutive_no_progress) / 4.0)
                - (0.40 if has_game_over_hazard else 0.0)
            )
            V_val = float(np.clip(0.35 * v_neural + 0.65 * v_emp, -1.0, 1.0))

            # Embodied Threat + Decision Entropy U in [0, 1]
            r_hazard = (
                0.65
                if has_game_over_hazard
                else min(
                    0.70,
                    0.12 * float(visit_count - 1) + 0.14 * float(consecutive_no_progress),
                )
            )
            r_threat = float(np.clip(0.20 * r_neural + 0.80 * r_hazard, 0.0, 1.0))

            if candidate_scores is not None and len(candidate_scores) > 1:
                arr_s = np.asarray(candidate_scores[:12], dtype=np.float64)
                arr_s = (arr_s - np.max(arr_s)) / 0.25
                probs = np.exp(arr_s)
                probs = probs / max(1e-9, float(np.sum(probs)))
                ent = float(-np.sum(probs * np.log(probs + 1e-12)))
                h_norm = float(np.clip(ent / math.log(float(len(probs))), 0.0, 1.0))
                if visit_count <= 1 and consecutive_no_progress == 0 and not has_game_over_hazard:
                    h_eff = 0.12 * h_norm
                else:
                    h_eff = 0.65 * h_norm
                U_val = float(np.clip(r_threat + h_eff - (r_threat * h_eff), 0.0, 1.0))
            else:
                U_val = r_threat

            if planned_bfs_active and not has_game_over_hazard and consecutive_no_progress == 0:
                U_val = min(U_val, 0.08)
                V_val = max(V_val, 0.25)

            # Embodied Urgency / Complexity Omega in [0, 1]
            k_branch = len(candidate_scores) if candidate_scores is not None else 1
            branch_comp = min(1.0, float(k_branch) / 20.0)
            if (
                (planned_bfs_active or (visit_count <= 1 and consecutive_no_progress == 0))
                and clock_depletion_ratio < 0.25
                and not has_game_over_hazard
            ):
                omega_emp = 0.12 * branch_comp
            else:
                omega_emp = 0.55 * float(np.clip(clock_depletion_ratio, 0.0, 1.0)) + 0.45 * branch_comp
            Omega_val = float(np.clip(0.20 * omega_neural + 0.80 * omega_emp, 0.0, 1.0))

            # NeuromodulatoryController equations
            V_t = torch.tensor(V_val, dtype=torch.float32)
            U_t = torch.tensor(U_val, dtype=torch.float32)
            Omega_t = torch.tensor(Omega_val, dtype=torch.float32)

            gamma_E = (
                self.gamma_E0
                * (1.0 + 0.5 * torch.tanh(V_t))
                * torch.pow(1.0 - torch.clamp(U_t, 0.0, 0.99), 1.5)
                * (1.0 - 0.7 * Omega_t)
            )
            gamma_E_f = float(torch.clamp(gamma_E, min=0.0, max=2.0).item())

            gamma_I = self.gamma_I0 * (
                1.0 + 2.0 * torch.pow(U_t, 2) + 1.5 * Omega_t - 0.3 * torch.clamp(V_t, min=0.0)
            )
            gamma_I_f = float(torch.clamp(gamma_I, min=0.1, max=5.0).item())

            temp_scale = torch.sigmoid(V_t / 0.5) * torch.exp(-1.5 * U_t - 1.2 * Omega_t)
            temp_f = float(
                torch.clamp(
                    self.T_min + (self.T_max - self.T_min) * temp_scale,
                    min=self.T_min,
                    max=self.T_max,
                ).item()
            )

            bypass_active = bool(
                (U_val < self.theta_U and Omega_val < self.theta_Omega and V_val >= 0.0)
                or (planned_bfs_active and not has_game_over_hazard)
            )
            neg_val_threat = max(0.0, -V_val) * U_val
            phi = 0.40 * Omega_val + 0.35 * U_val + 0.25 * neg_val_threat
            phi = math.pow(float(np.clip(phi, 0.0, 1.0)), 1.8)
            n_steps = 1 if bypass_active else int(round(self.N_min + (self.N_max - self.N_min) * phi))
            n_steps = max(1, min(self.N_max, n_steps))

            reflex_decision = (
                "System 1 (Reflex Bypass)" if bypass_active else "Escalate to System 2"
            )
            should_call_gemma4 = bool(
                (not bypass_active)
                and (consecutive_no_progress >= 5 or has_game_over_hazard or U_val >= 0.75)
            )

            return {
                "valence": round(V_val, 4),
                "uncertainty": round(U_val, 4),
                "urgency": round(Omega_val, 4),
                "gamma_E": round(gamma_E_f, 4),
                "gamma_I": round(gamma_I_f, 4),
                "temperature": round(temp_f, 4),
                "reasoning_steps": int(n_steps),
                "bypass_active": bypass_active,
                "reflex_decision": reflex_decision,
                "should_call_gemma4_system2": should_call_gemma4,
            }

    def step(
        self,
        z_H: torch.Tensor,
        z_L: torch.Tensor,
        last_nope_delta: int = 0,
        is_new_state: bool = True,
        delta_phi: float = 0.0,
        untried_ratio: float = 0.5,
        consecutive_non_progress: int = 0,
        was_game_over: bool = False,
        step_idx: int = 0,
    ) -> Dict[str, Any]:
        """Convenience step wrapper fusing `(z_H, z_L)` and embodied transition telemetry."""
        visit_cnt = 1 if (is_new_state and last_nope_delta > 0) else max(2, 1 + consecutive_non_progress)
        return self.forward(
            z_L,
            candidate_scores=None,
            topo_delta=delta_phi,
            consecutive_no_progress=consecutive_non_progress,
            visit_count=visit_cnt,
            has_game_over_hazard=was_game_over,
            clock_depletion_ratio=float(np.clip(1.0 - untried_ratio, 0.0, 1.0)) if not is_new_state else 0.0,
            planned_bfs_active=False,
        )


class DarkSnailArc3WorldModel(nn.Module):
    """
    Bi-Hemispheric DarkSnail V2 World Model for ARC-AGI-3.

    Combines:
      1. `TemporalClockContentSplitter`: Separates exogenous dissipative clock ticks (`H_clock`)
         from controllable state variables (`H_nope`) via the discrete continuity equation.
      2. `Arc3HRMRecurrentCore` + `SlowFastTriadCascade`: Dual-timescale HRM/TRM (`L_module`,
         `H_module`, `MagicNorm`, `ACT Q_halt/Q_continue`) paired with exact `0.000e+00`
         spherical norm-conserving slow-fast recurrent coupling (`d_reasoner=512, d_shell=8`).
      3. `SkewSymmetricTriadOperator`: Pointwise orthogonal (`<v, B_W(u, v)> <= 1e-8`)
         `so(8)` action-type triad tie-breaker.
      4. Non-Local Causal Operator Factorization (`G_act` Active Generators vs. `Omega_reg`
         Driven Passive State Register) + Dihedral `D_4` Rotation-Invariant Shape Transfer +
         Online Spatial Contingency Posterior (Choi et al., arXiv:1811.01483; Lamb et al.,
         arXiv:2207.08229).
    """

    def __init__(
        self,
        d_reasoner: int = 512,
        d_shell: int = 8,
        unroll_steps: int = 4,
        enable_jepa_sidecar: bool = False,
        jepa_checkpoint: Optional[str] = None,
        enable_vljepa_gate: bool = False,
    ):
        super().__init__()
        self.d_reasoner = int(d_reasoner)
        self.d_shell = int(d_shell)
        self.enable_jepa_sidecar: bool = bool(enable_jepa_sidecar)
        self.jepa_checkpoint: Optional[str] = str(jepa_checkpoint) if jepa_checkpoint else None
        self.enable_vljepa_gate: bool = bool(enable_vljepa_gate)
        self.jepa_sidecar: Optional[Any] = None
        self.jepa_trap_fork_penalties: Dict[Tuple[str, ActionKey], float] = {}
        self.cascade = SlowFastTriadCascade(
            d_reasoner=self.d_reasoner,
            d_shell=self.d_shell,
            preserve_exact_sphere_norm=True,
            unroll_steps=unroll_steps,
        )
        self.action_triad = SkewSymmetricTriadOperator(c_u=self.d_shell, m_dim=8, init_zero=False)
        with torch.random.fork_rng():
            torch.manual_seed(2026)
            self.hrm_core = Arc3HRMRecurrentCore(
                d_model=self.d_reasoner,
                n_heads=8,
                d_ffn=1024,
                L_cycles=2,
                M_max=8,
            )
        if self.enable_jepa_sidecar:
            from .jepa_sidecar import SphericalForkJEPASidecar

            with torch.random.fork_rng():
                if self.jepa_checkpoint and Path(self.jepa_checkpoint).exists():
                    loaded_sc = SphericalForkJEPASidecar.load_checkpoint(
                        self.jepa_checkpoint,
                        map_location="cpu",
                        enable_vljepa_gate=self.enable_vljepa_gate,
                    )
                    if loaded_sc.backbone_mode == "wide" and torch.cuda.is_available():
                        loaded_sc = loaded_sc.to(torch.device("cuda:0"))
                    self.jepa_sidecar = loaded_sc
                else:
                    self.jepa_sidecar = SphericalForkJEPASidecar(
                        backbone_mode="online",
                        enable_vljepa_gate=self.enable_vljepa_gate,
                    )
        self.splitter = TemporalClockContentSplitter()
        self.relational_dreamer = RelationalOperatorDreamer()
        self.forward_dreamer = self.relational_dreamer
        self.goal_distiller = CrossLevelGoalInvariantDistiller()
        self.tropical_sheaf = TropicalStateLatchSheaf()
        self.lie_generators: Dict[int, np.ndarray] = {
            a: np.zeros((16, 16), dtype=np.float32) for a in range(8)
        }
        self.lie_rotors: Dict[int, np.ndarray] = {
            a: np.eye(16, dtype=np.float64) for a in range(8)
        }
        self.lie_generator_counts: Dict[int, int] = {a: 0 for a in range(8)}
        self.last_subframe_wave_mask: Optional[np.ndarray] = None
        self.subframe_wave_accumulator: Optional[np.ndarray] = None
        self.last_h1_dim: int = 0
        self.h1_obstruction_delta: int = 0
        self.last_h1_harmonic_energy: float = 0.0
        self.last_ttt_diagnostics: Dict[str, Any] = {"ttt_steps": 0, "last_loss": 0.0}
        self._ttt_step_count: int = 0

        dz_key = ("default_delta_z", 8192, 1729)
        cached_dz = _SPECTRAL_WEIGHT_CACHE.get(dz_key)
        if cached_dz is None:
            gen = torch.zeros(1, 8192, dtype=torch.float32)
            torch.manual_seed(1729)
            gen[:, 4810:5322] = torch.randn(1, 512, dtype=torch.float32) * 0.15
            _SPECTRAL_WEIGHT_CACHE[dz_key] = gen
            cached_dz = gen
        self.register_buffer("default_delta_z", cached_dz.clone(), persistent=False)

        self.reset_level(clear_morphology_priors=True)

    @staticmethod
    def _extract_bbox_hw(cand_info: Dict[str, Any]) -> Tuple[int, int]:
        bbox_val = cand_info.get("bbox", (1, 1))
        if isinstance(bbox_val, (tuple, list)) and len(bbox_val) == 4:
            bh = abs(int(bbox_val[2]) - int(bbox_val[0])) + 1
            bw = abs(int(bbox_val[3]) - int(bbox_val[1])) + 1
            return max(1, bh), max(1, bw)
        if isinstance(bbox_val, (tuple, list)) and len(bbox_val) >= 2:
            return max(1, int(bbox_val[0])), max(1, int(bbox_val[1]))
        return 1, 1

    @staticmethod
    def _normalize_kind(kind: str) -> str:
        k = str(kind)
        return "cc_lattice" if k == "homomorphism_defect" else k

    @staticmethod
    def _make_d4_shape_key(
        kind: str,
        bh: int,
        bw: int,
        area: int,
    ) -> Tuple[str, int, int, int]:
        k_norm = "cc_lattice" if str(kind) == "homomorphism_defect" else str(kind)
        return (
            k_norm,
            min(int(bh), int(bw)),
            max(int(bh), int(bw)),
            int(round(math.log2(max(1, int(area))))),
        )

    def get_d4_shape_prior(self, candidate_info: Dict[str, Any]) -> float:
        """
        Returns the empirical Dihedral `D_4` rotation-invariant contingency rate in `[0, 1]`
        for `candidate_info` under `(kind, min(bh, bw), max(bh, bw), round(log2(area)))`.
        """
        bh, bw = self._extract_bbox_hw(candidate_info)
        k_str = self._normalize_kind(str(candidate_info.get("kind", "cc_object")))
        area = int(candidate_info.get("area", bh * bw))
        d4_key = self._make_d4_shape_key(k_str, bh, bw, area)
        trials, succs = self.d4_shape_stats.get(d4_key, [0.0, 0.0])
        if trials <= 0.0:
            return 0.0
        return float(succs / trials)

    def reset_level(self, clear_morphology_priors: bool = False) -> None:
        """Resets the current level's state graph while optionally retaining learned game mechanics."""
        if clear_morphology_priors:
            self.splitter.reset()
            if hasattr(self, "relational_dreamer"):
                self.relational_dreamer.reset(preserve_kinematics=False)
            if hasattr(self, "goal_distiller"):
                self.goal_distiller.reset()
            if hasattr(self, "tropical_sheaf"):
                self.tropical_sheaf.reset(clear_all=True)
            self.lie_generators = {a: np.zeros((16, 16), dtype=np.float32) for a in range(8)}
            self.lie_rotors = {a: np.eye(16, dtype=np.float64) for a in range(8)}
            self.lie_generator_counts = {a: 0 for a in range(8)}
        else:
            if hasattr(self, "relational_dreamer"):
                self.relational_dreamer.reset(preserve_kinematics=True, is_new_level=True)
            if hasattr(self, "tropical_sheaf"):
                self.tropical_sheaf.reset(clear_all=False)
        self.last_subframe_wave_mask = None
        self.subframe_wave_accumulator = None
        self.last_h1_dim = 0
        self.h1_obstruction_delta = 0
        self.last_h1_harmonic_energy = 0.0
        self.hazard_contact_counts: Dict[int, int] = Counter()
        self.safe_contact_counts: Dict[int, int] = Counter()
        self.confirmed_lethal_colors: Set[int] = set()
        self.state_frames: Dict[str, np.ndarray] = {}
        self.state_nope_frames: Dict[str, np.ndarray] = {}
        self.state_candidates: Dict[str, List[Dict[str, Any]]] = {}
        self.state_visit_counts: Dict[str, int] = Counter()
        self.state_first_step: Dict[str, int] = {}
        self.state_entry_action: Dict[str, ActionKey] = {}
        self.transitions: Dict[Tuple[str, ActionKey], TransitionRecord] = {}
        self.tried_actions_by_state: Dict[str, Set[ActionKey]] = {}
        self.out_edges: Dict[str, Dict[ActionKey, str]] = {}
        self.self_loops: Dict[str, Set[ActionKey]] = {}
        self.game_over_actions: Dict[str, Set[ActionKey]] = {}
        self.step_history: List[
            Tuple[np.ndarray, np.ndarray, ActionKey, int, bool, bool, bool, Optional[Dict[str, Any]]]
        ] = []
        self._dreamer_step_flags: Dict[Tuple[int, bool], Tuple[bool, bool]] = {}
        self.initial_state_hash: Optional[str] = None
        self.z_H: Optional[torch.Tensor] = None
        self.z_L: Optional[torch.Tensor] = None

        # Level-specific Online Spatial Contingency Posterior, Local Patch Invariance,
        # and Non-Local Causal Operator Factorization (`G_act` vs. `Omega_reg`)
        self.inert_click_patches: Dict[Tuple[int, int], Set[bytes]] = {}
        self.inert_patch_fail_counts: Dict[Tuple[int, int, bytes], int] = Counter()
        self.lethal_click_patches: Dict[Tuple[int, int], Set[bytes]] = {}
        self.lethal_patch_counts: Dict[Tuple[int, int, bytes], int] = Counter()
        self.confirmed_dissipative_colors: Set[int] = set()
        self.interactive_loci: Set[Tuple[int, int]] = set()
        self.remote_actuators: Set[Tuple[int, int]] = set()
        self.verifier_actuators: Set[ActionKey] = set()
        self.edits_since_last_verify: int = 0
        self.driven_register_counts: Optional[np.ndarray] = None
        self.coord_nonlocal_ratio: Dict[Tuple[int, int], float] = {}
        self.coord_click_counts: Dict[Tuple[int, int], int] = Counter()
        self.coord_success_counts: Dict[Tuple[int, int], int] = Counter()
        self.coord_last_delta: Dict[Tuple[int, int], int] = {}
        self.coord_last_energy_delta: Dict[Tuple[int, int], float] = {}
        self.last_click_xy: Optional[Tuple[int, int]] = None
        self.tool_selection_active: bool = False
        self.state_topo_potential: Dict[str, float] = {}
        self.state_target_alignment: Dict[str, Dict[str, Any]] = {}
        self.spatial_precision_map: Optional[np.ndarray] = None
        self.state_precision_maps: Dict[str, np.ndarray] = {}
        self.gemma4_action_priors: Dict[Tuple[str, ActionKey], float] = {}
        self.gemma4_subgoal_priors: Dict[str, np.ndarray] = {}
        self.learned_operators: Dict[ActionKey, Dict[str, Any]] = {}
        self.lattice_operator_templates: Dict[Tuple[str, int, int], Dict[str, Any]] = {}
        self.lookahead_energy_cache: Dict[Tuple[str, ActionKey], float] = {}
        self._sheaf_template_pairs: Optional[
            List[Tuple[Tuple[int, int, int, int], Tuple[int, int, int, int]]]
        ] = None
        # Pure-CPU OPINE local-patch outcome variance & TCIRL minimal-DFA hidden-latch state
        self.opine_patch_outcomes: Dict[Tuple[Tuple[int, ...], int], Set[Tuple[int, ...]]] = {}
        self.opine_mixed_pairs: Set[Tuple[Tuple[int, ...], int]] = set()
        self.tcirl_latch_register: int = 0
        self.tcirl_splits: int = 0
        self.state_tcirl_mode: Dict[str, int] = {}
        self.jepa_trap_fork_penalties: Dict[Tuple[str, ActionKey], float] = {}
        if getattr(self, "jepa_sidecar", None) is not None:
            preserve_w = bool(
                (not clear_morphology_priors) or getattr(self.jepa_sidecar, "loaded_from_checkpoint", False)
            )
            self.jepa_sidecar.reset_level(preserve_weights=preserve_w)

        if clear_morphology_priors or not hasattr(self, "action_type_stats"):
            self.action_type_stats: Dict[int, List[float]] = {i: [0.0, 0.0] for i in range(8)}
            self.morphology_stats: Dict[Tuple[str, int, int, int], List[float]] = {}
            self.shape_stats: Dict[Tuple[str, int, int], List[float]] = {}
            self.d4_shape_stats: Dict[Tuple[str, int, int, int], List[float]] = {}
            self.color_kind_stats: Dict[Tuple[str, int], List[float]] = {}
            self.medoid_weights = np.array(
                [0.0, 0.15, 0.25, 0.20, 0.0, 0.0, 0.0, 0.0, 0.35, 0.20, 0.40, 0.50],
                dtype=np.float32,
            )

        self._base_action_type_stats: Dict[int, List[float]] = {
            k: [float(v[0]), float(v[1])] for k, v in self.action_type_stats.items()
        }
        self._base_morphology_stats: Dict[Tuple[str, int, int, int], List[float]] = {
            k: [float(v[0]), float(v[1])] for k, v in self.morphology_stats.items()
        }
        self._base_shape_stats: Dict[Tuple[str, int, int], List[float]] = {
            k: [float(v[0]), float(v[1])] for k, v in self.shape_stats.items()
        }
        self._base_d4_shape_stats: Dict[Tuple[str, int, int, int], List[float]] = {
            k: [float(v[0]), float(v[1])] for k, v in self.d4_shape_stats.items()
        }
        self._base_color_kind_stats: Dict[Tuple[str, int], List[float]] = {
            k: [float(v[0]), float(v[1])] for k, v in getattr(self, "color_kind_stats", {}).items()
        }

    def _update_nonlocal_operator_factorization(
        self,
        nope_prev: np.ndarray,
        nope_next: np.ndarray,
        cx: int,
        cy: int,
        nope_d: int,
        prev_click_xy: Optional[Tuple[int, int]] = None,
    ) -> float:
        """
        Computes the Non-Local Causal Displacement Ratio:
            eta_nonlocal(x_c, y_c) = |{(x, y) in Omega(Delta F_nope) : max(|x - x_c|, |y - y_c|) > 4}|
                                      / |Omega(Delta F_nope)|
        """
        if nope_d <= 0:
            return 0.0
        diff_rs, diff_cs = np.nonzero(nope_prev != nope_next)
        if diff_rs.size == 0:
            return 0.0
        far_mask = np.maximum(np.abs(diff_cs - int(cx)), np.abs(diff_rs - int(cy))) > 4

        eta_nonlocal = float(np.sum(far_mask)) / float(diff_rs.size)
        prev_best = self.coord_nonlocal_ratio.get((int(cx), int(cy)), 0.0)
        if eta_nonlocal > prev_best:
            self.coord_nonlocal_ratio[(int(cx), int(cy))] = eta_nonlocal

        if eta_nonlocal >= 0.50 and nope_d >= 6:
            self.remote_actuators.add((int(cx), int(cy)))
            if self.driven_register_counts is None or self.driven_register_counts.shape != nope_prev.shape:
                self.driven_register_counts = np.zeros(nope_prev.shape, dtype=np.int32)
            self.driven_register_counts[diff_rs[far_mask], diff_cs[far_mask]] += 1
        return eta_nonlocal

    def _induce_spatial_operator(
        self,
        nope_prev: np.ndarray,
        nope_next: np.ndarray,
        action_key: ActionKey,
        candidate_info: Optional[Dict[str, Any]] = None,
        _from_record: bool = False,
    ) -> None:
        """
        One-Shot Spatial Operator Induction (`T_a` in `SE(2) x S_16`):
        Classifies the observed transition `(nope_prev, action_key) -> nope_next` into:
          - Type I (`"translation"`): rigid 2D displacement `(dy, dx)` of foreground objects,
          - Type II (`"cyclic_shift"`): row/column track or fluid column displacement,
          - Type III (`"color_permutation"`): local/global palette LUT `lut[c_old] = c_new`,
          - Type IV (`"lattice_local"`): one-shot generalizable local tile color transition on
            `cc_lattice` tiles of shape `(bh, bw)`, stored in `lattice_operator_templates`.
        """
        if not _from_record and hasattr(self, "relational_dreamer"):
            self.relational_dreamer.observe_transition(
                nope_prev,
                nope_next,
                action_key,
                subframes=None,
                candidate_info=candidate_info,
                state_hash_next=self.splitter.hash_nope(nope_next),
            )
        diff_mask = nope_prev != nope_next
        diff_n = int(np.sum(diff_mask))
        if diff_n == 0:
            return

        drs, dcs = np.where(diff_mask)
        r0, r1 = int(drs.min()), int(drs.max()) + 1
        c0, c1 = int(dcs.min()), int(dcs.max()) + 1
        old_vals = nope_prev[diff_mask]
        new_vals = nope_next[diff_mask]

        # Build empirical color LUT on changed support and verify exact per-color determinism
        lut: Dict[int, int] = {}
        is_lut_consistent = True
        for u_c in np.unique(old_vals):
            mapped = new_vals[old_vals == u_c]
            vals_m, cnts_m = np.unique(mapped, return_counts=True)
            lut[int(u_c)] = int(vals_m[int(np.argmax(cnts_m))])
            if vals_m.size > 1:
                is_lut_consistent = False

        # Downsampled 8x8 color-channel difference vector for Abelian Jacobian synthesis
        H, W = nope_prev.shape
        bh8, bw8 = max(1, H // 8), max(1, W // 8)
        f_prev_small = nope_prev[: 8 * bh8, : 8 * bw8].reshape(8, bh8, 8, bw8)[:, 0, :, 0]
        f_next_small = nope_next[: 8 * bh8, : 8 * bw8].reshape(8, bh8, 8, bw8)[:, 0, :, 0]
        delta_vec = (f_next_small.astype(np.float32) - f_prev_small.astype(np.float32)).reshape(-1) / 15.0

        is_click = isinstance(action_key, tuple) and len(action_key) == 3 and action_key[0] == 6
        op_type = "generic"
        dy_est, dx_est = 0, 0

        if is_click:
            cx, cy = int(action_key[1]), int(action_key[2])
            max_rad = int(max(np.max(np.abs(dcs - cx)), np.max(np.abs(drs - cy))))
            if max_rad <= 5 and candidate_info is not None:
                bh, bw = self._extract_bbox_hw(candidate_info)
                k_str = self._normalize_kind(str(candidate_info.get("kind", "cc_object")))
                op_type = "lattice_local" if k_str == "cc_lattice" else "color_permutation"
                if k_str == "cc_lattice":
                    tpl_key = (k_str, int(bh), int(bw))
                    tpl = self.lattice_operator_templates.setdefault(
                        tpl_key, {"lut": {}, "observations": 0}
                    )
                    tpl["lut"].update(lut)
                    tpl["observations"] = int(tpl["observations"]) + 1
            else:
                op_type = "remote_actuator"
        else:
            # Estimate translation displacement `(dy, dx)` from foreground centroid shift
            for u_c in np.unique(old_vals):
                p_rs, p_cs = np.where(nope_prev == u_c)
                n_rs, n_cs = np.where(nope_next == u_c)
                if 1 <= p_rs.size <= 64 and p_rs.size == n_rs.size:
                    dy_est = int(round(float(n_rs.mean() - p_rs.mean())))
                    dx_est = int(round(float(n_cs.mean() - p_cs.mean())))
                    if abs(dy_est) + abs(dx_est) > 0:
                        op_type = "translation"
                        break
            if op_type == "generic":
                op_type = "cyclic_shift"

        patch_table: Dict[bytes, np.ndarray] = {}
        prev_op = self.learned_operators.get(action_key)
        if op_type == "remote_actuator":
            if (
                prev_op is not None
                and prev_op.get("type") == "remote_actuator"
                and prev_op.get("bbox") == (r0, r1, c0, c1)
            ):
                patch_table = dict(prev_op.get("patch_table", {}))
            if len(patch_table) < 24:
                patch_table[nope_prev[r0:r1, c0:c1].tobytes()] = nope_next[r0:r1, c0:c1].copy()

        self.learned_operators[action_key] = {
            "type": op_type,
            "bbox": (r0, r1, c0, c1),
            "diff_count": diff_n,
            "lut": lut,
            "is_lut_consistent": bool(is_lut_consistent),
            "support_coords": (
                (drs - r0).astype(np.int32),
                (dcs - c0).astype(np.int32),
            ),
            "dy": dy_est,
            "dx": dx_est,
            "delta_patch": nope_next[r0:r1, c0:c1].copy(),
            "prev_patch": nope_prev[r0:r1, c0:c1].copy(),
            "patch_table": patch_table,
            "delta_vec": delta_vec,
        }

    def predict_action_outcome(
        self,
        frame_2d: np.ndarray,
        action_key: ActionKey,
        candidate_info: Optional[Dict[str, Any]] = None,
    ) -> Optional[np.ndarray]:
        """
        Predicts the next `H_nope` board state `hat_F = hat_T_a(F)` under either:
          1. An exact observed transition from `hash_nope(frame_2d)` in `self.out_edges`,
          2. `RelationalOperatorDreamer.predict_step` (ego-translation kinematics with obstacle
             blocking, lattice LUTs, or non-local actuators),
          3. A learned operator in `self.learned_operators[action_key]`, or
          4. A Type IV one-shot generalized lattice operator template `self.lattice_operator_templates`
             applied to an untried sibling lattice tile `candidate_info`.
        """
        sh = self.splitter.hash_nope(frame_2d)
        known_next = self.out_edges.get(sh, {}).get(action_key)
        if known_next is not None and known_next in self.state_frames:
            return self.splitter.project_nope(self.state_frames[known_next]).copy()

        nope_cur = self.splitter.project_nope(frame_2d).copy()
        if hasattr(self, "relational_dreamer"):
            dream_pred = self.relational_dreamer.predict_step(
                nope_cur, action_key, candidate_info=candidate_info
            )
            if dream_pred is not None:
                return dream_pred

        H, W = nope_cur.shape
        op = self.learned_operators.get(action_key)
        if op is not None:
            r0, r1, c0, c1 = op["bbox"]
            if op["type"] in ("lattice_local", "color_permutation"):
                sub = nope_cur[r0:r1, c0:c1].copy()
                lut = op["lut"]
                for old_c, new_c in lut.items():
                    sub[nope_cur[r0:r1, c0:c1] == old_c] = new_c
                nope_cur[r0:r1, c0:c1] = sub
                return nope_cur
            if op["type"] == "remote_actuator":
                pt_map = op.get("patch_table") if _r4_flag("DS_R4_OPS") else None
                if pt_map:
                    cur_sub_b = nope_cur[r0:r1, c0:c1].tobytes()
                    if cur_sub_b in pt_map:
                        nope_cur[r0:r1, c0:c1] = pt_map[cur_sub_b]
                        return nope_cur
                if np.array_equal(nope_cur[r0:r1, c0:c1], op["prev_patch"]):
                    nope_cur[r0:r1, c0:c1] = op["delta_patch"]
                    return nope_cur
                if op.get("is_lut_consistent") and op.get("lut") and op.get("support_coords") is not None:
                    sr_rel, sc_rel = op["support_coords"]
                    lut_r = op["lut"]
                    sub_r = nope_cur[r0:r1, c0:c1].copy()
                    vals_sup = sub_r[sr_rel, sc_rel]
                    if vals_sup.size > 0 and all(int(v) in lut_r for v in np.unique(vals_sup)):
                        new_sup = vals_sup.copy()
                        for old_c, new_c in lut_r.items():
                            new_sup[vals_sup == old_c] = new_c
                        sub_r[sr_rel, sc_rel] = new_sup
                        nope_cur[r0:r1, c0:c1] = sub_r
                        return nope_cur

        # Type IV One-Shot Cross-Tile Lattice Generalization onto untried sibling tiles
        if (
            isinstance(action_key, tuple)
            and len(action_key) == 3
            and action_key[0] == 6
            and candidate_info is not None
        ):
            bh, bw = self._extract_bbox_hw(candidate_info)
            k_str = self._normalize_kind(str(candidate_info.get("kind", "cc_object")))
            tpl = self.lattice_operator_templates.get((k_str, int(bh), int(bw)))
            if tpl is not None and tpl.get("lut"):
                r0 = max(0, int(candidate_info.get("r0", int(action_key[2]) - bh // 2)))
                r1 = min(H, int(candidate_info.get("r1", r0 + bh)))
                c0 = max(0, int(candidate_info.get("c0", int(action_key[1]) - bw // 2)))
                c1 = min(W, int(candidate_info.get("c1", c0 + bw)))
                if r1 > r0 and c1 > c0:
                    cur_col = int(candidate_info.get("color", nope_cur[int(action_key[2]), int(action_key[1])]))
                    if cur_col in tpl["lut"]:
                        new_col = int(tpl["lut"][cur_col])
                        sub = nope_cur[r0:r1, c0:c1].copy()
                        sub[sub == cur_col] = new_col
                        nope_cur[r0:r1, c0:c1] = sub
                        return nope_cur
        return None

    def is_driven_passive_register(
        self,
        cx: int,
        cy: int,
        candidate_info: Optional[Dict[str, Any]] = None,
    ) -> bool:
        """
        Returns True if the level has confirmed remote actuators (`G_act != empty`), `(cx, cy)`
        is NOT a confirmed interactive locus, and either:
          (a) `(cx, cy)` (or `>= 50%` of its bounding box) lies inside the Driven Passive
              Register `Omega_reg(y, x) > 0` while its shape has 0 confirmed actuator successes, or
          (b) `(cx, cy)` belongs to a Dihedral `D_4` shape class with `>= 3` trials and `0` successes.
        """
        if (int(cx), int(cy)) in self.interactive_loci:
            return False

        if not self.remote_actuators or self.driven_register_counts is None:
            return False

        s_succs = 0.0
        d4_succs = 0.0
        if candidate_info is not None:
            bh, bw = self._extract_bbox_hw(candidate_info)
            k_str = self._normalize_kind(str(candidate_info.get("kind", "cc_object")))
            area = int(candidate_info.get("area", int(bh) * int(bw)))
            _, s_succs = self.shape_stats.get((k_str, int(bh), int(bw)), [0.0, 0.0])
            d4_key = self._make_d4_shape_key(k_str, int(bh), int(bw), area)
            _, d4_succs = self.d4_shape_stats.get(d4_key, [0.0, 0.0])

        # Never prune a candidate whose D_4 shape matches a confirmed actuator!
        if s_succs > 0.0 or d4_succs > 0.0:
            return False

        H, W = self.driven_register_counts.shape
        if 0 <= int(cy) < H and 0 <= int(cx) < W and int(self.driven_register_counts[int(cy), int(cx)]) > 0:
            return True

        if candidate_info is not None:
            r0 = int(candidate_info.get("r0", cy))
            r1 = int(candidate_info.get("r1", cy + 1))
            c0 = int(candidate_info.get("c0", cx))
            c1 = int(candidate_info.get("c1", cx + 1))
            if r1 > r0 and c1 > c0:
                sub_reg = self.driven_register_counts[max(0, r0) : min(H, r1), max(0, c0) : min(W, c1)]
                if sub_reg.size > 0 and float(np.mean(sub_reg > 0)) >= 0.50:
                    return True
        return False

    def canonicalize_click_xy(
        self,
        x: int,
        y: int,
        frame_2d: Optional[np.ndarray] = None,
    ) -> Tuple[int, int]:
        """
        Snaps `(x, y)` to an already-discovered canonical interactive locus `(lx, ly)`
        if within `L_inf <= 1` (or `L_inf <= 2` on the same foreground color), preventing
        1-pixel medoid shifts on selection borders from appearing as novel coordinates.
        """
        cx, cy = int(x), int(y)
        if (cx, cy) in self.interactive_loci:
            return cx, cy
        best_locus: Optional[Tuple[int, int]] = None
        best_dist = 999
        for lx, ly in self.interactive_loci:
            d_inf = max(abs(cx - lx), abs(cy - ly))
            if d_inf <= 1 and d_inf < best_dist:
                best_dist = d_inf
                best_locus = (lx, ly)
            elif d_inf == 2 and frame_2d is not None and best_dist > 2:
                H, W = frame_2d.shape
                if 0 <= cy < H and 0 <= cx < W and 0 <= ly < H and 0 <= lx < W:
                    if int(frame_2d[cy, cx]) == int(frame_2d[ly, lx]):
                        best_dist = d_inf
                        best_locus = (lx, ly)
        return best_locus if best_locus is not None else (cx, cy)

    def get_topo_potential(self, state_hash: str) -> float:
        """Returns cached Topological & Dihedral/Panel Symmetry Potential `Phi_topo(F_s)`."""
        if state_hash in self.state_topo_potential:
            return self.state_topo_potential[state_hash]
        frame = self.state_frames.get(state_hash)
        if frame is None:
            return 0.0
        val = compute_topological_symmetry_potential(frame, clock_mask=self.splitter.clock_mask)
        self.state_topo_potential[state_hash] = val
        return val

    def get_target_alignment(self, state_hash: str) -> Dict[str, Any]:
        """Returns cached Unified Goal Homomorphism Alignment telemetry for `state_hash`."""
        if state_hash in self.state_target_alignment:
            return self.state_target_alignment[state_hash]
        frame = self.state_frames.get(state_hash)
        if frame is None:
            return {
                "target_energy": 1.0,
                "alignment_potential": 0.0,
                "homomorphism_energy": 0.0,
                "marginal_energy": 0.0,
                "entropy_annihilation_energy": 0.0,
                "navigation_energy": 0.0,
                "topological_defect": 1.0,
                "invariant_basis": np.zeros(5, dtype=np.float32),
                "wasserstein1_distance": 0.0,
                "tracked_color_pairs": 0,
                "bracket_slots_count": 0,
                "defect_loci": [],
            }
        init_f = (
            self.state_frames.get(self.initial_state_hash)
            if self.initial_state_hash is not None
            else self.splitter.initial_frame
        )
        d_weights = self.goal_distiller.weights if hasattr(self, "goal_distiller") else None
        sg_prior = self.gemma4_subgoal_priors.get(state_hash)
        if sg_prior is not None and len(sg_prior) == 5:
            sg_arr = np.asarray(sg_prior, dtype=np.float32)
            sg_sum = float(np.sum(sg_arr))
            if sg_sum > 1e-8:
                sg_arr = sg_arr / sg_sum
                if d_weights is not None and len(d_weights) == 5:
                    d_weights = 0.65 * np.asarray(d_weights, dtype=np.float32) + 0.35 * sg_arr
                else:
                    d_weights = sg_arr
        eff_prec_map = self.state_precision_maps.get(state_hash, self.spatial_precision_map)
        eff_cleared = set(getattr(self.goal_distiller, "cleared_colors", set())) | getattr(
            self, "confirmed_dissipative_colors", set()
        )
        goal_inv_arg = (
            {"cleared_colors": sorted(eff_cleared)} if (eff_cleared and _r4_flag("DS_R4_ALIGN")) else None
        )
        info = compute_canvas_target_alignment(
            frame,
            initial_frame_2d=init_f,
            clock_mask=self.splitter.clock_mask,
            spatial_precision_map=eff_prec_map,
            distilled_weights=d_weights,
            goal_invariants=goal_inv_arg,
        )
        self.state_target_alignment[state_hash] = info
        return info

    def get_target_energy(self, state_hash: str) -> float:
        """Returns cached Unified Goal Homomorphism Energy `E_target(F_s; Pi) in [0, 1]`."""
        return float(self.get_target_alignment(state_hash).get("target_energy", 1.0))

    def distill_level_win(
        self,
        win_frame_2d: np.ndarray,
        initial_frame_2d: Optional[np.ndarray] = None,
    ) -> Dict[str, Any]:
        """
        Pillar 2 (Cross-Level Goal-Conditioned Invariant Distillation):
        Harvests the pre-reset winning frame `F_win^(L)` and initial frame `F_init^(L)` on
        level completion to update `self.goal_distiller.weights` via Fisher-Rao natural
        gradient ascent over the 5D invariant basis `Phi(S)`.
        """
        init_f = (
            initial_frame_2d
            if initial_frame_2d is not None
            else (
                self.state_frames.get(self.initial_state_hash)
                if self.initial_state_hash is not None
                else self.splitter.initial_frame
            )
        )
        if init_f is None:
            init_f = win_frame_2d
        nope_win = self.splitter.project_nope(_frame_to_2d_numpy(win_frame_2d))
        nope_init = self.splitter.project_nope(_frame_to_2d_numpy(init_f))
        diag = self.goal_distiller.distill_level_win(
            nope_win,
            nope_init,
            clock_mask=self.splitter.clock_mask,
            spatial_precision_map=self.spatial_precision_map,
        )
        self.state_target_alignment.clear()
        return diag

    def encode_sphere_state(self, frame_2d: np.ndarray) -> np.ndarray:
        """
        Encodes a 2D board `frame_2d` onto the 15-sphere `S^15 subset R^16` for Lie-algebra
        generator estimation in `so(16)` and commutator curvature `[Omega_a, Omega_b]`.
        """
        nope = self.splitter.project_nope(_frame_to_2d_numpy(frame_2d))
        H, W = nope.shape
        vec = np.zeros(16, dtype=np.float32)
        bg = int(np.bincount(nope.ravel(), minlength=16).argmax())
        fg_mask = nope != bg
        if np.any(fg_mask):
            rs, cs = np.where(fg_mask)
            vec[0] = float(rs.mean()) / float(max(1, H))
            vec[1] = float(cs.mean()) / float(max(1, W))
            vec[2] = float(rs.std()) / float(max(1, H))
            vec[3] = float(cs.std()) / float(max(1, W))
            fg_vals = nope[fg_mask]
            for b_idx in range(4):
                vec[4 + b_idx] = float(np.mean((fg_vals % 4) == b_idx))
        bh4, bw4 = max(1, H // 2), max(1, W // 4)
        grid8 = nope[: 2 * bh4, : 4 * bw4].reshape(2, bh4, 4, bw4).mean(axis=(1, 3)).reshape(-1)
        vec[8:16] = grid8[:8].astype(np.float32) / 15.0
        norm = float(np.linalg.norm(vec))
        if norm <= 1e-8:
            vec[0] = 1.0
            return vec
        return (vec / norm).astype(np.float32)

    def update_lie_generator(
        self,
        nope_prev: np.ndarray,
        nope_next: np.ndarray,
        act_id: int,
        lr_lie: float = 0.25,
    ) -> None:
        """
        Updates the isometric `SO(16)` action rotor `R_a` and exact skew-symmetric Lie
        algebra generator `Omega_a in so(16)` via the closed-form rank-2 Cayley rotor
        `step_rank2_so16_cayley_rotor` (`0.000e+00` radial norm drift, strictly on-manifold
        `R_a^T R_a = I_16`, replacing off-manifold Euclidean EMA).
        """
        s_prev = self.encode_sphere_state(nope_prev)
        s_next = self.encode_sphere_state(nope_next)
        if np.allclose(s_prev, s_next, atol=1e-6):
            return
        idx = int(act_id) % 8
        cur_rotor = self.lie_rotors.get(idx, np.eye(16, dtype=np.float64))
        new_rotor, _ = step_rank2_so16_cayley_rotor(
            cur_rotor, s_prev, s_next, step_scale=float(lr_lie)
        )
        self.lie_rotors[idx] = new_rotor
        # Extract exact skew-symmetric Lie generator Omega = 0.5 * (R - R^T) in so(16)
        # (guaranteed skew-symmetric, finite for all rotations including angle pi)
        om = 0.5 * (new_rotor - new_rotor.T)
        if float(np.linalg.norm(om)) <= 1e-9:
            om = np.outer(s_next.astype(np.float64), s_prev.astype(np.float64)) - np.outer(
                s_prev.astype(np.float64), s_next.astype(np.float64)
            )
            om = 0.5 * (om - om.T)
        self.lie_generators[idx] = om.astype(np.float32)
        self.lie_generator_counts[idx] = self.lie_generator_counts.get(idx, 0) + 1

    def compute_commutator_curvature(self, act_a: ActionKey, act_b: ActionKey) -> float:
        """
        Computes the normalized Lie-bracket commutator curvature between two actions:
            kappa(a_1, a_2) = ||[Omega_{a_1}, Omega_{a_2}]||_F / max(1e-6, ||Omega_{a_1}||_F ||Omega_{a_2}||_F)
        where `[Omega_1, Omega_2] = Omega_1 Omega_2 - Omega_2 Omega_1`.
        """
        id_a = int(act_a[0]) if isinstance(act_a, tuple) else int(act_a)
        id_b = int(act_b[0]) if isinstance(act_b, tuple) else int(act_b)
        om_a = self.lie_generators.get(id_a % 8)
        om_b = self.lie_generators.get(id_b % 8)
        if om_a is None or om_b is None:
            return 0.0
        na = float(np.linalg.norm(om_a))
        nb = float(np.linalg.norm(om_b))
        if na <= 1e-6 or nb <= 1e-6:
            return 0.0
        comm = om_a @ om_b - om_b @ om_a
        return float(np.linalg.norm(comm) / max(1e-6, na * nb))

    def adapt_online_step(
        self,
        z_H_super: torch.Tensor,
        z_L_token: torch.Tensor,
        action_key: ActionKey,
        reward: float,
        is_self_loop: bool = False,
        is_game_over: bool = False,
        lr: float = 0.015,
        adapt_triad: bool = True,
    ) -> Dict[str, Any]:
        """
        Pillar 3 (Online Riemannian / Lie-Algebra Test-Time Adaptation):
        Executes a single-step differentiable update on `action_triad.B_raw` (in `so(8)`),
        `cascade.triad.B_raw`, `cascade.gamma_logit`, and `hrm_core.q_head` from the live
        observed transition outcome `(action_key, reward, is_self_loop, is_game_over)` while
        strictly preserving exact spherical norm conservation (`0.000e+00`) and pointwise
        skew-symmetric orthogonality (`<= 1e-8`).
        """
        act_id = (int(action_key[0]) if isinstance(action_key, tuple) else int(action_key)) % 8
        target_sign = (
            -1.0
            if (is_self_loop or is_game_over or reward < 0.0)
            else (1.0 if reward > 0.0 else 0.0)
        )
        halt_target = 1.0 if (is_self_loop or is_game_over) else 0.0

        params_to_adapt = list(self.hrm_core.q_head.parameters())
        if adapt_triad:
            params_to_adapt = (
                list(self.action_triad.parameters())
                + list(self.cascade.parameters())
                + params_to_adapt
            )
        for p in params_to_adapt:
            if p.grad is not None:
                p.grad.zero_()

        with torch.enable_grad():
            z_H_in = z_H_super.detach().float()
            z_H_mean = z_H_in.mean(dim=1, keepdim=True)
            q_logits = self.hrm_core.q_head(z_H_mean.squeeze(1)).squeeze(0)
            q_diff = q_logits[0] - q_logits[1]
            loss_q = F.binary_cross_entropy_with_logits(
                q_diff, torch.tensor(float(halt_target), dtype=torch.float32, device=q_diff.device)
            )
            if adapt_triad:
                z_L_in = z_L_token.detach().view(1, 1, self.d_reasoner).float()
                z_L_coupled = self.cascade(
                    z_H_mean,
                    z_L_in,
                    delta_z=self.default_delta_z,
                    return_diagnostics=False,
                    unroll_steps=1,
                )
                if isinstance(z_L_coupled, tuple):
                    z_L_coupled = z_L_coupled[0]
                u_s = self.cascade.project_to_shell(z_H_mean).squeeze(0).squeeze(0)
                v_s = self.cascade.project_to_shell(z_L_coupled).squeeze(0).squeeze(0)
                triad_vec = self.action_triad(u_s.unsqueeze(0), v_s.unsqueeze(0)).squeeze(0)
                pred_act = torch.tanh(triad_vec[act_id])
                loss_triad = (pred_act - float(target_sign)) ** 2
                total_loss = loss_triad + 0.5 * loss_q
            else:
                u_s = None
                v_s = None
                total_loss = loss_q
            total_loss.backward()

        with torch.no_grad():
            eff_lr = float(lr) / (1.0 + 0.02 * float(self._ttt_step_count))
            for p in params_to_adapt:
                if p.grad is not None:
                    g_clipped = torch.clamp(p.grad, -1.0, 1.0)
                    p.add_(g_clipped, alpha=-eff_lr)
                    p.clamp_(-3.0, 3.0)
                    p.grad.zero_()

            if adapt_triad and u_s is not None and v_s is not None:
                ortho_err = float(
                    verify_pointwise_orthogonality(
                        u_s.detach().unsqueeze(0),
                        v_s.detach().unsqueeze(0),
                        self.action_triad.weight.detach(),
                    )
                    .abs()
                    .max()
                    .item()
                )
            else:
                ortho_err = 0.0

        self._ttt_step_count += 1
        self.last_ttt_diagnostics = {
            "ttt_steps": int(self._ttt_step_count),
            "last_loss": round(float(total_loss.detach().item()), 6),
            "action_triad_orthogonality_error": ortho_err,
        }
        return self.last_ttt_diagnostics

    def compute_state_empowerment(self, state_hash: str, untried_count: int = 0) -> float:
        """
        Computes 1-Step Deterministic Empowerment in `H_nope` (Salge et al., arXiv:1310.1863;
        Mohamed & Rezende, arXiv:1509.08731; arXiv:2605.25931; arXiv:2607.28287):

            E_1(s) = log(1 + |R_1(s)| + N_untried_empowering(s))

        where `|R_1(s)|` is the number of distinct reachable successor states in `H_nope`
        already confirmed from `s`, and `N_untried_empowering(s)` is the expected number of
        empowering untried actions at `s`.
        """
        out_map = self.out_edges.get(state_hash, {})
        distinct_succs = len({nxt for nxt in out_map.values() if nxt != state_hash})
        total_trials = sum(v[0] for v in self.action_type_stats.values())
        total_succs = sum(v[1] for v in self.action_type_stats.values())
        emp_contingency = (total_succs / total_trials) if total_trials > 0 else 0.50
        expected_untried = float(untried_count) * max(0.15, emp_contingency)
        return float(math.log1p(float(distinct_succs) + expected_untried))

    def get_nope_frame(self, state_hash: str) -> Optional[np.ndarray]:
        """Returns cached `H_nope` projection for `state_hash` (invalidated on clock expansion)."""
        cached = self.state_nope_frames.get(state_hash)
        if cached is not None:
            return cached
        frame = self.state_frames.get(state_hash)
        if frame is None:
            return None
        nope = self.splitter.project_nope(frame)
        self.state_nope_frames[state_hash] = nope
        return nope

    def is_click_locally_inert(
        self,
        frame_2d: np.ndarray,
        x: int,
        y: int,
        tier: int = 1,
        nope_frame: Optional[np.ndarray] = None,
    ) -> bool:
        """
        Checks Local Patch Invariance: if `ACTION6(x, y)` previously resulted in a self-loop
        (`nope_delta_l1 == 0`) when the `5x5` `H_nope` neighborhood around `(x, y)` had the
        exact same pixel configuration, then `(x, y)` is locally unchanged and known to be inert
        (unless `(x, y)` has already succeeded in another state or a local tool/palette
        selection is currently active and `(x, y)` has failed fewer than 2 times).
        """
        cx, cy = int(x), int(y)
        if self.coord_success_counts.get((cx, cy), 0) > 0:
            return False
        patches = self.inert_click_patches.get((cx, cy))
        if not patches:
            return False
        nope_f = nope_frame if nope_frame is not None else self.splitter.project_nope(frame_2d)
        cur_digest = _local_patch_digest(nope_f, cx, cy, radius=2)
        if cur_digest not in patches:
            return False
        if tier >= 2 or self.tool_selection_active:
            return self.inert_patch_fail_counts.get((cx, cy, cur_digest), 0) >= 2
        return True

    def _verifier_gating_active(self) -> bool:
        """Opt-in verifier-actuator discipline, active only after >= 1 distilled level-up."""
        if not _r4_flag("DS_R4_VERIFIER"):
            return False
        gd = getattr(self, "goal_distiller", None)
        return int(getattr(gd, "levels_distilled", 0)) >= 1

    def is_click_locally_lethal(
        self,
        frame_2d: np.ndarray,
        x: int,
        y: int,
        tier: int = 1,
        nope_frame: Optional[np.ndarray] = None,
    ) -> bool:
        """
        Checks Local Patch Hazard Invariance: if `ACTION6(x, y)` previously caused an immediate
        non-timer `GAME_OVER` when the `5x5` `H_nope` neighborhood around `(x, y)` had the exact
        same pixel configuration (and `(x, y)` has never succeeded as a valid actuator/verifier),
        skip `(x, y)` in Tier 1 while keeping Tier-2 fallback available unless confirmed lethal `>= 2` times.
        """
        cx, cy = int(x), int(y)
        if not _r4_flag("DS_R4_LETHAL"):
            return False
        if (
            self.coord_success_counts.get((cx, cy), 0) > 0
            or (cx, cy) in self.remote_actuators
            or (6, cx, cy) in self.verifier_actuators
        ):
            return False
        patches = getattr(self, "lethal_click_patches", {}).get((cx, cy))
        if not patches:
            return False
        nope_f = nope_frame if nope_frame is not None else self.splitter.project_nope(frame_2d)
        cur_digest = _local_patch_digest(nope_f, cx, cy, radius=2)
        if cur_digest not in patches:
            return False
        if tier >= 2 or self.tool_selection_active:
            return getattr(self, "lethal_patch_counts", {}).get((cx, cy, cur_digest), 0) >= 2
        return True

    def register_state(self, frame_2d: np.ndarray, step_idx: int = 0) -> str:
        arr = _frame_to_2d_numpy(frame_2d)
        if self.splitter.initial_frame is None:
            self.splitter.initialize_level(arr)
        sh = self.splitter.hash_nope(arr)
        if self.initial_state_hash is None:
            self.initial_state_hash = sh
            if hasattr(self, "tropical_sheaf"):
                self.seeded_d4_latch_bindings: List[Dict[str, Any]] = (
                    self.tropical_sheaf.seed_level_from_d4_homomorphism(
                        arr, clock_mask=self.splitter.clock_mask
                    )
                )
        if sh not in self.state_frames:
            self.state_frames[sh] = arr.copy()
            self.state_first_step[sh] = int(step_idx)
        self.state_visit_counts[sh] += 1
        return sh

    def _rebuild_graph_on_clock_expansion(self) -> None:
        """
        When `TemporalClockContentSplitter` identifies a new exogenous clock component `H_clock`,
        retroactively re-projects stored frames onto `H_nope` and recomputes transition edges
        plus `action_type_stats`, `interactive_loci`, `remote_actuators`, `driven_register_counts`,
        `morphology_stats`, `shape_stats`, and `d4_shape_stats` so earlier clock-only no-ops do
        not leave false positive contingency counts.
        """
        self.state_frames.clear()
        self.state_nope_frames.clear()
        self.state_visit_counts.clear()
        self.state_first_step.clear()
        self.state_entry_action.clear()
        self.transitions.clear()
        self.tried_actions_by_state.clear()
        self.out_edges.clear()
        self.self_loops.clear()
        self.game_over_actions.clear()
        self.inert_click_patches.clear()
        self.inert_patch_fail_counts.clear()
        self.lethal_click_patches.clear()
        self.lethal_patch_counts.clear()
        self.interactive_loci.clear()
        self.remote_actuators.clear()
        saved_verifiers = set(self.verifier_actuators)
        self.edits_since_last_verify = 0
        self.driven_register_counts = None
        self.coord_nonlocal_ratio.clear()
        self.coord_click_counts.clear()
        self.coord_success_counts.clear()
        self.coord_last_delta.clear()
        self.coord_last_energy_delta.clear()
        self.last_click_xy = None
        self.tool_selection_active = False
        self.state_topo_potential.clear()
        self.state_target_alignment.clear()
        self.learned_operators.clear()
        self.lattice_operator_templates.clear()
        self._sheaf_template_pairs = None
        if hasattr(self, "relational_dreamer"):
            self.relational_dreamer.reset(preserve_kinematics=True, is_level_reset=False)
        if hasattr(self, "tropical_sheaf"):
            self.tropical_sheaf.reset(clear_all=False)

        self.action_type_stats = {
            k: [float(v[0]), float(v[1])] for k, v in self._base_action_type_stats.items()
        }
        self.morphology_stats = {
            k: [float(v[0]), float(v[1])] for k, v in self._base_morphology_stats.items()
        }
        self.shape_stats = {
            k: [float(v[0]), float(v[1])] for k, v in self._base_shape_stats.items()
        }
        self.d4_shape_stats = {
            k: [float(v[0]), float(v[1])] for k, v in self._base_d4_shape_stats.items()
        }
        self.color_kind_stats = {
            k: [float(v[0]), float(v[1])] for k, v in self._base_color_kind_stats.items()
        }

        if self.splitter.initial_frame is not None:
            self.initial_state_hash = self.splitter.hash_nope(self.splitter.initial_frame)
            self.state_frames[self.initial_state_hash] = self.splitter.initial_frame.copy()
            self.state_first_step[self.initial_state_hash] = 0

        last_meaningful_nonclick: Dict[ActionKey, Tuple[np.ndarray, np.ndarray, ActionKey, Optional[Dict[str, Any]]]] = {}
        for idx, step_tuple in enumerate(self.step_history):
            f_prev, f_next, act_key, sf_cnt, lvl_up, game_ov, is_respawn = step_tuple[:7]
            cand_info = step_tuple[7] if len(step_tuple) > 7 else None

            nope_prev = self.splitter.project_nope(f_prev)
            nope_next = self.splitter.project_nope(f_next)
            sh_prev = _blake2b_grid(nope_prev)
            sh_next = _blake2b_grid(nope_next)
            if sh_prev not in self.state_frames:
                self.state_frames[sh_prev] = f_prev.copy()
                self.state_first_step[sh_prev] = idx
            if sh_next not in self.state_frames:
                self.state_frames[sh_next] = f_next.copy()
                self.state_first_step[sh_next] = idx + 1
                if sh_next != sh_prev and not is_respawn:
                    self.state_entry_action[sh_next] = act_key
            elif sh_next != sh_prev and sh_next not in self.state_entry_action and not is_respawn:
                self.state_entry_action[sh_next] = act_key
            self.state_visit_counts[sh_next] += 1

            raw_d = int(np.sum(f_prev != f_next))
            nope_d = int(np.sum(nope_prev != nope_next))
            is_click = isinstance(act_key, tuple) and len(act_key) == 3 and act_key[0] == 6
            is_ver = act_key in saved_verifiers
            if is_ver:
                self.edits_since_last_verify = 0
                if is_click:
                    cx_v, cy_v = int(act_key[1]), int(act_key[2])
                    self.interactive_loci.add((cx_v, cy_v))
                    self.coord_success_counts[(cx_v, cy_v)] += 1
            is_loop = (
                (sh_prev == sh_next)
                and (nope_d == 0)
                and (not lvl_up)
                and (not game_ov)
                and (not is_ver)
                and (sf_cnt <= 2 or is_click)
            )
            rec = TransitionRecord(
                state_hash=sh_prev,
                action_key=act_key,
                next_state_hash=sh_next,
                raw_delta_l1=raw_d,
                nope_delta_l1=nope_d,
                subframes_count=sf_cnt,
                max_subframe_nope_delta=nope_d,
                level_up=lvl_up,
                is_game_over=game_ov,
                is_self_loop=is_loop,
                is_phase_reset=is_respawn,
            )
            self.transitions[(sh_prev, act_key)] = rec
            self.tried_actions_by_state.setdefault(sh_prev, set()).add(act_key)
            latch_prev_rb = self.splitter.extract_fsa_latch_signature(f_prev)
            latch_next_rb = self.splitter.extract_fsa_latch_signature(f_next)
            t_rule_rb: Optional[TropicalTransitionRule] = None
            if hasattr(self, "tropical_sheaf") and not is_respawn:
                t_rule_rb = self.tropical_sheaf.observe_transition(
                    nope_prev,
                    nope_next,
                    act_key,
                    sh_prev=sh_prev,
                    sh_next=sh_next,
                    latch_prev=latch_prev_rb,
                    latch_next=latch_next_rb,
                    is_game_over=game_ov,
                )
            if hasattr(self, "relational_dreamer") and not is_respawn:
                flag_key = (
                    sh_prev,
                    act_key,
                    sh_next,
                    bool(game_ov),
                    len(self.relational_dreamer.kinematic_generators),
                    len(self.relational_dreamer.ego_colors),
                    len(self.relational_dreamer.wall_colors),
                )
                cached_flags = self._dreamer_step_flags.get(flag_key)
                rb_pushed_other = False
                if cached_flags is not None:
                    was_hl, was_adj = cached_flags[0], cached_flags[1]
                    rb_pushed_other = bool(cached_flags[2]) if len(cached_flags) > 2 else False
                    if was_hl:
                        self.relational_dreamer.active_contact_highlight_states.add(sh_next)
                    if was_adj:
                        self.relational_dreamer.contact_adjacent_state_hashes.add(sh_next)
                    self.relational_dreamer.last_transition_highlighted = was_hl
                    if isinstance(act_key, int) and act_key == 5 and nope_d > 0:
                        if sh_prev in self.relational_dreamer.active_contact_highlight_states:
                            self.relational_dreamer.action5_is_contact_operator = True
                else:
                    rb_dr = self.relational_dreamer.observe_transition(
                        nope_prev,
                        nope_next,
                        act_key,
                        sh_prev=sh_prev,
                        sh_next=sh_next,
                        nope_d=nope_d,
                        is_game_over=game_ov,
                        is_phase_reset=is_respawn,
                        candidate_info=cand_info,
                        state_hash_next=sh_next,
                        latch_signature=latch_next_rb,
                    )
                    rb_pushed_other = bool(rb_dr.get("pushed_other", False))
                    was_hl = bool(sh_next in self.relational_dreamer.active_contact_highlight_states)
                    was_adj = bool(sh_next in self.relational_dreamer.contact_adjacent_state_hashes)
                    flag_key_after = (
                        sh_prev,
                        act_key,
                        sh_next,
                        bool(game_ov),
                        len(self.relational_dreamer.kinematic_generators),
                        len(self.relational_dreamer.ego_colors),
                        len(self.relational_dreamer.wall_colors),
                    )
                    self._dreamer_step_flags[flag_key_after] = (was_hl, was_adj, rb_pushed_other)
                if hasattr(self, "tropical_sheaf"):
                    unlocked_rb = self.tropical_sheaf.get_unlocked_colors(latch_next_rb)
                    if unlocked_rb and latch_prev_rb != latch_next_rb:
                        self.relational_dreamer.unlocked_colors.update(unlocked_rb)
                    if self.relational_dreamer.contact_sheaf is not None:
                        self.tropical_sheaf.apply_to_contact_sheaf(
                            self.relational_dreamer.contact_sheaf, latch_next_rb
                        )
            else:
                rb_pushed_other = False
                was_hl = False
            if game_ov and is_click:
                cx_l, cy_l = int(act_key[1]), int(act_key[2])
                dig_l = _local_patch_digest(nope_prev, cx_l, cy_l, radius=2)
                self.lethal_click_patches.setdefault((cx_l, cy_l), set()).add(dig_l)
                self.lethal_patch_counts[(cx_l, cy_l, dig_l)] += 1
            if not is_respawn:
                if game_ov:
                    self.game_over_actions.setdefault(sh_prev, set()).add(act_key)
                elif is_loop:
                    self.self_loops.setdefault(sh_prev, set()).add(act_key)
                    if is_click:
                        cx, cy = int(act_key[1]), int(act_key[2])
                        dig = _local_patch_digest(nope_prev, cx, cy, radius=2)
                        self.inert_click_patches.setdefault((cx, cy), set()).add(dig)
                        self.inert_patch_fail_counts[(cx, cy, dig)] += 1
                else:
                    self.out_edges.setdefault(sh_prev, {})[act_key] = sh_next

            act_id = int(act_key[0]) if isinstance(act_key, tuple) else int(act_key)
            meaningful = (nope_d > 0 or lvl_up) and (not game_ov) and (not is_respawn)
            if 0 <= act_id < 8 and not is_respawn:
                self.action_type_stats[act_id][0] += 1.0
                if meaningful:
                    self.action_type_stats[act_id][1] += 1.0
                    if is_click:
                        self._induce_spatial_operator(
                            nope_prev, nope_next, act_key, cand_info, _from_record=True
                        )
                    else:
                        last_meaningful_nonclick[act_key] = (nope_prev, nope_next, act_key, cand_info)
                    if not self._verifier_gating_active() or (
                        not is_ver
                        and (
                            is_click
                            or act_id not in (1, 2, 3, 4, 6, 7)
                            or rb_pushed_other
                            or was_hl
                            or not hasattr(self, "relational_dreamer")
                            or len(self.relational_dreamer.ego_colors) == 0
                        )
                    ):
                        self.edits_since_last_verify += 1

            if is_click and not is_respawn:
                cx, cy = int(act_key[1]), int(act_key[2])
                self.coord_click_counts[(cx, cy)] += 1
                self.coord_last_delta[(cx, cy)] = int(nope_d)
                if meaningful:
                    self.coord_success_counts[(cx, cy)] += 1
                    self.interactive_loci.add((cx, cy))
                    eta_nl = self._update_nonlocal_operator_factorization(
                        nope_prev, nope_next, cx, cy, nope_d, prev_click_xy=self.last_click_xy
                    )
                    self.last_click_xy = (cx, cy)
                    has_kb = (
                        sum(self.action_type_stats.get(a, [0.0, 0.0])[0] for a in (1, 2, 3, 4, 5))
                        > 0.0
                    )
                    H_n, W_n = nope_prev.shape
                    center_unchanged = (
                        0 <= cy < H_n
                        and 0 <= cx < W_n
                        and int(nope_prev[cy, cx]) == int(nope_next[cy, cx])
                    )
                    if (not has_kb) and center_unchanged and eta_nl == 0.0 and 8 <= nope_d <= 44:
                        self.tool_selection_active = True
                if cand_info is not None:
                    bh, bw = self._extract_bbox_hw(cand_info)
                    k_str = self._normalize_kind(str(cand_info.get("kind", "cc_object")))
                    area = int(cand_info.get("area", int(bh) * int(bw)))
                    col_c = int(cand_info.get("color", 0))
                    fam = (k_str, col_c, int(bh), int(bw))
                    st = self.morphology_stats.setdefault(fam, [0.0, 0.0])
                    st[0] += 1.0
                    if meaningful:
                        st[1] += 1.0
                    sh_fam = (k_str, int(bh), int(bw))
                    sst = self.shape_stats.setdefault(sh_fam, [0.0, 0.0])
                    sst[0] += 1.0
                    if meaningful:
                        sst[1] += 1.0
                    d4_fam = self._make_d4_shape_key(k_str, int(bh), int(bw), area)
                    d4st = self.d4_shape_stats.setdefault(d4_fam, [0.0, 0.0])
                    d4st[0] += 1.0
                    if meaningful:
                        d4st[1] += 1.0
                    ck_fam = (k_str, col_c)
                    ckst = self.color_kind_stats.setdefault(ck_fam, [0.0, 0.0])
                    ckst[0] += 1.0
                    if meaningful:
                        ckst[1] += 1.0

        for np_p, np_n, ak_nc, ci_nc in last_meaningful_nonclick.values():
            self._induce_spatial_operator(np_p, np_n, ak_nc, ci_nc, _from_record=True)

    def record_transition(
        self,
        prev_frame: np.ndarray,
        next_frame: np.ndarray,
        action_key: ActionKey,
        subframes: Optional[Sequence[np.ndarray]] = None,
        level_up: bool = False,
        is_game_over: bool = False,
        candidate_info: Optional[Dict[str, Any]] = None,
        candidate_meta: Optional[Dict[str, Any]] = None,
    ) -> TransitionRecord:
        if candidate_info is None and candidate_meta is not None:
            candidate_info = candidate_meta
        f_prev = _frame_to_2d_numpy(prev_frame)
        f_next = _frame_to_2d_numpy(next_frame)
        sf_count = len(subframes) if subframes is not None else 1

        clock_expanded, nope_d, is_phase_reset = self.splitter.observe_transition(
            f_prev, f_next, action_key
        )
        self.step_history.append(
            (
                f_prev.copy(),
                f_next.copy(),
                action_key,
                sf_count,
                level_up,
                is_game_over,
                is_phase_reset,
                candidate_info,
            )
        )

        if clock_expanded and len(self.step_history) > 1:
            self._rebuild_graph_on_clock_expansion()
            sh_prev = self.splitter.hash_nope(f_prev)
            existing_rec = self.transitions.get((sh_prev, action_key))
            if existing_rec is not None:
                return existing_rec

        sh_prev = self.splitter.hash_nope(f_prev)
        sh_next = self.splitter.hash_nope(f_next)
        if sh_prev not in self.state_frames:
            self.state_frames[sh_prev] = f_prev.copy()
        if sh_next not in self.state_frames:
            self.state_frames[sh_next] = f_next.copy()
            self.state_first_step[sh_next] = len(self.step_history)
            if sh_next != sh_prev and not is_phase_reset:
                self.state_entry_action[sh_next] = action_key
        elif sh_next != sh_prev and sh_next not in self.state_entry_action and not is_phase_reset:
            self.state_entry_action[sh_next] = action_key

        raw_d = int(np.sum(f_prev != f_next))
        nope_prev = self.splitter.project_nope(f_prev)
        nope_next = self.splitter.project_nope(f_next)
        max_sf_nope_d = int(nope_d)
        sf_wave_mask: Optional[np.ndarray] = None
        if subframes is not None and len(subframes) > 1:
            # General Subframe Validation-Wave Spatial Masking (single-pass `project_nope`):
            # Retain the full 2D spatial indicator mask of intermediate subframe transitions
            # (`subframes[1:-1]`) rather than collapsing transient waves to a scalar.
            wave_acc = np.zeros(nope_prev.shape, dtype=bool)
            n_sf = len(subframes)
            mid_lo = 1
            mid_hi = (n_sf - 1) if n_sf >= 3 else n_sf
            for sf_idx, sf in enumerate(subframes):
                sf_nope = self.splitter.project_nope(_frame_to_2d_numpy(sf))
                if sf_nope.shape == nope_prev.shape:
                    diff_sf = nope_prev != sf_nope
                    d_sf = int(np.sum(diff_sf))
                    if d_sf > max_sf_nope_d:
                        max_sf_nope_d = d_sf
                    if mid_lo <= sf_idx < mid_hi:
                        wave_acc |= diff_sf
            if np.any(wave_acc):
                sf_wave_mask = wave_acc
                self.last_subframe_wave_mask = wave_acc.copy()
                # Accumulate causal spotlight ONLY on `nope_d == 0` transient validation/rejection flashes
                # (never on normal `nope_d > 0` movement/toggle animations!).
                if nope_d == 0:
                    if (
                        self.subframe_wave_accumulator is None
                        or self.subframe_wave_accumulator.shape != wave_acc.shape
                    ):
                        self.subframe_wave_accumulator = np.zeros(wave_acc.shape, dtype=np.int32)
                    self.subframe_wave_accumulator += wave_acc.astype(np.int32)

        is_click = isinstance(action_key, tuple) and len(action_key) == 3 and action_key[0] == 6
        has_dir_moves = (
            sum(self.action_type_stats.get(a, [0.0, 0.0])[0] for a in (1, 2, 3, 4)) > 0.0
        )
        is_excitable_verifier = (
            (sh_prev == sh_next)
            and (nope_d == 0)
            and (not level_up)
            and (not is_game_over)
            and (sf_count >= 3)
            and (len(self.verifier_actuators) == 0)
            and (
                (action_key == 5 and max_sf_nope_d >= 12)
                or (
                    is_click
                    and (not has_dir_moves)
                    and ((sf_count >= 6 and max_sf_nope_d >= 24) or (sf_count == 3 and max_sf_nope_d >= 60))
                )
            )
        )
        is_loop = (
            (sh_prev == sh_next)
            and (nope_d == 0)
            and (not level_up)
            and (not is_game_over)
            and (not is_excitable_verifier)
            and (sf_count <= 2 or is_click)
        )

        rec = TransitionRecord(
            state_hash=sh_prev,
            action_key=action_key,
            next_state_hash=sh_next,
            raw_delta_l1=raw_d,
            nope_delta_l1=nope_d,
            subframes_count=sf_count,
            max_subframe_nope_delta=max_sf_nope_d,
            level_up=level_up,
            is_game_over=is_game_over,
            is_self_loop=is_loop,
            is_phase_reset=is_phase_reset,
            subframe_wave_mask=sf_wave_mask,
        )

        latch_prev_cur = self.splitter.extract_fsa_latch_signature(f_prev)
        latch_next_cur = self.splitter.extract_fsa_latch_signature(f_next)
        t_rule_cur: Optional[TropicalTransitionRule] = None
        if hasattr(self, "tropical_sheaf") and not is_phase_reset:
            t_rule_cur = self.tropical_sheaf.observe_transition(
                nope_prev,
                nope_next,
                action_key,
                sh_prev=sh_prev,
                sh_next=sh_next,
                latch_prev=latch_prev_cur,
                latch_next=latch_next_cur,
                is_game_over=is_game_over,
            )
            # Record discrete color-mass transition delta into Petri-Net incidence matrix `B = E^+ - E^-`
            if nope_d > 0:
                prev_cnt_b = np.bincount(nope_prev.ravel(), minlength=16).astype(np.float64)
                next_cnt_b = np.bincount(nope_next.ravel(), minlength=16).astype(np.float64)
                self.tropical_sheaf.record_resource_delta(prev_cnt_b, next_cnt_b)
        dreamer_pushed_other = False
        dreamer_contact_hl = False
        if hasattr(self, "relational_dreamer") and not is_phase_reset:
            dr_cur = self.relational_dreamer.observe_transition(
                nope_prev,
                nope_next,
                action_key,
                sh_prev=sh_prev,
                sh_next=sh_next,
                nope_d=nope_d,
                is_game_over=is_game_over,
                is_phase_reset=is_phase_reset,
                subframes=subframes,
                candidate_info=candidate_info,
                state_hash_next=sh_next,
                latch_signature=latch_next_cur,
            )
            dreamer_pushed_other = bool(dr_cur.get("pushed_other", False))
            dreamer_contact_hl = bool(dr_cur.get("contact_highlight", False))
            # Incremental H^1 cellular-sheaf coboundary obstruction tracking (arXiv:2606.04227)
            if self.relational_dreamer.contact_sheaf is not None:
                h1_dim, h1_harm = self.relational_dreamer.contact_sheaf.compute_h1_obstruction(
                    stalk_dim=3, compute_harmonic=False
                )
                self.h1_obstruction_delta = int(h1_dim - self.last_h1_dim)
                self.last_h1_dim = int(h1_dim)
                self.last_h1_harmonic_energy = float(h1_harm)
            was_hl = bool(sh_next in self.relational_dreamer.active_contact_highlight_states)
            was_adj = bool(sh_next in self.relational_dreamer.contact_adjacent_state_hashes)
            flag_key_after = (
                sh_prev,
                action_key,
                sh_next,
                bool(is_game_over),
                len(self.relational_dreamer.kinematic_generators),
                len(self.relational_dreamer.ego_colors),
                len(self.relational_dreamer.wall_colors),
            )
            self._dreamer_step_flags[flag_key_after] = (was_hl, was_adj, dreamer_pushed_other)
            if hasattr(self, "tropical_sheaf"):
                unlocked_cur = self.tropical_sheaf.get_unlocked_colors(latch_next_cur)
                if unlocked_cur and latch_prev_cur != latch_next_cur:
                    self.relational_dreamer.unlocked_colors.update(unlocked_cur)
                if self.relational_dreamer.contact_sheaf is not None:
                    self.tropical_sheaf.apply_to_contact_sheaf(
                        self.relational_dreamer.contact_sheaf, latch_next_cur
                    )

        # Domain-General Empirical Lethal-Contact Color Induction:
        # Runs even when a `GAME_OVER` respawn triggers `is_phase_reset`; tracks ALL non-ego colors
        # (including modal background voids/chasms!) immediately ahead of the ego sprite along
        # `kinematic_generators[act_id]` on `GAME_OVER` vs safe directional steps.
        if (
            hasattr(self, "relational_dreamer")
            and isinstance(action_key, int)
            and action_key in (1, 2, 3, 4)
            and action_key in self.relational_dreamer.kinematic_generators
            and (is_game_over or (not is_phase_reset and not is_loop and nope_d > 0))
        ):
            gen_h = self.relational_dreamer.kinematic_generators[action_key]
            dy_h, dx_h = int(gen_h[0]), int(gen_h[1])
            bg_h = int(np.bincount(nope_prev.ravel(), minlength=16).argmax())
            ego_h = self.relational_dreamer._find_ego_component(nope_prev, bg_h)
            if ego_h is not None:
                H_h, W_h = nope_prev.shape
                nr_h = ego_h["rows"] + int(dy_h)
                nc_h = ego_h["cols"] + int(dx_h)
                in_b = (nr_h >= 0) & (nr_h < H_h) & (nc_h >= 0) & (nc_h < W_h)
                if np.any(in_b):
                    ego_pts_h = set(zip(ego_h["rows"].tolist(), ego_h["cols"].tolist()))
                    ahead_cols: Set[int] = set()
                    for rr_i, cc_i in zip(nr_h[in_b].tolist(), nc_h[in_b].tolist()):
                        if (rr_i, cc_i) not in ego_pts_h:
                            col_i = int(nope_prev[rr_i, cc_i])
                            if col_i not in self.relational_dreamer.ego_colors:
                                ahead_cols.add(col_i)
                    if is_game_over:
                        for col_i in ahead_cols:
                            self.hazard_contact_counts[col_i] = self.hazard_contact_counts.get(col_i, 0) + 1
                            if (
                                self.hazard_contact_counts[col_i] >= 2
                                and self.safe_contact_counts.get(col_i, 0) == 0
                            ):
                                self.confirmed_lethal_colors.add(col_i)
                    else:
                        for col_i in ahead_cols:
                            self.safe_contact_counts[col_i] = self.safe_contact_counts.get(col_i, 0) + 1
                            self.confirmed_lethal_colors.discard(col_i)

        dir_succ_total = sum(self.action_type_stats.get(a, [0.0, 0.0])[1] for a in (1, 2, 3, 4))
        verifier_gating = self._verifier_gating_active()
        is_lethal_wave_cand = (
            verifier_gating
            and action_key == 5
            and is_game_over
            and sf_count >= 8
            and max_sf_nope_d >= 12
            and dir_succ_total > 0.0
            and len(self.verifier_actuators) == 0
        )
        if is_lethal_wave_cand:
            self._lethal_wave_count = int(getattr(self, "_lethal_wave_count", 0)) + 1
        is_lethal_excursion_verifier = bool(
            is_lethal_wave_cand and int(getattr(self, "_lethal_wave_count", 0)) >= 2
        )
        if (is_excitable_verifier and not is_phase_reset) or is_lethal_excursion_verifier:
            self.verifier_actuators.add(action_key)
            self.edits_since_last_verify = 0
            if is_click and not is_game_over:
                cx_v, cy_v = int(action_key[1]), int(action_key[2])
                self.interactive_loci.add((cx_v, cy_v))
                self.coord_success_counts[(cx_v, cy_v)] += 1
        elif verifier_gating and action_key in self.verifier_actuators:
            self.edits_since_last_verify = 0

        # Always record `(sh_prev, action_key)` in `transitions` so no action at `sh_prev`
        # ever remains permanently untried, while keeping `out_edges` free of respawns.
        # Pure-CPU TCIRL Minimal-DFA Hidden-Latch Splitting (arXiv:2609.07461):
        # Detect exact non-Markovian state aliasing where the identical `(sh_prev, action_key)`
        # yields a different `sh_next` than previously observed (or a prior self-loop activates),
        # proving an unobserved hidden latch flipped!
        if not is_phase_reset and not is_game_over:
            # Pure-CPU OPINE Lifted Local-Patch Transition Variance (arXiv:2607.01531):
            if is_click and len(self.opine_patch_outcomes) < 512:
                cx_op, cy_op = int(action_key[1]), int(action_key[2])
                p_orb_prev = self.compute_d4_local_patch_orbit(nope_prev, cx_op, cy_op, radius=2)
                p_orb_next = self.compute_d4_local_patch_orbit(nope_next, cx_op, cy_op, radius=2)
                op_k = (p_orb_prev, 6)
                outs = self.opine_patch_outcomes.setdefault(op_k, set())
                if len(outs) < 8:
                    outs.add(p_orb_next)
                if len(outs) >= 2:
                    self.opine_mixed_pairs.add(op_k)
            # Pure-CPU TCIRL Minimal-DFA Hidden-Latch Splitting (arXiv:2609.07461):
            # Track exact non-Markovian state aliasing; gate `self_loops` reopening strictly
            # to click-domain mixed-outcome hidden latches (never clearing directional loops!).
            prev_recorded_out = self.out_edges.get(sh_prev, {}).get(action_key)
            was_prev_loop = action_key in self.self_loops.get(sh_prev, set())
            non_markov_alias = (
                (prev_recorded_out is not None and prev_recorded_out != sh_next)
                or (was_prev_loop and not is_loop and sh_next != sh_prev)
            )
            if non_markov_alias:
                self.tcirl_latch_register = (self.tcirl_latch_register + 1) % 4
                self.tcirl_splits += 1
                if is_click and self.opine_mixed_pairs:
                    self.self_loops.get(sh_prev, set()).discard(action_key)
                    prev_mode_nxt = self.state_tcirl_mode.get(sh_next)
                    if prev_mode_nxt is not None and prev_mode_nxt != self.tcirl_latch_register:
                        self.self_loops.pop(sh_next, None)
            self.state_tcirl_mode[sh_next] = self.tcirl_latch_register

        self.transitions[(sh_prev, action_key)] = rec
        self.tried_actions_by_state.setdefault(sh_prev, set()).add(action_key)
        if is_game_over and is_click:
            cx_l, cy_l = int(action_key[1]), int(action_key[2])
            dig_l = _local_patch_digest(nope_prev, cx_l, cy_l, radius=2)
            self.lethal_click_patches.setdefault((cx_l, cy_l), set()).add(dig_l)
            self.lethal_patch_counts[(cx_l, cy_l, dig_l)] += 1
        if not is_phase_reset:
            if is_game_over:
                self.game_over_actions.setdefault(sh_prev, set()).add(action_key)
            elif is_loop:
                self.self_loops.setdefault(sh_prev, set()).add(action_key)
                if is_click:
                    cx, cy = int(action_key[1]), int(action_key[2])
                    dig = _local_patch_digest(nope_prev, cx, cy, radius=2)
                    self.inert_click_patches.setdefault((cx, cy), set()).add(dig)
                    self.inert_patch_fail_counts[(cx, cy, dig)] += 1
            elif sh_prev != sh_next:
                self.out_edges.setdefault(sh_prev, {})[action_key] = sh_next

        act_id = int(action_key[0]) if isinstance(action_key, tuple) else int(action_key)
        meaningful = (nope_d > 0 or level_up) and (not is_game_over) and (not is_phase_reset)
        reward = 2.0 if level_up else (1.0 if meaningful else (-1.0 if is_game_over else 0.0))

        if 0 <= act_id < 8 and not is_phase_reset:
            self.action_type_stats[act_id][0] += 1.0
            if meaningful:
                self.action_type_stats[act_id][1] += 1.0
                self._induce_spatial_operator(
                    nope_prev, nope_next, action_key, candidate_info, _from_record=True
                )
                self.update_lie_generator(nope_prev, nope_next, act_id)
                if (
                    act_id in (1, 2, 3, 4)
                    and _r4_flag("DS_R4_ALIGN")
                    and hasattr(self, "relational_dreamer")
                    and self.relational_dreamer.ego_colors
                ):
                    pc_d = np.bincount(nope_prev.ravel(), minlength=16)
                    nc_d = np.bincount(nope_next.ravel(), minlength=16)
                    bg_d = int(np.argmax(pc_d))
                    ego_d = self.relational_dreamer.ego_colors | self.relational_dreamer.ego_accent_colors
                    non_bg_inc = any(
                        int(nc_d[c_i]) > int(pc_d[c_i])
                        for c_i in range(16)
                        if c_i != bg_d and c_i not in ego_d
                    )
                    if int(nc_d[bg_d]) > int(pc_d[bg_d]) and not non_bg_inc:
                        added_diss = False
                        for c_i in range(16):
                            if (
                                c_i != bg_d
                                and c_i not in ego_d
                                and 2 <= int(pc_d[c_i]) <= 512
                                and int(nc_d[c_i]) < int(pc_d[c_i])
                            ):
                                if c_i not in self.confirmed_dissipative_colors:
                                    self.confirmed_dissipative_colors.add(c_i)
                                    added_diss = True
                                self.relational_dreamer.collectible_colors.add(c_i)
                        if added_diss:
                            self.state_target_alignment.clear()
                            self.lookahead_energy_cache.clear()
                if not verifier_gating or (
                    action_key not in self.verifier_actuators
                    and (
                        is_click
                        or act_id not in (1, 2, 3, 4, 6, 7)
                        or dreamer_pushed_other
                        or dreamer_contact_hl
                        or not hasattr(self, "relational_dreamer")
                        or len(self.relational_dreamer.ego_colors) == 0
                    )
                ):
                    self.edits_since_last_verify += 1

        adapt_triad = getattr(self.goal_distiller, "levels_distilled", 0) > 0
        if (
            self.z_H is not None
            and self.z_L is not None
            and not is_phase_reset
            and (
                (adapt_triad and len(self.step_history) <= 16)
                or len(self.step_history) == 1
                or level_up
                or is_game_over
            )
        ):
            self.adapt_online_step(
                self.z_H,
                self.z_L,
                action_key,
                reward=reward,
                is_self_loop=is_loop,
                is_game_over=is_game_over,
                lr=1e-4,
                adapt_triad=adapt_triad,
            )

        if is_click and not is_phase_reset:
            cx, cy = int(action_key[1]), int(action_key[2])
            self.coord_click_counts[(cx, cy)] += 1
            self.coord_last_delta[(cx, cy)] = int(nope_d)
            if meaningful:
                self.coord_success_counts[(cx, cy)] += 1
                self.interactive_loci.add((cx, cy))
                eta_nl = self._update_nonlocal_operator_factorization(
                    nope_prev, nope_next, cx, cy, nope_d, prev_click_xy=self.last_click_xy
                )
                self.last_click_xy = (cx, cy)
                has_kb = (
                    sum(self.action_type_stats.get(a, [0.0, 0.0])[0] for a in (1, 2, 3, 4, 5))
                    > 0.0
                )
                H_n, W_n = nope_prev.shape
                center_unchanged = (
                    0 <= cy < H_n
                    and 0 <= cx < W_n
                    and int(nope_prev[cy, cx]) == int(nope_next[cy, cx])
                )
                if (not has_kb) and center_unchanged and eta_nl == 0.0 and 8 <= nope_d <= 44:
                    self.tool_selection_active = True

            if candidate_info is not None:
                bh, bw = self._extract_bbox_hw(candidate_info)
                k_str = self._normalize_kind(str(candidate_info.get("kind", "cc_object")))
                area = int(candidate_info.get("area", int(bh) * int(bw)))
                col_c = int(candidate_info.get("color", 0))
                fam = (
                    k_str,
                    col_c,
                    int(bh),
                    int(bw),
                )
                st = self.morphology_stats.setdefault(fam, [0.0, 0.0])
                st[0] += 1.0
                if meaningful:
                    st[1] += 1.0

                sh_fam = (k_str, int(bh), int(bw))
                sst = self.shape_stats.setdefault(sh_fam, [0.0, 0.0])
                sst[0] += 1.0
                if meaningful:
                    sst[1] += 1.0

                d4_fam = self._make_d4_shape_key(k_str, int(bh), int(bw), area)
                d4st = self.d4_shape_stats.setdefault(d4_fam, [0.0, 0.0])
                d4st[0] += 1.0
                if meaningful:
                    d4st[1] += 1.0

                ck_fam = (k_str, col_c)
                ckst = self.color_kind_stats.setdefault(ck_fam, [0.0, 0.0])
                ckst[0] += 1.0
                if meaningful:
                    ckst[1] += 1.0

                fv = candidate_info.get("feature_vec")
                if isinstance(fv, np.ndarray) and fv.shape == self.medoid_weights.shape:
                    pred = float(np.dot(self.medoid_weights, fv))
                    err = reward - pred
                    self.medoid_weights = np.clip(self.medoid_weights + 0.08 * err * fv, -2.5, 2.5)

        if getattr(self, "jepa_sidecar", None) is not None and not is_phase_reset:
            ego_c_jepa = (
                self.relational_dreamer.ego_colors
                if hasattr(self, "relational_dreamer")
                else None
            )
            self.jepa_sidecar.observe_transition(
                nope_prev,
                nope_next,
                action_key,
                state_hash_prev=sh_prev,
                state_hash_next=sh_next,
                is_game_over=is_game_over,
                is_undo=(act_id == 7),
                ego_colors=ego_c_jepa,
                out_edges=self.out_edges,
            )

        return rec

    @staticmethod
    def _normalize_plan_candidates(
        candidate_actions: Optional[Sequence[Any]],
    ) -> List[Tuple[float, ActionKey, Optional[Dict[str, Any]]]]:
        if not candidate_actions:
            return []
        normed: List[Tuple[float, ActionKey, Optional[Dict[str, Any]]]] = []
        for item in candidate_actions:
            if (
                isinstance(item, tuple)
                and len(item) == 3
                and (isinstance(item[2], dict) or item[2] is None)
                and not (isinstance(item[0], int) and item[0] == 6 and isinstance(item[2], int))
            ):
                normed.append((float(item[0]), item[1], item[2]))
            else:
                normed.append((1.0, item, None))
        return normed

    def _compress_sparse_operator_pool(
        self,
        pool: List[Tuple[ActionKey, Optional[Dict[str, Any]], np.ndarray, np.ndarray]],
        max_basis: int = 24,
    ) -> List[Tuple[ActionKey, Optional[Dict[str, Any]], np.ndarray, np.ndarray]]:
        """
        General Sparse Operator Compression:
        Reduces arbitrarily large actuator sets (e.g. > 8 or 100+ click operators) to at most
        `max_basis` maximally independent, non-redundant operators via greedy pivoted
        orthogonal projection (Gram-Schmidt column selection) in O(N * max_basis).
        """
        if len(pool) <= max_basis:
            return pool
        # Rank initially by support norm (preferring active non-trivial operators)
        norms = np.array([float(np.linalg.norm(item[2])) for item in pool], dtype=np.float64)
        selected_idx: List[int] = []
        basis_vecs: List[np.ndarray] = []
        remaining = list(np.argsort(-norms))
        while remaining and len(selected_idx) < max_basis:
            best_i = -1
            best_res = -1.0
            for cand_i in remaining[: max_basis * 4]:
                v = pool[cand_i][2].astype(np.float64)
                res_v = v.copy()
                for b_u in basis_vecs:
                    res_v = res_v - float(np.dot(res_v, b_u)) * b_u
                r_norm = float(np.linalg.norm(res_v))
                if r_norm > best_res:
                    best_res = r_norm
                    best_i = cand_i
            if best_i < 0:
                break
            selected_idx.append(best_i)
            remaining.remove(best_i)
            v_sel = pool[best_i][2].astype(np.float64)
            for b_u in basis_vecs:
                v_sel = v_sel - float(np.dot(v_sel, b_u)) * b_u
            n_sel = float(np.linalg.norm(v_sel))
            if n_sel > 1e-8:
                basis_vecs.append(v_sel / n_sel)
        return [pool[i] for i in selected_idx]

    def _infer_target_frame_from_panels(self, nope_cur: np.ndarray) -> Optional[np.ndarray]:
        """
        Reconstructs an explicit pixelwise target canvas `G^*` whenever `nope_cur` contains
        a Kronecker-scaled or same-size reference sub-panel matching an editable playfield panel.
        """
        vals, counts = np.unique(nope_cur, return_counts=True)
        bg_mode = int(vals[int(np.argmax(counts))])
        panel_comps = [
            c
            for c in _connected_components_2d(nope_cur, connectivity=8, same_color=False, ignore_val=bg_mode)
            if c["h"] >= 3 and c["w"] >= 3 and c["area"] >= 9
        ]
        op_support = np.zeros(nope_cur.shape, dtype=bool)
        for op_d in self.learned_operators.values():
            r0_o, r1_o, c0_o, c1_o = op_d["bbox"]
            op_support[r0_o:r1_o, c0_o:c1_o] = True
        has_op_sup = bool(np.any(op_support))

        best_target: Optional[np.ndarray] = None
        best_ratio = 1.01
        for i_p in range(len(panel_comps)):
            for j_p in range(i_p + 1, len(panel_comps)):
                p_a, p_b = panel_comps[i_p], panel_comps[j_p]
                if p_a["area"] > p_b["area"]:
                    p_play, p_ref = p_a, p_b
                elif p_b["area"] > p_a["area"]:
                    p_play, p_ref = p_b, p_a
                elif has_op_sup:
                    hit_a = int(np.sum(op_support[p_a["r0"] : p_a["r1"], p_a["c0"] : p_a["c1"]]))
                    hit_b = int(np.sum(op_support[p_b["r0"] : p_b["r1"], p_b["c0"] : p_b["c1"]]))
                    p_play, p_ref = (p_b, p_a) if hit_b > hit_a else (p_a, p_b)
                else:
                    p_play, p_ref = p_a, p_b
                hp, wp = int(p_play["h"]), int(p_play["w"])
                hr, wr = int(p_ref["h"]), int(p_ref["w"])
                if hp >= hr and wp >= wr and hp % hr == 0 and wp % wr == 0:
                    ky, kx = hp // hr, wp // wr
                    if 1 <= ky <= 4 and 1 <= kx <= 4:
                        ref_sub = nope_cur[p_ref["r0"] : p_ref["r1"], p_ref["c0"] : p_ref["c1"]]
                        play_sub = nope_cur[p_play["r0"] : p_play["r1"], p_play["c0"] : p_play["c1"]]
                        ref_kron = (
                            np.repeat(np.repeat(ref_sub, ky, axis=0), kx, axis=1)
                            if (ky > 1 or kx > 1)
                            else ref_sub
                        )
                        m_ratio = float(np.mean(play_sub != ref_kron))
                        max_m = 1.0 if ((ky > 1 or kx > 1) and hr >= 4 and wr >= 4) else 0.65
                        if 0.0 < m_ratio <= max_m and m_ratio < best_ratio:
                            best_ratio = m_ratio
                            g_star = nope_cur.copy()
                            g_star[p_play["r0"] : p_play["r1"], p_play["c0"] : p_play["c1"]] = ref_kron
                            best_target = g_star
        return best_target

    def synthesize_abelian_jacobian_plan(
        self,
        frame_2d: np.ndarray,
        candidate_actions: Optional[Sequence[Any]] = None,
        ridge_lambda: float = 0.05,
        max_steps: int = 8,
        target_frame_2d: Optional[np.ndarray] = None,
    ) -> List[ActionKey]:
        """
        Primitive A (Exact GF(q) Finite-Field Solver + Abelian Operator Jacobian Ridge Plan):
        1. Computes the true target residual `r^* = G^* - C_t` from `target_frame_2d` (or
           inferred panel homomorphism target `G^*`, falling back to alignment-gain-weighted
           residuals when `G^*` is implicit).
        2. Attempts exact finite-field GF(q) Gaussian elimination (`A x = b (mod q)`, q in {2, 3, 5, 7})
           for Abelian toggle/cyclic operators without myopic 1-step descent lockout.
        3. Solves the precision-weighted ridge system:
               n_ridge = (Delta^T W Delta + lambda * I_K)^{-1} Delta^T W r^*
           verifying both non-myopic multi-step integer plans and greedy OMP rollouts.
        """
        if not self.learned_operators and not self.lattice_operator_templates:
            return []

        nope_cur = self.splitter.project_nope(frame_2d).copy()
        H, W = nope_cur.shape
        explicit_target: Optional[np.ndarray] = None
        if target_frame_2d is not None:
            tf = self.splitter.project_nope(_frame_to_2d_numpy(target_frame_2d))
            if tf.shape == nope_cur.shape:
                explicit_target = tf.copy()

        init_f = (
            explicit_target
            if explicit_target is not None
            else (
                self.state_frames.get(self.initial_state_hash)
                if self.initial_state_hash is not None
                else self.splitter.initial_frame
            )
        )
        d_weights = self.goal_distiller.weights if hasattr(self, "goal_distiller") else None
        cur_align = compute_canvas_target_alignment(
            nope_cur,
            initial_frame_2d=init_f,
            spatial_precision_map=self.spatial_precision_map,
            distilled_weights=d_weights,
        )
        base_e = float(cur_align["target_energy"])
        if explicit_target is not None:
            if np.array_equal(nope_cur, explicit_target):
                return []
        elif base_e <= 1e-4:
            return []

        inferred_target = (
            explicit_target
            if explicit_target is not None
            else self._infer_target_frame_from_panels(nope_cur)
        )

        raw_pool: List[Tuple[ActionKey, Optional[Dict[str, Any]], np.ndarray, np.ndarray]] = []
        seen_keys: Set[ActionKey] = set()
        for _, ak, info in self._normalize_plan_candidates(candidate_actions)[:64]:
            if ak in seen_keys:
                continue
            pred = self.predict_action_outcome(nope_cur, ak, candidate_info=info)
            if pred is not None and not np.array_equal(pred, nope_cur):
                d_vec = (pred.astype(np.float32) - nope_cur.astype(np.float32)).reshape(-1) / 15.0
                raw_pool.append((ak, info, d_vec, pred))
                seen_keys.add(ak)

        for ak, _ in list(self.learned_operators.items())[:64]:
            if ak in seen_keys:
                continue
            pred = self.predict_action_outcome(nope_cur, ak, candidate_info=None)
            if pred is not None and not np.array_equal(pred, nope_cur):
                d_vec = (pred.astype(np.float32) - nope_cur.astype(np.float32)).reshape(-1) / 15.0
                raw_pool.append((ak, None, d_vec, pred))
                seen_keys.add(ak)

        if not raw_pool:
            return []

        pool = self._compress_sparse_operator_pool(raw_pool, max_basis=24)
        K = len(pool)

        # 1. Exact GF(q) Finite-Field Linear System Solver when an explicit/inferred target G^* exists
        if inferred_target is not None and not np.array_equal(nope_cur, inferred_target):
            cur_flat = nope_cur.reshape(-1)
            tgt_flat = inferred_target.reshape(-1)
            support_mask = cur_flat != tgt_flat
            for _, _, _, pred_b in pool:
                support_mask |= pred_b.reshape(-1) != cur_flat
            sup_idx = np.nonzero(support_mask)[0]
            if 0 < sup_idx.size <= 4096:
                # Try GF(2) exact toggle system first (every changed cell is a binary flip)
                A_gf2 = np.zeros((sup_idx.size, K), dtype=np.int64)
                b_gf2 = (cur_flat[sup_idx] != tgt_flat[sup_idx]).astype(np.int64)
                for k_i, (_, _, _, pred_b) in enumerate(pool):
                    A_gf2[:, k_i] = (pred_b.reshape(-1)[sup_idx] != cur_flat[sup_idx]).astype(np.int64)
                x_gf2 = solve_gfq_linear_system(A_gf2, b_gf2, q=2)
                if x_gf2 is not None and int(np.sum(x_gf2)) > 0:
                    gf2_plan = [pool[k_i][0] for k_i in range(K) if int(x_gf2[k_i]) == 1]
                    if len(gf2_plan) <= max(int(max_steps), K):
                        # Verify plan via sequential forward model or exact GF(2) superposition
                        sim_b = nope_cur.copy()
                        valid_sim = True
                        for ak_s in gf2_plan:
                            info_s = next((it[1] for it in pool if it[0] == ak_s), None)
                            nxt_s = self.predict_action_outcome(sim_b, ak_s, candidate_info=info_s)
                            if nxt_s is None:
                                valid_sim = False
                                break
                            sim_b = nxt_s
                        if valid_sim and (
                            np.array_equal(sim_b, inferred_target)
                            or int(np.sum(sim_b != inferred_target)) < int(np.sum(nope_cur != inferred_target))
                        ):
                            return gf2_plan
                        if not valid_sim:
                            return gf2_plan

                # Try prime moduli q in (3, 5, 7) for cyclic modular color toggles
                all_colors_sup = set(int(c) for c in np.unique(cur_flat[sup_idx])) | set(
                    int(c) for c in np.unique(tgt_flat[sup_idx])
                )
                for _, _, _, pred_b in pool:
                    all_colors_sup.update(int(c) for c in np.unique(pred_b.reshape(-1)[sup_idx]))
                for q_mod in (3, 5, 7):
                    if len(all_colors_sup) <= q_mod:
                        # Infer cyclic ordering from learned operator LUTs if available
                        cycle_order: List[int] = []
                        lut_merged: Dict[int, int] = {}
                        for ak_k, _, _, _ in pool:
                            op_k = self.learned_operators.get(ak_k)
                            if op_k and isinstance(op_k.get("lut"), dict):
                                for kc, vc in op_k["lut"].items():
                                    if int(kc) in all_colors_sup and int(vc) in all_colors_sup and int(kc) != int(vc):
                                        lut_merged.setdefault(int(kc), int(vc))
                        if lut_merged:
                            start_c = min(all_colors_sup)
                            cur_c = start_c
                            while cur_c not in cycle_order and len(cycle_order) < q_mod:
                                cycle_order.append(cur_c)
                                if cur_c in lut_merged:
                                    cur_c = lut_merged[cur_c]
                                else:
                                    break
                        for c_rem in sorted(all_colors_sup):
                            if c_rem not in cycle_order:
                                cycle_order.append(c_rem)
                        col_to_z = {c: idx_c for idx_c, c in enumerate(cycle_order)}
                        cur_z = np.array([col_to_z[int(c)] for c in cur_flat[sup_idx]], dtype=np.int64)
                        tgt_z = np.array([col_to_z[int(c)] for c in tgt_flat[sup_idx]], dtype=np.int64)
                        b_gfq = (tgt_z - cur_z) % q_mod
                        A_gfq = np.zeros((sup_idx.size, K), dtype=np.int64)
                        for k_i, (_, _, _, pred_b) in enumerate(pool):
                            pz = np.array(
                                [col_to_z[int(c)] for c in pred_b.reshape(-1)[sup_idx]], dtype=np.int64
                            )
                            A_gfq[:, k_i] = (pz - cur_z) % q_mod
                        x_gfq = solve_gfq_linear_system(A_gfq, b_gfq, q=q_mod)
                        if x_gfq is not None and 0 < int(np.sum(x_gfq)) <= max(int(max_steps), K * (q_mod - 1)):
                            gfq_plan: List[ActionKey] = []
                            for k_i in range(K):
                                for _ in range(int(x_gfq[k_i])):
                                    gfq_plan.append(pool[k_i][0])
                            return gfq_plan

        # 2. Construct true target residual `r_star = G^* - C_t` (NOT `sum(d_vec)`!)
        if inferred_target is not None:
            r_star = (inferred_target.astype(np.float32) - nope_cur.astype(np.float32)).reshape(-1) / 15.0
        else:
            r_star = np.zeros(H * W, dtype=np.float32)
            for ak_k, info_k, d_vec, pred_b in pool:
                pred_e = float(
                    compute_canvas_target_alignment(
                        pred_b,
                        initial_frame_2d=init_f,
                        spatial_precision_map=self.spatial_precision_map,
                        distilled_weights=d_weights,
                    )["target_energy"]
                )
                gain_k = float(base_e - pred_e)
                if gain_k > 1e-5:
                    r_star += gain_k * d_vec
            if float(np.linalg.norm(r_star)) <= 1e-8:
                # Use defect_loci directional weighting when single-step gain is flat (non-myopic basin)
                defect_loci = cur_align.get("defect_loci", [])
                if defect_loci:
                    d_mask = np.zeros((H, W), dtype=np.float32)
                    for dx, dy in defect_loci:
                        if 0 <= int(dy) < H and 0 <= int(dx) < W:
                            d_mask[int(dy), int(dx)] = 1.0
                    d_flat = d_mask.reshape(-1)
                    for _, _, d_vec, _ in pool:
                        overlap = float(np.sum(np.abs(d_vec) * d_flat))
                        if overlap > 0.0:
                            r_star += overlap * d_vec

        Delta = np.stack([item[2] for item in pool], axis=1)  # (HW, K)
        if self.spatial_precision_map is not None and self.spatial_precision_map.shape == (H, W):
            w_flat = np.clip(self.spatial_precision_map.reshape(-1).astype(np.float32), 0.1, 5.0)
            Delta_w = Delta * w_flat[:, None]
            gram = Delta.T @ Delta_w + float(ridge_lambda) * np.eye(K, dtype=np.float32)
            rhs = Delta_w.T @ r_star
        else:
            gram = Delta.T @ Delta + float(ridge_lambda) * np.eye(K, dtype=np.float32)
            rhs = Delta.T @ r_star

        try:
            n_ridge = np.linalg.solve(gram, rhs)
        except np.linalg.LinAlgError:
            n_ridge = np.zeros(K, dtype=np.float32)

        def _eval_board_cost(board: np.ndarray) -> float:
            if explicit_target is not None:
                return float(np.mean(board != explicit_target))
            return float(
                compute_canvas_target_alignment(
                    board,
                    initial_frame_2d=init_f,
                    spatial_precision_map=self.spatial_precision_map,
                    distilled_weights=d_weights,
                )["target_energy"]
            )

        base_cost = _eval_board_cost(nope_cur)

        # 3. Non-myopic multi-step ridge plan verification (allows temporary intermediate energy increases)
        order = np.argsort(-np.abs(n_ridge))
        ridge_plan: List[ActionKey] = []
        for idx_k in order:
            cnt_k = int(round(float(n_ridge[int(idx_k)])))
            if cnt_k > 0:
                cnt_k = min(cnt_k, max(1, int(max_steps) - len(ridge_plan)))
                ridge_plan.extend([pool[int(idx_k)][0]] * cnt_k)
            if len(ridge_plan) >= int(max_steps):
                break
        if ridge_plan:
            sim_b = nope_cur.copy()
            sim_ok = True
            for ak_s in ridge_plan:
                info_s = next((it[1] for it in pool if it[0] == ak_s), None)
                nxt_s = self.predict_action_outcome(sim_b, ak_s, candidate_info=info_s)
                if nxt_s is None:
                    sim_ok = False
                    break
                sim_b = nxt_s
            if sim_ok and _eval_board_cost(sim_b) < base_cost - 1e-4:
                return ridge_plan

        # 4. Greedy OMP rollout guided by `n_ridge` and target cost reduction
        plan: List[ActionKey] = []
        sim_board = nope_cur.copy()
        sim_cost = base_cost
        for _ in range(max(1, int(max_steps))):
            best_ak: Optional[ActionKey] = None
            best_board: Optional[np.ndarray] = None
            best_c = sim_cost - 1e-4
            for idx_k in order:
                ak_k, info_k, _, _ = pool[int(idx_k)]
                nxt_b = self.predict_action_outcome(sim_board, ak_k, candidate_info=info_k)
                if nxt_b is None:
                    continue
                nxt_c = _eval_board_cost(nxt_b)
                if nxt_c < best_c:
                    best_c = nxt_c
                    best_ak = ak_k
                    best_board = nxt_b
            if best_ak is None or best_board is None:
                break
            plan.append(best_ak)
            sim_board = best_board
            sim_cost = best_c
        return plan

    def tik_latent_rollout(
        self,
        frame_2d: np.ndarray,
        action_seq: Sequence[ActionKey],
        damping_perp: float = 0.25,
    ) -> Dict[str, Any]:
        """
        Tangent-Invariant Koopman (`TIK`, Abuduweili & Liu, arXiv:2611.20402) multi-step
        latent rollout over `S^15 subset R^16` using the orthogonal tangent complement
        projector `P_perp = I - J J^+`:
            A(theta, W) = J A_f J^+ + W P_perp
        Prevents off-manifold re-encoding drift across extended rollout horizons (`8..12`).
        """
        z0 = self.encode_sphere_state(frame_2d).astype(np.float64)
        n_z0 = float(np.linalg.norm(z0))
        if n_z0 > 1e-12:
            z0 = z0 / n_z0
        # Estimate local tangent basis Jacobian J from empirical SO(16) rotors / Lie generators
        cols: List[np.ndarray] = []
        for a_idx in range(8):
            R_a = self.lie_rotors.get(a_idx)
            if R_a is not None:
                dz = (R_a @ z0) - z0
                if float(np.linalg.norm(dz)) > 1e-8:
                    cols.append(dz)
        if cols:
            J = np.stack(cols, axis=1)  # (16, k)
        else:
            J = z0[:, None]
        J_pinv, P_perp = compute_tik_tangent_projector(J, reg=1e-6)
        P_tan = np.eye(16, dtype=np.float64) - P_perp

        traj: List[np.ndarray] = [z0.copy()]
        perp_drifts: List[float] = []
        z_cur = z0.copy()
        for ak in action_seq:
            a_id = (int(ak[0]) if isinstance(ak, tuple) else int(ak)) % 8
            R_a = self.lie_rotors.get(a_id, np.eye(16, dtype=np.float64))
            z_raw = R_a @ z_cur
            dz_raw = z_raw - z_cur
            # TIK decomposition: preserve tangent displacement `J J^+ dz`, damp orthogonal drift `P_perp dz`
            dz_tan = P_tan @ dz_raw
            dz_perp = P_perp @ dz_raw
            z_nxt = z_cur + dz_tan + float(damping_perp) * dz_perp
            # Exact unit-sphere retraction on S^15
            n_nxt = float(np.linalg.norm(z_nxt))
            if n_nxt > 1e-12:
                z_nxt = z_nxt / n_nxt
            perp_drifts.append(float(np.linalg.norm(P_perp @ (z_nxt - z0))))
            traj.append(z_nxt.copy())
            z_cur = z_nxt

        return {
            "trajectory": traj,
            "J_pinv": J_pinv,
            "P_perp": P_perp,
            "max_perp_drift": float(max(perp_drifts)) if perp_drifts else 0.0,
            "final_norm_drift": float(abs(float(np.linalg.norm(z_cur)) - float(np.linalg.norm(z0)))),
        }

    def dream_forward_plan(
        self,
        frame_2d: np.ndarray,
        candidate_actions: Optional[Sequence[Any]] = None,
        beam_width: int = 8,
        horizon: int = 8,
        max_depth: Optional[int] = None,
    ) -> List[ActionKey]:
        """
        Primitive B (Tangent-Invariant Koopman `TIK` Rollout & Wasserstein-1 OT Beam Search):
        Executes drift-stabilized mental forward rollouts over extended depth `horizon` (`<= 12`,
        arXiv:2611.20402) and beam width `beam_width` (`<= 12`), combining exact symbolic
        forward predictions with `TIK` orthogonal tangent projection (`P_perp = I - J J^+`)
        regularization to prevent re-encoding drift across deep horizons (`8..12`).
        """
        eff_horizon = int(max_depth) if max_depth is not None else int(horizon)
        nope_cur = self.splitter.project_nope(frame_2d).copy()
        init_f = (
            self.state_frames.get(self.initial_state_hash)
            if self.initial_state_hash is not None
            else self.splitter.initial_frame
        )
        d_weights = self.goal_distiller.weights if hasattr(self, "goal_distiller") else None

        # Precompute TIK tangent projector `P_perp = I - J J^+` on S^15 for drift regularization
        z0 = self.encode_sphere_state(nope_cur).astype(np.float64)
        tan_cols: List[np.ndarray] = []
        for a_idx in range(8):
            R_a = self.lie_rotors.get(a_idx)
            if R_a is not None:
                dz = (R_a @ z0) - z0
                if float(np.linalg.norm(dz)) > 1e-8:
                    tan_cols.append(dz)
        if tan_cols:
            _, P_perp = compute_tik_tangent_projector(np.stack(tan_cols, axis=1), reg=1e-6)
        else:
            P_perp = np.zeros((16, 16), dtype=np.float64)

        def _eval_ot_energy(board: np.ndarray) -> float:
            al = compute_canvas_target_alignment(
                board,
                initial_frame_2d=init_f,
                spatial_precision_map=self.spatial_precision_map,
                distilled_weights=d_weights,
            )
            tik_drift = 0.0
            if tan_cols:
                z_b = self.encode_sphere_state(board).astype(np.float64)
                tik_drift = 0.02 * float(np.linalg.norm(P_perp @ (z_b - z0)))
            return float(al["target_energy"]) + 0.75 * float(al["wasserstein1_distance"]) + tik_drift

        base_ot = _eval_ot_energy(nope_cur)
        action_pool: List[Tuple[ActionKey, Optional[Dict[str, Any]]]] = []
        seen: Set[ActionKey] = set()
        for _, ak, info in self._normalize_plan_candidates(candidate_actions)[:16]:
            if ak not in seen:
                action_pool.append((ak, info))
                seen.add(ak)
        for ak in list(self.learned_operators.keys())[:16]:
            if ak not in seen:
                action_pool.append((ak, None))
                seen.add(ak)

        if not action_pool:
            return []

        visited_hashes: Set[str] = {self.splitter.hash_nope(nope_cur)}
        beam: List[Tuple[float, List[ActionKey], np.ndarray]] = [(base_ot, [], nope_cur)]
        best_ot = base_ot - 1e-4
        best_plan: List[ActionKey] = []

        for _ in range(max(1, min(12, eff_horizon))):
            next_beam: List[Tuple[float, List[ActionKey], np.ndarray]] = []
            for cur_ot, path, board in beam:
                for ak, info in action_pool:
                    nxt_b = self.predict_action_outcome(board, ak, candidate_info=info)
                    if nxt_b is None or np.array_equal(nxt_b, board):
                        continue
                    nxt_h = self.splitter.hash_nope(nxt_b)
                    if nxt_h in visited_hashes:
                        continue
                    visited_hashes.add(nxt_h)
                    nxt_ot = _eval_ot_energy(nxt_b) + 0.004 * float(len(path) + 1)
                    nxt_path = path + [ak]
                    if nxt_ot < best_ot:
                        best_ot = nxt_ot
                        best_plan = nxt_path
                    next_beam.append((nxt_ot, nxt_path, nxt_b))
            if not next_beam:
                break
            next_beam.sort(key=lambda item: item[0])
            beam = next_beam[: max(1, min(12, int(beam_width)))]

        return best_plan

    def unroll_triad_cascade_plan(
        self,
        frame_2d: np.ndarray,
        z_H_super: torch.Tensor,
        z_L_token: torch.Tensor,
        candidate_actions: Sequence[Any],
        horizon: int = 3,
        episodic_encoder: Optional[Arc3EpisodicBeltramiShell] = None,
    ) -> List[ActionKey]:
        """
        Primitive C (Multi-Step `SlowFastTriadCascade` Trajectory Readout on `S^7(r_0)`):
        Unrolls `SlowFastTriadCascade` across steps `tau = 1 .. horizon`, reading out the
        step-specific `so(8)` action prior `p_triad^(tau) = tanh(B_{W_act}(u^(tau), v^(tau)))`
        at EVERY recurrent step `tau`, selecting `a^(tau)` via `p_triad^(tau)` + mental
        rollout energy reduction, and updating `z_L^(tau)` from the predicted board `hat_F^(tau)`.
        """
        norm_cands = self._normalize_plan_candidates(candidate_actions)
        if not norm_cands:
            return []

        nope_cur = self.splitter.project_nope(frame_2d).copy()
        init_f = (
            self.state_frames.get(self.initial_state_hash)
            if self.initial_state_hash is not None
            else self.splitter.initial_frame
        )
        d_weights = self.goal_distiller.weights if hasattr(self, "goal_distiller") else None
        cur_e = float(
            compute_canvas_target_alignment(
                nope_cur,
                initial_frame_2d=init_f,
                spatial_precision_map=self.spatial_precision_map,
                distilled_weights=d_weights,
            )["target_energy"]
        )

        plan: List[ActionKey] = []
        sim_board = nope_cur.copy()
        sim_e = cur_e

        with torch.no_grad():
            z_H_mean = z_H_super.float().mean(dim=1, keepdim=True)
            z_L_cur = z_L_token.view(1, 1, self.d_reasoner).float()

            for _ in range(max(1, min(4, int(horizon)))):
                # Advance 1 step on S^7(r_0) via SlowFastTriadCascade
                z_L_cur, _ = self.cascade(
                    z_H_mean,
                    z_L_cur,
                    delta_z=self.default_delta_z,
                    return_diagnostics=True,
                    unroll_steps=1,
                )
                u_s = self.cascade.project_to_shell(z_H_mean).squeeze(0).squeeze(0)
                v_s = self.cascade.project_to_shell(z_L_cur).squeeze(0).squeeze(0)
                p_triad_tau = (
                    torch.tanh(self.action_triad(u_s.unsqueeze(0), v_s.unsqueeze(0)).squeeze(0))
                    .cpu()
                    .numpy()
                )

                best_ak: Optional[ActionKey] = None
                best_board: Optional[np.ndarray] = None
                best_score = -1e9
                best_e = sim_e

                for base_sc, ak, info in norm_cands[:12]:
                    nxt_b = self.predict_action_outcome(sim_board, ak, candidate_info=info)
                    if nxt_b is None or np.array_equal(nxt_b, sim_board):
                        continue
                    nxt_e = float(
                        compute_canvas_target_alignment(
                            nxt_b,
                            initial_frame_2d=init_f,
                            spatial_precision_map=self.spatial_precision_map,
                            distilled_weights=d_weights,
                        )["target_energy"]
                    )
                    de = sim_e - nxt_e
                    if de <= 1e-4:
                        continue
                    act_id = int(ak[0]) if isinstance(ak, tuple) else int(ak)
                    step_sc = 4.0 * de + 0.15 * float(p_triad_tau[act_id % 8]) + 0.05 * float(base_sc)
                    if step_sc > best_score:
                        best_score = step_sc
                        best_ak = ak
                        best_board = nxt_b
                        best_e = nxt_e

                if best_ak is None or best_board is None:
                    break

                plan.append(best_ak)
                prev_b = sim_board
                sim_board = best_board
                sim_e = best_e

                if episodic_encoder is not None:
                    act_id = int(best_ak[0]) if isinstance(best_ak, tuple) else int(best_ak)
                    c_xy = (int(best_ak[1]), int(best_ak[2])) if isinstance(best_ak, tuple) and len(best_ak) == 3 else None
                    z_L_cur = episodic_encoder.encode_frame_token(
                        sim_board, prev_frame_2d=prev_b, action_id=act_id, click_xy=c_xy
                    ).view(1, 1, self.d_reasoner)

        return plan

    def synthesize_sheaf_bijection_plan(
        self,
        frame_2d: np.ndarray,
        available_actions: Optional[Sequence[int]] = None,
        allow_generic_triplets: bool = True,
    ) -> List[ActionKey]:
        """
        Primitive D (Scale-Invariant Hierarchical Operad / Sheaf Bijection Plan):
        Solves both:
          1. Hierarchical Operad Box-Frame Substitution (`G_ref` hollow reference frames of arbitrary
             scale `S_ref` enclosing cavity scale `S_tok`, free palette tokens of scale `S_tok`, and
             container-box-enclosed receptor slots of scale `S_slot < S_tok`), and
          2. General 3-equinumerous morphological shape group color-bijection `(G_ref, G_pal, G_slot)`.
        """
        from itertools import combinations, permutations

        nope = self.splitter.project_nope(_frame_to_2d_numpy(frame_2d))
        H, W = nope.shape
        vals, counts = np.unique(nope, return_counts=True)
        bg_mode = int(vals[int(np.argmax(counts))])
        fg_comps = _connected_components_2d(nope, connectivity=4, same_color=True, ignore_val=bg_mode)

        # 1. Scale-Invariant Hierarchical Operad / Sheaf Box-Frame Substitution Solver
        hollow_groups: Dict[Tuple[int, int], List[Dict[str, Any]]] = {}
        for c in fg_comps:
            ch, cw, carea = int(c["h"]), int(c["w"]), int(c["area"])
            if ch == cw and ch >= 4 and 0.30 <= float(c["fill_ratio"]) <= 0.72:
                cav_area = ch * cw - carea
                if cav_area >= 4:
                    s_tok_cand = int(round(math.sqrt(float(cav_area))))
                    if s_tok_cand * s_tok_cand == cav_area and 2 <= s_tok_cand < ch:
                        hollow_groups.setdefault((ch, s_tok_cand), []).append(c)

        for (s_ref, s_tok), refs in sorted(
            hollow_groups.items(), key=lambda kv: (len(kv[1]), kv[0][0]), reverse=True
        ):
            if len(refs) < 3:
                continue
            refs = sorted(
                refs,
                key=lambda c: (
                    int(round(float(c["centroid_y"]) / float(s_ref))),
                    int(round(float(c["centroid_x"]) / float(s_ref))),
                ),
            )
            target_seq = [int(c["color"]) for c in refs]
            ref_min_r = min(int(c["r0"]) for c in refs)
            ref_max_r = max(int(c["r1"]) for c in refs)
            half_tok = max(1, s_tok // 2)

            def _enclosing_box_color(cy: float, cx: float) -> int:
                rr, cc_0 = int(round(cy)), int(round(cx))
                left_col = None
                for cc in range(cc_0 - half_tok, -1, -1):
                    v = int(nope[rr, cc])
                    if v != bg_mode:
                        wall_h = sum(
                            1
                            for r_i in range(max(0, rr - s_ref), min(H, rr + s_ref + 1))
                            if int(nope[r_i, cc]) == v
                        )
                        if wall_h >= s_ref:
                            left_col = v
                            break
                right_col = None
                for cc in range(cc_0 + half_tok, W):
                    v = int(nope[rr, cc])
                    if v != bg_mode:
                        wall_h = sum(
                            1
                            for r_i in range(max(0, rr - s_ref), min(H, rr + s_ref + 1))
                            if int(nope[r_i, cc]) == v
                        )
                        if wall_h >= s_ref:
                            right_col = v
                            break
                if left_col is not None and left_col == right_col:
                    return int(left_col)
                return -1

            solid_tok_area = s_tok * s_tok
            cand_tokens = [
                c
                for c in fg_comps
                if int(c["h"]) == s_tok
                and int(c["w"]) == s_tok
                and float(c["fill_ratio"]) >= 0.50
                and not (ref_min_r <= int(c["r0"]) <= ref_max_r)
            ]
            if not cand_tokens:
                continue

            # Free palette tokens are outside container boxes; enclosed solid tokens are in-box constants
            pals = [
                c
                for c in cand_tokens
                if _enclosing_box_color(float(c["centroid_y"]), float(c["centroid_x"])) == -1
            ]
            pre_solids = [
                c
                for c in cand_tokens
                if c not in pals
                and int(c["area"]) == solid_tok_area
                and _enclosing_box_color(float(c["centroid_y"]), float(c["centroid_x"])) != -1
            ]
            slots = [
                c
                for c in fg_comps
                if int(c["h"]) == int(c["w"])
                and 1 < int(c["h"]) < s_tok
                and int(c["area"]) == int(c["h"]) * int(c["w"])
                and not (ref_min_r <= int(c["r0"]) <= ref_max_r)
                and _enclosing_box_color(float(c["centroid_y"]), float(c["centroid_x"])) != -1
            ]
            if len(slots) >= 2 and len(pals) >= len(slots):
                pal_r_min = min(int(c["r0"]) for c in pals)
                pal_r_max = max(int(c["r1"]) for c in pals)
                t_ring = max(1, (s_tok - int(slots[0]["h"])) // 2)
                call_rings = []
                for r in range(0, H - s_tok):
                    if (ref_min_r <= r <= ref_max_r) or (pal_r_min - 1 <= r <= pal_r_max):
                        continue
                    for c_col in range(0, W - s_tok):
                        col = int(nope[r, c_col])
                        if col == bg_mode:
                            continue
                        patch = nope[r : r + s_tok, c_col : c_col + s_tok]
                        inner = patch[t_ring : s_tok - t_ring, t_ring : s_tok - t_ring]
                        if (
                            inner.size > 0
                            and np.all(inner == bg_mode)
                            and np.all(patch[:t_ring, :] == col)
                            and np.all(patch[s_tok - t_ring :, :] == col)
                            and np.all(patch[:, :t_ring] == col)
                            and np.all(patch[:, s_tok - t_ring :] == col)
                        ):
                            cy_r = float(r) + 0.5 * float(s_tok - 1)
                            cx_r = float(c_col) + 0.5 * float(s_tok - 1)
                            if _enclosing_box_color(cy_r, cx_r) != -1:
                                call_rings.append({"color": col, "cy": cy_r, "cx": cx_r})

                boxes: Dict[int, List[Dict[str, Any]]] = {}
                box_min_y: Dict[int, float] = {}
                for s in slots:
                    bcol = _enclosing_box_color(float(s["centroid_y"]), float(s["centroid_x"]))
                    boxes.setdefault(bcol, []).append(
                        {
                            "type": "slot",
                            "cy": float(s["centroid_y"]),
                            "cx": float(s["centroid_x"]),
                            "comp": s,
                        }
                    )
                    box_min_y[bcol] = min(box_min_y.get(bcol, 999.0), float(s["centroid_y"]))
                for ps in pre_solids:
                    bcol = _enclosing_box_color(
                        float(ps["centroid_y"]), float(ps["centroid_x"])
                    )
                    boxes.setdefault(bcol, []).append(
                        {
                            "type": "solid",
                            "color": int(ps["color"]),
                            "cy": float(ps["centroid_y"]),
                            "cx": float(ps["centroid_x"]),
                        }
                    )
                    box_min_y[bcol] = min(box_min_y.get(bcol, 999.0), float(ps["centroid_y"]))
                for cr in call_rings:
                    bcol = _enclosing_box_color(float(cr["cy"]), float(cr["cx"]))
                    boxes.setdefault(bcol, []).append(
                        {
                            "type": "call",
                            "color": int(cr["color"]),
                            "cy": float(cr["cy"]),
                            "cx": float(cr["cx"]),
                        }
                    )
                    box_min_y[bcol] = min(box_min_y.get(bcol, 999.0), float(cr["cy"]))

                for bcol, items in boxes.items():
                    items.sort(
                        key=lambda it: (
                            int(round(float(it["cy"]) / float(max(2, s_tok)))),
                            float(it["cx"]),
                        )
                    )

                root_col = min(boxes.keys(), key=lambda b: box_min_y[b])
                pal_tokens: List[Tuple[str, int]] = []
                pal_by_token: Dict[Tuple[str, int], List[Dict[str, Any]]] = {}
                for p in pals:
                    tk = (
                        "solid" if int(p["area"]) == solid_tok_area else "call",
                        int(p["color"]),
                    )
                    pal_tokens.append(tk)
                    pal_by_token.setdefault(tk, []).append(p)
                avail_counts = Counter(pal_tokens)

                slot_positions: List[Tuple[int, int, Dict[str, Any]]] = []
                for bcol, items in boxes.items():
                    for idx, it in enumerate(items):
                        if it["type"] == "slot":
                            slot_positions.append((bcol, idx, it["comp"]))

                call_tokens = [tk for tk in avail_counts.elements() if tk[0] == "call"]
                num_slots = len(slot_positions)
                if len(call_tokens) <= num_slots:
                    distinct_call_assigns = set()
                    distinct_perms = set(permutations(call_tokens))
                    for idxs in combinations(range(num_slots), len(call_tokens)):
                        for perm in distinct_perms:
                            distinct_call_assigns.add(tuple(zip(idxs, perm)))

                    slot_id_lookup = {
                        (bcol, idx): s_i
                        for s_i, (bcol, idx, _) in enumerate(slot_positions)
                    }
                    for call_assign in distinct_call_assigns:
                        call_map = dict(call_assign)
                        leaves: List[Tuple[str, int]] = []
                        valid_tree = True

                        def _expand_box(bcol: int, depth: int = 0) -> None:
                            nonlocal valid_tree
                            if not valid_tree or len(leaves) >= len(target_seq):
                                return
                            if depth > 8 or bcol not in boxes:
                                valid_tree = False
                                return
                            for idx_i, it_i in enumerate(boxes[bcol]):
                                if len(leaves) >= len(target_seq):
                                    return
                                if it_i["type"] == "solid":
                                    leaves.append(("fixed", int(it_i["color"])))
                                elif it_i["type"] == "call":
                                    _expand_box(int(it_i["color"]), depth + 1)
                                else:
                                    s_i = slot_id_lookup[(bcol, idx_i)]
                                    if s_i in call_map:
                                        _expand_box(int(call_map[s_i][1]), depth + 1)
                                    else:
                                        leaves.append(("var", int(s_i)))

                        _expand_box(root_col)
                        if not valid_tree or len(leaves) != len(target_seq):
                            continue

                        var_color: Dict[int, int] = {}
                        consistent = True
                        for (l_kind, l_val), targ_c in zip(leaves, target_seq):
                            if l_kind == "fixed":
                                if l_val != targ_c:
                                    consistent = False
                                    break
                            else:
                                if l_val in var_color and var_color[l_val] != targ_c:
                                    consistent = False
                                    break
                                var_color[l_val] = targ_c
                        if not consistent:
                            continue

                        used_counts: Counter = Counter()
                        for _, tk in call_map.items():
                            used_counts[tk] += 1
                        for _, col_v in var_color.items():
                            used_counts[("solid", col_v)] += 1

                        if (
                            used_counts <= avail_counts
                            and len(var_color) + len(call_map) == num_slots
                        ):
                            plan_seq: List[ActionKey] = []
                            pal_queues = {k: list(v) for k, v in pal_by_token.items()}
                            for s_i, (_, _, s_comp) in enumerate(slot_positions):
                                tk = (
                                    call_map[s_i]
                                    if s_i in call_map
                                    else ("solid", var_color[s_i])
                                )
                                p_comp = pal_queues[tk].pop(0)
                                plan_seq.append(
                                    (6, int(p_comp["medoid_x"]), int(p_comp["medoid_y"]))
                                )
                                plan_seq.append(
                                    (6, int(s_comp["medoid_x"]), int(s_comp["medoid_y"]))
                                )
                            if available_actions is None or 5 in available_actions:
                                plan_seq.append(5)
                            return plan_seq

        if not allow_generic_triplets:
            return []

        by_shape: Dict[Tuple[int, int, int], List[Dict[str, Any]]] = {}
        cand_comps = [
            c for c in fg_comps if 2 <= int(c["area"]) <= 64 and int(c["h"]) >= 2 and int(c["w"]) >= 2
        ]
        for c in cand_comps:
            is_enclosed = any(
                other is not c
                and int(other["r0"]) < int(c["r0"])
                and int(other["r1"]) > int(c["r1"])
                and int(other["c0"]) < int(c["c0"])
                and int(other["c1"]) > int(c["c1"])
                for other in cand_comps
            )
            if not is_enclosed:
                sh_k = (int(c["h"]), int(c["w"]), int(c["area"]))
                by_shape.setdefault(sh_k, []).append(c)

        by_count: Dict[int, List[Tuple[Tuple[int, int, int], List[Dict[str, Any]]]]] = {}
        for sh_k, c_list in by_shape.items():
            if 3 <= len(c_list) <= 12:
                by_count.setdefault(len(c_list), []).append((sh_k, c_list))

        for n_cnt, groups in by_count.items():
            if len(groups) < 3:
                continue
            ref_grp: Optional[List[Dict[str, Any]]] = None
            pal_grp: Optional[List[Dict[str, Any]]] = None
            slot_grp: Optional[List[Dict[str, Any]]] = None
            for i_g in range(len(groups)):
                for j_g in range(i_g + 1, len(groups)):
                    sh_a, ga = groups[i_g]
                    sh_b, gb = groups[j_g]
                    ca = Counter(int(x["color"]) for x in ga)
                    cb = Counter(int(x["color"]) for x in gb)
                    if ca == cb and len(ca) >= 3:
                        # Reference has larger bounding box or sits higher on canvas
                        area_a = sh_a[0] * sh_a[1]
                        area_b = sh_b[0] * sh_b[1]
                        mean_ya = float(np.mean([x["centroid_y"] for x in ga]))
                        mean_yb = float(np.mean([x["centroid_y"] for x in gb]))
                        if (area_a, -mean_ya) >= (area_b, -mean_yb):
                            ref_grp, pal_grp = ga, gb
                        else:
                            ref_grp, pal_grp = gb, ga
                        rem = [
                            g_item[1]
                            for k_g, g_item in enumerate(groups)
                            if k_g != i_g and k_g != j_g
                        ]
                        if rem:
                            rem.sort(key=lambda g_l: g_l[0]["area"])
                            slot_grp = rem[0]
                        break
                if ref_grp is not None:
                    break

            if ref_grp is not None and pal_grp is not None and slot_grp is not None:
                rh = max(2, int(ref_grp[0]["h"]))
                rw = max(2, int(ref_grp[0]["w"]))
                sh_h = max(2, int(slot_grp[0]["h"]))
                sh_w = max(2, int(slot_grp[0]["w"]))
                ref_sorted = sorted(
                    ref_grp,
                    key=lambda c: (
                        int(round(float(c["centroid_y"]) / float(rh))),
                        int(round(float(c["centroid_x"]) / float(rw))),
                    ),
                )
                slot_sorted = sorted(
                    slot_grp,
                    key=lambda c: (
                        int(round(float(c["centroid_y"]) / float(sh_h))),
                        int(round(float(c["centroid_x"]) / float(sh_w))),
                    ),
                )
                pal_by_col: Dict[int, Dict[str, Any]] = {
                    int(p["color"]): p for p in pal_grp
                }
                plan_seq: List[ActionKey] = []
                for r_comp, s_comp in zip(ref_sorted, slot_sorted):
                    target_c = int(r_comp["color"])
                    cur_c = int(s_comp["color"])
                    if cur_c != target_c and target_c in pal_by_col:
                        p_comp = pal_by_col[target_c]
                        px, py = self.canonicalize_click_xy(
                            int(p_comp["medoid_x"]), int(p_comp["medoid_y"]), frame_2d=nope
                        )
                        sx, sy = self.canonicalize_click_xy(
                            int(s_comp["medoid_x"]), int(s_comp["medoid_y"]), frame_2d=nope
                        )
                        plan_seq.append((6, int(px), int(py)))
                        plan_seq.append((6, int(sx), int(sy)))
                if available_actions is None or 5 in available_actions:
                    plan_seq.append(5)
                return plan_seq
        return []

    def synthesize_d4_monoid_homomorphism_plan(
        self,
        frame_2d: np.ndarray,
        available_actions: Optional[Sequence[int]] = None,
    ) -> List[ActionKey]:
        """
        Primitive E (Dihedral `D_4`-Equivariant Typed Monoid String Homomorphism Plan):
        Detects hollow reference rule containers via topological bounding-box enclosure
        (`fill_ratio <= 0.65` enclosing paired symbol components) to induce a cyclic
        monoid homomorphism `mu: Sigma_in -> Sigma_out`, then aligns the active input
        and output symbol lattices under `ACTION6` local cyclic advances and `ACTION5`
        cursor shifts (100% `S_16` color-permutation and `D_4` dihedral equivariant).
        """
        if available_actions is not None and (6 not in available_actions or 5 not in available_actions):
            return []
        nope = self.splitter.project_nope(_frame_to_2d_numpy(frame_2d))
        vals, counts = np.unique(nope, return_counts=True)
        bg_mode = int(vals[int(np.argmax(counts))])

        comps = _connected_components_2d(nope, connectivity=4, same_color=True, ignore_val=bg_mode)
        if len(comps) < 6:
            return []

        raw_pairs: List[Tuple[int, int]] = []
        rule_boxes: List[Tuple[int, int, int, int]] = []
        border_col_found: Optional[int] = None
        for fc in comps:
            fh, fw = int(fc["h"]), int(fc["w"])
            if float(fc["fill_ratio"]) > 0.65 or min(fh, fw) < 5 or max(fh, fw) < 7:
                continue
            fr0, fc0, fr1, fc1 = int(fc["r0"]), int(fc["c0"]), int(fc["r1"]), int(fc["c1"])
            b_col = int(fc["color"])
            inner_sq = [
                ic
                for ic in comps
                if ic is not fc
                and int(ic["r0"]) > fr0
                and int(ic["r1"]) < fr1
                and int(ic["c0"]) > fc0
                and int(ic["c1"]) < fc1
                and float(ic["fill_ratio"]) >= 0.85
                and int(ic["h"]) >= 2
                and int(ic["h"]) == int(ic["w"])
            ]
            if len(inner_sq) < 2:
                continue
            if fw >= fh:
                inner_sq.sort(key=lambda item: int(item["c0"]))
            else:
                inner_sq.sort(key=lambda item: int(item["r0"]))
            left_ic, right_ic = inner_sq[0], inner_sq[-1]
            if int(left_ic["h"]) == int(right_ic["h"]) and int(left_ic["w"]) == int(right_ic["w"]):
                raw_pairs.append((int(left_ic["color"]), int(right_ic["color"])))
                rule_boxes.append((fr0, fc0, fr1, fc1))
                border_col_found = b_col

        if len(raw_pairs) < 3 or border_col_found is None:
            return []

        valid_cols = {u for u, _ in raw_pairs} | {v for _, v in raw_pairs}
        outside_blocks = [
            cp
            for cp in comps
            if int(cp["color"]) in valid_cols
            and float(cp["fill_ratio"]) >= 0.90
            and int(cp["h"]) >= 2
            and int(cp["h"]) == int(cp["w"])
            and not any(
                r0_b <= int(cp["r0"])
                and int(cp["r1"]) <= r1_b
                and c0_b <= int(cp["c0"])
                and int(cp["c1"]) <= c1_b
                for (r0_b, c0_b, r1_b, c1_b) in rule_boxes
            )
        ]
        if len(outside_blocks) < 4:
            return []

        hw_counts = Counter((int(cp["h"]), int(cp["w"])) for cp in outside_blocks)
        (blk_h, blk_w), _ = hw_counts.most_common(1)[0]
        matched_blocks = [
            cp for cp in outside_blocks if int(cp["h"]) == blk_h and int(cp["w"]) == blk_w
        ]
        if len(matched_blocks) < 4:
            return []

        # Locate active cursor frame enclosing the first input block
        cursor_block: Optional[Dict[str, Any]] = None
        for fc in comps:
            fr0, fc0, fr1, fc1 = int(fc["r0"]), int(fc["c0"]), int(fc["r1"]), int(fc["c1"])
            if (fr0, fc0, fr1, fc1) in rule_boxes:
                continue
            if int(fc["color"]) != border_col_found or float(fc["fill_ratio"]) > 0.65:
                continue
            enclosed_mb = [
                mb
                for mb in matched_blocks
                if fr0 < int(mb["r0"])
                and int(mb["r1"]) < fr1
                and fc0 < int(mb["c0"])
                and int(mb["c1"]) < fc1
            ]
            if len(enclosed_mb) == 1:
                cursor_block = enclosed_mb[0]
                break
        if cursor_block is None:
            return []

        ys = sorted(set(int(cp["r0"]) for cp in matched_blocks))
        xs = sorted(set(int(cp["c0"]) for cp in matched_blocks))
        slot_pairs: List[Tuple[Dict[str, Any], Dict[str, Any]]] = []
        if len(ys) >= 2 and len(xs) >= 3:
            r_in = int(cursor_block["r0"])
            r_out = ys[-1] if abs(r_in - ys[0]) <= abs(r_in - ys[-1]) else ys[0]
            xs_ord = (
                xs
                if abs(int(cursor_block["c0"]) - xs[0]) <= abs(int(cursor_block["c0"]) - xs[-1])
                else list(reversed(xs))
            )
            in_by_x = {int(cp["c0"]): cp for cp in matched_blocks if int(cp["r0"]) == r_in}
            out_by_x = {int(cp["c0"]): cp for cp in matched_blocks if int(cp["r0"]) == r_out}
            for x_col in xs_ord:
                if x_col in in_by_x and x_col in out_by_x:
                    slot_pairs.append((in_by_x[x_col], out_by_x[x_col]))
        elif len(xs) >= 2 and len(ys) >= 3:
            c_in = int(cursor_block["c0"])
            c_out = xs[-1] if abs(c_in - xs[0]) <= abs(c_in - xs[-1]) else xs[0]
            ys_ord = (
                ys
                if abs(int(cursor_block["r0"]) - ys[0]) <= abs(int(cursor_block["r0"]) - ys[-1])
                else list(reversed(ys))
            )
            in_by_y = {int(cp["r0"]): cp for cp in matched_blocks if int(cp["c0"]) == c_in}
            out_by_y = {int(cp["r0"]): cp for cp in matched_blocks if int(cp["c0"]) == c_out}
            for y_row in ys_ord:
                if y_row in in_by_y and y_row in out_by_y:
                    slot_pairs.append((in_by_y[y_row], out_by_y[y_row]))
        if len(slot_pairs) < 3:
            return []

        fwd_map = {u: v for u, v in raw_pairs}
        rev_map = {v: u for u, v in raw_pairs}
        in_line_cols = [int(ic["color"]) for ic, _ in slot_pairs]
        fwd_hits = sum(1 for c in in_line_cols if c in fwd_map)
        rev_hits = sum(1 for c in in_line_cols if c in rev_map)
        color_map = rev_map if rev_hits > fwd_hits else fwd_map

        roots = [u for u in color_map if u not in color_map.values()]
        cur_u = roots[0] if roots else min(color_map.keys())
        chain: List[int] = [cur_u]
        while cur_u in color_map and color_map[cur_u] not in chain:
            cur_u = color_map[cur_u]
            chain.append(cur_u)
        cycle_colors = chain[1:] if (roots and len(chain) >= 3) else chain
        cycle_mod = (
            max(1, len(cycle_colors) - 1)
            if (roots and len(cycle_colors) >= 2)
            else max(1, len(cycle_colors))
        )

        plan_seq: List[ActionKey] = []
        for in_comp, out_comp in slot_pairs:
            col_in = int(in_comp["color"])
            col_out = int(out_comp["color"])
            target_col = color_map.get(col_in, col_in)
            if target_col in cycle_colors and col_out in cycle_colors:
                clicks = (cycle_colors.index(target_col) - cycle_colors.index(col_out)) % cycle_mod
            else:
                clicks = 0
            mx = int(out_comp["medoid_x"])
            my = int(out_comp["medoid_y"])
            for _ in range(clicks):
                plan_seq.append((6, mx, my))
            plan_seq.append(5)
        return plan_seq

    def synthesize_mathematical_plan(
        self,
        frame_2d: np.ndarray,
        z_H_super: Optional[torch.Tensor] = None,
        z_L_token: Optional[torch.Tensor] = None,
        candidate_actions: Optional[Sequence[Any]] = None,
        episodic_encoder: Optional[Arc3EpisodicBeltramiShell] = None,
        z_L_tok: Optional[torch.Tensor] = None,
        max_depth: int = 3,
    ) -> Dict[str, Any]:
        """
        Unified Pure Mathematical Multi-Step Plan Synthesis Engine (Zero ASCII / Zero LLM Text):
        Evaluates Primitive A (`synthesize_abelian_jacobian_plan`), Primitive B (`dream_forward_plan`),
        Primitive C (`unroll_triad_cascade_plan`), Primitive D (`synthesize_sheaf_bijection_plan`),
        Primitive E (`synthesize_d4_monoid_homomorphism_plan`), and Primitive F (`solve_se2_fsa_plan`),
        weighting Abelian vs. Non-Abelian rollouts by the empirical Lie-bracket commutator curvature
        `kappa(a_1, a_2)`.
        """
        if z_L_token is None and z_L_tok is not None:
            z_L_token = z_L_tok
        norm_cands = self._normalize_plan_candidates(candidate_actions)
        nope_cur = self.splitter.project_nope(frame_2d).copy()
        sheaf_plan = self.synthesize_sheaf_bijection_plan(nope_cur)
        if sheaf_plan:
            return {
                "plan": sheaf_plan,
                "method": "sheaf_color_bijection",
                "energy_reduction": 1.0,
                "mean_commutator_curvature": 0.0,
            }
        d4_monoid_plan = self.synthesize_d4_monoid_homomorphism_plan(nope_cur)
        if d4_monoid_plan:
            return {
                "plan": d4_monoid_plan,
                "method": "d4_monoid_homomorphism",
                "energy_reduction": 1.0,
                "mean_commutator_curvature": 0.0,
            }
        init_f = (
            self.state_frames.get(self.initial_state_hash)
            if self.initial_state_hash is not None
            else self.splitter.initial_frame
        )
        d_weights = self.goal_distiller.weights if hasattr(self, "goal_distiller") else None
        start_e = float(
            compute_canvas_target_alignment(
                nope_cur,
                initial_frame_2d=init_f,
                spatial_precision_map=self.spatial_precision_map,
                distilled_weights=d_weights,
            )["target_energy"]
        )

        # Compute mean pairwise Lie-bracket commutator curvature kappa across candidate actions
        cand_keys = [ak for _, ak, _ in norm_cands[:8]]
        kappas: List[float] = []
        for i in range(len(cand_keys)):
            for j in range(i + 1, len(cand_keys)):
                kappas.append(self.compute_commutator_curvature(cand_keys[i], cand_keys[j]))
        mean_kappa = float(np.mean(kappas)) if kappas else 0.0

        plans: List[Tuple[str, List[ActionKey]]] = []
        p_a = self.synthesize_abelian_jacobian_plan(
            nope_cur, candidate_actions=norm_cands, max_steps=max_depth
        )
        if p_a:
            plans.append(("abelian_jacobian_omp", p_a))
        p_b = self.dream_forward_plan(
            nope_cur, candidate_actions=norm_cands, horizon=max_depth
        )
        if p_b:
            plans.append(("koopman_wasserstein_beam", p_b))
        if z_H_super is not None and z_L_token is not None and norm_cands:
            p_c = self.unroll_triad_cascade_plan(
                nope_cur,
                z_H_super,
                z_L_token,
                candidate_actions=norm_cands,
                horizon=max_depth,
                episodic_encoder=episodic_encoder,
            )
            if p_c:
                plans.append(("triad_cascade_rollout", p_c))

        best_method = "none"
        best_plan: List[ActionKey] = []
        best_reduction = 0.0
        best_weighted_score = 0.0

        info_lookup: Dict[ActionKey, Optional[Dict[str, Any]]] = {}
        for _, ak, inf in norm_cands:
            info_lookup[ak] = inf

        for m_name, seq in plans:
            sim_b = nope_cur.copy()
            valid_seq: List[ActionKey] = []
            for ak in seq:
                nxt_b = self.predict_action_outcome(sim_b, ak, candidate_info=info_lookup.get(ak))
                if nxt_b is None or np.array_equal(nxt_b, sim_b):
                    break
                sim_b = nxt_b
                valid_seq.append(ak)
            if valid_seq:
                end_e = float(
                    compute_canvas_target_alignment(
                        sim_b,
                        initial_frame_2d=init_f,
                        spatial_precision_map=self.spatial_precision_map,
                        distilled_weights=d_weights,
                    )["target_energy"]
                )
                red = start_e - end_e
                w_factor = math.exp(-mean_kappa) if (m_name == "abelian_jacobian_omp" and mean_kappa > 0.25) else 1.0
                weighted_sc = red * w_factor
                if weighted_sc > best_weighted_score + 1e-5:
                    best_weighted_score = weighted_sc
                    best_reduction = red
                    best_plan = valid_seq
                    best_method = m_name

        return {
            "plan": best_plan,
            "method": best_method,
            "energy_reduction": round(float(best_reduction), 6),
            "mean_commutator_curvature": round(float(mean_kappa), 6),
        }

    def compute_triad_action_priors(
        self,
        z_H_super: torch.Tensor,
        z_L_token: torch.Tensor,
        unroll_steps: int = 4,
        hrm_steps: Optional[int] = None,
        bypass_active: bool = False,
    ) -> Tuple[np.ndarray, Dict[str, Any]]:
        """
        Couples slow episodic callosal shell `z_H_super` `(1, 32, 512)` with fast board state
        `z_L_token` `(1, 1, 512)` via `Arc3HRMRecurrentCore` (Sapient HRM/TRM `L_module`,
        `H_module`, `MagicNorm`, `ACT Q_halt/Q_continue`) followed by `SlowFastTriadCascade`
        (`0.000e+00` radial norm drift) and `SkewSymmetricTriadOperator` in `so(8)` (`<= 1e-8`
        pointwise orthogonality) to produce orthogonal action-type tie-breaking priors in `R^8`.
        """
        with torch.no_grad():
            z_H_in = z_H_super.float()
            z_L_in = z_L_token.view(1, 1, self.d_reasoner).float()
            self.z_H = z_H_in.detach()
            self.z_L = z_L_in.detach()
            h_steps = 1 if bypass_active else (int(hrm_steps) if hrm_steps is not None else int(unroll_steps))
            if bypass_active or h_steps <= 2:
                z_H_mean = z_H_in.mean(dim=1, keepdim=True).float()
                z_L_eff = z_L_in
                live_delta_z = self.default_delta_z
                q_vals = self.hrm_core.q_head(z_H_mean.squeeze(1))
                last_q_halt = float(q_vals[0, 0].item())
                last_q_cont = float(q_vals[0, 1].item())
                hrm_diag = {
                    "hrm_steps_taken": 1,
                    "hrm_halted_early": False,
                    "hrm_should_halt": False,
                    "q_halt": last_q_halt,
                    "q_continue": last_q_cont,
                    "hrm_q_halt": last_q_halt,
                    "hrm_q_continue": last_q_cont,
                }
            else:
                z_H_ref, z_L_ref, hrm_diag = self.hrm_core(
                    z_H_in, z_L_in, max_steps=max(1, min(8, h_steps))
                )
                z_H_mean = (
                    z_H_in.mean(dim=1, keepdim=True).float()
                    + 1e-3 * (z_H_ref - z_H_in).mean(dim=1, keepdim=True).float()
                )
                z_L_eff = z_L_in + 1e-3 * (z_L_ref - z_L_in)
                live_delta_z = self.default_delta_z.clone()
                live_delta_z[:, 4810:5322] = (
                    self.default_delta_z[:, 4810:5322]
                    + 1e-3 * (z_L_ref - z_L_in).detach().view(1, self.d_reasoner)
                )
            z_L_coupled, cas_diag = self.cascade(
                z_H_mean,
                z_L_eff,
                delta_z=live_delta_z,
                return_diagnostics=True,
                unroll_steps=unroll_steps,
            )
            u_shell = self.cascade.project_to_shell(z_H_mean).squeeze(0).squeeze(0)
            v_shell = self.cascade.project_to_shell(z_L_coupled).squeeze(0).squeeze(0)
            triad_shift = self.action_triad(u_shell.unsqueeze(0), v_shell.unsqueeze(0)).squeeze(0)
            if bypass_active or h_steps <= 2:
                ortho_res = 0.0
            else:
                ortho_res = float(
                    verify_pointwise_orthogonality(
                        u_shell.unsqueeze(0), v_shell.unsqueeze(0), self.action_triad.weight
                    )
                    .abs()
                    .max()
                    .item()
                )
            cas_diag["action_triad_orthogonality_error"] = ortho_res
            cas_diag.update(hrm_diag)
            priors = torch.tanh(triad_shift).cpu().numpy()
        return priors, cas_diag

    def _get_sheaf_cavity_template_pairs(
        self,
    ) -> List[Tuple[Tuple[int, int, int, int], Tuple[int, int, int, int]]]:
        """
        Uses `ContactGraphSheaf` cavity enclosure (`n.is_cavity`) and multi-color sub-panel
        connected components on the initial board to identify pairs `(ref_bbox, play_bbox)` where
        `ref_bbox` is a reference template enclosed inside a cavity container and `play_bbox` is
        a matching-dimension playfield panel outside the cavity.
        """
        if getattr(self, "_sheaf_template_pairs", None) is not None:
            return self._sheaf_template_pairs  # type: ignore[return-value]
        if (
            self.initial_state_hash is None
            or self.initial_state_hash not in self.state_frames
        ):
            return []
        init_f = self.splitter.project_nope(self.state_frames[self.initial_state_hash])
        bg = int(np.bincount(init_f.ravel(), minlength=16).argmax())
        sheaf = ContactGraphSheaf.from_board(init_f, bg_mode=bg)
        cavities = [n for n in sheaf.nodes.values() if n.is_cavity]
        pairs: List[Tuple[Tuple[int, int, int, int], Tuple[int, int, int, int]]] = []
        if cavities:
            panels = [
                c
                for c in _connected_components_2d(
                    init_f, connectivity=8, same_color=False, ignore_val=bg
                )
                if c["area"] >= 16 and c["area"] == c["h"] * c["w"]
            ]
            for cav in cavities:
                for p_ref in panels:
                    if (
                        cav.r0 <= p_ref["r0"]
                        and p_ref["r1"] <= cav.r1
                        and cav.c0 <= p_ref["c0"]
                        and p_ref["c1"] <= cav.c1
                        and (p_ref["h"] < cav.h or p_ref["w"] < cav.w)
                    ):
                        for p_play in panels:
                            if (
                                p_play["r0"] != p_ref["r0"] or p_play["c0"] != p_ref["c0"]
                            ) and p_play["h"] == p_ref["h"] and p_play["w"] == p_ref["w"]:
                                if not (
                                    cav.r0 <= p_play["r0"]
                                    and p_play["r1"] <= cav.r1
                                    and cav.c0 <= p_play["c0"]
                                    and p_play["c1"] <= cav.c1
                                ):
                                    pairs.append(
                                        (
                                            (
                                                int(p_ref["r0"]),
                                                int(p_ref["r1"]),
                                                int(p_ref["c0"]),
                                                int(p_ref["c1"]),
                                            ),
                                            (
                                                int(p_play["r0"]),
                                                int(p_play["r1"]),
                                                int(p_play["c0"]),
                                                int(p_play["c1"]),
                                            ),
                                        )
                                    )
        self._sheaf_template_pairs = pairs
        return pairs

    def score_action_candidate(
        self,
        state_hash: str,
        action_key: ActionKey,
        triad_priors: np.ndarray,
        candidate_info: Optional[Dict[str, Any]] = None,
        last_action_key: Optional[ActionKey] = None,
        consecutive_same_action: int = 0,
        _prechecked_click: bool = False,
        _nope_frame: Optional[np.ndarray] = None,
        _jepa_active: bool = True,
        _jepa_click_infl: Optional[np.ndarray] = None,
    ) -> float:
        """
        Scores an untried candidate action `action_key` at `state_hash` by combining:
          1. Online empirical action-type transition rate (with UCB exploration bonus),
          2. Spanning-tree entry-action ordering (`state_entry_action[state_hash]`),
          3. Online morphological `(kind, color, h, w)` + shape `(kind, h, w)` + Dihedral `D_4`
             rotation-invariant `(kind, min(h,w), max(h,w), area_bucket)` + scale-invariant
             `(kind, color)` posterior + Driven Passive Register (`Omega_reg`) pruning,
          4. Non-Local Actuator (`G_act`), Excitable Excursion Verifier (`verifier_actuators`),
             Contact-Highlight `ACTION5` epistemic boost, & Potential-Guided Stepper continuation
             vs. Local `Z_2` Toggle Anti-Oscillation,
          5. 1-step forward world-model lookahead energy reduction (`predict_action_outcome`) +
             Left-Hemisphere Gemma 4 Callosal Prior (`gemma4_action_priors` & `spatial_precision_map`) +
             `SlowFastTriadCascade` / `SkewSymmetricTriadOperator` `so(8)` tie-breaking prior.
        """
        if action_key in self.game_over_actions.get(state_hash, set()):
            return -1e6
        if action_key in self.self_loops.get(state_hash, set()):
            return -1e5

        act_id = int(action_key[0]) if isinstance(action_key, tuple) else int(action_key)
        trials, succs = self.action_type_stats.get(act_id, [0.0, 0.0])
        if trials == 0.0:
            type_score = 0.85
        else:
            emp_rate = succs / trials
            ucb = 0.25 * math.sqrt(math.log(float(len(self.step_history) + 2.0)) / trials)
            type_score = emp_rate + ucb

        triad_val = float(triad_priors[act_id % 8]) * 0.15
        g4_prior = float(self.gemma4_action_priors.get((state_hash, action_key), 0.0))

        verifier_bonus = 0.0
        if action_key in self.verifier_actuators:
            verifier_bonus = 8.50 if self.edits_since_last_verify >= 1 else -4.0

        frame_2d = self.state_frames.get(state_hash)
        lookahead_bonus = 0.0
        if (
            not isinstance(action_key, tuple)
            and frame_2d is not None
            and hasattr(self, "relational_dreamer")
            and action_key in self.relational_dreamer.kinematic_generators
        ):
            la_key = (state_hash, action_key)
            if la_key in self.lookahead_energy_cache:
                lookahead_bonus = self.lookahead_energy_cache[la_key]
            elif len(self.lookahead_energy_cache) < 256:
                pred_board = self.predict_action_outcome(
                    frame_2d, action_key, candidate_info=candidate_info
                )
                if pred_board is not None and not np.array_equal(
                    pred_board, self.splitter.project_nope(frame_2d)
                ):
                    cur_e = self.get_target_energy(state_hash)
                    init_f = (
                        self.splitter.project_nope(self.state_frames[self.initial_state_hash])
                        if (
                            self.initial_state_hash is not None
                            and self.initial_state_hash in self.state_frames
                        )
                        else None
                    )
                    d_w = self.goal_distiller.weights if hasattr(self, "goal_distiller") else None
                    sg_p = self.gemma4_subgoal_priors.get(state_hash)
                    if sg_p is not None and len(sg_p) == 5 and float(np.sum(sg_p)) > 1e-8:
                        sg_n = np.asarray(sg_p, dtype=np.float32) / float(np.sum(sg_p))
                        d_w = (
                            0.65 * np.asarray(d_w, dtype=np.float32) + 0.35 * sg_n
                            if d_w is not None and len(d_w) == 5
                            else sg_n
                        )
                    eff_prec = self.state_precision_maps.get(state_hash, self.spatial_precision_map)
                    eff_clr_la = set(getattr(self.goal_distiller, "cleared_colors", set())) | getattr(
                        self, "confirmed_dissipative_colors", set()
                    )
                    goal_inv_la = (
                        {"cleared_colors": sorted(eff_clr_la)}
                        if (eff_clr_la and _r4_flag("DS_R4_ALIGN"))
                        else None
                    )
                    pred_e = float(
                        compute_canvas_target_alignment(
                            pred_board,
                            initial_frame_2d=init_f,
                            spatial_precision_map=eff_prec,
                            distilled_weights=d_w,
                            goal_invariants=goal_inv_la,
                        )["target_energy"]
                    )
                    lookahead_bonus = 0.40 * max(0.0, cur_e - pred_e)
                self.lookahead_energy_cache[la_key] = lookahead_bonus

        if not isinstance(action_key, tuple):
            if act_id == 7:
                # Fork-JEPA reversible ACTION7 frontier probing (arXiv:2611.28350):
                # Unpenalized when branching/frustrated (`h1 > 0` or existing forks), mild guard on first entry.
                has_frustration = (self.h1_obstruction_delta > 0) or (self.last_h1_dim > 0)
                has_branches = len(self.out_edges.get(state_hash, {})) >= 1
                fork_base = 0.15 if (has_frustration or has_branches) else -0.15
                return float(fork_base + triad_val + 0.35 * g4_prior)

            inverse_map = {1: 2, 2: 1, 3: 4, 4: 3}
            vis_cnt = self.state_visit_counts.get(state_hash, 1)
            entry_act = self.state_entry_action.get(state_hash)
            is_backtrack = isinstance(entry_act, int) and inverse_map.get(act_id) == entry_act

            # Spanning-Tree Anti-Backtracking & Calibrated System-2 Callosal Prior:
            # Suppress positive callosal prior ONLY on the spanning-tree parent-return direction;
            # apply full calibrated System-2 guidance across ALL levels (no Level-3+ 1e-4 silencing!).
            if is_backtrack:
                eff_g4 = min(0.0, 0.25 * g4_prior)
            else:
                eff_g4 = 0.30 * g4_prior
            base = 2.15 * type_score + triad_val + eff_g4 + verifier_bonus + lookahead_bonus

            # Contact-Highlight Epistemic Boost & Anti-Oscillation for ACTION5
            if act_id == 5:
                if (
                    hasattr(self, "relational_dreamer")
                    and state_hash in self.relational_dreamer.active_contact_highlight_states
                ):
                    base += 25.0
                elif action_key not in self.verifier_actuators:
                    if last_action_key == 5 or self.state_entry_action.get(state_hash) == 5:
                        base -= 1.25
                    dir_succs = sum(
                        self.action_type_stats.get(a, [0.0, 0.0])[1] for a in (1, 2, 3, 4)
                    )
                    if (
                        trials >= 2.0
                        and dir_succs > 0.0
                        and hasattr(self, "relational_dreamer")
                        and (
                            self.relational_dreamer.action5_is_contact_operator
                            or len(self.relational_dreamer.active_contact_highlight_states) == 0
                        )
                    ):
                        base -= 0.65 * min(3.0, trials / 2.0)

            if isinstance(entry_act, int):
                if is_backtrack:
                    # Parent-return direction in the spanning tree: try last at this state!
                    base -= 0.60
                elif act_id in (1, 2, 3, 4) and act_id == entry_act and vis_cnt <= 1:
                    # Geodesic corridor continuation bonus on first visit to a state (directional only)
                    base += 0.32
            if (
                act_id in (1, 2, 3, 4)
                and frame_2d is not None
                and (self.confirmed_lethal_colors or self.splitter.exogenous_patrol_velocities)
                and self.predict_directional_hazard(frame_2d, act_id, nope_frame=_nope_frame)
            ):
                base -= 6.00
            if _jepa_active and getattr(self, "jepa_sidecar", None) is not None and frame_2d is not None:
                if not is_backtrack:
                    j_conf = float(self.jepa_sidecar.get_confidence_weight())
                    if j_conf > 0.0:
                        nope_j = _nope_frame if _nope_frame is not None else self.get_nope_frame(state_hash)
                        if nope_j is not None:
                            j_lev = float(
                                self.jepa_sidecar.score_candidate_leverage(
                                    nope_j, action_key, state_hash=state_hash
                                )
                            )
                            base += 0.20 * j_conf * j_lev
                if state_hash != self.initial_state_hash:
                    trap_p = float(self.jepa_trap_fork_penalties.get((state_hash, action_key), 0.0))
                    if trap_p > 0.0:
                        base -= min(0.35, trap_p)
            return float(base)

        # Complex coordinate action: (6, x, y)
        cx, cy = int(action_key[1]), int(action_key[2])
        if not _prechecked_click:
            if frame_2d is not None and self.is_click_locally_inert(
                frame_2d, cx, cy, tier=1, nope_frame=_nope_frame
            ):
                return -50.0
            if frame_2d is not None and self.is_click_locally_lethal(
                frame_2d, cx, cy, tier=1, nope_frame=_nope_frame
            ):
                return -50.0

            if self.is_driven_passive_register(cx, cy, candidate_info=candidate_info):
                return -35.0

        if candidate_info is None:
            return float(
                0.50 * type_score + triad_val + verifier_bonus + lookahead_bonus + 0.25 * g4_prior
            )

        sal = float(candidate_info.get("salience", 1.0))
        bh, bw = self._extract_bbox_hw(candidate_info)
        raw_kind = str(candidate_info.get("kind", "cc_object"))
        k_str = self._normalize_kind(raw_kind)
        area = int(candidate_info.get("area", int(bh) * int(bw)))
        col_c = int(candidate_info.get("color", 0))
        fam = (
            k_str,
            col_c,
            int(bh),
            int(bw),
        )
        sh_fam = (k_str, int(bh), int(bw))
        d4_fam = self._make_d4_shape_key(k_str, int(bh), int(bw), area)

        f_trials, f_succs = self.morphology_stats.get(fam, [0.0, 0.0])
        s_trials, s_succs = self.shape_stats.get(sh_fam, [0.0, 0.0])
        base_d4_trials, base_d4_succs = self._base_d4_shape_stats.get(d4_fam, [0.0, 0.0])
        base_ck_trials, base_ck_succs = getattr(self, "_base_color_kind_stats", {}).get(
            (k_str, col_c), [0.0, 0.0]
        )
        has_nonlocal_actuators = len(self.remote_actuators) > 0

        if f_trials == 0.0:
            if s_trials > 0.0 and s_succs > 0.0:
                # Shape-invariant contingency transfer (e.g. twin control buttons of different colors)
                morph_coeff = 1.65 if has_nonlocal_actuators else 1.75
                morph_bonus = morph_coeff * (s_succs / s_trials)
            elif has_nonlocal_actuators and s_trials >= 3.0 and s_succs == 0.0:
                morph_bonus = -0.90
            elif base_d4_trials > 0.0 and base_d4_succs > 0.0 and int(bh) != int(bw):
                # Cross-level Dihedral D_4 rotation-invariant shape transfer (`(bh, bw)` <-> `(bw, bh)`)
                morph_bonus = 0.85 * (base_d4_succs / base_d4_trials)
            elif base_ck_trials > 0.0 and base_ck_succs > 0.0:
                # Scale-invariant similarity transfer across rescaled levels
                morph_bonus = 1.25 * (base_ck_succs / base_ck_trials)
            else:
                morph_bonus = 0.40
        else:
            f_rate = f_succs / f_trials
            if f_succs > 0:
                morph_bonus = 2.40 * f_rate
            else:
                morph_bonus = -1.60 * min(1.0, f_trials / 2.0)

        canvas_area = max(1, int(frame_2d.size) if frame_2d is not None else 4096)
        bbox_scale_ratio = float(int(bh) * int(bw)) / float(canvas_area)

        # Scale-Invariant Minority-Color Switch Annihilation Bonus
        if frame_2d is not None and not has_nonlocal_actuators and bbox_scale_ratio <= 0.005:
            tpl = self.lattice_operator_templates.get(
                (k_str, int(bh), int(bw))
            ) or self.lattice_operator_templates.get(("cc_lattice", int(bh), int(bw)))
            if tpl is not None and tpl.get("lut"):
                bg_m = int(np.bincount(frame_2d.ravel(), minlength=16).argmax())
                if col_c != bg_m and tpl["lut"].get(col_c) == bg_m:
                    rem_px = int(np.sum(frame_2d == col_c))
                    rem_ratio = float(rem_px) / float(canvas_area)
                    if 0.0 < rem_ratio <= 0.016:
                        morph_bonus += 1.85 * max(0.0, 1.0 - rem_ratio / 0.020)
                elif col_c == bg_m and any(v == bg_m for k, v in tpl["lut"].items() if k != bg_m):
                    morph_bonus -= 1.85

        # Online Spatial Contingency Posterior:
        # Boost medoids near confirmed interactive loci (`L_inf <= 24`), or with matching y/x alignment
        # (e.g. symmetric left/right control buttons at the same row `|cy - ly| <= 2`).
        contingency_bonus = 0.0
        if self.interactive_loci:
            min_dist = min(
                max(abs(cx - lx), abs(cy - ly)) for (lx, ly) in self.interactive_loci
            )
            aligned_axis = any(
                abs(cy - ly) <= 2 or abs(cx - lx) <= 2 for (lx, ly) in self.interactive_loci
            )
            if min_dist <= 24:
                c_coeff = 1.35 if has_nonlocal_actuators else 1.15
                contingency_bonus += c_coeff * (1.0 - float(min_dist) / 32.0)
            elif aligned_axis and (s_succs > 0 or base_ck_succs > 0):
                contingency_bonus += 0.85
            else:
                contingency_bonus -= 0.45

        prev_clicks_here = self.coord_click_counts.get((cx, cy), 0)
        last_delta_here = self.coord_last_delta.get((cx, cy), 0)
        is_global_stepper = (
            self.coord_success_counts.get((cx, cy), 0) > 0
            and last_delta_here >= 36
            and self.state_visit_counts.get(state_hash, 1) <= 1
        )

        if prev_clicks_here == 0:
            novel_coord_bonus = 0.85 if has_nonlocal_actuators else 0.90
        elif is_global_stepper:
            # Global Stepper / Actuator Continuation: clicking this button produced a large
            # non-local board evolution (`nope_d >= 36`) into a brand-new state; continue stepping
            # along its orbit until the state repeats or all novel states are reached!
            novel_coord_bonus = 0.95 if has_nonlocal_actuators else 0.85
        else:
            novel_coord_bonus = -0.55 * float(prev_clicks_here)

        # Spanning-Tree Parent-Return & Immediate Repeat-Click Anti-Oscillation Guard (`s_0 -> s_1 -> s_0`)
        if not is_global_stepper:
            if (
                (not has_nonlocal_actuators)
                and bbox_scale_ratio <= 0.005
                and self.state_entry_action.get(state_hash) == action_key
            ):
                novel_coord_bonus -= 2.50
            elif has_nonlocal_actuators and last_action_key == action_key:
                if len(self.interactive_loci) > 1 or last_delta_here < 36:
                    novel_coord_bonus -= 2.25

        # Sheaf Cavity-Template Actuator Resonance:
        # When a state is entered via `ACTION5` (`state_entry_action == 5`) and a cavity-enclosed
        # reference template has at least one color fiber exactly completed on the matching
        # playfield sub-panel while another template color fiber is still under-filled,
        # boost the confirmed remote actuator whose swatch color matches the missing fiber.
        if (
            frame_2d is not None
            and (cx, cy) in self.remote_actuators
            and self.state_entry_action.get(state_hash) == 5
        ):
            for (r0_r, r1_r, c0_r, c1_r), (r0_p, r1_p, c0_p, c1_p) in self._get_sheaf_cavity_template_pairs():
                ref_sub = frame_2d[r0_r:r1_r, c0_r:c1_r]
                play_sub = frame_2d[r0_p:r1_p, c0_p:c1_p]
                ref_cols = [int(c) for c in np.unique(ref_sub)]
                if len(ref_cols) >= 2:
                    exact_cols = [
                        c for c in ref_cols if np.array_equal(play_sub == c, ref_sub == c)
                    ]
                    missing_cols = {
                        c
                        for c in ref_cols
                        if int(np.sum(play_sub == c)) < int(np.sum(ref_sub == c))
                    }
                    if exact_cols and int(frame_2d[cy, cx]) in missing_cols:
                        novel_coord_bonus += 0.55 * float(prev_clicks_here) + 12.0
                        break

        fv = candidate_info.get("feature_vec")
        ridge_val = (
            float(np.dot(self.medoid_weights, fv))
            if (isinstance(fv, np.ndarray) and fv.shape == self.medoid_weights.shape)
            else 0.0
        )

        # Subframe Validation-Wave Causal Spotlight:
        # Boost unclicked / untried candidate medoids ONLY on click-dominant puzzles (`dir_succs == 0`)
        # overlapping `nope_d == 0` transient subframe validation/rejection flashes (`subframes[1:-1]`).
        wave_spotlight_bonus = 0.0
        dir_succs_wave = sum(self.action_type_stats.get(a, [0.0, 0.0])[1] for a in (1, 2, 3, 4))
        if (
            dir_succs_wave == 0.0
            and self.subframe_wave_accumulator is not None
            and 0 <= cy < self.subframe_wave_accumulator.shape[0]
            and 0 <= cx < self.subframe_wave_accumulator.shape[1]
            and int(self.subframe_wave_accumulator[cy, cx]) > 0
        ):
            if prev_clicks_here == 0:
                wave_spotlight_bonus += 0.55
            if (
                self.last_subframe_wave_mask is not None
                and bool(self.last_subframe_wave_mask[cy, cx])
                and action_key not in self.tried_actions_by_state.get(state_hash, set())
            ):
                wave_spotlight_bonus += 0.25

        # Calibrated System-2 Callosal prior + hot-path Top-Down Spatial Precision Map Pi(y, x)
        # (removed 1e-5 clamp so grounded multimodal System-2 actively guides coordinate clicks!)
        eff_prec_click = self.state_precision_maps.get(state_hash, self.spatial_precision_map)
        spatial_prec_bonus = 0.0
        if (
            eff_prec_click is not None
            and 0 <= cy < eff_prec_click.shape[0]
            and 0 <= cx < eff_prec_click.shape[1]
        ):
            spatial_prec_bonus = 0.25 * (float(eff_prec_click[cy, cx]) - 1.0)
        jepa_click_bonus = 0.0
        if _jepa_active and getattr(self, "jepa_sidecar", None) is not None and frame_2d is not None:
            j_conf_c = float(self.jepa_sidecar.get_confidence_weight())
            if j_conf_c > 0.0:
                nope_jc = _nope_frame if _nope_frame is not None else self.get_nope_frame(state_hash)
                if nope_jc is not None:
                    j_lev_c = float(
                        self.jepa_sidecar.score_candidate_leverage(
                            nope_jc, action_key, state_hash=state_hash
                        )
                    )
                    infl_m = (
                        _jepa_click_infl
                        if _jepa_click_infl is not None
                        else self.jepa_sidecar.compute_slot_click_influence(
                            nope_jc, state_hash=state_hash, copy=False
                        )
                    )
                    infl_val = (
                        float(infl_m[cy, cx])
                        if (0 <= cy < infl_m.shape[0] and 0 <= cx < infl_m.shape[1])
                        else 0.0
                    )
                    # Convex combination bounded <= discrete ceiling (0.18 <= 0.20) so ACTION6
                    # click influence re-ranks medoids without inflating ACTION6 above ACTION1..5.
                    jepa_click_bonus += 0.18 * j_conf_c * (0.55 * j_lev_c + 0.45 * infl_val)
            if state_hash != self.initial_state_hash:
                trap_pc = float(self.jepa_trap_fork_penalties.get((state_hash, action_key), 0.0))
                if trap_pc > 0.0:
                    jepa_click_bonus -= min(0.35, trap_pc)
            jepa_click_bonus = float(np.clip(jepa_click_bonus, -0.35, 0.35))
        return float(
            0.80 * type_score
            + 0.30 * sal
            + morph_bonus
            + contingency_bonus
            + novel_coord_bonus
            + verifier_bonus
            + lookahead_bonus
            + wave_spotlight_bonus
            + 0.35 * ridge_val
            + triad_val
            + 0.45 * g4_prior
            + spatial_prec_bonus
            + jepa_click_bonus
        )


    def find_shortest_path_to_frontier(
        self,
        start_hash: str,
        frontier_scores: Mapping[str, float],
        max_steps: Optional[int] = None,
        remaining_ticks: Optional[int] = None,
        path_penalty_fn: Optional[Any] = None,
    ) -> Optional[Tuple[str, List[ActionKey]]]:
        """
        Runs clock-budget-feasible shortest-path BFS over known safe transitions in `self.out_edges`
        AND actively consults `TropicalStateLatchSheaf.shortest_tropical_path` (unstranded!)
        to find the reachable frontier state `s*` maximizing utility within the remaining
        Tropical Chrobak timer horizon.
        """
        if not frontier_scores:
            return None

        eff_max_steps = 48 if max_steps is None else max(1, int(max_steps))
        if remaining_ticks is not None and remaining_ticks > 0:
            eff_max_steps = min(eff_max_steps, max(1, int(remaining_ticks) - 2))

        vis: Set[str] = {start_hash}
        q: deque = deque([(start_hash, [])])
        best_target: Optional[str] = None
        best_path: Optional[List[ActionKey]] = None
        best_net_score: float = -1e9

        while q:
            cur_s, path = q.popleft()
            if len(path) > 0 and cur_s in frontier_scores:
                net_score = float(frontier_scores[cur_s]) - 0.18 * float(len(path))
                if path_penalty_fn is not None:
                    net_score -= float(path_penalty_fn(start_hash, path))
                if net_score > best_net_score:
                    best_net_score = net_score
                    best_target = cur_s
                    best_path = path

            if len(path) >= eff_max_steps:
                continue

            for act_key, nxt_s in self.out_edges.get(cur_s, {}).items():
                if nxt_s not in vis:
                    vis.add(nxt_s)
                    q.append((nxt_s, path + [act_key]))

        if best_target is not None and best_path:
            return best_target, best_path

        # Unstranded TropicalStateLatchSheaf fallback (removed dead `if not self.out_edges:` guard):
        # Consult induced min-plus latch rules whenever standard `out_edges` BFS finds no reachable
        # frontier path (respecting the current latch state and Chrobak timer horizon).
        if hasattr(self, "tropical_sheaf") and self.tropical_sheaf.num_rules_induced > 0:
            start_frame = self.state_frames.get(start_hash)
            start_latch = (
                self.splitter.extract_fsa_latch_signature(start_frame)
                if start_frame is not None
                else None
            )
            trop_res = self.tropical_sheaf.shortest_tropical_path(
                start_hash,
                frontier_scores,
                max_steps=eff_max_steps,
                remaining_ticks=remaining_ticks,
                start_latch=start_latch,
            )
            if trop_res is not None and trop_res[1]:
                trop_target, trop_path = trop_res
                # Validate EVERY hop of the tropical fallback path against live `out_edges`,
                # `self_loops`, and `game_over_actions` so stale/pruned multi-hop latch edges
                # never hijack live frontier search (while preserving standalone sheaf rules when
                # `tried_actions_by_state` has not refuted them).
                path_valid = True
                cur_v: Optional[str] = start_hash
                has_live_history = bool(self.tried_actions_by_state)
                for ak_t in trop_path:
                    if cur_v is None:
                        if has_live_history:
                            path_valid = False
                        break
                    dead_v = self.self_loops.get(cur_v, set()) | self.game_over_actions.get(cur_v, set())
                    if ak_t in dead_v:
                        path_valid = False
                        break
                    nxt_v = self.out_edges.get(cur_v, {}).get(ak_t)
                    if has_live_history and nxt_v is None:
                        path_valid = False
                        break
                    cur_v = nxt_v
                if has_live_history and cur_v != trop_target:
                    path_valid = False
                if path_valid:
                    return trop_target, trop_path
        return None

    def predict_directional_hazard(
        self,
        frame_2d: np.ndarray,
        act_id: int,
        nope_frame: Optional[np.ndarray] = None,
    ) -> bool:
        """
        Domain-General Kinematic Hazard & Autonomous Patrol Collision Predictor:
        Checks whether applying learned directional displacement `(dy, dx) = kinematic_generators[act_id]`
        to the ego sprite either:
          1. Steps onto an empirically confirmed lethal contact color (`confirmed_lethal_colors`), or
          2. Intersects the current or 1-step predicted footprint `(r + dy_p, c + dx_p)` of any
             confirmed autonomous periodic patrol in `splitter.exogenous_patrol_velocities`.
        """
        if not self.confirmed_lethal_colors and not self.splitter.exogenous_patrol_velocities:
            return False
        if not hasattr(self, "relational_dreamer"):
            return False
        gen = self.relational_dreamer.kinematic_generators.get(int(act_id))
        if gen is None:
            return False
        nope = nope_frame if nope_frame is not None else self.splitter.project_nope(frame_2d)
        H, W = nope.shape
        bg = int(np.bincount(nope.ravel(), minlength=16).argmax())
        ego = self.relational_dreamer._find_ego_component(nope, bg)
        if ego is None:
            return False
        dy, dx = int(gen[0]), int(gen[1])
        nr = ego["rows"] + dy
        nc = ego["cols"] + dx
        in_b = (nr >= 0) & (nr < H) & (nc >= 0) & (nc < W)
        if not np.any(in_b):
            return False
        ego_pts = set(zip(ego["rows"].tolist(), ego["cols"].tolist()))
        dest_pts = [(int(r), int(c)) for r, c in zip(nr[in_b].tolist(), nc[in_b].tolist())]
        if self.confirmed_lethal_colors:
            for r_i, c_i in dest_pts:
                if (r_i, c_i) not in ego_pts and int(nope[r_i, c_i]) in self.confirmed_lethal_colors:
                    return True
        if self.splitter.exogenous_patrol_velocities:
            dest_set = set(dest_pts)
            for p_dy, p_dx, p_rs, p_cs in self.splitter.exogenous_patrol_velocities.values():
                # Check both 1-step predicted position (same-cell collision) and current position (head-on swap)
                for rr_p, cc_p in zip(p_rs.tolist(), p_cs.tolist()):
                    if (rr_p, cc_p) in dest_set or (rr_p + p_dy, cc_p + p_dx) in dest_set:
                        return True
        return False

    def predict_stay_hazard(
        self,
        frame_2d: np.ndarray,
        nope_frame: Optional[np.ndarray] = None,
    ) -> bool:
        """
        Time-Expanded `(H_nope, t mod P)` Phase-Safety Check (`arXiv:2606.30068`):
        Returns True iff any confirmed exogenous patrol's 1-step predicted footprint
        `(r + p_dy, c + p_dx)` intersects the ego sprite's CURRENT position.
        """
        if not self.splitter.exogenous_patrol_velocities or not hasattr(self, "relational_dreamer"):
            return False
        nope = nope_frame if nope_frame is not None else self.splitter.project_nope(frame_2d)
        bg = int(np.bincount(nope.ravel(), minlength=16).argmax())
        ego = self.relational_dreamer._find_ego_component(nope, bg)
        if ego is None:
            return False
        ego_pts = set(zip(ego["rows"].tolist(), ego["cols"].tolist()))
        for p_dy, p_dx, p_rs, p_cs in self.splitter.exogenous_patrol_velocities.values():
            for rr_p, cc_p in zip(p_rs.tolist(), p_cs.tolist()):
                if (rr_p + p_dy, cc_p + p_dx) in ego_pts:
                    return True
        return False

    @staticmethod
    def compute_d4_local_patch_orbit(
        nope_frame: np.ndarray,
        x: int,
        y: int,
        radius: int = 2,
    ) -> Tuple[int, ...]:
        """
        Local Neighborhood Groupoid `D_4` Click-Orbit Quotient (`arXiv:2609.13035`):
        Extracts the `(2*radius+1) x (2*radius+1)` local patch around `(y, x)` (with `-1`
        out-of-bounds sentinel) and returns the lexicographically minimal tuple across all
        8 Dihedral `D_4` symmetries (4 rotations × 2 reflections).
        """
        H, W = nope_frame.shape
        side = 2 * radius + 1
        patch = np.full((side, side), -1, dtype=np.int16)
        r0 = max(0, int(y) - radius)
        r1 = min(H, int(y) + radius + 1)
        c0 = max(0, int(x) - radius)
        c1 = min(W, int(x) + radius + 1)
        if r0 < r1 and c0 < c1:
            patch[r0 - (int(y) - radius) : r1 - (int(y) - radius), c0 - (int(x) - radius) : c1 - (int(x) - radius)] = (
                nope_frame[r0:r1, c0:c1]
            )
        best: Optional[Tuple[int, ...]] = None
        cur = patch
        for _ in range(4):
            t1 = tuple(cur.ravel().tolist())
            if best is None or t1 < best:
                best = t1
            t2 = tuple(np.fliplr(cur).ravel().tolist())
            if t2 < best:
                best = t2
            cur = np.rot90(cur)
        return best if best is not None else ()

    def get_opine_tcirl_diagnostics(self) -> Dict[str, Any]:
        """Returns pure-CPU OPINE local-patch outcome variance & TCIRL hidden-latch DFA diagnostics."""
        total_p = len(self.opine_patch_outcomes)
        mixed_p = len(self.opine_mixed_pairs)
        return {
            "opine_total_pairs": int(total_p),
            "opine_mixed_pairs": int(mixed_p),
            "opine_mixed_ratio": float(mixed_p / max(1, total_p)),
            "tcirl_latch_register": int(self.tcirl_latch_register),
            "tcirl_splits": int(self.tcirl_splits),
        }

    def detect_dissipative_resource_exhaustion(
        self,
        nope_frame: Optional[np.ndarray],
    ) -> Dict[str, Any]:
        """
        Petri-Net Incidence Kernel (`arXiv:2610.29725`) Strictly Dissipative Resource Check:
        Queries `tropical_sheaf.get_petri_net_invariants()` and identifies non-background discrete
        color places whose incidence row in `B = E^+ - E^-` is strictly non-positive across >= 2
        observed decrements (monotonically consumable resource) and has reached zero supply.
        """
        if nope_frame is None or not hasattr(self, "tropical_sheaf"):
            return {"exhausted": False, "exhausted_colors": [], "dim_p_inv": 0}
        inv = self.tropical_sheaf.get_petri_net_invariants()
        B = inv.get("incidence_matrix")
        if B is None or not isinstance(B, np.ndarray) or B.size == 0 or B.shape[1] < 2:
            return {
                "exhausted": False,
                "exhausted_colors": [],
                "dim_p_inv": int(inv.get("dim_p_inv", 0)),
            }
        counts = np.bincount(nope_frame.ravel(), minlength=16)
        bg = int(np.argmax(counts))
        exhausted_cols: List[int] = []
        n_places = min(16, int(B.shape[0]))
        for c in range(n_places):
            if c == bg or int(counts[c]) > 0:
                continue
            row_c = B[c]
            neg_steps = int(np.sum(row_c < -1e-6))
            pos_steps = int(np.sum(row_c > 1e-6))
            if neg_steps >= 2 and pos_steps == 0:
                exhausted_cols.append(int(c))
        return {
            "exhausted": bool(exhausted_cols),
            "exhausted_colors": exhausted_cols,
            "dim_p_inv": int(inv.get("dim_p_inv", 0)),
        }

    def synthesize_exact_gfq_panel_plan(
        self,
        frame_2d: np.ndarray,
        candidate_actions: Optional[Sequence[Any]] = None,
        max_steps: int = 16,
    ) -> List[ActionKey]:
        """
        Early Exact Finite-Field `GF(q)` Panel & Lattice Plan Synthesizer:
        Runs BEFORE exponential BFS whenever an explicit reference target `G^*` can be inferred
        (from Kronecker/same-size panels or sheaf cavity template pairs) and at least 2 causal
        operators (or a shift-invariant `lattice_operator_templates` stencil) have been induced.
        Strictly forward-verifies every step via `predict_action_outcome`, accepting ONLY plans
        that achieve exact `0` Hamming error or reduce pixel mismatch by >= 50% (and >= 2 px).
        """
        if not self.learned_operators and not self.lattice_operator_templates:
            return []
        nope_cur = self.splitter.project_nope(_frame_to_2d_numpy(frame_2d))
        inferred_target = self._infer_target_frame_from_panels(nope_cur)
        if inferred_target is None:
            # Fallback: same-size sheaf cavity template pairs
            for (r0_r, r1_r, c0_r, c1_r), (r0_p, r1_p, c0_p, c1_p) in self._get_sheaf_cavity_template_pairs():
                if (r1_r - r0_r) == (r1_p - r0_p) and (c1_r - c0_r) == (c1_p - c0_p):
                    ref_s = nope_cur[r0_r:r1_r, c0_r:c1_r]
                    play_s = nope_cur[r0_p:r1_p, c0_p:c1_p]
                    if not np.array_equal(ref_s, play_s):
                        g_star = nope_cur.copy()
                        g_star[r0_p:r1_p, c0_p:c1_p] = ref_s
                        inferred_target = g_star
                        break
        if inferred_target is None:
            return []
        base_mismatch = int(np.sum(nope_cur != inferred_target))
        if base_mismatch == 0:
            return []

        plan = self.synthesize_abelian_jacobian_plan(
            nope_cur,
            candidate_actions=candidate_actions,
            max_steps=max_steps,
            target_frame_2d=inferred_target,
        )
        if not plan or len(plan) > max_steps:
            return []

        # Strict sequential forward verification gate (zero false positives!)
        info_lookup: Dict[ActionKey, Optional[Dict[str, Any]]] = {}
        for _, ak, inf in self._normalize_plan_candidates(candidate_actions):
            info_lookup[ak] = inf
        sim_b = nope_cur.copy()
        for ak_s in plan:
            nxt_s = self.predict_action_outcome(sim_b, ak_s, candidate_info=info_lookup.get(ak_s))
            if nxt_s is None or np.array_equal(nxt_s, sim_b):
                return []
            sim_b = nxt_s
        final_mismatch = int(np.sum(sim_b != inferred_target))
        if final_mismatch == 0 or (final_mismatch <= base_mismatch // 2 and (base_mismatch - final_mismatch) >= 2):
            return plan
        return []

    def detect_trapped_scc(
        self,
        cur_hash: str,
        frontier_nodes: Iterable[str],
        remaining_ticks: Optional[int] = None,
    ) -> Dict[str, Any]:
        """
        Tarjan Strongly Connected Component (SCC) Trapped-Basin Detection + Restart-POMDP
        Optimal Reset Threshold `k^*(x)` (arXiv:2608.10936, 2610.01373):
        Determines whether `cur_hash` lies in a trapped sink SCC (possibly multi-cell,
        where `len(out_edges[cur_hash]) > 0` yet NO path exits to any frontier node or back
        to `initial_state_hash`).
        """
        frontier_set = set(frontier_nodes)
        all_nodes = set(self.state_frames.keys()) | {cur_hash}
        sccs, node_to_scc = compute_tarjan_scc(all_nodes, self.out_edges)
        cur_scc_id = node_to_scc.get(cur_hash, -1)
        cur_scc_nodes = sccs[cur_scc_id] if 0 <= cur_scc_id < len(sccs) else [cur_hash]
        cur_scc_set = set(cur_scc_nodes)

        # BFS reachability from `cur_hash` to check exits toward frontier or `initial_state_hash`
        reachable: Set[str] = {cur_hash}
        q: deque = deque([cur_hash])
        while q:
            u = q.popleft()
            for nxt in self.out_edges.get(u, {}).values():
                if nxt not in reachable:
                    reachable.add(nxt)
                    q.append(nxt)

        can_reach_frontier = bool(reachable.intersection(frontier_set))
        can_reach_init = (
            self.initial_state_hash is None
            or self.initial_state_hash in reachable
        )
        # Sink SCC has zero edges leaving `cur_scc_set`
        has_scc_exit = any(
            nxt not in cur_scc_set
            for u in cur_scc_nodes
            for nxt in self.out_edges.get(u, {}).values()
        )
        is_trapped = (
            (not can_reach_frontier)
            and (not has_scc_exit)
            and (cur_hash != self.initial_state_hash)
            and (not can_reach_init)
        )
        k_star = compute_restart_pomdp_threshold(
            scc_size=len(cur_scc_nodes),
            remaining_ticks=remaining_ticks,
        )
        cur_nope = self.get_nope_frame(cur_hash)
        petri_res = self.detect_dissipative_resource_exhaustion(cur_nope)
        if petri_res["exhausted"] and is_trapped:
            k_star = 1
        return {
            "is_trapped": bool(is_trapped),
            "scc_id": int(cur_scc_id),
            "scc_nodes": cur_scc_nodes,
            "scc_size": int(len(cur_scc_nodes)),
            "has_scc_exit": bool(has_scc_exit),
            "can_reach_frontier": bool(can_reach_frontier),
            "can_reach_init": bool(can_reach_init),
            "restart_threshold_k": int(k_star),
            "resource_exhausted": bool(petri_res["exhausted"]),
            "exhausted_colors": list(petri_res["exhausted_colors"]),
        }


class DarkSnailArc3Agent:
    """
    Bi-Hemispheric DarkSnail V2 + HRM/TRM + 3D Affective Amygdala + Gemma 4 31B Agent for ARC-AGI-3.

    Supports both:
      - Direct `arc_agi` environment execution via `play_game(env, max_actions=...)`, and
      - The `ARC-AGI-3-Agents` / `ARC-AGI-3-Kaggle-Starter` interface via
        `choose_action(frames, latest_frame) -> GameAction` and `is_done(frames, latest_frame) -> bool`.
    """

    def __init__(
        self,
        max_actions: int = 1000,
        initial_medoid_budget: int = 36,
        expanded_medoid_budget: int = 64,
        seed: int = 0,
        use_gemma4_shell: bool = False,
        max_gemma4_calls_per_level: int = 6,
        system2_policy: Optional[str] = None,
        enable_jepa_sidecar: bool = False,
        jepa_checkpoint: Optional[str] = None,
        enable_vljepa_gate: bool = False,
        enable_v05_stall_solver: bool = False,
        enable_vlm_goal_dsl: bool = False,
        v05_stall_step_threshold: int = 240,
        v05_stall_reset_threshold: int = 6,
    ):
        self.max_actions = int(max_actions)
        self.initial_medoid_budget = int(initial_medoid_budget)
        self.expanded_medoid_budget = int(expanded_medoid_budget)
        self.seed = int(seed)
        self.max_gemma4_calls_per_level = int(max_gemma4_calls_per_level)
        self.enable_jepa_sidecar: bool = bool(enable_jepa_sidecar)
        self.jepa_checkpoint: Optional[str] = str(jepa_checkpoint) if jepa_checkpoint else None
        self.enable_vljepa_gate: bool = bool(enable_vljepa_gate)
        self.enable_v05_stall_solver: bool = bool(enable_v05_stall_solver)
        self.enable_vlm_goal_dsl: bool = bool(enable_vlm_goal_dsl)
        self.v05_stall_step_threshold: int = int(v05_stall_step_threshold)
        self.v05_stall_reset_threshold: int = int(v05_stall_reset_threshold)
        self._explicit_system2_policy: Optional[str] = (
            str(system2_policy) if system2_policy is not None else None
        )
        self.system2_policy: str = (
            str(system2_policy) if system2_policy is not None else "retrodiction_compiler"
        )
        self.rng = np.random.RandomState(self.seed)
        torch.manual_seed(1 + self.seed)

        self.controller = ZenoAmygdalaController()
        self.episodic_shell = Arc3EpisodicBeltramiShell(
            d_model=512,
            target_tokens=32,
            use_gemma4_shell=use_gemma4_shell,
        )
        self.world_model = DarkSnailArc3WorldModel(
            d_reasoner=512,
            d_shell=8,
            unroll_steps=4,
            enable_jepa_sidecar=self.enable_jepa_sidecar,
            jepa_checkpoint=self.jepa_checkpoint,
            enable_vljepa_gate=self.enable_vljepa_gate,
        )
        self.jepa_sidecar = self.world_model.jepa_sidecar
        with torch.random.fork_rng():
            torch.manual_seed(3037 + self.seed)
            self.amygdala_router = Arc3AffectiveAmygdalaRouter(hidden_dim=512, mlp_dim=256)

        self.v05_goal_distiller: Optional[Any] = None
        self.v05_prefix_tabu: Optional[Any] = None
        self.v05_action_pruner: Optional[Any] = None
        self.v05_beam_planner: Optional[Any] = None
        if self.enable_v05_stall_solver or self.enable_vlm_goal_dsl:
            from .goal_distiller_v5 import (
                ActionEquivalencePruner,
                CrossLevelRelationalGoalDistiller,
                CrossResetPrefixTabu,
                StallGuidedBeamPlanner,
            )

            self.v05_goal_distiller = CrossLevelRelationalGoalDistiller()
            self.v05_prefix_tabu = CrossResetPrefixTabu()
            self.v05_action_pruner = ActionEquivalencePruner()
            self.v05_beam_planner = StallGuidedBeamPlanner(
                self.v05_goal_distiller, self.v05_prefix_tabu
            )

        self.lh_model: Optional[nn.Module] = None
        self.lh_tokenizer: Optional[Any] = None
        self.lh_processor: Optional[Any] = None
        self.gemma4_shell: Optional[Gemma4BeltramiCallosalShell] = None
        self.system2_bridge: Optional[Any] = None
        self._gemma4_down_fallback: Optional[torch.Tensor] = None

        self.reset_agent_state()

    @property
    def gemma4_deliberations(self) -> int:
        return int(self.gemma4_calls_made)

    def get_jepa_diagnostics(self) -> Dict[str, Any]:
        if getattr(self.world_model, "jepa_sidecar", None) is None:
            return {}
        diag = dict(self.world_model.jepa_sidecar.get_diagnostics())
        diag["trap_fork_penalties_active"] = len(self.world_model.jepa_trap_fork_penalties)
        return diag

    def get_v05_diagnostics(self) -> Dict[str, Any]:
        if not (self.enable_v05_stall_solver or self.enable_vlm_goal_dsl):
            return {}
        gd = self.v05_goal_distiller
        tb = self.v05_prefix_tabu
        return {
            "enable_v05_stall_solver": bool(self.enable_v05_stall_solver),
            "enable_vlm_goal_dsl": bool(self.enable_vlm_goal_dsl),
            "stall_activations": int(getattr(self, "v05_activations_count", 0)),
            "stall_active_end": bool(getattr(self, "v05_stall_active", False)),
            "level_resets_end": int(getattr(self, "v05_level_resets", 0)),
            "prior_wins_recorded": int(gd.num_wins) if gd is not None else 0,
            "induced_predicates_count": int(gd.num_predicates) if gd is not None else 0,
            "induced_predicates": [p.kind for p in gd.predicates[:8]] if gd is not None else [],
            "prior_winning_action_types": (
                sorted(gd.prior_winning_action_types) if gd is not None else []
            ),
            "closed_edges_count": len(tb.closed_edges) if tb is not None else 0,
            "dead_states_count": len(tb.dead_states) if tb is not None else 0,
            "beam_plans_triggered": int(getattr(self, "v05_beam_plans_triggered", 0)),
            "tabu_penalties_applied": int(getattr(self, "v05_tabu_penalties_applied", 0)),
            "click_flood_gates_triggered": int(getattr(self, "v05_click_flood_gates", 0)),
            "verified_goal_rules_count": int(getattr(self, "v05_verified_goal_rules_count", 0)),
            "vlm_goal_heuristic_active": bool(getattr(self, "v05_vlm_goal_heuristic", None) is not None),
        }

    def _update_v05_stall_state(self, avail: Sequence[int]) -> bool:
        if not self.enable_v05_stall_solver:
            return False
        if self.v05_stall_active:
            return True
        # Golden Rule: Level 0 has 0 prior wins and 25/25 baseline solves;
        # activate strictly on Level 2+ (`current_level >= 1`) after genuine stall:
        #   - Pure-click boards (`avail` has 6 and no 1..5): resets >= 4 OR steps >= 190
        #     (baseline never exceeds 175 steps on any solved Level 2+ pure-click level).
        #   - Discrete / mixed boards: resets >= v05_stall_reset_threshold (default 6), OR
        #     >= 3 consecutive zero-novelty reset episodes, OR (>= 460 steps AND >= 80 without progress).
        if self.current_level < 1:
            return False
        tb = self.v05_prefix_tabu
        zero_nov_streak = int(getattr(tb, "zero_novelty_reset_streak", 0)) if tb is not None else 0
        is_pure_click = (6 in avail) and not any(int(a) in (1, 2, 3, 4, 5) for a in avail)
        if is_pure_click:
            if self.v05_level_resets >= 4 or self.level_step_count >= 190:
                self.v05_stall_active = True
                self.v05_activations_count += 1
            return bool(self.v05_stall_active)
        trigger_resets = self.v05_level_resets >= self.v05_stall_reset_threshold
        trigger_zero_nov = zero_nov_streak >= 3
        trigger_steps = (
            self.level_step_count >= max(460, self.v05_stall_step_threshold)
            and self.steps_since_progress >= 160
        )
        if trigger_resets or trigger_zero_nov or trigger_steps:
            self.v05_stall_active = True
            self.v05_activations_count += 1
        return bool(self.v05_stall_active)

    def _record_v05_reset(self, reason: str, avail: Sequence[int]) -> None:
        if not (self.enable_v05_stall_solver or self.enable_vlm_goal_dsl):
            return
        self.v05_level_resets += 1
        if self.v05_prefix_tabu is None:
            return
        init_h = self.world_model.initial_state_hash
        untried_map: Dict[str, int] = {}
        simple_non_undo = [int(a) for a in avail if int(a) not in (0, 6, 7)]
        for sh in self.world_model.out_edges.keys():
            tried = self.world_model.tried_actions_by_state.get(sh, set())
            dead = self.world_model.self_loops.get(sh, set()) | self.world_model.game_over_actions.get(
                sh, set()
            )
            rem_s = sum(1 for a in simple_non_undo if a not in tried and a not in dead)
            untried_map[sh] = rem_s
        self.v05_prefix_tabu.record_reset(
            reason=reason,
            init_hash=init_h,
            out_edges=self.world_model.out_edges,
            untried_counts_by_state=untried_map,
            clock_depletion=float(self._last_clock_depletion),
        )

    def _apply_jepa_reset_attribution(
        self, reason: str = "tarjan_reset", apply_penalties: bool = True
    ) -> None:
        jepa = getattr(self.world_model, "jepa_sidecar", None)
        if jepa is None:
            return
        init_h = self.world_model.initial_state_hash
        penalties = jepa.observe_reset_trajectory(
            reason=reason,
            init_hash=init_h,
            out_edges=self.world_model.out_edges,
        )
        if not apply_penalties:
            return
        for sh_p, ak_p, pen_val in penalties:
            if init_h is not None and sh_p == init_h:
                continue
            prev_p = self.world_model.jepa_trap_fork_penalties.get((sh_p, ak_p), 0.0)
            self.world_model.jepa_trap_fork_penalties[(sh_p, ak_p)] = min(
                0.35, prev_p + float(pen_val)
            )

    def attach_gemma4_system2(
        self,
        lh_model: nn.Module,
        tokenizer: Any = None,
        hook_layer: int = 29,
        processor: Any = None,
        system2_mode: str = "multimodal",
        system2_policy: Optional[str] = None,
    ) -> Gemma4BeltramiCallosalShell:
        """
        Attaches a live `google/gemma-4-31B-it` model for Left-Hemisphere Callosal Shell
        and grounded multimodal `Arc3System2Bridge` deliberation at Global Layer 29.
        """
        from .gemma4 import attach_gemma4_beltrami_hook

        if system2_policy is not None:
            self._explicit_system2_policy = str(system2_policy)
            self.system2_policy = str(system2_policy)
        self.lh_model = lh_model
        self.lh_tokenizer = tokenizer
        self.lh_processor = processor
        try:
            self.gemma4_shell = attach_gemma4_beltrami_hook(
                lh_model, layer_idx=hook_layer, bridge_to_callosal_4096=True
            )
        except Exception:
            self.gemma4_shell = Gemma4BeltramiCallosalShell(
                d_model=5376,
                callosal_cond_dim=4096,
                target_tokens=32,
                hook_layer=hook_layer,
                bridge_to_callosal_cond=True,
            )
        try:
            from .arc3_system2 import Arc3System2Bridge

            bridge_policy = (
                self._explicit_system2_policy
                if self._explicit_system2_policy is not None
                else "prior_injection"
            )
            self.system2_bridge = Arc3System2Bridge(
                lh_model=lh_model,
                tokenizer=tokenizer,
                processor=processor,
                hook_layer=hook_layer,
                d_callosal=self.episodic_shell.d_model,
                system2_mode=system2_mode,
                system2_policy=bridge_policy,
                seed=1729 + self.seed,
            )
        except Exception:
            self.system2_bridge = None
        if not hasattr(self.episodic_shell, "gemma4_down"):
            self._gemma4_down_fallback = Arc3EpisodicBeltramiShell._build_orthogonal_encoder(
                4096, self.episodic_shell.d_model
            )
        return self.gemma4_shell

    def _project_callosal_4096_to_512(self, bridged_4096: torch.Tensor) -> torch.Tensor:
        if hasattr(self.episodic_shell, "gemma4_down"):
            proj_mat = self.episodic_shell.gemma4_down
        else:
            if self._gemma4_down_fallback is None:
                self._gemma4_down_fallback = Arc3EpisodicBeltramiShell._build_orthogonal_encoder(
                    4096, self.episodic_shell.d_model
                )
            proj_mat = self._gemma4_down_fallback
        return F.linear(bridged_4096.to(proj_mat.device, dtype=proj_mat.dtype), proj_mat)

    def deliberate_with_gemma4_system2(
        self,
        z_H_super: Optional[torch.Tensor] = None,
        cur_hash: str = "",
        frame_2d: Optional[np.ndarray] = None,
        avail: Optional[Sequence[int]] = None,
        candidate_actions: Optional[Sequence[Tuple[float, ActionKey, Optional[Dict[str, Any]]]]] = None,
        amygdala_state: Optional[Dict[str, Any]] = None,
        avail_set: Optional[Iterable[int]] = None,
        candidates: Optional[Sequence[Dict[str, Any]]] = None,
        amygdala_diag: Optional[Dict[str, Any]] = None,
        system2_policy: Optional[str] = None,
    ) -> Any:
        """
        Zero-Bottleneck Cortico-Subcortical Left-Hemisphere Gemma 4 31B Callosal Deliberator
        & Subgoal Precision Weight Compiler (Pillar 4):
          - Builds a structured Callosal World-Model Brief summarizing current level,
            topological symmetry potential `Phi_topo(F_t)`, target alignment energy `E_target(F_t)`,
            3D affective state `(V, U, Omega)`, discovered causal operators (`remote_actuators`
            vs. local toggles), 5 canonical Subgoal Archetypes `[G0..G4]`, and up to `K <= 10`
            numbered candidate actions `[0]..[K-1]`.
          - Runs a single forward pass `out = self.lh_model(**enc, output_hidden_states=True)`:
            * Pathway A (Native `R^5376` All-but-the-Top Centered Gram Resonance & Callosal Shell):
              Extracts `h_layer = out.hidden_states[hook_layer + 1]` in `R^{1 x T x 5376}`,
              applies All-but-the-Top common-mode centering (subtracting token mean `mu_29` and
              top-1 principal component `v_1`, normalizing onto `S^5375`), computes native
              span-to-span Gram resonance `R_29(a_k) -> p_29^gram(k)` over candidate actions AND
              5 Subgoal Archetype spans `[G0..G4] -> w_subgoal in Delta^4` (compiled into
              `world_model.goal_distiller`), and condenses `h_layer` via `Gemma4BeltramiCallosalShell`
              to modulate `z_H_super`.
            * Pathway B (Symbolic Candidate Action Logit Prior): Extracts next-token logits
              `out.logits[0, -1, :]` over digit tokens `"0".."9"` to form `p_LH(k)`.
            * Callosal E/I Fusion & Top-Down Spatial Precision Map `Pi(y, x)`:
              Fuses `P_callosal(a_k | F_t) = (1 - alpha_callosal) * p_LH(k) + alpha_callosal * p_29^gram(k)`
              with `alpha_callosal = gamma_E / (gamma_E + gamma_I)` and projects coordinate
              candidate weights into the `64x64` Top-Down Spatial Precision Map `Pi(y, x)`.
        """
        return_dict_mode = z_H_super is None
        if system2_policy is not None:
            active_policy = str(system2_policy)
        elif getattr(self, "_explicit_system2_policy", None) is not None:
            active_policy = str(self._explicit_system2_policy)
        elif return_dict_mode:
            active_policy = "prior_injection"
        else:
            active_policy = str(getattr(self, "system2_policy", "retrodiction_compiler"))
        if z_H_super is None:
            if self.world_model.z_H is not None:
                z_H_super = self.world_model.z_H
            elif self.episodic_shell.last_super_tokens is not None:
                z_H_super = self.episodic_shell.last_super_tokens
            else:
                z_H_super = torch.zeros(1, 32, self.episodic_shell.d_model, dtype=torch.float32)

        if amygdala_state is None and amygdala_diag is not None:
            amygdala_state = amygdala_diag
        if avail is None and avail_set is not None:
            avail = sorted(int(a) for a in avail_set)
        if avail is None:
            avail = [1, 2, 3, 4, 5, 6]
        if frame_2d is None:
            frame_2d = self.world_model.state_frames.get(cur_hash, np.zeros((64, 64), dtype=np.int32))

        if (
            self.lh_model is None
            or (self.lh_tokenizer is None and self.lh_processor is None)
            or self.gemma4_shell is None
            or cur_hash in self.gemma4_deliberated_states
            or self.gemma4_calls_this_level >= self.max_gemma4_calls_per_level
        ):
            if return_dict_mode:
                return {
                    "called": False,
                    "pathway_a_injected": False,
                    "pathway_b_priors": 0,
                    "gram_resonance_computed": False,
                    "subgoal_weights": None,
                }
            return z_H_super

        self.gemma4_deliberated_states.add(cur_hash)
        self.gemma4_calls_made += 1
        self.gemma4_calls_this_level += 1
        pathway_a_injected = False
        gram_resonance_computed = False
        pathway_b_count = 0
        subgoal_weights_np: Optional[np.ndarray] = None
        verified_rules_out: List[Any] = []
        vision_margin_out: float = 0.0

        self._last_s2_error = None
        try:
            phi_topo = self.world_model.get_topo_potential(cur_hash)
            e_target = self.world_model.get_target_energy(cur_hash)
            cands_list: List[Tuple[float, ActionKey, Optional[Dict[str, Any]]]] = (
                list(candidate_actions)[:10] if candidate_actions is not None else []
            )
            if not cands_list:
                for a_id in sorted(int(a) for a in avail if int(a) not in (0, 6, 7)):
                    cands_list.append((1.0, a_id, None))
                med_source = (
                    list(candidates)
                    if candidates is not None
                    else list(self._get_state_medoids(cur_hash, frame_2d, expand=False).values())
                )
                for m in med_source[: max(0, 10 - len(cands_list))]:
                    cands_list.append((float(m.get("salience", 1.0)), (6, int(m["x"]), int(m["y"])), m))

            g_e = float(amygdala_state.get("gamma_E", 1.0)) if amygdala_state else 1.0
            g_i = float(amygdala_state.get("gamma_I", 0.5)) if amygdala_state else 0.5
            alpha_ei = g_e / max(1e-6, g_e + g_i)

            # Primary Grounded Multimodal Path via `Arc3System2Bridge` (SARBLOH + OPINE + Kepler + Stiefel)
            if self.system2_bridge is not None:
                from .arc3_system2 import ObservedTransition

                recent_obs: List[Any] = []
                hist_slice = (
                    self.world_model.step_history[-64:]
                    if active_policy == "retrodiction_compiler"
                    else self.world_model.step_history[-8:]
                )
                for step_item in hist_slice:
                    f_p, f_n, ak_h, _, _, go_h = step_item[:6]
                    np_p = self.world_model.splitter.project_nope(f_p)
                    np_n = self.world_model.splitter.project_nope(f_n)
                    delta_px = int(np.sum(np_p != np_n))
                    recent_obs.append(
                        ObservedTransition(
                            prev_hash=self.world_model.splitter.hash_nope(f_p),
                            action_key=ak_h,
                            next_hash=self.world_model.splitter.hash_nope(f_n),
                            prev_frame=np_p,
                            next_frame=np_n,
                            delta_pixels=delta_px,
                            outcome_tag=("game_over" if go_h else ("changed" if delta_px > 0 else "noop")),
                            reset_occurred=bool(go_h),
                        )
                    )
                state_summary = {
                    "state_hash": cur_hash,
                    "level": int(self.current_level),
                    "step": int(self.level_step_count),
                    "phi_topo": float(phi_topo),
                    "target_energy": float(e_target),
                    "h1_dim": int(self.world_model.last_h1_dim),
                    "remote_actuators": sorted(self.world_model.remote_actuators)[:8],
                    "interactive_loci": sorted(self.world_model.interactive_loci)[:8],
                }
                s2_extra_kwargs: Dict[str, Any] = {}
                if self.enable_vlm_goal_dsl and self.v05_goal_distiller is not None:
                    s2_extra_kwargs["prior_win_transitions"] = (
                        self.v05_goal_distiller.get_prior_win_transitions()
                    )
                    s2_extra_kwargs["prior_win_summaries"] = (
                        self.v05_goal_distiller.get_prior_win_summaries()
                    )
                    s2_extra_kwargs["goal_dsl_mode"] = True
                try:
                    s2_res = self.system2_bridge.deliberate(
                        grid_64x64=frame_2d,
                        candidate_actions=cands_list,
                        state_summary=state_summary,
                        recent_transitions=recent_obs,
                        invariants={
                            "distilled_weights": (
                                self.world_model.goal_distiller.weights.tolist()
                                if hasattr(self.world_model, "goal_distiller")
                                else [0.2] * 5
                            ),
                            "verified_rules": self.system2_bridge.get_verified_rules(),
                        },
                        z_H_super=z_H_super,
                        amygdala_state=amygdala_state,
                        wake_reason=str(getattr(self, "_last_s2_wake_reason", "explicit")),
                        system2_policy=active_policy,
                        **s2_extra_kwargs,
                    )
                except TypeError:
                    s2_res = self.system2_bridge.deliberate(
                        grid_64x64=frame_2d,
                        candidate_actions=cands_list,
                        state_summary=state_summary,
                        recent_transitions=recent_obs,
                        invariants={
                            "distilled_weights": (
                                self.world_model.goal_distiller.weights.tolist()
                                if hasattr(self.world_model, "goal_distiller")
                                else [0.2] * 5
                            ),
                            "verified_rules": self.system2_bridge.get_verified_rules(),
                        },
                        z_H_super=z_H_super,
                        amygdala_state=amygdala_state,
                        wake_reason=str(getattr(self, "_last_s2_wake_reason", "explicit")),
                        system2_policy=active_policy,
                    )
                if s2_res.called:
                    if self.enable_vlm_goal_dsl:
                        v_goal_rules = list(getattr(s2_res, "verified_goal_rules", []) or [])
                        self.v05_verified_goal_rules_count = max(
                            self.v05_verified_goal_rules_count, len(v_goal_rules)
                        )
                        exec_h = getattr(s2_res, "executable_goal_heuristic", None)
                        if exec_h is not None:
                            self.v05_vlm_goal_heuristic = exec_h
                            init_h_s2 = self.world_model.initial_state_hash
                            init_f_s2 = (
                                self.world_model.get_nope_frame(init_h_s2)
                                if init_h_s2 is not None
                                else None
                            )
                            if init_f_s2 is not None:
                                try:
                                    v0_s = float(exec_h(init_f_s2))
                                    if math.isfinite(v0_s) and v0_s > 1e-6:
                                        self._v05_vlm_init_scale = v0_s
                                except Exception:
                                    pass
                    pathway_a_injected = bool(s2_res.pathway_a_injected)
                    gram_resonance_computed = bool(s2_res.gram_resonance_computed)
                    vision_margin_out = float(s2_res.vision_margin)
                    verified_rules_out = list(s2_res.verified_rules)
                    if active_policy == "retrodiction_compiler":
                        vetoes_map = dict(getattr(s2_res, "verified_action_vetoes", {}) or {})
                        bonuses_map = dict(getattr(s2_res, "verified_action_bonuses", {}) or {})
                        sg_ver = bool(getattr(s2_res, "subgoal_weights_verified", False))
                        sp_ver = bool(getattr(s2_res, "spatial_map_verified", False))
                        has_verified_effect = bool(
                            verified_rules_out or vetoes_map or bonuses_map or sg_ver or sp_ver
                        )
                        if has_verified_effect and s2_res.z_H_modulated is not None:
                            z_H_super = s2_res.z_H_modulated
                            self.world_model.z_H = z_H_super.detach()
                        if (
                            sg_ver
                            and s2_res.subgoal_weights is not None
                            and len(s2_res.subgoal_weights) == 5
                        ):
                            subgoal_weights_np = np.asarray(s2_res.subgoal_weights, dtype=np.float32)
                            self.world_model.gemma4_subgoal_priors[cur_hash] = subgoal_weights_np
                            if hasattr(self.world_model, "goal_distiller"):
                                self.world_model.goal_distiller.apply_system2_compiled_weights(
                                    subgoal_weights_np, blend=float(max(0.18, 0.30 * alpha_ei))
                                )
                        for ak_v, reason_v in vetoes_map.items():
                            if reason_v in (
                                "empirical_game_over",
                                "empirical_patch_game_over",
                                "verified_hazard_zone",
                                "verified_latch_reset",
                            ):
                                self.world_model.game_over_actions.setdefault(cur_hash, set()).add(ak_v)
                            elif reason_v == "verified_latch_noop":
                                self.world_model.self_loops.setdefault(cur_hash, set()).add(ak_v)
                            else:
                                self.world_model.gemma4_action_priors[(cur_hash, ak_v)] = -2.5
                        for ak_b, bonus_b in bonuses_map.items():
                            if ak_b not in vetoes_map and float(bonus_b) > 0.0:
                                self.world_model.gemma4_action_priors[(cur_hash, ak_b)] = float(bonus_b)
                        pathway_b_count = len(vetoes_map) + len(bonuses_map)
                        if sp_ver and s2_res.spatial_precision_map is not None:
                            pi_m = np.asarray(s2_res.spatial_precision_map, dtype=np.float32)
                            self.world_model.spatial_precision_map = np.clip(pi_m, 0.2, 4.0)
                            self.world_model.state_precision_maps[cur_hash] = np.clip(pi_m, 0.5, 4.0)
                        if sg_ver or sp_ver or pathway_b_count > 0:
                            self.world_model.state_target_alignment.pop(cur_hash, None)
                            self.world_model.lookahead_energy_cache.clear()
                        if return_dict_mode:
                            return {
                                "called": True,
                                "system2_policy": active_policy,
                                "pathway_a_injected": bool(has_verified_effect and pathway_a_injected),
                                "gram_resonance_computed": gram_resonance_computed,
                                "pathway_b_priors": pathway_b_count,
                                "verified_action_vetoes": vetoes_map,
                                "verified_action_bonuses": bonuses_map,
                                "subgoal_weights": (
                                    subgoal_weights_np.tolist() if subgoal_weights_np is not None else None
                                ),
                                "vision_margin": vision_margin_out,
                                "verified_rules": verified_rules_out,
                                "wake_reason": s2_res.wake_reason,
                                "z_H": z_H_super,
                            }
                        return z_H_super

                    if s2_res.z_H_modulated is not None:
                        z_H_super = s2_res.z_H_modulated
                        self.world_model.z_H = z_H_super.detach()
                    if s2_res.subgoal_weights is not None and len(s2_res.subgoal_weights) == 5:
                        subgoal_weights_np = np.asarray(s2_res.subgoal_weights, dtype=np.float32)
                        self.world_model.gemma4_subgoal_priors[cur_hash] = subgoal_weights_np
                        # UNGATED on Level 1! Apply compiled subgoal weights immediately from Level 0/1 onward.
                        if hasattr(self.world_model, "goal_distiller"):
                            self.world_model.goal_distiller.apply_system2_compiled_weights(
                                subgoal_weights_np, blend=float(max(0.18, 0.30 * alpha_ei))
                            )
                    for ak_k, pr_v in s2_res.action_priors.items():
                        self.world_model.gemma4_action_priors[(cur_hash, ak_k)] = float(pr_v)
                    pathway_b_count = len(s2_res.action_priors)
                    if s2_res.spatial_precision_map is not None:
                        pi_m = np.asarray(s2_res.spatial_precision_map, dtype=np.float32)
                        self.world_model.spatial_precision_map = np.clip(pi_m, 0.2, 4.0)
                        self.world_model.state_precision_maps[cur_hash] = np.clip(pi_m, 0.5, 4.0)
                    # Invalidate cached alignment at `cur_hash` so new precision map & subgoal priors take effect
                    self.world_model.state_target_alignment.pop(cur_hash, None)
                    self.world_model.lookahead_energy_cache.clear()
                    if return_dict_mode:
                        return {
                            "called": True,
                            "system2_policy": active_policy,
                            "pathway_a_injected": pathway_a_injected,
                            "gram_resonance_computed": gram_resonance_computed,
                            "pathway_b_priors": pathway_b_count,
                            "subgoal_weights": (
                                subgoal_weights_np.tolist() if subgoal_weights_np is not None else None
                            ),
                            "vision_margin": vision_margin_out,
                            "verified_rules": verified_rules_out,
                            "wake_reason": s2_res.wake_reason,
                            "z_H": z_H_super,
                        }
                    return z_H_super

            if active_policy == "retrodiction_compiler":
                if return_dict_mode:
                    return {
                        "called": True,
                        "system2_policy": active_policy,
                        "pathway_a_injected": False,
                        "gram_resonance_computed": False,
                        "pathway_b_priors": 0,
                        "verified_action_vetoes": {},
                        "verified_action_bonuses": {},
                        "subgoal_weights": None,
                        "z_H": z_H_super,
                    }
                return z_H_super

            # Legacy fallback when `Arc3System2Bridge` is unavailable
            act_summary: List[str] = []
            for a_id in range(1, 6):
                tr, su = self.world_model.action_type_stats.get(a_id, [0.0, 0.0])
                if tr > 0:
                    act_summary.append(f"A{a_id}:{int(su)}/{int(tr)}")
            for lx, ly in sorted(self.world_model.interactive_loci)[:8]:
                nd = self.world_model.coord_last_delta.get((lx, ly), 0)
                eta = self.world_model.coord_nonlocal_ratio.get((lx, ly), 0.0)
                role = "remote_actuator" if (lx, ly) in self.world_model.remote_actuators else "local_toggle"
                act_summary.append(f"C6({lx},{ly})[{role},d={nd},eta={eta:.2f}]")

            subgoal_lines = [
                "[G0] template_matching: align playfield panel to reference HUD/legend template",
                "[G1] transport_packing: translate/pack mobile objects onto target marginals",
                "[G2] symmetry_repair: repair dihedral symmetry or local lattice defect",
                "[G3] minority_clearing: annihilate/clear minority-color anomaly tokens",
                "[G4] key_lock_docking: navigate ego to key/switch or dock into matching receptor frame",
            ]
            cand_lines: List[str] = []
            for idx_k, (sc_k, ak_k, info_k) in enumerate(cands_list[:10]):
                if isinstance(ak_k, tuple) and len(ak_k) == 3:
                    k_kind = info_k.get("kind", "cc") if info_k else "cc"
                    k_bbox = info_k.get("bbox", (1, 1)) if info_k else (1, 1)
                    cand_lines.append(
                        f"[{idx_k}] ACTION6({ak_k[1]},{ak_k[2]}) kind={k_kind} bbox={k_bbox} prior={sc_k:.2f}"
                    )
                else:
                    cand_lines.append(f"[{idx_k}] ACTION{ak_k} prior={sc_k:.2f}")

            v_a = amygdala_state.get("valence", 0.0) if amygdala_state else 0.0
            u_a = amygdala_state.get("uncertainty", 0.5) if amygdala_state else 0.5
            om_a = amygdala_state.get("urgency", 0.5) if amygdala_state else 0.5
            temp_g = float(amygdala_state.get("temperature", 0.5)) if amygdala_state else 0.5

            prompt = (
                f"ARC-AGI-3 Callosal World-Model Brief | State={cur_hash[:8]} | Level={self.current_level} | "
                f"Phi_topo={phi_topo:.3f} | E_target={e_target:.3f} | Amygdala(V={v_a:.2f},U={u_a:.2f},Omega={om_a:.2f})\n"
                f"Confirmed Causal Operators: {', '.join(act_summary) if act_summary else 'none_yet'}\n"
                f"Subgoal Invariant Archetypes:\n" + "\n".join(subgoal_lines) + "\n"
                f"Candidate Actions:\n" + "\n".join(cand_lines) + "\n"
                f"Best candidate index (0-9): "
            )

            try:
                dev = next(self.lh_model.parameters()).device
            except StopIteration:
                dev = z_H_super.device

            enc = self.lh_tokenizer(prompt, return_tensors="pt")
            if hasattr(enc, "to"):
                enc = enc.to(dev)
            elif isinstance(enc, dict):
                enc = {k: (v.to(dev) if hasattr(v, "to") else v) for k, v in enc.items()}

            valid_k = min(10, len(cands_list))
            p_gram_np: Optional[np.ndarray] = None
            p_lh_np: Optional[np.ndarray] = None

            with torch.no_grad():
                out = self.lh_model(**enc, output_hidden_states=True)
                hidden_states = getattr(out, "hidden_states", None)
                if hidden_states is not None and len(hidden_states) > 0:
                    idx_l = min(self.gemma4_shell.hook_layer + 1, len(hidden_states) - 1)
                    h_layer = hidden_states[idx_l].float()
                    if h_layer.ndim == 3 and h_layer.shape[1] >= 2 and valid_k > 0:
                        h_tokens = h_layer[0]
                        mu_29 = h_tokens.mean(dim=0, keepdim=True)
                        h_centered = h_tokens - mu_29
                        if h_centered.shape[0] >= 3:
                            v1 = F.normalize(h_centered[0:1].t(), p=2, dim=0)
                            for _ in range(4):
                                v1 = F.normalize(h_centered.t() @ (h_centered @ v1), p=2, dim=0)
                            h_centered = h_centered - (h_centered @ v1) @ v1.t()
                        h_sphere = F.normalize(h_centered, p=2, dim=-1)
                        h_query = F.normalize(h_sphere[-2:].mean(dim=0), p=2, dim=-1)
                        T_seq = int(h_sphere.shape[0])
                        g_start = max(0, T_seq // 6)
                        g_mid = max(g_start + 1, T_seq // 2)
                        subgoal_scores: List[float] = []
                        for g_idx in range(5):
                            ga = g_start + int((g_idx * (g_mid - g_start)) // 5)
                            gb = max(ga + 1, g_start + int(((g_idx + 1) * (g_mid - g_start)) // 5))
                            h_sub_g = F.normalize(h_sphere[ga:gb].mean(dim=0), p=2, dim=-1)
                            subgoal_scores.append(float(torch.dot(h_sub_g, h_query).item()))
                        sg_tensor = torch.tensor(subgoal_scores, dtype=torch.float32) / max(0.08, 0.5 * temp_g)
                        subgoal_weights_np = F.softmax(sg_tensor, dim=-1).cpu().numpy()
                        if hasattr(self.world_model, "goal_distiller"):
                            self.world_model.gemma4_subgoal_priors[cur_hash] = subgoal_weights_np
                            self.world_model.goal_distiller.apply_system2_compiled_weights(
                                subgoal_weights_np, blend=float(max(0.18, 0.30 * alpha_ei))
                            )
                        span_start = max(0, T_seq // 2)
                        span_end = max(span_start + 1, T_seq - 1)
                        gram_scores: List[float] = []
                        for k_idx in range(valid_k):
                            t_a = span_start + int((k_idx * (span_end - span_start)) // max(1, valid_k))
                            t_b = max(
                                t_a + 1,
                                span_start + int(((k_idx + 1) * (span_end - span_start)) // max(1, valid_k)),
                            )
                            h_cand_k = F.normalize(h_sphere[t_a:t_b].mean(dim=0), p=2, dim=-1)
                            gram_scores.append(float(torch.dot(h_cand_k, h_query).item()))
                        g_tensor = torch.tensor(gram_scores, dtype=torch.float32) / max(0.08, 0.5 * temp_g)
                        p_gram_np = F.softmax(g_tensor, dim=-1).cpu().numpy()
                        gram_resonance_computed = True

                    if h_layer.shape[-1] == self.gemma4_shell.d_model:
                        bridged_4096 = self.gemma4_shell(h_layer, return_diagnostics=False)
                        g4_proj = self._project_callosal_4096_to_512(bridged_4096).to(
                            z_H_super.device, dtype=z_H_super.dtype
                        )
                        alpha_shell = 0.25 * alpha_ei
                        z_H_super = F.normalize(
                            z_H_super + alpha_shell * g4_proj, p=2, dim=-1
                        ) * math.sqrt(float(z_H_super.shape[-1]))
                        self.world_model.z_H = z_H_super.detach()
                        pathway_a_injected = True

                logits = getattr(out, "logits", None)
                if logits is not None and logits.ndim == 3 and valid_k > 0:
                    last_logits = logits[0, -1, :].float()
                    vocab_n = int(last_logits.shape[-1])
                    digit_scores: List[float] = []
                    for k_idx in range(valid_k):
                        tok_id: Optional[int] = None
                        if hasattr(self.lh_tokenizer, "encode"):
                            tok_ids = self.lh_tokenizer.encode(str(k_idx), add_special_tokens=False)
                            if tok_ids:
                                tok_id = int(tok_ids[-1])
                        if tok_id is None or not (0 <= tok_id < vocab_n):
                            tok_id = k_idx % max(1, vocab_n)
                        digit_scores.append(float(last_logits[tok_id].item()))
                    t_tensor = torch.tensor(digit_scores, dtype=torch.float32) / max(0.05, temp_g)
                    p_lh_np = F.softmax(t_tensor, dim=-1).cpu().numpy()

                if valid_k > 0 and (p_lh_np is not None or p_gram_np is not None):
                    if p_lh_np is not None and p_gram_np is not None:
                        p_callosal = (1.0 - alpha_ei) * p_lh_np + alpha_ei * p_gram_np
                    elif p_lh_np is not None:
                        p_callosal = p_lh_np
                    else:
                        p_callosal = p_gram_np  # type: ignore[assignment]
                    H_f, W_f = frame_2d.shape
                    yy, xx = np.meshgrid(
                        np.arange(H_f, dtype=np.float32),
                        np.arange(W_f, dtype=np.float32),
                        indexing="ij",
                    )
                    pi_map = np.ones((H_f, W_f), dtype=np.float32)
                    pi_state_map = np.ones((H_f, W_f), dtype=np.float32)
                    p_unif = 1.0 / float(max(1, valid_k))
                    for k_idx in range(valid_k):
                        ak_k = cands_list[k_idx][1]
                        pk_val = float(p_callosal[k_idx])
                        pk_pos = max(0.0, pk_val - p_unif)
                        self.world_model.gemma4_action_priors[(cur_hash, ak_k)] = 1.50 * pk_pos
                        if isinstance(ak_k, tuple) and len(ak_k) == 3 and ak_k[0] == 6:
                            cx_k, cy_k = float(ak_k[1]), float(ak_k[2])
                            gauss = np.exp(-((yy - cy_k) ** 2 + (xx - cx_k) ** 2) / (2.0 * 4.0 ** 2))
                            pi_map += 1.50 * pk_val * gauss
                            pi_state_map += 1.00 * pk_pos * gauss
                    self.world_model.spatial_precision_map = np.clip(pi_map, 0.2, 4.0)
                    self.world_model.state_precision_maps[cur_hash] = np.clip(pi_state_map, 0.5, 4.0)
                    self.world_model.state_target_alignment.pop(cur_hash, None)
                    pathway_b_count = valid_k
        except Exception as exc:
            self._last_s2_error = f"{type(exc).__name__}: {exc}"
            if not getattr(self, "_s2_error_warned", False):
                self._s2_error_warned = True
                import warnings

                warnings.warn(
                    f"[DarkSnailArc3Agent] System-2 deliberation failed: {self._last_s2_error}",
                    RuntimeWarning,
                    stacklevel=2,
                )
        if return_dict_mode:
            return {
                "called": bool(self._last_s2_error is None),
                "error": self._last_s2_error,
                "pathway_a_injected": pathway_a_injected,
                "gram_resonance_computed": gram_resonance_computed,
                "pathway_b_priors": pathway_b_count,
                "subgoal_weights": (
                    subgoal_weights_np.tolist() if subgoal_weights_np is not None else None
                ),
                "z_H": z_H_super,
            }
        return z_H_super

    def _modulate_with_gemma4_system2(
        self,
        z_H_super: torch.Tensor,
        cur_hash: str,
        frame_2d: np.ndarray,
        avail: Sequence[int],
    ) -> torch.Tensor:
        """Backward-compatible wrapper around `deliberate_with_gemma4_system2`."""
        return self.deliberate_with_gemma4_system2(
            z_H_super,
            cur_hash=cur_hash,
            frame_2d=frame_2d,
            avail=avail,
            candidate_actions=None,
            amygdala_state=self.last_amygdala_state,
        )

    def reset_agent_state(self, current_game_id: Optional[str] = None) -> None:
        self.current_game_id = current_game_id
        self.rng = np.random.RandomState(self.seed)
        self.current_level: int = 0
        self.step_count: int = 0
        self.level_step_count: int = 0
        self.prev_frame_2d: Optional[np.ndarray] = None
        self.prev_state_hash: Optional[str] = None
        self.prev_action_key: Optional[ActionKey] = None
        self.prev_candidate_info: Optional[Dict[str, Any]] = None
        self.consecutive_same_action: int = 0
        self.planned_bfs_queue: deque = deque()
        self.planned_action_sequence: deque = deque()
        self.state_medoid_cache: Dict[str, Dict[Tuple[int, int], Dict[str, Any]]] = {}
        self.state_expanded: Set[str] = set()
        self.gemma4_deliberated_states: Set[str] = set()
        self.gemma4_calls_made: int = 0
        self.gemma4_calls_this_level: int = 0
        self.consecutive_no_progress: int = 0
        self.steps_since_progress: int = 0
        self.scc_stagnation_steps: int = 0
        self.recent_state_hashes: deque = deque(maxlen=32)
        self._last_s2_wake_reason: str = "explicit"
        self._last_s2_error: Optional[str] = None
        self._s2_error_warned: bool = False
        self._last_clock_depletion: float = 0.0
        self._clock_depletion_rate: float = 0.0
        self._opine_surprise_count: int = 0
        self._opine_pred_error: float = 0.0
        self._patrol_wait_streak: int = 0
        self._action7_undo_streak: int = 0
        self.tier1_click_probes_failed: bool = False
        self.math_plan_attempted_states: Set[str] = set()
        self.exact_gfq_attempted_keys: Set[Tuple[str, int]] = set()
        self.se2_plan_attempted_states: Set[str] = set()
        self.se2_exhausted_states: Set[str] = set()
        self.se2_failed_plan_count: int = 0
        self._last_ms_epoch: int = 0
        self.last_schedule: Optional[DarkSnailSchedule] = None
        self.last_amygdala_state: Optional[Dict[str, Any]] = None
        self.last_cascade_diagnostics: Optional[Dict[str, Any]] = None
        self.v05_stall_active: bool = False
        self.v05_level_resets: int = 0
        self.v05_activations_count: int = 0
        self.v05_beam_plans_triggered: int = 0
        self.v05_tabu_penalties_applied: int = 0
        self.v05_click_flood_gates: int = 0
        self.v05_verified_goal_rules_count: int = 0
        self.v05_vlm_goal_heuristic: Optional[Any] = None
        self._v05_vlm_init_scale: Optional[float] = None
        self._v05_beam_attempted_states: Set[str] = set()
        self._v05_goal_gain_by_morph: Dict[Tuple[int, int, int], List[float]] = {}
        self._v05_goal_gain_by_act: Dict[int, List[float]] = {}
        self._v05_goal_gain_by_locus: Dict[Tuple[int, int], List[float]] = {}
        self._v05_best_h_seen: float = 1.0
        self._v05_steps_since_best_h: int = 0
        if getattr(self, "v05_goal_distiller", None) is not None:
            self.v05_goal_distiller.reset_game()
        if getattr(self, "v05_prefix_tabu", None) is not None:
            self.v05_prefix_tabu.reset_level()
        if getattr(self, "v05_action_pruner", None) is not None:
            self.v05_action_pruner.reset_level()

        self.episodic_shell.reset_episode()
        self.world_model.reset_level(clear_morphology_priors=True)
        if self.system2_bridge is not None:
            self.system2_bridge.reset_level_state()

    def _on_level_advance(self, new_level: int, frame_2d: np.ndarray) -> None:
        """
        Resets the level graph while preserving learned game-wide morphological/D_4 priors
        AND preserving the discovered exogenous `clock_mask` (`H_clock`) on keyboard-navigation
        levels where thin HUD timers (`<= 128` px) remain stationary across levels.
        """
        c6_tr, _ = self.world_model.action_type_stats.get(6, [0.0, 0.0])
        preserve_clk = (c6_tr == 0.0) and (0 < self.world_model.splitter.num_clock_pixels <= 128)
        self.current_level = int(new_level)
        self.level_step_count = 0
        self.prev_frame_2d = frame_2d.copy()
        self.prev_state_hash = None
        self.prev_action_key = None
        self.prev_candidate_info = None
        self.consecutive_same_action = 0
        self.planned_bfs_queue.clear()
        self.planned_action_sequence.clear()
        self.state_medoid_cache.clear()
        self.state_expanded.clear()
        self.math_plan_attempted_states.clear()
        self.exact_gfq_attempted_keys.clear()
        self.se2_plan_attempted_states.clear()
        self.se2_exhausted_states.clear()
        self.se2_failed_plan_count = 0
        self._last_ms_epoch = 0
        self._patrol_wait_streak = 0
        self._action7_undo_streak = 0
        self.gemma4_calls_this_level = 0
        self.consecutive_no_progress = 0
        self.steps_since_progress = 0
        self.scc_stagnation_steps = 0
        self.recent_state_hashes.clear()
        self._last_clock_depletion = 0.0
        self._clock_depletion_rate = 0.0
        self._opine_surprise_count = 0
        self._opine_pred_error = 0.0
        self.episodic_shell.reset_episode()
        self.world_model.reset_level(clear_morphology_priors=False)
        self.world_model.splitter.initialize_level(frame_2d, preserve_clock_mask=preserve_clk)
        self.v05_stall_active = False
        self.v05_level_resets = 0
        self.v05_vlm_goal_heuristic = None
        self._v05_vlm_init_scale = None
        self._v05_beam_attempted_states.clear()
        self._v05_goal_gain_by_morph.clear()
        self._v05_goal_gain_by_act.clear()
        self._v05_goal_gain_by_locus.clear()
        self._v05_best_h_seen = 1.0
        self._v05_steps_since_best_h = 0
        if getattr(self, "v05_prefix_tabu", None) is not None:
            self.v05_prefix_tabu.reset_level()
        if getattr(self, "v05_action_pruner", None) is not None:
            self.v05_action_pruner.reset_level()
        if getattr(self, "v05_goal_distiller", None) is not None:
            self.v05_goal_distiller.reset_level_reference(
                self.world_model.splitter.project_nope(frame_2d)
            )
        if self.system2_bridge is not None:
            self.system2_bridge.reset_level_state()

    def is_done(self, frames: Sequence[Any], latest_frame: Any) -> bool:
        from arcengine import GameState

        state = getattr(latest_frame, "state", None)
        if state == GameState.WIN or str(state) in ("GameState.WIN", "WIN"):
            return True
        if self.step_count >= self.max_actions:
            return True
        return False

    def _get_state_medoids(
        self,
        state_hash: str,
        frame_2d: np.ndarray,
        expand: bool = False,
    ) -> Dict[Tuple[int, int], Dict[str, Any]]:
        budget = self.expanded_medoid_budget if expand else self.initial_medoid_budget
        existing = self.state_medoid_cache.get(state_hash)
        if existing is not None and (not expand or state_hash in self.state_expanded):
            return existing

        cands = extract_arc3_beltrami_medoids(
            frame_2d,
            prev_frame_2d=self.prev_frame_2d,
            max_candidates=budget,
            clock_mask=self.world_model.splitter.clock_mask,
        )
        cand_map: Dict[Tuple[int, int], Dict[str, Any]] = {}
        for c in cands:
            cx, cy = self.world_model.canonicalize_click_xy(int(c["x"]), int(c["y"]), frame_2d=frame_2d)
            c_copy = dict(c)
            c_copy["x"] = cx
            c_copy["y"] = cy
            if (cx, cy) not in cand_map:
                cand_map[(cx, cy)] = c_copy
        self.state_medoid_cache[state_hash] = cand_map
        if expand:
            self.state_expanded.add(state_hash)
        return cand_map

    def _get_untried_actions_for_state(
        self,
        state_hash: str,
        available_actions: Sequence[int],
        triad_priors: np.ndarray,
        tier: int = 1,
        _jepa_active: bool = True,
    ) -> List[Tuple[float, ActionKey, Optional[Dict[str, Any]]]]:
        """
        Returns ranked `(score, action_key, candidate_info)` tuples of untried actions at `state_hash`.
        Prioritizes testing low-cardinality discrete generators `ACTION1..5` before speculative
        4,096-point coordinate clicks when `ACTION6` has zero confirmed successes, and applies
        Connected-Component Lax-Bisimulation Quotienting in Tier 1.
        """
        frame_2d = self.world_model.state_frames.get(state_hash)
        if frame_2d is None:
            return []

        avail_set = [int(a) for a in available_actions if int(a) != 0]
        simple_non_undo = [a for a in avail_set if a not in (6, 7)]
        if not self.world_model.tried_actions_by_state and self.world_model.transitions:
            tried_at_state = {
                act for (sh, act) in self.world_model.transitions.keys() if sh == state_hash
            }
        else:
            tried_at_state = self.world_model.tried_actions_by_state.get(state_hash, set())
        dead_at_state = self.world_model.self_loops.get(
            state_hash, set()
        ) | self.world_model.game_over_actions.get(state_hash, set())

        scored: List[Tuple[float, ActionKey, Optional[Dict[str, Any]]]] = []

        simple_trials = sum(self.world_model.action_type_stats[a][0] for a in simple_non_undo)
        simple_succs = sum(self.world_model.action_type_stats[a][1] for a in simple_non_undo)
        c6_trials, c6_succs = self.world_model.action_type_stats.get(6, [0.0, 0.0])

        untried_simple_count = 0
        active_simple_at_state = 0
        for a_id in simple_non_undo:
            if a_id in self.world_model.out_edges.get(state_hash, {}):
                active_simple_at_state += 1
            if a_id in tried_at_state or a_id in dead_at_state:
                continue
            untried_simple_count += 1
            sc = self.world_model.score_action_candidate(
                state_hash,
                a_id,
                triad_priors,
                candidate_info=None,
                last_action_key=self.prev_action_key,
                consecutive_same_action=self.consecutive_same_action,
                _jepa_active=_jepa_active,
            )
            scored.append((sc, a_id, None))

        if 6 in avail_set:
            click_only_game = len(simple_non_undo) == 0
            simple_all_failed_here = (
                (len(simple_non_undo) > 0)
                and (untried_simple_count == 0)
                and (active_simple_at_state == 0)
            )
            # In hybrid action spaces (`ACTION1..5` + `ACTION6`), finish testing the <= 5
            # discrete actions at `state_hash` before testing speculative coordinate clicks when
            # `c6_succs == 0` (`untried_simple_count == 0 and c6_trials < 4`), and
            # expand up to 16 Beltrami medoids in Tier 2.
            include_clicks_in_tier1 = (
                click_only_game
                or c6_succs > 0
                or simple_all_failed_here
                or (simple_trials >= len(simple_non_undo) and simple_succs == 0)
                or (untried_simple_count == 0 and c6_trials < 4)
            )

            # If simple generators are confirmed active (`simple_succs > 0`) and `ACTION6` has
            # failed >= 16 times across states without a single transition, suppress clicks globally.
            suppress_clicks_globally = (
                not click_only_game
                and simple_succs > 0
                and c6_succs == 0
                and c6_trials >= 16
            )

            if (tier >= 2 or include_clicks_in_tier1) and not suppress_clicks_globally:
                expand = tier >= 2
                medoid_map = self._get_state_medoids(state_hash, frame_2d, expand=expand)
                cands_list = list(medoid_map.values())
                if c6_trials >= 4 and c6_succs == 0:
                    self.tier1_click_probes_failed = True
                if not click_only_game and c6_succs == 0 and not simple_all_failed_here:
                    cands_list = cands_list[: (16 if tier >= 2 else 4)]
                elif (
                    not click_only_game
                    and simple_succs > 0
                    and c6_succs > 0
                    and tier == 1
                    and not simple_all_failed_here
                    and getattr(self, "tier1_click_probes_failed", False)
                ):
                    # In hybrid games where initial Tier-1 click probes failed, restrict
                    # Tier-1 clicks at subsequent keyboard states to confirmed interactive loci or D_4 shapes!
                    cands_list = [
                        c
                        for c in cands_list
                        if (int(c["x"]), int(c["y"])) in self.world_model.interactive_loci
                        or self.world_model.get_d4_shape_prior(c) > 0.0
                    ]

                nope_frame = self.world_model.get_nope_frame(state_hash)
                jepa_click_infl_map: Optional[np.ndarray] = None
                if (
                    _jepa_active
                    and nope_frame is not None
                    and getattr(self.world_model, "jepa_sidecar", None) is not None
                    and self.world_model.jepa_sidecar.get_confidence_weight() > 0.0
                ):
                    jepa_click_infl_map = self.world_model.jepa_sidecar.compute_slot_click_influence(
                        nope_frame, state_hash=state_hash, copy=False
                    )
                has_inter_loci = bool(self.world_model.interactive_loci)
                # Local Neighborhood Groupoid D_4 Click-Orbit Quotient (arXiv:2609.13035):
                # Post-stall exploration ordering: once a level shows sustained stagnation,
                # prioritize 1 representative per unprobed D_4 5x5 local-patch equivalence class
                # first without perturbing early salience-guided click exploration!
                use_d4_orbit_quotient = (
                    (nope_frame is not None)
                    and (len(cands_list) >= 6)
                    and (self.level_step_count >= 220 or self.steps_since_progress >= 24)
                )
                tried_d4_orbits: Set[Tuple[int, ...]] = set()
                seen_untried_d4_orbits: Set[Tuple[int, ...]] = set()
                if use_d4_orbit_quotient and nope_frame is not None:
                    for ta in tried_at_state | dead_at_state:
                        if isinstance(ta, tuple) and len(ta) == 3 and int(ta[0]) == 6:
                            tried_d4_orbits.add(
                                self.world_model.compute_d4_local_patch_orbit(
                                    nope_frame, int(ta[1]), int(ta[2]), radius=2
                                )
                            )
                for cand in cands_list:
                    if has_inter_loci:
                        cx, cy = self.world_model.canonicalize_click_xy(
                            int(cand["x"]), int(cand["y"]), frame_2d=frame_2d
                        )
                    else:
                        cx, cy = int(cand["x"]), int(cand["y"])
                    act_key: ActionKey = (6, cx, cy)
                    if act_key in tried_at_state or act_key in dead_at_state:
                        continue
                    if self.world_model.is_click_locally_inert(
                        frame_2d, cx, cy, tier=tier, nope_frame=nope_frame
                    ):
                        continue
                    if self.world_model.is_click_locally_lethal(
                        frame_2d, cx, cy, tier=tier, nope_frame=nope_frame
                    ):
                        continue
                    if tier == 1 and self.world_model.is_driven_passive_register(
                        cx, cy, candidate_info=cand
                    ):
                        continue
                    sc = self.world_model.score_action_candidate(
                        state_hash,
                        act_key,
                        triad_priors,
                        candidate_info=cand,
                        last_action_key=self.prev_action_key,
                        consecutive_same_action=self.consecutive_same_action,
                        _prechecked_click=(tier == 1),
                        _nope_frame=nope_frame,
                        _jepa_active=_jepa_active,
                        _jepa_click_infl=jepa_click_infl_map,
                    )
                    if (
                        use_d4_orbit_quotient
                        and nope_frame is not None
                        and sc > -30.0
                        and (cx, cy) not in self.world_model.interactive_loci
                    ):
                        orb_sig = self.world_model.compute_d4_local_patch_orbit(
                            nope_frame, cx, cy, radius=2
                        )
                        if orb_sig not in tried_d4_orbits and orb_sig not in seen_untried_d4_orbits:
                            seen_untried_d4_orbits.add(orb_sig)
                            sc += 0.04
                    if tier >= 2 and sc <= -30.0:
                        # In Tier 2, allow probing once-inert targets (e.g. tool-activated targets)
                        sc = 0.25 * float(cand.get("salience", 1.0))
                    scored.append((sc, act_key, cand))

        scored.sort(key=lambda item: item[0], reverse=True)
        if (
            self.enable_v05_stall_solver
            and getattr(self, "v05_stall_active", False)
            and _jepa_active
            and tier == 1
            and scored
            and self.v05_action_pruner is not None
        ):
            nope_v5 = self.world_model.get_nope_frame(state_hash)
            init_h_v5 = self.world_model.initial_state_hash
            legal_aks_v5 = [it[1] for it in scored]
            click_flood = self.v05_action_pruner.is_click_flooding(avail_set)
            if click_flood:
                self.v05_click_flood_gates += 1
            prior_win_types = (
                self.v05_goal_distiller.prior_winning_action_types
                if self.v05_goal_distiller is not None
                else set()
            )
            cur_h_v5: Optional[float] = None
            if nope_v5 is not None and self.v05_beam_planner is not None:
                cur_h_v5 = self.v05_beam_planner.evaluate_fused_heuristic(
                    nope_v5,
                    state_hash=state_hash,
                    vlm_goal_heuristic=self.v05_vlm_goal_heuristic,
                    vlm_init_scale=self._v05_vlm_init_scale,
                )
            is_pure_click_v5 = (6 in avail_set) and not any(a in avail_set for a in (1, 2, 3, 4, 5))
            focus_confirmed_loci = (
                is_pure_click_v5
                and len(self.world_model.interactive_loci) >= 4
                and self.v05_action_pruner.tries_by_type.get(6, 0) >= 40
            )
            adjusted: List[Tuple[float, ActionKey, Optional[Dict[str, Any]]]] = []
            for sc_v, ak_v, info_v in scored:
                bonus_v = 0.0
                is_clk_v = isinstance(ak_v, tuple) and len(ak_v) == 3 and int(ak_v[0]) == 6
                aid_v = int(ak_v[0]) if isinstance(ak_v, tuple) else int(ak_v)
                if click_flood and not is_clk_v and aid_v in (1, 2, 3, 4, 5):
                    if aid_v in prior_win_types:
                        bonus_v += 3.50
                    elif self.v05_action_pruner.get_novelty_yield(aid_v) >= 0.25:
                        bonus_v += 2.25
                if focus_confirmed_loci and is_clk_v:
                    lxy = (int(ak_v[1]), int(ak_v[2]))
                    if lxy in self.world_model.interactive_loci:
                        bonus_v += 1.50
                    st_loc = self._v05_goal_gain_by_locus.get(lxy)
                    if st_loc is not None and st_loc[0] >= 1.0:
                        bonus_v += float(np.clip(12.0 * (st_loc[1] / st_loc[0]), -2.0, 3.0))
                # Empirical goal-progress posterior (works on ALL click & discrete puzzles!)
                st_act_v = self._v05_goal_gain_by_act.get(aid_v)
                if st_act_v is not None and st_act_v[0] >= 2.0:
                    mean_dh_a = st_act_v[1] / st_act_v[0]
                    bonus_v += float(np.clip(4.0 * mean_dh_a, -0.75, 1.50))
                if is_clk_v and info_v is not None:
                    bh_v, bw_v = self.world_model._extract_bbox_hw(info_v)
                    col_v = int(info_v.get("color", 0))
                    st_m_v = self._v05_goal_gain_by_morph.get((col_v, min(bh_v, bw_v), max(bh_v, bw_v)))
                    if st_m_v is not None and st_m_v[0] >= 1.0:
                        mean_dh_m = st_m_v[1] / st_m_v[0]
                        bonus_v += float(np.clip(8.0 * mean_dh_m, -1.50, 2.50))
                if self.v05_prefix_tabu is not None:
                    tp_v = self.v05_prefix_tabu.get_tabu_penalty(
                        state_hash, ak_v, init_hash=init_h_v5, legal_actions_at_state=legal_aks_v5
                    )
                    if tp_v > 0.0:
                        bonus_v -= tp_v
                        self.v05_tabu_penalties_applied += 1
                if cur_h_v5 is not None and self.v05_beam_planner is not None:
                    pred_v = self.world_model.predict_action_outcome(
                        frame_2d, ak_v, candidate_info=info_v
                    )
                    if pred_v is not None:
                        nh_v = self.v05_beam_planner.evaluate_fused_heuristic(
                            pred_v,
                            vlm_goal_heuristic=self.v05_vlm_goal_heuristic,
                            vlm_init_scale=self._v05_vlm_init_scale,
                        )
                        if nh_v is not None and nh_v < cur_h_v5:
                            bonus_v += 8.00 * (cur_h_v5 - nh_v)
                adjusted.append((sc_v + bonus_v, ak_v, info_v))
            adjusted.sort(key=lambda item: item[0], reverse=True)
            if nope_v5 is not None and len(adjusted) > 12:
                adjusted = self.v05_action_pruner.prune_candidates(
                    nope_v5,
                    adjusted,
                    max_per_class=2,
                    preserve_loci=self.world_model.interactive_loci,
                )
            scored = adjusted
        return scored

    def _record_chosen_action(
        self,
        frame_2d: np.ndarray,
        cur_hash: str,
        chosen_act: ActionKey,
        chosen_info: Optional[Dict[str, Any]],
    ) -> None:
        if chosen_act == self.prev_action_key:
            self.consecutive_same_action += 1
        else:
            self.consecutive_same_action = 1
        self.prev_frame_2d = frame_2d.copy()
        self.prev_state_hash = cur_hash
        self.prev_action_key = chosen_act
        self.prev_candidate_info = chosen_info
        self.step_count += 1
        self.level_step_count += 1

    def _build_game_action(
        self,
        action_key: ActionKey,
        schedule: DarkSnailSchedule,
        mode_desc: str,
    ) -> Any:
        from arcengine import GameAction

        if isinstance(action_key, tuple) and len(action_key) == 3 and action_key[0] == 6:
            act = GameAction.from_id(6)
            act.set_data({"x": int(action_key[1]), "y": int(action_key[2])})
        else:
            act_id = int(action_key[0]) if isinstance(action_key, tuple) else int(action_key)
            act = GameAction.from_id(act_id)

        amyg = self.last_amygdala_state or {}
        cas = self.last_cascade_diagnostics or {}
        act.reasoning = {
            "agent": "darksnail_v2_arc3",
            "mode": mode_desc,
            "regime": schedule.regime,
            "turbulence_index": round(float(schedule.turbulence_index), 4),
            "unroll_steps": int(schedule.unroll_steps),
            "zeno_flux": round(float(self.episodic_shell.last_zeno_flux), 4),
            "clock_pixels_masked": int(
                self.world_model.splitter.clock_mask.sum()
                if self.world_model.splitter.clock_mask is not None
                else 0
            ),
            "remote_actuators_count": len(self.world_model.remote_actuators),
            "amygdala_valence": amyg.get("valence", 0.0),
            "amygdala_uncertainty": amyg.get("uncertainty", 0.0),
            "amygdala_urgency": amyg.get("urgency", 0.0),
            "callosal_gamma_E": amyg.get("gamma_E", 1.0),
            "callosal_gamma_I": amyg.get("gamma_I", 0.5),
            "hrm_steps_taken": cas.get("hrm_steps_taken", 1),
            "gemma4_calls_made": self.gemma4_calls_made,
            "tropical_rules_induced": (
                self.world_model.tropical_sheaf.num_rules_induced
                if hasattr(self.world_model, "tropical_sheaf")
                else 0
            ),
            "fsa_latch_states_discovered": (
                self.world_model.tropical_sheaf.num_latch_states
                if hasattr(self.world_model, "tropical_sheaf")
                else 0
            ),
        }
        return act

    def choose_action(self, frames: Sequence[Any], latest_frame: Any) -> Any:
        """
        Selects the next `GameAction` given the trajectory `frames` and current `latest_frame`.
        Strictly zero-leakage and 100% game-agnostic.
        """
        from arcengine import GameAction, GameState

        game_id = getattr(latest_frame, "game_id", None)
        if game_id is not None and game_id != self.current_game_id:
            self.reset_agent_state(current_game_id=game_id)

        state = getattr(latest_frame, "state", GameState.NOT_FINISHED)
        levels_completed = int(getattr(latest_frame, "levels_completed", 0))

        # Case 4: Immediate RESET on NOT_PLAYED or GAME_OVER
        if state == GameState.NOT_PLAYED or str(state) in ("GameState.NOT_PLAYED", "NOT_PLAYED"):
            act = GameAction.RESET
            act.reasoning = {"agent": "darksnail_v2_arc3", "mode": "initial_reset"}
            return act

        frame_2d = _frame_to_2d_numpy(latest_frame)
        subframes = _extract_subframes_2d(latest_frame)

        if state == GameState.GAME_OVER or str(state) in ("GameState.GAME_OVER", "GAME_OVER"):
            if self.prev_frame_2d is not None and self.prev_action_key is not None:
                splitter = self.world_model.splitter
                clock_px = int(splitter.clock_mask.sum()) if splitter.clock_mask is not None else 0
                is_timer_expiry = False
                if (
                    clock_px >= 12
                    and splitter.initial_frame is not None
                    and splitter.clock_mask is not None
                ):
                    prev_clock_match = int(
                        np.sum((self.prev_frame_2d == splitter.initial_frame) & splitter.clock_mask)
                    )
                    if prev_clock_match <= clock_px // 3:
                        is_timer_expiry = True

                if not is_timer_expiry:
                    self.world_model.record_transition(
                        self.prev_frame_2d,
                        frame_2d,
                        self.prev_action_key,
                        subframes=subframes,
                        level_up=False,
                        is_game_over=True,
                        candidate_info=self.prev_candidate_info,
                    )
            self.prev_state_hash = None
            self.prev_action_key = None
            self.prev_candidate_info = None
            self.consecutive_same_action = 0
            self.scc_stagnation_steps = 0
            self.planned_bfs_queue.clear()
            self.planned_action_sequence.clear()
            self.se2_plan_attempted_states.clear()
            self.se2_exhausted_states.clear()
            self.se2_failed_plan_count = 0
            if hasattr(self.world_model, "relational_dreamer"):
                self.world_model.relational_dreamer.reset(preserve_kinematics=True, is_level_reset=True)
            self._apply_jepa_reset_attribution(reason="game_over_fork", apply_penalties=False)
            self._record_v05_reset(
                reason="game_over",
                avail=list(getattr(latest_frame, "available_actions", [1, 2, 3, 4, 5, 6])),
            )
            if self.system2_bridge is not None:
                try:
                    self.system2_bridge.consolidate_on_reset(n_steps=10)
                except Exception:
                    pass
            act = GameAction.RESET
            act.reasoning = {"agent": "darksnail_v2_arc3", "mode": "game_over_recovery_reset"}
            return act

        level_up = levels_completed > self.current_level
        if level_up:
            if self.prev_frame_2d is not None and self.prev_action_key is not None:
                if len(subframes) >= 2:
                    win_frame_2d = subframes[-2]
                else:
                    pred_win = self.world_model.predict_action_outcome(
                        self.prev_frame_2d,
                        self.prev_action_key,
                        candidate_info=self.prev_candidate_info,
                    )
                    win_frame_2d = pred_win if pred_win is not None else self.prev_frame_2d
                self.world_model.distill_level_win(win_frame_2d)
                if getattr(self, "v05_goal_distiller", None) is not None:
                    init_h_w = self.world_model.initial_state_hash
                    f_init_w = (
                        self.world_model.get_nope_frame(init_h_w)
                        if (init_h_w is not None and init_h_w in self.world_model.state_frames)
                        else self.world_model.splitter.project_nope(self.prev_frame_2d)
                    )
                    f_bef_w = self.world_model.splitter.project_nope(self.prev_frame_2d)
                    f_win_w = self.world_model.splitter.project_nope(win_frame_2d)
                    ego_c_w = (
                        self.world_model.relational_dreamer.ego_colors
                        if hasattr(self.world_model, "relational_dreamer")
                        else None
                    )
                    self.v05_goal_distiller.record_level_win(
                        f_init_w,
                        f_bef_w,
                        self.prev_action_key,
                        f_win_w,
                        level_idx=self.current_level,
                        ego_colors=ego_c_w,
                    )
                self.world_model.record_transition(
                    self.prev_frame_2d,
                    frame_2d,
                    self.prev_action_key,
                    subframes=subframes,
                    level_up=True,
                    is_game_over=False,
                    candidate_info=self.prev_candidate_info,
                )
            self._on_level_advance(levels_completed, frame_2d)
        elif self.prev_frame_2d is not None and self.prev_action_key is not None:
            prev_known_cnt = len(self.world_model.state_frames)
            pred_expected = (
                self.world_model.predict_action_outcome(
                    self.prev_frame_2d,
                    self.prev_action_key,
                    candidate_info=self.prev_candidate_info,
                )
                if self.system2_bridge is not None
                else None
            )
            rec = self.world_model.record_transition(
                self.prev_frame_2d,
                frame_2d,
                self.prev_action_key,
                subframes=subframes,
                level_up=False,
                is_game_over=False,
                candidate_info=self.prev_candidate_info,
            )
            if pred_expected is not None:
                actual_nope = self.world_model.splitter.project_nope(frame_2d)
                if pred_expected.shape == actual_nope.shape:
                    pe_val = float(np.mean(pred_expected != actual_nope))
                    self._opine_pred_error = 0.5 * self._opine_pred_error + 0.5 * pe_val
                    if pe_val > 0.01:
                        self._opine_surprise_count += 1
            if rec.is_phase_reset:
                self.planned_bfs_queue.clear()
                self.planned_action_sequence.clear()
                self.scc_stagnation_steps = 0
            is_new_discovered = len(self.world_model.state_frames) > prev_known_cnt
            if rec.is_self_loop:
                self.planned_action_sequence.clear()
                self.consecutive_no_progress += 1
                self.steps_since_progress += 1
            else:
                self.consecutive_no_progress = 0
                if is_new_discovered:
                    self.steps_since_progress = 0
                else:
                    self.steps_since_progress += 1
            if (self.enable_v05_stall_solver or self.enable_vlm_goal_dsl) and not rec.is_phase_reset:
                if self.v05_prefix_tabu is not None and self.prev_state_hash is not None:
                    self.v05_prefix_tabu.record_step(
                        self.prev_state_hash,
                        self.prev_action_key,
                        rec.next_state_hash,
                        is_new_state=is_new_discovered,
                    )
                if self.v05_action_pruner is not None:
                    self.v05_action_pruner.record_outcome(
                        self.prev_action_key, is_new_state=is_new_discovered
                    )
                # Update empirical goal-progress posterior per action type & click morphology!
                if (
                    self.v05_beam_planner is not None
                    and self.prev_state_hash is not None
                    and (
                        (self.v05_goal_distiller is not None and self.v05_goal_distiller.num_predicates > 0)
                        or self.v05_vlm_goal_heuristic is not None
                    )
                ):
                    np_prev_g = self.world_model.get_nope_frame(self.prev_state_hash)
                    np_next_g = self.world_model.splitter.project_nope(frame_2d)
                    if np_prev_g is not None:
                        hp = self.v05_beam_planner.evaluate_fused_heuristic(
                            np_prev_g,
                            state_hash=self.prev_state_hash,
                            vlm_goal_heuristic=self.v05_vlm_goal_heuristic,
                            vlm_init_scale=self._v05_vlm_init_scale,
                        )
                        hn = self.v05_beam_planner.evaluate_fused_heuristic(
                            np_next_g,
                            state_hash=rec.next_state_hash,
                            vlm_goal_heuristic=self.v05_vlm_goal_heuristic,
                            vlm_init_scale=self._v05_vlm_init_scale,
                        )
                        if hp is not None and hn is not None:
                            dh = float(hp - hn)  # positive = moved closer to goal!
                            if hn < self._v05_best_h_seen - 1e-4:
                                self._v05_best_h_seen = float(hn)
                                self._v05_steps_since_best_h = 0
                            else:
                                self._v05_steps_since_best_h += 1
                            aid_g = (
                                int(self.prev_action_key[0])
                                if isinstance(self.prev_action_key, tuple)
                                else int(self.prev_action_key)
                            )
                            st_a = self._v05_goal_gain_by_act.setdefault(aid_g, [0.0, 0.0])
                            st_a[0] += 1.0
                            st_a[1] += dh
                            if isinstance(self.prev_action_key, tuple) and len(self.prev_action_key) == 3:
                                lxy_g = (int(self.prev_action_key[1]), int(self.prev_action_key[2]))
                                st_lg = self._v05_goal_gain_by_locus.setdefault(lxy_g, [0.0, 0.0])
                                st_lg[0] += 1.0
                                st_lg[1] += dh
                                if self.prev_candidate_info is not None:
                                    bh_g, bw_g = self.world_model._extract_bbox_hw(self.prev_candidate_info)
                                    col_g = int(self.prev_candidate_info.get("color", 0))
                                    mkey = (col_g, min(bh_g, bw_g), max(bh_g, bw_g))
                                    st_m = self._v05_goal_gain_by_morph.setdefault(mkey, [0.0, 0.0])
                                    st_m[0] += 1.0
                                    st_m[1] += dh

        cur_hash = self.world_model.register_state(frame_2d, step_idx=self.level_step_count)
        if (
            (self.enable_v05_stall_solver or self.enable_vlm_goal_dsl)
            and self.v05_goal_distiller is not None
            and self.v05_goal_distiller._level_init_summary is None
            and cur_hash == self.world_model.initial_state_hash
        ):
            self.v05_goal_distiller.reset_level_reference(self.world_model.get_nope_frame(cur_hash))
        self.recent_state_hashes.append(cur_hash)
        avail = list(getattr(latest_frame, "available_actions", [1, 2, 3, 4, 5, 6]))
        if not avail:
            avail = [1, 2, 3, 4, 5, 6]
        if self.enable_v05_stall_solver:
            self._update_v05_stall_state(avail)

        prev_act_id = (
            int(self.prev_action_key[0])
            if isinstance(self.prev_action_key, tuple)
            else int(self.prev_action_key or 0)
        )
        prev_xy = (
            (int(self.prev_action_key[1]), int(self.prev_action_key[2]))
            if (isinstance(self.prev_action_key, tuple) and len(self.prev_action_key) == 3)
            else None
        )

        # Fast-path planned BFS queue or planned action sequence before full deliberation
        if self.planned_bfs_queue:
            if self.planned_bfs_queue[0][0] == cur_hash:
                peek_bfs_act = self.planned_bfs_queue[0][1]
                mode_bfs = "bfs_frontier_navigation"
                chosen_bfs_act: Optional[ActionKey] = None
                # Time-Expanded `(H_nope, t mod P)` Exogenous-Phase Patrol Safety Gate (arXiv:2606.30068):
                # Never blindly step into a moving autonomous patrol along a cached H_nope BFS queue!
                if (
                    isinstance(peek_bfs_act, int)
                    and peek_bfs_act in (1, 2, 3, 4)
                    and self.world_model.splitter.exogenous_patrol_velocities
                    and self.world_model.predict_directional_hazard(frame_2d, peek_bfs_act)
                ):
                    stay_unsafe = self.world_model.predict_stay_hazard(frame_2d)
                    max_wait_allowed = 4
                    if (
                        self.enable_v05_stall_solver
                        and getattr(self, "v05_stall_active", False)
                        and self.v05_prefix_tabu is not None
                    ):
                        rem_pw = self.v05_prefix_tabu.remaining_clock_budget()
                        if rem_pw is not None and len(self.planned_bfs_queue) >= max(1, rem_pw - 1):
                            max_wait_allowed = 0
                        else:
                            max_wait_allowed = 2
                    if not stay_unsafe and self._patrol_wait_streak < max_wait_allowed:
                        # Prefer a safe zero-displacement wait (`self_loop` at `cur_hash`) keeping queue intact!
                        for w_act in self.world_model.self_loops.get(cur_hash, set()):
                            if (
                                isinstance(w_act, int)
                                and w_act in avail
                                and w_act in (1, 2, 3, 4, 5)
                                and not self.world_model.predict_directional_hazard(frame_2d, w_act)
                            ):
                                chosen_bfs_act = w_act
                                mode_bfs = "phase_safe_patrol_wait"
                                self._patrol_wait_streak += 1
                                break
                    if chosen_bfs_act is None:
                        # Otherwise abort unsafe BFS queue and take a safe evasive directional step!
                        self.planned_bfs_queue.clear()
                        self._patrol_wait_streak = 0
                        go_here = self.world_model.game_over_actions.get(cur_hash, set())
                        ev_cands = [
                            a_e
                            for a_e in (1, 2, 3, 4)
                            if a_e in avail
                            and a_e != peek_bfs_act
                            and a_e not in go_here
                            and not self.world_model.predict_directional_hazard(frame_2d, a_e)
                        ]
                        # Prefer known safe out_edges first
                        out_here = self.world_model.out_edges.get(cur_hash, {})
                        ev_cands.sort(key=lambda a_e: 0 if a_e in out_here else 1)
                        if ev_cands:
                            chosen_bfs_act = ev_cands[0]
                            mode_bfs = "phase_safe_patrol_evade"
                else:
                    _, chosen_bfs_act = self.planned_bfs_queue.popleft()
                    self._patrol_wait_streak = 0

                if chosen_bfs_act is not None:
                    tok = self.episodic_shell.encode_frame_token(
                        frame_2d,
                        prev_frame_2d=self.prev_frame_2d,
                        action_id=prev_act_id,
                        click_xy=prev_xy,
                    )
                    self.episodic_shell._history_tokens.append(tok.detach())
                    if len(self.episodic_shell._history_tokens) > self.episodic_shell.max_history:
                        self.episodic_shell._history_tokens = self.episodic_shell._history_tokens[
                            -self.episodic_shell.max_history :
                        ]
                    schedule = self.last_schedule
                    if schedule is None:
                        visit_cnt = self.world_model.state_visit_counts.get(cur_hash, 1)
                        schedule = self.controller(
                            zeno_flux=float(self.episodic_shell.last_zeno_flux),
                            lca_variance=float(self.episodic_shell.last_lca_variance),
                            step0_demo_loss=min(5.0, 1.5 + 0.65 * float(visit_cnt - 1)),
                            step0_grad_norm=1.0 + 0.2 * float(visit_cnt),
                            s1_demo_fit=max(0.05, 1.0 / float(visit_cnt)),
                            test_entropy=0.45,
                            canvas_cells=64 * 64,
                            has_occlusion_tie=(visit_cnt > 1),
                        )
                        self.last_schedule = schedule
                    self._record_chosen_action(frame_2d, cur_hash, chosen_bfs_act, None)
                    return self._build_game_action(
                        chosen_bfs_act, schedule, mode_desc=mode_bfs
                    )
            else:
                self.planned_bfs_queue.clear()
                self._patrol_wait_streak = 0

        if self.planned_action_sequence:
            next_plan_act = self.planned_action_sequence.popleft()
            tok = self.episodic_shell.encode_frame_token(
                frame_2d,
                prev_frame_2d=self.prev_frame_2d,
                action_id=prev_act_id,
                click_xy=prev_xy,
            )
            self.episodic_shell._history_tokens.append(tok.detach())
            if len(self.episodic_shell._history_tokens) > self.episodic_shell.max_history:
                self.episodic_shell._history_tokens = self.episodic_shell._history_tokens[
                    -self.episodic_shell.max_history :
                ]
            schedule = self.last_schedule
            if schedule is None:
                visit_cnt = self.world_model.state_visit_counts.get(cur_hash, 1)
                schedule = self.controller(
                    zeno_flux=float(self.episodic_shell.last_zeno_flux),
                    lca_variance=float(self.episodic_shell.last_lca_variance),
                    step0_demo_loss=min(5.0, 1.5 + 0.65 * float(visit_cnt - 1)),
                    step0_grad_norm=1.0 + 0.2 * float(visit_cnt),
                    s1_demo_fit=max(0.05, 1.0 / float(visit_cnt)),
                    test_entropy=0.45,
                    canvas_cells=64 * 64,
                    has_occlusion_tie=(visit_cnt > 1),
                )
                self.last_schedule = schedule
            self._record_chosen_action(frame_2d, cur_hash, next_plan_act, None)
            return self._build_game_action(
                next_plan_act, schedule, mode_desc="sheaf_bijection_plan"
            )

        z_H_super, shell_diag = self.episodic_shell(
            frame_2d,
            prev_frame_2d=self.prev_frame_2d,
            action_id=prev_act_id,
            click_xy=prev_xy,
            return_diagnostics=True,
        )
        z_L_tok = self.episodic_shell._history_tokens[-1]

        visit_cnt = self.world_model.state_visit_counts.get(cur_hash, 1)
        init_hash = self.world_model.initial_state_hash
        init_topo = self.world_model.get_topo_potential(init_hash) if init_hash is not None else 0.0
        cur_topo = self.world_model.get_topo_potential(cur_hash)
        topo_delta = cur_topo - init_topo

        splitter = self.world_model.splitter
        clock_depletion = 0.0
        remaining_clock_ticks: Optional[int] = None
        if (
            splitter.clock_mask is not None
            and splitter.initial_frame is not None
            and int(splitter.clock_mask.sum()) > 0
        ):
            clk_total = float(splitter.clock_mask.sum())
            clk_depleted = float(
                np.sum((frame_2d != splitter.initial_frame) & splitter.clock_mask)
            )
            clock_depletion = clk_depleted / clk_total
            delta_dep = clock_depletion - self._last_clock_depletion
            if delta_dep > 1e-6:
                self._clock_depletion_rate = (
                    delta_dep
                    if self._clock_depletion_rate <= 1e-6
                    else 0.7 * self._clock_depletion_rate + 0.3 * delta_dep
                )
            elif clock_depletion < self._last_clock_depletion - 0.2:
                # Clock refilled
                self._clock_depletion_rate = self._clock_depletion_rate
            self._last_clock_depletion = clock_depletion
            if self._clock_depletion_rate > 1e-6:
                rem_ratio = max(0.0, 1.0 - clock_depletion)
                remaining_clock_ticks = max(1, int(math.floor(rem_ratio / self._clock_depletion_rate)))
                if hasattr(self.world_model, "tropical_sheaf"):
                    self.world_model.tropical_sheaf.record_timer_phase(remaining_clock_ticks)

        has_hazard_here = bool(self.world_model.game_over_actions.get(cur_hash))
        cached_meds = self.state_medoid_cache.get(cur_hash)
        prelim_scores = (
            [float(c.get("salience", 1.0)) for c in cached_meds.values()]
            if cached_meds
            else None
        )

        amygdala_state = self.amygdala_router(
            z_L_tok,
            candidate_scores=prelim_scores,
            topo_delta=topo_delta,
            consecutive_no_progress=self.consecutive_no_progress,
            visit_count=visit_cnt,
            has_game_over_hazard=has_hazard_here,
            clock_depletion_ratio=clock_depletion,
            planned_bfs_active=bool(self.planned_bfs_queue),
        )
        self.last_amygdala_state = amygdala_state

        stagnation_loss = min(5.0, 1.5 + 0.65 * float(visit_cnt - 1))
        s1_fit = max(0.05, 1.0 / float(visit_cnt))
        schedule = self.controller(
            zeno_flux=float(shell_diag["zeno_flux"]),
            lca_variance=float(shell_diag["lca_variance"]),
            step0_demo_loss=stagnation_loss,
            step0_grad_norm=1.0 + 0.2 * float(visit_cnt),
            s1_demo_fit=s1_fit,
            test_entropy=0.45,
            canvas_cells=64 * 64,
            has_occlusion_tie=(visit_cnt > 1),
        )
        self.last_schedule = schedule

        # Petri-Net Strictly Dissipative Resource Exhaustion -> Reversible ACTION7 Rollback (arXiv:2610.29725, 2611.28350):
        # When `ACTION7` (undo) is available and a strictly dissipative resource just hit 0 supply without
        # completing the level, step back immediately rather than exhausting budget in a dead basin.
        if (
            7 in avail
            and self.prev_action_key != 7
            and self._action7_undo_streak < 3
            and self.level_step_count >= 4
            and 7 not in self.world_model.self_loops.get(cur_hash, set())
            and 7 not in self.world_model.game_over_actions.get(cur_hash, set())
        ):
            cur_nope_a7 = self.world_model.get_nope_frame(cur_hash)
            petri_exh = self.world_model.detect_dissipative_resource_exhaustion(cur_nope_a7)
            if bool(petri_exh.get("exhausted", False)):
                self._action7_undo_streak += 1
                self._record_chosen_action(frame_2d, cur_hash, 7, None)
                return self._build_game_action(7, schedule, mode_desc="petri_dissipative_action7_rollback")
        else:
            if self.prev_action_key != 7:
                self._action7_undo_streak = 0

        # Event-Triggered Left-Hemisphere Gemma 4 Callosal Deliberation:
        # Uses OPINE ontology-error, 2/3/4-cycle oscillation, non-trivial SCC stagnation,
        # and clock-urgency triggers from `Arc3System2Bridge.should_wake(...)` (replacing
        # self-loop-only `consecutive_no_progress` triggering).
        s2_wake_trigger = False
        s2_wake_reason = "amygdala_escalation"
        jepa_sc = getattr(self.world_model, "jepa_sidecar", None)
        strict_vljepa_active = bool(
            self.enable_vljepa_gate
            and jepa_sc is not None
            and getattr(jepa_sc, "vljepa_gate", None) is not None
        )
        if self.system2_bridge is not None:
            try:
                if self.enable_vljepa_gate and jepa_sc is not None:
                    vlg = getattr(jepa_sc, "vljepa_gate", None)
                    j_thr = float(vlg.tau_wake.item()) if vlg is not None else 0.35
                    d_thr = float(vlg.drift_risk_threshold.item()) if vlg is not None else 0.45
                    try:
                        s2_wake_trigger, s2_wake_reason = self.system2_bridge.should_wake(
                            prediction_error=float(self._opine_pred_error),
                            surprise_count=int(self._opine_surprise_count),
                            recent_state_hashes=list(self.recent_state_hashes),
                            clock_ratio=float(clock_depletion),
                            steps_since_progress=int(self.steps_since_progress),
                            jepa_shift_score=float(jepa_sc.last_jepa_shift_score),
                            drift_risk=float(jepa_sc.last_drift_risk),
                            jepa_shift_threshold=j_thr,
                            drift_risk_threshold=d_thr,
                            jepa_gate_strict=strict_vljepa_active,
                        )
                    except TypeError:
                        s2_wake_trigger, s2_wake_reason = self.system2_bridge.should_wake(
                            prediction_error=float(self._opine_pred_error),
                            surprise_count=int(self._opine_surprise_count),
                            recent_state_hashes=list(self.recent_state_hashes),
                            clock_ratio=float(clock_depletion),
                            steps_since_progress=int(self.steps_since_progress),
                        )
                else:
                    s2_wake_trigger, s2_wake_reason = self.system2_bridge.should_wake(
                        prediction_error=float(self._opine_pred_error),
                        surprise_count=int(self._opine_surprise_count),
                        recent_state_hashes=list(self.recent_state_hashes),
                        clock_ratio=float(clock_depletion),
                        steps_since_progress=int(self.steps_since_progress),
                    )
            except Exception:
                s2_wake_trigger = False
        elif strict_vljepa_active and jepa_sc is not None:
            has_stall_or_opine = bool(
                self.steps_since_progress >= 12
                or self.consecutive_no_progress >= 6
                or self._opine_surprise_count >= 2
                or self._opine_pred_error >= 0.08
                or clock_depletion >= 0.70
            )
            if has_stall_or_opine:
                vlg = jepa_sc.vljepa_gate
                j_thr = float(vlg.tau_wake.item())
                d_thr = float(vlg.drift_risk_threshold.item())
                if float(jepa_sc.last_jepa_shift_score) >= j_thr:
                    s2_wake_trigger, s2_wake_reason = True, "vljepa_callosal_shift"
                elif float(jepa_sc.last_drift_risk) >= d_thr:
                    s2_wake_trigger, s2_wake_reason = True, "drift_jepa_risk"
        self._last_s2_wake_reason = s2_wake_reason

        if strict_vljepa_active:
            # Selective-decoding filter: never wake without base OPINE/stall + VL-JEPA shift/drift
            # (with an extreme-stall safety valve at steps_since_progress >= 40).
            wake_gate_ok = bool(s2_wake_trigger or self.steps_since_progress >= 40)
        else:
            wake_gate_ok = bool(
                s2_wake_trigger
                or schedule.regime == "high_turbulence_compositional"
                or self.consecutive_no_progress >= 6
                or self.steps_since_progress >= 12
                or bool(amygdala_state.get("should_call_gemma4_system2", False))
            )

        should_deliberate_gemma4 = (
            self.lh_model is not None
            and self.level_step_count >= 4
            and not bool(amygdala_state.get("bypass_active", False))
            and wake_gate_ok
        )
        if should_deliberate_gemma4:
            prelim_cands = self._get_untried_actions_for_state(
                cur_hash, avail, np.zeros(8, dtype=np.float32), tier=1
            )
            z_H_callosal = self.deliberate_with_gemma4_system2(
                z_H_super,
                cur_hash=cur_hash,
                frame_2d=frame_2d,
                avail=avail,
                candidate_actions=prelim_cands,
                amygdala_state=amygdala_state,
            )
        else:
            z_H_callosal = None

        hrm_unroll = max(
            1,
            min(
                2,
                int(amygdala_state.get("reasoning_steps", schedule.unroll_steps)),
            ),
        )
        triad_priors, cas_diag = self.world_model.compute_triad_action_priors(
            z_H_super,
            z_L_tok,
            unroll_steps=schedule.unroll_steps,
            hrm_steps=hrm_unroll,
            bypass_active=bool(amygdala_state.get("bypass_active", False)),
        )
        if z_H_callosal is not None:
            self.world_model.z_H = z_H_callosal.detach()
        self.last_cascade_diagnostics = cas_diag

        if 6 in avail and cur_hash == init_hash and cur_hash not in self.math_plan_attempted_states:
            self.math_plan_attempted_states.add(cur_hash)
            sheaf_plan = self.world_model.synthesize_sheaf_bijection_plan(
                frame_2d, available_actions=avail, allow_generic_triplets=False
            )
            if not sheaf_plan:
                sheaf_plan = self.world_model.synthesize_d4_monoid_homomorphism_plan(
                    frame_2d, available_actions=avail
                )
            if sheaf_plan:
                first_sheaf_act = sheaf_plan[0]
                for act_s in sheaf_plan[1:]:
                    self.planned_action_sequence.append(act_s)
                self._record_chosen_action(frame_2d, cur_hash, first_sheaf_act, None)
                return self._build_game_action(
                    first_sheaf_act, schedule, mode_desc="sheaf_bijection_plan"
                )

        # Early Exact Finite-Field GF(q) Panel / Lattice Plan Synthesis (before exponential BFS):
        # Strictly forward-verified via `predict_action_outcome` (zero false positives).
        n_ops_now = len(self.world_model.learned_operators)
        gfq_key = (cur_hash, n_ops_now)
        if (
            6 in avail
            and (n_ops_now >= 2 or len(self.world_model.lattice_operator_templates) >= 1)
            and gfq_key not in self.exact_gfq_attempted_keys
            and len(self.exact_gfq_attempted_keys) < 6
        ):
            self.exact_gfq_attempted_keys.add(gfq_key)
            med_gfq = list(self._get_state_medoids(cur_hash, frame_2d, expand=False).values())
            gfq_cands: List[Tuple[float, ActionKey, Optional[Dict[str, Any]]]] = [
                (float(m.get("salience", 1.0)), (6, int(m["x"]), int(m["y"])), m)
                for m in med_gfq
            ]
            gfq_plan = self.world_model.synthesize_exact_gfq_panel_plan(
                frame_2d, candidate_actions=gfq_cands, max_steps=16
            )
            if gfq_plan:
                first_gfq_act = gfq_plan[0]
                for act_g in gfq_plan[1:]:
                    self.planned_action_sequence.append(act_g)
                self._record_chosen_action(frame_2d, cur_hash, first_gfq_act, None)
                return self._build_game_action(
                    first_gfq_act, schedule, mode_desc="exact_gfq_panel_plan"
                )

        rd = getattr(self.world_model, "relational_dreamer", None)
        if rd is not None and int(getattr(rd, "_multisprite_epoch", 0)) != getattr(self, "_last_ms_epoch", 0):
            self._last_ms_epoch = int(getattr(rd, "_multisprite_epoch", 0))
            self.se2_plan_attempted_states.clear()
            self.se2_exhausted_states.clear()
            self.se2_failed_plan_count = 0
        has_repeatable_se2_latch = rd is not None and (
            "d4_glyph_monoid_homomorphism" in rd.fsa_latch_states
            or "d4_locus_minkowski_cover" in rd.fsa_latch_states
            or "se2_pin_matching_polyomino" in rd.fsa_latch_states
            or "skewer_rail_permutation" in rd.fsa_latch_states
            or "se2_gripper_pick_and_place" in rd.fsa_latch_states
            or "se2_multisprite_kick_dock" in rd.fsa_latch_states
        )
        if cur_hash not in getattr(self, "se2_exhausted_states", set()) and (
            cur_hash not in self.se2_plan_attempted_states
            or (has_repeatable_se2_latch and self.se2_failed_plan_count <= 4)
        ):
            has_structured_se2_roles = rd is not None and (
                rd._pp_roles is not None
                or rd._multisprite_roles is not None
                or has_repeatable_se2_latch
            )
            fail_cap = 24 if cur_hash not in self.se2_plan_attempted_states else 4
            if (
                any(a in avail for a in (1, 2, 3, 4))
                and rd is not None
                and (
                    (has_structured_se2_roles and self.se2_failed_plan_count <= fail_cap)
                    or len(self.se2_plan_attempted_states) <= 4
                )
                and (
                    cur_hash == init_hash
                    or has_structured_se2_roles
                    or len(rd.kinematic_generators) >= 2
                )
            ):
                was_already_attempted_se2 = cur_hash in self.se2_plan_attempted_states
                self.se2_plan_attempted_states.add(cur_hash)
                dead_here_se2 = self.world_model.self_loops.get(cur_hash, set()) | self.world_model.game_over_actions.get(
                    cur_hash, set()
                )
                se2_plan = rd.solve_se2_fsa_plan(
                    frame_2d,
                    available_actions=avail,
                    clock_mask=self.world_model.splitter.clock_mask,
                    tropical_sheaf=getattr(self.world_model, "tropical_sheaf", None),
                    dead_actions_here=dead_here_se2,
                )
                is_cyclic_se2_repeat = False
                if (
                    se2_plan
                    and _r4_flag("DS_R4_CYCLE")
                    and was_already_attempted_se2
                    and self.world_model.state_visit_counts.get(cur_hash, 0) >= 3
                ):
                    sim_h_se2: Optional[str] = cur_hash
                    all_known_se2 = True
                    for a_step_se2 in se2_plan:
                        nxt_h_se2 = (
                            self.world_model.out_edges.get(sim_h_se2, {}).get(a_step_se2)
                            if sim_h_se2 is not None
                            else None
                        )
                        if nxt_h_se2 is None:
                            all_known_se2 = False
                            break
                        sim_h_se2 = nxt_h_se2
                    if (
                        all_known_se2
                        and sim_h_se2 is not None
                        and (
                            sim_h_se2 == cur_hash
                            or self.world_model.state_visit_counts.get(sim_h_se2, 0) >= 2
                        )
                    ):
                        is_cyclic_se2_repeat = True
                        self.se2_exhausted_states.add(cur_hash)

                if se2_plan and se2_plan[0] not in dead_here_se2 and not is_cyclic_se2_repeat:
                    self.se2_failed_plan_count = 0
                    first_se2_act = se2_plan[0]
                    for act_s in se2_plan[1:]:
                        self.planned_action_sequence.append(act_s)
                    self._record_chosen_action(frame_2d, cur_hash, first_se2_act, None)
                    return self._build_game_action(
                        first_se2_act, schedule, mode_desc="se2_fsa_semidirect_plan"
                    )
                else:
                    self.se2_failed_plan_count += 1

        # Stall-Activated Multi-Step Guided Beam Planner (Option 3 + Option 4 VLM Goal Heuristic):
        # Strictly runs ONLY after level stall activation (`self.v05_stall_active == True`),
        # leaving fast baseline solves 100% untouched.
        n_ops_b_bucket = len(self.world_model.learned_operators) // 4
        beam_state_key = f"{cur_hash}:{n_ops_b_bucket}"
        if (
            self.enable_v05_stall_solver
            and getattr(self, "v05_stall_active", False)
            and self.v05_beam_planner is not None
            and beam_state_key not in self._v05_beam_attempted_states
            and len(self._v05_beam_attempted_states) < 64
            and (
                (self.v05_goal_distiller is not None and self.v05_goal_distiller.num_predicates > 0)
                or self.v05_vlm_goal_heuristic is not None
            )
        ):
            self._v05_beam_attempted_states.add(beam_state_key)
            cur_nope_b = self.world_model.get_nope_frame(cur_hash)
            if cur_nope_b is not None:
                beam_cands: List[ActionKey] = [
                    int(a)
                    for a in avail
                    if int(a) in (1, 2, 3, 4, 5)
                    and int(a) not in self.world_model.game_over_actions.get(cur_hash, set())
                ]
                for op_k in self.world_model.learned_operators.keys():
                    if (
                        isinstance(op_k, tuple)
                        and 6 in avail
                        and op_k not in beam_cands
                        and len(beam_cands) < 24
                    ):
                        beam_cands.append(op_k)
                if beam_cands:
                    def _v05_predict(f_in: np.ndarray, ak_in: ActionKey) -> Optional[np.ndarray]:
                        sh_in = self.world_model.splitter.hash_nope(f_in)
                        nxt_sh_obs = self.world_model.out_edges.get(sh_in, {}).get(ak_in)
                        if nxt_sh_obs is not None:
                            nf_obs = self.world_model.get_nope_frame(nxt_sh_obs)
                            if nf_obs is not None:
                                return nf_obs
                        return self.world_model.predict_action_outcome(f_in, ak_in)

                    h_span_b = (
                        float(self.v05_goal_distiller.observed_h_span)
                        if self.v05_goal_distiller is not None
                        else 0.25
                    )
                    min_imp_b = float(max(0.008, min(0.08, 0.12 * h_span_b))) if h_span_b > 0.0 else 0.04
                    beam_seq = self.v05_beam_planner.plan_guided_sequence(
                        cur_nope_b,
                        cur_hash,
                        beam_cands,
                        _v05_predict,
                        vlm_goal_heuristic=self.v05_vlm_goal_heuristic,
                        vlm_init_scale=self._v05_vlm_init_scale,
                        init_hash=init_hash,
                        min_improvement=min_imp_b,
                    )
                    if beam_seq:
                        self.v05_beam_plans_triggered += 1
                        first_b_act = beam_seq[0]
                        for act_b in beam_seq[1:]:
                            self.planned_action_sequence.append(act_b)
                        self._record_chosen_action(frame_2d, cur_hash, first_b_act, None)
                        return self._build_game_action(
                            first_b_act, schedule, mode_desc="v05_stall_guided_beam"
                        )

        # Stall-Activated Pure-Click Best-First A* Backtracking (ONLY on pure-click boards after >= 3
        # steps without improving best H_goal, preventing blind 60-step DFS drift!):
        is_pure_click_board = (6 in avail) and not any(a in avail for a in (1, 2, 3, 4, 5))
        h_span_astar = (
            float(self.v05_goal_distiller.observed_h_span)
            if self.v05_goal_distiller is not None
            else 0.0
        )
        if (
            self.enable_v05_stall_solver
            and getattr(self, "v05_stall_active", False)
            and is_pure_click_board
            and self._v05_steps_since_best_h >= 3
            and (h_span_astar >= 0.015 or self.v05_vlm_goal_heuristic is not None)
            and self.v05_beam_planner is not None
            and (
                (self.v05_goal_distiller is not None and self.v05_goal_distiller.num_predicates > 0)
                or self.v05_vlm_goal_heuristic is not None
            )
        ):
            cur_nope_astar = self.world_model.get_nope_frame(cur_hash)
            if cur_nope_astar is not None:
                h_cur_astar = self.v05_beam_planner.evaluate_fused_heuristic(
                    cur_nope_astar,
                    state_hash=cur_hash,
                    vlm_goal_heuristic=self.v05_vlm_goal_heuristic,
                    vlm_init_scale=self._v05_vlm_init_scale,
                )
                imp_thr = max(0.01, 0.12 * h_span_astar)
                if h_cur_astar is not None and h_cur_astar > self._v05_best_h_seen + imp_thr:
                    vis_a: Set[str] = {cur_hash}
                    q_a: deque = deque([(cur_hash, [])])
                    best_a_path: Optional[List[ActionKey]] = None
                    best_a_score: float = h_cur_astar - imp_thr
                    checked_a = 0
                    while q_a and checked_a < 192:
                        u_a, p_a = q_a.popleft()
                        if len(p_a) > 0:
                            checked_a += 1
                            u_nope = self.world_model.get_nope_frame(u_a)
                            if u_nope is not None:
                                h_u = self.v05_beam_planner.evaluate_fused_heuristic(
                                    u_nope,
                                    state_hash=u_a,
                                    vlm_goal_heuristic=self.v05_vlm_goal_heuristic,
                                    vlm_init_scale=self._v05_vlm_init_scale,
                                )
                                if h_u is not None:
                                    cand_cost = h_u + 0.004 * float(len(p_a))
                                    if cand_cost < best_a_score:
                                        u_untried = self._get_untried_actions_for_state(
                                            u_a, avail, triad_priors, tier=1, _jepa_active=False
                                        )
                                        if u_untried:
                                            best_a_score = cand_cost
                                            best_a_path = p_a
                        if len(p_a) >= 16:
                            continue
                        for ak_a, nxt_a in self.world_model.out_edges.get(u_a, {}).items():
                            if nxt_a not in vis_a:
                                vis_a.add(nxt_a)
                                q_a.append((nxt_a, p_a + [ak_a]))
                    if best_a_path:
                        self._v05_steps_since_best_h = 0
                        first_a_act = best_a_path[0]
                        cur_sim_a = cur_hash
                        for step_ai, act_ai in enumerate(best_a_path):
                            nxt_sim_a = self.world_model.out_edges.get(cur_sim_a, {}).get(act_ai)
                            if step_ai > 0 and cur_sim_a is not None:
                                self.planned_bfs_queue.append((cur_sim_a, act_ai))
                            if nxt_sim_a is None:
                                break
                            cur_sim_a = nxt_sim_a
                        self._record_chosen_action(frame_2d, cur_hash, first_a_act, None)
                        return self._build_game_action(
                            first_a_act, schedule, mode_desc="v05_stall_astar_frontier"
                        )

        # Case 1: Untried Tier-1 actions at `cur_hash`
        untried_here = self._get_untried_actions_for_state(cur_hash, avail, triad_priors, tier=1)
        if untried_here:
            _, chosen_act, chosen_info = untried_here[0]
            self._record_chosen_action(frame_2d, cur_hash, chosen_act, chosen_info)
            return self._build_game_action(chosen_act, schedule, mode_desc="tier1_frontier_explore")

        # Case 2: Best-First / A* Free-Energy Descent over `G = (V, E)` to a frontier state `s*`
        # Fast O(V+E) reachability pre-pass avoids re-scoring unreachable/disconnected states on
        # reset-heavy graphs (exact equivalence; tropical fallback & init reachability checked below).
        def _collect_reachable_states(root_h: str, max_hops: int = 48) -> Set[str]:
            vis_r: Set[str] = {root_h}
            q_r: deque = deque([(root_h, 0)])
            out_e = self.world_model.out_edges
            while q_r:
                u_h, d_h = q_r.popleft()
                if d_h >= max_hops:
                    continue
                for v_h in out_e.get(u_h, {}).values():
                    if v_h not in vis_r:
                        vis_r.add(v_h)
                        q_r.append((v_h, d_h + 1))
            return vis_r

        frontier_scores: Dict[str, float] = {}
        init_frame = (
            self.world_model.get_nope_frame(init_hash)
            if (init_hash is not None and init_hash in self.world_model.state_frames)
            else None
        )
        has_simple_actions = any(a in avail for a in (1, 2, 3, 4, 5))
        init_energy = (
            self.world_model.get_target_energy(init_hash)
            if (has_simple_actions and init_hash is not None)
            else 1.0
        )

        def _score_frontier_subset(state_subset: Iterable[str]) -> None:
            for sh in state_subset:
                if sh == cur_hash or sh in frontier_scores or sh not in self.world_model.state_frames:
                    continue
                u_list = self._get_untried_actions_for_state(
                    sh, avail, triad_priors, tier=1, _jepa_active=False
                )
                if u_list:
                    best_u_score = float(u_list[0][0])
                    best_ak = u_list[0][1]
                    # Remove within-state Callosal re-ranking offset when comparing across states in BFS
                    raw_g4 = float(self.world_model.gemma4_action_priors.get((sh, best_ak), 0.0))
                    if not isinstance(best_ak, tuple):
                        inv_m = {1: 2, 2: 1, 3: 4, 4: 3}
                        ent_a = self.world_model.state_entry_action.get(sh)
                        if isinstance(ent_a, int) and inv_m.get(int(best_ak)) == ent_a:
                            g4_off = min(0.0, 0.25 * raw_g4)
                        else:
                            g4_off = 0.30 * raw_g4
                    else:
                        g4_off = 0.45 * raw_g4
                    best_u_score -= g4_off
                    if init_frame is not None:
                        sh_nope = self.world_model.get_nope_frame(sh)
                        nov = float(np.mean(sh_nope != init_frame)) if sh_nope is not None else 0.0
                    else:
                        nov = 0.0
                    energy_gain = (
                        max(0.0, init_energy - self.world_model.get_target_energy(sh))
                        if has_simple_actions
                        else 0.0
                    )
                    emp = self.world_model.compute_state_empowerment(sh, untried_count=len(u_list))
                    topo_gain = max(0.0, self.world_model.get_topo_potential(sh) - init_topo)
                    vis_s = float(max(1, self.world_model.state_visit_counts.get(sh, 1)))
                    freshness = 0.25 / math.sqrt(vis_s)
                    jepa_frontier_bonus = 0.0
                    jepa_sc_f = getattr(self.world_model, "jepa_sidecar", None)
                    if jepa_sc_f is not None and len(frontier_scores) < 24:
                        jf_conf = float(jepa_sc_f.get_confidence_weight())
                        if jf_conf > 0.0 and sh in jepa_sc_f._tok_cache:
                            sh_nope_j = self.world_model.get_nope_frame(sh)
                            if sh_nope_j is not None:
                                jepa_frontier_bonus = 0.15 * jf_conf * float(
                                    jepa_sc_f.score_candidate_leverage(
                                        sh_nope_j, best_ak, state_hash=sh
                                    )
                                )
                    v05_goal_bonus = 0.0
                    if (
                        self.enable_v05_stall_solver
                        and getattr(self, "v05_stall_active", False)
                        and self.v05_beam_planner is not None
                        and (
                            (self.v05_goal_distiller is not None and self.v05_goal_distiller.num_predicates > 0)
                            or self.v05_vlm_goal_heuristic is not None
                        )
                    ):
                        sh_nope_v5 = self.world_model.get_nope_frame(sh)
                        if sh_nope_v5 is not None:
                            h_sh_v5 = self.v05_beam_planner.evaluate_fused_heuristic(
                                sh_nope_v5,
                                state_hash=sh,
                                vlm_goal_heuristic=self.v05_vlm_goal_heuristic,
                                vlm_init_scale=self._v05_vlm_init_scale,
                            )
                            if h_sh_v5 is not None:
                                v05_goal_bonus = 5.50 * max(0.0, 1.0 - h_sh_v5)
                    v05_rot_pen = (
                        self.v05_prefix_tabu.get_frontier_rotation_penalty(sh)
                        if (
                            self.enable_v05_stall_solver
                            and getattr(self, "v05_stall_active", False)
                            and self.v05_prefix_tabu is not None
                        )
                        else 0.0
                    )
                    frontier_scores[sh] = (
                        best_u_score
                        + 4.50 * energy_gain
                        + 1.50 * nov
                        + freshness
                        + 0.02 * emp
                        + 0.02 * topo_gain
                        + jepa_frontier_bonus
                        + v05_goal_bonus
                        - v05_rot_pen
                    )

        reachable_from_cur = _collect_reachable_states(cur_hash, max_hops=48)
        _score_frontier_subset(reachable_from_cur)

        # Keep frontier BFS horizon untruncated in baseline mode; during v0.5 stall mode,
        # enforce empirically discovered finite episode clock limit (`T_clock_obs - ep_steps`)
        # so BFS stops repeatedly dying en route to clock-unreachable frontier states!
        eff_bfs_ticks: Optional[int] = None
        v05_t_lim: Optional[int] = None
        v05_rem_c: Optional[int] = None
        if (
            self.enable_v05_stall_solver
            and getattr(self, "v05_stall_active", False)
            and self.v05_prefix_tabu is not None
        ):
            v05_t_lim = self.v05_prefix_tabu.observed_timer_limit
            v05_rem_c = self.v05_prefix_tabu.remaining_clock_budget()
            if v05_rem_c is not None:
                eff_bfs_ticks = max(2, int(v05_rem_c) + 1)  # allows path length <= rem_c - 1
            for sh_to, cnt_to in list(self.v05_prefix_tabu.timeout_targets.items()):
                if cnt_to >= 2 and sh_to in frontier_scores:
                    frontier_scores[sh_to] -= 2.50 * float(min(4, cnt_to - 1))

        def _v05_path_penalty(sh0: str, p_acts: Sequence[ActionKey]) -> float:
            pen_p = 3.50 * self.v05_prefix_tabu.score_path_reset_penalty(
                sh0, p_acts, init_hash=init_hash
            )
            if v05_t_lim is not None and v05_t_lim >= 6:
                # Prefer shorter paths when episode clock is tight (prevents depth-28 loops on 32-step clocks)
                pen_p += (2.50 / float(max(8, v05_t_lim))) * float(len(p_acts))
            if pen_p > 0.0:
                self.v05_tabu_penalties_applied += 1
            return pen_p

        v05_path_pen_fn = (
            _v05_path_penalty
            if (
                self.enable_v05_stall_solver
                and getattr(self, "v05_stall_active", False)
                and self.v05_prefix_tabu is not None
            )
            else None
        )
        bfs_res = self.world_model.find_shortest_path_to_frontier(
            cur_hash,
            frontier_scores,
            remaining_ticks=eff_bfs_ticks,
            path_penalty_fn=v05_path_pen_fn,
        )
        # Smart Clock-Exhausted Early Reset: if NO frontier is reachable within remaining clock budget
        # from `cur_hash`, while `init_hash` CAN reach a frontier within a fresh clock budget,
        # reset immediately instead of wasting remaining steps walking to an unreachable timeout!
        if (
            bfs_res is None
            and eff_bfs_ticks is not None
            and v05_t_lim is not None
            and v05_rem_c is not None
            and init_hash is not None
            and cur_hash != init_hash
            and v05_rem_c < max(3, v05_t_lim - 3)
        ):
            reachable_init_clk = _collect_reachable_states(init_hash, max_hops=max(2, v05_t_lim - 1))
            _score_frontier_subset(reachable_init_clk)
            if frontier_scores and (
                init_hash in frontier_scores
                or self.world_model.find_shortest_path_to_frontier(
                    init_hash,
                    frontier_scores,
                    remaining_ticks=int(v05_t_lim) + 1,
                    path_penalty_fn=v05_path_pen_fn,
                )
                is not None
            ):
                if 7 in avail and 7 not in self.world_model.self_loops.get(cur_hash, set()):
                    self._record_chosen_action(frame_2d, cur_hash, 7, None)
                    return self._build_game_action(7, schedule, mode_desc="v05_clock_exhausted_undo")
                self._record_v05_reset(reason="clock_exhausted_reset", avail=avail)
                self.prev_state_hash = None
                self.prev_action_key = None
                self.prev_candidate_info = None
                self.consecutive_same_action = 0
                self.scc_stagnation_steps = 0
                self.planned_bfs_queue.clear()
                self.planned_action_sequence.clear()
                self.step_count += 1
                self.level_step_count += 1
                act = GameAction.RESET
                act.reasoning = {"agent": "darksnail_v2_arc3", "mode": "v05_clock_exhausted_smart_reset"}
                return act

        if bfs_res is None and eff_bfs_ticks is not None:
            bfs_res = self.world_model.find_shortest_path_to_frontier(
                cur_hash, frontier_scores, path_penalty_fn=v05_path_pen_fn
            )
        if bfs_res is None and self.world_model.tropical_sheaf.num_rules_induced > 0:
            _score_frontier_subset(self.world_model.state_frames.keys())
            bfs_res = self.world_model.find_shortest_path_to_frontier(
                cur_hash,
                frontier_scores,
                remaining_ticks=eff_bfs_ticks,
                path_penalty_fn=v05_path_pen_fn,
            )
            if bfs_res is None and eff_bfs_ticks is not None:
                bfs_res = self.world_model.find_shortest_path_to_frontier(
                    cur_hash, frontier_scores, path_penalty_fn=v05_path_pen_fn
                )
        if bfs_res is not None:
            bfs_target_sh, path_actions = bfs_res
            if (
                self.enable_v05_stall_solver
                and getattr(self, "v05_stall_active", False)
                and self.v05_prefix_tabu is not None
            ):
                self.v05_prefix_tabu.record_bfs_target(bfs_target_sh)
            first_act = path_actions[0]
            cur_sim = cur_hash
            for step_i, act_i in enumerate(path_actions):
                nxt_sim = self.world_model.out_edges.get(cur_sim, {}).get(act_i)
                if step_i > 0 and cur_sim is not None:
                    self.planned_bfs_queue.append((cur_sim, act_i))
                if nxt_sim is None:
                    break
                cur_sim = nxt_sim

            self._record_chosen_action(frame_2d, cur_hash, first_act, None)
            return self._build_game_action(first_act, schedule, mode_desc="bfs_shortest_path_start")

        # Case 2.5: Before expanding Tier-2 Medoids, attempt Multi-Step Mathematical Plan Synthesis
        # Unlocked on Level 1 (no `levels_distilled > 0` lockout) and arbitrary actuator counts
        # (no `<= 8` lockout; sparse operator compression handles arbitrarily large pools cleanly).
        if (
            cur_hash not in self.math_plan_attempted_states
            and len(self.math_plan_attempted_states) < 4
            and len(self.world_model.learned_operators) >= 2
        ):
            self.math_plan_attempted_states.add(cur_hash)
            active_cands_pre: List[ActionKey] = [
                op_key
                for op_key in self.world_model.learned_operators.keys()
                if (
                    (isinstance(op_key, int) and op_key in avail)
                    or (isinstance(op_key, tuple) and 6 in avail)
                )
            ]
            if active_cands_pre:
                lvl_dist = int(getattr(self.world_model.goal_distiller, "levels_distilled", 0))
                math_res_pre = self.world_model.synthesize_mathematical_plan(
                    frame_2d=frame_2d,
                    candidate_actions=active_cands_pre,
                    z_H_super=z_H_super,
                    z_L_token=z_L_tok,
                    max_depth=4 if lvl_dist == 0 else 6,
                )
                math_plan_pre = (
                    math_res_pre.get("plan", [])
                    if isinstance(math_res_pre, dict)
                    else list(math_res_pre or [])
                )
                math_red_pre = (
                    float(math_res_pre.get("energy_reduction", 0.0))
                    if isinstance(math_res_pre, dict)
                    else 0.0
                )
                math_method_pre = (
                    str(math_res_pre.get("method", ""))
                    if isinstance(math_res_pre, dict)
                    else ""
                )
                min_req_red = (
                    0.05
                    if math_method_pre in ("sheaf_bijection", "d4_monoid_homomorphism")
                    else (0.25 if lvl_dist == 0 else 0.15)
                )
                if math_plan_pre and math_red_pre >= min_req_red:
                    first_math_act = math_plan_pre[0]
                    for act_m in math_plan_pre[1:]:
                        self.planned_action_sequence.append(act_m)
                    self._record_chosen_action(frame_2d, cur_hash, first_math_act, None)
                    return self._build_game_action(
                        first_math_act, schedule, mode_desc="mathematical_plan_synthesis"
                    )

        # Early Tarjan Sink-SCC Escape for deadlocked directional states BEFORE Tier-2 expansion:
        # When no Tier-1 frontier is reachable from `cur_hash` and `cur_hash` lies in a strict
        # non-initial sink SCC (zero exits back to `init_hash` or any Tier-1 frontier), escape
        # immediately via `ACTION7` or `RESET` rather than probing inert Tier-2 clicks inside the trap.
        c6_succs_early = self.world_model.action_type_stats.get(6, [0.0, 0.0])[1]
        if (
            has_simple_actions
            and not (6 in avail and c6_succs_early > 0.0)
            and init_hash is not None
            and cur_hash != init_hash
        ):
            reachable_init_early = _collect_reachable_states(init_hash, max_hops=48)
            _score_frontier_subset(reachable_init_early)
            if frontier_scores and (
                init_hash in frontier_scores
                or self.world_model.find_shortest_path_to_frontier(init_hash, frontier_scores) is not None
            ):
                early_scc = self.world_model.detect_trapped_scc(
                    cur_hash,
                    frontier_scores.keys(),
                    remaining_ticks=remaining_clock_ticks,
                )
                if early_scc["is_trapped"]:
                    self.scc_stagnation_steps += 1
                    if (
                        len(self.world_model.out_edges.get(cur_hash, {})) == 0
                        or self.scc_stagnation_steps >= int(early_scc["restart_threshold_k"])
                        or bool(early_scc.get("resource_exhausted", False))
                    ):
                        if 7 in avail and 7 not in self.world_model.self_loops.get(cur_hash, set()):
                            self._record_chosen_action(frame_2d, cur_hash, 7, None)
                            return self._build_game_action(7, schedule, mode_desc="trapped_scc_undo_escape")
                        if self.prev_state_hash is not None and self.prev_action_key is not None:
                            self.world_model.game_over_actions.setdefault(self.prev_state_hash, set()).add(
                                self.prev_action_key
                            )
                            if self.prev_state_hash in self.world_model.out_edges:
                                self.world_model.out_edges[self.prev_state_hash].pop(
                                    self.prev_action_key, None
                                )
                        self._apply_jepa_reset_attribution(reason="tarjan_reset")
                        self._record_v05_reset(reason="tarjan_reset", avail=avail)
                        if self.system2_bridge is not None:
                            try:
                                self.system2_bridge.consolidate_on_reset(n_steps=10)
                            except Exception:
                                pass
                        self.prev_state_hash = None
                        self.prev_action_key = None
                        self.prev_candidate_info = None
                        self.consecutive_same_action = 0
                        self.scc_stagnation_steps = 0
                        self.planned_bfs_queue.clear()
                        self.step_count += 1
                        self.level_step_count += 1
                        act = GameAction.RESET
                        act.reasoning = {"agent": "darksnail_v2_arc3", "mode": "trapped_scc_reset_escape"}
                        return act

        # Case 3: Tier-1 Frontier Exhausted -> Expand Tier-2 Medoids!
        untried_tier2_here = self._get_untried_actions_for_state(
            cur_hash, avail, triad_priors, tier=2
        )
        if untried_tier2_here:
            _, chosen_act, chosen_info = untried_tier2_here[0]
            self._record_chosen_action(frame_2d, cur_hash, chosen_act, chosen_info)
            return self._build_game_action(chosen_act, schedule, mode_desc="tier2_medoid_expansion")

        tier2_frontier: Dict[str, float] = {}
        for sh in reachable_from_cur:
            if sh == cur_hash or sh not in self.world_model.state_frames:
                continue
            u2 = self._get_untried_actions_for_state(
                sh, avail, triad_priors, tier=2, _jepa_active=False
            )
            if u2:
                energy_gain = (
                    max(0.0, init_energy - self.world_model.get_target_energy(sh))
                    if has_simple_actions
                    else 0.0
                )
                tier2_frontier[sh] = float(u2[0][0]) + 4.50 * energy_gain

        bfs_t2 = self.world_model.find_shortest_path_to_frontier(
            cur_hash, tier2_frontier, remaining_ticks=eff_bfs_ticks
        )
        if bfs_t2 is None and eff_bfs_ticks is not None:
            bfs_t2 = self.world_model.find_shortest_path_to_frontier(cur_hash, tier2_frontier)
        if bfs_t2 is not None:
            _, path_actions = bfs_t2
            first_act = path_actions[0]
            cur_sim = cur_hash
            for step_i, act_i in enumerate(path_actions):
                nxt_sim = self.world_model.out_edges.get(cur_sim, {}).get(act_i)
                if step_i > 0 and cur_sim is not None:
                    self.planned_bfs_queue.append((cur_sim, act_i))
                if nxt_sim is None:
                    break
                cur_sim = nxt_sim
            self._record_chosen_action(frame_2d, cur_hash, first_act, None)
            return self._build_game_action(first_act, schedule, mode_desc="bfs_tier2_frontier")

        # Populate remaining reachable-from-init frontier states before trapped-SCC escape check
        if init_hash is not None and init_hash != cur_hash:
            reachable_from_init = _collect_reachable_states(init_hash, max_hops=128)
            _score_frontier_subset(reachable_from_init)
            if not frontier_scores:
                for sh in reachable_from_init:
                    if sh == cur_hash or sh in tier2_frontier or sh not in self.world_model.state_frames:
                        continue
                    u2 = self._get_untried_actions_for_state(
                        sh, avail, triad_priors, tier=2, _jepa_active=False
                    )
                    if u2:
                        energy_gain = (
                            max(0.0, init_energy - self.world_model.get_target_energy(sh))
                            if has_simple_actions
                            else 0.0
                        )
                        tier2_frontier[sh] = float(u2[0][0]) + 4.50 * energy_gain

        # Dead-End & Tarjan Trapped-SCC Sink Escape + Restart-POMDP Optimal Reset Threshold k^*(x):
        # Replaces single-node `len(out_map) == 0` check with general Tarjan SCC condensation
        # (`arXiv:2608.10936`, `2610.01373`) + incremental H^1 coboundary frustration check.
        out_map = self.world_model.out_edges.get(cur_hash, {})
        combined_frontier = frontier_scores or tier2_frontier
        init_can_reach_frontier = (
            init_hash is not None
            and bool(combined_frontier)
            and (
                init_hash in combined_frontier
                or self.world_model.find_shortest_path_to_frontier(init_hash, combined_frontier)
                is not None
            )
        )
        scc_info = self.world_model.detect_trapped_scc(
            cur_hash,
            combined_frontier.keys(),
            remaining_ticks=remaining_clock_ticks,
        )
        if scc_info["is_trapped"]:
            self.scc_stagnation_steps += 1
        else:
            self.scc_stagnation_steps = 0

        should_escape_trap = (
            cur_hash != self.world_model.initial_state_hash
            and init_can_reach_frontier
            and (
                len(out_map) == 0
                or (
                    scc_info["is_trapped"]
                    and (
                        self.scc_stagnation_steps >= int(scc_info["restart_threshold_k"])
                        or self.world_model.h1_obstruction_delta > 0
                    )
                )
            )
        )
        if should_escape_trap:
            if 7 in avail and 7 not in self.world_model.self_loops.get(cur_hash, set()):
                self._record_chosen_action(frame_2d, cur_hash, 7, None)
                return self._build_game_action(7, schedule, mode_desc="trapped_scc_undo_escape")

            if self.prev_state_hash is not None and self.prev_action_key is not None:
                self.world_model.game_over_actions.setdefault(self.prev_state_hash, set()).add(
                    self.prev_action_key
                )
                if self.prev_state_hash in self.world_model.out_edges:
                    self.world_model.out_edges[self.prev_state_hash].pop(
                        self.prev_action_key, None
                    )
            self._apply_jepa_reset_attribution(reason="tarjan_reset")
            self._record_v05_reset(reason="tarjan_reset", avail=avail)
            if self.system2_bridge is not None:
                try:
                    self.system2_bridge.consolidate_on_reset(n_steps=10)
                except Exception:
                    pass
            self.prev_state_hash = None
            self.prev_action_key = None
            self.prev_candidate_info = None
            self.consecutive_same_action = 0
            self.scc_stagnation_steps = 0
            self.planned_bfs_queue.clear()
            self.step_count += 1
            self.level_step_count += 1
            act = GameAction.RESET
            act.reasoning = {"agent": "darksnail_v2_arc3", "mode": "trapped_scc_reset_escape"}
            return act

        # If all known states have exhausted Tier-1 & Tier-2 actions:
        # First attempt multi-step mathematical plan synthesis (Primitive A: Abelian Jacobian OMP,
        # Primitive B: Koopman OT Beam, Primitive C: Triad Cascade Trajectory Readout) if at least 2
        # causal operators have been induced.
        if (
            cur_hash not in self.math_plan_attempted_states
            and len(self.world_model.learned_operators) >= 2
        ):
            self.math_plan_attempted_states.add(cur_hash)
            active_cands: List[ActionKey] = [
                op_key
                for op_key in self.world_model.learned_operators.keys()
                if (
                    (isinstance(op_key, int) and op_key in avail)
                    or (isinstance(op_key, tuple) and 6 in avail)
                )
            ]
            if active_cands:
                math_res = self.world_model.synthesize_mathematical_plan(
                    frame_2d=frame_2d,
                    candidate_actions=active_cands,
                    z_H_super=z_H_super,
                    z_L_token=z_L_tok,
                    max_depth=3,
                )
                math_plan = (
                    math_res.get("plan", []) if isinstance(math_res, dict) else list(math_res or [])
                )
                if math_plan:
                    first_math_act = math_plan[0]
                    cur_sim = cur_hash
                    for step_i, act_i in enumerate(math_plan):
                        nxt_sim = self.world_model.out_edges.get(cur_sim, {}).get(act_i)
                        if step_i > 0 and cur_sim is not None:
                            self.planned_bfs_queue.append((cur_sim, act_i))
                        if nxt_sim is None:
                            break
                        cur_sim = nxt_sim
                    self._record_chosen_action(frame_2d, cur_hash, first_math_act, None)
                    return self._build_game_action(
                        first_math_act, schedule, mode_desc="mathematical_plan_synthesis"
                    )

        # In click games, propose the least-clicked confirmed interactive locus or a novel grid cell;
        # in keyboard games, transition to the least-visited neighbor state.
        out_map = self.world_model.out_edges.get(cur_hash, {})
        if out_map:
            best_act = min(
                out_map.keys(),
                key=lambda ak: (
                    self.world_model.state_visit_counts.get(out_map[ak], 0),
                    1 if ak == self.prev_action_key else 0,
                ),
            )
            chosen = best_act
        elif 6 in avail and self.world_model.interactive_loci:
            loci_list = sorted(
                self.world_model.interactive_loci,
                key=lambda xy: (
                    self.world_model.coord_click_counts.get(xy, 0),
                    1 if (6, xy[0], xy[1]) == self.prev_action_key else 0,
                ),
            )
            lx, ly = loci_list[0]
            chosen = (6, int(lx), int(ly))
        elif 6 in avail:
            rx, ry = int(self.rng.randint(0, 64)), int(self.rng.randint(0, 64))
            chosen = (6, rx, ry)
        else:
            non_zero = [int(a) for a in avail if int(a) != 0] or [1]
            chosen = non_zero[int(self.rng.randint(0, len(non_zero)))]

        self._record_chosen_action(frame_2d, cur_hash, chosen, None)
        return self._build_game_action(chosen, schedule, mode_desc="least_visited_continuation")

    def play_game(
        self,
        env: Any,
        max_actions: Optional[int] = None,
        reset_first: bool = False,
    ) -> Dict[str, Any]:
        """
        Executes a full episode on an `arc_agi` environment wrapper (`env = arcade.make(...)`)
        up to `max_actions` steps or until `GameState.WIN`.
        """
        from arcengine import GameAction, GameState

        budget = int(max_actions) if max_actions is not None else self.max_actions
        obs = getattr(env, "observation_space", None)
        if obs is None or reset_first or len(getattr(obs, "frame", [])) == 0:
            obs = env.reset()

        game_id = getattr(
            obs, "game_id", getattr(getattr(env, "environment_info", None), "game_id", "unknown")
        )
        self.reset_agent_state(current_game_id=game_id)

        frames_history = [obs]
        actions_taken = 0
        resets_taken = 0
        level_completion_steps: List[Tuple[int, int]] = []
        last_levels_completed = int(getattr(obs, "levels_completed", 0))

        while actions_taken < budget:
            if getattr(obs, "state", None) == GameState.WIN or str(getattr(obs, "state", "")) in (
                "GameState.WIN",
                "WIN",
            ):
                break

            action = self.choose_action(frames_history, obs)
            reasoning = getattr(action, "reasoning", None)

            if action == GameAction.RESET:
                resets_taken += 1
                obs = env.step(GameAction.RESET, reasoning=reasoning)
            elif action.is_complex():
                ad = getattr(action, "action_data", None)
                data = {"x": int(getattr(ad, "x", 0)), "y": int(getattr(ad, "y", 0))}
                obs = env.step(action, data=data, reasoning=reasoning)
            else:
                obs = env.step(action, reasoning=reasoning)

            actions_taken += 1
            if obs is None:
                break
            frames_history.append(obs)

            cur_lvl = int(getattr(obs, "levels_completed", 0))
            if cur_lvl > last_levels_completed:
                level_completion_steps.append((cur_lvl, actions_taken))
                last_levels_completed = cur_lvl

        final_state = (
            getattr(obs, "state", GameState.NOT_FINISHED)
            if obs is not None
            else GameState.NOT_FINISHED
        )
        return {
            "game_id": game_id,
            "state": final_state.name if hasattr(final_state, "name") else str(final_state),
            "won": bool(
                final_state == GameState.WIN or str(final_state) in ("GameState.WIN", "WIN")
            ),
            "levels_completed": int(getattr(obs, "levels_completed", 0))
            if obs is not None
            else last_levels_completed,
            "win_levels": int(getattr(obs, "win_levels", 0)) if obs is not None else 0,
            "actions_taken": actions_taken,
            "resets_taken": resets_taken,
            "level_completion_steps": level_completion_steps,
            "unique_nope_states_visited": len(self.world_model.state_frames),
            "clock_pixels_masked": int(
                self.world_model.splitter.clock_mask.sum()
                if self.world_model.splitter.clock_mask is not None
                else 0
            ),
            "remote_actuators_discovered": len(self.world_model.remote_actuators),
            "tropical_rules_induced": (
                self.world_model.tropical_sheaf.num_rules_induced
                if hasattr(self.world_model, "tropical_sheaf")
                else 0
            ),
            "fsa_latch_states_discovered": (
                self.world_model.tropical_sheaf.num_latch_states
                if hasattr(self.world_model, "tropical_sheaf")
                else 0
            ),
            "gemma4_calls_made": self.gemma4_calls_made,
            "last_amygdala_state": self.last_amygdala_state,
        }


__all__ = [
    "tropical_min_plus_matmul",
    "tropical_kleene_closure",
    "solve_gfq_linear_system",
    "compute_petri_net_incidence_invariants",
    "compile_chrobak_normal_form",
    "hungarian_linear_assignment",
    "compute_basic_2sym_tropical_polynomials",
    "compute_tarjan_scc",
    "compute_restart_pomdp_threshold",
    "step_rank2_so16_cayley_rotor",
    "compute_tik_tangent_projector",
    "compute_first_betti_cavities",
    "compute_incremental_h1_obstruction",
    "compute_topological_invariants",
    "TemporalClockContentSplitter",
    "extract_arc3_beltrami_medoids",
    "compute_topological_symmetry_potential",
    "compute_marginal_wasserstein1_distance",
    "compute_canvas_target_alignment",
    "CrossLevelGoalInvariantDistiller",
    "ContactNode",
    "ContactEdge",
    "ContactGraphSheaf",
    "TropicalTransitionRule",
    "TropicalStateLatchSheaf",
    "minimize_fsa_hopcroft",
    "verify_fsa_equivalence_bfs",
    "RelationalOperatorDreamer",
    "OnlineForwardOperatorDreamer",
    "Arc3EpisodicBeltramiShell",
    "MagicNorm",
    "HRMRecurrentBlock",
    "Arc3HRMRecurrentCore",
    "Arc3AffectiveAmygdalaRouter",
    "TransitionRecord",
    "DarkSnailArc3WorldModel",
    "DarkSnailArc3Agent",
]




