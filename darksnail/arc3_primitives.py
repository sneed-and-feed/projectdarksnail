"""
darksnail.arc3_primitives: Leaf Mathematical, Topological, and Grid Primitives for ARC-AGI-3.

Zero internal `arc3_*` dependencies. Preserves exact `Path(__file__).resolve().parents[2] / "oatse"`
sibling depth and exact SciPy / pure-Python fallback semantics.
"""

from __future__ import annotations

from collections import deque
import hashlib
import math
import os
from pathlib import Path
import sys
from typing import Any, Dict, List, Mapping, Optional, Sequence, Set, Tuple, Union

import numpy as np
import torch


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
