"""
darksnail.goal_distiller_v5: Domain-General Stall-Activated Goal Distillation, Cross-Reset Prefix Tabu,
Action Equivalence Pruning, and Guided Multi-Step Beam Planning (DarkSnail v0.5.0, Option 3).

Strictly zero-leakage and 100% game-agnostic (ARC3_INTEGRITY_MANIFEST compliant):
  - ZERO game-ID branching or environment-specific priors.
  - Designed for Stall-Activated Fallback execution so solved levels retain 100% zero-regression parity
    while stalled levels gain full-strength relational goal heuristics, cross-reset dead-basin closure,
    and guided multi-step search (optionally fused with Option 4 VLM executable goal heuristics and
    SphericalForkJEPASidecar multi-step rollouts).

Components:
  1. `extract_color_roles` & `format_topological_hud`: Pure-NumPy domain-general role resolver
     (`ego`, `rarest_non_ego`, `immobile_target`, `multi_component`, `movable_non_ego`,
     `matched_pair_minor`, `matched_pair_major`) and compact 3-line Topological HUD (`<= 70` tokens).
  2. `CrossLevelRelationalGoalDistiller`: Records `(F_init, F_before_win, action, F_win)` on solved
     levels 1..k, induces 100%-consistent universal win predicates across 14 relational families
     (10 concrete + 4 S16 palette-permutation-invariant role families: `role_eliminated`,
     `role_contact`, `role_merge`, `role_align_bbox`), and compiles a fast normalized distance
     heuristic `H_goal(frame_nope) -> float in [0, 1]`.
  3. `CrossResetPrefixTabu`: Tracks cross-reset prefix & state-action trajectories on a stalled level,
     performs backward dead-basin closure over observed transitions, and steers post-reset exploration
     onto untried sibling branches (never banning the last legal exit from `init_hash`).
  4. `ActionEquivalencePruner`: Deduplicates redundant click/action candidates via `(color, shape, D4-orbit)`
     equivalence classes when stalled on high-branching boards.
  5. `StallGuidedBeamPlanner`: Multi-step (`depth <= 6`) forward beam search minimizing fused
     `H_goal + VLM executable_goal_heuristic` with `CrossResetPrefixTabu` and optional JEPA lookahead.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field
import math
from typing import Any, Callable, Dict, Iterable, List, Mapping, Optional, Sequence, Set, Tuple, Union

import numpy as np

from .jepa_sidecar import _fast_extract_4cc, hash_grid_fast


ActionKey = Union[int, Tuple[int, int, int]]


# ============================================================================
# Fast Domain-General Relational Grid Summary
# ============================================================================


@dataclass
class RelationalGridSummary:
    shape: Tuple[int, int]
    bg_color: int
    color_counts: np.ndarray  # (16,) int64
    present_colors: Tuple[int, ...]
    comp_counts: Dict[int, int]  # color -> beta_0(color)
    color_bboxes: Dict[int, Tuple[int, int, int, int]]  # color -> (y0, x0, y1, x1)
    color_centroids: Dict[int, Tuple[float, float]]  # color -> (cy, cx)
    color_min_dist: Dict[Tuple[int, int], float]  # (c1, c2) with c1 < c2 -> min bbox L_inf gap
    rarest_color: Optional[int]
    total_fg_components: int
    color_first_yx: Dict[int, Tuple[int, int]] = field(default_factory=dict)  # color -> first raster (y, x)


def _bbox_chebyshev_gap(
    b1: Tuple[int, int, int, int], b2: Tuple[int, int, int, int]
) -> float:
    dy = max(0, max(b1[0] - b2[2], b2[0] - b1[2]))
    dx = max(0, max(b1[1] - b2[3], b2[1] - b1[3]))
    return float(max(dy, dx))


def _bbox_containment_ratio(
    inner: Tuple[int, int, int, int], outer: Tuple[int, int, int, int]
) -> float:
    iy0 = max(inner[0], outer[0])
    ix0 = max(inner[1], outer[1])
    iy1 = min(inner[2], outer[2])
    ix1 = min(inner[3], outer[3])
    if iy1 < iy0 or ix1 < ix0:
        return 0.0
    inter = float((iy1 - iy0 + 1) * (ix1 - ix0 + 1))
    inner_area = float(max(1, (inner[2] - inner[0] + 1) * (inner[3] - inner[1] + 1)))
    return float(np.clip(inter / inner_area, 0.0, 1.0))


def _bbox_l1_dist(
    b1: Tuple[int, int, int, int], b2: Tuple[int, int, int, int]
) -> float:
    return 0.5 * float(
        abs(int(b1[0]) - int(b2[0]))
        + abs(int(b1[1]) - int(b2[1]))
        + abs(int(b1[2]) - int(b2[2]))
        + abs(int(b1[3]) - int(b2[3]))
    )


COLOR_ROLE_NAMES: Tuple[str, ...] = (
    "ego",
    "rarest_non_ego",
    "immobile_target",
    "multi_component",
    "movable_non_ego",
    "matched_pair_minor",
    "matched_pair_major",
)


def extract_color_roles(
    summary: RelationalGridSummary,
    ego_colors: Optional[Iterable[int]] = None,
    moved_colors: Optional[Iterable[int]] = None,
) -> Dict[str, Optional[int]]:
    """
    Resolves 7 domain-general, strictly S16 palette-permutation-equivariant structural color roles
    from a `RelationalGridSummary` (tie-breaking strictly by raster-first coordinate `color_first_yx[c]`,
    never by raw color ID):
      - `"ego"`: primary player/controllable sprite color (resolved strictly from explicit
        `ego_colors`; `None` when `ego_colors` is not provided).
      - `"rarest_non_ego"`: non-ego foreground color with minimum pixel count.
      - `"immobile_target"`: smallest static (non-moved) non-ego foreground color.
      - `"multi_component"`: foreground color with `beta_0 >= 2` (prioritizing non-ego moved
        multi-component targets, then highest `beta_0`, then smallest pixel count).
      - `"movable_non_ego"`: smallest non-ego foreground color observed in `moved_colors`.
      - `"matched_pair_minor"` / `"matched_pair_major"`: distinct non-ego foreground color pair
        ordered by pixel count (`minor <= major`) suitable for count-equalization or paired alignment.
    """
    present = list(summary.present_colors)
    present_set = set(present)
    ego_set = {int(c) for c in (ego_colors or ()) if int(c) in present_set}
    moved_set = {int(c) for c in (moved_colors or ()) if int(c) in present_set}

    def _cnt(c: int) -> int:
        return int(summary.color_counts[c])

    def _b0(c: int) -> int:
        return int(summary.comp_counts.get(c, 0))

    def _fyx(c: int) -> Tuple[int, int]:
        yx = summary.color_first_yx.get(c)
        if yx is not None:
            return yx
        bb = summary.color_bboxes.get(c)
        if bb is not None:
            return (int(bb[0]), int(bb[1]))
        return (10**6, 10**6)

    # 1. ego (only resolved from explicit ego_colors so non-ego movable/eliminated targets are never hijacked)
    resolved_ego: Optional[int] = (
        min(ego_set, key=lambda c: (_cnt(c), _b0(c), _fyx(c))) if ego_set else None
    )

    eff_ego_set = set(ego_set)
    non_ego = [c for c in present if c not in eff_ego_set]

    # 2. rarest_non_ego
    rarest_non_ego: Optional[int] = (
        min(non_ego, key=lambda c: (_cnt(c), _b0(c), _fyx(c))) if non_ego else None
    )

    # 3. movable_non_ego
    mov_non_ego = [c for c in non_ego if c in moved_set]
    movable_non_ego: Optional[int] = (
        min(mov_non_ego, key=lambda c: (_cnt(c), _b0(c), _fyx(c))) if mov_non_ego else None
    )

    # 4. immobile_target (smallest static non-ego foreground color)
    immob_non_ego = [c for c in non_ego if c not in moved_set]
    immobile_target: Optional[int] = (
        min(immob_non_ego, key=lambda c: (_cnt(c), _b0(c), _fyx(c))) if immob_non_ego else None
    )

    # 5. multi_component (beta_0 >= 2; prioritize non-ego, then moved, then highest beta_0 & smallest area)
    mc_non_ego = [c for c in non_ego if _b0(c) >= 2]
    mc_pool = mc_non_ego if mc_non_ego else [c for c in present if _b0(c) >= 2]
    multi_component: Optional[int] = (
        min(mc_pool, key=lambda c: (0 if c in moved_set else 1, -_b0(c), _cnt(c), _fyx(c)))
        if mc_pool
        else None
    )

    # 6 & 7. matched_pair_minor / matched_pair_major
    matched_minor: Optional[int] = None
    matched_major: Optional[int] = None
    if len(non_ego) >= 2:
        grid_area = max(1, int(summary.shape[0]) * int(summary.shape[1]))
        non_wall = [c for c in non_ego if _cnt(c) < 0.25 * float(grid_area)]
        pair_pool = non_wall if len(non_wall) >= 2 else non_ego
        if movable_non_ego is not None and movable_non_ego in pair_pool:
            others = [c for c in pair_pool if c != movable_non_ego]
            diff_others = [c for c in others if _cnt(c) != _cnt(movable_non_ego)]
            if diff_others:
                larger = [c for c in diff_others if _cnt(c) > _cnt(movable_non_ego)]
                partner_pool = larger if larger else diff_others
                partner = min(
                    partner_pool,
                    key=lambda c: (abs(_cnt(c) - _cnt(movable_non_ego)), _cnt(c), _b0(c), _fyx(c)),
                )
            else:
                partner = min(others, key=lambda c: (_cnt(c), _b0(c), _fyx(c)))
            a, b = sorted((movable_non_ego, partner), key=lambda c: (_cnt(c), _b0(c), _fyx(c)))
            matched_minor, matched_major = int(a), int(b)
        else:
            best_pair: Optional[Tuple[int, int]] = None
            best_key: Optional[Tuple[int, int, int, Tuple[int, int], Tuple[int, int]]] = None
            for i in range(len(pair_pool)):
                for j in range(i + 1, len(pair_pool)):
                    c1, c2 = sorted((pair_pool[i], pair_pool[j]), key=lambda c: (_cnt(c), _b0(c), _fyx(c)))
                    diff = abs(_cnt(c2) - _cnt(c1))
                    key = (diff, _cnt(c1) + _cnt(c2), _b0(c1) + _b0(c2), _fyx(c1), _fyx(c2))
                    if best_key is None or key < best_key:
                        best_key = key
                        best_pair = (int(c1), int(c2))
            if best_pair is not None:
                matched_minor, matched_major = best_pair

    return {
        "ego": resolved_ego,
        "rarest_non_ego": rarest_non_ego,
        "immobile_target": immobile_target,
        "multi_component": multi_component,
        "movable_non_ego": movable_non_ego,
        "matched_pair_minor": matched_minor,
        "matched_pair_major": matched_major,
    }


def format_topological_hud(
    frame_nope: np.ndarray,
    ego_colors: Optional[Iterable[int]] = None,
    moved_colors: Optional[Iterable[int]] = None,
    max_colors: int = 6,
    *,
    roles_reference_frame: Optional[np.ndarray] = None,
) -> str:
    """
    Pure-NumPy 3-line Topological HUD (`<= 70` tokens) summarizing exact per-color connected
    components (`b0`), pixel count (`px`), union bounding box (`bb`), centroid (`ctr`),
    top-4 smallest non-background pairwise Chebyshev gaps (`GAPS:`), and resolved structural
    roles (`ROLES:`).

    When `roles_reference_frame` is provided (e.g., the level's initial frame `frames[0]`),
    `ROLES:` is anchored to `roles_reference_frame` so mid-level shrinking/merging roles
    stay 100% consistent with `verify_goal_predicate(..., reference_frame=frames[0])`.
    """
    summary = extract_relational_grid_summary(frame_nope)
    roles_summary = (
        extract_relational_grid_summary(roles_reference_frame)
        if roles_reference_frame is not None
        else summary
    )
    roles = extract_color_roles(roles_summary, ego_colors=ego_colors, moved_colors=moved_colors)

    def _fyx(c: int) -> Tuple[int, int]:
        return summary.color_first_yx.get(c, (10**6, 10**6))

    cap = max(1, min(6, int(max_colors)))
    role_color_set = {c for c in roles.values() if c is not None}
    ordered_colors = sorted(
        summary.present_colors,
        key=lambda c: (0 if c in role_color_set else 1, int(summary.color_counts[c]), _fyx(c)),
    )[:cap]

    # Line 1: TOPO: c<id> b0_<n> px_<area> bb_<y0>_<x0>_<y1>_<x1> ctr_<cy>_<cx>
    topo_entries: List[str] = []
    for c in ordered_colors:
        b0 = int(summary.comp_counts.get(c, 0))
        px = int(summary.color_counts[c])
        y0, x0, y1, x1 = summary.color_bboxes.get(c, (0, 0, 0, 0))
        cy, cx = summary.color_centroids.get(c, (0.0, 0.0))
        topo_entries.append(
            f"c{c} b0_{b0} px_{px} bb_{y0}_{x0}_{y1}_{x1} ctr_{int(round(cy))}_{int(round(cx))}"
        )
    topo_line = "TOPO: " + (" ".join(topo_entries) if topo_entries else "none")

    # Line 2: GAPS: top-4 smallest non-bg Chebyshev gaps (S16-equivariant coordinate tie-break)
    gap_items = sorted(
        summary.color_min_dist.items(),
        key=lambda kv: (
            float(kv[1]),
            min(_fyx(kv[0][0]), _fyx(kv[0][1])),
            max(_fyx(kv[0][0]), _fyx(kv[0][1])),
        ),
    )[:4]
    gap_entries = [f"c{c1}_c{c2}={int(round(d))}" for (c1, c2), d in gap_items]
    gaps_line = "GAPS: " + (" ".join(gap_entries) if gap_entries else "none")

    # Line 3: ROLES: resolved non-None role -> color map
    role_entries = [
        f"{rname}=c{roles[rname]}"
        for rname in COLOR_ROLE_NAMES
        if roles.get(rname) is not None
    ]
    roles_line = "ROLES: " + (" ".join(role_entries) if role_entries else "none")

    return f"{topo_line}\n{gaps_line}\n{roles_line}"


def _compute_global_symmetries(grid: np.ndarray) -> Dict[str, float]:
    """Computes exact 4-axis global symmetry scores in [0, 1] (pure NumPy, <0.05 ms)."""
    h, w = int(grid.shape[0]), int(grid.shape[1])
    if h < 4 or w < 4:
        return {"tb_flip": 0.0, "lr_flip": 0.0, "tb_id": 0.0, "lr_id": 0.0}
    my = h // 2
    mx = w // 2
    return {
        "tb_flip": float(np.mean(grid == grid[::-1, :])),
        "lr_flip": float(np.mean(grid == grid[:, ::-1])),
        "tb_id": float(np.mean(grid[:my, :] == grid[h - my :, :])),
        "lr_id": float(np.mean(grid[:, :mx] == grid[:, w - mx :])),
    }


def _detect_symmetric_subpanels(
    grid: np.ndarray, bg_color: int
) -> Optional[Tuple[Tuple[int, int, int, int], Tuple[int, int, int, int]]]:
    """
    Domain-general detector for a pair of disjoint, equal-size rectangular sub-regions
    (e.g., left/right or top/bottom reference-vs-playfield halves) without any hardcoded coords.
    """
    h, w = int(grid.shape[0]), int(grid.shape[1])
    if h < 8 or w < 8:
        return None
    # Check horizontal and vertical halves if both halves contain non-background content
    mid_y = h // 2
    mid_x = w // 2
    best_pair: Optional[Tuple[Tuple[int, int, int, int], Tuple[int, int, int, int]]] = None
    best_score = 0.0
    candidates = [
        ((0, 0, h, mid_x), (0, w - mid_x, h, w)),
        ((0, 0, mid_y, w), (h - mid_y, 0, h, w)),
    ]
    for b1, b2 in candidates:
        p1 = grid[b1[0] : b1[2], b1[1] : b1[3]]
        p2 = grid[b2[0] : b2[2], b2[1] : b2[3]]
        if p1.shape != p2.shape:
            continue
        fg1 = int(np.sum(p1 != bg_color))
        fg2 = int(np.sum(p2 != bg_color))
        if fg1 < 8 or fg2 < 8:
            continue
        # Similarity in color palette + non-trivial partial overlap indicates paired subpanels
        c1 = set(np.unique(p1).tolist()) - {bg_color}
        c2 = set(np.unique(p2).tolist()) - {bg_color}
        jaccard = float(len(c1 & c2)) / float(max(1, len(c1 | c2)))
        match_frac = float(np.mean(p1 == p2))
        if jaccard >= 0.50 and 0.40 <= match_frac < 0.999:
            sc = jaccard + match_frac
            if sc > best_score:
                best_score = sc
                best_pair = (b1, b2)
    return best_pair


def _d4_transforms(patch: np.ndarray) -> List[np.ndarray]:
    """Generates the 8 dihedral ($D_4$) symmetries of a 2D patch in deterministic order."""
    out: List[np.ndarray] = []
    for k in range(4):
        rot = np.rot90(patch, k)
        out.append(rot)
        out.append(np.fliplr(rot))
    return out


def _s16_bijective_hamming(p1: np.ndarray, p2: np.ndarray, bg_color: int) -> float:
    """
    Computes normalized pixel Hamming distance in `[0, 1]` between equal-shape `p1` and `p2`
    under the optimal greedy $S_{16}$ bijective color map (fixing `bg_color -> bg_color`).
    """
    if p1.shape != p2.shape or p1.size == 0:
        return 1.0
    a1 = np.clip(p1.ravel(), 0, 15)
    a2 = np.clip(p2.ravel(), 0, 15)
    cooc = np.bincount((a2 << 4) | a1, minlength=256).reshape(16, 16)
    bg = int(bg_color)
    matched = int(cooc[bg, bg]) if 0 <= bg <= 15 else 0
    used_src: Set[int] = {bg}
    used_dst: Set[int] = {bg}
    pairs: List[Tuple[int, int, int]] = []
    for c2 in range(16):
        if c2 == bg:
            continue
        for c1 in range(16):
            if c1 == bg:
                continue
            cnt = int(cooc[c2, c1])
            if cnt > 0:
                pairs.append((cnt, c2, c1))
    pairs.sort(key=lambda item: (-item[0], item[1], item[2]))
    for cnt, c2, c1 in pairs:
        if c2 not in used_src and c1 not in used_dst:
            used_src.add(c2)
            used_dst.add(c1)
            matched += cnt
    return float(1.0 - float(matched) / float(p1.size))


def _crop_fg_bbox(patch: np.ndarray, bg_color: int) -> Optional[np.ndarray]:
    ys, xs = np.nonzero(patch != bg_color)
    if ys.size < 4:
        return None
    return patch[int(ys.min()) : int(ys.max()) + 1, int(xs.min()) : int(xs.max()) + 1]


def _subpanel_d4_distance(
    grid: np.ndarray, bg_color: int, axis: str, mode: str, d4_idx: int
) -> Optional[float]:
    h, w = int(grid.shape[0]), int(grid.shape[1])
    if h < 8 or w < 8:
        return None
    if axis == "lr":
        mx = w // 2
        p1, p2 = grid[:, :mx], grid[:, w - mx :]
    elif axis == "tb":
        my = h // 2
        p1, p2 = grid[:my, :], grid[h - my :, :]
    else:
        return None
    if int(np.sum(p1 != bg_color)) < 4 or int(np.sum(p2 != bg_color)) < 4:
        return None
    idx = int(d4_idx) % 8
    if mode == "full":
        tp2 = _d4_transforms(p2)[idx]
        if tp2.shape != p1.shape:
            return None
        return _s16_bijective_hamming(p1, tp2, bg_color)
    if mode == "crop":
        c1 = _crop_fg_bbox(p1, bg_color)
        c2 = _crop_fg_bbox(p2, bg_color)
        if c1 is None or c2 is None:
            return None
        tc2 = _d4_transforms(c2)[idx]
        ch = max(int(c1.shape[0]), int(tc2.shape[0]))
        cw = max(int(c1.shape[1]), int(tc2.shape[1]))
        pad1 = np.full((ch, cw), int(bg_color), dtype=np.int32)
        pad2 = np.full((ch, cw), int(bg_color), dtype=np.int32)
        pad1[: c1.shape[0], : c1.shape[1]] = c1
        pad2[: tc2.shape[0], : tc2.shape[1]] = tc2
        return _s16_bijective_hamming(pad1, pad2, bg_color)
    return None


def _detect_best_d4_subpanel_win(
    f_init: np.ndarray, f_win: np.ndarray, bg_color: int
) -> Optional[Tuple[str, str, int, float, float]]:
    """Finds the best `(axis, mode, d4_idx, h_init, h_win)` where `h_win <= 0.01 < h_init`."""
    if f_init.shape != f_win.shape:
        return None
    best: Optional[Tuple[Tuple[Any, ...], Tuple[str, str, int, float, float]]] = None
    for axis in ("lr", "tb"):
        for mode in ("full", "crop"):
            for d4_idx in range(8):
                hi = _subpanel_d4_distance(f_init, bg_color, axis, mode, d4_idx)
                hw = _subpanel_d4_distance(f_win, bg_color, axis, mode, d4_idx)
                if hi is None or hw is None:
                    continue
                if hw <= 0.01 and hi > 0.01 and (hi - hw) >= 0.01:
                    rank = (0 if mode == "full" else 1, hw, -(hi - hw), axis, d4_idx)
                    if best is None or rank < best[0]:
                        best = (rank, (axis, mode, d4_idx, hi, hw))
    return best[1] if best is not None else None


def _compute_region_uniformity_distance(
    grid: np.ndarray,
    bg_color: int,
    static_wall_colors: Set[int],
    target_color: Optional[int] = None,
) -> Tuple[float, Optional[int]]:
    """
    Computes the fraction of mutable non-background non-wall foreground cells differing from
    `target_color` (or `1.0 - max_color_share` when `target_color is None`).
    """
    fg_mask = grid != int(bg_color)
    for wc in static_wall_colors:
        fg_mask &= grid != int(wc)
    total = int(np.sum(fg_mask))
    if total < 4:
        return (1.0, None)
    vals = grid[fg_mask]
    if target_color is not None:
        tc = int(target_color)
        same = int(np.sum(vals == tc))
        return (float(total - same) / float(total), tc)
    uvals, ucnts = np.unique(vals, return_counts=True)
    best_i = int(np.argmax(ucnts))
    dom_col = int(uvals[best_i])
    return (float(1.0 - float(ucnts[best_i]) / float(total)), dom_col)


def _is_exact_d4_binary_match(grid: np.ndarray, color_a: int, color_b: int) -> bool:
    """True iff the tight bounding-box binary masks of `color_a` and `color_b` match under $D_4$."""
    ya, xa = np.nonzero(grid == int(color_a))
    yb, xb = np.nonzero(grid == int(color_b))
    if ya.size == 0 or yb.size == 0 or ya.size != yb.size:
        return False
    ma = grid[int(ya.min()) : int(ya.max()) + 1, int(xa.min()) : int(xa.max()) + 1] == int(color_a)
    mb = grid[int(yb.min()) : int(yb.max()) + 1, int(xb.min()) : int(xb.max()) + 1] == int(color_b)
    for t_mb in _d4_transforms(mb):
        if t_mb.shape == ma.shape and bool(np.array_equal(t_mb, ma)):
            return True
    return False


def _detect_static_wall_colors_v07(
    grid: np.ndarray,
    bg: int,
    target_color: int,
    reference_grid: Optional[np.ndarray],
    moved_colors: Set[int],
) -> Set[int]:
    """Pure-NumPy mirror of static border / hollow enclosing wall detection for `goal_uniform_color`."""
    h, w = int(grid.shape[0]), int(grid.shape[1])
    has_ref = reference_grid is not None and reference_grid.shape == grid.shape
    ref_same = has_ref and bool(np.array_equal(grid, reference_grid))
    tgt_ys, tgt_xs = np.nonzero(grid == int(target_color))
    has_tgt = tgt_ys.size > 0
    ty0, ty1 = (int(tgt_ys.min()), int(tgt_ys.max())) if has_tgt else (0, 0)
    tx0, tx1 = (int(tgt_xs.min()), int(tgt_xs.max())) if has_tgt else (0, 0)

    rim_mask = np.zeros((h, w), dtype=bool)
    rim_t = 1 if min(h, w) < 12 else 2
    rim_mask[:rim_t, :] = True
    rim_mask[h - rim_t :, :] = True
    rim_mask[:, :rim_t] = True
    rim_mask[:, w - rim_t :] = True

    walls: Set[int] = set()
    counts = np.bincount(grid.ravel(), minlength=16)
    min_dim_half = max(4, min(h, w) // 2)
    for c in range(16):
        if c == bg or c == target_color or int(counts[c]) == 0 or c in moved_colors:
            continue
        cmask = grid == c
        if has_ref and not ref_same and not bool(np.array_equal(cmask, reference_grid == c)):
            continue
        rim_cnt = int(np.count_nonzero(cmask & rim_mask))
        if rim_cnt >= 4 and (rim_cnt >= min_dim_half or float(rim_cnt) >= 0.25 * float(counts[c])):
            walls.add(c)
            continue
        if has_tgt:
            ys, xs = np.nonzero(cmask)
            wy0, wy1 = int(ys.min()), int(ys.max())
            wx0, wx1 = int(xs.min()), int(xs.max())
            if wy0 < ty0 and ty1 < wy1 and wx0 < tx0 and tx1 < wx1:
                bbox_area = max(1, (wy1 - wy0 + 1) * (wx1 - wx0 + 1))
                if float(counts[c]) / float(bbox_area) <= 0.75:
                    walls.add(c)
    return walls


def enrich_prior_win_summary_v07(
    summary_dict: Dict[str, Any],
    f_init: np.ndarray,
    f_win: np.ndarray,
) -> Dict[str, Any]:
    """
    Domain-generally enriches a prior-win summary dict with exact `matched_pattern_pairs`
    (`pat=`) and `uniform_colors` (`uni=`, plus background-conserved `clr=`/`seq=` suppression)
    so Phase-1 synthetic prompts and Phase-2 live ARC-AGI-3 prompts maintain 100% parity.
    """
    arr_i = np.asarray(f_init, dtype=np.int32)
    arr_w = np.asarray(f_win, dtype=np.int32)
    if arr_i.ndim == 3:
        arr_i = arr_i[-1]
    if arr_w.ndim == 3:
        arr_w = arr_w[-1]
    if arr_i.shape != arr_w.shape or arr_i.ndim != 2:
        return summary_dict
    arr_i = np.clip(arr_i, 0, 15)
    arr_w = np.clip(arr_w, 0, 15)

    init_counts = np.bincount(arr_i.ravel(), minlength=16)
    win_counts = np.bincount(arr_w.ravel(), minlength=16)
    bg = int(np.argmax(init_counts))
    diff = arr_i != arr_w
    moved: Set[int] = set()
    if np.any(diff):
        for c in np.unique(arr_i[diff]):
            if int(c) != bg:
                moved.add(int(c))
        for c in np.unique(arr_w[diff]):
            if int(c) != bg:
                moved.add(int(c))

    present = [c for c in range(16) if c != bg and int(init_counts[c]) > 0 and int(win_counts[c]) > 0]
    pat_pairs: List[Tuple[int, int]] = []
    for i in range(len(present)):
        ca = present[i]
        for j in range(i + 1, len(present)):
            cb = present[j]
            if int(win_counts[ca]) != int(win_counts[cb]) or int(win_counts[ca]) < 3:
                continue
            if ca not in moved and cb not in moved:
                continue
            if _is_exact_d4_binary_match(arr_w, ca, cb) and not _is_exact_d4_binary_match(arr_i, ca, cb):
                pat_pairs.append((ca, cb))
    if pat_pairs and not summary_dict.get("matched_pattern_pairs"):
        summary_dict["matched_pattern_pairs"] = pat_pairs[:2]

    uni_cols: List[int] = []
    win_bg = int(np.argmax(win_counts))
    for c in present:
        if c not in moved:
            continue
        walls_i = _detect_static_wall_colors_v07(arr_i, bg, c, arr_i, moved)
        walls_w = _detect_static_wall_colors_v07(arr_w, win_bg, c, arr_i, moved)
        h_i = sum(int(init_counts[k]) for k in range(16) if k != bg and k != c and k not in walls_i)
        h_w = sum(int(win_counts[k]) for k in range(16) if k != win_bg and k != c and k not in walls_w)
        if h_w == 0 and h_i > 0:
            uni_cols.append(c)
    if uni_cols and not summary_dict.get("uniform_colors"):
        summary_dict["uniform_colors"] = uni_cols[:2]
        if int(init_counts[bg]) == int(win_counts[bg]):
            summary_dict["cleared_colors"] = []
            summary_dict["eliminated_colors"] = []
            summary_dict["sequence_pairs"] = []
    return summary_dict


def extract_relational_grid_summary(
    frame_nope: np.ndarray,
    *,
    bg_color: Optional[int] = None,
) -> RelationalGridSummary:
    arr = np.asarray(frame_nope, dtype=np.int32)
    if arr.ndim == 3:
        arr = arr[-1]
    arr = np.clip(arr, 0, 15)
    h, w = int(arr.shape[0]), int(arr.shape[1])

    vals, first_idx, cnts = np.unique(arr.ravel(), return_index=True, return_counts=True)
    counts = np.zeros(16, dtype=np.int64)
    color_first_yx: Dict[int, Tuple[int, int]] = {}
    for v_raw, idx_raw, cnt_raw in zip(vals.tolist(), first_idx.tolist(), cnts.tolist()):
        vi = int(v_raw)
        counts[vi] = int(cnt_raw)
        color_first_yx[vi] = (int(idx_raw // w), int(idx_raw % w))
    bg = (
        int(bg_color)
        if bg_color is not None
        else min(color_first_yx.keys(), key=lambda c: (-int(counts[c]), color_first_yx[c]))
    )

    comps, _ = _fast_extract_4cc(arr, max_components=64, min_area=1)
    comp_counts: Dict[int, int] = {}
    comp_boxes_by_color: Dict[int, List[Tuple[int, int, int, int]]] = {}
    color_bboxes: Dict[int, Tuple[int, int, int, int]] = {}
    color_sum_y: Dict[int, float] = {}
    color_sum_x: Dict[int, float] = {}
    color_area: Dict[int, int] = {}

    for area, y0, x0, y1, x1, col, cy, cx in comps:
        if col == bg:
            continue
        comp_counts[col] = comp_counts.get(col, 0) + 1
        comp_boxes_by_color.setdefault(col, []).append((y0, x0, y1, x1))
        if col not in color_bboxes:
            color_bboxes[col] = (y0, x0, y1, x1)
        else:
            py0, px0, py1, px1 = color_bboxes[col]
            color_bboxes[col] = (min(py0, y0), min(px0, x0), max(py1, y1), max(px1, x1))
        color_sum_y[col] = color_sum_y.get(col, 0.0) + cy * float(area)
        color_sum_x[col] = color_sum_x.get(col, 0.0) + cx * float(area)
        color_area[col] = color_area.get(col, 0) + int(area)

    present = tuple(sorted(c for c in range(16) if c != bg and counts[c] > 0))
    color_centroids: Dict[int, Tuple[float, float]] = {}
    for col in present:
        if col in color_area and color_area[col] > 0:
            color_centroids[col] = (
                color_sum_y[col] / float(color_area[col]),
                color_sum_x[col] / float(color_area[col]),
            )
        else:
            ys, xs = np.nonzero(arr == col)
            if ys.size > 0:
                color_centroids[col] = (float(ys.mean()), float(xs.mean()))
                color_bboxes[col] = (int(ys.min()), int(xs.min()), int(ys.max()), int(xs.max()))
                comp_counts[col] = max(1, comp_counts.get(col, 0))
                comp_boxes_by_color.setdefault(col, []).append(color_bboxes[col])

    # Pairwise minimum Chebyshev gap between component bboxes of distinct colors
    color_min_dist: Dict[Tuple[int, int], float] = {}
    for i in range(len(present)):
        c1 = present[i]
        b_list1 = comp_boxes_by_color.get(c1, [])
        if not b_list1:
            continue
        for j in range(i + 1, len(present)):
            c2 = present[j]
            b_list2 = comp_boxes_by_color.get(c2, [])
            if not b_list2:
                continue
            best_d = 1e6
            for b1 in b_list1[:8]:
                for b2 in b_list2[:8]:
                    d = _bbox_chebyshev_gap(b1, b2)
                    if d < best_d:
                        best_d = d
                        if best_d <= 0.0:
                            break
                if best_d <= 0.0:
                    break
            color_min_dist[(c1, c2)] = best_d

    rarest_color: Optional[int] = None
    if present:
        rarest_color = min(present, key=lambda c: (int(counts[c]), color_first_yx.get(c, (h, w))))

    return RelationalGridSummary(
        shape=(h, w),
        bg_color=bg,
        color_counts=counts,
        present_colors=present,
        comp_counts=comp_counts,
        color_bboxes=color_bboxes,
        color_centroids=color_centroids,
        color_min_dist=color_min_dist,
        rarest_color=rarest_color,
        total_fg_components=len(comps),
        color_first_yx=color_first_yx,
    )


# ============================================================================
# 1. CrossLevelRelationalGoalDistiller
# ============================================================================


@dataclass
class WinTransitionRecord:
    level_idx: int
    action_key: ActionKey
    init_summary: RelationalGridSummary
    before_summary: RelationalGridSummary
    win_summary: RelationalGridSummary
    ego_colors: Tuple[int, ...] = ()
    moved_colors: Tuple[int, ...] = ()
    init_roles: Dict[str, Optional[int]] = field(default_factory=dict)
    subpanel_pair: Optional[Tuple[Tuple[int, int, int, int], Tuple[int, int, int, int]]] = None
    subpanel_hamming_init: float = 1.0
    subpanel_hamming_win: float = 1.0
    sym_init: Dict[str, float] = field(default_factory=dict)
    sym_win: Dict[str, float] = field(default_factory=dict)
    f_init_nope: Optional[np.ndarray] = None
    f_before_nope: Optional[np.ndarray] = None
    f_win_nope: Optional[np.ndarray] = None
    d4_subpanel_match: Optional[Tuple[str, str, int, float, float]] = None
    static_wall_colors: Tuple[int, ...] = ()
    uniformity_init: float = 1.0
    uniformity_win: float = 1.0


@dataclass
class InducedGoalPredicate:
    kind: str
    params: Dict[str, Any]
    weight: float
    support: int
    description: str


class CrossLevelRelationalGoalDistiller:
    """
    Records observed `(F_init, F_before_win, action, F_win)` transitions on solved levels 1..k,
    automatically induces 100%-consistent universal win predicates across 14 relational families
    (10 concrete + 4 S16 palette-permutation-invariant role families), and compiles a fast
    normalized distance heuristic `H_goal(frame_nope) -> float in [0, 1]` for guiding Level k+1.
    """

    def __init__(
        self,
        enable_role_predicates: bool = True,
        enable_v07_predicates: bool = False,
    ) -> None:
        self.enable_role_predicates: bool = bool(enable_role_predicates)
        self.enable_v07_predicates: bool = bool(enable_v07_predicates)
        self.wins: List[WinTransitionRecord] = []
        self.predicates: List[InducedGoalPredicate] = []
        self.prior_winning_action_types: Set[int] = set()
        self._level_init_summary: Optional[RelationalGridSummary] = None
        self._level_init_frame: Optional[np.ndarray] = None
        self._level_init_subpanels: Optional[
            Tuple[Tuple[int, int, int, int], Tuple[int, int, int, int]]
        ] = None
        self._level_init_subpanel_hamming: float = 1.0
        self._level_init_sym: Dict[str, float] = {}
        self._level_ego_colors: Set[int] = set()
        self._level_moved_colors: Set[int] = set()
        self._pred_observed_min: Dict[int, float] = {}
        self._pred_observed_max: Dict[int, float] = {}
        self._pred_init_vals: Dict[int, float] = {}
        self._observed_h_min: float = 1.0
        self._observed_h_max: float = 0.0
        self._level_obs_count: int = 0
        self._falsified_pred_latches: Set[Tuple[int, str]] = set()
        self._predicate_mirage_strikes: Dict[int, int] = {}
        self.falsified_mirage_states: Set[str] = set()
        self._cache: Dict[Any, float] = {}
        self._all_falsified_cache: Dict[Any, bool] = {}

    def _clear_caches(self) -> None:
        self._cache.clear()
        self._all_falsified_cache.clear()

    def reset_game(self) -> None:
        self.wins.clear()
        self.predicates.clear()
        self.prior_winning_action_types.clear()
        self.reset_level_reference()

    def reset_level_reference(
        self,
        f_init_nope: Optional[np.ndarray] = None,
        *,
        ego_colors: Optional[Iterable[int]] = None,
        moved_colors: Optional[Iterable[int]] = None,
    ) -> None:
        self._clear_caches()
        self._pred_observed_min.clear()
        self._pred_observed_max.clear()
        self._pred_init_vals.clear()
        self._falsified_pred_latches.clear()
        self._predicate_mirage_strikes.clear()
        self.falsified_mirage_states.clear()
        self._observed_h_min = 1.0
        self._observed_h_max = 0.0
        self._level_obs_count = 0
        self._level_ego_colors = {int(c) for c in (ego_colors or ()) if 0 <= int(c) <= 15}
        self._level_moved_colors = {int(c) for c in (moved_colors or ()) if 0 <= int(c) <= 15}
        if f_init_nope is not None:
            arr = np.asarray(f_init_nope, dtype=np.int32)
            self._level_init_frame = arr.copy()
            self._level_init_summary = extract_relational_grid_summary(arr)
            self._level_init_sym = _compute_global_symmetries(arr)
            self._level_init_subpanels = _detect_symmetric_subpanels(
                arr, self._level_init_summary.bg_color
            )
            if self._level_init_subpanels is not None:
                b1, b2 = self._level_init_subpanels
                p1 = arr[b1[0] : b1[2], b1[1] : b1[3]]
                p2 = arr[b2[0] : b2[2], b2[1] : b2[3]]
                self._level_init_subpanel_hamming = max(1e-4, float(np.mean(p1 != p2)))
            else:
                self._level_init_subpanel_hamming = 1.0
        else:
            self._level_init_frame = None
            self._level_init_summary = None
            self._level_init_subpanels = None
            self._level_init_subpanel_hamming = 1.0
            self._level_init_sym = {}

    @property
    def num_wins(self) -> int:
        return len(self.wins)

    @property
    def num_predicates(self) -> int:
        return len(self.predicates)

    @property
    def observed_h_span(self) -> float:
        if self._observed_h_max < self._observed_h_min:
            return 0.0
        return float(max(0.0, self._observed_h_max - self._observed_h_min))

    def record_level_win(
        self,
        f_init_nope: np.ndarray,
        f_before_win_nope: np.ndarray,
        action_key: ActionKey,
        f_win_nope: np.ndarray,
        *,
        level_idx: int = 0,
        ego_colors: Optional[Iterable[int]] = None,
    ) -> List[InducedGoalPredicate]:
        """Records a solved level transition and re-induces universal win predicates."""
        f_init = np.asarray(f_init_nope, dtype=np.int32)
        f_bef = np.asarray(f_before_win_nope, dtype=np.int32)
        f_win = np.asarray(f_win_nope, dtype=np.int32)

        s_init = extract_relational_grid_summary(f_init)
        bg = s_init.bg_color
        s_bef = extract_relational_grid_summary(f_bef, bg_color=bg)
        s_win = extract_relational_grid_summary(f_win, bg_color=bg)

        sp_pair = _detect_symmetric_subpanels(f_init, bg)
        h_init = 1.0
        h_win = 1.0
        if sp_pair is not None:
            b1, b2 = sp_pair
            if f_win.shape == f_init.shape:
                h_init = float(np.mean(f_init[b1[0] : b1[2], b1[1] : b1[3]] != f_init[b2[0] : b2[2], b2[1] : b2[3]]))
                h_win = float(np.mean(f_win[b1[0] : b1[2], b1[1] : b1[3]] != f_win[b2[0] : b2[2], b2[1] : b2[3]]))

        ego_t = tuple(sorted(int(c) for c in ego_colors)) if ego_colors else ()
        moved_set: Set[int] = set()
        for c in s_init.present_colors:
            if (
                int(s_win.color_counts[c]) != int(s_init.color_counts[c])
                or int(s_bef.color_counts[c]) != int(s_init.color_counts[c])
                or s_win.color_bboxes.get(c) != s_init.color_bboxes.get(c)
                or s_bef.color_bboxes.get(c) != s_init.color_bboxes.get(c)
                or (
                    f_init.shape == f_win.shape
                    and bool(np.any((f_init == c) != (f_win == c)))
                )
            ):
                moved_set.add(int(c))
        moved_t = tuple(sorted(moved_set))
        init_roles = extract_color_roles(s_init, ego_colors=ego_t, moved_colors=moved_t)

        win_act_id = int(action_key[0]) if isinstance(action_key, tuple) else int(action_key)
        self.prior_winning_action_types.add(win_act_id)
        sym_init = _compute_global_symmetries(f_init)
        sym_win = _compute_global_symmetries(f_win)
        d4_sp_win: Optional[Tuple[str, str, int, float, float]] = None
        static_wall_t: Tuple[int, ...] = ()
        u_init = 1.0
        u_win = 1.0
        if self.enable_v07_predicates and f_init.shape == f_win.shape:
            d4_sp_win = _detect_best_d4_subpanel_win(f_init, f_win, bg)
            static_walls = {
                int(c)
                for c in s_init.present_colors
                if f_bef.shape == f_init.shape
                and np.array_equal(f_init == c, f_win == c)
                and np.array_equal(f_init == c, f_bef == c)
            }
            static_wall_t = tuple(sorted(static_walls))
            u_init, _ = _compute_region_uniformity_distance(f_init, bg, static_walls)
            u_win, _ = _compute_region_uniformity_distance(f_win, bg, static_walls)
        self.wins.append(
            WinTransitionRecord(
                level_idx=int(level_idx),
                action_key=action_key,
                init_summary=s_init,
                before_summary=s_bef,
                win_summary=s_win,
                ego_colors=ego_t,
                moved_colors=moved_t,
                init_roles=init_roles,
                subpanel_pair=sp_pair,
                subpanel_hamming_init=h_init,
                subpanel_hamming_win=h_win,
                sym_init=sym_init,
                sym_win=sym_win,
                f_init_nope=f_init.copy(),
                f_before_nope=f_bef.copy(),
                f_win_nope=f_win.copy(),
                d4_subpanel_match=d4_sp_win,
                static_wall_colors=static_wall_t,
                uniformity_init=u_init,
                uniformity_win=u_win,
            )
        )
        self._reinduce_predicates()
        self._clear_caches()
        return list(self.predicates)

    def get_prior_win_transitions(
        self, max_wins: int = 4
    ) -> List[Tuple[np.ndarray, np.ndarray, ActionKey, np.ndarray]]:
        """Returns `(F_init, F_before, action, F_win)` tuples for Option-4 `verify_goal_predicate`."""
        out: List[Tuple[np.ndarray, np.ndarray, ActionKey, np.ndarray]] = []
        for w in self.wins[-max(1, int(max_wins)) :]:
            if w.f_init_nope is not None and w.f_before_nope is not None and w.f_win_nope is not None:
                out.append((w.f_init_nope, w.f_before_nope, w.action_key, w.f_win_nope))
        return out

    def _reinduce_predicates(self) -> None:
        self.predicates.clear()
        if not self.wins:
            return

        # 1. color_eliminated (strict) & 2. color_count_decreased (>= 15% shrink, exclude ego)
        all_ego_colors: Set[int] = set()
        for w in self.wins:
            all_ego_colors.update(w.ego_colors)

        for c in range(16):
            if c in all_ego_colors:
                continue
            elig = [w for w in self.wins if c != w.init_summary.bg_color and w.init_summary.color_counts[c] > 0]
            if not elig:
                continue
            elim_ok = all(w.win_summary.color_counts[c] == 0 for w in elig)
            if elim_ok:
                self.predicates.append(
                    InducedGoalPredicate(
                        kind="color_eliminated",
                        params={"color": c},
                        weight=2.00,
                        support=len(elig),
                        description=f"eliminate color {c}",
                    )
                )
            else:
                dec_ok = all(
                    w.win_summary.color_counts[c] <= 0.85 * w.init_summary.color_counts[c]
                    and w.win_summary.color_counts[c] < w.init_summary.color_counts[c]
                    for w in elig
                )
                if dec_ok:
                    self.predicates.append(
                        InducedGoalPredicate(
                            kind="color_count_decreased",
                            params={"color": c},
                            weight=1.10,
                            support=len(elig),
                            description=f"decrease count of color {c}",
                        )
                    )

        # 3. component_count_reduced (beta_0 merge)
        for c in range(16):
            if c in all_ego_colors:
                continue
            elig = [w for w in self.wins if w.init_summary.comp_counts.get(c, 0) >= 2]
            if not elig:
                continue
            if all(
                w.win_summary.comp_counts.get(c, 0) < w.init_summary.comp_counts.get(c, 0)
                for w in elig
            ):
                self.predicates.append(
                    InducedGoalPredicate(
                        kind="component_count_reduced",
                        params={"color": c},
                        weight=1.25,
                        support=len(elig),
                        description=f"reduce beta_0 of color {c}",
                    )
                )

        # 4. component_contact & 5. centroid_docking & 6. bbox_containment (high precision!)
        for c1 in range(16):
            for c2 in range(c1 + 1, 16):
                elig = [
                    w
                    for w in self.wins
                    if (c1, c2) in w.init_summary.color_min_dist
                    and c1 in w.win_summary.color_centroids
                    and c2 in w.win_summary.color_centroids
                ]
                if not elig:
                    continue
                if all(
                    w.init_summary.color_min_dist[(c1, c2)] >= 3.0
                    and w.win_summary.color_min_dist.get((c1, c2), 99.0) <= 1.0
                    for w in elig
                ):
                    self.predicates.append(
                        InducedGoalPredicate(
                            kind="component_contact",
                            params={"color_a": c1, "color_b": c2},
                            weight=1.45,
                            support=len(elig),
                            description=f"bring color {c1} into contact with color {c2}",
                        )
                    )
                elif all(
                    w.init_summary.color_min_dist[(c1, c2)] >= 6.0
                    and w.win_summary.color_min_dist.get((c1, c2), 99.0)
                    <= 0.45 * w.init_summary.color_min_dist[(c1, c2)]
                    for w in elig
                ):
                    self.predicates.append(
                        InducedGoalPredicate(
                            kind="component_contact",
                            params={"color_a": c1, "color_b": c2},
                            weight=1.05,
                            support=len(elig),
                            description=f"reduce gap between color {c1} and color {c2}",
                        )
                    )

                dock_ok = True
                for w in elig:
                    m1_i, m2_i = w.init_summary.color_centroids[c1], w.init_summary.color_centroids[c2]
                    m1_w, m2_w = w.win_summary.color_centroids[c1], w.win_summary.color_centroids[c2]
                    d_i = abs(m1_i[0] - m2_i[0]) + abs(m1_i[1] - m2_i[1])
                    d_w = abs(m1_w[0] - m2_w[0]) + abs(m1_w[1] - m2_w[1])
                    if not (d_i >= 8.0 and d_w <= 4.0 and d_w <= 0.35 * d_i):
                        dock_ok = False
                        break
                if dock_ok:
                    self.predicates.append(
                        InducedGoalPredicate(
                            kind="centroid_docking",
                            params={"color_a": c1, "color_b": c2},
                            weight=1.35,
                            support=len(elig),
                            description=f"dock centroid of color {c1} onto color {c2}",
                        )
                    )

                # Directional bbox containment (either c1 inside c2 or c2 inside c1)
                for inner_c, outer_c in ((c1, c2), (c2, c1)):
                    cont_ok = True
                    for w in elig:
                        bi_in = w.init_summary.color_bboxes.get(inner_c)
                        bi_out = w.init_summary.color_bboxes.get(outer_c)
                        bw_in = w.win_summary.color_bboxes.get(inner_c)
                        bw_out = w.win_summary.color_bboxes.get(outer_c)
                        if not (bi_in and bi_out and bw_in and bw_out):
                            cont_ok = False
                            break
                        r_i = _bbox_containment_ratio(bi_in, bi_out)
                        r_w = _bbox_containment_ratio(bw_in, bw_out)
                        if not (r_i < 0.35 and r_w >= 0.85):
                            cont_ok = False
                            break
                    if cont_ok:
                        self.predicates.append(
                            InducedGoalPredicate(
                                kind="bbox_containment",
                                params={"inner_color": inner_c, "outer_color": outer_c},
                                weight=1.30,
                                support=len(elig),
                                description=f"contain color {inner_c} inside color {outer_c}",
                            )
                        )

        # 7. subpanel_match
        sp_elig = [w for w in self.wins if w.subpanel_pair is not None and w.subpanel_hamming_init > 0.01]
        if sp_elig and all(w.subpanel_hamming_win <= 0.50 * w.subpanel_hamming_init for w in sp_elig):
            self.predicates.append(
                InducedGoalPredicate(
                    kind="subpanel_match",
                    params={},
                    weight=1.80,
                    support=len(sp_elig),
                    description="match paired sub-panels",
                )
            )

        # 9. symmetry_increased (4-axis global symmetry, e.g. tb_flip / lr_flip / half-id, >= 0.08 jump)
        for axis in ("tb_flip", "lr_flip", "tb_id", "lr_id"):
            if all(
                (w.sym_win.get(axis, 0.0) - w.sym_init.get(axis, 0.0)) >= 0.08
                for w in self.wins
            ):
                self.predicates.append(
                    InducedGoalPredicate(
                        kind="symmetry_increased",
                        params={"axis": axis},
                        weight=1.85,
                        support=len(self.wins),
                        description=f"increase global {axis} symmetry",
                    )
                )

        # 10. color_count_equalized (strict near-exact equalization at win)
        for c1 in range(16):
            if c1 in all_ego_colors:
                continue
            for c2 in range(c1 + 1, 16):
                if c2 in all_ego_colors:
                    continue
                elig_eq = [
                    w
                    for w in self.wins
                    if c1 != w.init_summary.bg_color
                    and c2 != w.init_summary.bg_color
                    and w.init_summary.color_counts[c1] > 0
                    and w.init_summary.color_counts[c2] > 0
                    and abs(int(w.init_summary.color_counts[c1]) - int(w.init_summary.color_counts[c2])) >= 8
                ]
                if not elig_eq:
                    continue
                if all(
                    abs(int(w.win_summary.color_counts[c1]) - int(w.win_summary.color_counts[c2])) <= 2
                    for w in elig_eq
                ):
                    self.predicates.append(
                        InducedGoalPredicate(
                            kind="color_count_equalized",
                            params={"color_a": c1, "color_b": c2},
                            weight=1.60,
                            support=len(elig_eq),
                            description=f"equalize pixel counts of colors {c1} and {c2}",
                        )
                    )

        # 8. ego_reach_rare_color (color-agnostic role transfer across levels!)
        ego_elig = [
            w
            for w in self.wins
            if w.ego_colors
            and w.init_summary.rarest_color is not None
            and w.init_summary.rarest_color not in w.ego_colors
        ]
        if ego_elig:
            reach_ok = True
            ego_c_ref = ego_elig[-1].ego_colors[0]
            for w in ego_elig:
                ec = w.ego_colors[0]
                rc = w.init_summary.rarest_color
                if (
                    rc is None
                    or ec not in w.init_summary.color_centroids
                    or rc not in w.init_summary.color_centroids
                ):
                    reach_ok = False
                    break
                m_e_i, m_r_i = w.init_summary.color_centroids[ec], w.init_summary.color_centroids[rc]
                d_i = abs(m_e_i[0] - m_r_i[0]) + abs(m_e_i[1] - m_r_i[1])
                if rc not in w.win_summary.color_centroids:
                    # Target rare color was reached and consumed!
                    continue
                if ec not in w.win_summary.color_centroids:
                    reach_ok = False
                    break
                m_e_w, m_r_w = w.win_summary.color_centroids[ec], w.win_summary.color_centroids[rc]
                d_w = abs(m_e_w[0] - m_r_w[0]) + abs(m_e_w[1] - m_r_w[1])
                if not (d_i >= 4.0 and d_w <= 0.50 * d_i):
                    reach_ok = False
                    break
            if reach_ok:
                self.predicates.append(
                    InducedGoalPredicate(
                        kind="ego_reach_rare_color",
                        params={"ego_color": ego_c_ref},
                        weight=1.05,
                        support=len(ego_elig),
                        description=f"move ego color {ego_c_ref} toward rarest non-ego color",
                    )
                )

        # ------------------------------------------------------------------
        # DarkSnail v0.7.0 Symbolic Predicates (Pillar 3 CPU Mirror)
        # ------------------------------------------------------------------
        if self.enable_v07_predicates:
            # 15. subpanel_d4_match (8 D4 dihedral transforms + S16 bijective color match)
            d4_elig = [w for w in self.wins if w.d4_subpanel_match is not None]
            if (
                len(d4_elig) == len(self.wins)
                and all(
                    w.d4_subpanel_match is not None
                    and w.d4_subpanel_match[4] <= 0.01 < w.d4_subpanel_match[3]
                    for w in d4_elig
                )
            ):
                axis_w, mode_w, d4_idx_w, _, _ = d4_elig[-1].d4_subpanel_match  # type: ignore[misc]
                self.predicates.append(
                    InducedGoalPredicate(
                        kind="subpanel_d4_match",
                        params={"axis": axis_w, "mode": mode_w, "d4_idx": int(d4_idx_w)},
                        weight=1.90,
                        support=len(d4_elig),
                        description=f"match paired sub-panels under D4[{d4_idx_w}] ({axis_w}/{mode_w})",
                    )
                )

            # 16. region_uniformity (mutable foreground collapses from >= 0.20 to <= 0.02)
            if all(w.uniformity_init >= 0.20 and w.uniformity_win <= 0.02 for w in self.wins):
                common_walls = sorted(
                    set.intersection(*(set(w.static_wall_colors) for w in self.wins))
                )
                self.predicates.append(
                    InducedGoalPredicate(
                        kind="region_uniformity",
                        params={"static_wall_colors": common_walls},
                        weight=1.75,
                        support=len(self.wins),
                        description="make mutable foreground region uniform in color",
                    )
                )

        # ------------------------------------------------------------------
        # S16 Palette-Permutation-Invariant Role Predicate Families (11..14)
        # ------------------------------------------------------------------
        if not self.enable_role_predicates:
            return
        # 11. role_eliminated
        non_ego_roles = tuple(r for r in COLOR_ROLE_NAMES if r != "ego")
        for rname in non_ego_roles:
            elig_r: List[Tuple[WinTransitionRecord, int]] = []
            for w in self.wins:
                rc = w.init_roles.get(rname)
                if (
                    rc is not None
                    and rc != w.init_summary.bg_color
                    and rc not in w.ego_colors
                    and w.init_summary.color_counts[rc] > 0
                ):
                    elig_r.append((w, rc))
            if not elig_r:
                continue
            if all(w.win_summary.color_counts[rc] == 0 for w, rc in elig_r):
                self.predicates.append(
                    InducedGoalPredicate(
                        kind="role_eliminated",
                        params={"role": rname},
                        weight=1.85,
                        support=len(elig_r),
                        description=f"eliminate role {rname}",
                    )
                )

        # 12. role_merge (beta_0 reduced while remaining >= 1)
        for rname in COLOR_ROLE_NAMES:
            elig_m: List[Tuple[WinTransitionRecord, int]] = []
            for w in self.wins:
                rc = w.init_roles.get(rname)
                if rc is not None and w.init_summary.comp_counts.get(rc, 0) >= 2:
                    elig_m.append((w, rc))
            if not elig_m:
                continue
            if all(
                1 <= w.win_summary.comp_counts.get(rc, 0) < w.init_summary.comp_counts.get(rc, 0)
                for w, rc in elig_m
            ):
                self.predicates.append(
                    InducedGoalPredicate(
                        kind="role_merge",
                        params={"role": rname},
                        weight=1.35,
                        support=len(elig_m),
                        description=f"merge components of role {rname}",
                    )
                )

        # 13. role_contact & 14. role_align_bbox
        for i in range(len(COLOR_ROLE_NAMES)):
            r1 = COLOR_ROLE_NAMES[i]
            for j in range(i + 1, len(COLOR_ROLE_NAMES)):
                r2 = COLOR_ROLE_NAMES[j]
                elig_pair: List[Tuple[WinTransitionRecord, int, int]] = []
                for w in self.wins:
                    c1 = w.init_roles.get(r1)
                    c2 = w.init_roles.get(r2)
                    if c1 is None or c2 is None or c1 == c2:
                        continue
                    pair = (min(c1, c2), max(c1, c2))
                    if (
                        pair in w.init_summary.color_min_dist
                        and c1 in w.win_summary.color_bboxes
                        and c2 in w.win_summary.color_bboxes
                    ):
                        elig_pair.append((w, c1, c2))
                if not elig_pair:
                    continue

                if all(
                    w.init_summary.color_min_dist[(min(c1, c2), max(c1, c2))] >= 3.0
                    and w.win_summary.color_min_dist.get((min(c1, c2), max(c1, c2)), 99.0) <= 1.0
                    for w, c1, c2 in elig_pair
                ):
                    self.predicates.append(
                        InducedGoalPredicate(
                            kind="role_contact",
                            params={"role_a": r1, "role_b": r2},
                            weight=1.40,
                            support=len(elig_pair),
                            description=f"bring role {r1} into contact with role {r2}",
                        )
                    )
                elif all(
                    w.init_summary.color_min_dist[(min(c1, c2), max(c1, c2))] >= 6.0
                    and w.win_summary.color_min_dist.get((min(c1, c2), max(c1, c2)), 99.0)
                    <= 0.45 * w.init_summary.color_min_dist[(min(c1, c2), max(c1, c2))]
                    for w, c1, c2 in elig_pair
                ):
                    self.predicates.append(
                        InducedGoalPredicate(
                            kind="role_contact",
                            params={"role_a": r1, "role_b": r2},
                            weight=1.00,
                            support=len(elig_pair),
                            description=f"reduce gap between role {r1} and role {r2}",
                        )
                    )

                align_ok = True
                for w, c1, c2 in elig_pair:
                    bi1 = w.init_summary.color_bboxes.get(c1)
                    bi2 = w.init_summary.color_bboxes.get(c2)
                    bw1 = w.win_summary.color_bboxes.get(c1)
                    bw2 = w.win_summary.color_bboxes.get(c2)
                    if not (bi1 and bi2 and bw1 and bw2):
                        align_ok = False
                        break
                    di = _bbox_l1_dist(bi1, bi2)
                    dw = _bbox_l1_dist(bw1, bw2)
                    if not (di >= 4.0 and dw <= 1.0 and dw <= 0.25 * di):
                        align_ok = False
                        break
                if align_ok:
                    self.predicates.append(
                        InducedGoalPredicate(
                            kind="role_align_bbox",
                            params={"role_a": r1, "role_b": r2},
                            weight=1.45,
                            support=len(elig_pair),
                            description=f"align bbox of role {r1} with role {r2}",
                        )
                    )

    def _resolve_level_roles(
        self,
        init_s: RelationalGridSummary,
        *,
        ego_colors: Optional[Iterable[int]] = None,
        moved_colors: Optional[Iterable[int]] = None,
    ) -> Dict[str, Optional[int]]:
        eff_ego: Set[int] = set(self._level_ego_colors)
        if ego_colors is not None:
            eff_ego.update(int(c) for c in ego_colors if 0 <= int(c) <= 15)
        if not eff_ego and self.wins:
            pres = set(init_s.present_colors)
            for w in self.wins[-2:]:
                for ec in w.ego_colors:
                    if ec in pres:
                        eff_ego.add(int(ec))
        eff_moved: Set[int] = set(self._level_moved_colors)
        if moved_colors is not None:
            eff_moved.update(int(c) for c in moved_colors if 0 <= int(c) <= 15)
        return extract_color_roles(
            init_s,
            ego_colors=eff_ego if eff_ego else None,
            moved_colors=eff_moved if eff_moved else None,
        )

    def get_target_colors(
        self,
        frame_nope: Optional[np.ndarray] = None,
        *,
        ego_colors: Optional[Iterable[int]] = None,
        moved_colors: Optional[Iterable[int]] = None,
    ) -> Set[int]:
        """
        Returns the set of non-background target colors referenced by induced goal predicates
        (resolving S16 role predicates dynamically against `frame_nope` or the level's initial summary).
        Used by `CausalSubgoalStack` to query upstream causal leverage in `SphericalForkJEPASidecar`.
        """
        if not self.predicates:
            return set()

        summary: Optional[RelationalGridSummary] = None
        if frame_nope is not None:
            summary = extract_relational_grid_summary(frame_nope)
        elif self._level_init_summary is not None:
            summary = self._level_init_summary
        elif self.wins:
            summary = self.wins[-1].init_summary

        eff_ego: Set[int] = set(self._level_ego_colors)
        if ego_colors is not None:
            eff_ego.update(int(c) for c in ego_colors if 0 <= int(c) <= 15)
        elif self.wins:
            for w in self.wins[-2:]:
                eff_ego.update(w.ego_colors)

        roles: Dict[str, Optional[int]] = (
            self._resolve_level_roles(summary, ego_colors=eff_ego, moved_colors=moved_colors)
            if summary is not None
            else {}
        )
        if roles.get("ego") is not None:
            eff_ego.add(int(roles["ego"]))

        present_set: Optional[Set[int]] = set(summary.present_colors) if summary is not None else None
        bg_c = summary.bg_color if summary is not None else -1

        def _valid(c: Optional[int], allow_ego: bool = False) -> bool:
            if c is None or c == bg_c or not (0 <= int(c) <= 15):
                return False
            if present_set is not None and int(c) not in present_set:
                return False
            if not allow_ego and int(c) in eff_ego:
                return False
            return True

        concrete_targets: Set[int] = set()
        role_targets: Set[int] = set()
        concrete_applicable = False
        init_ref = self._level_init_summary if self._level_init_summary is not None else summary

        for pred in self.predicates:
            k = pred.kind
            p = pred.params
            if k in ("color_eliminated", "color_count_decreased"):
                c = int(p["color"])
                if init_ref is None or int(init_ref.color_counts[c]) > 0:
                    if _valid(c):
                        concrete_targets.add(c)
                        concrete_applicable = True
            elif k == "component_count_reduced":
                c = int(p["color"])
                if init_ref is None or int(init_ref.comp_counts.get(c, 0)) >= 2:
                    if _valid(c, allow_ego=True):
                        concrete_targets.add(c)
                        concrete_applicable = True
            elif k == "component_contact":
                ca, cb = int(p["color_a"]), int(p["color_b"])
                pair = (min(ca, cb), max(ca, cb))
                if init_ref is None or pair in init_ref.color_min_dist:
                    if _valid(ca):
                        concrete_targets.add(ca)
                        concrete_applicable = True
                    if _valid(cb):
                        concrete_targets.add(cb)
                        concrete_applicable = True
            elif k == "centroid_docking":
                ca, cb = int(p["color_a"]), int(p["color_b"])
                if init_ref is None or (ca in init_ref.color_centroids and cb in init_ref.color_centroids):
                    if _valid(ca):
                        concrete_targets.add(ca)
                        concrete_applicable = True
                    if _valid(cb):
                        concrete_targets.add(cb)
                        concrete_applicable = True
            elif k == "color_count_equalized":
                ca, cb = int(p["color_a"]), int(p["color_b"])
                if init_ref is None or (int(init_ref.color_counts[ca]) > 0 and int(init_ref.color_counts[cb]) > 0):
                    if _valid(ca):
                        concrete_targets.add(ca)
                        concrete_applicable = True
                    if _valid(cb):
                        concrete_targets.add(cb)
                        concrete_applicable = True
            elif k == "bbox_containment":
                ci, co = int(p["inner_color"]), int(p["outer_color"])
                if init_ref is None or (ci in init_ref.color_bboxes and co in init_ref.color_bboxes):
                    if _valid(ci):
                        concrete_targets.add(ci)
                        concrete_applicable = True
                    if _valid(co):
                        concrete_targets.add(co)
                        concrete_applicable = True
            elif k == "ego_reach_rare_color":
                rc = roles.get("rarest_non_ego") or (summary.rarest_color if summary is not None else None)
                if _valid(rc):
                    concrete_targets.add(int(rc))
                    concrete_applicable = True
            elif k == "region_uniformity":
                wall_s = {int(c) for c in p.get("static_wall_colors", ())}
                if present_set is not None:
                    for c in present_set:
                        if c not in wall_s and _valid(c):
                            concrete_targets.add(int(c))
                            concrete_applicable = True
            elif k in ("role_eliminated", "role_merge"):
                rc = roles.get(str(p.get("role", "")))
                if _valid(rc, allow_ego=(k == "role_merge")):
                    role_targets.add(int(rc))
            elif k in ("role_contact", "role_align_bbox"):
                ca = roles.get(str(p.get("role_a", "")))
                cb = roles.get(str(p.get("role_b", "")))
                if _valid(ca):
                    role_targets.add(int(ca))
                if _valid(cb):
                    role_targets.add(int(cb))

        # Mirror score_goal_distance's strict palette-shift fallback: only emit role_* target
        # colors when zero concrete predicates apply on the current level's reference summary.
        return concrete_targets if concrete_applicable else role_targets

    def _eval_single_predicate(
        self,
        pred: InducedGoalPredicate,
        arr: np.ndarray,
        init_s: RelationalGridSummary,
        cur_s: RelationalGridSummary,
        level_roles: Mapping[str, Optional[int]],
        init_frame: Optional[np.ndarray],
        eff_moved: Set[int],
    ) -> Tuple[Optional[float], bool, Optional[Tuple[Any, ...]]]:
        """
        Strictly read-only evaluation of a single induced predicate.
        Returns `(normalized_val_or_None, raw_exact_satisfied, role_family_signature)`.
        """
        k = pred.kind
        p = pred.params
        val: Optional[float] = None
        exact_sat = False
        fam_sig: Optional[Tuple[Any, ...]] = None

        if k in ("color_eliminated", "color_count_decreased"):
            c = int(p["color"])
            c_init = int(init_s.color_counts[c])
            if c_init > 0:
                c_cur = int(cur_s.color_counts[c])
                val = float(np.clip(float(c_cur) / float(c_init), 0.0, 1.0))
                exact_sat = c_cur == 0

        elif k == "component_count_reduced":
            c = int(p["color"])
            b0_init = int(init_s.comp_counts.get(c, 0))
            if b0_init >= 2:
                b0_cur = int(cur_s.comp_counts.get(c, 0))
                val = float(np.clip(float(max(0, b0_cur - 1)) / float(b0_init - 1), 0.0, 1.0))
                exact_sat = b0_cur <= 1

        elif k == "component_contact":
            c1, c2 = int(p["color_a"]), int(p["color_b"])
            pair = (min(c1, c2), max(c1, c2))
            if pair in init_s.color_min_dist:
                d_init = max(1.0, float(init_s.color_min_dist[pair]))
                d_cur = float(cur_s.color_min_dist.get(pair, 0.0))
                val = float(np.clip(d_cur / d_init, 0.0, 1.0))
                exact_sat = d_cur <= 1.0

        elif k == "centroid_docking":
            c1, c2 = int(p["color_a"]), int(p["color_b"])
            if c1 in init_s.color_centroids and c2 in init_s.color_centroids:
                m1_i, m2_i = init_s.color_centroids[c1], init_s.color_centroids[c2]
                d_init = max(1.0, abs(m1_i[0] - m2_i[0]) + abs(m1_i[1] - m2_i[1]))
                if c1 in cur_s.color_centroids and c2 in cur_s.color_centroids:
                    m1_c, m2_c = cur_s.color_centroids[c1], cur_s.color_centroids[c2]
                    d_cur = abs(m1_c[0] - m2_c[0]) + abs(m1_c[1] - m2_c[1])
                    val = float(np.clip(d_cur / d_init, 0.0, 1.0))
                    exact_sat = d_cur <= 1.0
                else:
                    val = 0.0
                    exact_sat = True

        elif k == "bbox_containment":
            ci, co = int(p["inner_color"]), int(p["outer_color"])
            if ci in cur_s.color_bboxes and co in cur_s.color_bboxes:
                ratio = _bbox_containment_ratio(cur_s.color_bboxes[ci], cur_s.color_bboxes[co])
                val = 1.0 - ratio
                exact_sat = ratio >= 0.98

        elif k == "subpanel_match":
            if self._level_init_subpanels is not None:
                b1, b2 = self._level_init_subpanels
                p1 = arr[b1[0] : b1[2], b1[1] : b1[3]]
                p2 = arr[b2[0] : b2[2], b2[1] : b2[3]]
                if p1.shape == p2.shape and p1.size > 0:
                    h_cur = float(np.mean(p1 != p2))
                    val = float(np.clip(h_cur / self._level_init_subpanel_hamming, 0.0, 1.0))
                    exact_sat = h_cur <= 0.01

        elif k == "subpanel_d4_match":
            axis = str(p.get("axis", "lr"))
            mode = str(p.get("mode", "full"))
            d4_idx = int(p.get("d4_idx", 0))
            h_cur = _subpanel_d4_distance(arr, cur_s.bg_color, axis, mode, d4_idx)
            if h_cur is not None:
                h_init_d4 = (
                    _subpanel_d4_distance(init_frame, init_s.bg_color, axis, mode, d4_idx)
                    if init_frame is not None
                    else None
                )
                denom = max(0.02, h_init_d4 if (h_init_d4 is not None and h_init_d4 > 0.01) else 0.5)
                val = float(np.clip(h_cur / denom, 0.0, 1.0))
                exact_sat = h_cur <= 0.01

        elif k == "region_uniformity":
            p_walls = {int(c) for c in p.get("static_wall_colors", ())}
            wall_cols: Set[int] = set()
            for wc in p_walls:
                if init_frame is None or (
                    init_frame.shape == arr.shape and np.array_equal(init_frame == wc, arr == wc)
                ):
                    wall_cols.add(wc)
            if not wall_cols and init_frame is not None and init_frame.shape == arr.shape and eff_moved:
                cand_walls = {
                    int(c)
                    for c in init_s.present_colors
                    if int(c) not in eff_moved and np.array_equal(init_frame == c, arr == c)
                }
                if cand_walls:
                    rem_fg = int(
                        np.sum(
                            (arr != cur_s.bg_color)
                            & ~np.isin(arr, list(cand_walls))
                        )
                    )
                    if rem_fg >= 4:
                        wall_cols = cand_walls
            u_cur, _ = _compute_region_uniformity_distance(arr, cur_s.bg_color, wall_cols)
            u_init = 1.0
            if init_frame is not None:
                u_init, _ = _compute_region_uniformity_distance(init_frame, init_s.bg_color, wall_cols)
            denom = max(0.05, u_init)
            val = float(np.clip(u_cur / denom, 0.0, 1.0))
            exact_sat = u_cur <= 0.01

        elif k == "symmetry_increased":
            axis = str(p.get("axis", "tb_flip"))
            cur_sym = _compute_global_symmetries(arr).get(axis, 0.0)
            init_sym = float(self._level_init_sym.get(axis, cur_sym))
            gap_init = max(0.02, 1.0 - init_sym)
            val = float(np.clip((1.0 - cur_sym) / gap_init, 0.0, 1.0))
            exact_sat = cur_sym >= 0.99

        elif k == "color_count_equalized":
            c1, c2 = int(p["color_a"]), int(p["color_b"])
            if init_s.color_counts[c1] > 0 and init_s.color_counts[c2] > 0:
                diff_init = max(1.0, float(abs(int(init_s.color_counts[c1]) - int(init_s.color_counts[c2]))))
                diff_cur = float(abs(int(cur_s.color_counts[c1]) - int(cur_s.color_counts[c2])))
                val = float(np.clip(diff_cur / diff_init, 0.0, 1.0))
                exact_sat = diff_cur <= 0.0

        elif k == "ego_reach_rare_color":
            raw_ec = int(p["ego_color"])
            if self.enable_role_predicates and raw_ec not in init_s.color_centroids:
                ec_dyn = level_roles.get("ego")
                ec = int(ec_dyn) if ec_dyn is not None else raw_ec
                rc = level_roles.get("rarest_non_ego")
                if rc is None:
                    rc = init_s.rarest_color
            else:
                ec = raw_ec
                rc = init_s.rarest_color
            if rc is not None and rc != ec and ec in cur_s.color_centroids:
                if rc not in cur_s.color_centroids:
                    val = 0.0
                    exact_sat = True
                else:
                    me, mr = cur_s.color_centroids[ec], cur_s.color_centroids[rc]
                    d_er = abs(me[0] - mr[0]) + abs(me[1] - mr[1])
                    val = float(np.clip(d_er / 64.0, 0.0, 1.0))
                    exact_sat = d_er <= 1.0

        elif k == "role_eliminated":
            rc = level_roles.get(str(p["role"]))
            if rc is not None:
                c_init = int(init_s.color_counts[rc])
                if c_init > 0:
                    c_cur = int(cur_s.color_counts[rc])
                    val = float(np.clip(float(c_cur) / float(c_init), 0.0, 1.0))
                    exact_sat = c_cur == 0
                    fam_sig = ("eliminated", int(rc))

        elif k == "role_merge":
            rc = level_roles.get(str(p["role"]))
            if rc is not None:
                b0_init = int(init_s.comp_counts.get(rc, 0))
                if b0_init >= 2:
                    b0_cur = int(cur_s.comp_counts.get(rc, 0))
                    val = float(np.clip(float(max(0, b0_cur - 1)) / float(b0_init - 1), 0.0, 1.0))
                    exact_sat = b0_cur <= 1
                    fam_sig = ("merge", int(rc))

        elif k == "role_contact":
            c1 = level_roles.get(str(p["role_a"]))
            c2 = level_roles.get(str(p["role_b"]))
            if c1 is not None and c2 is not None and c1 != c2:
                pair = (min(c1, c2), max(c1, c2))
                if pair in init_s.color_min_dist:
                    raw_d_cur = float(cur_s.color_min_dist.get(pair, 0.0))
                    d_init = max(1.0, float(init_s.color_min_dist[pair]) - 1.0)
                    d_cur = max(0.0, raw_d_cur - 1.0)
                    val = float(np.clip(d_cur / d_init, 0.0, 1.0))
                    exact_sat = raw_d_cur <= 1.0
                    fam_sig = ("contact", int(pair[0]), int(pair[1]))

        elif k == "role_align_bbox":
            c1 = level_roles.get(str(p["role_a"]))
            c2 = level_roles.get(str(p["role_b"]))
            if (
                c1 is not None
                and c2 is not None
                and c1 != c2
                and c1 in init_s.color_bboxes
                and c2 in init_s.color_bboxes
            ):
                d_init = max(1.0, _bbox_l1_dist(init_s.color_bboxes[c1], init_s.color_bboxes[c2]))
                if c1 in cur_s.color_bboxes and c2 in cur_s.color_bboxes:
                    d_cur = _bbox_l1_dist(cur_s.color_bboxes[c1], cur_s.color_bboxes[c2])
                    val = float(np.clip(d_cur / d_init, 0.0, 1.0))
                    exact_sat = d_cur <= 0.5
                else:
                    val = 0.0
                    exact_sat = True
                fam_sig = ("align_bbox", int(min(c1, c2)), int(max(c1, c2)))

        return val, exact_sat, fam_sig

    def record_mirage_state(
        self,
        state_hash: str,
        latch_id: Union[str, int],
        frame_nope: np.ndarray,
        *,
        ego_colors: Optional[Iterable[int]] = None,
        moved_colors: Optional[Iterable[int]] = None,
    ) -> List[int]:
        """
        Pillar 1 Empirical Sufficiency Falsification:
        Evaluates each induced predicate read-only (`observe=False`) on a real non-winning frame.
        Requires strict satisfaction (`val <= 0.02` AND raw exact predicate check) so transient
        near-misses never false-strike a valid predicate. Records `(p_idx, str(latch_id))` in
        `_falsified_pred_latches`, increments `_predicate_mirage_strikes[p_idx]`, adds
        `str(state_hash)` to `falsified_mirage_states`, clears `_cache`, and returns newly
        falsified predicate indices.
        """
        if not self.predicates:
            return []

        arr = np.asarray(frame_nope, dtype=np.int32)
        if arr.ndim == 3:
            arr = arr[-1]

        init_s = self._level_init_summary
        bg = init_s.bg_color if init_s is not None else None
        cur_s = extract_relational_grid_summary(arr, bg_color=bg)
        if init_s is None:
            init_s = cur_s

        level_roles = (
            self._resolve_level_roles(init_s, ego_colors=ego_colors, moved_colors=moved_colors)
            if self.enable_role_predicates
            else {}
        )
        eff_moved = set(self._level_moved_colors)
        if moved_colors is not None:
            eff_moved.update(int(c) for c in moved_colors if 0 <= int(c) <= 15)

        latch_key = str(latch_id)
        newly_falsified: List[int] = []
        any_satisfied = False

        for p_idx, pred in enumerate(self.predicates):
            init_v = self._pred_init_vals.get(p_idx)
            if init_v is not None and init_v <= 0.05:
                continue
            val, exact_sat, _ = self._eval_single_predicate(
                pred, arr, init_s, cur_s, level_roles, self._level_init_frame, eff_moved
            )
            if val is not None and val <= 0.02 and exact_sat:
                any_satisfied = True
                key = (p_idx, latch_key)
                if key not in self._falsified_pred_latches:
                    self._falsified_pred_latches.add(key)
                    self._predicate_mirage_strikes[p_idx] = (
                        self._predicate_mirage_strikes.get(p_idx, 0) + 1
                    )
                    newly_falsified.append(p_idx)

        if any_satisfied:
            self.falsified_mirage_states.add(str(state_hash))
        if newly_falsified:
            self._clear_caches()
        return newly_falsified

    def _score_goal_distance_impl(
        self,
        frame_nope: np.ndarray,
        *,
        state_hash: Optional[str] = None,
        f_init_nope: Optional[np.ndarray] = None,
        ego_colors: Optional[Iterable[int]] = None,
        moved_colors: Optional[Iterable[int]] = None,
        latch_id: Union[str, int] = "latch_default",
        observe: bool = False,
    ) -> Tuple[float, bool]:
        if not self.predicates:
            return 1.0, False

        arr = np.asarray(frame_nope, dtype=np.int32)
        if arr.ndim == 3:
            arr = arr[-1]

        if observe:
            if ego_colors is not None:
                new_ego = {int(c) for c in ego_colors if 0 <= int(c) <= 15}
                if not new_ego.issubset(self._level_ego_colors):
                    self._level_ego_colors.update(new_ego)
                    self._clear_caches()
            if moved_colors is not None:
                new_mov = {int(c) for c in moved_colors if 0 <= int(c) <= 15}
                if not new_mov.issubset(self._level_moved_colors):
                    self._level_moved_colors.update(new_mov)
                    self._clear_caches()

            if f_init_nope is not None and self._level_init_summary is None:
                self.reset_level_reference(
                    f_init_nope,
                    ego_colors=self._level_ego_colors or ego_colors,
                    moved_colors=self._level_moved_colors or moved_colors,
                )

        sh = state_hash or hash_grid_fast(arr)
        latch_key = str(latch_id)
        cache_key: Any = (sh, latch_key) if self._falsified_pred_latches else sh
        can_read_cache = observe or (
            ego_colors is None and moved_colors is None and f_init_nope is None
        )
        if can_read_cache:
            cached = self._cache.get(cache_key)
            if cached is not None:
                return cached, bool(self._all_falsified_cache.get(cache_key, False))

        init_s = self._level_init_summary
        init_frame = self._level_init_frame
        if init_s is None and f_init_nope is not None:
            init_frame = np.asarray(f_init_nope, dtype=np.int32)
            init_s = extract_relational_grid_summary(init_frame)
        bg = init_s.bg_color if init_s is not None else None
        cur_s = extract_relational_grid_summary(arr, bg_color=bg)
        if init_s is None:
            init_s = cur_s
        elif observe:
            # Automatically detect moved/mutated non-bg colors relative to level init (real frames only)
            newly_moved = False
            for c in init_s.present_colors:
                if c in self._level_moved_colors:
                    continue
                if (
                    int(cur_s.color_counts[c]) != int(init_s.color_counts[c])
                    or cur_s.color_bboxes.get(c) != init_s.color_bboxes.get(c)
                    or cur_s.color_centroids.get(c) != init_s.color_centroids.get(c)
                ):
                    self._level_moved_colors.add(int(c))
                    newly_moved = True
            if newly_moved:
                self._clear_caches()

        if self.enable_role_predicates:
            level_roles = self._resolve_level_roles(
                init_s,
                ego_colors=ego_colors if not observe else None,
                moved_colors=moved_colors if not observe else None,
            )
        else:
            level_roles = {}

        eff_moved = set(self._level_moved_colors)
        if not observe and moved_colors is not None:
            eff_moved.update(int(c) for c in moved_colors if 0 <= int(c) <= 15)

        if observe:
            self._level_obs_count += 1
        filter_controllable = self._level_obs_count >= 12

        # Accumulate concrete and role_* terms separately so role_* acts strictly as a
        # full-weight palette-shift fallback when no concrete predicates apply on this frame.
        concrete_terms: List[Tuple[int, float, float]] = []
        role_terms_by_sig: Dict[Tuple[Any, ...], Tuple[int, float, float]] = {}

        for p_idx, pred in enumerate(self.predicates):
            k = pred.kind
            is_role = k.startswith("role_")
            val, _, fam_sig = self._eval_single_predicate(
                pred, arr, init_s, cur_s, level_roles, init_frame, eff_moved
            )

            if val is not None:
                if observe:
                    if p_idx not in self._pred_init_vals:
                        self._pred_init_vals[p_idx] = val
                    # Skip predicates that are already vacuously satisfied (<= 0.05) on the level's init frame
                    if self._pred_init_vals[p_idx] <= 0.05:
                        continue
                    prev_mn = self._pred_observed_min.get(p_idx, val)
                    prev_mx = self._pred_observed_max.get(p_idx, val)
                    if val < prev_mn:
                        self._pred_observed_min[p_idx] = val
                    elif p_idx not in self._pred_observed_min:
                        self._pred_observed_min[p_idx] = val
                    if val > prev_mx:
                        self._pred_observed_max[p_idx] = val
                    elif p_idx not in self._pred_observed_max:
                        self._pred_observed_max[p_idx] = val
                    p_span = self._pred_observed_max[p_idx] - self._pred_observed_min[p_idx]
                else:
                    init_v = self._pred_init_vals.get(p_idx)
                    if init_v is not None and init_v <= 0.05:
                        continue
                    if p_idx in self._pred_observed_min and p_idx in self._pred_observed_max:
                        p_span = self._pred_observed_max[p_idx] - self._pred_observed_min[p_idx]
                    else:
                        p_span = 1.0
                # Controllability filter: after 12 real observations on the stalled level, downweight
                # constant/uncontrollable predicates that never move so real goals dominate!
                eff_w = pred.weight * (1.0 if (not filter_controllable or p_span > 1e-4) else 0.05)

                if not is_role:
                    concrete_terms.append((p_idx, eff_w, val))
                else:
                    # Deduplicate multiple role_* predicates resolving to the exact same family & color(s)
                    r_key = fam_sig if fam_sig is not None else (k, p_idx)
                    prev_r = role_terms_by_sig.get(r_key)
                    if prev_r is None or eff_w > prev_r[1]:
                        role_terms_by_sig[r_key] = (p_idx, eff_w, val)

        def _aggregate_terms(terms: Sequence[Tuple[int, float, float]]) -> Tuple[float, float, bool]:
            if not terms:
                return 0.0, 0.0, False
            has_unfalsified = any(
                (pi, latch_key) not in self._falsified_pred_latches for pi, _, _ in terms
            )
            all_falsified = not has_unfalsified
            w_sum = 0.0
            t_w = 0.0
            for pi, ew, v in terms:
                w_adj = (
                    ew * 0.25
                    if (has_unfalsified and (pi, latch_key) in self._falsified_pred_latches)
                    else ew
                )
                w_sum += w_adj * v
                t_w += w_adj
            return w_sum, t_w, all_falsified

        weighted_sum, total_w, all_falsified = _aggregate_terms(concrete_terms)

        # Strict palette-shift fallback: use exact concrete scoring whenever concrete predicates
        # apply on this frame; fall back to deduplicated role_* at full 1.0x weight when none do.
        if total_w <= 0.0:
            weighted_sum, total_w, all_falsified = _aggregate_terms(list(role_terms_by_sig.values()))

        if total_w > 0.0:
            h_raw = float(weighted_sum / total_w)
            # Prevent algebraic weight cancellation when EVERY active predicate is falsified in `latch_key`
            score = float(0.25 * h_raw + 0.75 * 1.0) if all_falsified else h_raw
        else:
            score = 1.0
            all_falsified = False
        if observe:
            if score < self._observed_h_min:
                self._observed_h_min = score
            if score > self._observed_h_max:
                self._observed_h_max = score
            if len(self._cache) > 1024:
                self._clear_caches()
            self._cache[cache_key] = score
            self._all_falsified_cache[cache_key] = all_falsified
        return score, all_falsified

    def score_goal_distance(
        self,
        frame_nope: np.ndarray,
        *,
        state_hash: Optional[str] = None,
        f_init_nope: Optional[np.ndarray] = None,
        ego_colors: Optional[Iterable[int]] = None,
        moved_colors: Optional[Iterable[int]] = None,
        latch_id: Union[str, int] = "latch_default",
        observe: bool = False,
    ) -> float:
        """
        Evaluates compiled universal win predicates on `frame_nope`, returning normalized
        distance `H_goal in [0.0, 1.0]` (`0.0` = win satisfied, `1.0` = initial/unmatched).

        When `observe=False` (default, used for all speculative / dreamed beam search rollouts),
        this method is strictly read-only on all stateful per-level fields (`_level_ego_colors`,
        `_level_moved_colors`, `_level_obs_count`, `_pred_init_vals`, `_pred_observed_min`,
        `_pred_observed_max`, `_observed_h_min`, `_observed_h_max`, `_falsified_pred_latches`,
        `_predicate_mirage_strikes`, `falsified_mirage_states`, `_cache`, and `_all_falsified_cache`).
        Pass `observe=True` ONLY when recording real visited environment frames.
        """
        score, _ = self._score_goal_distance_impl(
            frame_nope,
            state_hash=state_hash,
            f_init_nope=f_init_nope,
            ego_colors=ego_colors,
            moved_colors=moved_colors,
            latch_id=latch_id,
            observe=observe,
        )
        return score

    def is_all_active_falsified_for_latch(
        self,
        frame_nope: np.ndarray,
        latch_id: Union[str, int] = "latch_default",
        *,
        state_hash: Optional[str] = None,
    ) -> bool:
        """
        Strictly read-only check: returns `True` iff at least one predicate is active on
        `frame_nope` AND every active predicate in the active (concrete or role fallback) pool
        is falsified for `str(latch_id)`. Uses read-only `_all_falsified_cache` when available.
        """
        if not self.predicates or not self._falsified_pred_latches:
            return False
        _, all_fal = self._score_goal_distance_impl(
            frame_nope,
            state_hash=state_hash,
            latch_id=latch_id,
            observe=False,
        )
        return all_fal

    def get_prior_win_summaries(self, max_wins: int = 3) -> List[Dict[str, Any]]:
        """Returns compact relational summaries of prior solved levels for VLM briefing."""
        out: List[Dict[str, Any]] = []
        for w in self.wins[-max(1, int(max_wins)) :]:
            deltas = {
                int(c): int(w.win_summary.color_counts[c] - w.init_summary.color_counts[c])
                for c in range(16)
                if c != w.init_summary.bg_color
                and int(w.win_summary.color_counts[c] - w.init_summary.color_counts[c]) != 0
            }
            eliminated = [
                int(c)
                for c in w.init_summary.present_colors
                if int(w.win_summary.color_counts[c]) == 0
            ]
            decreased = [
                int(c)
                for c in w.init_summary.present_colors
                if 0 < int(w.win_summary.color_counts[c]) < int(w.init_summary.color_counts[c])
            ]
            contacts = [
                (int(c1), int(c2))
                for (c1, c2), d_init in w.init_summary.color_min_dist.items()
                if d_init > 2.0 and w.win_summary.color_min_dist.get((c1, c2), 99.0) <= 2.0
            ]
            merged = [
                int(c)
                for c in w.init_summary.present_colors
                if w.init_summary.comp_counts.get(c, 0) >= 2
                and 1 <= w.win_summary.comp_counts.get(c, 0) < w.init_summary.comp_counts.get(c, 0)
            ]
            matched_pairs: List[Tuple[int, int]] = []
            aligned_pairs: List[Tuple[int, int]] = []
            pres = list(w.init_summary.present_colors)
            for i in range(len(pres)):
                c1 = pres[i]
                for j in range(i + 1, len(pres)):
                    c2 = pres[j]
                    di = abs(int(w.init_summary.color_counts[c1]) - int(w.init_summary.color_counts[c2]))
                    dw = abs(int(w.win_summary.color_counts[c1]) - int(w.win_summary.color_counts[c2]))
                    if di >= 4 and dw <= 2 and w.win_summary.color_counts[c1] > 0 and w.win_summary.color_counts[c2] > 0:
                        matched_pairs.append((int(c1), int(c2)))
                    bi1 = w.init_summary.color_bboxes.get(c1)
                    bi2 = w.init_summary.color_bboxes.get(c2)
                    bw1 = w.win_summary.color_bboxes.get(c1)
                    bw2 = w.win_summary.color_bboxes.get(c2)
                    if bi1 and bi2 and bw1 and bw2:
                        if _bbox_l1_dist(bi1, bi2) >= 4.0 and _bbox_l1_dist(bw1, bw2) <= 1.0:
                            aligned_pairs.append((int(c1), int(c2)))
            aligned_set = {(min(a, b), max(a, b)) for a, b in aligned_pairs}
            contacts = [p for p in contacts if (min(p[0], p[1]), max(p[0], p[1])) not in aligned_set]
            sequence_pairs: List[Tuple[int, int]] = []
            early_cleared = [
                int(c)
                for c in eliminated
                if int(w.before_summary.color_counts[c]) == 0
            ]
            late_cleared = [
                int(c)
                for c in eliminated
                if int(w.before_summary.color_counts[c]) > 0
            ]
            for c_first in early_cleared[:2]:
                for c_then in late_cleared[:2]:
                    if c_first != c_then:
                        sequence_pairs.append((c_first, c_then))
            entry: Dict[str, Any] = {
                "level": int(w.level_idx),
                "win_action": w.action_key,
                "cleared_colors": eliminated,
                "eliminated_colors": eliminated,
                "decreased_colors": decreased,
                "color_deltas": deltas,
                "contact_pairs": contacts[:4],
                "new_contacts": contacts[:4],
                "merged_colors": merged[:3],
                "matched_count_pairs": matched_pairs[:2],
                "aligned_pairs": aligned_pairs[:2],
                "sequence_pairs": sequence_pairs[:2],
                "induced_predicates": [pr.description for pr in self.predicates[:4]],
            }
            if self.enable_v07_predicates and w.f_init_nope is not None and w.f_win_nope is not None:
                enrich_prior_win_summary_v07(entry, w.f_init_nope, w.f_win_nope)
            out.append(entry)
        return out


# ============================================================================
# 2. CrossResetPrefixTabu
# ============================================================================


class CrossResetPrefixTabu:
    """
    Tracks cross-reset prefix and state-action trees on a stalled level, performs
    exact backward dead-basin closure over observed edges, and steers post-reset
    exploration onto genuinely untried sibling branches.

    SAFETY INVARIANT: Never bans the last remaining legal exit from `init_hash`.
    """

    def __init__(self, max_prefix_len: int = 12) -> None:
        self.max_prefix_len = int(max_prefix_len)
        self.reset_level()

    def reset_level(self) -> None:
        self.current_episode: List[Tuple[str, ActionKey, str]] = []
        self.current_action_prefix: List[ActionKey] = []
        self.resets_on_level: int = 0
        self.zero_novelty_reset_streak: int = 0
        self.observed_timer_limit: Optional[int] = None
        self.timer_ep_lengths: List[int] = []
        self._game_over_len_counts: Dict[int, int] = Counter()
        self.ep_steps_taken: int = 0
        self.ep_new_states: int = 0
        self.timeout_targets: Dict[str, int] = Counter()
        self.frontier_attempts: Dict[str, int] = Counter()
        self.frontier_dead_attempts: Dict[str, int] = Counter()
        self.current_bfs_target: Optional[str] = None
        self.reset_blame_counts: Dict[Tuple[str, ActionKey], int] = Counter()
        self.prefix_reset_counts: Dict[Tuple[ActionKey, ...], int] = Counter()
        self.dead_states: Set[str] = set()
        self.closed_edges: Set[Tuple[str, ActionKey]] = set()

    def record_step(
        self,
        state_hash: str,
        action_key: ActionKey,
        next_hash: str,
        *,
        is_new_state: bool = False,
    ) -> None:
        self.current_episode.append((state_hash, action_key, next_hash))
        self.ep_steps_taken += 1
        if len(self.current_action_prefix) < self.max_prefix_len:
            self.current_action_prefix.append(action_key)
        if is_new_state:
            self.ep_new_states += 1

    def remaining_clock_budget(self) -> Optional[int]:
        if self.observed_timer_limit is None:
            return None
        return max(0, int(self.observed_timer_limit) - int(self.ep_steps_taken))

    def record_bfs_target(self, target_hash: str) -> None:
        self.frontier_attempts[target_hash] += 1
        self.current_bfs_target = target_hash

    def get_frontier_rotation_penalty(self, state_hash: str) -> float:
        att = int(self.frontier_attempts.get(state_hash, 0))
        dead_att = int(self.frontier_dead_attempts.get(state_hash, 0))
        if att <= 0 and dead_att <= 0:
            return 0.0
        return float(min(12.0, 1.80 * float(att) + 3.00 * float(dead_att)))

    def record_reset(
        self,
        *,
        reason: str = "game_over",
        init_hash: Optional[str] = None,
        out_edges: Optional[Mapping[str, Mapping[ActionKey, str]]] = None,
        untried_counts_by_state: Optional[Mapping[str, int]] = None,
        clock_depletion: float = 0.0,
    ) -> None:
        self.resets_on_level += 1
        ep = list(self.current_episode)
        prefix = tuple(self.current_action_prefix)
        ep_len = int(self.ep_steps_taken)
        ep_new = int(self.ep_new_states)

        if ep_new == 0:
            self.zero_novelty_reset_streak += 1
            if self.current_bfs_target is not None:
                self.frontier_dead_attempts[self.current_bfs_target] += 1
        else:
            self.zero_novelty_reset_streak = 0
        self.current_bfs_target = None

        # Track empirical finite episode clock/step limit whenever timer expires (depl >= 0.55)
        # OR whenever the exact same GAME_OVER episode length repeats >= 3 times (e.g. hidden turn limit).
        if reason == "game_over" and ep_len >= 6:
            self._game_over_len_counts[ep_len] += 1
            if float(clock_depletion) >= 0.55 or self._game_over_len_counts[ep_len] >= 3:
                self.timer_ep_lengths.append(ep_len)
                if len(self.timer_ep_lengths) > 12:
                    self.timer_ep_lengths = self.timer_ep_lengths[-12:]
                self.observed_timer_limit = int(np.median(self.timer_ep_lengths[-6:]))

        self.current_episode.clear()
        self.current_action_prefix.clear()
        self.ep_steps_taken = 0
        self.ep_new_states = 0

        if not ep:
            return

        # Record prefix terminal resets (for prefixes up to max_prefix_len)
        for k in range(1, min(len(prefix), self.max_prefix_len) + 1):
            self.prefix_reset_counts[prefix[:k]] += 1

        # Blame the terminal commitment step, depth-0 root commitment fork (softly!), and deepest upstream fork
        is_zero_novelty_ep = ep_new == 0
        blame_w = 2 if is_zero_novelty_ep else 1
        term_s, term_a, term_next = ep[-1]
        self.reset_blame_counts[(term_s, term_a)] += blame_w
        if reason == "game_over" and float(clock_depletion) >= 0.85:
            self.timeout_targets[term_s] += 1
            self.timeout_targets[term_next] += 1
        if reason == "tarjan_reset" and term_next != init_hash:
            self.dead_states.add(term_next)
            # Also close the upstream irreversible commitment edge 2..10 steps before the trap!
            if out_edges is not None:
                for sh_u, ak_u, _ in reversed(ep[-10:-1]):
                    if init_hash is not None and sh_u == init_hash:
                        continue
                    if len(out_edges.get(sh_u, {})) >= 2:
                        self.reset_blame_counts[(sh_u, ak_u)] += 2
                        break

        # Depth-0 commitment fork from init_hash (softly tracked so repeated depth-0 traps yield to siblings;
        # NEVER hard-banned when it is the last legal exit from init_hash!)
        first_s, first_a, _ = ep[0]
        if init_hash is not None and first_s == init_hash:
            self.reset_blame_counts[(first_s, first_a)] += blame_w

        # Find deepest upstream branch point within last 12 steps
        if out_edges is not None:
            for sh, ak, _ in reversed(ep[-12:-1]):
                if sh == first_s and ak == first_a:
                    continue
                if len(out_edges.get(sh, {})) >= 2:
                    self.reset_blame_counts[(sh, ak)] += 1
                    break

        if out_edges is not None and untried_counts_by_state is not None:
            self.propagate_dead_closure(
                out_edges, untried_counts_by_state, init_hash=init_hash
            )

    def propagate_dead_closure(
        self,
        out_edges: Mapping[str, Mapping[ActionKey, str]],
        untried_counts_by_state: Mapping[str, int],
        *,
        init_hash: Optional[str] = None,
        max_iters: int = 8,
    ) -> int:
        """
        Exact backward fixed-point dead-basin closure:
        If `u != init_hash` has 0 untried actions and ALL outgoing edges from `u` are closed
        or lead to `dead_states`, mark `u` dead and close all incoming edges `(p, a) -> u`
        (never closing the last remaining open edge from `init_hash`).
        """
        # Build reverse adjacency map
        rev_edges: Dict[str, List[Tuple[str, ActionKey]]] = {}
        for u, emap in out_edges.items():
            for ak, v in emap.items():
                rev_edges.setdefault(v, []).append((u, ak))

        newly_closed = 0
        for _ in range(max_iters):
            changed = False
            for u in list(out_edges.keys()):
                if u == init_hash or u in self.dead_states:
                    continue
                if untried_counts_by_state.get(u, 0) > 0:
                    continue
                emap = out_edges.get(u, {})
                if not emap or all(
                    (u, ak) in self.closed_edges or nxt in self.dead_states
                    for ak, nxt in emap.items()
                ):
                    self.dead_states.add(u)
                    changed = True

            for dead_u in list(self.dead_states):
                for p, ak_in in rev_edges.get(dead_u, ()):
                    if (p, ak_in) in self.closed_edges:
                        continue
                    # Safety invariant: never close the last legal exit from init_hash!
                    if p == init_hash:
                        init_outs = out_edges.get(p, {})
                        open_init = sum(
                            1 for a_i in init_outs.keys() if (p, a_i) not in self.closed_edges
                        )
                        if open_init <= 1 and untried_counts_by_state.get(p, 0) == 0:
                            continue
                    self.closed_edges.add((p, ak_in))
                    newly_closed += 1
                    changed = True

            if not changed:
                break
        return newly_closed

    def get_tabu_penalty(
        self,
        state_hash: str,
        action_key: ActionKey,
        *,
        init_hash: Optional[str] = None,
        legal_actions_at_state: Optional[Sequence[ActionKey]] = None,
    ) -> float:
        """
        Returns a non-negative tabu penalty in `[0.0, 3.0]` to subtract from candidate score
        during stall mode. Always returns `0.0` for the last legal exit from `init_hash`.
        """
        if init_hash is not None and state_hash == init_hash and legal_actions_at_state is not None:
            if len(legal_actions_at_state) <= 1:
                return 0.0

        pen = 0.0
        if (state_hash, action_key) in self.closed_edges:
            if init_hash is None or state_hash != init_hash:
                pen = max(pen, 2.50)
            else:
                pen = max(pen, 0.80)

        blame = int(self.reset_blame_counts.get((state_hash, action_key), 0))
        if blame >= 2:
            pen = max(pen, min(2.0, 0.55 * float(blame - 1)))

        if len(self.current_action_prefix) < self.max_prefix_len:
            cand_prefix = tuple(self.current_action_prefix) + (action_key,)
            p_resets = int(self.prefix_reset_counts.get(cand_prefix, 0))
            if p_resets >= 2:
                pen = max(pen, min(1.80, 0.45 * float(p_resets - 1)))

        return float(pen)

    def score_path_reset_penalty(
        self,
        start_hash: str,
        path_actions: Sequence[ActionKey],
        *,
        init_hash: Optional[str] = None,
    ) -> float:
        """
        Evaluates cross-reset prefix/commitment penalty for a planned BFS path starting at
        `start_hash` (e.g. steering BFS away from depth-0 branches at `init_hash` that have
        repeatedly terminated in resets toward untried/lower-reset sibling branches).
        """
        if not path_actions:
            return 0.0
        first_a = path_actions[0]
        pen = 0.0
        blame0 = int(self.reset_blame_counts.get((start_hash, first_a), 0))
        if blame0 >= 2:
            pen += min(3.5, 0.65 * float(blame0 - 1))
        if (start_hash, first_a) in self.closed_edges:
            pen += 2.5 if (init_hash is None or start_hash != init_hash) else 1.2
        if start_hash == init_hash:
            for k in range(1, min(len(path_actions), self.max_prefix_len) + 1):
                pr = int(self.prefix_reset_counts.get(tuple(path_actions[:k]), 0))
                if pr >= 2:
                    pen += min(2.0, 0.35 * float(pr - 1))
                    break
        return float(pen)


# ============================================================================
# 3. ActionEquivalencePruner & 4. StallGuidedBeamPlanner
# ============================================================================


class ActionEquivalencePruner:
    """
    Tracks empirical per-action-type novelty yield on the current level and deduplicates
    redundant click candidates `(6, x, y)` during stall mode by grouping unprobed medoids
    into `(color, bbox_h, bbox_w, D4_patch_orbit)` equivalence classes.

    Prevents inert `ACTION6` click flooding on mixed `{1..5, 6}` boards (where 30+ Tier-1
    click medoids otherwise starve winning discrete actions `ACTION1..5`).
    """

    def __init__(self) -> None:
        self.reset_level()

    def reset_level(self) -> None:
        self.tries_by_type: Dict[int, int] = {i: 0 for i in range(8)}
        self.novel_by_type: Dict[int, int] = {i: 0 for i in range(8)}

    def record_outcome(self, action_key: ActionKey, *, is_new_state: bool) -> None:
        aid = int(action_key[0]) if isinstance(action_key, tuple) else int(action_key)
        if 0 <= aid < 8:
            self.tries_by_type[aid] = self.tries_by_type.get(aid, 0) + 1
            if is_new_state:
                self.novel_by_type[aid] = self.novel_by_type.get(aid, 0) + 1

    def get_novelty_yield(self, action_type: int) -> float:
        tr = int(self.tries_by_type.get(int(action_type), 0))
        if tr <= 0:
            return 1.0  # optimistic prior for untried action types
        return float(self.novel_by_type.get(int(action_type), 0)) / float(tr)

    def is_click_flooding(self, available_actions: Sequence[int]) -> bool:
        """
        True when on a mixed `{1..5, 6}` board, `ACTION6` has been tried >= 12 times with
        low novelty yield (< 0.15) while at least one available discrete action `1..5` is
        untried or achieves higher novelty yield (>= 0.25).
        """
        avail_s = {int(a) for a in available_actions}
        if 6 not in avail_s:
            return False
        simple_avail = [a for a in (1, 2, 3, 4, 5) if a in avail_s]
        if not simple_avail:
            return False
        c6_tr = int(self.tries_by_type.get(6, 0))
        if c6_tr < 12:
            return False
        c6_yield = self.get_novelty_yield(6)
        if c6_yield >= 0.15:
            return False
        best_simple_yield = max(self.get_novelty_yield(a) for a in simple_avail)
        return best_simple_yield >= 0.25

    @staticmethod
    def _d4_patch_orbit(grid: np.ndarray, cx: int, cy: int, radius: int = 2) -> Tuple[int, ...]:
        h, w = int(grid.shape[0]), int(grid.shape[1])
        size = 2 * radius + 1
        patch = np.full((size, size), -1, dtype=np.int16)
        for dy in range(-radius, radius + 1):
            yy = cy + dy
            if 0 <= yy < h:
                for dx in range(-radius, radius + 1):
                    xx = cx + dx
                    if 0 <= xx < w:
                        patch[dy + radius, dx + radius] = int(grid[yy, xx])
        best: Optional[Tuple[int, ...]] = None
        for k in range(4):
            rot = np.rot90(patch, k)
            for mat in (rot, np.fliplr(rot)):
                tup = tuple(int(v) for v in mat.ravel())
                if best is None or tup < best:
                    best = tup
        return best or ()

    def prune_candidates(
        self,
        frame_nope: np.ndarray,
        scored_candidates: Sequence[Tuple[float, ActionKey, Optional[Dict[str, Any]]]],
        *,
        max_per_class: int = 2,
        preserve_loci: Optional[Set[Tuple[int, int]]] = None,
    ) -> List[Tuple[float, ActionKey, Optional[Dict[str, Any]]]]:
        """
        Preserves all discrete actions (`1..5, 7`) and confirmed `preserve_loci`, while
        deduplicating excess click candidates in identical `(color, shape, D4-orbit)` classes.
        """
        arr = np.asarray(frame_nope, dtype=np.int32)
        if arr.ndim == 3:
            arr = arr[-1]
        loci = preserve_loci or set()
        kept: List[Tuple[float, ActionKey, Optional[Dict[str, Any]]]] = []
        deferred: List[Tuple[float, ActionKey, Optional[Dict[str, Any]]]] = []
        class_counts: Dict[Tuple[Any, ...], int] = {}

        for item in scored_candidates:
            sc, ak, info = item
            if not (isinstance(ak, tuple) and len(ak) == 3 and int(ak[0]) == 6):
                kept.append(item)
                continue
            cx, cy = int(ak[1]), int(ak[2])
            if (cx, cy) in loci:
                kept.append(item)
                continue
            col = int(arr[cy, cx]) if (0 <= cy < arr.shape[0] and 0 <= cx < arr.shape[1]) else -1
            bbox = info.get("bbox", (0, 0, 0, 0)) if isinstance(info, dict) else (0, 0, 0, 0)
            if isinstance(bbox, (tuple, list)) and len(bbox) == 4:
                bh = abs(int(bbox[2]) - int(bbox[0])) + 1
                bw = abs(int(bbox[3]) - int(bbox[1])) + 1
            else:
                bh, bw = 1, 1
            orb = self._d4_patch_orbit(arr, cx, cy, radius=2)
            eq_key = (col, min(bh, bw), max(bh, bw), orb)
            cnt = class_counts.get(eq_key, 0)
            if cnt < int(max_per_class):
                class_counts[eq_key] = cnt + 1
                kept.append(item)
            else:
                deferred.append(item)

        # Excess equivalent clicks are pruned unless every candidate was deferred (safety fallback)
        if not kept and deferred:
            return list(deferred)
        return kept


class StallGuidedBeamPlanner:
    """
    Stall-Activated multi-step guided beam planner (`depth <= 6`, `beam_width <= 12`).

    Evaluates fused goal distance:
        H_total(frame) = w_rel * H_relational(frame) + w_vlm * H_vlm_dsl(frame)
    using exact observed/predicted transitions (`predict_fn`) plus `CrossResetPrefixTabu`
    and optional `SphericalForkJEPASidecar` multi-step slow-slot lookahead.
    """

    def __init__(
        self,
        distiller: CrossLevelRelationalGoalDistiller,
        tabu: CrossResetPrefixTabu,
        *,
        max_depth: int = 6,
        beam_width: int = 12,
    ) -> None:
        self.distiller = distiller
        self.tabu = tabu
        self.max_depth = int(max_depth)
        self.beam_width = int(beam_width)

    def evaluate_fused_heuristic(
        self,
        frame_nope: np.ndarray,
        *,
        state_hash: Optional[str] = None,
        vlm_goal_heuristic: Optional[Callable[[np.ndarray], float]] = None,
        vlm_init_scale: Optional[float] = None,
        latch_id: Union[str, int] = "latch_default",
        observe: bool = True,
    ) -> Optional[float]:
        """
        Returns fused normalized goal distance (`0.0` = win satisfied, `~1.0` = initial state),
        or `None` if no goal signal exists. Normalizes raw Option-4 `compile_executable_goal_heuristic`
        distances (e.g. pixel counts or L1 gaps) by `vlm_init_scale` so they fuse cleanly with `H_goal`.
        Pass `observe=False` from speculative planners (e.g. `OptionLevelBeamPlanner`) to keep
        distiller per-level telemetry strictly read-only.
        """
        has_rel = self.distiller.num_predicates > 0
        has_vlm = vlm_goal_heuristic is not None
        if not has_rel and not has_vlm:
            return None

        # Fast-path when only distiller is active: score_goal_distance already applies the
        # [P0-2] 0.25*h_raw + 0.75*1.0 blend when all active predicates are falsified!
        if has_rel and not has_vlm:
            return float(
                self.distiller.score_goal_distance(
                    frame_nope,
                    state_hash=state_hash,
                    latch_id=latch_id,
                    observe=observe,
                )
            )

        # Track (weight, value, is_falsified, already_blended) so division by w_tot
        # never cancels 0.25x demotion when EVERY active heuristic term is falsified!
        vals: List[Tuple[float, float, bool, bool]] = []
        rel_all_fal = False
        if has_rel:
            rel_h, rel_all_fal = self.distiller._score_goal_distance_impl(
                frame_nope,
                state_hash=state_hash,
                latch_id=latch_id,
                observe=observe,
            )
            vals.append((0.25 if rel_all_fal else 1.0, float(rel_h), rel_all_fal, rel_all_fal))
        if has_vlm and vlm_goal_heuristic is not None:
            try:
                vh = float(vlm_goal_heuristic(frame_nope))
                if math.isfinite(vh) and vh >= 0.0:
                    if vlm_init_scale is not None and vlm_init_scale > 1e-6:
                        vh_norm = float(np.clip(vh / float(vlm_init_scale), 0.0, 2.0))
                    elif vh <= 1.0:
                        vh_norm = float(vh)
                    else:
                        vh_norm = float(math.tanh(vh / 32.0))
                    eff_w_fn = getattr(vlm_goal_heuristic, "effective_weight_for_latch", None)
                    is_fal_fn = getattr(vlm_goal_heuristic, "is_falsified_for_latch", None)
                    vlm_scale = float(eff_w_fn(latch_id)) if callable(eff_w_fn) else 1.0
                    vlm_fal = (
                        bool(is_fal_fn(latch_id))
                        if callable(is_fal_fn)
                        else (vlm_scale < 0.999)
                    )
                    selected_rank = int(getattr(vlm_goal_heuristic, "selected_rank", 0) or 0)
                    n_prior_wins = int(
                        getattr(
                            self.distiller,
                            "num_wins",
                            len(getattr(self.distiller, "wins", ())),
                        )
                    )
                    if has_rel and not rel_all_fal and (selected_rank >= 1 or n_prior_wins >= 2):
                        vlm_w = 0.35 * vlm_scale
                    else:
                        vlm_w = 1.2 * vlm_scale
                    vals.append((vlm_w, vh_norm, vlm_fal, False))
            except (ValueError, TypeError, RuntimeError, ArithmeticError):
                pass
        if not vals:
            return None
        all_terms_falsified = all(fal for _, _, fal, _ in vals)
        w_tot = 0.0
        w_sum = 0.0
        for w, v, _, already_blended in vals:
            v_eff = (
                float(0.25 * v + 0.75 * 1.0)
                if (all_terms_falsified and not already_blended)
                else v
            )
            w_sum += w * v_eff
            w_tot += w
        return float(w_sum / max(1e-8, w_tot))

    def plan_guided_sequence(
        self,
        start_frame_nope: np.ndarray,
        start_hash: str,
        candidate_actions: Sequence[ActionKey],
        predict_fn: Callable[[np.ndarray, ActionKey], Optional[np.ndarray]],
        *,
        vlm_goal_heuristic: Optional[Callable[[np.ndarray], float]] = None,
        vlm_init_scale: Optional[float] = None,
        init_hash: Optional[str] = None,
        min_improvement: float = 0.08,
        latch_id: Union[str, int] = "latch_default",
    ) -> Optional[List[ActionKey]]:
        """
        Runs a fast multi-step (`<= max_depth`) beam search over `predict_fn` to find an
        action sequence reducing `H_total` by at least `min_improvement`.
        Rejects terminating `best_seq` on any `nxt_sh in self.distiller.falsified_mirage_states`
        while still allowing traversal through mirage states to deeper non-mirage states.
        """
        eff_vlm_scale = vlm_init_scale
        if eff_vlm_scale is None and vlm_goal_heuristic is not None:
            try:
                v0 = float(vlm_goal_heuristic(start_frame_nope))
                if math.isfinite(v0) and v0 > 1e-6:
                    eff_vlm_scale = v0
            except (ValueError, TypeError, RuntimeError, ArithmeticError):
                eff_vlm_scale = None

        base_h = self.evaluate_fused_heuristic(
            start_frame_nope,
            state_hash=start_hash,
            vlm_goal_heuristic=vlm_goal_heuristic,
            vlm_init_scale=eff_vlm_scale,
            latch_id=latch_id,
        )
        if base_h is None or not candidate_actions:
            return None

        actions_pool = list(candidate_actions)[:28]
        # Beam entry: (heuristic_val, depth, frame_nope, state_hash, action_seq)
        beam: List[Tuple[float, int, np.ndarray, str, List[ActionKey]]] = [
            (base_h, 0, start_frame_nope, start_hash, [])
        ]
        visited: Set[str] = {start_hash}
        best_h = base_h
        best_seq: Optional[List[ActionKey]] = None

        for depth in range(1, self.max_depth + 1):
            next_beam: List[Tuple[float, int, np.ndarray, str, List[ActionKey]]] = []
            for cur_h, _, cur_f, cur_sh, seq in beam:
                for ak in actions_pool:
                    tabu_p = self.tabu.get_tabu_penalty(
                        cur_sh, ak, init_hash=init_hash, legal_actions_at_state=actions_pool
                    )
                    if tabu_p >= 2.0:
                        continue
                    nxt_f = predict_fn(cur_f, ak)
                    if nxt_f is None:
                        continue
                    nxt_sh = hash_grid_fast(nxt_f)
                    if nxt_sh in visited:
                        continue
                    visited.add(nxt_sh)
                    nh = self.evaluate_fused_heuristic(
                        nxt_f,
                        state_hash=nxt_sh,
                        vlm_goal_heuristic=vlm_goal_heuristic,
                        vlm_init_scale=eff_vlm_scale,
                        latch_id=latch_id,
                    )
                    if nh is None:
                        continue
                    eff_h = nh + 0.05 * tabu_p
                    new_seq = seq + [ak]
                    is_mirage_term = nxt_sh in self.distiller.falsified_mirage_states
                    if (not is_mirage_term) and nh < best_h - 1e-4:
                        best_h = nh
                        best_seq = new_seq
                    next_beam.append((eff_h, depth, nxt_f, nxt_sh, new_seq))
            if not next_beam:
                break
            next_beam.sort(key=lambda item: (item[0], item[1]))
            beam = next_beam[: self.beam_width]
            if best_h <= 1e-4:
                break

        if best_seq is not None and (base_h - best_h) >= float(min_improvement):
            return best_seq
        return None

    def score_jepa_rollout_lookahead(
        self,
        frame_nope: np.ndarray,
        action_key: ActionKey,
        jepa_sidecar: Any,
        *,
        horizon: int = 6,
        state_hash: Optional[str] = None,
    ) -> float:
        """
        Optional `H=6` SphericalForkJEPASidecar rollout lookahead for stalled states where
        exact symbolic forward prediction is unavailable. Rewards predicted cumulative
        slow-slot geodesic leverage discounted by multi-step drift risk.
        """
        if jepa_sidecar is None:
            return 0.0
        try:
            import torch

            tok = jepa_sidecar._get_cached_tokenization(
                frame_nope, state_hash=state_hash, update_tracker=False
            )
            if not np.any(tok.mask):
                return 0.0
            dev = next(jepa_sidecar.parameters()).device
            z0 = torch.from_numpy(tok.z).to(dev)
            sm = torch.from_numpy(tok.slow_mask).to(dev)
            am = torch.from_numpy(tok.mask).to(dev)
            actions_seq = [action_key] * max(1, int(horizon))
            with torch.no_grad():
                traj = jepa_sidecar.rollout(
                    z0,
                    actions_seq,
                    slow_mask=sm,
                    active_mask=am,
                    frame_shape=tok.frame_shape,
                    apply_drift_recovery=True,
                )
                z_end = traj[-1]
                dots = torch.sum(z0 * z_end, dim=-1).clamp(-1.0, 1.0)
                ang = torch.acos(dots)
                slow_act = sm & am
                disp = float(ang[slow_act].mean().item()) if slow_act.any() else float(ang[am].mean().item())
            d_risk = float(jepa_sidecar.drift_pool.estimate_drift_risk(action_key, horizon=horizon))
            return float(np.clip(math.tanh(disp / 0.85) * (1.0 - 0.5 * d_risk), 0.0, 1.0))
        except (ValueError, TypeError, RuntimeError, AttributeError):
            return 0.0


__all__ = [
    "ActionKey",
    "COLOR_ROLE_NAMES",
    "RelationalGridSummary",
    "extract_relational_grid_summary",
    "extract_color_roles",
    "format_topological_hud",
    "enrich_prior_win_summary_v07",
    "WinTransitionRecord",
    "InducedGoalPredicate",
    "CrossLevelRelationalGoalDistiller",
    "CrossResetPrefixTabu",
    "ActionEquivalencePruner",
    "StallGuidedBeamPlanner",
]
