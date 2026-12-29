"""
darksnail.macro_options_v6: Option-Level Macro Beam Planning & Causal Subgoal Synthesis (DarkSnail v0.6.0).

Strictly zero-leakage and 100% game-agnostic (ARC3_INTEGRITY_MANIFEST compliant):
  - ZERO game-ID branching, ZERO environment inspection, deterministic under seed.
  - Fast CPU/GPU execution (deterministic `max_expansions=48` node budget with `500ms` emergency watchdog).

Components:
  1. `MacroOption`: Typed multi-step option descriptor (`nav_to_contact`, `latch_transition`,
     `click_causal_slot`, `toggle_orbit_rep`, `primitive`).
  2. `CausalSubgoal` & `CausalSubgoalStack`: TTL-gated, cooldown-protected subgoal stack
     synthesizing temporary upstream switch/key subgoals from `SphericalForkJEPASidecar`'s
     sparse causal influence matrix when terminal goal distance plateaus.
  3. `MacroOptionCompiler`: Compiles domain-general multi-step macros via 2D grid A* navigation
     respecting wall & tropical-latch unlocked colors, tropical latch transition shortest paths,
     and click-orbit deduplicated / cyclic-LUT toggle macros.
  4. `OptionLevelBeamPlanner`: Combines compiled `MacroOption`s with primitive fallback actions
     under `CrossResetPrefixTabu`, fused `H_active` (`subgoal_heuristic` or relational+VLM goal),
     and `SphericalForkJEPASidecar` rollout lookahead for unmodeled branches.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
import heapq
import math
import time
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Set, Tuple, Union

import numpy as np

from .goal_distiller_v5 import (
    ActionEquivalencePruner,
    CrossLevelRelationalGoalDistiller,
    CrossResetPrefixTabu,
    StallGuidedBeamPlanner,
    _bbox_chebyshev_gap,
)
from .jepa_sidecar import ActionKey, SlotInfo, _fast_extract_4cc, hash_grid_fast


# ============================================================================
# Shared Internal Grid / World-Model Utilities
# ============================================================================


def _to_2d_grid(frame: np.ndarray) -> np.ndarray:
    arr = np.asarray(frame, dtype=np.int32)
    if arr.ndim == 3:
        arr = arr[-1]
    return np.clip(arr, 0, 15)


def _hash_frame(frame: np.ndarray, world_model: Any = None) -> str:
    if world_model is not None:
        splitter = getattr(world_model, "splitter", None)
        if splitter is not None and hasattr(splitter, "hash_nope"):
            return str(splitter.hash_nope(frame))
    return hash_grid_fast(frame)


def _get_wm_nope_frame(world_model: Any, state_hash: str) -> Optional[np.ndarray]:
    if world_model is None:
        return None
    get_nf = getattr(world_model, "get_nope_frame", None)
    if callable(get_nf):
        nf = get_nf(state_hash)
        if nf is not None:
            return _to_2d_grid(nf)
    sf = getattr(world_model, "state_frames", None)
    if isinstance(sf, dict) and state_hash in sf:
        raw = sf[state_hash]
        splitter = getattr(world_model, "splitter", None)
        if splitter is not None and hasattr(splitter, "project_nope"):
            return _to_2d_grid(splitter.project_nope(raw))
        return _to_2d_grid(raw)
    return None


def _get_tropical_sheaf(world_model: Any) -> Any:
    if world_model is None:
        return None
    sheaf = getattr(world_model, "tropical_sheaf", None)
    if sheaf is not None:
        return sheaf
    return getattr(world_model, "tropical_latch_sheaf", None)


def _bboxes_4adjacent_or_overlap(
    b1: Tuple[int, int, int, int], b2: Tuple[int, int, int, int]
) -> bool:
    dy = max(0, max(b1[0] - b2[2], b2[0] - b1[2]))
    dx = max(0, max(b1[1] - b2[3], b2[1] - b1[3]))
    return (dy == 0 and dx <= 1) or (dx == 0 and dy <= 1)


def _bboxes_overlap(
    b1: Tuple[int, int, int, int], b2: Tuple[int, int, int, int]
) -> bool:
    return not (b1[2] < b2[0] or b2[2] < b1[0] or b1[3] < b2[1] or b2[3] < b1[1])


def _find_ego_bbox_from_comps(
    comps: Sequence[Tuple[int, int, int, int, int, int, float, float]],
    ego_colors: Set[int],
) -> Optional[Tuple[int, int, int, int]]:
    best: Optional[Tuple[int, int, int, int]] = None
    best_area = 10**9
    for area, y0, x0, y1, x1, col, _, _ in comps:
        if col not in ego_colors:
            continue
        bh = y1 - y0 + 1
        bw = x1 - x0 + 1
        if area > 256 or max(bh, bw) > 28:
            continue
        if area < best_area:
            best_area = area
            best = (y0, x0, y1, x1)
    return best


def _infer_single_step_delta(
    grid_prev: np.ndarray,
    grid_next: np.ndarray,
    *,
    ego_colors_hint: Optional[Set[int]] = None,
) -> Optional[Tuple[int, int, int]]:
    """
    Infers `(dy, dx, color)` of the single compact component that translated between
    `grid_prev` and `grid_next`, returning `None` if no unambiguous translation occurred.
    """
    if grid_prev.shape != grid_next.shape or np.array_equal(grid_prev, grid_next):
        return None
    comps_p, bg_p = _fast_extract_4cc(grid_prev, max_components=32)
    comps_n, _ = _fast_extract_4cc(grid_next, max_components=32)
    if not comps_p or not comps_n:
        return None

    by_sig_p: Dict[Tuple[int, int, int, int], List[Tuple[int, int, int, int]]] = {}
    for area, y0, x0, y1, x1, col, _, _ in comps_p:
        if col == bg_p or area > 256:
            continue
        sig = (col, y1 - y0 + 1, x1 - x0 + 1, area)
        by_sig_p.setdefault(sig, []).append((y0, x0, y1, x1))

    by_sig_n: Dict[Tuple[int, int, int, int], List[Tuple[int, int, int, int]]] = {}
    for area, y0, x0, y1, x1, col, _, _ in comps_n:
        if col == bg_p or area > 256:
            continue
        sig = (col, y1 - y0 + 1, x1 - x0 + 1, area)
        by_sig_n.setdefault(sig, []).append((y0, x0, y1, x1))

    best_cand: Optional[Tuple[int, int, int, int]] = None  # (priority, dy, dx, col)
    hint = ego_colors_hint or set()
    for sig, p_boxes in by_sig_p.items():
        n_boxes = by_sig_n.get(sig)
        if not n_boxes or len(p_boxes) != len(n_boxes):
            continue
        p_set = set(p_boxes)
        n_set = set(n_boxes)
        moved_p = sorted(p_set - n_set)
        moved_n = sorted(n_set - p_set)
        if len(moved_p) == 1 and len(moved_n) == 1:
            py0, px0, _, _ = moved_p[0]
            ny0, nx0, _, _ = moved_n[0]
            dy = ny0 - py0
            dx = nx0 - px0
            if dy == 0 and dx == 0:
                continue
            # Prefer axis-aligned strides and hinted ego colors
            if dy != 0 and dx != 0:
                continue
            col = sig[0]
            prio = (2 if col in hint else 0) + (1 if max(abs(dy), abs(dx)) <= 8 else 0)
            if best_cand is None or prio > best_cand[0]:
                best_cand = (prio, dy, dx, col)

    if best_cand is None:
        return None
    return best_cand[1], best_cand[2], best_cand[3]


# ============================================================================
# 1. MacroOption Dataclass
# ============================================================================


@dataclass
class MacroOption:
    kind: str  # "nav_to_contact" | "latch_transition" | "click_causal_slot" | "toggle_orbit_rep" | "primitive"
    actions: Tuple[ActionKey, ...]
    target_slot_id: Optional[int] = None
    target_color: Optional[int] = None
    predicted_end_frame: Optional[np.ndarray] = None
    predicted_end_hash: Optional[str] = None
    priority: float = 0.0
    step_hashes: Optional[Tuple[Optional[str], ...]] = None


# ============================================================================
# 2. CausalSubgoal & CausalSubgoalStack
# ============================================================================


@dataclass
class CausalSubgoal:
    slot_id: int
    color: int
    slot_bbox: Tuple[int, int, int, int]  # (y0, x0, y1, x1) inclusive
    initial_z: np.ndarray
    leverage_score: float
    ttl_remaining: int
    created_step: int = 0
    is_pure_click: bool = False
    target_colors: Tuple[int, ...] = ()
    initial_patch: Optional[np.ndarray] = None
    best_h: float = 1e9
    stagnation_steps: int = 0


class CausalSubgoalStack:
    """
    Bounded-depth, TTL-gated causal subgoal stack with per-slot cooldowns.

    Guarantees finite subgoal overhead: each pushed subgoal runs for at most `default_ttl`
    steps before popping either `"achieved"` (on slot geodesic displacement > 0.15 or
    bbox/color mutation) or `"expired"` (placing `slot_id` into cooldown for `cooldown_steps`).
    """

    def __init__(
        self,
        max_depth: int = 2,
        default_ttl: int = 32,
        cooldown_steps: int = 64,
        max_pushes_per_level: int = 6,
        max_stagnation_steps: int = 12,
    ) -> None:
        self.max_depth = max(1, int(max_depth))
        self.default_ttl = max(1, int(default_ttl))
        self.cooldown_steps = max(0, int(cooldown_steps))
        self.max_pushes_per_level = max(1, int(max_pushes_per_level))
        self.max_stagnation_steps = max(1, int(max_stagnation_steps))
        self.stack: List[CausalSubgoal] = []
        self.cooldown_until: Dict[int, int] = {}
        self.subgoals_pushed: int = 0
        self.subgoals_achieved: int = 0
        self.subgoals_expired: int = 0

    def reset_level(self) -> None:
        self.stack.clear()
        self.cooldown_until.clear()
        self.subgoals_pushed = 0
        self.subgoals_achieved = 0
        self.subgoals_expired = 0

    @property
    def active_subgoal(self) -> Optional[CausalSubgoal]:
        return self.stack[-1] if self.stack else None

    @property
    def is_active(self) -> bool:
        return bool(self.stack)

    @property
    def depth(self) -> int:
        return len(self.stack)

    def active_click_target_bbox(self) -> Optional[Tuple[int, int, int, int]]:
        """Returns the active subgoal's `(y0, x0, y1, x1)` bbox for click-prioritization, or `None`."""
        if not self.stack:
            return None
        return self.stack[-1].slot_bbox

    def active_target_slot_id(self) -> Optional[int]:
        if not self.stack:
            return None
        return int(self.stack[-1].slot_id)

    def get_diagnostics(self) -> Dict[str, Any]:
        return {
            "subgoals_pushed": int(self.subgoals_pushed),
            "subgoals_achieved": int(self.subgoals_achieved),
            "subgoals_expired": int(self.subgoals_expired),
            "stack_depth": int(len(self.stack)),
            "active_slot_id": self.active_target_slot_id(),
        }

    def maybe_synthesize_on_plateau(
        self,
        frame_nope: np.ndarray,
        target_colors: Iterable[int],
        jepa_sidecar: Any,
        *,
        ego_colors: Optional[Iterable[int]] = None,
        wall_colors: Optional[Iterable[int]] = None,
        is_pure_click: bool = False,
        step_idx: int = 0,
        state_hash: Optional[str] = None,
        mirage_triggered: bool = False,
        falsified_target_colors: Optional[Set[int]] = None,
    ) -> Optional[CausalSubgoal]:
        """
        Queries `jepa_sidecar.query_upstream_causal_slots(...)` on a terminal-goal plateau
        and pushes the highest-leverage eligible upstream switch slot onto the stack.
        When `mirage_triggered=True`, explicitly avoids re-targeting any color in
        `falsified_target_colors` so synthesis seeks missing upstream prerequisites.
        """
        if jepa_sidecar is None or len(self.stack) >= self.max_depth:
            return None
        if self.subgoals_pushed >= self.max_pushes_per_level:
            return None
        if not hasattr(jepa_sidecar, "query_upstream_causal_slots"):
            return None

        cur_step = int(step_idx)
        exclude: Set[int] = {sg.slot_id for sg in self.stack}
        for sid, until_step in self.cooldown_until.items():
            if cur_step < until_step:
                exclude.add(int(sid))

        tgt_tuple = tuple(sorted({int(c) for c in target_colors}))
        ego_list = list(ego_colors) if ego_colors is not None else None
        wall_list = list(wall_colors) if wall_colors is not None else None
        falsified_cols: Set[int] = (
            {int(c) for c in falsified_target_colors}
            if falsified_target_colors is not None
            else set()
        )
        query_top_k = 6 if mirage_triggered else 3

        def _query_upstream(q_targets: Tuple[int, ...]) -> List[Tuple[float, SlotInfo]]:
            try:
                return list(
                    jepa_sidecar.query_upstream_causal_slots(
                        frame_nope,
                        q_targets,
                        ego_colors=ego_list,
                        exclude_slots=exclude,
                        wall_colors=wall_list,
                        state_hash=state_hash,
                        top_k=query_top_k,
                    )
                )
            except TypeError:
                return list(
                    jepa_sidecar.query_upstream_causal_slots(
                        frame_nope,
                        q_targets,
                        ego_colors=ego_list,
                        exclude_slots=exclude,
                        state_hash=state_hash,
                        top_k=query_top_k,
                    )
                )

        cands: List[Tuple[float, SlotInfo]] = _query_upstream(tgt_tuple)
        if mirage_triggered and falsified_cols:
            non_falsified = [
                item for item in cands if int(item[1].color) not in falsified_cols
            ]
            if not non_falsified:
                merged_targets = tuple(sorted(set(tgt_tuple) | falsified_cols))
                if merged_targets != tgt_tuple:
                    cands_merged = _query_upstream(merged_targets)
                    non_falsified = [
                        item for item in cands_merged if int(item[1].color) not in falsified_cols
                    ]
            if non_falsified:
                lev_score, sinfo = non_falsified[0]
            elif cands:
                lev_score, sinfo = cands[0]
            else:
                return None
        else:
            if not cands:
                return None
            lev_score, sinfo = cands[0]
        arr = _to_2d_grid(frame_nope)
        sh = state_hash or hash_grid_fast(arr)
        tok = jepa_sidecar._get_cached_tokenization(
            arr,
            state_hash=sh,
            update_tracker=False,
            ego_colors=({int(c) for c in ego_list} if ego_list else None),
        )
        init_z = tok.z[sinfo.slot_id].copy()
        h_g, w_g = int(arr.shape[0]), int(arr.shape[1])
        py0 = max(0, min(h_g - 1, int(sinfo.bbox[0])))
        py1 = max(0, min(h_g - 1, int(sinfo.bbox[2])))
        px0 = max(0, min(w_g - 1, int(sinfo.bbox[1])))
        px1 = max(0, min(w_g - 1, int(sinfo.bbox[3])))
        init_patch = arr[py0 : py1 + 1, px0 : px1 + 1].copy()

        sg = CausalSubgoal(
            slot_id=int(sinfo.slot_id),
            color=int(sinfo.color),
            slot_bbox=tuple(int(v) for v in sinfo.bbox),  # type: ignore[arg-type]
            initial_z=init_z,
            leverage_score=float(lev_score),
            ttl_remaining=int(self.default_ttl),
            created_step=cur_step,
            is_pure_click=bool(is_pure_click),
            target_colors=tgt_tuple,
            initial_patch=init_patch,
        )
        self.stack.append(sg)
        self.subgoals_pushed += 1
        return sg

    def compile_subgoal_heuristic(
        self,
        ego_colors: Optional[Iterable[int]] = None,
    ) -> Optional[Callable[[np.ndarray], float]]:
        """
        Compiles a fast `[0, 1]` distance heuristic for the active top subgoal:
          - Discrete boards: normalized Chebyshev gap from ego bbox to `subgoal.slot_bbox`
            (returns `0.0` immediately if the subgoal bbox color has already mutated).
          - Pure-click boards: returns a bbox-mutation heuristic (`1.0` unchanged -> `0.0` mutated);
            use `active_click_target_bbox()` alongside it for direct click-option prioritization.
        """
        if not self.stack:
            return None
        sg = self.stack[-1]
        sb = sg.slot_bbox
        scol = int(sg.color)
        ego_set: Set[int] = {int(c) for c in ego_colors} if ego_colors is not None else set()

        if sg.is_pure_click:
            def _click_subgoal_h(frame_nope: np.ndarray) -> float:
                arr = _to_2d_grid(frame_nope)
                h, w = int(arr.shape[0]), int(arr.shape[1])
                y0 = max(0, min(h - 1, sb[0]))
                y1 = max(0, min(h - 1, sb[2]))
                x0 = max(0, min(w - 1, sb[1]))
                x1 = max(0, min(w - 1, sb[3]))
                patch = arr[y0 : y1 + 1, x0 : x1 + 1]
                if patch.size == 0:
                    return 0.0
                return 1.0 if bool(np.any(patch == scol)) else 0.0

            return _click_subgoal_h

        def _discrete_subgoal_h(frame_nope: np.ndarray) -> float:
            arr = _to_2d_grid(frame_nope)
            h, w = int(arr.shape[0]), int(arr.shape[1])
            y0 = max(0, min(h - 1, sb[0]))
            y1 = max(0, min(h - 1, sb[2]))
            x0 = max(0, min(w - 1, sb[1]))
            x1 = max(0, min(w - 1, sb[3]))
            patch = arr[y0 : y1 + 1, x0 : x1 + 1]
            # If the switch at slot_bbox mutated/disappeared, subgoal is achieved!
            if patch.size > 0 and not np.any(patch == scol):
                return 0.0

            comps, bg_col = _fast_extract_4cc(arr, max_components=32)
            ego_bbox: Optional[Tuple[int, int, int, int]] = None
            if ego_set:
                ego_bbox = _find_ego_bbox_from_comps(comps, ego_set)
            if ego_bbox is None:
                # Fallback: smallest non-bg, non-subgoal component
                best_area = 10**9
                for area, cy0, cx0, cy1, cx1, col, _, _ in comps:
                    if col == bg_col or col == scol or area > 256:
                        continue
                    if (cy0, cx0, cy1, cx1) == sb:
                        continue
                    if area < best_area:
                        best_area = area
                        ego_bbox = (cy0, cx0, cy1, cx1)
            if ego_bbox is None:
                return 1.0
            gap = _bbox_chebyshev_gap(ego_bbox, sb)
            scale = float(max(1, max(h, w)))
            return float(np.clip(gap / scale, 0.0, 1.0))

        return _discrete_subgoal_h

    def step_and_check_pop(
        self,
        frame_nope: np.ndarray,
        jepa_sidecar: Any,
        *,
        step_idx: int = 0,
        state_hash: Optional[str] = None,
        ego_colors: Optional[Iterable[int]] = None,
        active_macro_advancing: bool = False,
    ) -> Optional[str]:
        """
        Advances the active subgoal by 1 step and pops immediately with:
          - `"achieved"` if `slot_id` geodesic angle from `initial_z` > 0.15 OR its bbox/color mutated,
          - `"expired"` if `ttl_remaining <= 0` or Chebyshev stagnation reaches `max_stagnation_steps`
            (paused while `active_macro_advancing=True`, while TTL still decrements per Theorem 15b).
        Returns `None` if the stack is empty or the subgoal remains active.
        """
        if not self.stack:
            return None
        sg = self.stack[-1]
        arr = _to_2d_grid(frame_nope)
        sh = state_hash or hash_grid_fast(arr)

        h_g, w_g = int(arr.shape[0]), int(arr.shape[1])
        py0 = max(0, min(h_g - 1, sg.slot_bbox[0]))
        py1 = max(0, min(h_g - 1, sg.slot_bbox[2]))
        px0 = max(0, min(w_g - 1, sg.slot_bbox[1]))
        px1 = max(0, min(w_g - 1, sg.slot_bbox[3]))
        cur_patch = arr[py0 : py1 + 1, px0 : px1 + 1]

        def _patch_mutated() -> bool:
            if sg.initial_patch is not None and sg.initial_patch.shape == cur_patch.shape:
                return not np.array_equal(cur_patch, sg.initial_patch)
            return cur_patch.size > 0 and not np.any(cur_patch == sg.color)

        achieved = False
        if jepa_sidecar is not None and hasattr(jepa_sidecar, "_get_cached_tokenization"):
            tok = jepa_sidecar._get_cached_tokenization(arr, state_hash=sh, update_tracker=False)
            cur_slot: Optional[SlotInfo] = None
            for s in tok.slots:
                if s.slot_id == sg.slot_id:
                    cur_slot = s
                    break
            if cur_slot is None or not cur_slot.active:
                # Only credit achievement on missing/truncated slot if bbox pixels actually mutated
                achieved = _patch_mutated()
            elif cur_slot.color != sg.color or cur_slot.bbox != sg.slot_bbox:
                # Guard against slot_id recycling under >16-component truncation: verify bbox pixels mutated
                achieved = _patch_mutated()
            else:
                z_cur = tok.z[sg.slot_id]
                dot = float(np.clip(np.dot(z_cur, sg.initial_z), -1.0, 1.0))
                ang = math.acos(dot)
                if ang > 0.15:
                    achieved = True
        else:
            achieved = _patch_mutated()

        if achieved:
            self.stack.pop()
            self.subgoals_achieved += 1
            self.cooldown_until[sg.slot_id] = int(step_idx) + max(8, int(self.cooldown_steps) // 2)
            return "achieved"

        sg.ttl_remaining -= 1
        if sg.ttl_remaining <= 0:
            self.stack.pop()
            self.subgoals_expired += 1
            self.cooldown_until[sg.slot_id] = int(step_idx) + int(self.cooldown_steps)
            return "expired"

        if ego_colors:
            h_fn = self.compile_subgoal_heuristic(ego_colors=ego_colors)
            if h_fn is not None:
                cur_h = float(h_fn(arr))
                if cur_h < sg.best_h - 1e-4:
                    sg.best_h = cur_h
                    sg.stagnation_steps = 0
                elif not active_macro_advancing:
                    sg.stagnation_steps += 1
                    if sg.stagnation_steps >= self.max_stagnation_steps:
                        self.stack.pop()
                        self.subgoals_expired += 1
                        self.cooldown_until[sg.slot_id] = int(step_idx) + int(self.cooldown_steps)
                        return "expired"

        return None


# ============================================================================
# 3. MacroOptionCompiler
# ============================================================================


class MacroOptionCompiler:
    """
    Domain-general multi-step MacroOption compiler:
      - `compile_nav_to_contact_options`: 2D grid A* (`max_nodes=512`) around obstacles
        (respecting `ContactGraphSheaf` / blocking colors and `TropicalStateLatchSheaf.get_unlocked_colors()`)
        verified step-by-step via `predict_fn` / `world_model.predict_action_outcome`.
      - `compile_latch_transition_options`: Multi-step paths to alternate discovered latch states
        via `TropicalStateLatchSheaf.shortest_action_sequence` and `out_edges` BFS.
      - `compile_click_orbit_options`: Deduplicated via `ActionEquivalencePruner`, prioritized by
        `compute_slot_click_influence` + `priority_bbox`, plus cyclic multi-click toggle macros
        `(ak,)*2` and `(ak,)*3` for `learned_operators` LUTs.
    """

    @staticmethod
    def _extract_strides_and_ego(
        grid: np.ndarray,
        dir_actions: Sequence[int],
        world_model: Any,
        step_predict: Optional[Callable[[np.ndarray, ActionKey], Optional[np.ndarray]]] = None,
    ) -> Tuple[Dict[int, Tuple[int, int]], Set[int]]:
        strides: Dict[int, Tuple[int, int]] = {}
        ego_colors: Set[int] = set()
        dreamer = getattr(world_model, "relational_dreamer", None)

        if dreamer is not None:
            raw_ego = getattr(dreamer, "ego_colors", None)
            if raw_ego:
                ego_colors.update(int(c) for c in raw_ego)
            kgen = getattr(dreamer, "kinematic_generators", None)
            if isinstance(kgen, dict):
                for a in dir_actions:
                    if a in kgen:
                        entry = kgen[a]
                        dy, dx = int(entry[0]), int(entry[1])
                        is_sliding = bool(entry[2]) if len(entry) >= 3 else False
                        if (dy != 0 or dx != 0) and (not is_sliding or max(abs(dy), abs(dx)) <= 8):
                            strides[a] = (dy, dx)

        # Fallback 1: infer from observed out_edges + state_frames
        missing = [a for a in dir_actions if a not in strides]
        if missing and world_model is not None:
            out_edges = getattr(world_model, "out_edges", None)
            if isinstance(out_edges, dict):
                for sh_u, emap in out_edges.items():
                    if not missing:
                        break
                    f_u = None
                    for a in list(missing):
                        sh_v = emap.get(a)
                        if sh_v is None or sh_v == sh_u:
                            continue
                        if f_u is None:
                            f_u = _get_wm_nope_frame(world_model, sh_u)
                            if f_u is None:
                                break
                        f_v = _get_wm_nope_frame(world_model, sh_v)
                        if f_v is None:
                            continue
                        inferred = _infer_single_step_delta(f_u, f_v, ego_colors_hint=ego_colors)
                        if inferred is not None:
                            dy, dx, col = inferred
                            strides[a] = (dy, dx)
                            ego_colors.add(col)
                            missing.remove(a)

        # Fallback 2: probe step_predict directly on current frame (and 1 stepped neighbor if needed)
        missing = [a for a in dir_actions if a not in strides]
        if missing and step_predict is not None:
            probe_frames: List[np.ndarray] = [grid]
            for a in list(missing):
                nf = step_predict(grid, a)
                if nf is None:
                    continue
                nf2 = _to_2d_grid(nf)
                inferred = _infer_single_step_delta(grid, nf2, ego_colors_hint=ego_colors)
                if inferred is not None:
                    dy, dx, col = inferred
                    strides[a] = (dy, dx)
                    ego_colors.add(col)
                    missing.remove(a)
                    if len(probe_frames) < 3:
                        probe_frames.append(nf2)
            # If one direction was blocked at start_frame, probe from 1 unblocked neighbor frame
            if missing and len(probe_frames) > 1:
                for pf in probe_frames[1:]:
                    if not missing:
                        break
                    for a in list(missing):
                        nf = step_predict(pf, a)
                        if nf is None:
                            continue
                        nf2 = _to_2d_grid(nf)
                        inferred = _infer_single_step_delta(pf, nf2, ego_colors_hint=ego_colors)
                        if inferred is not None:
                            dy, dx, col = inferred
                            strides[a] = (dy, dx)
                            ego_colors.add(col)
                            missing.remove(a)

        return strides, ego_colors

    @staticmethod
    def _extract_wall_colors(
        world_model: Any,
        ego_colors: Set[int],
        bg_color: int,
    ) -> Set[int]:
        walls: Set[int] = set()
        unlocked: Set[int] = set()
        dreamer = getattr(world_model, "relational_dreamer", None)

        if dreamer is not None:
            walls.update(int(c) for c in getattr(dreamer, "wall_colors", ()))
            unlocked.update(int(c) for c in getattr(dreamer, "collectible_colors", ()))
            sheaf = getattr(dreamer, "contact_sheaf", None)
            if sheaf is not None and hasattr(sheaf, "nodes"):
                for node in sheaf.nodes.values():
                    if getattr(node, "is_wall", False):
                        walls.add(int(node.color))

        if world_model is not None:
            for attr in ("wall_colors", "blocking_colors"):
                raw_w = getattr(world_model, attr, None)
                if raw_w:
                    walls.update(int(c) for c in raw_w)
            wm_sheaf = getattr(world_model, "contact_sheaf", None)
            if wm_sheaf is not None and hasattr(wm_sheaf, "nodes"):
                for node in wm_sheaf.nodes.values():
                    if getattr(node, "is_wall", False):
                        walls.add(int(node.color))

        tropical = _get_tropical_sheaf(world_model)
        if tropical is not None and hasattr(tropical, "get_unlocked_colors"):
            latch_sig = getattr(dreamer, "last_latch_signature", None) if dreamer is not None else None
            try:
                ul = tropical.get_unlocked_colors(latch_sig)
            except TypeError:
                ul = tropical.get_unlocked_colors()
            if ul:
                unlocked.update(int(c) for c in ul)

        return (walls - unlocked - ego_colors) - {int(bg_color)}

    @staticmethod
    def _build_blocked_topleft_mask(
        grid: np.ndarray,
        wall_colors: Set[int],
        ego_h: int,
        ego_w: int,
    ) -> np.ndarray:
        h, w = int(grid.shape[0]), int(grid.shape[1])
        out_h = max(0, h - ego_h + 1)
        out_w = max(0, w - ego_w + 1)
        if out_h == 0 or out_w == 0 or not wall_colors:
            return np.zeros((out_h, out_w), dtype=np.bool_)
        obs = np.isin(grid, list(wall_colors)).astype(np.int32)
        ps = np.zeros((h + 1, w + 1), dtype=np.int32)
        ps[1:, 1:] = obs.cumsum(axis=0).cumsum(axis=1)
        win_sum = (
            ps[ego_h : h + 1, ego_w : w + 1]
            - ps[0:out_h, ego_w : w + 1]
            - ps[ego_h : h + 1, 0:out_w]
            + ps[0:out_h, 0:out_w]
        )
        return win_sum > 0

    @staticmethod
    def _run_grid_astar(
        start_yx: Tuple[int, int],
        ego_hw: Tuple[int, int],
        target_bbox: Tuple[int, int, int, int],
        strides: Dict[int, Tuple[int, int]],
        blocked_tl: np.ndarray,
        *,
        max_steps: int = 24,
        max_nodes: int = 512,
    ) -> Optional[List[int]]:
        sy, sx = start_yx
        ego_h, ego_w = ego_hw
        out_h, out_w = int(blocked_tl.shape[0]), int(blocked_tl.shape[1])
        if sy < 0 or sy >= out_h or sx < 0 or sx >= out_w:
            return None

        stride_items = sorted(strides.items(), key=lambda kv: kv[0])
        max_sy = max(1, max(abs(dy) for _, (dy, _) in stride_items))
        max_sx = max(1, max(abs(dx) for _, (_, dx) in stride_items))
        ty0, tx0, ty1, tx1 = target_bbox

        def _h(y: int, x: int) -> float:
            y1 = y + ego_h - 1
            x1 = x + ego_w - 1
            dy = max(0, max(y - ty1, ty0 - y1))
            dx = max(0, max(x - tx1, tx0 - x1))
            return (float(max(0, dy - 1)) / float(max_sy)) + (float(max(0, dx - 1)) / float(max_sx))

        start_bbox = (sy, sx, sy + ego_h - 1, sx + ego_w - 1)
        already_adj = _bboxes_4adjacent_or_overlap(start_bbox, target_bbox)

        open_heap: List[Tuple[float, int, int, int]] = [(_h(sy, sx), 0, sy, sx)]
        g_best: Dict[Tuple[int, int], int] = {(sy, sx): 0}
        parent: Dict[Tuple[int, int], Tuple[Tuple[int, int], int]] = {}
        expanded = 0

        while open_heap and expanded < max_nodes:
            _, g, cy, cx = heapq.heappop(open_heap)
            if g > g_best.get((cy, cx), 10**9):
                continue
            cur_bbox = (cy, cx, cy + ego_h - 1, cx + ego_w - 1)
            if g > 0:
                if already_adj:
                    if _bboxes_overlap(cur_bbox, target_bbox):
                        path: List[int] = []
                        node = (cy, cx)
                        while node in parent:
                            prev, act = parent[node]
                            path.append(act)
                            node = prev
                        path.reverse()
                        return path
                elif _bboxes_4adjacent_or_overlap(cur_bbox, target_bbox):
                    path = []
                    node = (cy, cx)
                    while node in parent:
                        prev, act = parent[node]
                        path.append(act)
                        node = prev
                    path.reverse()
                    return path

            if g >= max_steps:
                continue
            expanded += 1

            for act, (dy, dx) in stride_items:
                ny = cy + dy
                nx = cx + dx
                if ny < 0 or ny >= out_h or nx < 0 or nx >= out_w:
                    continue
                if blocked_tl[ny, nx]:
                    continue
                # Prevent tunneling across thin walls for any stride >= 2 by checking the full swept segment
                if abs(dy) > 1 or abs(dx) > 1:
                    y_lo, y_hi = (cy, ny) if cy <= ny else (ny, cy)
                    x_lo, x_hi = (cx, nx) if cx <= nx else (nx, cx)
                    if np.any(blocked_tl[y_lo : y_hi + 1, x_lo : x_hi + 1]):
                        continue
                ng = g + 1
                if ng < g_best.get((ny, nx), 10**9):
                    g_best[(ny, nx)] = ng
                    parent[(ny, nx)] = ((cy, cx), act)
                    heapq.heappush(open_heap, (float(ng) + _h(ny, nx), ng, ny, nx))

        return None

    def compile_nav_to_contact_options(
        self,
        frame_nope: np.ndarray,
        cur_hash: str,
        avail: Sequence[int],
        world_model: Any,
        jepa_sidecar: Optional[Any] = None,
        *,
        target_colors: Optional[Iterable[int]] = None,
        priority_slot_id: Optional[int] = None,
        predict_fn: Optional[Callable[[np.ndarray, ActionKey], Optional[np.ndarray]]] = None,
        max_steps: int = 24,
        max_options: int = 8,
    ) -> List[MacroOption]:
        """
        Compiles multi-step 2D grid A* (`max_nodes=512`) navigation macros to reach 4-adjacency
        (and optional contact entry) with candidate target slots, verifying each step through
        `predict_fn` / `world_model.predict_action_outcome` and truncating cleanly on contact
        or unpredicted steps.
        """
        dir_actions = [int(a) for a in avail if int(a) in (1, 2, 3, 4)]
        if not dir_actions or max_steps <= 0 or max_options <= 0:
            return []

        grid = _to_2d_grid(frame_nope)
        h, w = int(grid.shape[0]), int(grid.shape[1])
        comps, bg_color = _fast_extract_4cc(grid, max_components=48)
        if not comps:
            return []

        step_predict = predict_fn
        if step_predict is None and world_model is not None:
            step_predict = getattr(world_model, "predict_action_outcome", None)

        strides, ego_colors = self._extract_strides_and_ego(
            grid, dir_actions, world_model, step_predict=step_predict
        )
        if not strides or not ego_colors:
            return []

        ego_bbox = _find_ego_bbox_from_comps(comps, ego_colors)
        if ego_bbox is None:
            return []
        ey0, ex0, ey1, ex1 = ego_bbox
        ego_h = ey1 - ey0 + 1
        ego_w = ex1 - ex0 + 1

        wall_colors = self._extract_wall_colors(world_model, ego_colors, bg_color)
        target_color_set: Set[int] = {int(c) for c in target_colors} if target_colors else set()

        # Gather candidate target objects: (priority, slot_id, color, bbox)
        cand_targets: List[Tuple[float, Optional[int], int, Tuple[int, int, int, int]]] = []
        seen_bboxes: Set[Tuple[int, int, int, int]] = set()

        if jepa_sidecar is not None and hasattr(jepa_sidecar, "_get_cached_tokenization"):
            tok = jepa_sidecar._get_cached_tokenization(
                grid, state_hash=cur_hash, update_tracker=False, ego_colors=ego_colors
            )
            for sinfo in tok.slots:
                if not sinfo.active or sinfo.color in ego_colors or sinfo.color == bg_color:
                    continue
                is_prio_slot = priority_slot_id is not None and sinfo.slot_id == int(priority_slot_id)
                is_tgt_col = sinfo.color in target_color_set
                if sinfo.color in wall_colors and not is_prio_slot and not is_tgt_col:
                    continue
                if sinfo.bbox in seen_bboxes:
                    continue
                seen_bboxes.add(sinfo.bbox)
                prio = 1.0
                if is_prio_slot:
                    prio += 10.0
                if is_tgt_col:
                    prio += 5.0
                if not sinfo.is_fast:
                    prio += 0.5
                cand_targets.append((prio, int(sinfo.slot_id), int(sinfo.color), sinfo.bbox))

        for area, y0, x0, y1, x1, col, _, _ in comps:
            if col in ego_colors or col == bg_color:
                continue
            bbox = (y0, x0, y1, x1)
            if bbox in seen_bboxes:
                continue
            is_tgt_col = col in target_color_set
            if col in wall_colors and not is_tgt_col:
                continue
            if area > (h * w) // 3 and not is_tgt_col:
                continue
            seen_bboxes.add(bbox)
            prio = (6.0 if is_tgt_col else 1.0) + 0.25 / (1.0 + math.log1p(float(area)))
            cand_targets.append((prio, None, int(col), bbox))

        if not cand_targets:
            return []
        cand_targets.sort(key=lambda item: (-item[0], item[3]))
        cand_targets = cand_targets[: max(max_options, 8)]

        blocked_tl = self._build_blocked_topleft_mask(grid, wall_colors, ego_h, ego_w)
        options: List[MacroOption] = []
        seen_actions: Set[Tuple[ActionKey, ...]] = set()
        single_ego_col: Optional[int] = (
            next(iter(ego_colors)) if len(ego_colors) == 1 else None
        )

        def _fast_ego_bbox(fr: np.ndarray) -> Optional[Tuple[int, int, int, int]]:
            if single_ego_col is not None:
                eys, exs = np.nonzero(fr == single_ego_col)
                if eys.size > 0 and eys.size <= 256:
                    y0_e, y1_e = int(eys.min()), int(eys.max())
                    x0_e, x1_e = int(exs.min()), int(exs.max())
                    if (y1_e - y0_e + 1) <= 28 and (x1_e - x0_e + 1) <= 28:
                        return (y0_e, x0_e, y1_e, x1_e)
            c_comps, _ = _fast_extract_4cc(fr, max_components=32)
            return _find_ego_bbox_from_comps(c_comps, ego_colors)

        def _rollout_verify(
            plan_acts: Sequence[int],
            t_bbox: Tuple[int, int, int, int],
            t_col: int,
        ) -> Tuple[List[ActionKey], List[Optional[str]], np.ndarray, str, Optional[int]]:
            sim_f = grid
            sim_h = cur_hash
            verified: List[ActionKey] = []
            step_hashes: List[Optional[str]] = []
            discovered_wall: Optional[int] = None
            ty0, tx0, ty1, tx1 = t_bbox
            t_patch_init = grid[ty0 : ty1 + 1, tx0 : tx1 + 1]

            for ak in plan_acts:
                if step_predict is None:
                    break
                nxt = step_predict(sim_f, ak)
                if nxt is None:
                    break
                nxt2 = _to_2d_grid(nxt)
                nxt_h = _hash_frame(nxt2, world_model)
                if nxt_h == sim_h:
                    # Infer blocking color directly ahead of ego if not yet in wall_colors
                    cur_ego = _fast_ego_bbox(sim_f)
                    if cur_ego is not None and ak in strides:
                        dy, dx = strides[ak]
                        ny0 = max(0, min(h - 1, cur_ego[0] + dy))
                        ny1 = max(0, min(h - 1, cur_ego[2] + dy))
                        nx0 = max(0, min(w - 1, cur_ego[1] + dx))
                        nx1 = max(0, min(w - 1, cur_ego[3] + dx))
                        front = sim_f[ny0 : ny1 + 1, nx0 : nx1 + 1]
                        for c_val in np.unique(front):
                            ci = int(c_val)
                            if ci != bg_color and ci not in ego_colors and ci != t_col and ci not in wall_colors:
                                discovered_wall = ci
                                break
                    break
                step_hashes.append(sim_h)
                verified.append(int(ak))
                sim_f = nxt2
                sim_h = nxt_h
                # Stop cleanly if target patch mutated on contact (e.g. switch toggled / key picked up)
                if not np.array_equal(sim_f[ty0 : ty1 + 1, tx0 : tx1 + 1], t_patch_init):
                    break
            return verified, step_hashes, sim_f, sim_h, discovered_wall

        for prio, sid, tcol, tbbox in cand_targets:
            if len(options) >= max_options:
                break
            plan = self._run_grid_astar(
                (ey0, ex0),
                (ego_h, ego_w),
                tbbox,
                strides,
                blocked_tl,
                max_steps=max_steps,
                max_nodes=512,
            )
            if not plan:
                continue
            verified, v_hashes, end_f, end_h, new_wall = _rollout_verify(plan, tbbox, tcol)
            # Single fast retry if rollout discovered a previously unknown blocking wall color
            if new_wall is not None and len(verified) < len(plan):
                wall_colors.add(new_wall)
                blocked_tl = self._build_blocked_topleft_mask(grid, wall_colors, ego_h, ego_w)
                retry_plan = self._run_grid_astar(
                    (ey0, ex0),
                    (ego_h, ego_w),
                    tbbox,
                    strides,
                    blocked_tl,
                    max_steps=max_steps,
                    max_nodes=512,
                )
                if retry_plan:
                    r_ver, r_hashes, r_end_f, r_end_h, _ = _rollout_verify(retry_plan, tbbox, tcol)
                    if r_ver:
                        verified, v_hashes, end_f, end_h = r_ver, r_hashes, r_end_f, r_end_h

            if not verified:
                continue

            act_tup = tuple(verified)
            hash_tup = tuple(v_hashes)
            if act_tup not in seen_actions:
                seen_actions.add(act_tup)
                options.append(
                    MacroOption(
                        kind="nav_to_contact",
                        actions=act_tup,
                        target_slot_id=sid,
                        target_color=tcol,
                        predicted_end_frame=end_f,
                        predicted_end_hash=end_h,
                        priority=float(prio) / (1.0 + 0.04 * float(len(act_tup))),
                        step_hashes=hash_tup,
                    )
                )

            # Optional 1-step contact entry onto target if we arrived 4-adjacent and have budget
            if len(verified) < max_steps and step_predict is not None:
                end_ego = _fast_ego_bbox(end_f)
                if end_ego is not None and not _bboxes_overlap(end_ego, tbbox):
                    best_step: Optional[Tuple[int, np.ndarray, str]] = None
                    end_gap = _bbox_chebyshev_gap(end_ego, tbbox)
                    for ak_c, (dy, dx) in sorted(strides.items()):
                        ny0, nx0 = end_ego[0] + dy, end_ego[1] + dx
                        cand_eb = (ny0, nx0, ny0 + ego_h - 1, nx0 + ego_w - 1)
                        if _bbox_chebyshev_gap(cand_eb, tbbox) < end_gap or _bboxes_overlap(cand_eb, tbbox):
                            nxt_c = step_predict(end_f, ak_c)
                            if nxt_c is not None:
                                nxt_c2 = _to_2d_grid(nxt_c)
                                nxt_ch = _hash_frame(nxt_c2, world_model)
                                if nxt_ch != end_h:
                                    best_step = (int(ak_c), nxt_c2, nxt_ch)
                                    break
                    if best_step is not None:
                        ext_tup = act_tup + (best_step[0],)
                        if ext_tup not in seen_actions:
                            seen_actions.add(ext_tup)
                            options.append(
                                MacroOption(
                                    kind="nav_to_contact",
                                    actions=ext_tup,
                                    target_slot_id=sid,
                                    target_color=tcol,
                                    predicted_end_frame=best_step[1],
                                    predicted_end_hash=best_step[2],
                                    priority=(float(prio) + 0.35) / (1.0 + 0.04 * float(len(ext_tup))),
                                    step_hashes=hash_tup + (end_h,),
                                )
                            )

        options.sort(key=lambda o: (-o.priority, len(o.actions)))
        return options[:max_options]

    def compile_latch_transition_options(
        self,
        cur_hash: str,
        world_model: Any,
        *,
        max_options: int = 4,
        max_bfs_depth: int = 24,
    ) -> List[MacroOption]:
        """
        Compiles multi-step paths to alternate discovered latch states using
        `TropicalStateLatchSheaf.shortest_action_sequence` and `out_edges` BFS.
        """
        if world_model is None or max_options <= 0:
            return []

        tropical = _get_tropical_sheaf(world_model)
        options: List[MacroOption] = []
        seen_actions: Set[Tuple[ActionKey, ...]] = set()
        best_by_latch: Dict[str, MacroOption] = {}
        cur_latches: Set[str] = set()
        hash_to_latches: Dict[str, Set[str]] = {}

        if tropical is not None:
            node_to_idx = getattr(tropical, "node_to_idx", None)
            if isinstance(node_to_idx, dict) and node_to_idx:
                src_nodes: List[Tuple[str, str]] = []
                for node in node_to_idx.keys():
                    if isinstance(node, tuple) and len(node) == 2:
                        nh, nl = str(node[0]), str(node[1])
                        hash_to_latches.setdefault(nh, set()).add(nl)
                        if nh == str(cur_hash):
                            src_nodes.append((nh, nl))
                            cur_latches.add(nl)

                if src_nodes and hasattr(tropical, "shortest_action_sequence"):
                    dst_nodes = [
                        (str(n[0]), str(n[1]))
                        for n in node_to_idx.keys()
                        if isinstance(n, tuple) and len(n) == 2 and str(n[1]) not in cur_latches
                    ]
                    for src in src_nodes:
                        for dst in dst_nodes:
                            seq = tropical.shortest_action_sequence(src, dst)
                            if not seq or len(seq) > max_bfs_depth:
                                continue
                            act_tup = tuple(seq)
                            end_h = str(dst[0])
                            end_f = _get_wm_nope_frame(world_model, end_h)
                            cand_opt = MacroOption(
                                kind="latch_transition",
                                actions=act_tup,
                                target_slot_id=None,
                                target_color=None,
                                predicted_end_frame=end_f,
                                predicted_end_hash=end_h,
                                priority=2.5 / (1.0 + 0.08 * float(len(act_tup))),
                            )
                            prev_opt = best_by_latch.get(dst[1])
                            if prev_opt is None or len(act_tup) < len(prev_opt.actions):
                                best_by_latch[dst[1]] = cand_opt

        # Supplement with out_edges BFS to any reachable state whose latch differs from cur_latches
        out_edges = getattr(world_model, "out_edges", None)
        state_latch_map = getattr(world_model, "state_latch_map", None)
        if isinstance(state_latch_map, dict):
            for sh_k, l_v in state_latch_map.items():
                hash_to_latches.setdefault(str(sh_k), set()).add(str(l_v))
                if str(sh_k) == str(cur_hash):
                    cur_latches.add(str(l_v))

        if isinstance(out_edges, dict) and str(cur_hash) in out_edges and hash_to_latches:
            vis: Set[str] = {str(cur_hash)}
            q: deque = deque([(str(cur_hash), [], [])])
            expanded = 0
            while q and expanded < 256:
                u_h, path, path_hashes = q.popleft()
                expanded += 1
                if path:
                    u_latches = hash_to_latches.get(u_h, set())
                    alt_latches = u_latches - cur_latches
                    for al in sorted(alt_latches):
                        act_tup = tuple(path)
                        prev_opt = best_by_latch.get(al)
                        if prev_opt is None or len(act_tup) < len(prev_opt.actions):
                            best_by_latch[al] = MacroOption(
                                kind="latch_transition",
                                actions=act_tup,
                                target_slot_id=None,
                                target_color=None,
                                predicted_end_frame=_get_wm_nope_frame(world_model, u_h),
                                predicted_end_hash=u_h,
                                priority=2.2 / (1.0 + 0.08 * float(len(act_tup))),
                                step_hashes=tuple(path_hashes),
                            )
                if len(path) >= max_bfs_depth:
                    continue
                for ak, v_h in out_edges.get(u_h, {}).items():
                    v_str = str(v_h)
                    if v_str not in vis:
                        vis.add(v_str)
                        q.append((v_str, path + [ak], path_hashes + [u_h]))

        for opt in best_by_latch.values():
            if opt.actions not in seen_actions:
                seen_actions.add(opt.actions)
                options.append(opt)

        options.sort(key=lambda o: (-o.priority, len(o.actions)))
        return options[:max_options]

    def compile_click_orbit_options(
        self,
        frame_nope: np.ndarray,
        cur_hash: str,
        avail: Sequence[int],
        world_model: Any,
        jepa_sidecar: Optional[Any] = None,
        action_pruner: Optional[ActionEquivalencePruner] = None,
        *,
        scored_click_candidates: Optional[
            Sequence[Tuple[float, ActionKey, Optional[Dict[str, Any]]]]
        ] = None,
        priority_bbox: Optional[Tuple[int, int, int, int]] = None,
        predict_fn: Optional[Callable[[np.ndarray, ActionKey], Optional[np.ndarray]]] = None,
        max_options: int = 12,
    ) -> List[MacroOption]:
        """
        Compiles click options deduplicated via `ActionEquivalencePruner`, prioritized by
        `compute_slot_click_influence` + `priority_bbox`, and emits cyclic multi-click toggle
        macros `(ak,)*2` and `(ak,)*3` for `learned_operators` LUTs that cleanly advance state.
        """
        if 6 not in {int(a) for a in avail} or max_options <= 0:
            return []

        grid = _to_2d_grid(frame_nope)
        h, w = int(grid.shape[0]), int(grid.shape[1])
        learned_ops = getattr(world_model, "learned_operators", {}) if world_model is not None else {}
        if not isinstance(learned_ops, dict):
            learned_ops = {}

        step_predict = predict_fn
        if step_predict is None and world_model is not None:
            step_predict = getattr(world_model, "predict_action_outcome", None)

        raw_pool: List[Tuple[float, ActionKey, Optional[Dict[str, Any]]]] = []
        seen_click_keys: Set[ActionKey] = set()

        if scored_click_candidates:
            for sc, ak, info in scored_click_candidates:
                if isinstance(ak, tuple) and len(ak) == 3 and int(ak[0]) == 6 and ak not in seen_click_keys:
                    seen_click_keys.add(ak)
                    raw_pool.append((float(sc), ak, info))

        for op_k in learned_ops.keys():
            if (
                isinstance(op_k, tuple)
                and len(op_k) == 3
                and int(op_k[0]) == 6
                and op_k not in seen_click_keys
            ):
                seen_click_keys.add(op_k)
                op_d = learned_ops[op_k]
                bbox_info = None
                if isinstance(op_d, dict) and isinstance(op_d.get("bbox"), tuple) and len(op_d["bbox"]) == 4:
                    r0, r1, c0, c1 = op_d["bbox"]
                    bbox_info = {"bbox": (int(r0), int(c0), max(int(r0), int(r1) - 1), max(int(c0), int(c1) - 1))}
                raw_pool.append((0.6, op_k, bbox_info))

        if world_model is not None:
            out_edges = getattr(world_model, "out_edges", {})
            if isinstance(out_edges, dict):
                for ak_e in out_edges.get(cur_hash, {}).keys():
                    if (
                        isinstance(ak_e, tuple)
                        and len(ak_e) == 3
                        and int(ak_e[0]) == 6
                        and ak_e not in seen_click_keys
                    ):
                        seen_click_keys.add(ak_e)
                        raw_pool.append((0.5, ak_e, None))

        if not raw_pool:
            comps, _ = _fast_extract_4cc(grid, max_components=16)
            for area, y0, x0, y1, x1, col, cy, cx in comps:
                ak_c: ActionKey = (6, int(round(cx)), int(round(cy)))
                if ak_c not in seen_click_keys:
                    seen_click_keys.add(ak_c)
                    raw_pool.append((0.4, ak_c, {"bbox": (y0, x0, y1, x1), "color": col, "area": area}))

        if not raw_pool:
            return []

        preserve_loci: Set[Tuple[int, int]] = set()
        for op_k in learned_ops.keys():
            if isinstance(op_k, tuple) and len(op_k) == 3 and int(op_k[0]) == 6:
                preserve_loci.add((int(op_k[1]), int(op_k[2])))
        if priority_bbox is not None:
            py0, px0, py1, px1 = priority_bbox
            for _, ak, _ in raw_pool:
                if isinstance(ak, tuple) and len(ak) == 3:
                    cx, cy = int(ak[1]), int(ak[2])
                    if (py0 - 1) <= cy <= (py1 + 1) and (px0 - 1) <= cx <= (px1 + 1):
                        preserve_loci.add((cx, cy))

        if action_pruner is not None:
            pruned_pool = action_pruner.prune_candidates(
                grid, raw_pool, max_per_class=2, preserve_loci=preserve_loci
            )
        else:
            pruned_pool = list(raw_pool)

        infl_map: Optional[np.ndarray] = None
        slot_list: List[SlotInfo] = []
        if jepa_sidecar is not None:
            if hasattr(jepa_sidecar, "compute_slot_click_influence"):
                infl_map = jepa_sidecar.compute_slot_click_influence(
                    grid, state_hash=cur_hash, copy=False
                )
            if hasattr(jepa_sidecar, "_get_cached_tokenization"):
                tok = jepa_sidecar._get_cached_tokenization(
                    grid, state_hash=cur_hash, update_tracker=False
                )
                slot_list = list(tok.slots)

        def _locate_slot(cx: int, cy: int) -> Tuple[Optional[int], Optional[int]]:
            for s in slot_list:
                y0, x0, y1, x1 = s.bbox
                if y0 <= cy <= y1 and x0 <= cx <= x1:
                    return int(s.slot_id), int(s.color)
            if 0 <= cy < h and 0 <= cx < w:
                return None, int(grid[cy, cx])
            return None, None

        options: List[MacroOption] = []
        seen_actions: Set[Tuple[ActionKey, ...]] = set()

        for base_sc, ak, _ in pruned_pool:
            if not (isinstance(ak, tuple) and len(ak) == 3 and int(ak[0]) == 6):
                continue
            cx, cy = int(ak[1]), int(ak[2])
            sid, tcol = _locate_slot(cx, cy)

            infl_bonus = 0.0
            if infl_map is not None and 0 <= cy < infl_map.shape[0] and 0 <= cx < infl_map.shape[1]:
                infl_bonus = float(infl_map[cy, cx])

            bbox_bonus = 0.0
            if priority_bbox is not None:
                py0, px0, py1, px1 = priority_bbox
                if (py0 - 1) <= cy <= (py1 + 1) and (px0 - 1) <= cx <= (px1 + 1):
                    bbox_bonus = 2.0

            prio = float(base_sc) + 1.5 * infl_bonus + bbox_bonus
            f1 = step_predict(grid, ak) if step_predict is not None else None
            f1_2d = _to_2d_grid(f1) if f1 is not None else None
            h1 = _hash_frame(f1_2d, world_model) if f1_2d is not None else None

            if (ak,) not in seen_actions:
                seen_actions.add((ak,))
                options.append(
                    MacroOption(
                        kind="click_causal_slot",
                        actions=(ak,),
                        target_slot_id=sid,
                        target_color=tcol,
                        predicted_end_frame=f1_2d,
                        predicted_end_hash=h1,
                        priority=prio,
                        step_hashes=(cur_hash,),
                    )
                )

            # Cyclic multi-click toggle macros (ak,)*2 and (ak,)*3 for learned LUT operators
            op_meta = learned_ops.get(ak)
            has_cyclic_lut = bool(
                isinstance(op_meta, dict)
                and (
                    bool(op_meta.get("lut"))
                    or op_meta.get("type") in ("lattice_local", "color_permutation", "remote_actuator")
                )
            )
            if has_cyclic_lut and f1_2d is not None and h1 is not None and h1 != cur_hash and step_predict is not None:
                f2 = step_predict(f1_2d, ak)
                if f2 is not None:
                    f2_2d = _to_2d_grid(f2)
                    h2 = _hash_frame(f2_2d, world_model)
                    if h2 not in (cur_hash, h1):
                        act2 = (ak, ak)
                        if act2 not in seen_actions:
                            seen_actions.add(act2)
                            options.append(
                                MacroOption(
                                    kind="toggle_orbit_rep",
                                    actions=act2,
                                    target_slot_id=sid,
                                    target_color=tcol,
                                    predicted_end_frame=f2_2d,
                                    predicted_end_hash=h2,
                                    priority=prio * 0.96 + 0.15,
                                    step_hashes=(cur_hash, h1),
                                )
                            )
                        f3 = step_predict(f2_2d, ak)
                        if f3 is not None:
                            f3_2d = _to_2d_grid(f3)
                            h3 = _hash_frame(f3_2d, world_model)
                            if h3 not in (cur_hash, h1, h2):
                                act3 = (ak, ak, ak)
                                if act3 not in seen_actions:
                                    seen_actions.add(act3)
                                    options.append(
                                        MacroOption(
                                            kind="toggle_orbit_rep",
                                            actions=act3,
                                            target_slot_id=sid,
                                            target_color=tcol,
                                            predicted_end_frame=f3_2d,
                                            predicted_end_hash=h3,
                                            priority=prio * 0.92 + 0.10,
                                            step_hashes=(cur_hash, h1, h2),
                                        )
                                    )

        options.sort(key=lambda o: (-o.priority, len(o.actions)))
        return options[:max_options]


# ============================================================================
# 4. OptionLevelBeamPlanner
# ============================================================================


class OptionLevelBeamPlanner:
    """
    Option-level forward beam planner combining compiled `MacroOption`s with primitive
    fallback actions under `CrossResetPrefixTabu`, fused `H_active` (`subgoal_heuristic`
    when active else `StallGuidedBeamPlanner.evaluate_fused_heuristic`), and
    `SphericalForkJEPASidecar` rollout lookahead on unmodeled branches.
    """

    def __init__(
        self,
        distiller: CrossLevelRelationalGoalDistiller,
        tabu: CrossResetPrefixTabu,
        *,
        max_macro_depth: int = 5,
        beam_width: int = 10,
        max_primitive_len: int = 64,
        max_expansions: int = 48,
        time_budget_ms: float = 500.0,
    ) -> None:
        self.distiller = distiller
        self.tabu = tabu
        self.max_macro_depth = max(1, int(max_macro_depth))
        self.beam_width = max(1, int(beam_width))
        self.max_primitive_len = max(1, int(max_primitive_len))
        self.max_expansions = max(1, int(max_expansions))
        self.time_budget_ms = float(time_budget_ms)
        self.compiler = MacroOptionCompiler()
        self._base_planner = StallGuidedBeamPlanner(
            distiller, tabu, max_depth=self.max_macro_depth, beam_width=self.beam_width
        )
        self.last_diagnostics: Dict[str, Any] = {}

    def plan_macro_sequence(
        self,
        start_frame_nope: np.ndarray,
        start_hash: str,
        avail: Sequence[int],
        world_model: Any,
        predict_fn: Callable[[np.ndarray, ActionKey], Optional[np.ndarray]],
        *,
        vlm_goal_heuristic: Optional[Callable[[np.ndarray], float]] = None,
        vlm_init_scale: Optional[float] = None,
        subgoal_heuristic: Optional[Callable[[np.ndarray], float]] = None,
        jepa_sidecar: Optional[Any] = None,
        action_pruner: Optional[ActionEquivalencePruner] = None,
        init_hash: Optional[str] = None,
        min_improvement: float = 0.04,
        target_colors: Optional[Iterable[int]] = None,
        priority_slot_id: Optional[int] = None,
        priority_bbox: Optional[Tuple[int, int, int, int]] = None,
        scored_click_candidates: Optional[
            Sequence[Tuple[float, ActionKey, Optional[Dict[str, Any]]]]
        ] = None,
        allow_jepa_only_fallback: bool = True,
        max_expansions: Optional[int] = None,
        falsified_mirage_states: Optional[Set[str]] = None,
        latch_id: Union[str, int] = "latch_default",
    ) -> Optional[Tuple[List[ActionKey], Dict[str, Any]]]:
        """
        Runs an option-level beam search bounded by a deterministic node expansion cap
        (`max_expansions`, default `48`, with a `500 ms` emergency wall-clock watchdog) and
        returns `(primitive_action_sequence, diagnostics)` if a sequence improving `H_active`
        by at least `min_improvement` (or a JEPA-ranked unmodeled branch when allowed) is found;
        otherwise returns `None`.
        """
        t_start = time.perf_counter()
        eff_max_expansions = max(
            1, int(self.max_expansions if max_expansions is None else max_expansions)
        )
        # Keep a 500ms emergency watchdog ceiling; normal cutoff is strictly deterministic via max_expansions
        watchdog_deadline = t_start + max(0.500, float(self.time_budget_ms) / 1000.0)
        start_grid = _to_2d_grid(start_frame_nope)

        mirage_banned: Set[str] = set()
        if falsified_mirage_states:
            mirage_banned.update(str(s) for s in falsified_mirage_states)
        dist_mirages = getattr(self.distiller, "falsified_mirage_states", None)
        if dist_mirages:
            mirage_banned.update(str(s) for s in dist_mirages)

        eff_vlm_scale = vlm_init_scale
        if eff_vlm_scale is None and vlm_goal_heuristic is not None and subgoal_heuristic is None:
            try:
                v0 = float(vlm_goal_heuristic(start_grid))
                if math.isfinite(v0) and v0 > 1e-6:
                    eff_vlm_scale = v0
            except (ValueError, TypeError, RuntimeError):
                eff_vlm_scale = None

        def _eval_active_h(frame: np.ndarray, sh: str) -> Optional[float]:
            if subgoal_heuristic is not None:
                try:
                    val = float(subgoal_heuristic(frame))
                    if math.isfinite(val) and val >= 0.0:
                        return val
                except (ValueError, TypeError, RuntimeError):
                    return None
                return None
            try:
                return self._base_planner.evaluate_fused_heuristic(
                    frame,
                    state_hash=sh,
                    vlm_goal_heuristic=vlm_goal_heuristic,
                    vlm_init_scale=eff_vlm_scale,
                    latch_id=latch_id,
                    observe=False,
                )
            except TypeError:
                return self._base_planner.evaluate_fused_heuristic(
                    frame,
                    state_hash=sh,
                    vlm_goal_heuristic=vlm_goal_heuristic,
                    vlm_init_scale=eff_vlm_scale,
                    observe=False,
                )

        base_h = _eval_active_h(start_grid, start_hash)
        if base_h is None or not avail:
            return None

        eff_target_colors: Optional[Set[int]] = (
            {int(c) for c in target_colors} if target_colors is not None else None
        )
        if eff_target_colors is None and hasattr(self.distiller, "get_target_colors"):
            try:
                tc = self.distiller.get_target_colors(start_grid)
                if tc:
                    eff_target_colors = {int(c) for c in tc}
            except (ValueError, TypeError, RuntimeError):
                eff_target_colors = None

        diag: Dict[str, Any] = {
            "macro_depth_used": 0,
            "macro_options_expanded": 0,
            "max_expansions": int(eff_max_expansions),
            "macro_kinds_used": [],
            "base_h": float(base_h),
            "best_h": float(base_h),
            "improvement": 0.0,
            "primitive_len": 0,
            "jepa_rollout_fallbacks_used": 0,
            "used_jepa_fallback": False,
            "subgoal_active": bool(subgoal_heuristic is not None),
            "elapsed_ms": 0.0,
        }

        game_over_map = getattr(world_model, "game_over_actions", {}) if world_model is not None else {}
        self_loops_map = getattr(world_model, "self_loops", {}) if world_model is not None else {}
        out_edges = getattr(world_model, "out_edges", {}) if world_model is not None else {}
        visit_counts = getattr(world_model, "state_visit_counts", None) if world_model is not None else None
        state_frames = getattr(world_model, "state_frames", None) if world_model is not None else None
        avail_ints = [int(a) for a in avail]
        simple_avail = [a for a in avail_ints if a in (1, 2, 3, 4, 5)]

        def _safe_predict(f_in: np.ndarray, ak_in: ActionKey) -> Optional[np.ndarray]:
            sh_in = _hash_frame(f_in, world_model)
            if (
                (isinstance(game_over_map, dict) and ak_in in game_over_map.get(sh_in, ()))
                or (isinstance(self_loops_map, dict) and ak_in in self_loops_map.get(sh_in, ()))
            ):
                return None
            return predict_fn(f_in, ak_in)

        # Beam entry: (eff_score, prim_len, frame, hash, action_seq, macro_kinds, step_hashes)
        beam: List[
            Tuple[float, int, np.ndarray, str, List[ActionKey], List[str], List[Optional[str]]]
        ] = [(float(base_h), 0, start_grid, start_hash, [], [], [])]
        visited: Set[str] = {start_hash}

        best_h: float = float(base_h)
        best_seq: Optional[List[ActionKey]] = None
        best_kinds: List[str] = []
        best_depth: int = 0
        best_end_hash: Optional[str] = None
        best_step_hashes: List[Optional[str]] = []

        # Track best unvisited endpoint alongside global best so visited states never shadow
        # genuine unvisited multi-step VLM-guided macros on Arms C/D.
        best_uv_h: float = float(base_h)
        best_uv_seq: Optional[List[ActionKey]] = None
        best_uv_kinds: List[str] = []
        best_uv_depth: int = 0
        best_uv_end_hash: Optional[str] = None
        best_uv_step_hashes: List[Optional[str]] = []

        best_jepa_score: float = -1e9
        best_jepa_seq: Optional[List[ActionKey]] = None
        best_jepa_kinds: List[str] = []

        target_slot_ids_jepa = [int(priority_slot_id)] if priority_slot_id is not None else None
        trop_sheaf = _get_tropical_sheaf(world_model)
        trop_node_map = getattr(trop_sheaf, "node_to_idx", None) if trop_sheaf is not None else None
        has_latch_graph = bool(
            (isinstance(trop_node_map, dict) and len(trop_node_map) > 1)
            or bool(getattr(world_model, "state_latch_map", None))
        )

        def _is_explored_endpoint(eh: Optional[str], kinds_list: Sequence[str]) -> bool:
            if eh is None or "latch_transition" in kinds_list:
                return False
            return bool(
                (isinstance(visit_counts, dict) and int(visit_counts.get(eh, 0)) >= 1)
                or (isinstance(state_frames, dict) and eh in state_frames)
            )

        for macro_depth in range(1, self.max_macro_depth + 1):
            if diag["macro_options_expanded"] >= eff_max_expansions:
                break
            if macro_depth >= 2 and time.perf_counter() >= watchdog_deadline:
                break
            next_beam: List[
                Tuple[float, int, np.ndarray, str, List[ActionKey], List[str], List[Optional[str]]]
            ] = []

            for _, cur_plen, cur_f, cur_sh, seq, kinds, seq_hashes in beam:
                if diag["macro_options_expanded"] >= eff_max_expansions:
                    break
                if macro_depth >= 2 and time.perf_counter() >= watchdog_deadline:
                    break
                rem_len = self.max_primitive_len - cur_plen
                if rem_len <= 0:
                    continue

                compiled_opts: List[MacroOption] = []
                # 1. Navigation-to-contact macros
                nav_opts = self.compiler.compile_nav_to_contact_options(
                    cur_f,
                    cur_sh,
                    avail_ints,
                    world_model,
                    jepa_sidecar=jepa_sidecar,
                    target_colors=eff_target_colors,
                    priority_slot_id=priority_slot_id,
                    predict_fn=_safe_predict,
                    max_steps=min(24, rem_len),
                    max_options=6,
                )
                compiled_opts.extend(nav_opts)

                # 2. Tropical latch transition macros (skip redundant BFS at depth > 1 or empty latch graph)
                if has_latch_graph and macro_depth == 1:
                    latch_opts = self.compiler.compile_latch_transition_options(
                        cur_sh, world_model, max_options=3, max_bfs_depth=min(24, rem_len)
                    )
                    compiled_opts.extend(latch_opts)

                # 3. Click-orbit & cyclic-LUT toggle macros
                if 6 in avail_ints:
                    click_opts = self.compiler.compile_click_orbit_options(
                        cur_f,
                        cur_sh,
                        avail_ints,
                        world_model,
                        jepa_sidecar=jepa_sidecar,
                        action_pruner=action_pruner,
                        scored_click_candidates=(
                            scored_click_candidates if macro_depth == 1 else None
                        ),
                        priority_bbox=priority_bbox,
                        predict_fn=_safe_predict,
                        max_options=8,
                    )
                    compiled_opts.extend(click_opts)

                # 4. Primitive fallback actions (discrete 1..5 + observed out_edges)
                go_here = game_over_map.get(cur_sh, ()) if isinstance(game_over_map, dict) else ()
                sl_here = self_loops_map.get(cur_sh, ()) if isinstance(self_loops_map, dict) else ()
                for a in simple_avail:
                    if a not in go_here and a not in sl_here:
                        compiled_opts.append(
                            MacroOption(kind="primitive", actions=(a,), priority=0.1)
                        )
                if isinstance(out_edges, dict):
                    for ak_obs in out_edges.get(cur_sh, {}).keys():
                        if ak_obs not in go_here and ak_obs not in sl_here:
                            compiled_opts.append(
                                MacroOption(kind="primitive", actions=(ak_obs,), priority=0.15)
                            )

                # Deduplicate options by action tuple while keeping highest priority
                dedup_opts: Dict[Tuple[ActionKey, ...], MacroOption] = {}
                for opt in compiled_opts:
                    if not opt.actions or len(opt.actions) > rem_len:
                        continue
                    prev_o = dedup_opts.get(opt.actions)
                    if prev_o is None or opt.priority > prev_o.priority:
                        dedup_opts[opt.actions] = opt

                cand_list = sorted(
                    dedup_opts.values(), key=lambda o: (-o.priority, len(o.actions))
                )
                legal_first = list({o.actions[0] for o in cand_list})

                for opt in cand_list:
                    # Deterministic node budget across CPU/GPU; 500ms watchdog only for emergency depth >= 2 safety
                    if diag["macro_options_expanded"] >= eff_max_expansions:
                        break
                    if macro_depth >= 2 and time.perf_counter() >= watchdog_deadline:
                        break
                    first_ak = opt.actions[0]
                    if first_ak in go_here or first_ak in sl_here:
                        continue
                    tabu_p = self.tabu.get_tabu_penalty(
                        cur_sh, first_ak, init_hash=init_hash, legal_actions_at_state=legal_first
                    )
                    if tabu_p >= 2.0:
                        continue

                    end_f: Optional[np.ndarray] = opt.predicted_end_frame
                    end_h: Optional[str] = opt.predicted_end_hash
                    opt_step_hashes: List[Optional[str]] = (
                        list(opt.step_hashes)
                        if opt.step_hashes is not None and len(opt.step_hashes) == len(opt.actions)
                        else []
                    )

                    # Validate latch_transition multi-step hops through _safe_predict + tabu
                    if opt.kind == "latch_transition":
                        hop_f: Optional[np.ndarray] = cur_f
                        hop_h: Optional[str] = cur_sh
                        latch_ok = True
                        val_hashes: List[Optional[str]] = []
                        for hop_i, ak_step in enumerate(opt.actions):
                            if hop_h is not None:
                                if (
                                    (isinstance(game_over_map, dict) and ak_step in game_over_map.get(hop_h, ()))
                                    or (isinstance(self_loops_map, dict) and ak_step in self_loops_map.get(hop_h, ()))
                                    or self.tabu.get_tabu_penalty(hop_h, ak_step, init_hash=init_hash) >= 2.0
                                ):
                                    latch_ok = False
                                    break
                            val_hashes.append(hop_h)
                            nxt_hop_f: Optional[np.ndarray] = None
                            nxt_hop_h: Optional[str] = None
                            if hop_f is not None:
                                pred_h_f = _safe_predict(hop_f, ak_step)
                                if pred_h_f is not None:
                                    nxt_hop_f = _to_2d_grid(pred_h_f)
                                    nxt_hop_h = _hash_frame(nxt_hop_f, world_model)
                            if nxt_hop_h is None and hop_h is not None and isinstance(out_edges, dict):
                                obs_nxt = out_edges.get(hop_h, {}).get(ak_step)
                                if obs_nxt is not None:
                                    nxt_hop_h = str(obs_nxt)
                                    nxt_hop_f = _get_wm_nope_frame(world_model, nxt_hop_h)
                            hop_f = nxt_hop_f
                            hop_h = nxt_hop_h
                        if not latch_ok:
                            continue
                        if not opt_step_hashes:
                            opt_step_hashes = val_hashes
                        if end_f is None and hop_f is not None:
                            end_f = hop_f
                            end_h = hop_h

                    if end_f is None:
                        sim_f = cur_f
                        sim_h = cur_sh
                        ok = True
                        roll_hashes: List[Optional[str]] = []
                        for ak_step in opt.actions:
                            nxt = _safe_predict(sim_f, ak_step)
                            if nxt is None:
                                ok = False
                                break
                            roll_hashes.append(sim_h)
                            sim_f = _to_2d_grid(nxt)
                            sim_h = _hash_frame(sim_f, world_model)
                        if ok:
                            end_f = sim_f
                            end_h = sim_h
                            opt_step_hashes = roll_hashes

                    if end_f is None:
                        # Unmodeled branch: rank via JEPA spherical rollout lookahead when enabled
                        if allow_jepa_only_fallback and jepa_sidecar is not None and macro_depth == 1:
                            if hasattr(jepa_sidecar, "score_target_slot_rollout"):
                                j_score = float(
                                    jepa_sidecar.score_target_slot_rollout(
                                        cur_f,
                                        opt.actions,
                                        target_slot_ids=target_slot_ids_jepa,
                                        state_hash=cur_sh,
                                    )
                                )
                            else:
                                j_score = float(
                                    self._base_planner.score_jepa_rollout_lookahead(
                                        cur_f,
                                        opt.actions[0],
                                        jepa_sidecar,
                                        horizon=min(6, len(opt.actions)),
                                        state_hash=cur_sh,
                                    )
                                )
                            diag["jepa_rollout_fallbacks_used"] += 1
                            already_tried = (
                                isinstance(out_edges, dict)
                                and opt.actions[0] in out_edges.get(cur_sh, {})
                            )
                            if not already_tried and tabu_p < 1.0:
                                j_net = j_score - 0.15 * tabu_p
                                if j_net > best_jepa_score:
                                    best_jepa_score = j_net
                                    best_jepa_seq = seq + list(opt.actions[:1])
                                    best_jepa_kinds = kinds + [opt.kind]
                        continue

                    if end_h is None:
                        end_h = _hash_frame(end_f, world_model)
                    if end_h in visited:
                        continue
                    visited.add(end_h)

                    nh = _eval_active_h(end_f, end_h)
                    if nh is None:
                        continue

                    diag["macro_options_expanded"] += 1
                    new_seq = seq + list(opt.actions)
                    new_kinds = kinds + [opt.kind]
                    if len(opt_step_hashes) != len(opt.actions):
                        opt_step_hashes = [cur_sh] + [None] * (len(opt.actions) - 1)
                    new_step_hashes = seq_hashes + opt_step_hashes
                    eff_h = float(nh) + 0.05 * tabu_p + 0.0005 * float(len(new_seq))
                    is_mirage_terminal = bool(mirage_banned and str(end_h) in mirage_banned)

                    if not is_mirage_terminal and (
                        nh < best_h - 1e-4
                        or (
                            abs(nh - best_h) <= 1e-4
                            and best_seq is not None
                            and len(new_seq) < len(best_seq)
                        )
                    ):
                        best_h = float(nh)
                        best_seq = new_seq
                        best_kinds = new_kinds
                        best_depth = macro_depth
                        best_end_hash = end_h
                        best_step_hashes = new_step_hashes

                    if (
                        not is_mirage_terminal
                        and not _is_explored_endpoint(end_h, new_kinds)
                        and (
                            nh < best_uv_h - 1e-4
                            or (
                                abs(nh - best_uv_h) <= 1e-4
                                and best_uv_seq is not None
                                and len(new_seq) < len(best_uv_seq)
                            )
                        )
                    ):
                        best_uv_h = float(nh)
                        best_uv_seq = new_seq
                        best_uv_kinds = new_kinds
                        best_uv_depth = macro_depth
                        best_uv_end_hash = end_h
                        best_uv_step_hashes = new_step_hashes

                    next_beam.append(
                        (eff_h, len(new_seq), end_f, end_h, new_seq, new_kinds, new_step_hashes)
                    )

            if not next_beam:
                break
            next_beam.sort(key=lambda item: (item[0], item[1]))
            beam = next_beam[: self.beam_width]
            if best_h <= 1e-4:
                break

        diag["elapsed_ms"] = round((time.perf_counter() - t_start) * 1000.0, 4)

        if best_seq is not None and (base_h - best_h) >= float(min_improvement):
            # Yield cleanly to frontier BFS if the true global terminal-goal minimum
            # lies in already-explored territory; when a VLM goal heuristic is active,
            # allow falling back to the best genuinely unvisited improving macro instead of shadowing it.
            is_visited_best = (
                subgoal_heuristic is None and _is_explored_endpoint(best_end_hash, best_kinds)
            )
            if is_visited_best:
                if (
                    vlm_goal_heuristic is not None
                    and best_uv_seq is not None
                    and (base_h - best_uv_h) >= float(min_improvement)
                ):
                    diag["macro_depth_used"] = int(best_uv_depth)
                    diag["macro_kinds_used"] = list(best_uv_kinds)
                    diag["best_h"] = float(best_uv_h)
                    diag["best_end_hash"] = best_uv_end_hash
                    diag["step_expected_hashes"] = list(best_uv_step_hashes)
                    diag["improvement"] = float(base_h - best_uv_h)
                    diag["primitive_len"] = int(len(best_uv_seq))
                    self.last_diagnostics = diag
                    return best_uv_seq, diag
                diag["rejected_visited_best_end_hash"] = best_end_hash
                self.last_diagnostics = diag
                return None
            diag["macro_depth_used"] = int(best_depth)
            diag["macro_kinds_used"] = list(best_kinds)
            diag["best_h"] = float(best_h)
            diag["best_end_hash"] = best_end_hash
            diag["step_expected_hashes"] = list(best_step_hashes)
            diag["improvement"] = float(base_h - best_h)
            diag["primitive_len"] = int(len(best_seq))
            self.last_diagnostics = diag
            return best_seq, diag

        # If symbolic forward prediction was unavailable everywhere at start_hash,
        # return the highest-ranked unmodeled JEPA rollout candidate (if allowed and positive leverage).
        if (
            allow_jepa_only_fallback
            and diag["macro_options_expanded"] == 0
            and best_jepa_seq is not None
            and best_jepa_score > 0.01
        ):
            diag["macro_depth_used"] = 1
            diag["macro_kinds_used"] = list(best_jepa_kinds)
            diag["step_expected_hashes"] = [start_hash]
            diag["primitive_len"] = int(len(best_jepa_seq))
            diag["used_jepa_fallback"] = True
            diag["jepa_fallback_score"] = round(float(best_jepa_score), 6)
            self.last_diagnostics = diag
            return best_jepa_seq, diag

        self.last_diagnostics = diag
        return None


__all__ = [
    "ActionKey",
    "MacroOption",
    "CausalSubgoal",
    "CausalSubgoalStack",
    "MacroOptionCompiler",
    "OptionLevelBeamPlanner",
]
