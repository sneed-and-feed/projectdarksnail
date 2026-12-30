"""
darksnail.synthetic_pomdp_curriculum: Domain-General Zero-Leakage Synthetic 64x64 Grid-POMDP Curriculum.

Generates procedural 64x64 16-color discrete grid-POMDP episodes across 5 domain-general mechanic
families for Verifier-Gated Stiefel-LoRA fine-tuning (Loop B / `VerifierGatedAutoTuner`) with
ZERO reference to ARC-AGI-3 evaluation games, eval/test splits, or game IDs:

  1. `fluent_conservation` — Rigid sprite/block translation conserving exact color pixel counts.
  2. `fluent_delta`        — Action-conditioned pixel creation (`delta_pos`) or consumption (`delta_neg`).
  3. `latch_guard`         — Non-local switch -> spatially disjoint door/gate toggle with armed/unarmed contrast.
  4. `cavity_subgoal`      — Movable block docking into a hollow receptor cavity (`@subgoal`).
  5. `spatial_focus_hud`   — Localized active interaction zone alongside an exogenous HUD countdown bar + clutter.

Every generated episode uses `render_annotated_blueprint` and `build_measured_guessed_briefing` from
`darksnail.arc3_system2`, matching the exact `Arc3System2Bridge` multimodal prompt contract, and
strictly pre-verifies 100% of positive DSL completions (`ok=True, acc=1.0`) and 100% of hard-negative
DSL completions (`ok=False`) via `parse_dsl_hypotheses` + `verify_hypothesis_retrodiction(..., strict_retrodiction=True)`.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import hashlib
import math
import re
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Set, Tuple, Union

import numpy as np
from PIL import Image
import torch

from .arc3_system2 import (
    ARC3_PALETTE_RGB,
    DSLRule,
    GOAL_DSL_KINDS,
    GOAL_DSL_SYSTEM_PROMPT,
    ObservedTransition,
    abstract_goal_rule_to_roles,
    build_measured_guessed_briefing,
    eval_goal_predicate_distance,
    extract_grid_components,
    parse_dsl_hypotheses,
    render_annotated_blueprint,
    resolve_goal_rule_colors,
    verify_goal_predicate,
    verify_hypothesis_retrodiction,
)
from .goal_distiller_v5 import (
    CrossLevelRelationalGoalDistiller,
    enrich_prior_win_summary_v07,
    extract_color_roles,
    extract_relational_grid_summary,
    format_topological_hud,
)
from .auto_finetune import (
    CandidateCompletion,
    DEFAULT_FORBIDDEN_SPLIT_TOKENS,
)


# ============================================================================
# Constants & Validation Helpers
# ============================================================================

GRID_HEIGHT: int = 64
GRID_WIDTH: int = 64
NUM_COLORS: int = 16

MECHANIC_FAMILIES: Tuple[str, ...] = (
    "fluent_conservation",
    "fluent_delta",
    "latch_guard",
    "cavity_subgoal",
    "spatial_focus_hud",
)

GOAL_MECHANIC_FAMILIES: Tuple[str, ...] = GOAL_DSL_KINDS

VAL_SEED_OFFSET: int = 1_000_003

DSL_SYSTEM_PROMPT: str = (
    "64x64 16-color grid POMDP symbolic verifier. "
    "Emit verifiable rules using ONLY these schemas:\n"
    "- @fluent(color=C, op=conserved|delta_pos|delta_neg, action=A)\n"
    "- @latch_guard(action=A, require_color=C1, op=gt|eq, value=0, target_color=C2, effect=delta_pos|delta_neg|change|noop)\n"
    "- @subgoal(x=X, y=Y, color=C, weight=1.0)\n"
    "- @spatial_focus(y0=Y0, x0=X0, y1=Y1, x1=X1, weight=2.0)\n"
    "Use integer IDs like color=4, action=1 (no c/A prefix); use A6(x,y) for click actions in @latch_guard. "
    "Output ONLY 1-2 verified `@...` rules separated by spaces. No prose."
)

_ALLOWED_SPLITS: Tuple[str, str] = ("train", "val")
_FORBIDDEN_TOKENS_SET = frozenset(t.lower() for t in DEFAULT_FORBIDDEN_SPLIT_TOKENS)


def _validate_split_and_source_tag(split: str) -> str:
    norm = str(split).strip().lower()
    if norm not in _ALLOWED_SPLITS:
        raise ValueError(f"Unsupported split '{split}'. Expected one of {_ALLOWED_SPLITS}.")
    source_tag = f"synthetic_pomdp_{norm}"
    tokens = set(re.split(r"[^a-z0-9]+", source_tag)) | {norm}
    if tokens & _FORBIDDEN_TOKENS_SET:
        raise ValueError(f"Leakage guard violation: forbidden token in '{source_tag}'.")
    return source_tag


def _hash_grid(grid: np.ndarray) -> str:
    arr = np.ascontiguousarray(grid, dtype=np.int32)
    return hashlib.blake2b(arr.tobytes(), digest_size=8).hexdigest()


def _make_observed_transition(
    prev_frame: np.ndarray,
    next_frame: np.ndarray,
    action_key: Any,
    *,
    context_tag: str = "",
    outcome_tag: str = "",
    reset_occurred: bool = False,
    level_advanced: bool = False,
) -> ObservedTransition:
    pf = np.clip(np.asarray(prev_frame, dtype=np.int32), 0, NUM_COLORS - 1).copy()
    nf = np.clip(np.asarray(next_frame, dtype=np.int32), 0, NUM_COLORS - 1).copy()
    diff = pf != nf
    delta_pixels = int(np.sum(diff))

    prev_counts = np.bincount(pf.ravel(), minlength=NUM_COLORS)
    next_counts = np.bincount(nf.ravel(), minlength=NUM_COLORS)
    color_deltas = {c: int(next_counts[c] - prev_counts[c]) for c in range(NUM_COLORS)}

    if delta_pixels > 0:
        ys, xs = np.nonzero(diff)
        changed_bbox: Optional[Tuple[int, int, int, int]] = (
            int(ys.min()),
            int(xs.min()),
            int(ys.max()),
            int(xs.max()),
        )
    else:
        changed_bbox = None

    return ObservedTransition(
        prev_hash=_hash_grid(pf),
        action_key=action_key,
        next_hash=_hash_grid(nf),
        prev_frame=pf,
        next_frame=nf,
        delta_pixels=delta_pixels,
        color_deltas=color_deltas,
        changed_bbox=changed_bbox,
        context_tag=str(context_tag),
        outcome_tag=str(outcome_tag),
        reset_occurred=bool(reset_occurred),
        level_advanced=bool(level_advanced),
    )


def _compute_invariants_summary(
    frames: Sequence[np.ndarray],
    transitions: Sequence[ObservedTransition],
) -> Dict[str, Any]:
    """Computes conserved and changed non-background colors across non-reset transitions."""
    bg_color = int(np.argmax(np.bincount(frames[-1].ravel(), minlength=NUM_COLORS)))
    present_colors = set()
    for fr in frames:
        for c in np.unique(fr):
            ci = int(c)
            if ci != bg_color:
                present_colors.add(ci)

    conserved: List[int] = []
    changed: Dict[int, int] = {}
    non_reset = [tr for tr in transitions if not tr.reset_occurred]
    for c in sorted(present_colors):
        deltas = [int((tr.color_deltas or {}).get(c, 0)) for tr in non_reset]
        if deltas and all(d == 0 for d in deltas):
            conserved.append(c)
        elif any(d != 0 for d in deltas):
            changed[c] = int(sum(deltas))

    return {
        "conserved_colors": conserved,
        "changed_colors": changed,
    }


def _build_episode_briefing(
    *,
    current_frame: np.ndarray,
    frames: Sequence[np.ndarray],
    transitions: Sequence[ObservedTransition],
    candidate_actions: Sequence[Tuple[float, Any]],
    clock_ratio: float = 0.25,
    ontology_error: float = 0.35,
    max_tokens: int = 380,
) -> str:
    components = extract_grid_components(current_frame, max_components=8)
    state_summary = {
        "level": 1,
        "step": len(transitions),
        "state_hash": transitions[-1].next_hash if transitions else _hash_grid(current_frame),
        "components": components,
        "phi_topo": 0.50,
        "e_target": 0.40,
        "ontology_error": float(ontology_error),
        "steps_since_progress": 0,
        "clock_ratio": float(clock_ratio),
    }
    invariants = _compute_invariants_summary(frames, transitions)
    return build_measured_guessed_briefing(
        state_summary=state_summary,
        recent_transitions=transitions,
        invariants=invariants,
        candidate_actions=candidate_actions,
        max_tokens=max_tokens,
    )


def _verify_completion_strict(
    completion_text: str,
    transitions: Sequence[ObservedTransition],
    *,
    strict_retrodiction: bool = True,
) -> Tuple[bool, List[DSLRule], List[DSLRule], List[float]]:
    """Parses and retrodiction-checks all rules in a completion string."""
    parsed = parse_dsl_hypotheses(completion_text)
    if not parsed:
        return False, [], [], []
    verified: List[DSLRule] = []
    rejected: List[DSLRule] = []
    accs: List[float] = []
    for rule in parsed:
        ok, acc, _ = verify_hypothesis_retrodiction(
            rule,
            transitions,
            strict_retrodiction=strict_retrodiction,
        )
        accs.append(float(acc))
        if ok and abs(float(acc) - 1.0) < 1e-9:
            verified.append(rule)
        else:
            rejected.append(rule)
    clean_pass = (len(verified) == len(parsed)) and (len(rejected) == 0)
    return clean_pass, verified, rejected, accs


def _draw_rect(
    grid: np.ndarray,
    y0: int,
    x0: int,
    h: int,
    w: int,
    color: int,
) -> None:
    grid[y0 : y0 + h, x0 : x0 + w] = int(color)


def _format_action_for_dsl(action_key: Any) -> str:
    if isinstance(action_key, tuple) and len(action_key) == 3:
        return f"A{action_key[0]}({action_key[1]},{action_key[2]})"
    return str(action_key)


# ============================================================================
# Core Data Structure
# ============================================================================


@dataclass
class SyntheticCurriculumEpisode:
    """Self-contained procedural 64x64 16-color grid-POMDP training/validation episode."""

    episode_id: str
    mechanic_family: str
    split: str
    source_tag: str
    frames: List[np.ndarray]
    transitions: List[ObservedTransition]
    blueprint_image: Optional[Image.Image]
    briefing_text: str
    positive_dsl_completions: List[str] = field(default_factory=list)
    hard_negative_dsl_completions: List[str] = field(default_factory=list)
    positive_vision_margin: float = 0.45
    negative_vision_margin: float = 0.01


# ============================================================================
# Procedural 5-Family Synthetic Grid-POMDP Generator
# ============================================================================


class SyntheticGridPOMDPCurriculum:
    """
    Domain-general procedural 64x64 16-color grid-POMDP generator covering 5 orthogonal
    symbolic reasoning families:
      1. `fluent_conservation`
      2. `fluent_delta`
      3. `latch_guard`
      4. `cavity_subgoal`
      5. `spatial_focus_hud`

    Deterministic for any given `seed`; contains zero ARC-AGI-3 evaluation references.
    """

    def __init__(
        self,
        *,
        seed: int = 20260404,
        split: str = "train",
        render_blueprints: bool = True,
        blueprint_size: int = 256,
    ):
        self.seed = int(seed)
        self.split = str(split).strip().lower()
        self.source_tag = _validate_split_and_source_tag(self.split)
        self.render_blueprints = bool(render_blueprints)
        self.blueprint_size = max(64, int(blueprint_size))

    def _episode_rng(self, episode_idx: int) -> np.random.Generator:
        split_salt = 0 if self.split == "train" else VAL_SEED_OFFSET
        ss = np.random.SeedSequence([self.seed, split_salt, int(episode_idx)])
        return np.random.default_rng(ss)

    def _finalize_episode(
        self,
        *,
        episode_idx: int,
        mechanic_family: str,
        frames: List[np.ndarray],
        transitions: List[ObservedTransition],
        candidate_actions: Sequence[Tuple[float, Any]],
        positive_dsl_completions: List[str],
        hard_negative_dsl_completions: List[str],
        rng: np.random.Generator,
        render_blueprint: Optional[bool] = None,
        blueprint_frame_idx: int = -1,
        cursor_pos: Optional[Tuple[int, int]] = None,
        clock_ratio: float = 0.25,
        ontology_error: float = 0.35,
    ) -> SyntheticCurriculumEpisode:
        # Strictly verify 100% of positive completions and 100% failure of hard negatives
        for pos_txt in positive_dsl_completions:
            ok, verified, rejected, _ = _verify_completion_strict(
                pos_txt, transitions, strict_retrodiction=True
            )
            if not ok or not verified or rejected:
                raise RuntimeError(
                    f"[{mechanic_family} #{episode_idx}] Positive DSL completion failed strict "
                    f"retrodiction: {pos_txt!r} (verified={len(verified)}, rejected={len(rejected)})"
                )

        for neg_txt in hard_negative_dsl_completions:
            parsed = parse_dsl_hypotheses(neg_txt)
            if not parsed:
                raise RuntimeError(
                    f"[{mechanic_family} #{episode_idx}] Hard-negative completion is not parseable DSL: {neg_txt!r}"
                )
            ok, _, _, _ = _verify_completion_strict(
                neg_txt, transitions, strict_retrodiction=True
            )
            if ok:
                raise RuntimeError(
                    f"[{mechanic_family} #{episode_idx}] Hard-negative DSL completion unexpectedly "
                    f"passed strict retrodiction: {neg_txt!r}"
                )

        rep_frame = frames[blueprint_frame_idx]
        do_render = self.render_blueprints if render_blueprint is None else bool(render_blueprint)
        blueprint = (
            render_annotated_blueprint(
                rep_frame,
                cursor_pos=cursor_pos,
                size=self.blueprint_size,
            )
            if do_render
            else None
        )

        briefing_text = _build_episode_briefing(
            current_frame=rep_frame,
            frames=frames,
            transitions=transitions,
            candidate_actions=candidate_actions,
            clock_ratio=clock_ratio,
            ontology_error=ontology_error,
        )

        pos_margin = float(rng.uniform(0.30, 0.62))
        neg_margin = float(rng.uniform(0.002, 0.025))
        episode_id = f"syn_{self.split}_{mechanic_family}_{int(episode_idx):05d}"

        return SyntheticCurriculumEpisode(
            episode_id=episode_id,
            mechanic_family=mechanic_family,
            split=self.split,
            source_tag=self.source_tag,
            frames=frames,
            transitions=transitions,
            blueprint_image=blueprint,
            briefing_text=briefing_text,
            positive_dsl_completions=list(positive_dsl_completions),
            hard_negative_dsl_completions=list(hard_negative_dsl_completions),
            positive_vision_margin=pos_margin,
            negative_vision_margin=neg_margin,
        )

    # ------------------------------------------------------------------
    # Family 1: fluent_conservation (Rigid Translation / Mass Conservation)
    # ------------------------------------------------------------------

    def generate_fluent_conservation(
        self,
        episode_idx: int,
        rng: Optional[np.random.Generator] = None,
        *,
        render_blueprint: Optional[bool] = None,
    ) -> SyntheticCurriculumEpisode:
        rng = self._episode_rng(episode_idx) if rng is None else rng
        colors = [int(c) for c in rng.choice(NUM_COLORS, size=3, replace=False)]
        bg, c_obj, c_wall = colors[0], colors[1], colors[2]

        # Choose sprite geometry & rigid translation direction
        h_obj = int(rng.integers(3, 7))
        w_obj = int(rng.integers(3, 7))
        step_mag = int(rng.integers(2, 5))
        n_steps = int(rng.integers(3, 5))

        dir_idx = int(rng.integers(0, 4))
        dir_vecs = [(-1, 0), (1, 0), (0, -1), (0, 1)]
        dy, dx = dir_vecs[dir_idx][0] * step_mag, dir_vecs[dir_idx][1] * step_mag
        a_move = int(rng.integers(1, 5))

        # Place static landmark along an edge disjoint from the central motion corridor
        wall_on_top = bool(rng.integers(0, 2) == 0)
        wy0 = int(rng.integers(2, 7)) if wall_on_top else int(rng.integers(53, 58))
        wx0 = int(rng.integers(6, 48))
        wh = int(rng.integers(3, 5))
        ww = int(rng.integers(6, 12))

        # Safe starting bounds inside y in [12, 48], x in [8, 55]
        min_y = 13 + max(0, -dy * n_steps)
        max_y = 49 - h_obj - max(0, dy * n_steps)
        min_x = 8 + max(0, -dx * n_steps)
        max_x = 55 - w_obj - max(0, dx * n_steps)

        sy = int(rng.integers(min_y, max(min_y + 1, max_y + 1)))
        sx = int(rng.integers(min_x, max(min_x + 1, max_x + 1)))

        base = np.full((GRID_HEIGHT, GRID_WIDTH), bg, dtype=np.int32)
        _draw_rect(base, wy0, wx0, wh, ww, c_wall)

        frames: List[np.ndarray] = []
        for t in range(n_steps + 1):
            fr = base.copy()
            _draw_rect(fr, sy + t * dy, sx + t * dx, h_obj, w_obj, c_obj)
            frames.append(fr)

        transitions: List[ObservedTransition] = [
            _make_observed_transition(
                frames[t],
                frames[t + 1],
                a_move,
                context_tag="rigid_translate",
                outcome_tag="moved",
            )
            for t in range(n_steps)
        ]

        alt_actions = [a for a in (1, 2, 3, 4) if a != a_move]
        candidate_actions: List[Tuple[float, Any]] = [
            (0.60, a_move),
            (0.20, alt_actions[0]),
            (0.12, alt_actions[1]),
            (0.08, alt_actions[2]),
        ]

        positives = [
            f"@fluent(color={c_obj}, op=conserved, action={a_move})",
            f"@fluent(color={c_obj}, op=conserved, action={a_move}) @fluent(color={c_wall}, op=conserved, action={a_move})",
        ]
        hard_negatives = [
            f"@fluent(color={c_obj}, op=delta_pos, action={a_move})",
            f"@fluent(color={c_obj}, op=delta_neg, action={a_move})",
        ]

        return self._finalize_episode(
            episode_idx=episode_idx,
            mechanic_family="fluent_conservation",
            frames=frames,
            transitions=transitions,
            candidate_actions=candidate_actions,
            positive_dsl_completions=positives,
            hard_negative_dsl_completions=hard_negatives,
            rng=rng,
            render_blueprint=render_blueprint,
            clock_ratio=float(rng.uniform(0.10, 0.35)),
            ontology_error=float(rng.uniform(0.15, 0.45)),
        )

    # ------------------------------------------------------------------
    # Family 2: fluent_delta (Creation / Consumption / Painting)
    # ------------------------------------------------------------------

    def generate_fluent_delta(
        self,
        episode_idx: int,
        rng: Optional[np.random.Generator] = None,
        *,
        render_blueprint: Optional[bool] = None,
    ) -> SyntheticCurriculumEpisode:
        rng = self._episode_rng(episode_idx) if rng is None else rng
        colors = [int(c) for c in rng.choice(NUM_COLORS, size=3, replace=False)]
        bg, c_act, c_ref = colors[0], colors[1], colors[2]

        is_create = bool(rng.integers(0, 2) == 0)
        a_act = int(rng.integers(1, 5))
        n_steps = 3

        # Disjoint vertical bands: static reference in one half, active stamp strip in the other
        active_top = bool(rng.integers(0, 2) == 0)
        ref_y = int(rng.integers(40, 54)) if active_top else int(rng.integers(6, 18))
        ref_x = int(rng.integers(8, 48))
        ref_h = int(rng.integers(4, 7))
        ref_w = int(rng.integers(6, 12))

        patch_h = int(rng.integers(3, 6))
        patch_w = int(rng.integers(3, 6))
        gap = 2
        n_patches = n_steps + 1  # 4 distinct non-overlapping slots
        total_w = n_patches * patch_w + (n_patches - 1) * gap
        strip_y = int(rng.integers(8, 26)) if active_top else int(rng.integers(36, 52))
        strip_x = int(rng.integers(6, max(7, GRID_WIDTH - total_w - 6)))

        slots = [
            (strip_y, strip_x + k * (patch_w + gap), patch_h, patch_w)
            for k in range(n_patches)
        ]

        base = np.full((GRID_HEIGHT, GRID_WIDTH), bg, dtype=np.int32)
        _draw_rect(base, ref_y, ref_x, ref_h, ref_w, c_ref)

        frames: List[np.ndarray] = []
        for t in range(n_steps + 1):
            fr = base.copy()
            if is_create:
                # Start with 1 seed patch, spawn 1 new patch per transition (delta_pos)
                active_count = t + 1
            else:
                # Start with 4 patches, consume 1 patch per transition (delta_neg)
                active_count = n_patches - t
            for k in range(active_count):
                py, px, ph, pw = slots[k]
                _draw_rect(fr, py, px, ph, pw, c_act)
            frames.append(fr)

        pos_op = "delta_pos" if is_create else "delta_neg"
        neg_op = "delta_neg" if is_create else "delta_pos"

        transitions: List[ObservedTransition] = [
            _make_observed_transition(
                frames[t],
                frames[t + 1],
                a_act,
                context_tag="paint_spawn" if is_create else "paint_consume",
                outcome_tag=pos_op,
            )
            for t in range(n_steps)
        ]

        alt_actions = [a for a in (1, 2, 3, 4) if a != a_act]
        candidate_actions: List[Tuple[float, Any]] = [
            (0.55, a_act),
            (0.20, alt_actions[0]),
            (0.15, alt_actions[1]),
            (0.10, alt_actions[2]),
        ]

        positives = [
            f"@fluent(color={c_act}, op={pos_op}, action={a_act})",
            f"@fluent(color={c_act}, op={pos_op}, action={a_act}) @fluent(color={c_ref}, op=conserved, action={a_act})",
        ]
        hard_negatives = [
            f"@fluent(color={c_act}, op={neg_op}, action={a_act})",
            f"@fluent(color={c_act}, op=conserved, action={a_act})",
        ]

        return self._finalize_episode(
            episode_idx=episode_idx,
            mechanic_family="fluent_delta",
            frames=frames,
            transitions=transitions,
            candidate_actions=candidate_actions,
            positive_dsl_completions=positives,
            hard_negative_dsl_completions=hard_negatives,
            rng=rng,
            render_blueprint=render_blueprint,
            clock_ratio=float(rng.uniform(0.15, 0.45)),
            ontology_error=float(rng.uniform(0.20, 0.55)),
        )

    # ------------------------------------------------------------------
    # Family 3: latch_guard (Non-Local Switch -> Door / Gate Toggle)
    # ------------------------------------------------------------------

    def generate_latch_guard(
        self,
        episode_idx: int,
        rng: Optional[np.random.Generator] = None,
        *,
        render_blueprint: Optional[bool] = None,
    ) -> SyntheticCurriculumEpisode:
        rng = self._episode_rng(episode_idx) if rng is None else rng
        colors = [int(c) for c in rng.choice(NUM_COLORS, size=4, replace=False)]
        bg, c_trig, c_tgt, c_wall = colors[0], colors[1], colors[2], colors[3]

        # Mode A: armed switch removes disjoint door (delta_neg); Mode B: spawns bridge/gate (delta_pos)
        is_open_door = bool(rng.integers(0, 2) == 0)
        pos_effect = "delta_neg" if is_open_door else "delta_pos"
        neg_effect = "delta_pos" if is_open_door else "delta_neg"

        # Place switch in left half and spatially disjoint door in right half (>= 20 cells apart)
        sw_h, sw_w = int(rng.integers(3, 6)), int(rng.integers(3, 6))
        sw_y = int(rng.integers(8, 26))
        sw_x = int(rng.integers(6, 20))
        sw_cy = sw_y + sw_h // 2
        sw_cx = sw_x + sw_w // 2

        door_h, door_w = int(rng.integers(6, 11)), int(rng.integers(3, 5))
        door_y = int(rng.integers(32, 50))
        door_x = int(rng.integers(42, 56))

        # Static wall in an unrelated corner
        wall_y = int(rng.integers(42, 54))
        wall_x = int(rng.integers(6, 20))
        wall_h, wall_w = 4, 6

        # Randomly use either a click action A6(x,y) on the switch or a discrete interact action 1..5
        use_click = bool(rng.integers(0, 2) == 0)
        perm_actions = [int(a) for a in rng.permutation([1, 2, 3, 4, 5])]
        if use_click:
            act_trigger: Any = (6, sw_cx, sw_cy)
            act_rearm: Any = perm_actions[0]
            act_alt: Any = perm_actions[1]
        else:
            act_trigger = perm_actions[0]
            act_rearm = perm_actions[1]
            act_alt = perm_actions[2]

        act_str = _format_action_for_dsl(act_trigger)

        def _render_state(armed: bool) -> np.ndarray:
            fr = np.full((GRID_HEIGHT, GRID_WIDTH), bg, dtype=np.int32)
            _draw_rect(fr, wall_y, wall_x, wall_h, wall_w, c_wall)
            if armed:
                _draw_rect(fr, sw_y, sw_x, sw_h, sw_w, c_trig)
            # In open-door mode: door present when armed, removed when triggered.
            # In spawn-gate mode: door absent when armed, spawned when triggered.
            door_present = armed if is_open_door else (not armed)
            if door_present:
                _draw_rect(fr, door_y, door_x, door_h, door_w, c_tgt)
            return fr

        # Two full armed -> triggered -> unarmed(noop) -> rearm cycles:
        #   t0: armed   --act_trigger--> unarmed (door toggles: delta_neg or delta_pos)
        #   t1: unarmed --act_trigger--> unarmed (noop: delta_pixels == 0)
        #   t2: unarmed --act_rearm----> armed
        #   t3: armed   --act_trigger--> unarmed (door toggles again)
        #   t4: unarmed --act_trigger--> unarmed (noop)
        #   t5: unarmed --act_rearm----> armed   (final frame shows armed switch clearly)
        f_armed = _render_state(armed=True)
        f_unarmed = _render_state(armed=False)
        frames = [
            f_armed.copy(),
            f_unarmed.copy(),
            f_unarmed.copy(),
            f_armed.copy(),
            f_unarmed.copy(),
            f_unarmed.copy(),
            f_armed.copy(),
        ]
        actions_seq = [
            (act_trigger, "switch_armed", pos_effect),
            (act_trigger, "switch_unarmed", "noop"),
            (act_rearm, "switch_rearm", "rearmed"),
            (act_trigger, "switch_armed", pos_effect),
            (act_trigger, "switch_unarmed", "noop"),
            (act_rearm, "switch_rearm", "rearmed"),
        ]
        transitions = [
            _make_observed_transition(
                frames[i],
                frames[i + 1],
                ak,
                context_tag=ctx,
                outcome_tag=out,
            )
            for i, (ak, ctx, out) in enumerate(actions_seq)
        ]

        candidate_actions: List[Tuple[float, Any]] = [
            (0.55, act_trigger),
            (0.25, act_rearm),
            (0.20, act_alt),
        ]

        positives = [
            f"@latch_guard(action={act_str}, require_color={c_trig}, op=gt, value=0, target_color={c_tgt}, effect={pos_effect})",
            (
                f"@latch_guard(action={act_str}, require_color={c_trig}, op=gt, value=0, effect=change) "
                f"@latch_guard(action={act_str}, require_color={c_trig}, op=eq, value=0, effect=noop)"
            ),
        ]
        hard_negatives = [
            f"@latch_guard(action={act_str}, require_color={c_trig}, op=gt, value=0, target_color={c_tgt}, effect={neg_effect})",
            f"@latch_guard(action={act_str}, require_color={c_trig}, op=gt, value=0, target_color={c_wall}, effect={pos_effect})",
            f"@latch_guard(action={act_str}, require_color={c_trig}, op=eq, value=0, effect=change)",
        ]

        return self._finalize_episode(
            episode_idx=episode_idx,
            mechanic_family="latch_guard",
            frames=frames,
            transitions=transitions,
            candidate_actions=candidate_actions,
            positive_dsl_completions=positives,
            hard_negative_dsl_completions=hard_negatives,
            rng=rng,
            render_blueprint=render_blueprint,
            cursor_pos=(sw_cx, sw_cy) if use_click else None,
            clock_ratio=float(rng.uniform(0.20, 0.55)),
            ontology_error=float(rng.uniform(0.45, 0.85)),
        )

    # ------------------------------------------------------------------
    # Family 4: cavity_subgoal (Hollow Receptor Cavity / Target Alignment)
    # ------------------------------------------------------------------

    def generate_cavity_subgoal(
        self,
        episode_idx: int,
        rng: Optional[np.random.Generator] = None,
        *,
        render_blueprint: Optional[bool] = None,
    ) -> SyntheticCurriculumEpisode:
        rng = self._episode_rng(episode_idx) if rng is None else rng
        colors = [int(c) for c in rng.choice(NUM_COLORS, size=4, replace=False)]
        bg, c_blk, c_frame, c_decoy = colors[0], colors[1], colors[2], colors[3]

        # 3x3 block moving in stride=3 steps into a 3x3 hollow U-shaped receptor cavity centered at (gy, gx)
        # Stride=3 ensures the 3x3 neighborhood around (gy, gx) changes ONLY on the docking step.
        stride = 3
        n_steps = 3
        dir_idx = int(rng.integers(0, 4))
        # (dy, dx, action_id): 1=up, 2=down, 3=left, 4=right
        directions = [(-1, 0, 1), (1, 0, 2), (0, -1, 3), (0, 1, 4)]
        uy, ux, a_move = directions[dir_idx]

        # Sample cavity center (gy, gx) with ample margin for 3*stride + 2 = 11 cells in any direction
        gy = int(rng.integers(16, 48))
        gx = int(rng.integers(16, 48))

        # Place an unreachable decoy receptor / landmark in a far corner away from the trajectory
        decoy_y = 5 if gy > 32 else 58
        decoy_x = 5 if gx > 32 else 58

        base = np.full((GRID_HEIGHT, GRID_WIDTH), bg, dtype=np.int32)
        # Draw hollow 5x5 receptor border around (gy, gx), leaving the entry side open
        base[gy - 2 : gy + 3, gx - 2 : gx + 3] = c_frame
        base[gy - 1 : gy + 2, gx - 1 : gx + 2] = bg
        if uy == 1:  # entering from top
            base[gy - 2, gx - 1 : gx + 2] = bg
        elif uy == -1:  # entering from bottom
            base[gy + 2, gx - 1 : gx + 2] = bg
        elif ux == 1:  # entering from left
            base[gy - 1 : gy + 2, gx - 2] = bg
        else:  # entering from right
            base[gy - 1 : gy + 2, gx + 2] = bg

        # Static decoy landmark
        _draw_rect(base, decoy_y - 1, decoy_x - 1, 3, 3, c_decoy)

        frames: List[np.ndarray] = []
        for t in range(n_steps + 1):
            rem = n_steps - t
            cy = gy - rem * stride * uy
            cx = gx - rem * stride * ux
            fr = base.copy()
            fr[cy - 1 : cy + 2, cx - 1 : cx + 2] = c_blk
            frames.append(fr)

        # Keep level_advanced=False so wrong-color subgoal hypotheses at (gx, gy) strictly fail retrodiction
        transitions = [
            _make_observed_transition(
                frames[t],
                frames[t + 1],
                a_move,
                context_tag="approach_cavity" if t < n_steps - 1 else "dock_cavity",
                outcome_tag="aligned" if t == n_steps - 1 else "moved",
                level_advanced=False,
            )
            for t in range(n_steps)
        ]

        alt_actions = [a for a in (1, 2, 3, 4) if a != a_move]
        candidate_actions: List[Tuple[float, Any]] = [
            (0.62, a_move),
            (0.15, alt_actions[0]),
            (0.13, alt_actions[1]),
            (0.10, alt_actions[2]),
        ]

        positives = [
            f"@subgoal(x={gx}, y={gy}, color={c_blk}, weight=1.0)",
            f"@subgoal(x={gx}, y={gy}, color={c_blk}, weight=1.5) @fluent(color={c_blk}, op=conserved, action={a_move})",
        ]
        # Hard negatives: wrong color at cavity, unreachable decoy location, departed pre-dock cell
        dep_y = gy - stride * uy
        dep_x = gx - stride * ux
        hard_negatives = [
            f"@subgoal(x={gx}, y={gy}, color={c_frame}, weight=1.0)",
            f"@subgoal(x={decoy_x}, y={decoy_y}, color={c_blk}, weight=1.0)",
            f"@subgoal(x={dep_x}, y={dep_y}, color={c_blk}, weight=1.0)",
        ]

        return self._finalize_episode(
            episode_idx=episode_idx,
            mechanic_family="cavity_subgoal",
            frames=frames,
            transitions=transitions,
            candidate_actions=candidate_actions,
            positive_dsl_completions=positives,
            hard_negative_dsl_completions=hard_negatives,
            rng=rng,
            render_blueprint=render_blueprint,
            clock_ratio=float(rng.uniform(0.20, 0.50)),
            ontology_error=float(rng.uniform(0.25, 0.60)),
        )

    # ------------------------------------------------------------------
    # Family 5: spatial_focus_hud (Active Zone + Exogenous HUD Bar + Clutter)
    # ------------------------------------------------------------------

    def generate_spatial_focus_hud(
        self,
        episode_idx: int,
        rng: Optional[np.random.Generator] = None,
        *,
        render_blueprint: Optional[bool] = None,
    ) -> SyntheticCurriculumEpisode:
        rng = self._episode_rng(episode_idx) if rng is None else rng
        colors = [int(c) for c in rng.choice(NUM_COLORS, size=4, replace=False)]
        bg, c_act, c_hud, c_clutter = colors[0], colors[1], colors[2], colors[3]

        # Place exogenous HUD countdown bar along either top or bottom edge
        hud_on_top = bool(rng.integers(0, 2) == 0)
        hy0, hy1 = (1, 4) if hud_on_top else (59, 62)
        hx0, hx1 = 6, 55  # 50 cols = 5 segments of 10 pixels each
        seg_w = 10
        n_segs = 5

        # Place localized active interaction zone in one horizontal half of central playfield,
        # and static clutter + empty background region in the opposite half (zero overlap).
        active_left = bool(rng.integers(0, 2) == 0)
        ay0 = int(rng.integers(14, 34))
        ay1 = ay0 + 13  # height 14
        ax0 = int(rng.integers(6, 14)) if active_left else int(rng.integers(36, 44))
        ax1 = ax0 + 15  # width 16

        # Static clutter / empty region strictly disjoint from active zone and HUD
        cy0 = int(rng.integers(14, 38))
        cy1 = cy0 + 11
        cx0 = int(rng.integers(38, 48)) if active_left else int(rng.integers(6, 16))
        cx1 = cx0 + 11

        a_act = int(rng.integers(1, 5))
        n_active_steps = 3

        # 3x3 interactive actor translates horizontally inside [ay0+2..ay1-2, ax0+1..ax1-1]
        actor_y = ay0 + int(rng.integers(2, 9))
        actor_x0 = ax0 + 1
        step_x = 3

        base = np.full((GRID_HEIGHT, GRID_WIDTH), bg, dtype=np.int32)
        # Render two static clutter blocks inside clutter region
        _draw_rect(base, cy0 + 1, cx0 + 1, 3, 3, c_clutter)
        _draw_rect(base, cy0 + 6, cx0 + 6, 3, 3, c_clutter)

        def _render_hud_frame(segs_left: int, actor_pos_x: int) -> np.ndarray:
            fr = base.copy()
            if segs_left > 0:
                _draw_rect(fr, hy0, hx0, hy1 - hy0 + 1, segs_left * seg_w, c_hud)
            _draw_rect(fr, actor_y, actor_pos_x, 3, 3, c_act)
            return fr

        # Transitions:
        #   t0, t1, t2: active actor shifts inside active zone (conserved) while HUD ticks down (delta_neg), reset=False
        #   t3: exogenous HUD countdown timeout (HUD ticks down, active zone untouched!), reset=True
        frames: List[np.ndarray] = []
        for t in range(n_active_steps + 1):
            frames.append(_render_hud_frame(n_segs - t, actor_x0 + t * step_x))
        # Final timeout frame: HUD ticks down by 1 more segment while active zone stays completely unchanged
        frames.append(_render_hud_frame(n_segs - n_active_steps - 1, actor_x0 + n_active_steps * step_x))

        transitions: List[ObservedTransition] = []
        for t in range(n_active_steps):
            transitions.append(
                _make_observed_transition(
                    frames[t],
                    frames[t + 1],
                    a_act,
                    context_tag="active_zone_step",
                    outcome_tag="active_and_hud_tick",
                    reset_occurred=False,
                )
            )
        transitions.append(
            _make_observed_transition(
                frames[n_active_steps],
                frames[n_active_steps + 1],
                a_act,
                context_tag="hud_timeout",
                outcome_tag="reset",
                reset_occurred=True,
            )
        )

        alt_actions = [a for a in (1, 2, 3, 4) if a != a_act]
        candidate_actions: List[Tuple[float, Any]] = [
            (0.58, a_act),
            (0.18, alt_actions[0]),
            (0.14, alt_actions[1]),
            (0.10, alt_actions[2]),
        ]

        positives = [
            f"@spatial_focus(y0={ay0}, x0={ax0}, y1={ay1}, x1={ax1}, weight=2.0) @fluent(color={c_act}, op=conserved, action={a_act})",
            f"@spatial_focus(y0={ay0}, x0={ax0}, y1={ay1}, x1={ax1}, weight=1.5) @fluent(color={c_hud}, op=delta_neg, action={a_act})",
        ]
        # Hard negatives:
        #   1) Focus on HUD countdown bar -> fails strict retrodiction on t3 (reset_occurred=True => acc=0.75 < 1.0)
        #   2) Focus on static clutter / empty background -> zero changed pixels => support=0, acc=0.0
        #   3) HUD focus + false HUD conservation
        hard_negatives = [
            f"@spatial_focus(y0={hy0}, x0={hx0}, y1={hy1}, x1={hx1}, weight=2.0)",
            f"@spatial_focus(y0={cy0}, x0={cx0}, y1={cy1}, x1={cx1}, weight=2.0)",
            f"@spatial_focus(y0={hy0}, x0={hx0}, y1={hy1}, x1={hx1}, weight=2.0) @fluent(color={c_hud}, op=conserved, action={a_act})",
        ]

        return self._finalize_episode(
            episode_idx=episode_idx,
            mechanic_family="spatial_focus_hud",
            frames=frames,
            transitions=transitions,
            candidate_actions=candidate_actions,
            positive_dsl_completions=positives,
            hard_negative_dsl_completions=hard_negatives,
            rng=rng,
            render_blueprint=render_blueprint,
            blueprint_frame_idx=-2,
            clock_ratio=float(rng.uniform(0.60, 0.90)),
            ontology_error=float(rng.uniform(0.30, 0.70)),
        )

    # ------------------------------------------------------------------
    # Dispatch & Batch Generation
    # ------------------------------------------------------------------

    def generate_episode(
        self,
        mechanic_family: str,
        episode_idx: int,
        *,
        rng: Optional[np.random.Generator] = None,
        render_blueprint: Optional[bool] = None,
    ) -> SyntheticCurriculumEpisode:
        fam = str(mechanic_family).strip().lower()
        dispatch = {
            "fluent_conservation": self.generate_fluent_conservation,
            "fluent_delta": self.generate_fluent_delta,
            "latch_guard": self.generate_latch_guard,
            "cavity_subgoal": self.generate_cavity_subgoal,
            "spatial_focus_hud": self.generate_spatial_focus_hud,
        }
        if fam not in dispatch:
            raise ValueError(
                f"Unknown mechanic_family '{mechanic_family}'. Expected one of {MECHANIC_FAMILIES}."
            )
        return dispatch[fam](episode_idx, rng=rng, render_blueprint=render_blueprint)

    def generate_batch(
        self,
        n_episodes: int,
        *,
        families: Optional[Sequence[str]] = None,
        family_weights: Optional[Mapping[str, float]] = None,
        render_blueprints: Optional[bool] = None,
    ) -> List[SyntheticCurriculumEpisode]:
        selected = tuple(MECHANIC_FAMILIES if families is None else families)
        if not selected:
            raise ValueError("families must be a non-empty sequence.")
        for fam in selected:
            if fam not in MECHANIC_FAMILIES:
                raise ValueError(
                    f"Unknown mechanic_family '{fam}'. Expected one of {MECHANIC_FAMILIES}."
                )
        n = int(n_episodes)
        if n < 0:
            raise ValueError(f"n_episodes must be >= 0, got {n}.")
        if n == 0:
            return []

        if family_weights is None:
            episodes: List[SyntheticCurriculumEpisode] = []
            for idx in range(n):
                fam = selected[idx % len(selected)]
                episodes.append(
                    self.generate_episode(
                        fam,
                        episode_idx=idx,
                        render_blueprint=render_blueprints,
                    )
                )
            return episodes

        family_schedule = _build_weighted_family_schedule(
            n_episodes=n,
            selected_families=selected,
            family_weights=family_weights,
        )
        episodes = []
        for idx, fam in enumerate(family_schedule):
            episodes.append(
                self.generate_episode(
                    fam,
                    episode_idx=idx,
                    render_blueprint=render_blueprints,
                )
            )
        return episodes


def _build_weighted_family_schedule(
    *,
    n_episodes: int,
    selected_families: Sequence[str],
    family_weights: Mapping[str, float],
    allowed_families: Sequence[str] = MECHANIC_FAMILIES,
) -> List[str]:
    """
    Computes a deterministic, smoothly interleaved family schedule of length `n_episodes`
    proportional to `family_weights` (defaulting unlisted selected families to weight `1.0`).

    Guarantees every selected family receives `>= 1` episode whenever
    `n_episodes >= len(selected_families)`.
    """
    n = int(n_episodes)
    selected = tuple(selected_families)
    allowed = tuple(allowed_families)
    if n <= 0:
        return []

    for fam_key, raw_w in family_weights.items():
        if fam_key not in allowed:
            raise ValueError(
                f"Unknown mechanic_family '{fam_key}' in family_weights. Expected one of {allowed}."
            )
        w = float(raw_w)
        if not math.isfinite(w) or w <= 0.0:
            raise ValueError(
                f"family_weights['{fam_key}'] must be finite and > 0.0, got {raw_w!r}."
            )

    weights = [float(family_weights.get(fam, 1.0)) for fam in selected]
    total_w = sum(weights)
    exact_quotas = [n * (w / total_w) for w in weights]
    counts = [int(math.floor(q)) for q in exact_quotas]
    remainder = n - sum(counts)

    # Largest-remainder (Hamilton) allocation for exact proportionality
    if remainder > 0:
        order = sorted(
            range(len(selected)),
            key=lambda i: (exact_quotas[i] - counts[i], weights[i], -i),
            reverse=True,
        )
        for i in order[:remainder]:
            counts[i] += 1

    # Guarantee every selected family gets >= 1 episode when n >= len(selected)
    if n >= len(selected):
        for i in range(len(selected)):
            if counts[i] == 0:
                donor = max(
                    (j for j in range(len(selected)) if counts[j] > 1),
                    key=lambda j: (counts[j] - exact_quotas[j], counts[j], -j),
                )
                counts[donor] -= 1
                counts[i] += 1

    # Smoothly interleave across the batch using deficit scheduling so mini-batches
    # maintain the target weighted family mix while assigning unique sequential indices.
    emitted = [0] * len(selected)
    schedule: List[str] = []
    for step in range(n):
        best_i = max(
            (i for i in range(len(selected)) if emitted[i] < counts[i]),
            key=lambda i: ((counts[i] * float(step + 1) / float(n)) - float(emitted[i]), weights[i], -i),
        )
        schedule.append(selected[best_i])
        emitted[best_i] += 1
    return schedule


# ============================================================================
# Zero-Leakage Split Builder, Candidate Bridge & Held-Out Evaluator
# ============================================================================


def build_verifier_gated_curriculum_split(
    *,
    n_train: int = 128,
    n_val: int = 32,
    seed: int = 20260404,
    render_blueprints: bool = True,
    families: Optional[Sequence[str]] = None,
    family_weights: Optional[Mapping[str, float]] = None,
) -> Dict[str, List[SyntheticCurriculumEpisode]]:
    """
    Constructs strictly disjoint `"train"` (`seed`) and `"val"` (`seed + 1_000_003`) synthetic
    64x64 16-color POMDP curriculum splits.

    - When `family_weights is None` (default): both `"train"` and `"val"` are uniformly balanced
      across `families` (bit-identical determinism).
    - When `family_weights` is provided (e.g. `{"latch_guard": 2.0, "spatial_focus_hud": 1.5}`):
      `"train"` distributes `n_train` episodes proportionally to `family_weights` (guaranteeing
      `>= 1` episode per family when `n_train >= len(families)`), while `"val"` remains strictly
      uniformly balanced across all requested families.

    Every positive DSL completion is pre-verified via `parse_dsl_hypotheses` +
    `verify_hypothesis_retrodiction(..., strict_retrodiction=True)` (`ok=True, acc==1.0`).
    """
    train_gen = SyntheticGridPOMDPCurriculum(
        seed=int(seed),
        split="train",
        render_blueprints=render_blueprints,
    )
    val_gen = SyntheticGridPOMDPCurriculum(
        seed=int(seed) + VAL_SEED_OFFSET,
        split="val",
        render_blueprints=render_blueprints,
    )
    train_episodes = train_gen.generate_batch(
        n_train,
        families=families,
        family_weights=family_weights,
        render_blueprints=render_blueprints,
    )
    val_episodes = val_gen.generate_batch(
        n_val,
        families=families,
        family_weights=None,
        render_blueprints=render_blueprints,
    )

    return {
        "train": train_episodes,
        "val": val_episodes,
    }


def _tokenize_to_ids(
    tokenizer: Any,
    text: str,
    *,
    add_special_tokens: bool = False,
) -> List[int]:
    """Duck-typed tokenizer adapter supporting HF tokenizers, processors, and mock callables."""
    if hasattr(tokenizer, "tokenizer") and tokenizer.tokenizer is not None:
        tokenizer = tokenizer.tokenizer

    raw: Any = None
    if hasattr(tokenizer, "encode") and callable(tokenizer.encode):
        try:
            raw = tokenizer.encode(text, add_special_tokens=add_special_tokens)
        except TypeError:
            raw = tokenizer.encode(text)
    elif callable(tokenizer):
        try:
            raw = tokenizer(text, add_special_tokens=add_special_tokens)
        except TypeError:
            raw = tokenizer(text)
    else:
        raise TypeError(
            f"Unsupported tokenizer of type {type(tokenizer).__name__}: expected .encode() or callable."
        )

    if isinstance(raw, Mapping) and "input_ids" in raw:
        raw = raw["input_ids"]
    elif hasattr(raw, "input_ids"):
        raw = raw.input_ids

    if isinstance(raw, torch.Tensor):
        ids = raw.detach().reshape(-1).to(dtype=torch.long).tolist()
    elif isinstance(raw, np.ndarray):
        ids = raw.reshape(-1).astype(np.int64).tolist()
    elif isinstance(raw, (list, tuple)):
        if raw and isinstance(raw[0], (list, tuple)):
            ids = [int(x) for x in raw[0]]
        else:
            ids = [int(x) for x in raw]
    else:
        raise TypeError(f"Tokenizer returned unsupported token ID container: {type(raw).__name__}.")

    return ids


def _resolve_chat_template_host(tokenizer: Any) -> Any:
    """Returns `tokenizer` (or its wrapped `.tokenizer`) if it has a usable chat template."""
    if tokenizer is None:
        return None
    if (
        hasattr(tokenizer, "apply_chat_template")
        and callable(tokenizer.apply_chat_template)
        and getattr(tokenizer, "chat_template", None)
    ):
        return tokenizer
    inner = getattr(tokenizer, "tokenizer", None)
    if (
        inner is not None
        and hasattr(inner, "apply_chat_template")
        and callable(inner.apply_chat_template)
        and getattr(inner, "chat_template", None)
    ):
        return inner
    return None


def _prompt_already_has_bos(tokenizer: Any, prompt_text: str) -> bool:
    """Checks whether `prompt_text` already begins with the tokenizer's BOS token."""
    if tokenizer is None:
        return False
    inner = getattr(tokenizer, "tokenizer", None) or tokenizer
    bos_tok = getattr(inner, "bos_token", None)
    return bool(isinstance(bos_tok, str) and bos_tok and prompt_text.startswith(bos_tok))


def format_episode_prompt(
    episode: SyntheticCurriculumEpisode,
    tokenizer: Any = None,
    *,
    include_dsl_instructions: bool = True,
    use_chat_template: bool = True,
    enable_thinking: bool = False,
) -> str:
    """
    Formats a `SyntheticCurriculumEpisode` into a bit-identical prompt string shared by both
    training (`episodes_to_candidates` / `build_balanced_val_batches`) and live evaluation.

    Prepends `GOAL_DSL_SYSTEM_PROMPT` for `@goal_*` goal-predicate episodes or
    `DSL_SYSTEM_PROMPT` for mechanic-DSL episodes when `include_dsl_instructions=True`, and
    wraps the prompt with `tokenizer.apply_chat_template(..., tokenize=False,
    add_generation_prompt=True, enable_thinking=enable_thinking)` when `use_chat_template=True`
    and a chat template is configured (gracefully falling back when `enable_thinking` is
    unsupported, or to `f"{body}\\nDSL Rules:\\n"` when no chat template is configured).
    """
    is_goal_ep = str(getattr(episode, "mechanic_family", "")) in GOAL_MECHANIC_FAMILIES
    sys_prompt = GOAL_DSL_SYSTEM_PROMPT if is_goal_ep else DSL_SYSTEM_PROMPT
    body = (
        f"{sys_prompt}\n\n{episode.briefing_text}"
        if include_dsl_instructions
        else str(episode.briefing_text)
    )
    if use_chat_template:
        host = _resolve_chat_template_host(tokenizer)
        if host is not None:
            try:
                try:
                    rendered = host.apply_chat_template(
                        [{"role": "user", "content": body}],
                        tokenize=False,
                        add_generation_prompt=True,
                        enable_thinking=bool(enable_thinking),
                    )
                except TypeError:
                    rendered = host.apply_chat_template(
                        [{"role": "user", "content": body}],
                        tokenize=False,
                        add_generation_prompt=True,
                    )
                if isinstance(rendered, str) and rendered:
                    return rendered
            except Exception:
                pass
        return f"{body}\nDSL Rules:\n"
    return f"{body}\nDSL Rules:\n" if include_dsl_instructions else body


def encode_episode_prompt_ids(
    episode: SyntheticCurriculumEpisode,
    tokenizer: Any,
    *,
    max_prompt_tokens: int = 1024,
    include_dsl_instructions: bool = True,
    use_chat_template: bool = True,
    enable_thinking: bool = False,
    preserve_head_tail: bool = True,
) -> List[int]:
    """
    Tokenizes `format_episode_prompt(...)` with BOS deduplication and bounded length.

    When `len(prompt_ids) > max_prompt_tokens` and `preserve_head_tail=True`, keeps both
    the leading head (chat template header + `DSL_SYSTEM_PROMPT`) and the trailing tail
    (`CANDS` + model generation turn marker) instead of clipping off the system prompt.
    """
    max_pt = max(1, int(max_prompt_tokens))
    prompt_text = format_episode_prompt(
        episode,
        tokenizer,
        include_dsl_instructions=include_dsl_instructions,
        use_chat_template=use_chat_template,
        enable_thinking=enable_thinking,
    )
    add_bos = not _prompt_already_has_bos(tokenizer, prompt_text)
    prompt_ids = _tokenize_to_ids(tokenizer, prompt_text, add_special_tokens=add_bos)
    if len(prompt_ids) > max_pt:
        if preserve_head_tail and max_pt >= 4:
            head_n = max_pt // 2
            tail_n = max_pt - head_n
            prompt_ids = prompt_ids[:head_n] + prompt_ids[-tail_n:]
        else:
            prompt_ids = prompt_ids[-max_pt:]
    if not prompt_ids:
        prompt_ids = [0]
    return prompt_ids


def _resolve_completion_eos_id(tokenizer: Any) -> Optional[int]:
    """
    Resolves the turn-termination token ID (`<end_of_turn>` / `<turn|>` if present in vocab
    and distinct from `unk_token_id`, else `eos_token_id`) for a tokenizer or processor wrapper.
    Returns `None` for minimal mock tokenizers that define neither.
    """
    if tokenizer is None:
        return None
    inner = getattr(tokenizer, "tokenizer", None) or tokenizer
    unk_id = getattr(inner, "unk_token_id", None)
    if isinstance(unk_id, (list, tuple)):
        unk_id = int(unk_id[0]) if unk_id else None

    if hasattr(inner, "convert_tokens_to_ids") and callable(inner.convert_tokens_to_ids):
        vocab = None
        if hasattr(inner, "get_vocab") and callable(inner.get_vocab):
            try:
                vocab = inner.get_vocab()
            except Exception:
                vocab = None
        for tok_str in ("<turn|>", "<end_of_turn>", "<|eot_id|>", "<|im_end|>"):
            if isinstance(vocab, Mapping) and tok_str not in vocab:
                continue
            try:
                tid = inner.convert_tokens_to_ids(tok_str)
            except Exception:
                tid = None
            if isinstance(tid, (int, np.integer)):
                ti = int(tid)
                if ti >= 0 and (unk_id is None or ti != int(unk_id)):
                    return ti

    eos_raw = getattr(inner, "eos_token_id", None)
    if isinstance(eos_raw, (list, tuple)):
        eos_raw = eos_raw[0] if eos_raw else None
    if isinstance(eos_raw, (int, np.integer)) and int(eos_raw) >= 0:
        return int(eos_raw)
    return None


def episodes_to_candidates(
    episodes: Sequence[SyntheticCurriculumEpisode],
    tokenizer: Any,
    *,
    include_negatives: bool = True,
    max_prompt_tokens: int = 512,
    device: Optional[torch.device] = None,
    include_dsl_instructions: bool = True,
    use_chat_template: bool = True,
    enable_thinking: bool = False,
    preserve_head_tail: bool = False,
) -> List[CandidateCompletion]:
    """
    Converts `SyntheticCurriculumEpisode` objects directly into `CandidateCompletion` records
    ready for `VerifierGatedAutoTuner.tune_step(...)` with zero-leakage source tags and `game_id=None`.
    Appends the tokenizer's turn-termination token (`<end_of_turn>` / `<turn|>` / `eos_token_id`)
    to positive `completion_ids` when defined so LoRA trains clean single-rule stopping.
    """
    max_pt = max(1, int(max_prompt_tokens))
    eos_term_id = _resolve_completion_eos_id(tokenizer)
    candidates: List[CandidateCompletion] = []

    for ep in episodes:
        # Enforce zero-leakage source tag invariant
        expected_tag = _validate_split_and_source_tag(ep.split)
        src_tag = ep.source_tag if ep.source_tag == expected_tag else expected_tag

        prompt_ids = encode_episode_prompt_ids(
            ep,
            tokenizer,
            max_prompt_tokens=max_pt,
            include_dsl_instructions=include_dsl_instructions,
            use_chat_template=use_chat_template,
            enable_thinking=enable_thinking,
            preserve_head_tail=preserve_head_tail,
        )

        p_tensor = torch.tensor(prompt_ids, dtype=torch.long, device=device)

        for pos_text in ep.positive_dsl_completions:
            comp_ids = _tokenize_to_ids(tokenizer, pos_text, add_special_tokens=False)
            if not comp_ids:
                continue
            if eos_term_id is not None and comp_ids[-1] != eos_term_id:
                comp_ids = list(comp_ids) + [eos_term_id]
            c_tensor = torch.tensor(comp_ids, dtype=torch.long, device=device)
            candidates.append(
                CandidateCompletion(
                    prompt_ids=p_tensor,
                    completion_ids=c_tensor,
                    completion_text=pos_text,
                    transitions=ep.transitions,
                    vision_margin=float(ep.positive_vision_margin),
                    source_tag=src_tag,
                    split=ep.split,
                    game_id=None,
                )
            )

        if include_negatives:
            for neg_text in ep.hard_negative_dsl_completions:
                comp_ids = _tokenize_to_ids(tokenizer, neg_text, add_special_tokens=False)
                if not comp_ids:
                    continue
                c_tensor = torch.tensor(comp_ids, dtype=torch.long, device=device)
                candidates.append(
                    CandidateCompletion(
                        prompt_ids=p_tensor,
                        completion_ids=c_tensor,
                        completion_text=neg_text,
                        transitions=ep.transitions,
                        vision_margin=float(ep.negative_vision_margin),
                        source_tag=src_tag,
                        split=ep.split,
                        game_id=None,
                    )
                )

    return candidates


def _prompt_ids_to_tuple(prompt_ids: Union[torch.Tensor, Sequence[int]]) -> Tuple[int, ...]:
    if isinstance(prompt_ids, torch.Tensor):
        return tuple(int(x) for x in prompt_ids.detach().reshape(-1).tolist())
    return tuple(int(x) for x in prompt_ids)


def _has_forbidden_leakage(cand: CandidateCompletion) -> bool:
    """Returns True if `cand` carries a held-out/eval split token or non-None `game_id`."""
    if cand.game_id is not None:
        return True
    for raw_val in (cand.source_tag, cand.split):
        norm = str(raw_val or "").strip().lower()
        if not norm:
            continue
        tokens = set(re.split(r"[^a-z0-9]+", norm))
        if norm in _FORBIDDEN_TOKENS_SET or (tokens & _FORBIDDEN_TOKENS_SET):
            return True
        if "held_out" in norm or "held-out" in norm or "heldout" in norm:
            return True
    return False


def merge_on_policy_and_offline_candidates(
    on_policy_candidates: Sequence[CandidateCompletion],
    offline_candidates: Sequence[CandidateCompletion],
    *,
    max_total_negatives: int = 24,
    min_offline_negatives: int = 0,
) -> List[CandidateCompletion]:
    """
    Merges on-policy rollout candidates with offline curriculum candidates for Loop B tuning.

    - Strictly enforces zero-leakage (excludes any candidate with a non-None `game_id` or
      forbidden split/source_tag token).
    - Deduplicates exact `(prompt_ids_tuple, completion_text.strip())` pairs.
    - Places ALL unique `on_policy_candidates` FIRST so verified on-policy winners and real
      on-policy model failures are prioritized by `VerifierGatedAutoTuner.tune_step(...)`,
      followed by unique `offline_candidates` (ensuring verified positives for every episode
      and optionally reserving `min_offline_negatives` slots within `max_total_negatives`
      for curated hard negatives so on-policy failures never crowd them out).
    """
    neg_cap = int(max_total_negatives)
    if neg_cap < 0:
        raise ValueError(f"max_total_negatives must be >= 0, got {max_total_negatives}.")
    offline_reserve = max(0, min(int(min_offline_negatives), neg_cap))
    on_policy_neg_cap = neg_cap - offline_reserve

    merged: List[CandidateCompletion] = []
    seen: set = set()
    neg_count = 0

    for is_on_policy, source_seq in ((True, on_policy_candidates), (False, offline_candidates)):
        eff_cap = on_policy_neg_cap if is_on_policy else neg_cap
        for cand in source_seq:
            if _has_forbidden_leakage(cand):
                continue
            key = (_prompt_ids_to_tuple(cand.prompt_ids), str(cand.completion_text or "").strip())
            if key in seen:
                continue
            seen.add(key)

            clean_pass, verified, rejected, _ = _verify_completion_strict(
                str(cand.completion_text or ""),
                cand.transitions,
                strict_retrodiction=True,
            )
            is_verified_positive = bool(clean_pass and verified and not rejected)
            if is_verified_positive:
                merged.append(cand)
            else:
                if neg_count < eff_cap:
                    merged.append(cand)
                    neg_count += 1

    return merged


def build_balanced_val_batches(
    val_episodes: Sequence[SyntheticCurriculumEpisode],
    tokenizer: Any,
    *,
    max_per_family: int = 2,
    max_prompt_tokens: int = 512,
    device: Optional[torch.device] = None,
    include_dsl_instructions: bool = True,
    use_chat_template: bool = True,
    enable_thinking: bool = False,
    preserve_head_tail: bool = False,
    mask_prompt_labels: bool = False,
) -> List[Union[torch.Tensor, Dict[str, torch.Tensor]]]:
    """
    Selects up to `max_per_family` episodes from each mechanic family present in `val_episodes`
    and builds `(1, T)` full `(prompt + positive_completion)` validation batches using
    `encode_episode_prompt_ids`.

    When `mask_prompt_labels=False` (default), returns `List[torch.Tensor]` of shape `(1, T)`.
    When `mask_prompt_labels=True`, returns `List[Dict[str, torch.Tensor]]` with `"input_ids"`
    and `"labels"` where all prompt tokens are masked to `-100` so validation NLL strictly
    measures held-out DSL completion quality rather than prompt perplexity.
    """
    cap = max(0, int(max_per_family))
    if cap == 0 or not val_episodes:
        return []

    max_pt = max(1, int(max_prompt_tokens))
    eos_term_id = _resolve_completion_eos_id(tokenizer)
    batches: List[Union[torch.Tensor, Dict[str, torch.Tensor]]] = []
    family_counts: Dict[str, int] = {}

    for ep in val_episodes:
        fam = str(ep.mechanic_family)
        if family_counts.get(fam, 0) >= cap:
            continue
        if not ep.positive_dsl_completions:
            continue

        prompt_ids = encode_episode_prompt_ids(
            ep,
            tokenizer,
            max_prompt_tokens=max_pt,
            include_dsl_instructions=include_dsl_instructions,
            use_chat_template=use_chat_template,
            enable_thinking=enable_thinking,
            preserve_head_tail=preserve_head_tail,
        )

        comp_ids = _tokenize_to_ids(
            tokenizer, ep.positive_dsl_completions[0], add_special_tokens=False
        )
        if not comp_ids:
            continue
        if eos_term_id is not None and comp_ids[-1] != eos_term_id:
            comp_ids = list(comp_ids) + [eos_term_id]

        full_ids = prompt_ids + comp_ids
        if len(full_ids) < 2:
            continue

        if mask_prompt_labels:
            labels = ([-100] * len(prompt_ids)) + list(comp_ids)
            batches.append(
                {
                    "input_ids": torch.tensor([full_ids], dtype=torch.long, device=device),
                    "labels": torch.tensor([labels], dtype=torch.long, device=device),
                }
            )
        else:
            batches.append(torch.tensor([full_ids], dtype=torch.long, device=device))
        family_counts[fam] = family_counts.get(fam, 0) + 1

    return batches


def evaluate_dsl_completions_on_episodes(
    episodes: Sequence[SyntheticCurriculumEpisode],
    generated_texts: Sequence[str],
    *,
    strict_retrodiction: bool = True,
) -> Dict[str, Any]:
    """
    Evaluates generated System-2 DSL completions against held-out synthetic validation episodes.

    Returns aggregate `parse_rate`, `verified_rule_rate`, `episode_clean_pass_rate`,
    `mean_retrodiction_acc`, `per_family` breakdown, and per-episode diagnostics.
    """
    if len(episodes) != len(generated_texts):
        raise ValueError(
            f"Length mismatch: got {len(episodes)} episodes but {len(generated_texts)} generated_texts."
        )

    n_ep = len(episodes)
    if n_ep == 0:
        return {
            "num_episodes": 0,
            "num_parsed_episodes": 0,
            "num_clean_pass_episodes": 0,
            "total_parsed_rules": 0,
            "total_verified_rules": 0,
            "total_rejected_rules": 0,
            "parse_rate": 0.0,
            "verified_rule_rate": 0.0,
            "episode_clean_pass_rate": 0.0,
            "mean_retrodiction_acc": 0.0,
            "format_content_split": {
                "format_parse_rate": 0.0,
                "content_clean_pass_given_parsed": 0.0,
                "content_verified_rule_rate_given_parsed": 0.0,
                "end_to_end_clean_pass_rate": 0.0,
            },
            "per_family": {},
            "per_episode": [],
        }

    num_parsed_ep = 0
    num_clean_pass = 0
    total_parsed_rules = 0
    total_verified_rules = 0
    total_rejected_rules = 0
    all_accs: List[float] = []

    fam_buckets: Dict[str, Dict[str, Any]] = {}
    per_episode: List[Dict[str, Any]] = []

    for ep, text in zip(episodes, generated_texts):
        clean_pass, verified, rejected, accs = _verify_completion_strict(
            str(text or ""),
            ep.transitions,
            strict_retrodiction=strict_retrodiction,
        )
        n_parsed = len(verified) + len(rejected)
        n_ver = len(verified)
        n_rej = len(rejected)
        has_parsed = n_parsed > 0

        if has_parsed:
            num_parsed_ep += 1
        if clean_pass:
            num_clean_pass += 1
        total_parsed_rules += n_parsed
        total_verified_rules += n_ver
        total_rejected_rules += n_rej
        all_accs.extend(accs)

        fb = fam_buckets.setdefault(
            ep.mechanic_family,
            {
                "num_episodes": 0,
                "num_parsed_episodes": 0,
                "num_clean_pass_episodes": 0,
                "total_parsed_rules": 0,
                "total_verified_rules": 0,
                "total_rejected_rules": 0,
                "accs": [],
            },
        )
        fb["num_episodes"] += 1
        if has_parsed:
            fb["num_parsed_episodes"] += 1
        if clean_pass:
            fb["num_clean_pass_episodes"] += 1
        fb["total_parsed_rules"] += n_parsed
        fb["total_verified_rules"] += n_ver
        fb["total_rejected_rules"] += n_rej
        fb["accs"].extend(accs)

        per_episode.append(
            {
                "episode_id": ep.episode_id,
                "mechanic_family": ep.mechanic_family,
                "parsed_count": n_parsed,
                "verified_count": n_ver,
                "rejected_count": n_rej,
                "clean_pass": bool(clean_pass),
                "mean_acc": (sum(accs) / float(len(accs))) if accs else 0.0,
            }
        )

    per_family: Dict[str, Dict[str, Any]] = {}
    for fam, fb in sorted(fam_buckets.items()):
        f_ep = fb["num_episodes"]
        f_pr = fb["total_parsed_rules"]
        f_accs = fb["accs"]
        per_family[fam] = {
            "num_episodes": int(f_ep),
            "num_parsed_episodes": int(fb["num_parsed_episodes"]),
            "num_clean_pass_episodes": int(fb["num_clean_pass_episodes"]),
            "total_parsed_rules": int(f_pr),
            "total_verified_rules": int(fb["total_verified_rules"]),
            "total_rejected_rules": int(fb["total_rejected_rules"]),
            "parse_rate": float(fb["num_parsed_episodes"]) / float(max(1, f_ep)),
            "verified_rule_rate": (float(fb["total_verified_rules"]) / float(f_pr)) if f_pr > 0 else 0.0,
            "episode_clean_pass_rate": float(fb["num_clean_pass_episodes"]) / float(max(1, f_ep)),
            "mean_retrodiction_acc": (sum(f_accs) / float(len(f_accs))) if f_accs else 0.0,
        }

    parse_rate = float(num_parsed_ep) / float(n_ep)
    verified_rule_rate = (
        float(total_verified_rules) / float(total_parsed_rules)
        if total_parsed_rules > 0
        else 0.0
    )
    episode_clean_pass_rate = float(num_clean_pass) / float(n_ep)
    content_clean_pass_given_parsed = (
        float(num_clean_pass) / float(num_parsed_ep)
        if num_parsed_ep > 0
        else 0.0
    )

    return {
        "num_episodes": int(n_ep),
        "num_parsed_episodes": int(num_parsed_ep),
        "num_clean_pass_episodes": int(num_clean_pass),
        "total_parsed_rules": int(total_parsed_rules),
        "total_verified_rules": int(total_verified_rules),
        "total_rejected_rules": int(total_rejected_rules),
        "parse_rate": parse_rate,
        "verified_rule_rate": verified_rule_rate,
        "episode_clean_pass_rate": episode_clean_pass_rate,
        "mean_retrodiction_acc": (sum(all_accs) / float(len(all_accs))) if all_accs else 0.0,
        "format_content_split": {
            "format_parse_rate": parse_rate,
            "content_clean_pass_given_parsed": content_clean_pass_given_parsed,
            "content_verified_rule_rate_given_parsed": verified_rule_rate,
            "end_to_end_clean_pass_rate": episode_clean_pass_rate,
        },
        "per_family": per_family,
        "per_episode": per_episode,
    }


@dataclass
class ForkCurriculumPair:
    """
    Zero-leakage cloned-state counterfactual fork trajectory pair on 64x64 16-color grids.

    Both branches originate from an exact clone of `root_frame`:
      - `np.array_equal(frames_a[0], root_frame)` and `np.array_equal(frames_b[0], root_frame)`
      - `np.array_equal(frames_a[0], frames_b[0])`
      - `actions_a[0] != actions_b[0]`
      - `len(actions_a) == len(actions_b) == horizon`
      - `len(frames_a) == len(frames_b) == horizon + 1`
    """

    fork_id: str
    mechanic_family: str
    split: str
    source_tag: str
    root_frame: np.ndarray
    actions_a: List[Any]
    frames_a: List[np.ndarray]
    actions_b: List[Any]
    frames_b: List[np.ndarray]
    horizon: int
    metadata: Dict[str, Any] = field(default_factory=dict)


# ============================================================================
# Cloned-State Fork Curriculum Generator (All 5 Mechanic Families)
# ============================================================================

_FORK_DOMAIN_SALT: int = 0x464F524B  # "FORK"
_CARDINAL_DELTAS: Dict[int, Tuple[int, int]] = {
    1: (-1, 0),  # up
    2: (1, 0),   # down
    3: (0, -1),  # left
    4: (0, 1),   # right
}


def _rects_overlap(
    y0: int, x0: int, h0: int, w0: int,
    y1: int, x1: int, h1: int, w1: int,
) -> bool:
    return not (y0 + h0 <= y1 or y1 + h1 <= y0 or x0 + w0 <= x1 or x1 + w1 <= x0)


def _fork_fluent_conservation(
    rng: np.random.Generator,
    horizon: int,
) -> Tuple[np.ndarray, List[Any], List[np.ndarray], List[Any], List[np.ndarray], Dict[str, Any]]:
    colors = [int(c) for c in rng.choice(NUM_COLORS, size=3, replace=False)]
    bg, c_obj, c_wall = colors[0], colors[1], colors[2]

    h_obj = int(rng.integers(3, 7))
    w_obj = int(rng.integers(3, 7))
    step_mag = int(rng.integers(2, 5))

    wall_on_top = bool(rng.integers(0, 2) == 0)
    wy0 = int(rng.integers(2, 6)) if wall_on_top else int(rng.integers(54, 58))
    wx0 = int(rng.integers(6, 48))
    wh = int(rng.integers(3, 5))
    ww = int(rng.integers(6, 12))

    # Central starting position guarantees all 4 cardinal moves succeed on step 0
    sy0 = int(rng.integers(18, 42 - h_obj))
    sx0 = int(rng.integers(14, 50 - w_obj))

    base = np.full((GRID_HEIGHT, GRID_WIDTH), bg, dtype=np.int32)
    _draw_rect(base, wy0, wx0, wh, ww, c_wall)

    def _render(y: int, x: int) -> np.ndarray:
        fr = base.copy()
        _draw_rect(fr, y, x, h_obj, w_obj, c_obj)
        return fr

    def _step_state(state: Dict[str, int], action: int) -> Dict[str, int]:
        dy, dx = _CARDINAL_DELTAS[action]
        ny = state["y"] + dy * step_mag
        nx = state["x"] + dx * step_mag
        if (
            1 <= ny
            and ny + h_obj <= GRID_HEIGHT - 1
            and 1 <= nx
            and nx + w_obj <= GRID_WIDTH - 1
            and not _rects_overlap(ny, nx, h_obj, w_obj, wy0, wx0, wh, ww)
        ):
            return {"y": ny, "x": nx}
        return {"y": state["y"], "x": state["x"]}

    init_state = {"y": sy0, "x": sx0}
    root_frame = _render(sy0, sx0)

    perm = [int(a) for a in rng.permutation([1, 2, 3, 4])]
    actions_a: List[Any] = [perm[0]] + [int(rng.integers(1, 5)) for _ in range(horizon - 1)]
    actions_b: List[Any] = [perm[1]] + [int(rng.integers(1, 5)) for _ in range(horizon - 1)]

    def _rollout(actions: Sequence[int]) -> List[np.ndarray]:
        st = dict(init_state)  # exact state clone
        frames = [root_frame.copy()]
        for act in actions:
            st = _step_state(st, int(act))
            frames.append(_render(st["y"], st["x"]))
        return frames

    frames_a = _rollout(actions_a)
    frames_b = _rollout(actions_b)
    meta = {
        "bg": bg,
        "c_obj": c_obj,
        "c_wall": c_wall,
        "step_mag": step_mag,
        "conserved_colors": [c_obj, c_wall],
    }
    return root_frame, actions_a, frames_a, actions_b, frames_b, meta


def _fork_fluent_delta(
    rng: np.random.Generator,
    horizon: int,
) -> Tuple[np.ndarray, List[Any], List[np.ndarray], List[Any], List[np.ndarray], Dict[str, Any]]:
    colors = [int(c) for c in rng.choice(NUM_COLORS, size=4, replace=False)]
    bg, c_act, c_ref, c_aux = colors[0], colors[1], colors[2], colors[3]

    active_top = bool(rng.integers(0, 2) == 0)
    ref_y = int(rng.integers(44, 54)) if active_top else int(rng.integers(5, 14))
    ref_x = int(rng.integers(8, 46))
    ref_h = int(rng.integers(4, 7))
    ref_w = int(rng.integers(6, 12))

    # Build a 2D grid of non-overlapping patch slots in the active half (up to 3 rows x 8 cols = 24 slots)
    patch_h = int(rng.integers(3, 5))
    patch_w = int(rng.integers(3, 5))
    gap_y = 2
    gap_x = 2
    n_cols = 8
    n_rows = 3
    band_y0 = int(rng.integers(4, 10)) if active_top else int(rng.integers(34, 40))
    total_w = n_cols * patch_w + (n_cols - 1) * gap_x
    band_x0 = int(rng.integers(4, max(5, GRID_WIDTH - total_w - 4)))

    slots: List[Tuple[int, int, int, int]] = []
    for r in range(n_rows):
        py = band_y0 + r * (patch_h + gap_y)
        if py + patch_h >= GRID_HEIGHT - 1:
            continue
        for c in range(n_cols):
            px = band_x0 + c * (patch_w + gap_x)
            if px + patch_w < GRID_WIDTH - 1:
                slots.append((py, px, patch_h, patch_w))

    # Auxiliary conserved marker placed cleanly inside the reference band away from c_ref
    aux_y = ref_y
    aux_x0 = 4 if ref_x >= 14 else min(GRID_WIDTH - 10, ref_x + ref_w + 3)
    aux_x1 = min(GRID_WIDTH - 5, aux_x0 + 3)

    base = np.full((GRID_HEIGHT, GRID_WIDTH), bg, dtype=np.int32)
    _draw_rect(base, ref_y, ref_x, ref_h, ref_w, c_ref)

    perm = [int(a) for a in rng.permutation([1, 2, 3, 4])]
    a_spawn, a_consume, a_toggle_aux, a_noop = perm[0], perm[1], perm[2], perm[3]

    init_count = min(max(2, len(slots) // 3), len(slots) - 2)
    init_state = {"count": init_count, "aux_pos": 0}

    def _render(st: Dict[str, int]) -> np.ndarray:
        fr = base.copy()
        for k in range(st["count"]):
            py, px, ph, pw = slots[k]
            _draw_rect(fr, py, px, ph, pw, c_act)
        ax = aux_x0 if st["aux_pos"] == 0 else aux_x1
        _draw_rect(fr, aux_y, ax, 3, 3, c_aux)
        return fr

    def _step_state(st: Dict[str, int], action: int) -> Dict[str, int]:
        cnt = st["count"]
        aux_pos = st["aux_pos"]
        if action == a_spawn:
            cnt = min(len(slots), cnt + 1)
        elif action == a_consume:
            cnt = max(0, cnt - 1)
        elif action == a_toggle_aux:
            aux_pos = 1 - aux_pos
        return {"count": cnt, "aux_pos": aux_pos}

    root_frame = _render(init_state)

    # First step strictly diverges: Branch A mutates pixel count, Branch B picks a distinct action
    first_pair = [a_spawn, a_consume] if bool(rng.integers(0, 2) == 0) else [a_consume, a_spawn]
    a0 = first_pair[0]
    b0_choices = [a for a in (a_spawn, a_consume, a_toggle_aux, a_noop) if a != a0]
    b0 = int(b0_choices[int(rng.integers(0, len(b0_choices)))])

    actions_a: List[Any] = [a0] + [int(perm[int(rng.integers(0, 4))]) for _ in range(horizon - 1)]
    actions_b: List[Any] = [b0] + [int(perm[int(rng.integers(0, 4))]) for _ in range(horizon - 1)]

    def _rollout(actions: Sequence[int]) -> List[np.ndarray]:
        st = dict(init_state)  # exact state clone
        frames = [root_frame.copy()]
        for act in actions:
            st = _step_state(st, int(act))
            frames.append(_render(st))
        return frames

    frames_a = _rollout(actions_a)
    frames_b = _rollout(actions_b)
    meta = {
        "bg": bg,
        "c_act": c_act,
        "c_ref": c_ref,
        "a_spawn": a_spawn,
        "a_consume": a_consume,
    }
    return root_frame, actions_a, frames_a, actions_b, frames_b, meta


def _fork_latch_guard(
    rng: np.random.Generator,
    horizon: int,
) -> Tuple[np.ndarray, List[Any], List[np.ndarray], List[Any], List[np.ndarray], Dict[str, Any]]:
    colors = [int(c) for c in rng.choice(NUM_COLORS, size=5, replace=False)]
    bg, c_trig, c_tgt, c_wall, c_aux = colors[0], colors[1], colors[2], colors[3], colors[4]

    is_open_door = bool(rng.integers(0, 2) == 0)

    # Switch in upper-left, spatially disjoint door in lower-right (>=20 cells apart)
    sw_h, sw_w = int(rng.integers(3, 6)), int(rng.integers(3, 6))
    sw_y = int(rng.integers(8, 24))
    sw_x = int(rng.integers(6, 20))
    sw_cy = sw_y + sw_h // 2
    sw_cx = sw_x + sw_w // 2

    door_h, door_w = int(rng.integers(6, 11)), int(rng.integers(3, 5))
    door_y = int(rng.integers(32, 50))
    door_x = int(rng.integers(42, 56))

    # Static wall in lower-left, small local ego/indicator in upper-right
    wall_y = int(rng.integers(44, 54))
    wall_x = int(rng.integers(6, 20))
    wall_h, wall_w = 4, 6

    aux_y = int(rng.integers(6, 14))
    aux_x = int(rng.integers(42, 52))

    use_click = bool(rng.integers(0, 2) == 0)
    perm_actions = [int(a) for a in rng.permutation([1, 2, 3, 4, 5])]
    if use_click:
        act_trigger: Any = (6, sw_cx, sw_cy)
        act_rearm: Any = perm_actions[0]
        act_local: Any = perm_actions[1]
        act_noop: Any = (6, wall_x + 1, wall_y + 1)
    else:
        act_trigger = perm_actions[0]
        act_rearm = perm_actions[1]
        act_local = perm_actions[2]
        act_noop = perm_actions[3]

    action_pool: List[Any] = [act_trigger, act_rearm, act_local, act_noop]
    base = np.full((GRID_HEIGHT, GRID_WIDTH), bg, dtype=np.int32)
    _draw_rect(base, wall_y, wall_x, wall_h, wall_w, c_wall)

    init_state = {"armed": True, "aux_step": 0}

    def _render(st: Dict[str, Any]) -> np.ndarray:
        fr = base.copy()
        if st["armed"]:
            _draw_rect(fr, sw_y, sw_x, sw_h, sw_w, c_trig)
        door_present = bool(st["armed"]) if is_open_door else (not bool(st["armed"]))
        if door_present:
            _draw_rect(fr, door_y, door_x, door_h, door_w, c_tgt)
        # Local ego-coupled indicator moves without affecting the dormant door
        _draw_rect(fr, aux_y, aux_x + (st["aux_step"] % 3) * 3, 3, 3, c_aux)
        return fr

    def _step_state(st: Dict[str, Any], action: Any) -> Dict[str, Any]:
        armed = bool(st["armed"])
        aux_step = int(st["aux_step"])
        if action == act_trigger:
            if armed:
                armed = False
        elif action == act_rearm:
            if not armed:
                armed = True
        elif action == act_local:
            aux_step = (aux_step + 1) % 3
        return {"armed": armed, "aux_step": aux_step}

    root_frame = _render(init_state)

    # Branch A triggers the non-local latch on step 0; Branch B takes a non-trigger action
    b0_pool = [act_rearm, act_local, act_noop]
    b0 = b0_pool[int(rng.integers(0, len(b0_pool)))]
    actions_a: List[Any] = [act_trigger] + [
        action_pool[int(rng.integers(0, len(action_pool)))] for _ in range(horizon - 1)
    ]
    actions_b: List[Any] = [b0] + [
        action_pool[int(rng.integers(0, len(action_pool)))] for _ in range(horizon - 1)
    ]

    def _rollout(actions: Sequence[Any]) -> List[np.ndarray]:
        st = dict(init_state)  # exact state clone
        frames = [root_frame.copy()]
        for act in actions:
            st = _step_state(st, act)
            frames.append(_render(st))
        return frames

    frames_a = _rollout(actions_a)
    frames_b = _rollout(actions_b)
    meta = {
        "bg": bg,
        "c_trig": c_trig,
        "c_tgt": c_tgt,
        "use_click": use_click,
        "act_trigger": act_trigger,
        "is_open_door": is_open_door,
    }
    return root_frame, actions_a, frames_a, actions_b, frames_b, meta


def _fork_cavity_subgoal(
    rng: np.random.Generator,
    horizon: int,
) -> Tuple[np.ndarray, List[Any], List[np.ndarray], List[Any], List[np.ndarray], Dict[str, Any]]:
    colors = [int(c) for c in rng.choice(NUM_COLORS, size=4, replace=False)]
    bg, c_blk, c_frame, c_decoy = colors[0], colors[1], colors[2], colors[3]

    stride = 3
    directions = [(-1, 0, 1), (1, 0, 2), (0, -1, 3), (0, 1, 4)]
    uy, ux, a_dock = directions[int(rng.integers(0, 4))]

    # Cavity center with generous margin for multi-step rollouts in all directions
    gy = int(rng.integers(20, 44))
    gx = int(rng.integers(20, 44))
    decoy_y = 5 if gy > 32 else 58
    decoy_x = 5 if gx > 32 else 58

    base = np.full((GRID_HEIGHT, GRID_WIDTH), bg, dtype=np.int32)
    base[gy - 2 : gy + 3, gx - 2 : gx + 3] = c_frame
    base[gy - 1 : gy + 2, gx - 1 : gx + 2] = bg
    if uy == 1:
        base[gy - 2, gx - 1 : gx + 2] = bg
    elif uy == -1:
        base[gy + 2, gx - 1 : gx + 2] = bg
    elif ux == 1:
        base[gy - 1 : gy + 2, gx - 2] = bg
    else:
        base[gy - 1 : gy + 2, gx + 2] = bg
    _draw_rect(base, decoy_y - 1, decoy_x - 1, 3, 3, c_decoy)

    # Start 1 or 2 strides outside the open cavity mouth so ALL 4 cardinal moves are unobstructed on step 0
    dist_steps = int(rng.integers(1, 3))
    cy0 = gy - dist_steps * stride * uy
    cx0 = gx - dist_steps * stride * ux
    init_state = {"cy": cy0, "cx": cx0}

    def _render(st: Dict[str, int]) -> np.ndarray:
        fr = base.copy()
        cy, cx = st["cy"], st["cx"]
        fr[cy - 1 : cy + 2, cx - 1 : cx + 2] = c_blk
        return fr

    def _step_state(st: Dict[str, int], action: int) -> Dict[str, int]:
        dy, dx = _CARDINAL_DELTAS[action]
        ny = st["cy"] + dy * stride
        nx = st["cx"] + dx * stride
        if 2 <= ny <= GRID_HEIGHT - 3 and 2 <= nx <= GRID_WIDTH - 3:
            patch = base[ny - 1 : ny + 2, nx - 1 : nx + 2]
            if bool(np.all(patch == bg)):
                return {"cy": ny, "cx": nx}
        return {"cy": st["cy"], "cx": st["cx"]}

    root_frame = _render(init_state)

    alt_actions = [a for a in (1, 2, 3, 4) if a != a_dock]
    b0 = int(alt_actions[int(rng.integers(0, len(alt_actions)))])
    actions_a: List[Any] = [a_dock] + [int(rng.integers(1, 5)) for _ in range(horizon - 1)]
    actions_b: List[Any] = [b0] + [int(rng.integers(1, 5)) for _ in range(horizon - 1)]

    def _rollout(actions: Sequence[int]) -> List[np.ndarray]:
        st = dict(init_state)  # exact state clone
        frames = [root_frame.copy()]
        for act in actions:
            st = _step_state(st, int(act))
            frames.append(_render(st))
        return frames

    frames_a = _rollout(actions_a)
    frames_b = _rollout(actions_b)
    meta = {
        "bg": bg,
        "c_blk": c_blk,
        "c_frame": c_frame,
        "cavity_center": (gy, gx),
        "a_dock": a_dock,
    }
    return root_frame, actions_a, frames_a, actions_b, frames_b, meta


def _fork_spatial_focus_hud(
    rng: np.random.Generator,
    horizon: int,
) -> Tuple[np.ndarray, List[Any], List[np.ndarray], List[Any], List[np.ndarray], Dict[str, Any]]:
    colors = [int(c) for c in rng.choice(NUM_COLORS, size=4, replace=False)]
    bg, c_act, c_hud, c_clutter = colors[0], colors[1], colors[2], colors[3]

    hud_on_top = bool(rng.integers(0, 2) == 0)
    hy0, hy1 = (1, 4) if hud_on_top else (59, 62)
    hx0 = 6
    n_segs = max(5, horizon + 2)
    seg_w = max(2, 50 // n_segs)

    active_left = bool(rng.integers(0, 2) == 0)
    ay0 = int(rng.integers(12, 30))
    ay1 = ay0 + 19  # height 20
    ax0 = int(rng.integers(6, 12)) if active_left else int(rng.integers(36, 42))
    ax1 = ax0 + 19  # width 20

    cy0 = int(rng.integers(14, 38))
    cx0 = int(rng.integers(38, 48)) if active_left else int(rng.integers(6, 16))

    base = np.full((GRID_HEIGHT, GRID_WIDTH), bg, dtype=np.int32)
    _draw_rect(base, cy0 + 1, cx0 + 1, 3, 3, c_clutter)
    _draw_rect(base, cy0 + 6, cx0 + 6, 3, 3, c_clutter)

    step_mag = 3
    # Start near center of active zone so all 4 cardinal moves stay strictly inside [ay0..ay1, ax0..ax1]
    actor_y0 = ay0 + 8
    actor_x0 = ax0 + 8
    init_state = {"y": actor_y0, "x": actor_x0, "segs_left": n_segs}

    def _render(st: Dict[str, int]) -> np.ndarray:
        fr = base.copy()
        if st["segs_left"] > 0:
            _draw_rect(fr, hy0, hx0, hy1 - hy0 + 1, st["segs_left"] * seg_w, c_hud)
        _draw_rect(fr, st["y"], st["x"], 3, 3, c_act)
        return fr

    def _step_state(st: Dict[str, int], action: int) -> Dict[str, int]:
        dy, dx = _CARDINAL_DELTAS[action]
        ny = st["y"] + dy * step_mag
        nx = st["x"] + dx * step_mag
        if not (ay0 <= ny and ny + 3 <= ay1 + 1 and ax0 <= nx and nx + 3 <= ax1 + 1):
            ny, nx = st["y"], st["x"]
        # Exogenous HUD countdown ticks identically on BOTH branches (shared additive confound)
        return {"y": ny, "x": nx, "segs_left": max(0, st["segs_left"] - 1)}

    root_frame = _render(init_state)

    perm = [int(a) for a in rng.permutation([1, 2, 3, 4])]
    actions_a: List[Any] = [perm[0]] + [int(rng.integers(1, 5)) for _ in range(horizon - 1)]
    actions_b: List[Any] = [perm[1]] + [int(rng.integers(1, 5)) for _ in range(horizon - 1)]

    def _rollout(actions: Sequence[int]) -> List[np.ndarray]:
        st = dict(init_state)  # exact state clone
        frames = [root_frame.copy()]
        for act in actions:
            st = _step_state(st, int(act))
            frames.append(_render(st))
        return frames

    frames_a = _rollout(actions_a)
    frames_b = _rollout(actions_b)
    meta = {
        "bg": bg,
        "c_act": c_act,
        "c_hud": c_hud,
        "active_bbox": (ay0, ax0, ay1, ax1),
        "hud_bbox": (hy0, hx0, hy1, hx0 + n_segs * seg_w - 1),
    }
    return root_frame, actions_a, frames_a, actions_b, frames_b, meta


_FORK_FAMILY_DISPATCH = {
    "fluent_conservation": _fork_fluent_conservation,
    "fluent_delta": _fork_fluent_delta,
    "latch_guard": _fork_latch_guard,
    "cavity_subgoal": _fork_cavity_subgoal,
    "spatial_focus_hud": _fork_spatial_focus_hud,
}


def generate_fork_curriculum(
    n_forks: int = 4096,
    horizon: int = 4,
    seed: int = 2026,
    split: str = "train",
    *,
    families: Optional[Sequence[str]] = None,
) -> List[ForkCurriculumPair]:
    """
    Generates `n_forks` zero-leakage cloned-state counterfactual fork pairs across all 5
    synthetic 64x64 16-color grid-POMDP mechanic families (`fluent_conservation`,
    `fluent_delta`, `latch_guard`, `cavity_subgoal`, `spatial_focus_hud`).

    Each `ForkCurriculumPair` clones an exact initial 64x64 16-color synthetic grid state
    (`root_frame`) and rolls out TWO distinct action trajectories `(actions_a, frames_a)`
    and `(actions_b, frames_b)` of length `horizon` from that exact root state, strictly
    verifying:
      - `np.array_equal(frames_a[0], frames_b[0])`
      - `np.array_equal(frames_a[0], root_frame)`
      - `actions_a[0] != actions_b[0]`
      - `_validate_split_and_source_tag(split)` (zero ARC-AGI-3 game IDs or eval/test leakage).
    """
    norm_split = str(split).strip().lower()
    source_tag = _validate_split_and_source_tag(norm_split)

    n = int(n_forks)
    if n < 0:
        raise ValueError(f"n_forks must be >= 0, got {n_forks}.")
    h = int(horizon)
    if h < 1:
        raise ValueError(f"horizon must be >= 1, got {horizon}.")

    selected = tuple(MECHANIC_FAMILIES if families is None else families)
    if not selected:
        raise ValueError("families must be a non-empty sequence.")
    for fam in selected:
        if fam not in _FORK_FAMILY_DISPATCH:
            raise ValueError(
                f"Unknown mechanic_family '{fam}'. Expected one of {MECHANIC_FAMILIES}."
            )

    if n == 0:
        return []

    split_salt = 0 if norm_split == "train" else VAL_SEED_OFFSET
    pairs: List[ForkCurriculumPair] = []

    for idx in range(n):
        fam = selected[idx % len(selected)]
        ss = np.random.SeedSequence([int(seed), split_salt, _FORK_DOMAIN_SALT, int(idx)])
        rng = np.random.default_rng(ss)

        root_frame, actions_a, frames_a, actions_b, frames_b, meta = _FORK_FAMILY_DISPATCH[fam](
            rng, h
        )

        # Strict cloned-state & action-divergence assertions
        if not (
            np.array_equal(frames_a[0], frames_b[0])
            and np.array_equal(frames_a[0], root_frame)
        ):
            raise RuntimeError(
                f"[{fam} #{idx}] Cloned-state invariant violated: initial fork frames diverged."
            )
        if actions_a[0] == actions_b[0]:
            raise RuntimeError(
                f"[{fam} #{idx}] Fork divergence invariant violated: actions_a[0] == actions_b[0] == {actions_a[0]!r}."
            )
        if len(actions_a) != h or len(actions_b) != h or len(frames_a) != h + 1 or len(frames_b) != h + 1:
            raise RuntimeError(
                f"[{fam} #{idx}] Fork horizon mismatch: expected horizon={h}, "
                f"got actions=({len(actions_a)}, {len(actions_b)}), frames=({len(frames_a)}, {len(frames_b)})."
            )

        fork_id = f"syn_fork_{norm_split}_{fam}_{idx:05d}"
        pairs.append(
            ForkCurriculumPair(
                fork_id=fork_id,
                mechanic_family=fam,
                split=norm_split,
                source_tag=source_tag,
                root_frame=root_frame,
                actions_a=actions_a,
                frames_a=frames_a,
                actions_b=actions_b,
                frames_b=frames_b,
                horizon=h,
                metadata=meta,
            )
        )

    return pairs


# ============================================================================
# Zero-Leakage Executable Goal-DSL Curriculum (All 6 `@goal_*` Primitives)
# ============================================================================

_GOAL_DOMAIN_SALT: int = 0x474F414C  # "GOAL"


def _infer_episode_moved_colors(
    frames: Sequence[np.ndarray],
    transitions: Sequence[ObservedTransition],
) -> Set[int]:
    if not frames:
        return set()
    bg_color = int(np.argmax(np.bincount(frames[0].ravel(), minlength=NUM_COLORS)))
    moved: Set[int] = set()
    for tr in transitions:
        if tr.reset_occurred:
            continue
        pf, nf = tr.prev_frame, tr.next_frame
        if pf is not None and nf is not None and pf.shape == nf.shape:
            diff = pf != nf
            if np.any(diff):
                for c in np.unique(pf[diff]):
                    if int(c) != bg_color:
                        moved.add(int(c))
                for c in np.unique(nf[diff]):
                    if int(c) != bg_color:
                        moved.add(int(c))
    return moved


def _build_goal_episode_briefing(
    *,
    current_frame: np.ndarray,
    frames: Sequence[np.ndarray],
    transitions: Sequence[ObservedTransition],
    candidate_actions: Sequence[Tuple[float, Any]],
    prior_win_summaries: Sequence[Any],
    clock_ratio: float = 0.20,
    ontology_error: float = 0.45,
    max_tokens: int = 380,
    ego_colors: Optional[Iterable[int]] = None,
    moved_colors: Optional[Iterable[int]] = None,
    level_init_frame: Optional[np.ndarray] = None,
) -> str:
    components = extract_grid_components(current_frame, max_components=8)
    eff_moved = set(int(c) for c in moved_colors) if moved_colors is not None else _infer_episode_moved_colors(frames, transitions)
    roles_ref = level_init_frame if level_init_frame is not None else (frames[0] if frames else current_frame)
    topo_hud = format_topological_hud(
        current_frame,
        ego_colors=ego_colors,
        moved_colors=eff_moved if eff_moved else None,
        roles_reference_frame=roles_ref,
    )
    state_summary = {
        "level": 2,
        "step": len(transitions),
        "state_hash": transitions[-1].next_hash if transitions else _hash_grid(current_frame),
        "components": components,
        "topo_hud": topo_hud,
        "level_init_frame": roles_ref,
        "phi_topo": 0.50,
        "e_target": 0.35,
        "ontology_error": float(ontology_error),
        "steps_since_progress": 0,
        "clock_ratio": float(clock_ratio),
    }
    invariants = _compute_invariants_summary(frames, transitions)
    return build_measured_guessed_briefing(
        state_summary=state_summary,
        recent_transitions=transitions,
        invariants=invariants,
        candidate_actions=candidate_actions,
        max_tokens=max_tokens,
        prior_win_summaries=list(prior_win_summaries),
        goal_dsl_mode=True,
        grid_nope=current_frame,
    )


def _goal_ep_clear(
    rng: np.random.Generator,
) -> Tuple[List[np.ndarray], List[ObservedTransition], List[Tuple[float, Any]], List[str], List[str], Tuple[int, ...], Any]:
    colors = [int(c) for c in rng.choice(NUM_COLORS, size=4, replace=False)]
    bg, c_tgt, c_decoy, c_wall = colors[0], colors[1], colors[2], colors[3]
    use_click = bool(rng.integers(0, 2) == 0)
    a_act = int(rng.integers(1, 5))

    base = np.full((GRID_HEIGHT, GRID_WIDTH), bg, dtype=np.int32)
    wall_y, wall_x = int(rng.integers(4, 12)), int(rng.integers(44, 54))
    dec_y, dec_x = int(rng.integers(46, 56)), int(rng.integers(6, 18))
    _draw_rect(base, wall_y, wall_x, 4, 6, c_wall)
    _draw_rect(base, dec_y, dec_x, 3, 3, c_decoy)

    strip_y = int(rng.integers(18, 38))
    strip_x = int(rng.integers(8, 30))
    patches = [(strip_y, strip_x + k * 7, 3, 3) for k in range(3)]

    frames: List[np.ndarray] = []
    for t in range(4):
        fr = base.copy()
        for py, px, ph, pw in patches[t:]:
            _draw_rect(fr, py, px, ph, pw, c_tgt)
        frames.append(fr)

    step_actions: List[Any] = [
        (6, patches[t][1] + 1, patches[t][0] + 1) if use_click else a_act
        for t in range(3)
    ]
    transitions = [
        _make_observed_transition(
            frames[t],
            frames[t + 1],
            step_actions[t],
            context_tag="clear_target",
            outcome_tag="level_up" if t == 2 else "delta_neg",
            level_advanced=(t == 2),
        )
        for t in range(3)
    ]
    if use_click:
        cands: List[Tuple[float, Any]] = [
            (0.60, step_actions[2]),
            (0.20, (6, dec_x + 1, dec_y + 1)),
            (0.12, (6, wall_x + 2, wall_y + 2)),
            (0.08, a_act),
        ]
    else:
        alt = [a for a in (1, 2, 3, 4) if a != a_act]
        cands = [(0.60, a_act), (0.20, alt[0]), (0.12, alt[1]), (0.08, alt[2])]
    positives = [f"@goal_clear(color={c_tgt})"]
    hard_negatives = [
        f"@goal_clear(color={c_decoy})",
        f"@goal_clear(color={c_wall})",
        f"@goal_clear(color={bg})",
    ]
    return frames, transitions, cands, positives, hard_negatives, (), step_actions[-1]


def _goal_ep_contact(
    rng: np.random.Generator,
) -> Tuple[List[np.ndarray], List[ObservedTransition], List[Tuple[float, Any]], List[str], List[str], Tuple[int, ...], Any]:
    colors = [int(c) for c in rng.choice(NUM_COLORS, size=4, replace=False)]
    bg, c_ego, c_beacon, c_decoy = colors[0], colors[1], colors[2], colors[3]

    # (dy, dx, action_id): 1=up, 2=down, 3=left, 4=right
    directions = [(-1, 0, 1), (1, 0, 2), (0, -1, 3), (0, 1, 4)]
    uy, ux, a_move = directions[int(rng.integers(0, 4))]
    stride = 3

    # Place 3x3 beacon near center; ego starts 3 strides away and docks flush against beacon on step 3
    by = int(rng.integers(24, 40))
    bx = int(rng.integers(24, 40))
    fy = by - 3 * uy
    fx = bx - 3 * ux
    sy = fy - 3 * stride * uy
    sx = fx - 3 * stride * ux

    # 4x4 decoy placed behind ego's starting point so beacon (9 px) < decoy (16 px) cleanly
    dy_dec = max(2, min(GRID_HEIGHT - 7, sy - 6 * uy))
    dx_dec = max(2, min(GRID_WIDTH - 7, sx - 6 * ux))
    if _rects_overlap(dy_dec, dx_dec, 4, 4, sy, sx, 3, 3):
        dy_dec = 2 if uy >= 0 else GRID_HEIGHT - 6
        dx_dec = 2 if ux >= 0 else GRID_WIDTH - 6

    base = np.full((GRID_HEIGHT, GRID_WIDTH), bg, dtype=np.int32)
    _draw_rect(base, by, bx, 3, 3, c_beacon)
    _draw_rect(base, dy_dec, dx_dec, 4, 4, c_decoy)

    frames: List[np.ndarray] = []
    for t in range(4):
        fr = base.copy()
        _draw_rect(fr, sy + t * stride * uy, sx + t * stride * ux, 3, 3, c_ego)
        frames.append(fr)

    transitions = [
        _make_observed_transition(
            frames[t],
            frames[t + 1],
            a_move,
            context_tag="approach_contact",
            outcome_tag="level_up" if t == 2 else "moved",
            level_advanced=(t == 2),
        )
        for t in range(3)
    ]
    alt = [a for a in (1, 2, 3, 4) if a != a_move]
    cands = [(0.62, a_move), (0.16, alt[0]), (0.12, alt[1]), (0.10, alt[2])]
    ca, cb = min(c_ego, c_beacon), max(c_ego, c_beacon)
    positives = [f"@goal_contact(color_a={ca}, color_b={cb})"]
    hard_negatives = [
        f"@goal_contact(color_a={c_ego}, color_b={c_decoy})",
        f"@goal_contact(color_a={c_beacon}, color_b={c_decoy})",
        f"@goal_clear(color={c_ego})",
    ]
    return frames, transitions, cands, positives, hard_negatives, (c_ego,), a_move


def _goal_ep_match_color_count(
    rng: np.random.Generator,
) -> Tuple[List[np.ndarray], List[ObservedTransition], List[Tuple[float, Any]], List[str], List[str], Tuple[int, ...], Any]:
    colors = [int(c) for c in rng.choice(NUM_COLORS, size=4, replace=False)]
    bg, c_paint, c_ref, c_decoy = colors[0], colors[1], colors[2], colors[3]
    use_click = bool(rng.integers(0, 2) == 0)
    a_act = int(rng.integers(1, 5))

    base = np.full((GRID_HEIGHT, GRID_WIDTH), bg, dtype=np.int32)
    ref_y = int(rng.integers(6, 15))
    ref_x0 = int(rng.integers(6, 40))
    # Draw c_ref as a 2x2 grid of 3x3 blocks (36 px, bbox 9x9) so its shape is strictly NOT
    # D4-equivalent to c_paint's horizontal 4x(3x3) strip (36 px, bbox 3x21).
    for ry_k in range(2):
        for rx_k in range(2):
            _draw_rect(base, ref_y + ry_k * 6, ref_x0 + rx_k * 6, 3, 3, c_ref)
    dec_y, dec_x = int(rng.integers(48, 56)), int(rng.integers(44, 56))
    _draw_rect(base, dec_y, dec_x, 3, 3, c_decoy)

    act_y = int(rng.integers(28, 38))
    act_x0 = int(rng.integers(6, 26))
    slots = [(act_y, act_x0 + k * 6, 3, 3) for k in range(4)]

    frames: List[np.ndarray] = []
    for t in range(4):
        fr = base.copy()
        for py, px, ph, pw in slots[: t + 1]:
            _draw_rect(fr, py, px, ph, pw, c_paint)
        frames.append(fr)

    step_actions: List[Any] = [
        (6, slots[t + 1][1] + 1, slots[t + 1][0] + 1) if use_click else a_act
        for t in range(3)
    ]
    transitions = [
        _make_observed_transition(
            frames[t],
            frames[t + 1],
            step_actions[t],
            context_tag="match_count_spawn",
            outcome_tag="level_up" if t == 2 else "delta_pos",
            level_advanced=(t == 2),
        )
        for t in range(3)
    ]
    if use_click:
        cands: List[Tuple[float, Any]] = [
            (0.58, step_actions[2]),
            (0.18, (6, ref_x0 + 1, ref_y + 1)),
            (0.14, (6, dec_x + 1, dec_y + 1)),
            (0.10, a_act),
        ]
    else:
        alt = [a for a in (1, 2, 3, 4) if a != a_act]
        cands = [(0.58, a_act), (0.18, alt[0]), (0.14, alt[1]), (0.10, alt[2])]
    ca, cb = min(c_paint, c_ref), max(c_paint, c_ref)
    positives = [f"@goal_match_color_count(color_a={ca}, color_b={cb})"]
    hard_negatives = [
        f"@goal_match_color_count(color_a={c_paint}, color_b={c_decoy})",
        f"@goal_match_color_count(color_a={c_ref}, color_b={c_decoy})",
        f"@goal_match_pattern(color_a={c_paint}, color_b={c_ref})",
        f"@goal_clear(color={c_paint})",
    ]
    return frames, transitions, cands, positives, hard_negatives, (), step_actions[-1]


def _goal_ep_merge(
    rng: np.random.Generator,
) -> Tuple[List[np.ndarray], List[ObservedTransition], List[Tuple[float, Any]], List[str], List[str], Tuple[int, ...], Any]:
    colors = [int(c) for c in rng.choice(NUM_COLORS, size=5, replace=False)]
    bg, c_frag, c_decoy_2cc, c_decoy_3cc, c_wall = colors[0], colors[1], colors[2], colors[3], colors[4]

    horiz = bool(rng.integers(0, 2) == 0)
    three_frag_bridge = bool(rng.integers(0, 2) == 0)
    a_move = 4 if horiz else 2
    stride = 3

    base = np.full((GRID_HEIGHT, GRID_WIDTH), bg, dtype=np.int32)
    # Multi-fragment static distractors: 2-component decoy + 3-component decoy + 1-component wall
    _draw_rect(base, 4, 4, 3, 3, c_decoy_2cc)
    _draw_rect(base, 4, 14, 3, 3, c_decoy_2cc)
    _draw_rect(base, 52, 4, 2, 2, c_decoy_3cc)
    _draw_rect(base, 52, 12, 2, 2, c_decoy_3cc)
    _draw_rect(base, 52, 20, 2, 2, c_decoy_3cc)
    _draw_rect(base, 54, 46, 4, 8, c_wall)

    if three_frag_bridge:
        if horiz:
            y0 = int(rng.integers(24, 39))
            gap_x = int(rng.integers(32, 49))
            start_x = gap_x - 3 * stride
            _draw_rect(base, y0 - 3, gap_x, 3, 3, c_frag)
            _draw_rect(base, y0 + 3, gap_x, 3, 3, c_frag)
            frames = []
            for t in range(4):
                fr = base.copy()
                _draw_rect(fr, y0, start_x + t * stride, 3, 3, c_frag)
                frames.append(fr)
        else:
            x0 = int(rng.integers(24, 41))
            gap_y = int(rng.integers(32, 45))
            start_y = gap_y - 3 * stride
            _draw_rect(base, gap_y, x0 - 3, 3, 3, c_frag)
            _draw_rect(base, gap_y, x0 + 3, 3, 3, c_frag)
            frames = []
            for t in range(4):
                fr = base.copy()
                _draw_rect(fr, start_y + t * stride, x0, 3, 3, c_frag)
                frames.append(fr)
    else:
        if horiz:
            y0 = int(rng.integers(20, 42))
            anchor_x = int(rng.integers(32, 48))
            start_x = anchor_x - 3 - 3 * stride
            _draw_rect(base, y0, anchor_x, 3, 3, c_frag)
            frames = []
            for t in range(4):
                fr = base.copy()
                _draw_rect(fr, y0, start_x + t * stride, 3, 3, c_frag)
                frames.append(fr)
        else:
            x0 = int(rng.integers(20, 42))
            anchor_y = int(rng.integers(32, 46))
            start_y = anchor_y - 3 - 3 * stride
            _draw_rect(base, anchor_y, x0, 3, 3, c_frag)
            frames = []
            for t in range(4):
                fr = base.copy()
                _draw_rect(fr, start_y + t * stride, x0, 3, 3, c_frag)
                frames.append(fr)

    transitions = [
        _make_observed_transition(
            frames[t],
            frames[t + 1],
            a_move,
            context_tag="merge_components",
            outcome_tag="level_up" if t == 2 else "moved",
            level_advanced=(t == 2),
        )
        for t in range(3)
    ]
    alt = [a for a in (1, 2, 3, 4) if a != a_move]
    cands = [(0.60, a_move), (0.18, alt[0]), (0.12, alt[1]), (0.10, alt[2])]
    positives = [f"@goal_merge(color={c_frag})"]
    hard_negatives = [
        f"@goal_merge(color={c_decoy_2cc})",
        f"@goal_merge(color={c_decoy_3cc})",
        f"@goal_clear(color={c_frag})",
        f"@goal_merge(color={bg})",
    ]
    return frames, transitions, cands, positives, hard_negatives, (), a_move


def _goal_ep_align_bbox(
    rng: np.random.Generator,
) -> Tuple[List[np.ndarray], List[ObservedTransition], List[Tuple[float, Any]], List[str], List[str], Tuple[int, ...], Any]:
    colors = [int(c) for c in rng.choice(NUM_COLORS, size=5, replace=False)]
    bg, c_piece, c_frame, c_decoy_frame, c_decoy_block = (
        colors[0],
        colors[1],
        colors[2],
        colors[3],
        colors[4],
    )

    directions = [(-1, 0, 1), (1, 0, 2), (0, -1, 3), (0, 1, 4)]
    uy, ux, a_move = directions[int(rng.integers(0, 4))]
    # 3x3 cross (±1) + 3x3 4-corner pins (±1) with stride=5 guarantees GAPS >= 3 at t=2 (frames[-2])!
    stride = 5

    gy = int(rng.integers(26, 38))
    gx = int(rng.integers(26, 38))
    sy = gy - 3 * stride * uy
    sx = gx - 3 * stride * ux

    # Decoy hollow frame (6 px vs target 4 px -> target frame is strictly rarest/immobile_target)
    # placed behind start so piece moves strictly AWAY from decoy frame
    dy_dec = max(4, min(GRID_HEIGHT - 5, sy - 6 * uy))
    dx_dec = max(4, min(GRID_WIDTH - 5, sx - 6 * ux))
    if abs(dy_dec - sy) < 5 and abs(dx_dec - sx) < 5:
        dy_dec = 4 if uy >= 0 else GRID_HEIGHT - 5
        dx_dec = 4 if ux >= 0 else GRID_WIDTH - 5

    # Additional static 3x3 decoy block placed in a guaranteed disjoint far corner
    blk_y = 3 if (gy > 20 and dy_dec > 10 and sy > 10) else 57
    blk_x = 3 if (gx > 20 and dx_dec > 10 and sx > 10) else 57

    base = np.full((GRID_HEIGHT, GRID_WIDTH), bg, dtype=np.int32)
    # Target 4-corner 1x1 pins forming 3x3 bbox [gy-1..gy+1, gx-1..gx+1] (4 px, b0=4, disjoint from cross)
    for oy in (-1, 1):
        for ox in (-1, 1):
            base[gy + oy, gx + ox] = c_frame
    # Decoy hollow pin frame (6 px, b0=6) forming a competing bbox behind start
    for oy in (-1, 1):
        for ox in (-1, 1):
            base[dy_dec + oy, dx_dec + ox] = c_decoy_frame
    base[dy_dec - 2, dx_dec] = c_decoy_frame
    base[dy_dec + 2, dx_dec] = c_decoy_frame
    _draw_rect(base, blk_y, blk_x, 3, 3, c_decoy_block)

    def _draw_cross(fr: np.ndarray, cy: int, cx: int) -> None:
        fr[cy - 1 : cy + 2, cx] = c_piece
        fr[cy, cx - 1 : cx + 2] = c_piece

    frames: List[np.ndarray] = []
    for t in range(4):
        fr = base.copy()
        _draw_cross(fr, sy + t * stride * uy, sx + t * stride * ux)
        frames.append(fr)

    transitions = [
        _make_observed_transition(
            frames[t],
            frames[t + 1],
            a_move,
            context_tag="align_bbox",
            outcome_tag="level_up" if t == 2 else "moved",
            level_advanced=(t == 2),
        )
        for t in range(3)
    ]
    alt = [a for a in (1, 2, 3, 4) if a != a_move]
    cands = [(0.62, a_move), (0.16, alt[0]), (0.12, alt[1]), (0.10, alt[2])]
    ca, cb = min(c_piece, c_frame), max(c_piece, c_frame)
    positives = [f"@goal_align_bbox(color_a={ca}, color_b={cb})"]
    hard_negatives = [
        f"@goal_align_bbox(color_a={c_piece}, color_b={c_decoy_frame})",
        f"@goal_align_bbox(color_a={c_frame}, color_b={c_decoy_frame})",
        f"@goal_clear(color={c_piece})",
    ]
    return frames, transitions, cands, positives, hard_negatives, (c_piece,), a_move


def _goal_ep_sequence(
    rng: np.random.Generator,
) -> Tuple[List[np.ndarray], List[ObservedTransition], List[Tuple[float, Any]], List[str], List[str], Tuple[int, ...], Any]:
    colors = [int(c) for c in rng.choice(NUM_COLORS, size=5, replace=False)]
    bg, c_first, c_second, c_grow, c_wall = colors[0], colors[1], colors[2], colors[3], colors[4]
    use_click = bool(rng.integers(0, 2) == 0)
    a_act = int(rng.integers(1, 5))

    base = np.full((GRID_HEIGHT, GRID_WIDTH), bg, dtype=np.int32)
    _draw_rect(base, 4, 48, 4, 6, c_wall)  # 24 px static wall

    # Distinct structural roles on frames[0]:
    #   c_first:  2 blocks of 2x2 (8 px, b0=2) -> rarest_non_ego
    #   c_second: 3 blocks of 2x2 (12 px, b0=3) -> multi_component
    #   c_grow:   4x4 seed (16 px) growing by +3x3/step -> fails @goal_clear/@goal_sequence
    y1 = int(rng.integers(12, 22))
    y2 = int(rng.integers(28, 38))
    yg = int(rng.integers(46, 54))
    x0 = int(rng.integers(8, 22))
    first_slots = [(y1, x0, 2, 2), (y1, x0 + 6, 2, 2)]
    second_slots = [(y2, x0, 2, 2), (y2, x0 + 6, 2, 2), (y2, x0 + 12, 2, 2)]
    grow_slots = [(yg, x0, 4, 4)] + [(yg, x0 + 6 + k * 5, 3, 3) for k in range(4)]

    # Clear c_first on steps 0..1 (2->1->0), then clear c_second on steps 2..3 (3->1->0)
    schedule = [(2, 3, 1), (1, 3, 2), (0, 3, 3), (0, 1, 4), (0, 0, 5)]
    frames: List[np.ndarray] = []
    for n1, n2, ng in schedule:
        fr = base.copy()
        for py, px, ph, pw in first_slots[:n1]:
            _draw_rect(fr, py, px, ph, pw, c_first)
        for py, px, ph, pw in second_slots[:n2]:
            _draw_rect(fr, py, px, ph, pw, c_second)
        for py, px, ph, pw in grow_slots[:ng]:
            _draw_rect(fr, py, px, ph, pw, c_grow)
        frames.append(fr)

    click_targets = [
        (6, first_slots[1][1], first_slots[1][0]),
        (6, first_slots[0][1], first_slots[0][0]),
        (6, second_slots[2][1], second_slots[2][0]),
        (6, second_slots[0][1], second_slots[0][0]),
    ]
    step_actions: List[Any] = [click_targets[t] if use_click else a_act for t in range(4)]
    transitions = [
        _make_observed_transition(
            frames[t],
            frames[t + 1],
            step_actions[t],
            context_tag="clear_first" if t < 2 else "clear_second",
            outcome_tag="level_up" if t == 3 else "delta_neg",
            level_advanced=(t == 3),
        )
        for t in range(4)
    ]
    if use_click:
        cands: List[Tuple[float, Any]] = [
            (0.60, step_actions[3]),
            (0.16, (6, grow_slots[0][1] + 1, grow_slots[0][0] + 1)),
            (0.14, (6, 50, 6)),
            (0.10, a_act),
        ]
    else:
        alt = [a for a in (1, 2, 3, 4) if a != a_act]
        cands = [(0.60, a_act), (0.16, alt[0]), (0.14, alt[1]), (0.10, alt[2])]
    positives = [f"@goal_sequence(first_color={c_first}, then_color={c_second})"]
    hard_negatives = [
        f"@goal_sequence(first_color={c_grow}, then_color={c_wall})",
        f"@goal_clear(color={c_grow})",
        f"@goal_clear(color={c_wall})",
    ]
    return frames, transitions, cands, positives, hard_negatives, (), step_actions[-1]


_ASYM_POLYOMINO_TEMPLATES: Tuple[Tuple[Tuple[int, int], ...], ...] = (
    ((0, 1), (0, 2), (1, 0), (1, 1), (2, 1)),                                    # 5-px F
    ((0, 0), (1, 0), (2, 0), (3, 0), (3, 1)),                                    # 5-px L
    ((0, 0), (0, 1), (1, 1), (2, 1), (2, 2)),                                    # 5-px Z
    ((0, 0), (0, 1), (0, 2), (1, 1), (2, 1), (2, 2)),                            # 6-px T-hook
    ((0, 0), (1, 0), (2, 0), (2, 1), (2, 2), (3, 2)),                            # 6-px stepped L
    ((0, 0), (0, 1), (1, 0), (2, 0), (3, 0), (3, 1), (3, 2)),                    # 7-px L-claw
    ((0, 0), (0, 1), (0, 2), (1, 1), (2, 1), (2, 2), (2, 3)),                    # 7-px Z-hook
    ((0, 0), (0, 1), (0, 2), (0, 3), (1, 1), (2, 1), (2, 2), (3, 2)),            # 8-px T-branch
    ((0, 0), (0, 1), (0, 2), (1, 0), (2, 0), (2, 1), (2, 2), (3, 2), (3, 3)),    # 9-px S-hook
)


def _is_4_connected_cells(cells: Set[Tuple[int, int]]) -> bool:
    if not cells:
        return False
    start = next(iter(cells))
    visited = {start}
    stack = [start]
    while stack:
        cy, cx = stack.pop()
        for dy, dx in ((-1, 0), (1, 0), (0, -1), (0, 1)):
            nb = (cy + dy, cx + dx)
            if nb in cells and nb not in visited:
                visited.add(nb)
                stack.append(nb)
    return len(visited) == len(cells)


def _cells_to_tight_mask(cells: Iterable[Tuple[int, int]]) -> np.ndarray:
    pts = list(cells)
    ys = [p[0] for p in pts]
    xs = [p[1] for p in pts]
    y0, y1 = min(ys), max(ys)
    x0, x1 = min(xs), max(xs)
    mask = np.zeros((y1 - y0 + 1, x1 - x0 + 1), dtype=bool)
    for py, px in pts:
        mask[py - y0, px - x0] = True
    return mask


def _d4_mask_mismatch_distance(ref_mask: np.ndarray, work_mask: np.ndarray) -> float:
    ha, wa = ref_mask.shape
    flipped = np.fliplr(work_mask)
    best = float("inf")
    for k in range(4):
        for t_mb in (np.rot90(work_mask, k), np.rot90(flipped, k)):
            hb, wb = t_mb.shape
            mh = max(ha, hb)
            mw = max(wa, wb)
            pa = np.zeros((mh, mw), dtype=bool)
            pb = np.zeros((mh, mw), dtype=bool)
            pa[:ha, :wa] = ref_mask
            pb[:hb, :wb] = t_mb
            inter = int(np.count_nonzero(pa & pb))
            union = int(np.count_nonzero(pa | pb))
            if inter == union:
                return 0.0
            d_val = (1.0 - float(inter) / float(max(1, union))) * float(max(1, union))
            if d_val < best:
                best = d_val
    return float(best)


def _goal_ep_match_pattern(
    rng: np.random.Generator,
) -> Tuple[List[np.ndarray], List[ObservedTransition], List[Tuple[float, Any]], List[str], List[str], Tuple[int, ...], Any]:
    colors = [int(c) for c in rng.choice(NUM_COLORS, size=5, replace=False)]
    bg, c_ref, c_work, c_decoy1, c_decoy2 = colors[0], colors[1], colors[2], colors[3], colors[4]
    use_click = bool(rng.integers(0, 2) == 0)
    a_act = int(rng.integers(1, 5))

    template = _ASYM_POLYOMINO_TEMPLATES[int(rng.integers(0, len(_ASYM_POLYOMINO_TEMPLATES)))]
    ref_mask = _cells_to_tight_mask(template)

    # Apply random D4 dihedral transform for the workspace target pattern
    d4_k = int(rng.integers(0, 4))
    d4_flip = bool(rng.integers(0, 2) == 0)
    target_work_mask = np.rot90(np.fliplr(ref_mask) if d4_flip else ref_mask, d4_k)
    tw_h, tw_w = target_work_mask.shape

    # Embed target_work_mask inside an 8x8 local workspace box at offset (2, 2)
    box_size = 8
    off_y = (box_size - tw_h) // 2
    off_x = (box_size - tw_w) // 2
    target_cells: Set[Tuple[int, int]] = {
        (int(y) + off_y, int(x) + off_x)
        for y, x in zip(*np.nonzero(target_work_mask))
    }

    # Construct 3 single-pixel connected rearrangements backwards from target_cells
    # preserving exact pixel count and single 4-connected component (b0 == 1) on every frame.
    rev_states: List[Set[Tuple[int, int]]] = [set(target_cells)]
    rev_clicks: List[Tuple[int, int]] = []
    seen_frozen: Set[frozenset] = {frozenset(target_cells)}
    cur_cells = set(target_cells)
    cur_dist = 0.0

    for _step in range(3):
        cand_strict: List[Tuple[float, Tuple[int, int], Tuple[int, int], Set[Tuple[int, int]]]] = []
        cand_fallback: List[Tuple[float, Tuple[int, int], Tuple[int, int], Set[Tuple[int, int]]]] = []
        cur_list = sorted(cur_cells)
        for rem in cur_list:
            reduced = cur_cells - {rem}
            if not _is_4_connected_cells(reduced):
                continue
            adj_empty: Set[Tuple[int, int]] = set()
            for cy, cx in reduced:
                for dy, dx in ((-1, 0), (1, 0), (0, -1), (0, 1)):
                    ny, nx = cy + dy, cx + dx
                    if 0 <= ny < box_size and 0 <= nx < box_size and (ny, nx) not in cur_cells:
                        adj_empty.add((ny, nx))
            for add in sorted(adj_empty):
                nxt = reduced | {add}
                f_nxt = frozenset(nxt)
                if f_nxt in seen_frozen:
                    continue
                d_nxt = _d4_mask_mismatch_distance(ref_mask, _cells_to_tight_mask(nxt))
                if d_nxt > cur_dist + 1e-6:
                    cand_strict.append((d_nxt, rem, add, nxt))
                elif d_nxt > 1e-6:
                    cand_fallback.append((d_nxt, rem, add, nxt))
        pool = cand_strict if cand_strict else cand_fallback
        pick_idx = int(rng.integers(0, len(pool)))
        d_pick, rem_pick, _add_pick, nxt_pick = pool[pick_idx]
        cur_cells = nxt_pick
        cur_dist = d_pick
        seen_frozen.add(frozenset(cur_cells))
        rev_states.append(set(cur_cells))
        # Forward transition moves _add_pick -> rem_pick, so clicking rem_pick toggles target cell ON
        rev_clicks.append(rem_pick)

    fwd_states = list(reversed(rev_states))
    fwd_clicks = list(reversed(rev_clicks))

    # Place 4 disjoint quadrants: c_ref (5-9 px), c_work (5-9 px), c_decoy1 (16 px), c_decoy2 (20 px)
    quad_origins = [
        (int(rng.integers(6, 16)), int(rng.integers(6, 16))),
        (int(rng.integers(38, 48)), int(rng.integers(38, 48))),
        (int(rng.integers(6, 16)), int(rng.integers(38, 48))),
        (int(rng.integers(38, 48)), int(rng.integers(6, 16))),
    ]
    q_perm = [int(i) for i in rng.permutation(4)]
    ry0, rx0 = quad_origins[q_perm[0]]
    wy0, wx0 = quad_origins[q_perm[1]]
    d1y, d1x = quad_origins[q_perm[2]]
    d2y, d2x = quad_origins[q_perm[3]]

    base = np.full((GRID_HEIGHT, GRID_WIDTH), bg, dtype=np.int32)
    for py, px in zip(*np.nonzero(ref_mask)):
        base[ry0 + int(py), rx0 + int(px)] = c_ref
    _draw_rect(base, d1y, d1x, 4, 4, c_decoy1)  # 16 px > 9 px so c_ref stays immobile_target
    _draw_rect(base, d2y, d2x, 4, 5, c_decoy2)  # 20 px > 16 px

    frames: List[np.ndarray] = []
    for st_cells in fwd_states:
        fr = base.copy()
        for py, px in st_cells:
            fr[wy0 + py, wx0 + px] = c_work
        frames.append(fr)

    step_actions: List[Any] = [
        (6, wx0 + fwd_clicks[t][1], wy0 + fwd_clicks[t][0]) if use_click else a_act
        for t in range(3)
    ]
    transitions = [
        _make_observed_transition(
            frames[t],
            frames[t + 1],
            step_actions[t],
            context_tag="match_pattern_edit",
            outcome_tag="level_up" if t == 2 else "reshaped",
            level_advanced=(t == 2),
        )
        for t in range(3)
    ]
    if use_click:
        cands: List[Tuple[float, Any]] = [
            (0.60, step_actions[2]),
            (0.16, (6, rx0 + 1, ry0 + 1)),
            (0.14, (6, d1x + 1, d1y + 1)),
            (0.10, a_act),
        ]
    else:
        alt = [a for a in (1, 2, 3, 4) if a != a_act]
        cands = [(0.60, a_act), (0.16, alt[0]), (0.14, alt[1]), (0.10, alt[2])]

    ca, cb = min(c_ref, c_work), max(c_ref, c_work)
    positives = [f"@goal_match_pattern(color_a={ca}, color_b={cb})"]
    hard_negatives = [
        f"@goal_match_color_count(color_a={c_ref}, color_b={c_work})",
        f"@goal_match_pattern(color_a={c_ref}, color_b={c_decoy1})",
        f"@goal_match_pattern(color_a={c_work}, color_b={c_decoy1})",
        f"@goal_clear(color={c_work})",
        f"@goal_merge(color={c_work})",
    ]
    return frames, transitions, cands, positives, hard_negatives, (), step_actions[-1]


def _goal_ep_uniform_color(
    rng: np.random.Generator,
) -> Tuple[List[np.ndarray], List[ObservedTransition], List[Tuple[float, Any]], List[str], List[str], Tuple[int, ...], Any]:
    colors = [int(c) for c in rng.choice(NUM_COLORS, size=4, replace=False)]
    bg, c_wall, c_tgt, c_other = colors[0], colors[1], colors[2], colors[3]
    use_click = bool(rng.integers(0, 2) == 0)
    a_act = int(rng.integers(1, 5))

    # 4x3 or 3x4 cluster of 12 mutable 3x3 tiles (1-px bg gap, total 108 px) enclosed by a 1-px
    # hollow static frame c_wall (19x15 or 15x19 -> 64 px).
    # Initial counts on frames[0]: c_tgt=27 px (3 tiles, smallest moved -> movable_non_ego/rarest),
    # c_other=81 px (9 tiles, multi_component), c_wall=64 px (static enclosing frame -> immobile_target).
    # Notice |count_init(c_tgt) - count(c_wall)| = 37 < 44 = |count_win(c_tgt) - count(c_wall)|!
    horiz = bool(rng.integers(0, 2) == 0)
    n_rows, n_cols = (3, 4) if horiz else (4, 3)
    inner_h = n_rows * 3 + (n_rows - 1)
    inner_w = n_cols * 3 + (n_cols - 1)
    frame_h = inner_h + 4
    frame_w = inner_w + 4

    fy0 = int(rng.integers(6, GRID_HEIGHT - frame_h - 6))
    fx0 = int(rng.integers(6, GRID_WIDTH - frame_w - 6))
    fy1 = fy0 + frame_h - 1
    fx1 = fx0 + frame_w - 1

    base = np.full((GRID_HEIGHT, GRID_WIDTH), bg, dtype=np.int32)
    base[fy0, fx0 : fx1 + 1] = c_wall
    base[fy1, fx0 : fx1 + 1] = c_wall
    base[fy0 : fy1 + 1, fx0] = c_wall
    base[fy0 : fy1 + 1, fx1] = c_wall

    tile_coords: List[Tuple[int, int]] = []
    for r in range(n_rows):
        for c in range(n_cols):
            tile_coords.append((fy0 + 2 + r * 4, fx0 + 2 + c * 4))

    perm = [int(i) for i in rng.permutation(len(tile_coords))]
    tgt_idx = perm[:3]     # 3 tiles of c_tgt (27 px)
    other_idx = perm[3:]   # 9 tiles of c_other (81 px)

    # 4 transitions converting c_other -> c_tgt:
    #   t=0: 3 tiles -> c_tgt  (6 c_tgt, 6 c_other)
    #   t=1: 3 tiles -> c_tgt  (9 c_tgt, 3 c_other)
    #   t=2: 2 tiles -> c_tgt  (frames[-2]: 11 c_tgt, 1 c_other)
    #   t=3: 1 tile  -> c_tgt  (frames[-1]: uniform 12 c_tgt = 108 px, level_advanced=True)
    step_batches: List[List[int]] = [
        other_idx[:3],
        other_idx[3:6],
        other_idx[6:8],
        other_idx[8:],
    ]

    cur_tile_colors: Dict[int, int] = {}
    for i in tgt_idx:
        cur_tile_colors[i] = c_tgt
    for i in other_idx:
        cur_tile_colors[i] = c_other

    def _render_tiles(cmap: Mapping[int, int]) -> np.ndarray:
        fr = base.copy()
        for ti, (ty, tx) in enumerate(tile_coords):
            _draw_rect(fr, ty, tx, 3, 3, cmap[ti])
        return fr

    frames: List[np.ndarray] = [_render_tiles(cur_tile_colors)]
    step_actions: List[Any] = []
    for batch in step_batches:
        rep_ti = batch[0]
        ry, rx = tile_coords[rep_ti]
        step_actions.append((6, rx + 1, ry + 1) if use_click else a_act)
        for ti in batch:
            cur_tile_colors[ti] = c_tgt
        frames.append(_render_tiles(cur_tile_colors))

    transitions = [
        _make_observed_transition(
            frames[t],
            frames[t + 1],
            step_actions[t],
            context_tag="recolor_uniform",
            outcome_tag="level_up" if t == 3 else "recolored",
            level_advanced=(t == 3),
        )
        for t in range(4)
    ]
    if use_click:
        cands: List[Tuple[float, Any]] = [
            (0.60, step_actions[3]),
            (0.16, (6, fx0, fy0)),
            (0.14, (6, tile_coords[tgt_idx[0]][1] + 1, tile_coords[tgt_idx[0]][0] + 1)),
            (0.10, a_act),
        ]
    else:
        alt = [a for a in (1, 2, 3, 4) if a != a_act]
        cands = [(0.60, a_act), (0.16, alt[0]), (0.14, alt[1]), (0.10, alt[2])]

    positives = [f"@goal_uniform_color(color={c_tgt})"]
    hard_negatives = [
        f"@goal_clear(color={c_tgt})",
        f"@goal_clear(color={c_wall})",
        f"@goal_uniform_color(color={c_wall})",
        f"@goal_match_color_count(color_a={c_tgt}, color_b={c_wall})",
    ]
    return frames, transitions, cands, positives, hard_negatives, (), step_actions[-1]


_GOAL_FAMILY_DISPATCH = {
    "goal_clear": _goal_ep_clear,
    "goal_contact": _goal_ep_contact,
    "goal_match_color_count": _goal_ep_match_color_count,
    "goal_merge": _goal_ep_merge,
    "goal_align_bbox": _goal_ep_align_bbox,
    "goal_sequence": _goal_ep_sequence,
    "goal_match_pattern": _goal_ep_match_pattern,
    "goal_uniform_color": _goal_ep_uniform_color,
}


def _permute_non_bg_palette(
    frames: Sequence[np.ndarray],
    rng: np.random.Generator,
) -> Tuple[List[np.ndarray], Dict[int, int]]:
    """Applies a random non-identity S16 permutation over non-background colors."""
    bg = int(np.argmax(np.bincount(frames[0].ravel(), minlength=NUM_COLORS)))
    non_bg = [c for c in range(NUM_COLORS) if c != bg]
    perm_vals = [int(c) for c in rng.permutation(non_bg)]
    if perm_vals == non_bg and len(perm_vals) >= 2:
        perm_vals[0], perm_vals[1] = perm_vals[1], perm_vals[0]
    lut = np.arange(NUM_COLORS, dtype=np.int32)
    cmap: Dict[int, int] = {bg: bg}
    for src, dst in zip(non_bg, perm_vals):
        lut[src] = dst
        cmap[src] = dst
    return [lut[fr] for fr in frames], cmap


_enrich_prior_win_summary_v07 = enrich_prior_win_summary_v07


def generate_goal_dsl_curriculum(
    n_episodes: int = 640,
    seed: int = 2026,
    split: str = "train",
    *,
    render_blueprints: bool = False,
    blueprint_size: int = 256,
    families: Optional[Sequence[str]] = None,
    family_weights: Optional[Mapping[str, float]] = None,
    include_role_variants: bool = True,
) -> List[SyntheticCurriculumEpisode]:
    """
    Generates `n_episodes` zero-leakage synthetic 64x64 16-color grid-POMDP episodes across all
    8 DarkSnail v0.5/v0.6/v0.7 executable `@goal_*` primitives (`goal_clear`, `goal_contact`,
    `goal_match_color_count`, `goal_merge`, `goal_align_bbox`, `goal_sequence`,
    `goal_match_pattern`, `goal_uniform_color`).

    - Supports optional `family_weights` (e.g. `{"goal_merge": 2.0, "goal_align_bbox": 2.0}`)
      on `"train"` splits while keeping `"val"` strictly uniform across `selected` families.
    - Injects `format_topological_hud` into every episode briefing to match live ARC-AGI-3 prompts.
    - When `include_role_variants=True`, appends 100%-verified palette-shifted S16 role-transfer
      positives (`verify_goal_predicate` + `h(F_win) == 0 < h(F_init)`).
    """
    norm_split = str(split).strip().lower()
    source_tag = _validate_split_and_source_tag(norm_split)

    n = int(n_episodes)
    if n < 0:
        raise ValueError(f"n_episodes must be >= 0, got {n_episodes}.")
    selected = tuple(GOAL_MECHANIC_FAMILIES if families is None else families)
    if not selected:
        raise ValueError("families must be a non-empty sequence.")
    for fam in selected:
        if fam not in _GOAL_FAMILY_DISPATCH:
            raise ValueError(
                f"Unknown goal mechanic family '{fam}'. Expected one of {GOAL_MECHANIC_FAMILIES}."
            )
    if n == 0:
        return []

    if norm_split == "train" and family_weights is not None:
        family_schedule = _build_weighted_family_schedule(
            n_episodes=n,
            selected_families=selected,
            family_weights=family_weights,
            allowed_families=GOAL_MECHANIC_FAMILIES,
        )
    else:
        family_schedule = [selected[idx % len(selected)] for idx in range(n)]

    split_salt = 0 if norm_split == "train" else VAL_SEED_OFFSET
    bp_size = max(64, int(blueprint_size))
    episodes: List[SyntheticCurriculumEpisode] = []
    fam_seen: Dict[str, int] = {}

    for idx, fam in enumerate(family_schedule):
        fam_ord = fam_seen.get(fam, 0)
        fam_seen[fam] = fam_ord + 1
        ss = np.random.SeedSequence([int(seed), split_salt, _GOAL_DOMAIN_SALT, int(idx)])
        rng = np.random.default_rng(ss)

        frames, transitions, cands, positives, hard_negatives, ego_c, win_act = (
            _GOAL_FAMILY_DISPATCH[fam](rng)
        )
        moved_c = _infer_episode_moved_colors(frames, transitions)
        ego_arg = ego_c if ego_c else None

        # Strictly 1 deterministic positive target per episode (Amendment 3):
        #   - ~50% (fam_ord % 2 == 0): same-palette L1->L2 -> single literal target `@goal_*(color=...)`
        #   - ~50% (fam_ord % 2 == 1, when include_role_variants=True): palette-shifted L1->L2
        #     with L1 role tags printed in PRIOR_LEVEL_WINS -> single role target `@goal_*(role=...)`
        want_role_target = bool(include_role_variants and (fam_ord % 2 == 1))
        role_rule: Optional[DSLRule] = None
        if want_role_target and positives:
            base_parsed = parse_dsl_hypotheses(positives[0])
            if base_parsed:
                role_rule = abstract_goal_rule_to_roles(
                    base_parsed[0],
                    frames[0],
                    ego_colors=ego_arg,
                    moved_colors=moved_c if moved_c else None,
                    canonicalize_symmetric=True,
                )

        if role_rule is not None:
            # Palette-shifted L1->L2 episode: emit single role-parameterized target + L1 role tags
            l1_frames, l1_cmap = _permute_non_bg_palette([frames[0], frames[-2], frames[-1]], rng)
            l1_ego = tuple(l1_cmap[c] for c in ego_c) if ego_c else None
            l1_moved = {l1_cmap[c] for c in moved_c} if moved_c else None
            l1_distiller = CrossLevelRelationalGoalDistiller(
                enable_role_predicates=False,
                enable_v07_predicates=True,
            )
            l1_distiller.record_level_win(
                l1_frames[0],
                l1_frames[1],
                win_act,
                l1_frames[2],
                level_idx=1,
                ego_colors=l1_ego,
            )
            prior_win_summaries: List[Any] = l1_distiller.get_prior_win_summaries(max_wins=1)
            l1_roles = extract_color_roles(
                extract_relational_grid_summary(l1_frames[0]),
                ego_colors=l1_ego,
                moved_colors=l1_moved,
            )
            used_roles = [
                str(role_rule.params[k])
                for k in ("role", "role_a", "role_b", "first_role", "then_role")
                if k in role_rule.params
            ]
            l1_role_tags = {rn: l1_roles[rn] for rn in used_roles if l1_roles.get(rn) is not None}
            if prior_win_summaries and l1_role_tags:
                prior_win_summaries[0]["role_tags"] = l1_role_tags
            prior_l1_win_pair = [(l1_frames[0], l1_frames[2])]
            positives = [role_rule.raw]
        else:
            # Same-palette L1->L2 episode (spatially flipped board, identical palette): single literal target
            l1_frames = [fr[::-1, ::-1].copy() for fr in (frames[0], frames[-2], frames[-1])]
            l1_distiller = CrossLevelRelationalGoalDistiller(
                enable_role_predicates=False,
                enable_v07_predicates=True,
            )
            l1_distiller.record_level_win(
                l1_frames[0],
                l1_frames[1],
                win_act,
                l1_frames[2],
                level_idx=1,
                ego_colors=ego_arg,
            )
            prior_win_summaries = l1_distiller.get_prior_win_summaries(max_wins=1)
            prior_l1_win_pair = [(l1_frames[0], l1_frames[2])]
            positives = positives[:1]

        # Strictly verify the single positive target and 100% rejection of hard negatives
        if len(positives) != 1:
            raise RuntimeError(f"[{fam} #{idx}] Expected strictly 1 positive completion, got {len(positives)}.")
        for pos_txt in positives:
            parsed_pos = parse_dsl_hypotheses(pos_txt)
            if not parsed_pos:
                raise RuntimeError(f"[{fam} #{idx}] Unparseable positive goal DSL: {pos_txt!r}")
            for r in parsed_pos:
                is_role_r = any(k in r.params for k in ("role", "role_a", "role_b", "first_role", "then_role"))
                ok_g, acc_g, _ = verify_goal_predicate(
                    r,
                    transitions,
                    prior_win_transitions=prior_l1_win_pair if is_role_r else None,
                    ego_colors=ego_arg,
                    moved_colors=moved_c if moved_c else None,
                    reference_frame=frames[0],
                )
                if not ok_g or abs(acc_g - 1.0) >= 1e-9:
                    raise RuntimeError(
                        f"[{fam} #{idx}] Positive goal DSL failed verify_goal_predicate: {pos_txt!r}"
                    )
                resolved_r = resolve_goal_rule_colors(
                    r,
                    frames[0],
                    ego_colors=ego_arg,
                    moved_colors=moved_c if moved_c else None,
                )
                if resolved_r is None:
                    raise RuntimeError(
                        f"[{fam} #{idx}] Positive goal DSL failed color resolution: {pos_txt!r}"
                    )
                h_init = eval_goal_predicate_distance(resolved_r, frames[0])
                h_win = eval_goal_predicate_distance(resolved_r, frames[-1])
                if not (h_win == 0.0 and h_win < h_init):
                    raise RuntimeError(
                        f"[{fam} #{idx}] Goal heuristic invariant violated: h_init={h_init}, h_win={h_win}"
                    )
            ok, verified, rejected, _ = _verify_completion_strict(
                pos_txt, transitions, strict_retrodiction=True
            )
            if not ok or not verified or rejected:
                raise RuntimeError(
                    f"[{fam} #{idx}] Positive goal DSL failed strict verification: {pos_txt!r}"
                )

        for neg_txt in hard_negatives:
            parsed = parse_dsl_hypotheses(neg_txt)
            if not parsed:
                raise RuntimeError(f"[{fam} #{idx}] Unparseable hard-negative goal DSL: {neg_txt!r}")
            ok, _, _, _ = _verify_completion_strict(
                neg_txt, transitions, strict_retrodiction=True
            )
            if ok:
                raise RuntimeError(
                    f"[{fam} #{idx}] Hard-negative goal DSL unexpectedly passed verification: {neg_txt!r}"
                )

        # Mid-level briefing state (`frames[-2]`) with ONLY mid-level transitions (`transitions[:-1]`,
        # all `level_advanced=False` so ZERO future `WIN` tag leaks into `TRANS`!), and `ROLES:`
        # anchored to `level_init_frame=frames[0]` (matching `verify_goal_predicate`).
        rep_frame = frames[-2] if len(frames) >= 2 else frames[-1]
        mid_frames = frames[:-1] if len(frames) >= 2 else frames
        mid_transitions = transitions[:-1] if len(transitions) >= 2 else transitions
        mid_moved = _infer_episode_moved_colors(mid_frames, mid_transitions)
        blueprint = (
            render_annotated_blueprint(rep_frame, size=bp_size) if render_blueprints else None
        )
        briefing_text = _build_goal_episode_briefing(
            current_frame=rep_frame,
            frames=mid_frames,
            transitions=mid_transitions,
            candidate_actions=cands,
            prior_win_summaries=prior_win_summaries,
            clock_ratio=float(rng.uniform(0.15, 0.45)),
            ontology_error=float(rng.uniform(0.30, 0.70)),
            ego_colors=ego_arg,
            moved_colors=mid_moved if mid_moved else moved_c,
            level_init_frame=frames[0],
        )

        ep_id = f"syn_goal_{norm_split}_{fam}_{idx:05d}"
        episodes.append(
            SyntheticCurriculumEpisode(
                episode_id=ep_id,
                mechanic_family=fam,
                split=norm_split,
                source_tag=source_tag,
                frames=frames,
                transitions=transitions,
                blueprint_image=blueprint,
                briefing_text=briefing_text,
                positive_dsl_completions=list(positives),
                hard_negative_dsl_completions=list(hard_negatives),
                positive_vision_margin=float(rng.uniform(0.32, 0.62)),
                negative_vision_margin=float(rng.uniform(0.002, 0.025)),
            )
        )

    return episodes


__all__ = [
    "ARC3_PALETTE_RGB",
    "GRID_HEIGHT",
    "GRID_WIDTH",
    "NUM_COLORS",
    "MECHANIC_FAMILIES",
    "GOAL_MECHANIC_FAMILIES",
    "VAL_SEED_OFFSET",
    "DSL_SYSTEM_PROMPT",
    "GOAL_DSL_SYSTEM_PROMPT",
    "SyntheticCurriculumEpisode",
    "SyntheticGridPOMDPCurriculum",
    "ForkCurriculumPair",
    "generate_fork_curriculum",
    "generate_goal_dsl_curriculum",
    "build_verifier_gated_curriculum_split",
    "format_episode_prompt",
    "encode_episode_prompt_ids",
    "episodes_to_candidates",
    "merge_on_policy_and_offline_candidates",
    "build_balanced_val_batches",
    "evaluate_dsl_completions_on_episodes",
]
