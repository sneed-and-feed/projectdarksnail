"""
darksnail.arc3_system2: Grounded Multimodal Neuro-Symbolic System-2 Bridge for 2D Grid POMDPs.

Implements the Dec-2026 System-2 architectural upgrades for Project DarkSnail:
  1. Multimodal Blueprint & Relational Briefing (SARBLOH, arXiv:2611.06793):
     - `render_annotated_blueprint`: Pure NumPy/PIL 256x256 RGB renderer with domain-general
       16-color palette, coordinate axis ticks, connected-component bounding boxes, integer IDs,
       and optional cursor crosshair.
     - `build_measured_guessed_briefing`: Compact (< 400 tokens) structured factual summary of
       measured transitions, conserved/changed color counts, invariants, and candidate actions.
  2. Ontology-Error & Controllable-Stall Wake Trigger (OPINE, arXiv:2607.01531):
     - `OpineOntologyTracker` and `should_wake_system2`: wakes on ontology-error spikes
       (`n_j * eta_j > tau`) OR controllable-graph oscillation (2-cycles, k-cycles) & bounded
       SCC stagnation, plus clock-urgency and progress stalls.
  3. Replay-Verified Fixed-DSL Hypothesis & Subgoal Synthesis
     (Narcissus arXiv:2608.25657 + Kepler arXiv:2610.00834 / 2611.11057 + TCIRL arXiv:2609.07461):
     - `parse_dsl_hypotheses`: Deterministic parser for `@fluent(...)`, `@latch_guard(...)`,
       `@subgoal(x, y, color, weight)`, and `@spatial_focus(y0, x0, y1, x1, weight)`.
     - `verify_hypothesis_retrodiction`: Strict 100% retrodiction gate against observed episode
       transitions before any hypothesis enters active scoring.
  4. Exact Token-Span Alignment, Blank-Image Vision-Ablation Arbiter & Stiefel Procrustes
     (arXiv:2606.31257, arXiv:2607.25299, arXiv:2611.02104):
     - `locate_token_spans`: Exact `return_offsets_mapping=True` token-span alignment with
       deterministic prefix fallback (eliminating hardcoded overlapping sequence-fraction slices).
     - `vision_ablation_contrast`: Contrastive grounding between blueprint-conditioned logits
       and blank-image ablation logits, suppressing ungrounded text-prior hallucinations.
     - `StiefelCallosalAligner`: Self-contained `bfloat16`-safe Manifold-LoRA landing update
       on `St(d, r)` + exact `SO(r)` Cayley retraction + SVD Procrustes alignment (with optional
       `fortchuck` fast path) and `TTT-Consolidate` episodic failure-buffer consolidation.

100% domain-general for any unknown 2D 16-color discrete grid POMDP; self-contained in PyTorch,
NumPy, and PIL with zero external repository requirements.
"""

from __future__ import annotations

from collections import Counter, deque
from dataclasses import dataclass, field
import math
import re
from typing import Any, Callable, Dict, Iterable, List, Mapping, Optional, Sequence, Set, Tuple, Union

import numpy as np
from PIL import Image, ImageDraw, ImageFont
import torch
import torch.nn.functional as F

from .goal_distiller_v5 import (
    COLOR_ROLE_NAMES,
    extract_color_roles,
    extract_relational_grid_summary,
    format_topological_hud,
)

try:
    import fortchuck as _fortchuck  # Optional accelerated Stiefel/Box solver fast path
except Exception:  # pragma: no cover - standalone fallback is always available
    _fortchuck = None


# Domain-general high-contrast 16-color RGB palette for any 2D 16-color grid POMDP
ARC3_PALETTE_RGB: np.ndarray = np.array(
    [
        [18, 18, 22],      # 0: charcoal / dark neutral
        [30, 144, 255],    # 1: vivid blue
        [235, 64, 52],     # 2: crimson red
        [46, 204, 113],    # 3: emerald green
        [247, 215, 46],    # 4: golden yellow
        [155, 160, 168],   # 5: slate gray
        [232, 67, 147],    # 6: magenta
        [255, 140, 26],    # 7: bright orange
        [86, 212, 232],    # 8: cyan
        [142, 42, 60],     # 9: maroon
        [148, 87, 235],    # 10: violet
        [168, 230, 56],    # 11: lime
        [250, 177, 160],   # 12: salmon / peach
        [20, 128, 118],    # 13: teal
        [189, 138, 72],    # 14: ochre
        [242, 244, 248],   # 15: off-white
    ],
    dtype=np.uint8,
)

SUBGOAL_ARCHETYPE_LABELS: Tuple[str, ...] = (
    "[G0] align_reference",
    "[G1] transport_pack",
    "[G2] symmetry_repair",
    "[G3] clear_anomaly",
    "[G4] latch_dock",
)

# Exact DSL system prompt shared with Stage B1 Stiefel-LoRA training (`synthetic_pomdp_curriculum.DSL_SYSTEM_PROMPT`)
RETRODICTION_DSL_SYSTEM_PROMPT: str = (
    "64x64 16-color grid POMDP symbolic verifier. "
    "Emit verifiable rules using ONLY these schemas:\n"
    "- @fluent(color=C, op=conserved|delta_pos|delta_neg, action=A)\n"
    "- @latch_guard(action=A, require_color=C1, op=gt|eq, value=0, target_color=C2, effect=delta_pos|delta_neg|change|noop)\n"
    "- @subgoal(x=X, y=Y, color=C, weight=1.0)\n"
    "- @spatial_focus(y0=Y0, x0=X0, y1=Y1, x1=X1, weight=2.0)\n"
    "Use integer IDs like color=4, action=1 (no c/A prefix); use A6(x,y) for click actions in @latch_guard. "
    "Output ONLY 1-2 verified `@...` rules separated by spaces. No prose."
)

# DarkSnail v0.5/v0.6/v0.7 Executable Goal-Predicate DSL (Option 4 + S16 Role Selectors)
GOAL_DSL_KINDS: Tuple[str, ...] = (
    "goal_clear",
    "goal_contact",
    "goal_match_color_count",
    "goal_merge",
    "goal_align_bbox",
    "goal_sequence",
    "goal_match_pattern",
    "goal_uniform_color",
)

VALID_GOAL_ROLES: Tuple[str, ...] = COLOR_ROLE_NAMES

GOAL_DSL_SYSTEM_PROMPT: str = (
    "64x64 16-color grid POMDP executable goal compiler. "
    "Emit verifiable goal predicates using ONLY these schemas:\n"
    "- @goal_clear(color=C)\n"
    "- @goal_contact(color_a=C1, color_b=C2)\n"
    "- @goal_match_color_count(color_a=C1, color_b=C2)\n"
    "- @goal_merge(color=C)\n"
    "- @goal_align_bbox(color_a=C1, color_b=C2)\n"
    "- @goal_sequence(first_color=C1, then_color=C2)\n"
    "- @goal_match_pattern(color_a=C1, color_b=C2)\n"
    "- @goal_uniform_color(color=C)\n"
    "Use integer color IDs in 0..15 (no c prefix, never background color). "
    "Optional palette-invariant role selectors from ROLES: role=, role_a=, role_b=, first_role=, then_role= "
    "(ego|rarest_non_ego|immobile_target|multi_component|movable_non_ego|matched_pair_minor|matched_pair_major).\n"
    "Output ONLY 1-2 verified `@goal_*` predicates separated by spaces. No prose."
)

VALID_SYSTEM2_POLICIES: Tuple[str, str] = (
    "retrodiction_compiler",
    "prior_injection",
)

ActionKey = Union[int, Tuple[int, int, int]]


# ---------------------------------------------------------------------------
# Core Data Structures
# ---------------------------------------------------------------------------


@dataclass
class BlueprintComponent:
    """Connected component descriptor extracted from a 2D discrete grid."""

    comp_id: int
    color: int
    bbox: Tuple[int, int, int, int]  # (y0, x0, y1, x1) inclusive
    area: int
    centroid: Tuple[float, float]  # (cy, cx)
    is_background: bool = False
    label: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return {
            "comp_id": int(self.comp_id),
            "color": int(self.color),
            "bbox": tuple(int(v) for v in self.bbox),
            "area": int(self.area),
            "centroid": (float(self.centroid[0]), float(self.centroid[1])),
            "is_background": bool(self.is_background),
            "label": str(self.label),
        }


@dataclass
class DSLRule:
    """Structured symbolic hypothesis emitted by System-2 and gated by retrodiction."""

    kind: str  # "fluent" | "latch_guard" | "subgoal" | "spatial_focus"
    raw: str
    params: Dict[str, Any] = field(default_factory=dict)
    verified: bool = False
    retrodiction_accuracy: float = 0.0
    support_count: int = 0

    def signature(self) -> Tuple[Any, ...]:
        items = tuple(sorted((str(k), repr(v)) for k, v in self.params.items()))
        return (self.kind, items)


@dataclass
class ObservedTransition:
    """Domain-general transition record used for OPINE tracking and retrodiction verification."""

    prev_hash: str
    action_key: Any
    next_hash: str
    prev_frame: Optional[np.ndarray] = None
    next_frame: Optional[np.ndarray] = None
    delta_pixels: Optional[int] = None
    color_deltas: Optional[Dict[int, int]] = None
    changed_bbox: Optional[Tuple[int, int, int, int]] = None
    context_tag: str = ""
    outcome_tag: str = ""
    reset_occurred: bool = False
    level_advanced: bool = False


@dataclass
class System2DeliberationResult:
    """Clean, calibrated output contract returned by `Arc3System2Bridge.deliberate`."""

    called: bool
    wake_reason: str = ""
    action_priors: Dict[Any, float] = field(default_factory=dict)
    subgoal_weights: np.ndarray = field(
        default_factory=lambda: np.full(5, 0.2, dtype=np.float32)
    )
    spatial_precision_map: np.ndarray = field(
        default_factory=lambda: np.ones((64, 64), dtype=np.float32)
    )
    verified_rules: List[DSLRule] = field(default_factory=list)
    rejected_rules: List[DSLRule] = field(default_factory=list)
    vision_margin: float = 0.0
    briefing_text: str = ""
    briefing_approx_tokens: int = 0
    blueprint_image: Optional[Image.Image] = None
    raw_generation: str = ""
    token_spans: Dict[str, Tuple[int, int]] = field(default_factory=dict)
    pathway_a_injected: bool = False
    gram_resonance_computed: bool = False
    z_H_modulated: Optional[torch.Tensor] = None
    stiefel_orthogonality_error: float = 0.0
    diagnostics: Dict[str, Any] = field(default_factory=dict)
    system2_policy: str = "prior_injection"
    verified_action_vetoes: Dict[Any, str] = field(default_factory=dict)
    verified_action_bonuses: Dict[Any, float] = field(default_factory=dict)
    subgoal_weights_verified: bool = False
    spatial_map_verified: bool = False
    callosal_embedding: Optional[torch.Tensor] = None
    verified_goal_rules: List[DSLRule] = field(default_factory=list)
    executable_goal_heuristic: Optional[Callable[[np.ndarray], float]] = None

    def to_legacy_dict(self) -> Dict[str, Any]:
        """Compatibility adapter for telemetry loggers expecting legacy dict fields."""
        return {
            "called": bool(self.called),
            "wake_reason": str(self.wake_reason),
            "system2_policy": str(self.system2_policy),
            "pathway_a_injected": bool(self.pathway_a_injected),
            "gram_resonance_computed": bool(self.gram_resonance_computed),
            "pathway_b_priors": len(self.action_priors),
            "verified_action_vetoes": dict(self.verified_action_vetoes),
            "verified_action_bonuses": dict(self.verified_action_bonuses),
            "subgoal_weights": self.subgoal_weights.astype(np.float32).tolist(),
            "subgoal_weights_verified": bool(self.subgoal_weights_verified),
            "spatial_map_verified": bool(self.spatial_map_verified),
            "vision_margin": float(self.vision_margin),
            "verified_rules_count": len(self.verified_rules),
            "rejected_rules_count": len(self.rejected_rules),
            "briefing_approx_tokens": int(self.briefing_approx_tokens),
            "stiefel_orthogonality_error": float(self.stiefel_orthogonality_error),
            "z_H": self.z_H_modulated,
        }


# ---------------------------------------------------------------------------
# Connected Components & Multimodal Blueprint Renderer (SARBLOH, 2611.06793)
# ---------------------------------------------------------------------------


def _normalize_grid_2d(grid: np.ndarray) -> np.ndarray:
    arr = np.asarray(grid)
    if arr.ndim == 3:
        arr = arr[-1]
    if arr.ndim != 2:
        raise ValueError(f"Expected 2D grid, got shape {arr.shape}")
    return np.clip(arr.astype(np.int32, copy=False), 0, 15)


def extract_grid_components(
    grid_64x64: np.ndarray,
    max_components: int = 32,
    min_area: int = 1,
    exclude_background: bool = True,
) -> List[BlueprintComponent]:
    """
    Fast pure-NumPy/Python 4-connected component extractor for any 2D 16-color grid.
    Identifies the mode color as background when `exclude_background=True`.
    """
    grid = _normalize_grid_2d(grid_64x64)
    h, w = grid.shape
    counts = np.bincount(grid.ravel(), minlength=16)
    bg_color = int(np.argmax(counts))

    visited = np.zeros((h, w), dtype=np.bool_)
    if exclude_background:
        visited[grid == bg_color] = True

    raw_comps: List[Tuple[int, int, int, int, int, int, float, float]] = []
    for y in range(h):
        for x in range(w):
            if visited[y, x]:
                continue
            col = int(grid[y, x])
            stack = [(y, x)]
            visited[y, x] = True
            y0 = y1 = y
            x0 = x1 = x
            area = 0
            sum_y = 0
            sum_x = 0
            while stack:
                cy, cx = stack.pop()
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
                if cy > 0 and not visited[cy - 1, cx] and grid[cy - 1, cx] == col:
                    visited[cy - 1, cx] = True
                    stack.append((cy - 1, cx))
                if cy + 1 < h and not visited[cy + 1, cx] and grid[cy + 1, cx] == col:
                    visited[cy + 1, cx] = True
                    stack.append((cy + 1, cx))
                if cx > 0 and not visited[cy, cx - 1] and grid[cy, cx - 1] == col:
                    visited[cy, cx - 1] = True
                    stack.append((cy, cx - 1))
                if cx + 1 < w and not visited[cy, cx + 1] and grid[cy, cx + 1] == col:
                    visited[cy, cx + 1] = True
                    stack.append((cy, cx + 1))
            if area >= min_area:
                raw_comps.append(
                    (area, y0, x0, y1, x1, col, sum_y / float(area), sum_x / float(area))
                )

    raw_comps.sort(key=lambda item: (-item[0], item[1], item[2], item[5]))
    out: List[BlueprintComponent] = []
    for idx, (area, y0, x0, y1, x1, col, cy, cx) in enumerate(raw_comps[:max_components]):
        out.append(
            BlueprintComponent(
                comp_id=idx,
                color=col,
                bbox=(y0, x0, y1, x1),
                area=area,
                centroid=(cy, cx),
                is_background=(col == bg_color),
            )
        )
    return out


def _coerce_component_list(
    grid: np.ndarray,
    components: Optional[Sequence[Any]],
) -> List[BlueprintComponent]:
    if components is None:
        return extract_grid_components(grid)
    out: List[BlueprintComponent] = []
    h, w = grid.shape
    for idx, c in enumerate(components):
        if isinstance(c, BlueprintComponent):
            out.append(c)
        elif isinstance(c, Mapping):
            cid = int(c.get("comp_id", c.get("id", idx)))
            col = int(c.get("color", 0)) % 16
            bbox_raw = c.get("bbox", None)
            if bbox_raw is not None and len(bbox_raw) == 4:
                y0, x0, y1, x1 = (int(bbox_raw[0]), int(bbox_raw[1]), int(bbox_raw[2]), int(bbox_raw[3]))
            else:
                cx = int(round(float(c.get("x", c.get("cx", 0)))))
                cy = int(round(float(c.get("y", c.get("cy", 0)))))
                bw = max(1, int(bbox_raw[0])) if (bbox_raw is not None and len(bbox_raw) == 2) else 1
                bh = max(1, int(bbox_raw[1])) if (bbox_raw is not None and len(bbox_raw) == 2) else 1
                y0 = max(0, cy - bh // 2)
                x0 = max(0, cx - bw // 2)
                y1 = min(h - 1, y0 + bh - 1)
                x1 = min(w - 1, x0 + bw - 1)
            area = int(c.get("area", max(1, (y1 - y0 + 1) * (x1 - x0 + 1))))
            cent_raw = c.get("centroid", None)
            if cent_raw is not None and len(cent_raw) == 2:
                centroid = (float(cent_raw[0]), float(cent_raw[1]))
            else:
                centroid = (0.5 * (y0 + y1), 0.5 * (x0 + x1))
            out.append(
                BlueprintComponent(
                    comp_id=cid,
                    color=col,
                    bbox=(
                        max(0, min(h - 1, y0)),
                        max(0, min(w - 1, x0)),
                        max(0, min(h - 1, y1)),
                        max(0, min(w - 1, x1)),
                    ),
                    area=area,
                    centroid=centroid,
                    is_background=bool(c.get("is_background", False)),
                    label=str(c.get("label", c.get("kind", ""))),
                )
            )
    return out


def render_annotated_blueprint(
    grid_64x64: np.ndarray,
    components: Optional[Sequence[Any]] = None,
    cursor_pos: Optional[Tuple[int, int]] = None,
    size: int = 256,
) -> Image.Image:
    """
    Renders a domain-general SARBLOH (arXiv:2611.06793) annotated RGB Blueprint image
    of exact dimensions `(size, size)` using pure NumPy + PIL:
      - High-contrast 16-color palette mapping of the 2D grid,
      - Outer coordinate axis margin with numeric tick marks (0, 16, 32, 48, max),
      - Subtle 16-cell coordinate gridlines,
      - Bounding boxes and integer IDs for connected components,
      - Optional crosshair overlay at `cursor_pos=(x, y)`.
    """
    grid = _normalize_grid_2d(grid_64x64)
    h, w = grid.shape
    out_size = max(64, int(size))
    margin = max(14, min(24, out_size // 12))
    plot_size = max(32, out_size - margin - 4)

    # Map 2D integer grid to RGB image and nearest-neighbor upscale into plot region
    rgb_grid = ARC3_PALETTE_RGB[grid]  # (H, W, 3)
    grid_img = Image.fromarray(rgb_grid, mode="RGB").resize(
        (plot_size, plot_size), resample=Image.Resampling.NEAREST
    )

    canvas = Image.new("RGB", (out_size, out_size), color=(14, 16, 20))
    canvas.paste(grid_img, (margin, margin))
    draw = ImageDraw.Draw(canvas)
    font = ImageFont.load_default()

    def _gx(x_val: float) -> int:
        return int(round(margin + (float(x_val) / float(max(1, w))) * plot_size))

    def _gy(y_val: float) -> int:
        return int(round(margin + (float(y_val) / float(max(1, h))) * plot_size))

    # Plot border
    draw.rectangle(
        [margin - 1, margin - 1, margin + plot_size, margin + plot_size],
        outline=(110, 120, 138),
        width=1,
    )

    # Coordinate axis ticks & subtle gridlines
    tick_step_x = max(1, w // 4)
    tick_step_y = max(1, h // 4)
    x_ticks = sorted(set(list(range(0, w, tick_step_x)) + [w - 1]))
    y_ticks = sorted(set(list(range(0, h, tick_step_y)) + [h - 1]))

    for tx in x_ticks:
        px = _gx(tx)
        draw.line([(px, margin - 3), (px, margin)], fill=(200, 210, 224), width=1)
        if 0 < tx < w - 1:
            draw.line([(px, margin), (px, margin + plot_size - 1)], fill=(65, 72, 86), width=1)
        lbl_x = max(0, min(out_size - 16, px - 4))
        draw.text((lbl_x, 1), str(tx), fill=(210, 218, 232), font=font)

    for ty in y_ticks:
        py = _gy(ty)
        draw.line([(margin - 3, py), (margin, py)], fill=(200, 210, 224), width=1)
        if 0 < ty < h - 1:
            draw.line([(margin, py), (margin + plot_size - 1, py)], fill=(65, 72, 86), width=1)
        lbl_y = max(margin - 2, min(out_size - 11, py - 4))
        draw.text((1, lbl_y), str(ty), fill=(210, 218, 232), font=font)

    # Connected component bounding boxes & integer ID tags
    comp_list = _coerce_component_list(grid, components)
    for comp in comp_list[:24]:
        if comp.is_background:
            continue
        y0, x0, y1, x1 = comp.bbox
        px0 = max(margin, _gx(x0))
        py0 = max(margin, _gy(y0))
        px1 = min(margin + plot_size - 1, max(px0 + 1, _gx(x1 + 1) - 1))
        py1 = min(margin + plot_size - 1, max(py0 + 1, _gy(y1 + 1) - 1))

        # High-contrast box outline based on component color luminance
        base_rgb = ARC3_PALETTE_RGB[int(comp.color) % 16]
        lum = 0.299 * float(base_rgb[0]) + 0.587 * float(base_rgb[1]) + 0.114 * float(base_rgb[2])
        box_col = (18, 18, 22) if lum > 165.0 else (245, 248, 255)
        draw.rectangle([px0, py0, px1, py1], outline=box_col, width=1)

        tag = str(comp.comp_id)
        tx = min(margin + plot_size - 12, px0 + 1)
        ty = max(margin, py0 - 9) if py0 >= margin + 10 else min(margin + plot_size - 10, py0 + 1)
        tag_w = max(8, 6 * len(tag) + 2)
        draw.rectangle([tx - 1, ty - 1, tx + tag_w, ty + 9], fill=(12, 14, 18))
        draw.text((tx, ty - 1), tag, fill=(255, 236, 92), font=font)

    # Optional cursor crosshair at (x, y)
    if cursor_pos is not None and len(cursor_pos) == 2:
        cx, cy = int(cursor_pos[0]), int(cursor_pos[1])
        if 0 <= cx < w and 0 <= cy < h:
            pcx = _gx(cx + 0.5)
            pcy = _gy(cy + 0.5)
            r = max(4, plot_size // 32)
            draw.line([(pcx - r, pcy), (pcx + r, pcy)], fill=(255, 64, 64), width=2)
            draw.line([(pcx, pcy - r), (pcx, pcy + r)], fill=(255, 64, 64), width=2)
            draw.ellipse([pcx - r, pcy - r, pcx + r, pcy + r], outline=(255, 255, 255), width=1)

    return canvas


def render_blank_blueprint(size: int = 256) -> Image.Image:
    """Neutral blank RGB image matching blueprint dimensions for vision-ablation contrast."""
    out_size = max(64, int(size))
    return Image.new("RGB", (out_size, out_size), color=(128, 128, 128))


# ---------------------------------------------------------------------------
# Measured-Guessed Relational Briefing (< 400 tokens; SARBLOH, 2611.06793)
# ---------------------------------------------------------------------------


def estimate_token_count(text: str) -> int:
    """Fast conservative upper-bound token estimator (~1.25 tokens/word + punctuation splits)."""
    if not text:
        return 0
    pieces = re.findall(r"[A-Za-z0-9_]+|[^\sA-Za-z0-9_]", text)
    return int(len(pieces))


def _format_action_key(action_key: Any) -> str:
    if isinstance(action_key, tuple) and len(action_key) == 3:
        return f"A{action_key[0]}({action_key[1]},{action_key[2]})"
    if isinstance(action_key, (list, tuple)) and len(action_key) == 2:
        return f"A6({action_key[0]},{action_key[1]})"
    return f"A{action_key}"


def _format_prior_win_summary(item: Any, idx: int) -> str:
    if isinstance(item, str):
        return item.strip()[:80]
    if isinstance(item, Mapping):
        lvl = item.get("level", idx)
        parts: List[str] = []
        cleared_set: set = set()
        for k_clr in ("cleared_colors", "eliminated_colors", "cleared", "colors_cleared"):
            vals = item.get(k_clr)
            if vals:
                c_list = [int(c) for c in list(vals)[:4]]
                cleared_set.update(c_list)
                parts.append("clr=" + ",".join(f"c{c}" for c in c_list))
                break
        dec_added = False
        for k_dec in ("decreased_colors", "shrunk_colors"):
            vals = item.get(k_dec)
            if vals:
                parts.append("dec=" + ",".join(f"c{int(c)}" for c in list(vals)[:4]))
                dec_added = True
                break
        if not dec_added and isinstance(item.get("color_deltas"), Mapping):
            neg_cols = [
                int(c)
                for c, dv in sorted(
                    item["color_deltas"].items(),
                    key=lambda kv: int(kv[1]),
                )
                if int(dv) < 0 and int(c) not in cleared_set
            ][:4]
            if neg_cols:
                parts.append("dec=" + ",".join(f"c{c}" for c in neg_cols))
        for k_cnt in ("contact_pairs", "new_contacts", "contacts"):
            vals = item.get(k_cnt)
            if vals:
                pairs_s = ",".join(
                    f"c{int(p[0])}-c{int(p[1])}"
                    for p in list(vals)[:3]
                    if isinstance(p, (tuple, list)) and len(p) >= 2
                )
                if pairs_s:
                    parts.append(f"cnt={pairs_s}")
                break
        if item.get("merged_colors"):
            parts.append("mrg=" + ",".join(f"c{int(c)}" for c in list(item["merged_colors"])[:3]))
        if item.get("matched_count_pairs"):
            mp = ",".join(
                f"c{int(p[0])}=c{int(p[1])}"
                for p in list(item["matched_count_pairs"])[:2]
                if isinstance(p, (tuple, list)) and len(p) >= 2
            )
            if mp:
                parts.append(f"eq={mp}")
        if item.get("aligned_pairs"):
            ap = ",".join(
                f"c{int(p[0])}~c{int(p[1])}"
                for p in list(item["aligned_pairs"])[:2]
                if isinstance(p, (tuple, list)) and len(p) >= 2
            )
            if ap:
                parts.append(f"aln={ap}")
        if item.get("sequence_pairs"):
            sp = ",".join(
                f"c{int(p[0])}>c{int(p[1])}"
                for p in list(item["sequence_pairs"])[:2]
                if isinstance(p, (tuple, list)) and len(p) >= 2
            )
            if sp:
                parts.append(f"seq={sp}")
        if item.get("matched_pattern_pairs"):
            pp = ",".join(
                f"c{int(p[0])}~c{int(p[1])}"
                for p in list(item["matched_pattern_pairs"])[:2]
                if isinstance(p, (tuple, list)) and len(p) >= 2
            )
            if pp:
                parts.append(f"pat={pp}")
        if item.get("uniform_colors"):
            parts.append("uni=" + ",".join(f"c{int(c)}" for c in list(item["uniform_colors"])[:2]))
        role_tags = item.get("role_tags")
        if isinstance(role_tags, Mapping) and role_tags:
            rt = ",".join(f"{k}:c{int(v)}" for k, v in list(role_tags.items())[:3] if v is not None)
            if rt:
                parts.append(f"roles={rt}")
        elif isinstance(role_tags, Sequence) and not isinstance(role_tags, str) and role_tags:
            rt = ",".join(str(x) for x in list(role_tags)[:3])
            if rt:
                parts.append(f"roles={rt}")
        if not parts and item.get("induced_predicates"):
            preds_s = ";".join(str(pr) for pr in list(item["induced_predicates"])[:2])
            if preds_s:
                parts.append(preds_s[:60])
        if item.get("summary") and not parts:
            parts.append(str(item["summary"])[:60])
        if not parts:
            parts.append("win")
        return f"L{lvl}:" + ",".join(parts)
    return str(item).strip()[:80]


def build_measured_guessed_briefing(
    state_summary: Mapping[str, Any],
    recent_transitions: Sequence[Any],
    invariants: Mapping[str, Any] | Sequence[Any],
    candidate_actions: Sequence[Any],
    max_tokens: int = 380,
    extended_dsl: bool = False,
    prior_win_summaries: Optional[Sequence[Any]] = None,
    goal_dsl_mode: bool = False,
    grid_nope: Optional[np.ndarray] = None,
    falsified_goal_rules: Optional[Sequence[str]] = None,
) -> str:
    """
    Constructs a compact (< 400-token) SARBLOH Measured-Guessed Relational Briefing
    containing strictly factual telemetry, measured state transitions, conserved/changed
    color counts, subgoal markers `[G0]..[G4]`, candidate actions `[0]..[K-1]`, and a
    1-line fixed-DSL output schema cue — zero verbose boilerplate filler.

    When `goal_dsl_mode=True`, injects the 3-line `TOPO:`/`GAPS:`/`ROLES:` Topological HUD
    (from `state_summary["topo_hud"]` or computed via `format_topological_hud(grid_nope)`)
    right after the `STATE ...` header while keeping total tokens strictly `<= max_tokens`.
    """
    lvl = state_summary.get("level", state_summary.get("current_level", 0))
    step = state_summary.get("step", state_summary.get("step_count", 0))
    st_hash = str(state_summary.get("state_hash", state_summary.get("cur_hash", "00000000")))[:8]
    phi = float(state_summary.get("phi_topo", 0.0))
    etarg = float(state_summary.get("e_target", state_summary.get("target_energy", 0.0)))
    ont_err = float(state_summary.get("ontology_error", state_summary.get("prediction_error", 0.0)))
    stall = int(state_summary.get("steps_since_progress", 0))
    clk = float(state_summary.get("clock_ratio", 0.0))

    header = (
        f"STATE L={lvl} t={step} h={st_hash} phi={phi:.2f} E={etarg:.2f} "
        f"ont={ont_err:.2f} stall={stall} clk={clk:.2f}"
    )

    topo_hud_lines: List[str] = []
    if goal_dsl_mode:
        raw_hud = state_summary.get("topo_hud")
        if (not raw_hud) and grid_nope is not None:
            roles_ref = state_summary.get("level_init_frame", state_summary.get("frame_init_nope"))
            raw_hud = format_topological_hud(
                grid_nope,
                ego_colors=state_summary.get("ego_colors"),
                moved_colors=state_summary.get("moved_colors"),
                roles_reference_frame=roles_ref,
            )
        if isinstance(raw_hud, str) and raw_hud.strip():
            topo_hud_lines = [ln.strip() for ln in raw_hud.strip().splitlines() if ln.strip()][:3]

    # Measured objects (top <= 8 compact descriptors)
    obj_strs: List[str] = []
    objs = state_summary.get("components", state_summary.get("objects", [])) or []
    for idx, o in enumerate(list(objs)[:8]):
        if isinstance(o, BlueprintComponent):
            y0, x0, y1, x1 = o.bbox
            obj_strs.append(f"#{o.comp_id}:c{o.color}@({x0},{y0})-({x1},{y1})a{o.area}")
        elif isinstance(o, Mapping):
            cid = o.get("comp_id", o.get("id", idx))
            col = o.get("color", 0)
            bb = o.get("bbox", (0, 0, 0, 0))
            area = o.get("area", 1)
            if len(bb) == 4:
                obj_strs.append(f"#{cid}:c{col}@({bb[1]},{bb[0]})-({bb[3]},{bb[2]})a{area}")
            else:
                obj_strs.append(f"#{cid}:c{col}a{area}")

    # Measured transitions (last <= 5)
    trans_strs: List[str] = []
    for tr in list(recent_transitions)[-5:]:
        tf = _extract_transition_fields(tr)
        act_s = _format_action_key(tf["action_key"])
        dpx = tf["delta_pixels"]
        cd = tf["color_deltas"]
        cd_compact = ""
        if cd:
            top_cd = sorted(
                ((c, dv) for c, dv in cd.items() if dv != 0),
                key=lambda kv: -abs(kv[1]),
            )[:3]
            if top_cd:
                cd_compact = " dc=" + ",".join(f"c{c}:{dv:+d}" for c, dv in top_cd)
        flags = ""
        if tf["reset_occurred"]:
            flags += " RST"
        if tf["level_advanced"]:
            flags += " WIN"
        trans_strs.append(f"{act_s}->dpx={dpx}{cd_compact}{flags}")

    # Invariants (conserved vs changed color counts + verified rules)
    inv_parts: List[str] = []
    if isinstance(invariants, Mapping):
        conserved = invariants.get("conserved_colors", [])
        changed = invariants.get("changed_colors", {})
        verified = invariants.get("verified_rules", [])
        if conserved:
            inv_parts.append("cons=" + ",".join(f"c{c}" for c in list(conserved)[:8]))
        if isinstance(changed, Mapping) and changed:
            top_ch = sorted(changed.items(), key=lambda kv: -abs(float(kv[1])))[:5]
            inv_parts.append("chg=" + ",".join(f"c{k}:{v}" for k, v in top_ch))
        elif isinstance(changed, Sequence) and not isinstance(changed, str) and changed:
            inv_parts.append("chg=" + ",".join(str(x) for x in list(changed)[:6]))
        for vr in list(verified)[:3]:
            inv_parts.append(vr.raw if isinstance(vr, DSLRule) else str(vr))
    elif isinstance(invariants, Sequence) and not isinstance(invariants, str):
        for item in list(invariants)[:5]:
            inv_parts.append(item.raw if isinstance(item, DSLRule) else str(item))

    # Candidate actions ([0]..[K-1], max 8 for crisp token budget)
    cand_lines: List[str] = []
    for idx_k, cand in enumerate(list(candidate_actions)[:8]):
        if isinstance(cand, tuple) and len(cand) >= 2:
            sc_k = float(cand[0])
            ak_k = cand[1]
            info_k = cand[2] if len(cand) >= 3 and isinstance(cand[2], Mapping) else None
            extra = f" k={info_k['kind']}" if (info_k and "kind" in info_k) else ""
            cand_lines.append(f"[{idx_k}] {_format_action_key(ak_k)}{extra} p={sc_k:.2f}")
        elif isinstance(cand, Mapping):
            ak_k = cand.get("action_key", cand.get("action", idx_k))
            sc_k = float(cand.get("prior", cand.get("score", 0.0)))
            cand_lines.append(f"[{idx_k}] {_format_action_key(ak_k)} p={sc_k:.2f}")
        else:
            cand_lines.append(f"[{idx_k}] {_format_action_key(cand)}")

    # Prior level-win summaries (compact domain-general relational deltas from Levels 1..k)
    win_parts: List[str] = []
    if prior_win_summaries:
        for w_idx, w_item in enumerate(list(prior_win_summaries)[:3]):
            ws = _format_prior_win_summary(w_item, w_idx)
            if ws:
                win_parts.append(ws)

    # Compact falsification HUD line (<= 24 tokens) when goal_dsl_mode=True and rules were falsified
    falsified_line: str = ""
    if goal_dsl_mode and falsified_goal_rules:
        f_items: List[str] = []
        seen_f: Set[str] = set()
        for raw_fr in falsified_goal_rules:
            s_fr = re.sub(r"\s+", "", str(raw_fr or "").strip())
            if not s_fr or s_fr in seen_f:
                continue
            cand_line = "FALSIFIED: " + " ".join(f_items + [s_fr])
            if estimate_token_count(cand_line) <= 24:
                f_items.append(s_fr)
                seen_f.add(s_fr)
            elif not f_items:
                pieces = re.findall(r"[A-Za-z0-9_]+|[^\sA-Za-z0-9_]", s_fr)
                trimmed = "".join(pieces[:20])
                if trimmed:
                    f_items.append(trimmed)
                    seen_f.add(trimmed)
                break
        if f_items:
            falsified_line = "FALSIFIED: " + " ".join(f_items)

    subgoal_block = " ".join(SUBGOAL_ARCHETYPE_LABELS)
    if goal_dsl_mode:
        dsl_cue = (
            "GOAL_DSL: @goal_clear(color=C) @goal_contact(color_a=C1,color_b=C2) "
            "@goal_match_color_count(color_a=C1,color_b=C2) @goal_merge(color=C) "
            "@goal_align_bbox(color_a=C1,color_b=C2) @goal_sequence(first_color=C1,then_color=C2) "
            "@goal_match_pattern(color_a=C1,color_b=C2) @goal_uniform_color(color=C)"
        )
        tail_cue = "Verified @goal_* predicates:"
    elif extended_dsl:
        dsl_cue = (
            "DSL: @fluent(color=c,op=conserved|delta_pos|delta_neg,action=a) "
            "@latch_guard(action=a,require_color=c,op=gt|eq,value=0,target_color=c2,effect=change|noop|delta_pos|delta_neg) "
            "@subgoal(x=x,y=y,color=c,weight=1.0) @spatial_focus(y0=y0,x0=x0,y1=y1,x1=x1,weight=2.0) "
            "@hazard_zone(y0,x0,y1,x1,action=a) @operator_delta(action=a,dy=0,dx=1,color=c)"
        )
        tail_cue = "Verified @... rules:"
    else:
        dsl_cue = (
            "DSL: @fluent(color=c,op=conserved|delta_pos|delta_neg) "
            "@latch_guard(action=a,require_color=c,op=gt,value=0,effect=change|noop) "
            "@subgoal(x,y,c,w) @spatial_focus(y0,x0,y1,x1,w)"
        )
        tail_cue = "Best[0-9]: "

    def _assemble_briefing(include_dsl: bool = True) -> str:
        secs: List[str] = [header]
        if topo_hud_lines:
            secs.extend(topo_hud_lines)
        if obj_strs:
            secs.append("OBJ " + " ".join(obj_strs))
        if trans_strs:
            secs.append("TRANS " + " ; ".join(trans_strs))
        if inv_parts:
            secs.append("INV " + " ; ".join(inv_parts))
        if win_parts:
            secs.append("PRIOR_LEVEL_WINS " + " ; ".join(win_parts))
        if falsified_line:
            secs.append(falsified_line)
        secs.append("GOALS " + subgoal_block)
        secs.append("CANDS\n" + ("\n".join(cand_lines) if cand_lines else "[0] A1 p=0.00"))
        if include_dsl:
            secs.append(dsl_cue)
        secs.append(tail_cue)
        return "\n".join(secs)

    briefing = _assemble_briefing(include_dsl=True)

    # Enforce strict token budget (<= max_tokens <= 395) by trimming optional OBJ/TRANS/INV first,
    # preserving TOPO/GAPS/ROLES HUD, GOALS, CANDS, and trailing cue markers.
    budget = min(395, max(120, int(max_tokens)))
    min_obj = 0 if topo_hud_lines else 2
    while estimate_token_count(briefing) > budget and (
        len(obj_strs) > min_obj or len(trans_strs) > 1 or len(inv_parts) > 1 or len(win_parts) > 1
    ):
        if len(obj_strs) > min_obj:
            obj_strs.pop()
        elif len(trans_strs) > 1:
            trans_strs.pop(0)
        elif len(inv_parts) > 1:
            inv_parts.pop()
        elif len(win_parts) > 1:
            win_parts.pop(0)
        briefing = _assemble_briefing(include_dsl=True)

    # Secondary safety guard if still over budget
    if estimate_token_count(briefing) > budget:
        briefing = _assemble_briefing(include_dsl=False)
    while estimate_token_count(briefing) > budget and (len(cand_lines) > 2 or inv_parts):
        if inv_parts:
            inv_parts.pop()
        elif len(cand_lines) > 2:
            cand_lines.pop()
        briefing = _assemble_briefing(include_dsl=False)

    # Final safety guard for ultra-tight custom budgets
    if estimate_token_count(briefing) > budget and trans_strs:
        trans_strs = trans_strs[-1:]
        briefing = _assemble_briefing(include_dsl=False)
    while estimate_token_count(briefing) > budget and len(topo_hud_lines) > 1:
        topo_hud_lines.pop()
        briefing = _assemble_briefing(include_dsl=False)

    return briefing


# ---------------------------------------------------------------------------
# OPINE Ontology-Error & Controllable-Stall Wake Trigger (arXiv:2607.01531)
# ---------------------------------------------------------------------------


class OpineOntologyTracker:
    """
    Lifted interaction-group ontology-error tracker (OPINE-World, arXiv:2607.01531).
    Groups transitions by lifted tuple `j = (entity_type, action_key, local_context)`
    and computes Laplace-smoothed outcome entropy `eta_j` and conflict score `n_j * eta_j`.
    In deterministic 2D POMDPs, any group with >= 2 distinct empirical outcomes diagnoses
    an unobserved hidden latch / fluent (ontology error).
    """

    def __init__(self, num_outcome_classes: int = 4):
        self.m = max(2, int(num_outcome_classes))
        self.group_counts: Dict[Tuple[Any, ...], Counter] = {}
        self.total_surprises: int = 0

    def record(self, group_key: Tuple[Any, ...], outcome_key: Any) -> float:
        """Records `(group_key, outcome_key)` and returns updated `n_j * eta_j` for this group."""
        cnt = self.group_counts.setdefault(group_key, Counter())
        if cnt and outcome_key not in cnt:
            self.total_surprises += 1
        cnt[outcome_key] += 1
        return self.group_ontology_error(group_key)

    def group_ontology_error(self, group_key: Tuple[Any, ...]) -> float:
        cnt = self.group_counts.get(group_key)
        if not cnt:
            return 0.0
        n_j = sum(cnt.values())
        if len(cnt) <= 1:
            return 0.0
        m_eff = max(self.m, len(cnt))
        denom = float(m_eff + n_j)
        probs = [(1.0 + float(c)) / denom for c in cnt.values()]
        rem = m_eff - len(cnt)
        if rem > 0:
            probs.extend([1.0 / denom] * rem)
        ent = -sum(p * math.log(max(1e-12, p)) for p in probs)
        eta_j = ent / math.log(float(m_eff))
        return float(n_j) * float(eta_j)

    def max_ontology_error(self) -> Tuple[float, Optional[Tuple[Any, ...]]]:
        best_err = 0.0
        best_key: Optional[Tuple[Any, ...]] = None
        for gk in self.group_counts:
            err = self.group_ontology_error(gk)
            if err > best_err:
                best_err = err
                best_key = gk
        return best_err, best_key

    def reset(self) -> None:
        self.group_counts.clear()
        self.total_surprises = 0


def should_wake_system2(
    prediction_error: float,
    surprise_count: int,
    recent_state_hashes: Sequence[str],
    clock_ratio: float,
    steps_since_progress: int,
    *,
    ontology_threshold: float = 0.25,
    stall_steps_threshold: int = 12,
    cycle_window: int = 12,
    min_cycle_repeats: int = 2,
    max_cycle_period: int = 4,
    urgent_clock_ratio: float = 0.75,
    jepa_shift_score: Optional[float] = None,
    drift_risk: Optional[float] = None,
    jepa_shift_threshold: float = 0.35,
    drift_risk_threshold: float = 0.45,
    jepa_gate_strict: bool = False,
) -> Tuple[bool, str]:
    """
    Domain-general OPINE (arXiv:2607.01531) + Controllable-Graph Stall + VL-JEPA / Drift-JEPA Wake Trigger.

    Wakes System-2 on:
      1. Ontology-error spike (`prediction_error > ontology_threshold`, i.e., `n_j * eta_j > tau`)
         or repeated deterministic surprise (`surprise_count >= 2` with nonzero prediction error).
      2. Controllable-graph oscillation: exact periodic cycles of period `p in [2, max_cycle_period]`
         (catching 2-cycles `A-B-A-B`, 3-cycles, 4-cycles — not just self-loops!).
      3. Controllable SCC stagnation: low unique-state diversity over the trailing window
         (trapped in a small recurrent basin without advancing).
      4. Sustained progress stall (`steps_since_progress >= stall_steps_threshold`).
      5. Clock-urgency stall (`clock_ratio >= urgent_clock_ratio` with moderate stall).
      6. Optional VL-JEPA callosal rule-shift (`jepa_shift_score >= jepa_shift_threshold`) or
         Drift-JEPA geodesic risk (`drift_risk >= drift_risk_threshold`). When
         `jepa_gate_strict=True` and `jepa_shift_score` is provided, waking is strictly gated
         on these two signals.
    """
    jepa_shift_val: Optional[float] = None
    if jepa_shift_score is not None:
        _sv = float(jepa_shift_score)
        if math.isfinite(_sv):
            jepa_shift_val = _sv

    drift_risk_val: Optional[float] = None
    if drift_risk is not None:
        _dv = float(drift_risk)
        if math.isfinite(_dv):
            drift_risk_val = _dv

    shift_triggered = (
        jepa_shift_val is not None and jepa_shift_val >= float(jepa_shift_threshold)
    )
    drift_triggered = (
        drift_risk_val is not None and drift_risk_val >= float(drift_risk_threshold)
    )

    pred_err = float(prediction_error)
    surprises = int(surprise_count)
    clk = float(clock_ratio)
    stall = int(steps_since_progress)

    base_wake = False
    base_reason = "nominal"

    # 1. Ontology-error spike (n_j * eta_j > tau)
    if pred_err > float(ontology_threshold):
        base_wake, base_reason = True, f"ontology_error_spike({pred_err:.3f}>{ontology_threshold:.2f})"
    elif surprises >= 2 and pred_err > 0.10:
        base_wake, base_reason = True, f"repeated_surprise(n={surprises},err={pred_err:.3f})"

    # 2. Controllable-graph oscillation: detect k-cycles (p = 2..max_cycle_period)
    hashes = list(recent_state_hashes)
    n_h = len(hashes)
    if not base_wake and n_h >= 4:
        for period in range(2, max(2, int(max_cycle_period)) + 1):
            span = period * max(2, int(min_cycle_repeats))
            if n_h >= span:
                tail = hashes[-span:]
                unit = tail[:period]
                # Require at least 2 distinct states in the cycle (genuine oscillation, not self-loop)
                if len(set(unit)) >= 2:
                    is_periodic = all(tail[i] == unit[i % period] for i in range(span))
                    if is_periodic:
                        base_wake, base_reason = True, f"controllable_cycle_p{period}"
                        break

    # 3. Bounded SCC / recurrent-basin stagnation (including self-loops & mixed short loops)
    if not base_wake:
        win = min(n_h, max(6, int(cycle_window)))
        if win >= 6:
            tail_win = hashes[-win:]
            uniq_cnt = len(set(tail_win))
            if uniq_cnt <= max(2, win // 3) and stall >= max(4, win // 2):
                base_wake, base_reason = True, f"controllable_scc_stagnation(uniq={uniq_cnt}/{win})"

    # 4. Sustained progress stall
    if not base_wake and stall >= int(stall_steps_threshold):
        base_wake, base_reason = True, f"progress_stall(steps={stall})"

    # 5. Clock-urgency stall
    if not base_wake and clk >= float(urgent_clock_ratio) and stall >= max(4, int(stall_steps_threshold) // 2):
        base_wake, base_reason = True, f"clock_urgency_stall(clk={clk:.2f},steps={stall})"

    # Strict VL-JEPA selective filter: acts strictly ON TOP of the base OPINE/stall wake
    # condition so Arm D VLM calls <= Arm B VLM calls (0 calls when System-1 is nominal).
    if bool(jepa_gate_strict) and jepa_shift_val is not None:
        if not base_wake:
            return False, "nominal"
        if shift_triggered:
            return True, "vljepa_callosal_shift"
        if drift_triggered:
            return True, "drift_jepa_risk"
        return False, "nominal"

    if base_wake:
        return True, base_reason

    # 6. Additive VL-JEPA callosal shift / Drift-JEPA geodesic risk trigger (non-strict mode)
    if shift_triggered:
        return True, "vljepa_callosal_shift"
    if drift_triggered:
        return True, "drift_jepa_risk"

    return False, "nominal"


# ---------------------------------------------------------------------------
# Replay-Verified Fixed-DSL Parser & 100% Retrodiction Gate
# (Narcissus 2608.25657 + Kepler 2610.00834 / 2611.11057 + TCIRL 2609.07461)
# ---------------------------------------------------------------------------

_DSL_PATTERN = re.compile(
    r"@(fluent|latch_guard|hazard_zone|operator_delta|subgoal_match|subgoal|spatial_focus|"
    r"goal_clear|goal_contact|goal_match_color_count|goal_merge|goal_align_bbox|goal_sequence|"
    r"goal_match_pattern|goal_uniform_color)"
    r"\s*\(((?:\([^()\n]*\)|[^()\n]){1,280})\)",
    flags=re.IGNORECASE,
)


def _parse_color_id(raw: Any) -> Optional[int]:
    """Parses a 16-color grid integer ID in `[0, 15]` (also tolerating `'c4'` strings)."""
    if raw is None or isinstance(raw, bool):
        return None
    if isinstance(raw, (int, np.integer)):
        ci = int(raw)
        return ci if 0 <= ci <= 15 else None
    if isinstance(raw, (float, np.floating)):
        if not math.isfinite(float(raw)):
            return None
        ci = int(round(float(raw)))
        return ci if 0 <= ci <= 15 else None
    s = str(raw).strip().lower()
    if s.startswith("c") and len(s) >= 2 and s[1:].isdigit():
        ci = int(s[1:])
        return ci if 0 <= ci <= 15 else None
    try:
        ci = int(round(float(s)))
        return ci if 0 <= ci <= 15 else None
    except ValueError:
        return None


def _parse_role_name(raw: Any) -> Optional[str]:
    """Parses a valid S16 structural role selector name (or returns None)."""
    if raw is None or isinstance(raw, (bool, int, float, np.integer, np.floating)):
        return None
    s = str(raw).strip().strip("\"'").lower()
    return s if s in VALID_GOAL_ROLES else None

_ACTION6_CALL_RE = re.compile(
    r"^[Aa]?6\s*\(\s*(-?\d+)\s*,\s*(-?\d+)\s*\)$"
)
_ACTION_TUPLE_RE = re.compile(
    r"^\(\s*6\s*,\s*(-?\d+)\s*,\s*(-?\d+)\s*\)$"
)


def _parse_scalar_token(raw: str) -> Any:
    s = raw.strip().strip("\"'")
    if not s:
        return ""
    low = s.lower()
    if low == "true":
        return True
    if low == "false":
        return False
    m6 = _ACTION6_CALL_RE.match(s) or _ACTION_TUPLE_RE.match(s)
    if m6 is not None:
        return (6, int(m6.group(1)), int(m6.group(2)))
    try:
        if "." not in s and "e" not in low:
            return int(s)
        return float(s)
    except ValueError:
        return s


def _split_top_level_commas(arg_str: str) -> List[str]:
    parts: List[str] = []
    cur: List[str] = []
    depth = 0
    for ch in arg_str:
        if ch == "(":
            depth += 1
            cur.append(ch)
        elif ch == ")":
            depth = max(0, depth - 1)
            cur.append(ch)
        elif ch == "," and depth == 0:
            parts.append("".join(cur))
            cur = []
        else:
            cur.append(ch)
    if cur:
        parts.append("".join(cur))
    return parts


def _parse_arg_list(arg_str: str) -> Tuple[List[Any], Dict[str, Any]]:
    pos: List[Any] = []
    kw: Dict[str, Any] = {}
    for part in _split_top_level_commas(arg_str):
        piece = part.strip()
        if not piece:
            continue
        if "=" in piece:
            k, v = piece.split("=", 1)
            kw[k.strip().lower()] = _parse_scalar_token(v)
        else:
            pos.append(_parse_scalar_token(piece))
    return pos, kw


def parse_dsl_hypotheses(text: str) -> List[DSLRule]:
    """
    Parses domain-general System-2 fixed-DSL statements from generated text:
      - `@fluent(name=..., color=<int>, op=<conserved|delta_pos|delta_neg|nonzero|eq|gt|ge|lt|le>, value=<num>)`
      - `@latch_guard(action=<int|str>, require_color=<int>, op=<gt|ge|lt|le|eq|nonzero>, value=<num>, effect=<change|noop|advance|reset|delta_pos|delta_neg>)`
      - `@hazard_zone(y0, x0, y1, x1, action=..., color=...)` or `@hazard_zone(x=..., y=..., radius=..., action=..., color=...)`
      - `@operator_delta(action=..., dy=..., dx=..., color=..., from_color=..., to_color=..., delta=..., op=..., delta_pixels=...)`
      - `@subgoal_match(x=..., y=..., color=..., op=..., archetype=..., action=..., weight=...)`
      - `@subgoal(x, y, color, weight)` or keyword form
      - `@spatial_focus(y0, x0, y1, x1, weight)` or keyword form
    """
    if not text:
        return []
    rules: List[DSLRule] = []
    seen: set = set()

    for m in _DSL_PATTERN.finditer(text):
        kind = m.group(1).lower()
        body = m.group(2).strip()
        pos, kw = _parse_arg_list(body)
        params: Dict[str, Any] = {}

        if kind == "fluent":
            color = kw.get("color", kw.get("c", pos[0] if len(pos) >= 1 and isinstance(pos[0], int) else None))
            op = str(
                kw.get(
                    "op",
                    kw.get(
                        "relation",
                        pos[1] if len(pos) >= 2 else (pos[0] if len(pos) == 1 and isinstance(pos[0], str) else "conserved"),
                    ),
                )
            ).lower()
            value = kw.get("value", kw.get("val", pos[2] if len(pos) >= 3 else 0))
            name = str(kw.get("name", f"fluent_c{color}_{op}"))
            if color is None:
                continue
            try:
                color_i = int(color)
            except (TypeError, ValueError):
                continue
            if not (0 <= color_i <= 15):
                continue
            params = {
                "name": name,
                "color": color_i,
                "op": op,
                "value": float(value) if isinstance(value, (int, float)) else 0.0,
            }
            if "action" in kw:
                params["action"] = kw["action"]

        elif kind == "latch_guard":
            action = kw.get("action", kw.get("act", pos[0] if len(pos) >= 1 else "*"))
            req_color = kw.get("require_color", kw.get("color", kw.get("c", pos[1] if len(pos) >= 2 else None)))
            op = str(kw.get("op", pos[2] if len(pos) >= 3 else "gt")).lower()
            val = kw.get("value", kw.get("val", pos[3] if len(pos) >= 4 else 0))
            effect = str(kw.get("effect", pos[4] if len(pos) >= 5 else "change")).lower()
            if req_color is None:
                continue
            try:
                req_color_i = int(req_color)
            except (TypeError, ValueError):
                continue
            if not (0 <= req_color_i <= 15):
                continue
            params = {
                "action": action,
                "require_color": req_color_i,
                "op": op,
                "value": float(val) if isinstance(val, (int, float)) else 0.0,
                "effect": effect,
            }
            if "target_color" in kw:
                try:
                    tc = int(kw["target_color"])
                    if 0 <= tc <= 15:
                        params["target_color"] = tc
                except (TypeError, ValueError):
                    pass

        elif kind == "hazard_zone":
            action = kw.get("action", kw.get("act", None))
            col_raw = kw.get("color", kw.get("c", None))
            y0 = kw.get("y0", pos[0] if len(pos) >= 4 else None)
            x0 = kw.get("x0", pos[1] if len(pos) >= 4 else None)
            y1 = kw.get("y1", pos[2] if len(pos) >= 4 else None)
            x1 = kw.get("x1", pos[3] if len(pos) >= 4 else None)
            if None in (y0, x0, y1, x1):
                hx = kw.get("x", pos[0] if len(pos) in (2, 3) else None)
                hy = kw.get("y", pos[1] if len(pos) in (2, 3) else None)
                rad = kw.get("radius", kw.get("r", pos[2] if len(pos) == 3 else 0))
                if hx is not None and hy is not None:
                    try:
                        hxi, hyi = int(round(float(hx))), int(round(float(hy)))
                        ri = max(0, int(round(float(rad))))
                    except (TypeError, ValueError):
                        continue
                    if not (0 <= hxi < 64 and 0 <= hyi < 64):
                        continue
                    y0, x0 = max(0, hyi - ri), max(0, hxi - ri)
                    y1, x1 = min(63, hyi + ri), min(63, hxi + ri)
            if None not in (y0, x0, y1, x1):
                try:
                    y0i, x0i, y1i, x1i = (
                        int(round(float(y0))),
                        int(round(float(x0))),
                        int(round(float(y1))),
                        int(round(float(x1))),
                    )
                except (TypeError, ValueError):
                    continue
                if not (0 <= min(y0i, y1i) and max(y0i, y1i) < 64 and 0 <= min(x0i, x1i) and max(x0i, x1i) < 64):
                    continue
                params["y0"] = min(y0i, y1i)
                params["x0"] = min(x0i, x1i)
                params["y1"] = max(y0i, y1i)
                params["x1"] = max(x0i, x1i)
            if action is not None and action not in ("", "*", "any"):
                params["action"] = action
            if col_raw is not None:
                try:
                    ci = int(col_raw)
                except (TypeError, ValueError):
                    continue
                if not (0 <= ci <= 15):
                    continue
                params["color"] = ci
            if not params:
                continue

        elif kind == "operator_delta":
            action = kw.get("action", kw.get("act", pos[0] if len(pos) >= 1 else None))
            if action in (None, "", "*", "any"):
                continue
            if action in (6, "6", "A6", "a6") and "x" in kw and "y" in kw:
                try:
                    action = (6, int(round(float(kw["x"]))), int(round(float(kw["y"]))))
                except (TypeError, ValueError):
                    continue
            params["action"] = action
            has_post = False
            for k_disp in ("dy", "dx"):
                if k_disp in kw:
                    try:
                        params[k_disp] = float(kw[k_disp])
                        has_post = True
                    except (TypeError, ValueError):
                        pass
            col_raw = kw.get("color", kw.get("c", None))
            if col_raw is not None:
                try:
                    ci = int(col_raw)
                except (TypeError, ValueError):
                    continue
                if not (0 <= ci <= 15):
                    continue
                params["color"] = ci
            fc_raw = kw.get("from_color", kw.get("src_color", None))
            tc_raw = kw.get("to_color", kw.get("dst_color", None))
            if fc_raw is not None and tc_raw is not None:
                try:
                    fci, tci = int(fc_raw), int(tc_raw)
                except (TypeError, ValueError):
                    continue
                if not (0 <= fci <= 15 and 0 <= tci <= 15 and fci != tci):
                    continue
                params["from_color"] = fci
                params["to_color"] = tci
                has_post = True
            delta_raw = kw.get("delta", kw.get("color_delta", kw.get("dc", None)))
            if delta_raw is not None:
                try:
                    params["delta"] = float(delta_raw)
                    has_post = True
                except (TypeError, ValueError):
                    pass
            if "op" in kw:
                params["op"] = str(kw["op"]).lower()
                if "color" in params or "delta_pixels" in kw or "dpx" in kw:
                    has_post = True
            dpx_raw = kw.get("delta_pixels", kw.get("dpx", None))
            if dpx_raw is not None:
                try:
                    params["delta_pixels"] = float(dpx_raw)
                    has_post = True
                except (TypeError, ValueError):
                    pass
            for k_b in ("min_delta_pixels", "max_delta_pixels"):
                if k_b in kw:
                    try:
                        params[k_b] = int(round(float(kw[k_b])))
                        has_post = True
                    except (TypeError, ValueError):
                        pass
            if not has_post:
                continue

        elif kind == "subgoal_match":
            wf_raw = kw.get("weight", kw.get("w", 1.0))
            try:
                wf = float(wf_raw)
            except (TypeError, ValueError):
                continue
            if wf <= 0.0:
                continue
            params["weight"] = float(min(5.0, max(0.05, wf)))
            arch_raw = kw.get("archetype", kw.get("goal", kw.get("g", None)))
            if arch_raw is not None:
                s_arch = str(arch_raw).strip().lstrip("[Gg").rstrip("]")
                try:
                    ai = int(s_arch)
                    if 0 <= ai < 5:
                        params["archetype"] = ai
                except (TypeError, ValueError):
                    pass
            if "action" in kw or "act" in kw:
                act_v = kw.get("action", kw.get("act"))
                if act_v not in (None, "", "*", "any"):
                    params["action"] = act_v
            col_raw = kw.get("color", kw.get("target_color", kw.get("c", pos[2] if len(pos) >= 3 else None)))
            if col_raw is not None:
                try:
                    ci = int(col_raw)
                except (TypeError, ValueError):
                    continue
                if not (0 <= ci <= 15):
                    continue
                params["color"] = ci
            if "op" in kw:
                params["op"] = str(kw["op"]).lower()
            if "value" in kw or "val" in kw:
                v_raw = kw.get("value", kw.get("val", 0.0))
                if isinstance(v_raw, (int, float)):
                    params["value"] = float(v_raw)
            sx = kw.get("x", pos[0] if len(pos) in (2, 3, 4) and "y0" not in kw else None)
            sy = kw.get("y", pos[1] if len(pos) in (2, 3, 4) and "y0" not in kw else None)
            if sx is not None and sy is not None:
                try:
                    sxi, syi = int(round(float(sx))), int(round(float(sy)))
                except (TypeError, ValueError):
                    continue
                if not (0 <= sxi < 64 and 0 <= syi < 64):
                    continue
                params["x"] = sxi
                params["y"] = syi
            elif all(k in kw for k in ("y0", "x0", "y1", "x1")):
                try:
                    y0i, x0i, y1i, x1i = (
                        int(round(float(kw["y0"]))),
                        int(round(float(kw["x0"]))),
                        int(round(float(kw["y1"]))),
                        int(round(float(kw["x1"]))),
                    )
                except (TypeError, ValueError):
                    continue
                if not (0 <= min(y0i, y1i) and max(y0i, y1i) < 64 and 0 <= min(x0i, x1i) and max(x0i, x1i) < 64):
                    continue
                params["y0"] = min(y0i, y1i)
                params["x0"] = min(x0i, x1i)
                params["y1"] = max(y0i, y1i)
                params["x1"] = max(x0i, x1i)
            has_spec = any(
                k in params for k in ("action", "x", "y0", "color")
            )
            if not has_spec:
                continue

        elif kind == "subgoal":
            x = kw.get("x", pos[0] if len(pos) >= 1 else None)
            y = kw.get("y", pos[1] if len(pos) >= 2 else None)
            color = kw.get("color", kw.get("c", pos[2] if len(pos) >= 3 else 0))
            weight = kw.get("weight", kw.get("w", pos[3] if len(pos) >= 4 else 1.0))
            if x is None or y is None:
                continue
            try:
                xi = int(round(float(x)))
                yi = int(round(float(y)))
                ci = int(round(float(color)))
                wf = float(weight)
            except (TypeError, ValueError):
                continue
            if not (0 <= xi < 64 and 0 <= yi < 64 and 0 <= ci <= 15 and wf > 0.0):
                continue
            params = {
                "x": xi,
                "y": yi,
                "color": ci,
                "weight": float(min(5.0, max(0.05, wf))),
            }

        elif kind == "spatial_focus":
            y0 = kw.get("y0", pos[0] if len(pos) >= 1 else None)
            x0 = kw.get("x0", pos[1] if len(pos) >= 2 else None)
            y1 = kw.get("y1", pos[2] if len(pos) >= 3 else None)
            x1 = kw.get("x1", pos[3] if len(pos) >= 4 else None)
            weight = kw.get("weight", kw.get("w", pos[4] if len(pos) >= 5 else 1.0))
            if None in (y0, x0, y1, x1):
                continue
            try:
                y0i, x0i, y1i, x1i = (
                    int(round(float(y0))),
                    int(round(float(x0))),
                    int(round(float(y1))),
                    int(round(float(x1))),
                )
                wf = float(weight)
            except (TypeError, ValueError):
                continue
            y0i, y1i = max(0, min(y0i, y1i)), min(63, max(y0i, y1i))
            x0i, x1i = max(0, min(x0i, x1i)), min(63, max(x0i, x1i))
            if wf <= 0.0:
                continue
            params = {
                "y0": y0i,
                "x0": x0i,
                "y1": y1i,
                "x1": x1i,
                "weight": float(min(5.0, max(0.05, wf))),
            }

        elif kind in ("goal_clear", "goal_merge", "goal_uniform_color"):
            raw_c = kw.get("color", kw.get("c", pos[0] if len(pos) >= 1 else None))
            ci = _parse_color_id(raw_c)
            role_n = _parse_role_name(kw.get("role", kw.get("r", None)))
            if role_n is None and ci is None:
                role_n = _parse_role_name(raw_c)
            if ci is None and role_n is None:
                continue
            params = {}
            if ci is not None:
                params["color"] = ci
            if role_n is not None:
                params["role"] = role_n
            if "weight" in kw or "w" in kw:
                try:
                    wf = float(kw.get("weight", kw.get("w", 1.0)))
                    if wf > 0.0 and math.isfinite(wf):
                        params["weight"] = float(min(5.0, max(0.05, wf)))
                except (TypeError, ValueError):
                    pass

        elif kind in ("goal_contact", "goal_match_color_count", "goal_align_bbox", "goal_match_pattern"):
            raw_a = kw.get("color_a", kw.get("a", kw.get("c1", pos[0] if len(pos) >= 1 else None)))
            raw_b = kw.get("color_b", kw.get("b", kw.get("c2", pos[1] if len(pos) >= 2 else None)))
            ca = _parse_color_id(raw_a)
            cb = _parse_color_id(raw_b)
            ra = _parse_role_name(kw.get("role_a", kw.get("ra", None)))
            rb = _parse_role_name(kw.get("role_b", kw.get("rb", None)))
            if ra is None and ca is None:
                ra = _parse_role_name(raw_a)
            if rb is None and cb is None:
                rb = _parse_role_name(raw_b)
            if (ca is None and ra is None) or (cb is None and rb is None):
                continue
            if ca is not None and cb is not None and ca == cb:
                continue
            if ca is None and cb is None and ra == rb:
                continue
            params = {}
            if ca is not None:
                params["color_a"] = ca
            if cb is not None:
                params["color_b"] = cb
            if ra is not None:
                params["role_a"] = ra
            if rb is not None:
                params["role_b"] = rb
            if "weight" in kw or "w" in kw:
                try:
                    wf = float(kw.get("weight", kw.get("w", 1.0)))
                    if wf > 0.0 and math.isfinite(wf):
                        params["weight"] = float(min(5.0, max(0.05, wf)))
                except (TypeError, ValueError):
                    pass

        elif kind == "goal_sequence":
            raw_first = kw.get(
                "first_color",
                kw.get("first", kw.get("color_a", kw.get("c1", pos[0] if len(pos) >= 1 else None))),
            )
            raw_then = kw.get(
                "then_color",
                kw.get("then", kw.get("color_b", kw.get("c2", pos[1] if len(pos) >= 2 else None))),
            )
            c1 = _parse_color_id(raw_first)
            c2 = _parse_color_id(raw_then)
            r1 = _parse_role_name(kw.get("first_role", kw.get("role_a", None)))
            r2 = _parse_role_name(kw.get("then_role", kw.get("role_b", None)))
            if r1 is None and c1 is None:
                r1 = _parse_role_name(raw_first)
            if r2 is None and c2 is None:
                r2 = _parse_role_name(raw_then)
            if (c1 is None and r1 is None) or (c2 is None and r2 is None):
                continue
            if c1 is not None and c2 is not None and c1 == c2:
                continue
            if c1 is None and c2 is None and r1 == r2:
                continue
            params = {}
            if c1 is not None:
                params["first_color"] = c1
            if c2 is not None:
                params["then_color"] = c2
            if r1 is not None:
                params["first_role"] = r1
            if r2 is not None:
                params["then_role"] = r2
            if "weight" in kw or "w" in kw:
                try:
                    wf = float(kw.get("weight", kw.get("w", 1.0)))
                    if wf > 0.0 and math.isfinite(wf):
                        params["weight"] = float(min(5.0, max(0.05, wf)))
                except (TypeError, ValueError):
                    pass

        rule = DSLRule(kind=kind, raw=m.group(0).strip(), params=params)
        sig = rule.signature()
        if sig not in seen:
            seen.add(sig)
            rules.append(rule)

    return rules


def _extract_transition_fields(tr: Any) -> Dict[str, Any]:
    """Duck-typed extractor supporting `ObservedTransition`, dicts, and `TransitionRecord`."""
    if isinstance(tr, Mapping):
        prev_h = str(tr.get("prev_hash", tr.get("state_hash", "")) or "")
        next_h = str(tr.get("next_hash", "") or "")
        prev_f = tr.get("prev_frame", tr.get("frame_before"))
        next_f = tr.get("next_frame", tr.get("frame_after"))
        act = tr.get("action_key", tr.get("action", tr.get("action_id", 0)))
        dpx = tr.get("delta_pixels", tr.get("nope_delta", None))
        cd = tr.get("color_deltas", None)
        prev_counts = tr.get("prev_color_counts", None)
        next_counts = tr.get("next_color_counts", None)
        out_tag = str(tr.get("outcome_tag", "") or "")
        rst = bool(
            tr.get("reset_occurred", tr.get("is_reset", tr.get("is_game_over", False)))
            or out_tag.lower() in ("game_over", "reset", "hazard", "trap")
        )
        adv = bool(tr.get("level_advanced", tr.get("won_level", False)))
    else:
        prev_h = str(getattr(tr, "prev_hash", getattr(tr, "state_hash", "")) or "")
        next_h = str(getattr(tr, "next_hash", "") or "")
        prev_f = getattr(tr, "prev_frame", getattr(tr, "frame_before", None))
        next_f = getattr(tr, "next_frame", getattr(tr, "frame_after", None))
        act = getattr(tr, "action_key", getattr(tr, "action", getattr(tr, "action_id", 0)))
        dpx = getattr(tr, "delta_pixels", getattr(tr, "nope_delta", None))
        cd = getattr(tr, "color_deltas", None)
        prev_counts = getattr(tr, "prev_color_counts", None)
        next_counts = getattr(tr, "next_color_counts", None)
        out_tag = str(getattr(tr, "outcome_tag", "") or "")
        rst = bool(
            getattr(tr, "reset_occurred", getattr(tr, "is_reset", getattr(tr, "is_game_over", False)))
            or out_tag.lower() in ("game_over", "reset", "hazard", "trap")
        )
        adv = bool(getattr(tr, "level_advanced", getattr(tr, "won_level", False)))

    if prev_f is not None:
        prev_f = _normalize_grid_2d(prev_f)
        if prev_counts is None:
            bc = np.bincount(prev_f.ravel(), minlength=16)
            prev_counts = {c: int(bc[c]) for c in range(16)}
    if next_f is not None:
        next_f = _normalize_grid_2d(next_f)
        if next_counts is None:
            bc = np.bincount(next_f.ravel(), minlength=16)
            next_counts = {c: int(bc[c]) for c in range(16)}

    if dpx is None or (
        int(dpx) == 0
        and prev_f is not None
        and next_f is not None
        and prev_f.shape == next_f.shape
    ):
        if prev_f is not None and next_f is not None and prev_f.shape == next_f.shape:
            dpx = int(np.sum(prev_f != next_f))
        elif dpx is None:
            dpx = 0
    if cd is None and prev_counts is not None and next_counts is not None:
        cd = {c: int(next_counts.get(c, 0)) - int(prev_counts.get(c, 0)) for c in range(16)}

    return {
        "prev_hash": prev_h,
        "next_hash": next_h,
        "action_key": act,
        "prev_frame": prev_f,
        "next_frame": next_f,
        "delta_pixels": int(dpx),
        "color_deltas": dict(cd) if cd is not None else {},
        "prev_color_counts": dict(prev_counts) if prev_counts is not None else {},
        "next_color_counts": dict(next_counts) if next_counts is not None else {},
        "outcome_tag": out_tag,
        "reset_occurred": rst,
        "level_advanced": adv,
    }


def _eval_numeric_op(lhs: float, op: str, rhs: float) -> bool:
    if op == "eq":
        return abs(lhs - rhs) < 1e-6
    if op == "gt":
        return lhs > rhs
    if op == "ge":
        return lhs >= rhs
    if op == "lt":
        return lhs < rhs
    if op == "le":
        return lhs <= rhs
    if op == "nonzero":
        return abs(lhs) > 1e-6
    if op == "delta_pos":
        return lhs > 0.0
    if op == "delta_neg":
        return lhs < 0.0
    if op == "conserved":
        return abs(lhs) < 1e-6
    return False


def _is_vacuous_count_predicate(op: str, rhs: float, max_grid_cells: float = 4096.0) -> bool:
    """Rejects tautological pixel-count inequalities (e.g. `count >= 0` or `count <= 4096`)."""
    if op == "ge" and rhs <= 0.0:
        return True
    if op == "gt" and rhs < 0.0:
        return True
    if op == "le" and rhs >= max_grid_cells:
        return True
    if op == "lt" and rhs > max_grid_cells:
        return True
    return False


def _normalize_action_spec(act: Any) -> Any:
    if isinstance(act, str):
        s = act.strip()
        m6 = _ACTION6_CALL_RE.match(s) or _ACTION_TUPLE_RE.match(s)
        if m6 is not None:
            return (6, int(m6.group(1)), int(m6.group(2)))
    if isinstance(act, list) and len(act) == 3:
        return (int(act[0]), int(act[1]), int(act[2]))
    return act


def _action_matches(rule_action: Any, observed_action: Any) -> bool:
    if rule_action in ("*", "any", None, ""):
        return True
    r_act = _normalize_action_spec(rule_action)
    o_act = _normalize_action_spec(observed_action)
    if r_act == o_act:
        return True
    if isinstance(r_act, tuple) and len(r_act) == 3:
        return isinstance(o_act, tuple) and len(o_act) == 3 and tuple(int(v) for v in r_act) == tuple(int(v) for v in o_act)
    # Match integer action family (e.g. `6` matches `(6, x, y)`, `"A1"` matches `1`)
    if isinstance(o_act, tuple) and len(o_act) >= 1:
        if str(r_act).lstrip("Aa") == str(o_act[0]):
            return True
    if str(r_act).lstrip("Aa") == str(o_act).lstrip("Aa"):
        return True
    return False


def _boundary_coords(mask: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Returns `(ys, xs)` of 4-connected boundary pixels of a boolean 2D mask (exact for L1 distance)."""
    if not np.any(mask):
        empty = np.empty(0, dtype=np.int32)
        return empty, empty
    h, w = mask.shape
    interior = np.zeros_like(mask, dtype=bool)
    if h >= 3 and w >= 3:
        interior[1:-1, 1:-1] = (
            mask[1:-1, 1:-1]
            & mask[:-2, 1:-1]
            & mask[2:, 1:-1]
            & mask[1:-1, :-2]
            & mask[1:-1, 2:]
        )
    bmask = mask & (~interior)
    if not np.any(bmask):
        bmask = mask
    ys, xs = np.nonzero(bmask)
    return ys.astype(np.int32), xs.astype(np.int32)


def _min_l1_distance_masks(mask_a: np.ndarray, mask_b: np.ndarray) -> float:
    """Exact minimum 4-connected L1 distance between two non-empty boolean 2D masks."""
    ya, xa = _boundary_coords(mask_a)
    yb, xb = _boundary_coords(mask_b)
    if ya.size == 0 or yb.size == 0:
        return 128.0
    if ya.size * yb.size > 16384:
        step_a = max(1, ya.size // 128)
        step_b = max(1, yb.size // 128)
        ya, xa = ya[::step_a], xa[::step_a]
        yb, xb = yb[::step_b], xb[::step_b]
    dy = np.abs(ya[:, None] - yb[None, :])
    dx = np.abs(xa[:, None] - xb[None, :])
    return float(np.min(dy + dx))


def _count_color_components_and_min_gap(mask: np.ndarray) -> Tuple[int, float]:
    """Counts 4-connected components of a boolean mask and returns `(n_cc, min_inter_cc_l1_gap)`."""
    ys, xs = np.nonzero(mask)
    if ys.size == 0:
        return 0, 64.0
    h, w = mask.shape
    visited = np.zeros((h, w), dtype=bool)
    comp_bounds: List[Tuple[np.ndarray, np.ndarray]] = []
    for y0, x0 in zip(ys.tolist(), xs.tolist()):
        if visited[y0, x0]:
            continue
        stack = [(y0, x0)]
        visited[y0, x0] = True
        c_ys: List[int] = []
        c_xs: List[int] = []
        while stack:
            cy, cx = stack.pop()
            c_ys.append(cy)
            c_xs.append(cx)
            if cy > 0 and mask[cy - 1, cx] and not visited[cy - 1, cx]:
                visited[cy - 1, cx] = True
                stack.append((cy - 1, cx))
            if cy + 1 < h and mask[cy + 1, cx] and not visited[cy + 1, cx]:
                visited[cy + 1, cx] = True
                stack.append((cy + 1, cx))
            if cx > 0 and mask[cy, cx - 1] and not visited[cy, cx - 1]:
                visited[cy, cx - 1] = True
                stack.append((cy, cx - 1))
            if cx + 1 < w and mask[cy, cx + 1] and not visited[cy, cx + 1]:
                visited[cy, cx + 1] = True
                stack.append((cy, cx + 1))
        ay = np.asarray(c_ys, dtype=np.int32)
        ax = np.asarray(c_xs, dtype=np.int32)
        if ay.size > 64:
            step = max(1, ay.size // 64)
            ay, ax = ay[::step], ax[::step]
        comp_bounds.append((ay, ax))
    n_cc = len(comp_bounds)
    if n_cc <= 1:
        return n_cc, 0.0
    min_gap = 128.0
    limit = min(n_cc, 12)
    for i in range(limit):
        yi, xi = comp_bounds[i]
        for j in range(i + 1, limit):
            yj, xj = comp_bounds[j]
            d = float(np.min(np.abs(yi[:, None] - yj[None, :]) + np.abs(xi[:, None] - xj[None, :])))
            if d < min_gap:
                min_gap = d
    return n_cc, max(0.0, min_gap - 1.0)


def _rule_uses_roles(rule: DSLRule) -> bool:
    p = rule.params
    return any(k in p for k in ("role", "role_a", "role_b", "first_role", "then_role"))


def _format_goal_rule_raw(kind: str, params: Mapping[str, Any]) -> str:
    order = (
        "color",
        "role",
        "color_a",
        "color_b",
        "role_a",
        "role_b",
        "first_color",
        "then_color",
        "first_role",
        "then_role",
        "weight",
    )
    parts = [f"{k}={params[k]}" for k in order if k in params]
    return f"@{kind}(" + ", ".join(parts) + ")"


def resolve_goal_rule_colors(
    rule: DSLRule,
    frame_nope: np.ndarray,
    ego_colors: Optional[Iterable[int]] = None,
    moved_colors: Optional[Iterable[int]] = None,
) -> Optional[DSLRule]:
    """
    Re-binds any role selector (`role`, `role_a`, `role_b`, `first_role`, `then_role`) on a
    `@goal_*` `DSLRule` to concrete integer color IDs (`0..15`) on `frame_nope`.

    Returns a new `DSLRule` with concrete integer color parameters, or `None` if a referenced
    role cannot be resolved or resolves to duplicate colors on a binary predicate.
    """
    if rule.kind not in GOAL_DSL_KINDS:
        return None
    p = rule.params
    summary = extract_relational_grid_summary(frame_nope)
    roles = extract_color_roles(summary, ego_colors=ego_colors, moved_colors=moved_colors)

    new_params: Dict[str, Any] = {}
    if "weight" in p:
        new_params["weight"] = float(p["weight"])

    if rule.kind in ("goal_clear", "goal_merge", "goal_uniform_color"):
        if "role" in p:
            col = roles.get(str(p["role"]))
        else:
            col = _parse_color_id(p.get("color"))
        if col is None or not (0 <= int(col) <= 15):
            return None
        new_params["color"] = int(col)

    elif rule.kind in ("goal_contact", "goal_match_color_count", "goal_align_bbox", "goal_match_pattern"):
        ca = roles.get(str(p["role_a"])) if "role_a" in p else _parse_color_id(p.get("color_a"))
        cb = roles.get(str(p["role_b"])) if "role_b" in p else _parse_color_id(p.get("color_b"))
        if ca is None or cb is None or int(ca) == int(cb):
            return None
        new_params["color_a"] = int(ca)
        new_params["color_b"] = int(cb)

    elif rule.kind == "goal_sequence":
        c1 = roles.get(str(p["first_role"])) if "first_role" in p else _parse_color_id(p.get("first_color"))
        c2 = roles.get(str(p["then_role"])) if "then_role" in p else _parse_color_id(p.get("then_color"))
        if c1 is None or c2 is None or int(c1) == int(c2):
            return None
        new_params["first_color"] = int(c1)
        new_params["then_color"] = int(c2)

    return DSLRule(
        kind=rule.kind,
        raw=_format_goal_rule_raw(rule.kind, new_params),
        params=new_params,
        verified=False,
        retrodiction_accuracy=0.0,
        support_count=0,
    )


def abstract_goal_rule_to_roles(
    rule: DSLRule,
    frame_nope: np.ndarray,
    ego_colors: Optional[Iterable[int]] = None,
    moved_colors: Optional[Iterable[int]] = None,
    canonicalize_symmetric: bool = False,
) -> Optional[DSLRule]:
    """
    Lifts a concrete `@goal_*` `DSLRule` to a palette-invariant role-parameterized `DSLRule`
    by matching its color IDs against `extract_color_roles(frame_nope, ...)`.
    Returns `None` if any referenced color cannot be cleanly abstracted to a distinct role.
    """
    if rule.kind not in GOAL_DSL_KINDS:
        return None
    p = rule.params
    summary = extract_relational_grid_summary(frame_nope)
    roles = extract_color_roles(summary, ego_colors=ego_colors, moved_colors=moved_colors)

    if rule.kind == "goal_merge":
        prio = (
            "multi_component",
            "movable_non_ego",
            "rarest_non_ego",
            "matched_pair_minor",
            "matched_pair_major",
            "immobile_target",
            "ego",
        )
    elif rule.kind == "goal_match_color_count":
        prio = (
            "matched_pair_minor",
            "matched_pair_major",
            "movable_non_ego",
            "rarest_non_ego",
            "immobile_target",
            "multi_component",
            "ego",
        )
    elif rule.kind == "goal_match_pattern":
        prio = (
            "movable_non_ego",
            "immobile_target",
            "matched_pair_minor",
            "matched_pair_major",
            "rarest_non_ego",
            "multi_component",
            "ego",
        )
    elif rule.kind == "goal_uniform_color":
        prio = (
            "movable_non_ego",
            "rarest_non_ego",
            "multi_component",
            "matched_pair_minor",
            "matched_pair_major",
            "immobile_target",
            "ego",
        )
    elif rule.kind in ("goal_clear", "goal_sequence"):
        prio = (
            "rarest_non_ego",
            "multi_component",
            "movable_non_ego",
            "immobile_target",
            "matched_pair_minor",
            "matched_pair_major",
            "ego",
        )
    else:
        prio = (
            "ego",
            "movable_non_ego",
            "immobile_target",
            "rarest_non_ego",
            "multi_component",
            "matched_pair_minor",
            "matched_pair_major",
        )

    def _find_role(col: Optional[int], exclude: Optional[set] = None) -> Optional[str]:
        if col is None:
            return None
        ex = exclude or set()
        for rname in prio:
            if rname not in ex and roles.get(rname) == int(col):
                return rname
        return None

    new_params: Dict[str, Any] = {}
    if "weight" in p:
        new_params["weight"] = float(p["weight"])

    if rule.kind in ("goal_clear", "goal_merge", "goal_uniform_color"):
        r_name = p.get("role") if "role" in p else _find_role(_parse_color_id(p.get("color")))
        if not r_name or r_name not in VALID_GOAL_ROLES:
            return None
        new_params["role"] = str(r_name)

    elif rule.kind in ("goal_contact", "goal_match_color_count", "goal_align_bbox", "goal_match_pattern"):
        ra = p.get("role_a") if "role_a" in p else _find_role(_parse_color_id(p.get("color_a")))
        rb = (
            p.get("role_b")
            if "role_b" in p
            else _find_role(_parse_color_id(p.get("color_b")), exclude={ra} if ra else set())
        )
        if not ra or not rb or ra == rb or ra not in VALID_GOAL_ROLES or rb not in VALID_GOAL_ROLES:
            return None
        ra_s, rb_s = str(ra), str(rb)
        if canonicalize_symmetric and VALID_GOAL_ROLES.index(ra_s) > VALID_GOAL_ROLES.index(rb_s):
            ra_s, rb_s = rb_s, ra_s
        new_params["role_a"] = ra_s
        new_params["role_b"] = rb_s

    elif rule.kind == "goal_sequence":
        r1 = p.get("first_role") if "first_role" in p else _find_role(_parse_color_id(p.get("first_color")))
        r2 = (
            p.get("then_role")
            if "then_role" in p
            else _find_role(_parse_color_id(p.get("then_color")), exclude={r1} if r1 else set())
        )
        if not r1 or not r2 or r1 == r2 or r1 not in VALID_GOAL_ROLES or r2 not in VALID_GOAL_ROLES:
            return None
        new_params["first_role"] = str(r1)
        new_params["then_role"] = str(r2)

    return DSLRule(
        kind=rule.kind,
        raw=_format_goal_rule_raw(rule.kind, new_params),
        params=new_params,
        verified=False,
        retrodiction_accuracy=0.0,
        support_count=0,
    )


def _infer_moved_colors_from_tfs(tfs: Sequence[Mapping[str, Any]], bg_color: int) -> Set[int]:
    moved: Set[int] = set()
    for tf in tfs:
        if tf.get("reset_occurred"):
            continue
        pf, nf = tf.get("prev_frame"), tf.get("next_frame")
        if pf is not None and nf is not None and pf.shape == nf.shape:
            diff = pf != nf
            if np.any(diff):
                for c in np.unique(pf[diff]):
                    if int(c) != bg_color:
                        moved.add(int(c))
                for c in np.unique(nf[diff]):
                    if int(c) != bg_color:
                        moved.add(int(c))
        else:
            for c, dv in (tf.get("color_deltas") or {}).items():
                if int(dv) != 0 and int(c) != bg_color:
                    moved.add(int(c))
    return moved


def _goal_rule_referenced_colors(rule: DSLRule) -> List[int]:
    p = rule.params
    if rule.kind in ("goal_clear", "goal_merge", "goal_uniform_color"):
        c = _parse_color_id(p.get("color"))
        return [c] if c is not None else []
    if rule.kind in ("goal_contact", "goal_match_color_count", "goal_align_bbox", "goal_match_pattern"):
        ca = _parse_color_id(p.get("color_a"))
        cb = _parse_color_id(p.get("color_b"))
        return [ca, cb] if (ca is not None and cb is not None) else []
    if rule.kind == "goal_sequence":
        c1 = _parse_color_id(p.get("first_color"))
        c2 = _parse_color_id(p.get("then_color"))
        return [c1, c2] if (c1 is not None and c2 is not None) else []
    return []


def _d4_binary_transforms(mask: np.ndarray) -> List[np.ndarray]:
    """Returns all 8 dihedral (D4) symmetry transforms of a 2D boolean mask."""
    out: List[np.ndarray] = []
    flipped = np.fliplr(mask)
    for k in range(4):
        out.append(np.rot90(mask, k))
        out.append(np.rot90(flipped, k))
    return out


def _detect_static_wall_colors(
    grid: np.ndarray,
    bg: int,
    target_color: int,
    reference_grid: Optional[np.ndarray] = None,
    moved_colors: Optional[Iterable[int]] = None,
) -> Set[int]:
    """
    Identifies static border/wall colors (excluding `bg`, `target_color`, and any color in
    `moved_colors`) via two domain-general geometric invariants (verified invariant against
    `reference_grid` when supplied):
      1. Grid-rim border color: occupies the outer grid perimeter (`>= 4` rim pixels and
         either `>= 25%` of its pixels lie on the rim or it spans `>= min(H, W)//2` rim cells).
      2. Hollow enclosing frame: bounding box strictly encloses `target_color`'s bounding box
         with non-solid fill ratio (`<= 0.75`).
    """
    h, w = grid.shape
    moved_set = {int(c) for c in (moved_colors or ())}
    has_ref = reference_grid is not None and reference_grid.shape == grid.shape
    ref_same_grid = has_ref and bool(np.array_equal(grid, reference_grid))

    tgt_ys, tgt_xs = np.nonzero(grid == target_color)
    has_tgt = tgt_ys.size > 0
    if has_tgt:
        ty0, ty1 = int(tgt_ys.min()), int(tgt_ys.max())
        tx0, tx1 = int(tgt_xs.min()), int(tgt_xs.max())
    else:
        ty0 = ty1 = tx0 = tx1 = 0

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
        if c == bg or c == target_color or counts[c] == 0 or c in moved_set:
            continue
        cmask = grid == c
        if has_ref and not ref_same_grid:
            if not np.array_equal(cmask, reference_grid == c):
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
                    continue

    return walls


def eval_goal_predicate_distance(
    rule: DSLRule,
    grid_2d: np.ndarray,
    *,
    ego_colors: Optional[Iterable[int]] = None,
    moved_colors: Optional[Iterable[int]] = None,
    reference_grid: Optional[np.ndarray] = None,
) -> float:
    """
    Evaluates a non-negative executable A* distance heuristic `h(grid) >= 0.0` (`0.0` at goal
    satisfaction) for any of the 8 DarkSnail `@goal_*` predicates (supporting both literal
    color IDs `0..15` and S16 role selectors).
    """
    grid = _normalize_grid_2d(grid_2d)
    ref_g_norm = _normalize_grid_2d(reference_grid) if reference_grid is not None else None
    eff_rule = rule
    if _rule_uses_roles(rule):
        ref_g = ref_g_norm if ref_g_norm is not None else grid
        resolved = resolve_goal_rule_colors(
            rule, ref_g, ego_colors=ego_colors, moved_colors=moved_colors
        )
        if resolved is None:
            if rule.kind == "goal_merge" and rule.params.get("role") == "multi_component" and reference_grid is None:
                return 0.0
            if rule.kind == "goal_clear" and reference_grid is None:
                s_cur = extract_relational_grid_summary(grid)
                if not s_cur.present_colors:
                    return 0.0
            return 128.0
        eff_rule = resolved

    p = eff_rule.params
    kind = eff_rule.kind

    if kind == "goal_clear":
        c = int(p["color"])
        return float(np.count_nonzero(grid == c))

    if kind == "goal_contact":
        ca, cb = int(p["color_a"]), int(p["color_b"])
        ma = grid == ca
        mb = grid == cb
        na = int(np.count_nonzero(ma))
        nb = int(np.count_nonzero(mb))
        if na == 0 or nb == 0:
            return float(grid.shape[0] + grid.shape[1])
        min_l1 = _min_l1_distance_masks(ma, mb)
        return float(max(0.0, min_l1 - 1.0))

    if kind == "goal_match_color_count":
        ca, cb = int(p["color_a"]), int(p["color_b"])
        na = int(np.count_nonzero(grid == ca))
        nb = int(np.count_nonzero(grid == cb))
        return float(abs(na - nb))

    if kind == "goal_merge":
        c = int(p["color"])
        n_cc, min_gap = _count_color_components_and_min_gap(grid == c)
        if n_cc == 0:
            return 64.0
        if n_cc == 1:
            return 0.0
        return float((n_cc - 1) * 16.0 + 0.25 * min_gap)

    if kind == "goal_align_bbox":
        ca, cb = int(p["color_a"]), int(p["color_b"])
        ya, xa = np.nonzero(grid == ca)
        yb, xb = np.nonzero(grid == cb)
        if ya.size == 0 or yb.size == 0:
            return float(grid.shape[0] + grid.shape[1])
        dist = 0.5 * (
            abs(int(ya.min()) - int(yb.min()))
            + abs(int(xa.min()) - int(xb.min()))
            + abs(int(ya.max()) - int(yb.max()))
            + abs(int(xa.max()) - int(xb.max()))
        )
        return float(dist)

    if kind == "goal_sequence":
        c1, c2 = int(p["first_color"]), int(p["then_color"])
        n1 = int(np.count_nonzero(grid == c1))
        n2 = int(np.count_nonzero(grid == c2))
        if n1 > 0:
            return float(64.0 + float(n1) + 0.5 * float(n2))
        return float(n2)

    if kind == "goal_match_pattern":
        ca, cb = int(p["color_a"]), int(p["color_b"])
        ya, xa = np.nonzero(grid == ca)
        yb, xb = np.nonzero(grid == cb)
        if ya.size == 0 or yb.size == 0:
            return 64.0
        ma_crop = grid[int(ya.min()) : int(ya.max()) + 1, int(xa.min()) : int(xa.max()) + 1] == ca
        mb_crop = grid[int(yb.min()) : int(yb.max()) + 1, int(xb.min()) : int(xb.max()) + 1] == cb

        def _asym_d4_dist(m1: np.ndarray, m2: np.ndarray) -> float:
            h1, w1 = m1.shape
            best_d = float("inf")
            for t_m2 in _d4_binary_transforms(m2):
                h2, w2 = t_m2.shape
                mh = max(h1, h2)
                mw = max(w1, w2)
                p1 = np.zeros((mh, mw), dtype=bool)
                p2 = np.zeros((mh, mw), dtype=bool)
                p1[:h1, :w1] = m1
                p2[:h2, :w2] = t_m2
                inter = int(np.count_nonzero(p1 & p2))
                union = int(np.count_nonzero(p1 | p2))
                if inter == union:
                    return 0.0
                iou = float(inter) / float(max(1, union))
                d_val = (1.0 - iou) * float(max(1, union))
                if d_val < best_d:
                    best_d = d_val
            return float(best_d) if math.isfinite(best_d) else 64.0

        d_ab = _asym_d4_dist(ma_crop, mb_crop)
        if d_ab == 0.0:
            return 0.0
        d_ba = _asym_d4_dist(mb_crop, ma_crop)
        return float(min(d_ab, d_ba))

    if kind == "goal_uniform_color":
        c = int(p["color"])
        counts = np.bincount(grid.ravel(), minlength=16)
        if int(counts[c]) == 0:
            return 64.0
        bg = int(np.argmax(counts))
        walls = _detect_static_wall_colors(
            grid,
            bg=bg,
            target_color=c,
            reference_grid=ref_g_norm,
            moved_colors=moved_colors,
        )
        non_target_mutable = 0
        for col_i in range(16):
            if col_i == bg or col_i == c or col_i in walls:
                continue
            non_target_mutable += int(counts[col_i])
        return float(non_target_mutable)

    raise ValueError(f"Unsupported goal predicate kind: {kind!r}")


def _extract_win_frame_pair(item: Any) -> Optional[Tuple[np.ndarray, np.ndarray]]:
    """Extracts `(F_init, F_win)` from duck-typed prior-win transitions, dicts, or tuples."""
    if isinstance(item, (tuple, list)):
        if len(item) == 2 and item[0] is not None and item[1] is not None:
            return _normalize_grid_2d(item[0]), _normalize_grid_2d(item[1])
        if len(item) >= 4 and item[0] is not None and item[3] is not None:
            return _normalize_grid_2d(item[0]), _normalize_grid_2d(item[3])
        return None
    if isinstance(item, Mapping):
        f_init = item.get(
            "init_frame",
            item.get("frame_init", item.get("F_init", item.get("prev_frame", item.get("frame_before")))),
        )
        f_win = item.get(
            "win_frame",
            item.get("frame_win", item.get("F_win", item.get("next_frame", item.get("frame_after")))),
        )
        if f_init is not None and f_win is not None:
            return _normalize_grid_2d(f_init), _normalize_grid_2d(f_win)
        return None
    f_init = getattr(
        item,
        "init_frame",
        getattr(item, "frame_init", getattr(item, "prev_frame", getattr(item, "frame_before", None))),
    )
    f_win = getattr(
        item,
        "win_frame",
        getattr(item, "frame_win", getattr(item, "next_frame", getattr(item, "frame_after", None))),
    )
    if f_init is not None and f_win is not None:
        return _normalize_grid_2d(f_init), _normalize_grid_2d(f_win)
    return None


def verify_goal_predicate(
    rule: DSLRule,
    observed_transitions: Sequence[Any],
    prior_win_transitions: Optional[Sequence[Any]] = None,
    *,
    ego_colors: Optional[Iterable[int]] = None,
    moved_colors: Optional[Iterable[int]] = None,
    reference_frame: Optional[np.ndarray] = None,
) -> Tuple[bool, float, int]:
    """
    Deterministic Executable Goal-Predicate Verifier (DarkSnail v0.5/v0.6):
      (a) Prior `level_up` consistency: if prior `level_up` frames `(F_init, F_win)` exist
          (from `prior_win_transitions` or `level_advanced=True` transitions), enforces
          `h(F_win) < h(F_init)` or `h(F_win) == 0` on every prior win pair (re-binding
          S16 role selectors cleanly on each prior win's palette!).
      (b) Grounded non-background presence & controllability: every referenced color (or
          role-resolved color on the level's initial frame) must exist on non-background
          `H_nope` pixels, must not be the dominant background color, and at least one
          observed non-reset transition must strictly change `h(grid)`.
    """
    if rule.kind not in GOAL_DSL_KINDS:
        rule.verified = False
        rule.retrodiction_accuracy = 0.0
        rule.support_count = 0
        return False, 0.0, 0

    tfs = [_extract_transition_fields(tr) for tr in (observed_transitions or [])]
    valid_frames: List[np.ndarray] = []
    first_prev_frame: Optional[np.ndarray] = None
    for tf in tfs:
        pf, nf = tf["prev_frame"], tf["next_frame"]
        if pf is not None:
            if first_prev_frame is None:
                first_prev_frame = pf
            valid_frames.append(pf)
        if nf is not None:
            valid_frames.append(nf)

    win_pairs: List[Tuple[np.ndarray, np.ndarray]] = []
    if prior_win_transitions:
        for item in prior_win_transitions:
            pair = _extract_win_frame_pair(item)
            if pair is not None:
                win_pairs.append(pair)
    for tf in tfs:
        if tf["level_advanced"] and tf["next_frame"] is not None:
            f_start = first_prev_frame if first_prev_frame is not None else tf["prev_frame"]
            if f_start is not None:
                win_pairs.append((f_start, tf["next_frame"]))

    if not valid_frames and not win_pairs:
        rule.verified = False
        rule.retrodiction_accuracy = 0.0
        rule.support_count = 0
        return False, 0.0, 0

    bg_source = valid_frames[0] if valid_frames else win_pairs[0][0]
    bg_color = int(np.argmax(np.bincount(bg_source.ravel(), minlength=16)))

    uses_roles = _rule_uses_roles(rule)
    eff_moved: Set[int] = _infer_moved_colors_from_tfs(tfs, bg_color)
    if moved_colors is not None:
        eff_moved.update(int(c) for c in moved_colors if 0 <= int(c) <= 15 and int(c) != bg_color)

    eff_ego: Optional[Iterable[int]] = ego_colors
    if uses_roles and eff_ego is None and eff_moved and "ego" in rule.params.values():
        # When verifying a role rule referencing `ego` without explicit `ego_colors`
        # (e.g., offline verifier-gated training), infer conserved translating foreground color(s).
        conserved_ego: List[int] = []
        for c in sorted(eff_moved):
            saw_move = False
            all_conserved = True
            for tf in tfs:
                if tf["reset_occurred"]:
                    continue
                pf, nf = tf["prev_frame"], tf["next_frame"]
                if pf is None or nf is None or pf.shape != nf.shape:
                    continue
                pm, nm = (pf == c), (nf == c)
                if np.any(pm != nm):
                    saw_move = True
                    if int(np.count_nonzero(pm)) != int(np.count_nonzero(nm)) or int(np.count_nonzero(pm)) == 0:
                        all_conserved = False
                        break
            if saw_move and all_conserved:
                conserved_ego.append(c)
        if conserved_ego:
            eff_ego = conserved_ego

    if uses_roles:
        ref_frame = (
            _normalize_grid_2d(reference_frame)
            if reference_frame is not None
            else (first_prev_frame if first_prev_frame is not None else bg_source)
        )
        eval_rule = resolve_goal_rule_colors(
            rule,
            ref_frame,
            ego_colors=eff_ego,
            moved_colors=eff_moved if eff_moved else None,
        )
        if eval_rule is None:
            rule.verified = False
            rule.retrodiction_accuracy = 0.0
            rule.support_count = 0
            return False, 0.0, 0
    else:
        eval_rule = rule

    ref_colors = _goal_rule_referenced_colors(eval_rule)
    if not ref_colors or any(not (0 <= c <= 15) for c in ref_colors):
        rule.verified = False
        rule.retrodiction_accuracy = 0.0
        rule.support_count = 0
        return False, 0.0, 0

    # Check (b1): all referenced colors must exist on non-background H_nope pixels
    if any(c == bg_color for c in ref_colors):
        rule.verified = False
        rule.retrodiction_accuracy = 0.0
        rule.support_count = 0
        return False, 0.0, 0

    presence_frames = valid_frames if valid_frames else [p[0] for p in win_pairs]
    present_colors: set = set()
    for fr in presence_frames:
        present_colors.update(int(c) for c in np.unique(fr))
    if not all(c in present_colors for c in ref_colors):
        rule.verified = False
        rule.retrodiction_accuracy = 0.0
        rule.support_count = 0
        return False, 0.0, 0

    # Check (b1b): for goal_uniform_color, the target color itself must be mutable/active
    if eval_rule.kind == "goal_uniform_color":
        c_uni = int(eval_rule.params["color"])
        if eff_moved and c_uni not in eff_moved:
            rule.verified = False
            rule.retrodiction_accuracy = 0.0
            rule.support_count = 0
            return False, 0.0, 0

    # Check (b2): empirical controllability — at least one observed non-reset transition changes h(grid)
    # and reject false-positive predicates that already reach exact zero on a non-winning transition.
    ref_frame_eval = (
        _normalize_grid_2d(reference_frame)
        if reference_frame is not None
        else (first_prev_frame if first_prev_frame is not None else bg_source)
    )
    changed_count = 0
    for tf in tfs:
        if tf["reset_occurred"]:
            continue
        pf, nf = tf["prev_frame"], tf["next_frame"]
        if pf is None or nf is None:
            continue
        h_prev = eval_goal_predicate_distance(
            eval_rule, pf, reference_grid=ref_frame_eval, moved_colors=eff_moved
        )
        h_next = eval_goal_predicate_distance(
            eval_rule, nf, reference_grid=ref_frame_eval, moved_colors=eff_moved
        )
        if abs(h_next - h_prev) > 1e-6:
            changed_count += 1
        if (not tf["level_advanced"]) and h_next <= 1e-6:
            rule.verified = False
            rule.retrodiction_accuracy = 0.0
            rule.support_count = 0
            return False, 0.0, 0

    if changed_count == 0:
        rule.verified = False
        rule.retrodiction_accuracy = 0.0
        rule.support_count = 0
        return False, 0.0, 0

    # Check (a): prior level_up consistency — strict monotonic win criterion h(F_win) == 0.0 < h(F_init)
    win_applicable = 0
    win_matched = 0
    for f_init, f_win in win_pairs:
        win_applicable += 1
        w_bg = int(np.argmax(np.bincount(f_init.ravel(), minlength=16)))
        w_moved: Set[int] = set()
        if f_init.shape == f_win.shape:
            w_diff = f_init != f_win
            if np.any(w_diff):
                for c in np.unique(f_init[w_diff]):
                    if int(c) != w_bg:
                        w_moved.add(int(c))
                for c in np.unique(f_win[w_diff]):
                    if int(c) != w_bg:
                        w_moved.add(int(c))
        if uses_roles:
            w_ego = (
                [int(c) for c in ego_colors if int(c) in w_moved]
                if (ego_colors is not None and w_moved)
                else (list(ego_colors) if ego_colors is not None else [])
            )
            if not w_ego and w_moved and "ego" in rule.params.values():
                # Palette-shifted prior win: infer ego as conserved moved foreground color(s)
                c_init_bc = np.bincount(f_init.ravel(), minlength=16)
                c_win_bc = np.bincount(f_win.ravel(), minlength=16)
                conserved_mov = [
                    c for c in sorted(w_moved) if int(c_init_bc[c]) > 0 and int(c_init_bc[c]) == int(c_win_bc[c])
                ]
                if conserved_mov:
                    w_ego = conserved_mov
            w_rule = resolve_goal_rule_colors(
                rule,
                f_init,
                ego_colors=w_ego if w_ego else None,
                moved_colors=w_moved if w_moved else None,
            )
            if w_rule is None:
                continue
        else:
            w_rule = eval_rule
        h_init = eval_goal_predicate_distance(
            w_rule, f_init, reference_grid=f_init, moved_colors=w_moved if w_moved else None
        )
        h_win = eval_goal_predicate_distance(
            w_rule, f_win, reference_grid=f_init, moved_colors=w_moved if w_moved else None
        )
        if rule.kind == "goal_align_bbox":
            if h_win < h_init - 1e-6 and h_win <= 2.0 + 1e-6:
                win_matched += 1
        else:
            if h_win <= 1e-6 and h_init > 1e-6:
                win_matched += 1

    if win_applicable > 0 and win_matched < win_applicable:
        acc_w = float(win_matched) / float(win_applicable)
        rule.verified = False
        rule.retrodiction_accuracy = acc_w
        rule.support_count = changed_count
        return False, acc_w, changed_count

    support = int(changed_count + win_matched)
    rule.verified = True
    rule.retrodiction_accuracy = 1.0
    rule.support_count = support
    if uses_roles:
        setattr(rule, "_bound_rule", eval_rule)
    return True, 1.0, support


def compile_executable_goal_heuristic(
    verified_goal_rules: Sequence[DSLRule],
    *,
    reference_frame: Optional[np.ndarray] = None,
    ego_colors: Optional[Iterable[int]] = None,
    moved_colors: Optional[Iterable[int]] = None,
    falsified_rule_latches: Optional[Iterable[Tuple[Any, Union[str, int]]]] = None,
    selected_rank: Optional[int] = None,
) -> Optional[Callable[..., float]]:
    """
    Compiles verified `@goal_*` DSL rules into a fast executable A* / best-first heuristic
    `h(grid_nope, latch_id=None) -> float` (`>= 0.0`, `0.0` at goal satisfaction). Returns `None`
    if no verified `@goal_*` rules are active.

    Supports per-rule latch-scoped falsification via `falsified_rule_latches`:
      - If a fresh unfalsified rule exists for `latch_id`, falsified rules for that `latch_id`
        are demoted `0.25x` relative to unfalsified rules when evaluating with `latch_id`.
      - If ALL compiled rules are falsified for `latch_id`, `is_falsified_for_latch(latch_id)`
        returns `True` and `effective_weight_for_latch(latch_id)` returns `0.25`.
    """
    active_rules = [
        r
        for r in verified_goal_rules
        if r.kind in GOAL_DSL_KINDS
        and r.verified
        and r.support_count >= 1
        and r.retrodiction_accuracy >= 1.0 - 1e-9
    ]
    if not active_rules:
        return None

    eval_entries: List[Tuple[DSLRule, DSLRule, float, Tuple[str, ...]]] = []
    for r in active_rules:
        eval_r: Optional[DSLRule] = r
        if _rule_uses_roles(r):
            if reference_frame is not None:
                eval_r = resolve_goal_rule_colors(
                    r, reference_frame, ego_colors=ego_colors, moved_colors=moved_colors
                )
            else:
                eval_r = getattr(r, "_bound_rule", r)
        if eval_r is not None:
            keys = tuple(
                dict.fromkeys(
                    (
                        str(r.signature()),
                        str(r.raw).strip(),
                        str(eval_r.signature()),
                        str(eval_r.raw).strip(),
                    )
                )
            )
            eval_entries.append((r, eval_r, float(r.params.get("weight", 1.0)), keys))
    if not eval_entries:
        return None

    w_sum = max(1e-6, sum(w for _, _, w, _ in eval_entries))
    norm_rules = tuple((eval_r, w / w_sum, w, keys) for _, eval_r, w, keys in eval_entries)
    ref_frame_norm = _normalize_grid_2d(reference_frame) if reference_frame is not None else None
    moved_tuple = tuple(int(c) for c in moved_colors) if moved_colors is not None else None

    _falsified_rule_latches: Set[Tuple[str, str]] = set()
    if falsified_rule_latches is not None:
        for f_sig, f_latch in falsified_rule_latches:
            sig_str = str(f_sig.signature()) if isinstance(f_sig, DSLRule) else str(f_sig)
            _falsified_rule_latches.add((sig_str, str(f_latch)))

    def _rule_keys_falsified(keys: Tuple[str, ...], l_key: str) -> bool:
        return any((k, l_key) in _falsified_rule_latches for k in keys)

    def _all_rules_falsified(l_key: str) -> bool:
        return all(_rule_keys_falsified(keys, l_key) for _, _, _, keys in norm_rules)

    _falsified_latches: Set[str] = {
        l_key for _, l_key in _falsified_rule_latches if _all_rules_falsified(l_key)
    }

    def _goal_heuristic(
        grid_2d: np.ndarray,
        latch_id: Optional[Union[str, int]] = None,
    ) -> float:
        g = _normalize_grid_2d(grid_2d)
        if latch_id is None or not _falsified_rule_latches:
            total = 0.0
            for r, w_norm, _, _ in norm_rules:
                total += w_norm * eval_goal_predicate_distance(
                    r, g, reference_grid=ref_frame_norm, moved_colors=moved_tuple
                )
            return float(max(0.0, total))

        l_key = str(latch_id)
        num = 0.0
        den = 0.0
        for r, _, base_w, keys in norm_rules:
            eff_w = (0.25 * base_w) if _rule_keys_falsified(keys, l_key) else base_w
            num += eff_w * eval_goal_predicate_distance(
                r, g, reference_grid=ref_frame_norm, moved_colors=moved_tuple
            )
            den += eff_w
        return float(max(0.0, num / max(1e-8, den)))

    def _mark_vlm_goal_falsified(latch_id: Union[str, int]) -> bool:
        key = str(latch_id)
        was_falsified = (key in _falsified_latches) or _all_rules_falsified(key)
        _falsified_latches.add(key)
        for r_orig, eval_r, _, _ in eval_entries:
            _falsified_rule_latches.add((str(r_orig.signature()), key))
            _falsified_rule_latches.add((str(eval_r.signature()), key))
        return not was_falsified

    def _is_falsified_for_latch(latch_id: Union[str, int]) -> bool:
        key = str(latch_id)
        return (key in _falsified_latches) or _all_rules_falsified(key)

    def _effective_weight_for_latch(latch_id: Union[str, int]) -> float:
        return 0.25 if _is_falsified_for_latch(latch_id) else 1.0

    def _is_rule_falsified_for_latch(rule_sig: Any, latch_id: Union[str, int]) -> bool:
        sig_str = str(rule_sig.signature()) if isinstance(rule_sig, DSLRule) else str(rule_sig)
        return (sig_str, str(latch_id)) in _falsified_rule_latches

    def _eval_for_latch(grid_2d: np.ndarray, latch_id: Union[str, int]) -> float:
        return _goal_heuristic(grid_2d, latch_id=latch_id)

    if selected_rank is not None:
        eff_selected_rank = max(0, int(selected_rank))
    else:
        eff_selected_rank = min(
            max(0, int(getattr(r, "selected_rank", 0))) for r in active_rules
        )

    setattr(_goal_heuristic, "rules", tuple(active_rules))
    setattr(_goal_heuristic, "rule_signatures", tuple(r.signature() for r in active_rules))
    setattr(_goal_heuristic, "selected_rank", int(eff_selected_rank))
    setattr(_goal_heuristic, "_falsified_latches", _falsified_latches)
    setattr(_goal_heuristic, "_falsified_rule_latches", _falsified_rule_latches)
    setattr(_goal_heuristic, "mark_vlm_goal_falsified", _mark_vlm_goal_falsified)
    setattr(_goal_heuristic, "is_falsified_for_latch", _is_falsified_for_latch)
    setattr(_goal_heuristic, "effective_weight_for_latch", _effective_weight_for_latch)
    setattr(_goal_heuristic, "is_rule_falsified_for_latch", _is_rule_falsified_for_latch)
    setattr(_goal_heuristic, "eval_for_latch", _eval_for_latch)
    return _goal_heuristic


def verify_hypothesis_retrodiction(
    rule: DSLRule,
    transition_buffer: Sequence[Any],
    *,
    strict_retrodiction: bool = False,
    prior_win_transitions: Optional[Sequence[Any]] = None,
    ego_colors: Optional[Iterable[int]] = None,
    moved_colors: Optional[Iterable[int]] = None,
    reference_frame: Optional[np.ndarray] = None,
) -> Tuple[bool, float, int]:
    """
    Deterministic 100% Retrodiction Verifier (Kepler, arXiv:2610.00834).

    Checks any proposed `@fluent`, `@latch_guard`, `@hazard_zone`, `@operator_delta`,
    `@subgoal_match`, or `@goal_*` hypothesis against EVERY applicable observed transition in
    `transition_buffer`. A rule is accepted ONLY IF:
      - `support_count >= 1` (at least one non-vacuous applicable empirical observation), AND
      - `matched_count == support_count` (strict 100.0% retrodiction accuracy, zero counterexamples).

    When `strict_retrodiction=True` (`system2_policy="retrodiction_compiler"`), geometric
    `@subgoal` and `@spatial_focus` rules ALSO require non-trivial empirical transition support
    (`support_count >= 1`) and 100.0% non-reset consistency across `transition_buffer`.
    Dispatches `@goal_*` rules directly to `verify_goal_predicate`.
    """
    if rule.kind in GOAL_DSL_KINDS:
        return verify_goal_predicate(
            rule,
            transition_buffer,
            prior_win_transitions=prior_win_transitions,
            ego_colors=ego_colors,
            moved_colors=moved_colors,
            reference_frame=reference_frame,
        )
    if rule.kind in ("subgoal", "spatial_focus"):
        p = rule.params
        if rule.kind == "subgoal":
            ok_bounds = (
                0 <= int(p.get("x", -1)) < 64
                and 0 <= int(p.get("y", -1)) < 64
                and 0 <= int(p.get("color", -1)) <= 15
                and float(p.get("weight", 0.0)) > 0.0
            )
        else:
            ok_bounds = (
                0 <= int(p.get("y0", -1)) <= int(p.get("y1", -1)) < 64
                and 0 <= int(p.get("x0", -1)) <= int(p.get("x1", -1)) < 64
                and float(p.get("weight", 0.0)) > 0.0
            )
        if not ok_bounds:
            rule.verified = False
            rule.retrodiction_accuracy = 0.0
            rule.support_count = 0
            return False, 0.0, 0
        if not strict_retrodiction:
            rule.verified = True
            rule.retrodiction_accuracy = 1.0
            rule.support_count = len(transition_buffer)
            return True, 1.0, rule.support_count
        if not transition_buffer:
            rule.verified = False
            rule.retrodiction_accuracy = 0.0
            rule.support_count = 0
            return False, 0.0, 0

        applicable_sg = 0
        matched_sg = 0
        for tr in transition_buffer:
            tf = _extract_transition_fields(tr)
            pf, nf = tf["prev_frame"], tf["next_frame"]
            if pf is None or nf is None or pf.shape != nf.shape:
                continue
            h_f, w_f = pf.shape
            if rule.kind == "subgoal":
                sx, sy, scol = int(p["x"]), int(p["y"]), int(p["color"])
                if not (0 <= sy < h_f and 0 <= sx < w_f):
                    continue
                ry0, ry1 = max(0, sy - 1), min(h_f, sy + 2)
                rx0, rx1 = max(0, sx - 1), min(w_f, sx + 2)
                if not np.any(pf[ry0:ry1, rx0:rx1] != nf[ry0:ry1, rx0:rx1]):
                    continue
                applicable_sg += 1
                if (not tf["reset_occurred"]) and (tf["level_advanced"] or int(nf[sy, sx]) == scol):
                    matched_sg += 1
            else:
                ry0 = max(0, min(h_f - 1, int(p["y0"])))
                ry1 = max(ry0 + 1, min(h_f, int(p["y1"]) + 1))
                rx0 = max(0, min(w_f - 1, int(p["x0"])))
                rx1 = max(rx0 + 1, min(w_f, int(p["x1"]) + 1))
                if not np.any(pf[ry0:ry1, rx0:rx1] != nf[ry0:ry1, rx0:rx1]):
                    continue
                applicable_sg += 1
                if (not tf["reset_occurred"]) and tf["delta_pixels"] > 0:
                    matched_sg += 1

        acc_sg = float(matched_sg) / float(applicable_sg) if applicable_sg > 0 else 0.0
        ver_sg = (applicable_sg >= 1) and (matched_sg == applicable_sg)
        rule.verified = ver_sg
        rule.retrodiction_accuracy = acc_sg
        rule.support_count = applicable_sg
        return ver_sg, acc_sg, applicable_sg

    if not transition_buffer:
        rule.verified = False
        rule.retrodiction_accuracy = 0.0
        rule.support_count = 0
        return False, 0.0, 0

    applicable = 0
    matched = 0
    p = rule.params

    if rule.kind == "fluent":
        col = int(p["color"])
        op = str(p["op"]).lower()
        val = float(p.get("value", 0.0))
        act_filter = p.get("action", "*")
        if op in ("ge", "gt", "le", "lt") and _is_vacuous_count_predicate(op, val):
            rule.verified = False
            rule.retrodiction_accuracy = 0.0
            rule.support_count = 0
            return False, 0.0, 0

        for tr in transition_buffer:
            tf = _extract_transition_fields(tr)
            if tf["reset_occurred"]:
                continue
            if not _action_matches(act_filter, tf["action_key"]):
                continue
            has_counts = bool(tf["prev_color_counts"] or tf["next_color_counts"])
            col_present = (
                (int(tf["prev_color_counts"].get(col, 0)) > 0 or int(tf["next_color_counts"].get(col, 0)) > 0)
                if has_counts
                else (col in tf["color_deltas"])
            )
            if op in ("conserved", "delta_pos", "delta_neg", "nonzero"):
                if not col_present:
                    continue
                if col not in tf["color_deltas"] and not tf["color_deltas"]:
                    continue
                dc = float(tf["color_deltas"].get(col, 0))
                applicable += 1
                if _eval_numeric_op(dc, op, val):
                    matched += 1
            else:
                counts_map = tf["next_color_counts"] or tf["prev_color_counts"]
                if not counts_map or (strict_retrodiction and not col_present):
                    continue
                cnt_val = float(counts_map.get(col, 0))
                applicable += 1
                if _eval_numeric_op(cnt_val, op, val):
                    matched += 1

    elif rule.kind == "latch_guard":
        act_filter = p.get("action", "*")
        req_col = int(p["require_color"])
        op = str(p["op"]).lower()
        val = float(p.get("value", 0.0))
        effect = str(p.get("effect", "change")).lower()
        targ_col = int(p.get("target_color", req_col))
        if _is_vacuous_count_predicate(op, val):
            rule.verified = False
            rule.retrodiction_accuracy = 0.0
            rule.support_count = 0
            return False, 0.0, 0

        for tr in transition_buffer:
            tf = _extract_transition_fields(tr)
            if not _action_matches(act_filter, tf["action_key"]):
                continue
            prev_counts = tf["prev_color_counts"]
            if not prev_counts:
                continue
            guard_lhs = float(prev_counts.get(req_col, 0))
            if not _eval_numeric_op(guard_lhs, op, val):
                continue

            applicable += 1
            if effect == "change":
                ok = tf["delta_pixels"] > 0 and not tf["reset_occurred"]
            elif effect == "noop":
                ok = tf["delta_pixels"] == 0 and not tf["reset_occurred"]
            elif effect == "advance":
                ok = tf["level_advanced"]
            elif effect == "reset":
                ok = tf["reset_occurred"]
            elif effect == "delta_pos":
                ok = float(tf["color_deltas"].get(targ_col, 0)) > 0.0 and not tf["reset_occurred"]
            elif effect == "delta_neg":
                ok = float(tf["color_deltas"].get(targ_col, 0)) < 0.0 and not tf["reset_occurred"]
            elif effect == "conserved":
                ok = float(tf["color_deltas"].get(targ_col, 0)) == 0.0 and not tf["reset_occurred"]
            else:
                ok = False
            if ok:
                matched += 1

    elif rule.kind == "hazard_zone":
        act_filter = p.get("action", None)
        has_bbox = all(k in p for k in ("y0", "x0", "y1", "x1"))
        col_req = p.get("color", None)

        for tr in transition_buffer:
            tf = _extract_transition_fields(tr)
            ak_obs = _normalize_action_spec(tf["action_key"])
            if act_filter is not None and not _action_matches(act_filter, ak_obs):
                continue
            pf, nf = tf["prev_frame"], tf["next_frame"]
            if has_bbox:
                y0, x0, y1, x1 = int(p["y0"]), int(p["x0"]), int(p["y1"]), int(p["x1"])
                entered_bbox = False
                if isinstance(ak_obs, tuple) and len(ak_obs) == 3 and int(ak_obs[0]) == 6:
                    cx, cy = int(ak_obs[1]), int(ak_obs[2])
                    entered_bbox = (x0 <= cx <= x1) and (y0 <= cy <= y1)
                elif pf is not None and nf is not None and pf.shape == nf.shape:
                    h_f, w_f = pf.shape
                    ry0, ry1 = max(0, min(h_f, y0)), max(0, min(h_f, y1 + 1))
                    rx0, rx1 = max(0, min(w_f, x0)), max(0, min(w_f, x1 + 1))
                    if ry1 > ry0 and rx1 > rx0:
                        entered_bbox = bool(np.any(pf[ry0:ry1, rx0:rx1] != nf[ry0:ry1, rx0:rx1]))
                if not entered_bbox:
                    continue
            if col_req is not None:
                ci = int(col_req)
                if pf is not None:
                    if has_bbox:
                        y0, x0, y1, x1 = int(p["y0"]), int(p["x0"]), int(p["y1"]), int(p["x1"])
                        h_f, w_f = pf.shape
                        sub_p = pf[max(0, y0) : min(h_f, y1 + 1), max(0, x0) : min(w_f, x1 + 1)]
                        if not np.any(sub_p == ci):
                            continue
                    elif isinstance(ak_obs, tuple) and len(ak_obs) == 3 and int(ak_obs[0]) == 6:
                        cx, cy = int(ak_obs[1]), int(ak_obs[2])
                        if not (0 <= cy < pf.shape[0] and 0 <= cx < pf.shape[1] and int(pf[cy, cx]) == ci):
                            continue
                    elif int(tf["prev_color_counts"].get(ci, 0)) <= 0:
                        continue
                elif tf["prev_color_counts"] and int(tf["prev_color_counts"].get(ci, 0)) <= 0:
                    continue

            applicable += 1
            if tf["reset_occurred"] and not tf["level_advanced"]:
                matched += 1

    elif rule.kind == "operator_delta":
        act_filter = p.get("action")
        has_disp = ("dy" in p) or ("dx" in p)
        has_swap = ("from_color" in p) and ("to_color" in p)
        has_col_delta = ("color" in p) and (("delta" in p) or ("op" in p and "delta_pixels" not in p))
        has_dpx = ("delta_pixels" in p) or ("min_delta_pixels" in p) or ("max_delta_pixels" in p)

        # Reject vacuous `min_delta_pixels <= 0` or `delta_pixels >= 0` tautologies
        if not (has_disp or has_swap or has_col_delta):
            if (
                ("min_delta_pixels" in p and int(p["min_delta_pixels"]) <= 0 and "max_delta_pixels" not in p and "delta_pixels" not in p)
                or ("delta_pixels" in p and _is_vacuous_count_predicate(str(p.get("op", "eq")).lower(), float(p["delta_pixels"])))
            ):
                rule.verified = False
                rule.retrodiction_accuracy = 0.0
                rule.support_count = 0
                return False, 0.0, 0

        for tr in transition_buffer:
            tf = _extract_transition_fields(tr)
            if not _action_matches(act_filter, tf["action_key"]):
                continue
            if tf["reset_occurred"]:
                applicable += 1
                continue
            pf, nf = tf["prev_frame"], tf["next_frame"]
            if has_disp and "color" in p:
                ci = int(p["color"])
                if tf["prev_color_counts"] and int(tf["prev_color_counts"].get(ci, 0)) <= 0:
                    continue
            if has_swap:
                fci = int(p["from_color"])
                if tf["prev_color_counts"] and int(tf["prev_color_counts"].get(fci, 0)) <= 0:
                    continue

            applicable += 1
            ok_op = True

            if has_disp:
                if pf is None or nf is None or pf.shape != nf.shape:
                    ok_op = False
                elif "color" in p:
                    ci = int(p["color"])
                    r0s, c0s = np.nonzero(pf == ci)
                    r1s, c1s = np.nonzero(nf == ci)
                    if r0s.size == 0 or r1s.size == 0:
                        ok_op = False
                    else:
                        obs_dy = float(r1s.mean()) - float(r0s.mean())
                        obs_dx = float(c1s.mean()) - float(c0s.mean())
                        if "dy" in p and abs(obs_dy - float(p["dy"])) > 0.51:
                            ok_op = False
                        if "dx" in p and abs(obs_dx - float(p["dx"])) > 0.51:
                            ok_op = False
                else:
                    dy_req = float(p.get("dy", 0.0))
                    dx_req = float(p.get("dx", 0.0))
                    if abs(dy_req) < 1e-6 and abs(dx_req) < 1e-6:
                        ok_op = ok_op and (tf["delta_pixels"] == 0)
                    else:
                        bg_c = int(np.argmax(np.bincount(pf.ravel(), minlength=16)))
                        r0s, c0s = np.nonzero(pf != bg_c)
                        r1s, c1s = np.nonzero(nf != bg_c)
                        if r0s.size == 0 or r1s.size == 0:
                            ok_op = False
                        else:
                            obs_dy = float(r1s.mean()) - float(r0s.mean())
                            obs_dx = float(c1s.mean()) - float(c0s.mean())
                            if "dy" in p and abs(obs_dy - dy_req) > 0.51:
                                ok_op = False
                            if "dx" in p and abs(obs_dx - dx_req) > 0.51:
                                ok_op = False

            if ok_op and has_swap:
                fci, tci = int(p["from_color"]), int(p["to_color"])
                dc_from = int(tf["color_deltas"].get(fci, 0))
                dc_to = int(tf["color_deltas"].get(tci, 0))
                if pf is not None and nf is not None and pf.shape == nf.shape:
                    ok_op = bool(np.any((pf == fci) & (nf == tci))) and dc_from < 0 and dc_to > 0
                else:
                    ok_op = dc_from < 0 and dc_to > 0

            if ok_op and has_col_delta:
                ci = int(p["color"])
                dc = float(tf["color_deltas"].get(ci, 0))
                op_c = str(p.get("op", "eq")).lower()
                rhs_c = float(p.get("delta", 0.0))
                ok_op = _eval_numeric_op(dc, op_c, rhs_c)

            if ok_op and has_dpx:
                dpx_f = float(tf["delta_pixels"])
                if "delta_pixels" in p:
                    op_d = str(p.get("op", "eq")).lower()
                    ok_op = ok_op and _eval_numeric_op(dpx_f, op_d, float(p["delta_pixels"]))
                if "min_delta_pixels" in p:
                    ok_op = ok_op and (tf["delta_pixels"] >= int(p["min_delta_pixels"]))
                if "max_delta_pixels" in p:
                    ok_op = ok_op and (tf["delta_pixels"] <= int(p["max_delta_pixels"]))

            if ok_op:
                matched += 1

    elif rule.kind == "subgoal_match":
        act_filter = p.get("action", None)
        col_req = p.get("color", None)
        op_s = str(p.get("op", "")).lower()
        val_s = float(p.get("value", 0.0))
        has_xy = ("x" in p) and ("y" in p)
        has_bbox = all(k in p for k in ("y0", "x0", "y1", "x1"))

        if op_s and _is_vacuous_count_predicate(op_s, val_s):
            rule.verified = False
            rule.retrodiction_accuracy = 0.0
            rule.support_count = 0
            return False, 0.0, 0

        for tr in transition_buffer:
            tf = _extract_transition_fields(tr)
            pf, nf = tf["prev_frame"], tf["next_frame"]
            if act_filter is not None:
                if not _action_matches(act_filter, tf["action_key"]):
                    continue
                applicable += 1
                if tf["reset_occurred"]:
                    continue
                ok_sm = tf["delta_pixels"] > 0 or tf["level_advanced"]
                if col_req is not None and op_s:
                    dc = float(tf["color_deltas"].get(int(col_req), 0))
                    ok_sm = ok_sm and _eval_numeric_op(dc, op_s, val_s)
                if has_xy and col_req is not None and nf is not None:
                    sx, sy = int(p["x"]), int(p["y"])
                    if 0 <= sy < nf.shape[0] and 0 <= sx < nf.shape[1]:
                        ok_sm = ok_sm and (int(nf[sy, sx]) == int(col_req) or tf["level_advanced"])
                if ok_sm:
                    matched += 1
            elif col_req is not None and op_s:
                if tf["reset_occurred"]:
                    continue
                ci = int(col_req)
                if op_s in ("delta_neg", "delta_pos", "nonzero"):
                    dc = float(tf["color_deltas"].get(ci, 0))
                    if abs(dc) < 1e-6:
                        continue
                    applicable += 1
                    if _eval_numeric_op(dc, op_s, val_s):
                        matched += 1
                elif op_s == "conserved":
                    has_c = int(tf["prev_color_counts"].get(ci, 0)) > 0 or int(tf["next_color_counts"].get(ci, 0)) > 0
                    if not has_c:
                        continue
                    applicable += 1
                    if abs(float(tf["color_deltas"].get(ci, 0))) < 1e-6:
                        matched += 1
                else:
                    counts_map = tf["next_color_counts"] or tf["prev_color_counts"]
                    has_c = int(tf["prev_color_counts"].get(ci, 0)) > 0 or int(tf["next_color_counts"].get(ci, 0)) > 0
                    if not counts_map or not has_c:
                        continue
                    applicable += 1
                    if _eval_numeric_op(float(counts_map.get(ci, 0)), op_s, val_s):
                        matched += 1
            elif has_xy or has_bbox:
                if pf is None or nf is None or pf.shape != nf.shape:
                    continue
                h_f, w_f = pf.shape
                if has_xy:
                    sx, sy = int(p["x"]), int(p["y"])
                    if not (0 <= sy < h_f and 0 <= sx < w_f):
                        continue
                    ry0, ry1 = max(0, sy - 1), min(h_f, sy + 2)
                    rx0, rx1 = max(0, sx - 1), min(w_f, sx + 2)
                else:
                    ry0 = max(0, min(h_f - 1, int(p["y0"])))
                    ry1 = max(ry0 + 1, min(h_f, int(p["y1"]) + 1))
                    rx0 = max(0, min(w_f - 1, int(p["x0"])))
                    rx1 = max(rx0 + 1, min(w_f, int(p["x1"]) + 1))
                if not np.any(pf[ry0:ry1, rx0:rx1] != nf[ry0:ry1, rx0:rx1]):
                    continue
                applicable += 1
                if tf["reset_occurred"]:
                    continue
                ok_sp = tf["delta_pixels"] > 0 or tf["level_advanced"]
                if col_req is not None:
                    ci = int(col_req)
                    if has_xy:
                        ok_sp = ok_sp and (int(nf[int(p["y"]), int(p["x"])]) == ci or tf["level_advanced"])
                    else:
                        ok_sp = ok_sp and (bool(np.any(nf[ry0:ry1, rx0:rx1] == ci)) or tf["level_advanced"])
                if ok_sp:
                    matched += 1

    acc = float(matched) / float(applicable) if applicable > 0 else 0.0
    verified = (applicable >= 1) and (matched == applicable)
    rule.verified = verified
    rule.retrodiction_accuracy = acc
    rule.support_count = applicable
    return verified, acc, applicable


def verify_rules_batch(
    rules: Sequence[DSLRule],
    transition_buffer: Sequence[Any],
    *,
    strict_retrodiction: bool = False,
    prior_win_transitions: Optional[Sequence[Any]] = None,
    ego_colors: Optional[Iterable[int]] = None,
    moved_colors: Optional[Iterable[int]] = None,
    reference_frame: Optional[np.ndarray] = None,
) -> Tuple[List[DSLRule], List[DSLRule]]:
    """Partitions parsed DSL rules into `(verified_rules, rejected_rules)`."""
    verified: List[DSLRule] = []
    rejected: List[DSLRule] = []
    for r in rules:
        ok, _, _ = verify_hypothesis_retrodiction(
            r,
            transition_buffer,
            strict_retrodiction=strict_retrodiction,
            prior_win_transitions=prior_win_transitions,
            ego_colors=ego_colors,
            moved_colors=moved_colors,
            reference_frame=reference_frame,
        )
        if ok:
            verified.append(r)
        else:
            rejected.append(r)
    return verified, rejected


# ---------------------------------------------------------------------------
# Exact Token-Span Alignment (Eliminating Overlapping T_seq // 6 Slicing)
# ---------------------------------------------------------------------------


def locate_token_spans(
    tokenizer: Any,
    text: str,
    markers: Sequence[str],
    *,
    seq_len: Optional[int] = None,
) -> Dict[str, Tuple[int, int]]:
    """
    Maps each marker substring in `markers` to its exact non-overlapping token index span
    `(tok_start, tok_end)` using `return_offsets_mapping=True` when supported, with a
    deterministic prefix-encoding fallback for slow or mock tokenizers.

    Completely eliminates hardcoded overlapping `T_seq // 6` / `T_seq // 4` sequence slicing.
    """
    if not text or not markers:
        return {}

    # 1. Locate exact non-overlapping character spans in `text` for each marker
    char_hits: List[Tuple[int, int, str]] = []
    for marker in markers:
        pos = text.find(marker)
        if pos >= 0:
            char_hits.append((pos, pos + len(marker), marker))
    if not char_hits:
        return {}

    char_hits.sort(key=lambda item: item[0])
    # Extend each marker's semantic span to either end-of-line or start of the next marker
    char_spans: Dict[str, Tuple[int, int]] = {}
    for idx, (c0, c1_marker, marker) in enumerate(char_hits):
        next_marker_start = char_hits[idx + 1][0] if (idx + 1 < len(char_hits)) else len(text)
        nl_pos = text.find("\n", c1_marker)
        if nl_pos == -1:
            nl_pos = len(text)
        c_end = min(next_marker_start, nl_pos)
        if c_end <= c0:
            c_end = c1_marker
        char_spans[marker] = (c0, c_end)

    # 2. Primary fast-tokenizer path: `return_offsets_mapping=True`
    offsets: Optional[List[Tuple[int, int]]] = None
    if tokenizer is not None and callable(tokenizer):
        try:
            enc = tokenizer(text, return_offsets_mapping=True, add_special_tokens=True)
            raw_off = enc.get("offset_mapping", None) if isinstance(enc, Mapping) else getattr(enc, "offset_mapping", None)
            if raw_off is not None:
                # Handle batched shape (1, T, 2) or flat (T, 2)
                if hasattr(raw_off, "tolist"):
                    raw_off = raw_off.tolist()
                if raw_off and isinstance(raw_off[0], (list, tuple)) and raw_off[0] and isinstance(raw_off[0][0], (list, tuple)):
                    raw_off = raw_off[0]
                offsets = [(int(pair[0]), int(pair[1])) for pair in raw_off]
        except Exception:
            offsets = None

    spans: Dict[str, Tuple[int, int]] = {}
    if offsets:
        t_total = len(offsets)
        for marker, (cs, ce) in char_spans.items():
            tok_indices = [
                t_i
                for t_i, (os_i, oe_i) in enumerate(offsets)
                if oe_i > os_i and (oe_i > cs and os_i < ce)
            ]
            if tok_indices:
                spans[marker] = (int(tok_indices[0]), int(tok_indices[-1]) + 1)
            else:
                # Nearest token boundary fallback if marker fell inside a single merged token
                nearest = min(
                    range(t_total),
                    key=lambda t_i: abs(offsets[t_i][0] - cs) if offsets[t_i][1] > offsets[t_i][0] else 10**9,
                )
                spans[marker] = (int(nearest), min(t_total, int(nearest) + 1))
        return _ensure_non_overlapping_spans(spans, seq_len=seq_len or t_total)

    # 3. Deterministic fallback for slow / custom tokenizers without `offset_mapping`
    if tokenizer is not None and hasattr(tokenizer, "encode"):
        try:
            full_ids = tokenizer.encode(text, add_special_tokens=False)
            t_total = len(full_ids)
            if t_total > 0:
                for marker, (cs, ce) in char_spans.items():
                    pref_ids = tokenizer.encode(text[:cs], add_special_tokens=False)
                    upto_ids = tokenizer.encode(text[:ce], add_special_tokens=False)
                    ts = min(max(0, len(pref_ids)), t_total - 1)
                    te = min(t_total, max(ts + 1, len(upto_ids)))
                    spans[marker] = (int(ts), int(te))
                return _ensure_non_overlapping_spans(spans, seq_len=seq_len or t_total)
        except Exception:
            pass

    # 4. Pure character-proportional fallback when no tokenizer is supplied
    total_chars = max(1, len(text))
    t_total = max(len(char_spans), int(seq_len) if seq_len is not None else estimate_token_count(text))
    for marker, (cs, ce) in char_spans.items():
        ts = int((cs * t_total) // total_chars)
        te = max(ts + 1, int(math.ceil((ce * t_total) / float(total_chars))))
        spans[marker] = (min(ts, t_total - 1), min(te, t_total))
    return _ensure_non_overlapping_spans(spans, seq_len=t_total)


def _ensure_non_overlapping_spans(
    spans: Dict[str, Tuple[int, int]],
    seq_len: int,
) -> Dict[str, Tuple[int, int]]:
    """Enforces strictly non-overlapping, valid `[start, end)` token spans in order."""
    if not spans:
        return {}
    ordered = sorted(spans.items(), key=lambda kv: (kv[1][0], kv[1][1]))
    out: Dict[str, Tuple[int, int]] = {}
    cursor = 0
    max_t = max(1, int(seq_len))
    for marker, (ts, te) in ordered:
        s = max(cursor, min(int(ts), max_t - 1))
        e = max(s + 1, min(int(te), max_t))
        if s >= max_t:
            continue
        out[marker] = (s, e)
        cursor = e
    return out


# ---------------------------------------------------------------------------
# Blank-Image Vision-Ablation Contrast Arbiter (arXiv:2606.31257)
# ---------------------------------------------------------------------------


def vision_ablation_contrast(
    logits_with_img: torch.Tensor,
    logits_blank_img: torch.Tensor,
    beta: float = 1.0,
) -> Tuple[torch.Tensor, float]:
    """
    Blank-Image Vision-Ablation Contrastive Arbiter (arXiv:2606.31257).

    Computes:
      - `contrast_logits = logits_with_img + beta * (logits_with_img - logits_blank_img)`
        suppressing ungrounded language-prior logits that persist under a blank image.
      - `vision_margin`: symmetric Jensen-Shannon / Jeffreys divergence (`>= 0.0`) between
        `softmax(logits_with_img)` and `softmax(logits_blank_img)`, measuring genuine visual
        grounding signal (equals `0.0` iff the model ignored the image completely).
    """
    lw = logits_with_img.float()
    lb = logits_blank_img.to(device=lw.device, dtype=torch.float32)

    p_w = F.softmax(lw, dim=-1).clamp(min=1e-12)
    p_b = F.softmax(lb, dim=-1).clamp(min=1e-12)
    m = 0.5 * (p_w + p_b)
    js_div = 0.5 * (
        (p_w * (torch.log(p_w) - torch.log(m))).sum(dim=-1)
        + (p_b * (torch.log(p_b) - torch.log(m))).sum(dim=-1)
    )
    vision_margin = float(js_div.mean().clamp(min=0.0).item())

    delta = lw - lb
    # Adaptive suppression when visual grounding is near-zero: shrink contrast & dampen prior
    if vision_margin < 1e-6:
        contrast_logits = lw.clone()
    else:
        contrast_logits = lw + float(beta) * delta

    return contrast_logits.to(dtype=logits_with_img.dtype), vision_margin


# ---------------------------------------------------------------------------
# Self-Contained bfloat16-Safe Manifold-LoRA / Stiefel Procrustes & TTT-Consolidate
# (arXiv:2607.25299, arXiv:2611.02104)
# ---------------------------------------------------------------------------


def project_stiefel_orthogonal(X: torch.Tensor) -> torch.Tensor:
    """
    Exact Stiefel manifold projection onto `St(n, r) = {X : X^T X = I_r}`.
    Uses optional `fortchuck.project_stiefel` fast path when available, with a
    100% self-contained float32 polar/SVD retraction fallback (safe for bfloat16 inputs).
    """
    orig_dtype = X.dtype
    orig_device = X.device
    X_f = X.detach().to(dtype=torch.float32)

    if _fortchuck is not None and hasattr(_fortchuck, "project_stiefel") and not X.is_cuda:
        try:
            proj_np = _fortchuck.project_stiefel(X_f.cpu().numpy().astype(np.float64))
            return torch.from_numpy(np.asarray(proj_np, dtype=np.float32)).to(
                device=orig_device, dtype=orig_dtype
            )
        except Exception:
            pass

    # Polar factor U @ V^T is the unique nearest point on St(n, r) in Frobenius norm
    U, _, Vh = torch.linalg.svd(X_f, full_matrices=False)
    proj = U @ Vh
    return proj.to(device=orig_device, dtype=orig_dtype)


def cayley_retract_so(R: torch.Tensor, grad_R: torch.Tensor, lr: float = 0.05) -> torch.Tensor:
    """
    Exact Cayley retraction on `SO(r)` preserving `R^T R = I_r` to machine precision:
      `A = skew(grad_R @ R^T)`, `R_new = (I + 0.5*lr*A)^{-1} (I - 0.5*lr*A) R`.
    """
    orig_dtype = R.dtype
    R_f = R.detach().to(dtype=torch.float32)
    G_f = grad_R.detach().to(device=R_f.device, dtype=torch.float32)
    r = R_f.shape[0]
    eye = torch.eye(r, device=R_f.device, dtype=torch.float32)

    # Riemannian gradient in ambient skew-symmetric algebra so(r)
    W = G_f @ R_f.t()
    A = 0.5 * (W - W.t())
    # Clip spectral norm of step for numerical stability
    step = float(lr) * A
    max_norm = float(torch.linalg.norm(step, ord="fro").item())
    if max_norm > 1.0:
        step = step / max_norm

    lhs = eye + 0.5 * step
    rhs = (eye - 0.5 * step) @ R_f
    R_new = torch.linalg.solve(lhs, rhs)
    return R_new.to(dtype=orig_dtype)


class StiefelCallosalAligner:
    """
    Self-contained `bfloat16`-safe Manifold-LoRA / Stiefel Procrustes online Callosal aligner
    on `St(d_in, r) x SO(r)` (default `St(512, 8) x SO(8)`), plus `TTT-Consolidate`
    (arXiv:2611.02104) episodic failure-buffer consolidation.
    """

    def __init__(
        self,
        d_in: int = 512,
        r: int = 8,
        lr: float = 0.05,
        landing_lambda: float = 1.0 / 3.0,
        seed: int = 1729,
        dtype: torch.dtype = torch.float32,
        device: Optional[Union[str, torch.device]] = None,
    ):
        self.d_in = int(d_in)
        self.r = min(int(r), self.d_in)
        self.lr = float(lr)
        self.landing_lambda = float(landing_lambda)
        self.dtype = dtype
        self.device = torch.device(device) if device is not None else torch.device("cpu")

        gen = torch.Generator(device="cpu").manual_seed(int(seed))
        raw_X = torch.randn(self.d_in, self.r, generator=gen, dtype=torch.float32)
        self.X: torch.Tensor = project_stiefel_orthogonal(raw_X).to(device=self.device, dtype=self.dtype)
        self.R: torch.Tensor = torch.eye(self.r, device=self.device, dtype=self.dtype)
        self.consolidation_steps: int = 0

    def project(self, h: torch.Tensor) -> torch.Tensor:
        """Projects Callosal vectors `(..., d_in)` into aligned `R^r` subspace via `h @ X @ R`."""
        X_f = self.X.to(device=h.device, dtype=torch.float32)
        R_f = self.R.to(device=h.device, dtype=torch.float32)
        out = h.float() @ X_f @ R_f
        return out.to(dtype=h.dtype)

    def lift(self, z_r: torch.Tensor) -> torch.Tensor:
        """Isometrically lifts `R^r` vectors back to `R^{d_in}` via `z_r @ R^T @ X^T`."""
        X_f = self.X.to(device=z_r.device, dtype=torch.float32)
        R_f = self.R.to(device=z_r.device, dtype=torch.float32)
        out = z_r.float() @ R_f.t() @ X_f.t()
        return out.to(dtype=z_r.dtype)

    def orthogonality_error(self) -> float:
        """Returns Frobenius Stiefel+SO orthogonality defect `||X^T X - I||_F + ||R^T R - I||_F`."""
        X_f = self.X.detach().float()
        R_f = self.R.detach().float()
        eye = torch.eye(self.r, device=X_f.device, dtype=torch.float32)
        err_x = float(torch.linalg.norm(X_f.t() @ X_f - eye, ord="fro").item())
        err_r = float(torch.linalg.norm(R_f.t() @ R_f - eye, ord="fro").item())
        return err_x + err_r

    def manifold_lora_landing_step(
        self,
        grad_X: torch.Tensor,
        lr: Optional[float] = None,
        retract_tol: float = 1e-5,
    ) -> float:
        """
        `bfloat16`-safe Manifold-LoRA landing update (arXiv:2607.25299):
          `X_{k+1} = X_k - alpha * (g - X sym(X^T g)) - lambda * X (X^T X - I_r)`
        with automatic polar retraction whenever drift exceeds `retract_tol`.
        """
        alpha = float(self.lr if lr is None else lr)
        X_f = self.X.detach().float()
        g_f = grad_X.detach().to(device=X_f.device, dtype=torch.float32)
        eye = torch.eye(self.r, device=X_f.device, dtype=torch.float32)

        xtg = X_f.t() @ g_f
        sym_xtg = 0.5 * (xtg + xtg.t())
        riem_grad = g_f - X_f @ sym_xtg

        # Trust-region clamp on Riemannian tangent step
        g_norm = float(torch.linalg.norm(riem_grad, ord="fro").item())
        if g_norm > 2.0:
            riem_grad = riem_grad * (2.0 / g_norm)

        normal_corr = X_f @ (X_f.t() @ X_f - eye)
        X_next = X_f - alpha * riem_grad - self.landing_lambda * normal_corr

        err = float(torch.linalg.norm(X_next.t() @ X_next - eye, ord="fro").item())
        if err > retract_tol:
            X_next = project_stiefel_orthogonal(X_next)
            err = float(torch.linalg.norm(X_next.t() @ X_next - eye, ord="fro").item())

        self.X = X_next.to(device=self.device, dtype=self.dtype)
        return err

    def procrustes_align(
        self,
        source_feats: torch.Tensor,
        target_feats: torch.Tensor,
        blend: float = 1.0,
    ) -> float:
        """
        Closed-form Orthogonal Procrustes alignment on `St(d_in, r) x SO(r)` minimizing
        `||source_feats @ X @ R - target_feats||_F^2` subject to `X^T X = I_r, R^T R = I_r`.
        """
        S = source_feats.detach().float()
        T = target_feats.detach().float().to(device=S.device)
        if S.ndim == 1:
            S = S.unsqueeze(0)
        if T.ndim == 1:
            T = T.unsqueeze(0)
        if T.shape[-1] < self.r:
            pad = torch.zeros(T.shape[0], self.r - T.shape[-1], device=T.device, dtype=torch.float32)
            T = torch.cat([T, pad], dim=-1)
        elif T.shape[-1] > self.r:
            T = T[:, : self.r]

        # Cross-covariance M = S^T T in R^{d_in x r}
        M = S.t() @ T
        U, _, Vh = torch.linalg.svd(M, full_matrices=False)
        X_star = U @ Vh  # Exact polar solution on St(d_in, r)

        if blend < 1.0:
            X_f = self.X.detach().float().to(device=S.device)
            X_new = project_stiefel_orthogonal((1.0 - float(blend)) * X_f + float(blend) * X_star)
        else:
            X_new = X_star

        # Align SO(r) rotor on projected features
        S_proj = S @ X_new
        C = S_proj.t() @ T
        Ur, _, Vhr = torch.linalg.svd(C, full_matrices=False)
        R_star = Ur @ Vhr
        if float(torch.linalg.det(R_star).item()) < 0.0:
            Ur[:, -1] *= -1.0
            R_star = Ur @ Vhr

        self.X = X_new.to(device=self.device, dtype=self.dtype)
        self.R = R_star.to(device=self.device, dtype=self.dtype)
        return self.orthogonality_error()

    def consolidate_failure_buffer(
        self,
        failure_buffer: Sequence[Mapping[str, Any]],
        n_steps: int = 10,
        lr: Optional[float] = None,
    ) -> Dict[str, float]:
        """
        TTT-Consolidate (arXiv:2611.02104): Runs `n_steps` of coupled Manifold-LoRA (`St(d_in, r)`)
        and Cayley (`SO(r)`) updates over episodic failure/reset pairs `(source, target, weight)`
        to consolidate failure-avoidance geometry into the orthogonal Callosal aligner.
        """
        if not failure_buffer:
            return {
                "steps": 0,
                "initial_loss": 0.0,
                "final_loss": 0.0,
                "orthogonality_error": self.orthogonality_error(),
            }

        src_list: List[torch.Tensor] = []
        tgt_list: List[torch.Tensor] = []
        w_list: List[float] = []
        for item in failure_buffer:
            s = item.get("source", item.get("callosal_vec"))
            t = item.get("target", item.get("target_vec"))
            if s is None or t is None:
                continue
            s_t = torch.as_tensor(s, dtype=torch.float32).reshape(-1)
            t_t = torch.as_tensor(t, dtype=torch.float32).reshape(-1)
            if s_t.numel() != self.d_in:
                s_pad = torch.zeros(self.d_in, dtype=torch.float32)
                n_copy = min(self.d_in, s_t.numel())
                s_pad[:n_copy] = s_t[:n_copy]
                s_t = s_pad
            if t_t.numel() != self.r:
                t_pad = torch.zeros(self.r, dtype=torch.float32)
                n_copy = min(self.r, t_t.numel())
                t_pad[:n_copy] = t_t[:n_copy]
                t_t = t_pad
            src_list.append(s_t)
            tgt_list.append(t_t)
            w_list.append(max(1e-3, float(item.get("weight", 1.0))))

        if not src_list:
            return {
                "steps": 0,
                "initial_loss": 0.0,
                "final_loss": 0.0,
                "orthogonality_error": self.orthogonality_error(),
            }

        S = torch.stack(src_list, dim=0).to(device=self.device)  # (N, d_in)
        T = torch.stack(tgt_list, dim=0).to(device=self.device)  # (N, r)
        W = torch.tensor(w_list, device=self.device, dtype=torch.float32).unsqueeze(-1)  # (N, 1)
        W = W / W.sum().clamp(min=1e-6)

        step_lr = float(self.lr if lr is None else lr)
        init_loss: Optional[float] = None
        final_loss: float = 0.0

        for _ in range(max(1, int(n_steps))):
            X_f = self.X.detach().float()
            R_f = self.R.detach().float()
            pred = (S @ X_f) @ R_f
            diff = pred - T
            loss = float((W * (diff ** 2)).sum().item())
            if init_loss is None:
                init_loss = loss

            # Analytical gradients dL/dX and dL/dR
            weighted_diff = 2.0 * W * diff  # (N, r)
            grad_X = S.t() @ (weighted_diff @ R_f.t())  # (d_in, r)
            grad_R = (S @ X_f).t() @ weighted_diff  # (r, r)

            self.manifold_lora_landing_step(grad_X, lr=step_lr)
            self.R = cayley_retract_so(self.R, grad_R, lr=step_lr)
            self.consolidation_steps += 1

            X_f = self.X.detach().float()
            R_f = self.R.detach().float()
            final_loss = float((W * (((S @ X_f) @ R_f - T) ** 2)).sum().item())

        return {
            "steps": int(n_steps),
            "initial_loss": float(init_loss if init_loss is not None else final_loss),
            "final_loss": float(final_loss),
            "orthogonality_error": self.orthogonality_error(),
        }


# ---------------------------------------------------------------------------
# Zero-Regression Retrodiction Guidance Compiler & Early-Stop DSL Helper
# ---------------------------------------------------------------------------


def _extract_candidate_action_key(cand: Any, fallback_idx: int) -> Any:
    if isinstance(cand, tuple) and len(cand) >= 2:
        return cand[1]
    if isinstance(cand, Mapping):
        return cand.get("action_key", cand.get("action", fallback_idx))
    return cand


def _has_closed_dsl_block_for_early_stop(decoded_suffix: str, max_rules: int = 4) -> bool:
    """
    Returns True once generated text has emitted at least one complete `@rule(...)` block
    followed by a blank line, a non-DSL trailing line after newline, or `max_rules` closed rules.
    """
    if not decoded_suffix or "@" not in decoded_suffix or ")" not in decoded_suffix:
        return False
    matches = list(_DSL_PATTERN.finditer(decoded_suffix))
    if not matches:
        return False
    if len(matches) >= max_rules:
        return True
    last_end = matches[-1].end()
    tail = decoded_suffix[last_end:]
    if not tail:
        return False
    if "\n\n" in tail or "\r\n\r\n" in tail:
        return True
    if "\n" in tail:
        after_nl = tail.split("\n", 1)[1].lstrip(" \t\r")
        # If a new line started with non-`@` prose (or explicit END/EOS marker), halt immediately
        if after_nl and not after_nl.startswith("@"):
            return True
    return False


def _truncate_after_dsl_block(raw_text: str) -> str:
    """Trims trailing non-DSL prose emitted after closed `@rule(...)` lines."""
    if not raw_text:
        return ""
    lines = raw_text.splitlines()
    kept: List[str] = []
    saw_dsl = False
    for ln in lines:
        stripped = ln.strip()
        has_rule = bool(_DSL_PATTERN.search(stripped))
        if has_rule:
            saw_dsl = True
            kept.append(ln)
        elif saw_dsl:
            if not stripped or not stripped.startswith("@"):
                break
            kept.append(ln)
        else:
            kept.append(ln)
    return "\n".join(kept)


class _FallbackStoppingCriteriaList(list):
    """Lightweight callable list matching HuggingFace `StoppingCriteriaList` when transformers is absent."""

    def __call__(self, input_ids: torch.LongTensor, scores: torch.FloatTensor, **kwargs: Any) -> bool:
        return any(bool(crit(input_ids, scores, **kwargs)) for crit in self)


class _HFDSLBlockStopper:
    """Multi-row post-DSL early stopper compatible with HuggingFace `StoppingCriteria`."""

    def __init__(self, tok: Any, p_len: int, extra_stops: Optional[Iterable[int]] = None):
        super().__init__()
        self.tok = tok
        self.p_len = max(0, int(p_len))
        self.triggered = False
        self._stop_token_ids: Set[int] = set()
        for attr in ("eos_token_id", "pad_token_id"):
            val = getattr(tok, attr, None)
            if isinstance(val, (list, tuple, set)):
                for item in val:
                    if item is not None:
                        try:
                            self._stop_token_ids.add(int(item))
                        except (TypeError, ValueError):
                            pass
            elif val is not None:
                try:
                    self._stop_token_ids.add(int(val))
                except (TypeError, ValueError):
                    pass
        if extra_stops is not None:
            for item in extra_stops:
                if item is not None:
                    try:
                        self._stop_token_ids.add(int(item))
                    except (TypeError, ValueError):
                        pass

    def _row_done(self, seq: torch.Tensor) -> bool:
        if len(seq) <= self.p_len:
            return False
        suffix = seq[self.p_len :]
        if self._stop_token_ids:
            try:
                suf_list = suffix.tolist() if hasattr(suffix, "tolist") else list(suffix)
                if any(int(tid) in self._stop_token_ids for tid in suf_list):
                    return True
            except Exception:
                pass
        try:
            txt = str(self.tok.decode(suffix, skip_special_tokens=True))
        except Exception:
            return False
        return _has_closed_dsl_block_for_early_stop(txt)

    def __call__(self, input_ids: torch.LongTensor, scores: torch.FloatTensor, **kwargs: Any) -> bool:
        if input_ids.ndim >= 2:
            n_rows = int(input_ids.shape[0])
            if n_rows <= 0:
                return False
            for row_idx in range(n_rows):
                if not self._row_done(input_ids[row_idx]):
                    return False
            self.triggered = True
            return True
        if self._row_done(input_ids):
            self.triggered = True
            return True
        return False


def _build_dsl_stopping_criteria(
    tokenizer: Any,
    prompt_len: int,
    extra_stop_token_ids: Optional[Iterable[int]] = None,
) -> Optional[Any]:
    """Builds a HuggingFace-compatible `StoppingCriteriaList` for early post-DSL halting."""
    if tokenizer is None or not hasattr(tokenizer, "decode"):
        return None
    try:
        from transformers import StoppingCriteria, StoppingCriteriaList  # type: ignore

        class _HFBoundDSLBlockStopper(_HFDSLBlockStopper, StoppingCriteria):
            pass

        return StoppingCriteriaList([_HFBoundDSLBlockStopper(tokenizer, prompt_len, extra_stop_token_ids)])
    except Exception:
        return _FallbackStoppingCriteriaList([_HFDSLBlockStopper(tokenizer, prompt_len, extra_stop_token_ids)])


def compile_retrodiction_guidance(
    grid_64x64: np.ndarray,
    candidate_actions: Sequence[Any],
    verified_rules: Sequence[DSLRule],
    recent_transitions: Sequence[Any],
    *,
    cur_hash: str = "",
    wake_reason: str = "",
    min_hard_veto_support: int = 3,
) -> Dict[str, Any]:
    """
    Zero-Regression Retrodiction Compiler (`system2_policy="retrodiction_compiler"`):
      - Suppresses all unverified soft VLM digit-logit & Gram priors (`action_priors == {}`
        whenever no 100%-retrodiction-verified rule or empirical hazard/loop applies).
      - Compiles ONLY:
        1. Empirical `game_over`/reset hazard transitions & active 2-cycle/self-loop traps
           observed in `recent_transitions`, and
        2. Non-vacuous `100.0%`-retrodiction-verified DSL rules (`support_count >= 1`,
           `retrodiction_accuracy == 1.0`) whose preconditions hold on `grid_64x64`.
    """
    grid = _normalize_grid_2d(grid_64x64)
    h_grid, w_grid = grid.shape
    cands_list = list(candidate_actions)[:8]
    cand_keys = [_extract_candidate_action_key(c, i) for i, c in enumerate(cands_list)]

    verified_action_vetoes: Dict[Any, str] = {}
    verified_action_bonuses: Dict[Any, float] = {}
    action_priors: Dict[Any, float] = {}
    subgoal_weights = np.full(5, 0.2, dtype=np.float32)
    subgoal_weights_verified = False
    pi_map = np.ones((h_grid, w_grid), dtype=np.float32)
    spatial_map_verified = False

    tfs = [_extract_transition_fields(tr) for tr in recent_transitions]
    effective_cur_hash = str(cur_hash or "")
    if not effective_cur_hash and tfs:
        last_tf = tfs[-1]
        if not last_tf["reset_occurred"] and last_tf["next_hash"]:
            effective_cur_hash = last_tf["next_hash"]
        elif (
            last_tf["reset_occurred"]
            and tfs[0]["prev_hash"]
            and (
                tfs[0]["prev_frame"] is None
                or (tfs[0]["prev_frame"].shape == grid.shape and np.array_equal(tfs[0]["prev_frame"], grid))
            )
        ):
            effective_cur_hash = tfs[0]["prev_hash"]

    # 1. Empirical `game_over` / self-loop / 2-cycle trap vetoes from `recent_transitions`
    for ak in cand_keys:
        cur_matches: List[Dict[str, Any]] = []
        for tf in tfs:
            if not _action_matches(ak, tf["action_key"]):
                continue
            pf = tf["prev_frame"]
            state_eq = False
            if effective_cur_hash and tf["prev_hash"] == effective_cur_hash:
                state_eq = True
            elif pf is not None and pf.shape == grid.shape and np.array_equal(pf, grid):
                state_eq = True
            elif not effective_cur_hash and pf is None and not tf["prev_hash"]:
                state_eq = True
            if state_eq:
                cur_matches.append(tf)

        if cur_matches:
            if all(tf["reset_occurred"] and not tf["level_advanced"] for tf in cur_matches):
                verified_action_vetoes[ak] = "empirical_game_over"
                action_priors[ak] = -3.0
                continue
            if all(
                (not tf["reset_occurred"])
                and (not tf["level_advanced"])
                and tf["delta_pixels"] == 0
                and (not tf["next_hash"] or tf["next_hash"] == tf["prev_hash"])
                for tf in cur_matches
            ):
                verified_action_vetoes[ak] = "empirical_self_loop"
                action_priors[ak] = -2.0
                continue

        # Local 5x5 patch transfer for lethal ACTION6(x, y) clicks
        if isinstance(ak, tuple) and len(ak) == 3 and int(ak[0]) == 6:
            cx, cy = int(ak[1]), int(ak[2])
            if 0 <= cy < h_grid and 0 <= cx < w_grid:
                r0, r1 = max(0, cy - 2), min(h_grid, cy + 3)
                c0, c1 = max(0, cx - 2), min(w_grid, cx + 3)
                cur_patch = grid[r0:r1, c0:c1]
                patch_trials = [
                    tf
                    for tf in tfs
                    if _action_matches(ak, tf["action_key"])
                    and tf["prev_frame"] is not None
                    and tf["prev_frame"].shape == grid.shape
                    and np.array_equal(tf["prev_frame"][r0:r1, c0:c1], cur_patch)
                ]
                if patch_trials and all(
                    tf["reset_occurred"] and not tf["level_advanced"] for tf in patch_trials
                ):
                    verified_action_vetoes[ak] = "empirical_patch_game_over"
                    action_priors[ak] = -3.0

    # Active 2-cycle oscillation trap veto (`A -a1-> B -a2-> A`) when >= 2 candidates exist
    if len(cand_keys) >= 2 and len(tfs) >= 2:
        tf_m1 = tfs[-1]
        tf_m2 = tfs[-2]
        if (
            not tf_m1["reset_occurred"]
            and not tf_m2["reset_occurred"]
            and not tf_m1["level_advanced"]
            and not tf_m2["level_advanced"]
            and tf_m1["next_hash"]
            and tf_m2["prev_hash"]
            and tf_m1["next_hash"] == tf_m2["prev_hash"]
            and tf_m1["prev_hash"] == tf_m2["next_hash"]
            and tf_m1["next_hash"] != tf_m1["prev_hash"]
            and (not effective_cur_hash or effective_cur_hash == tf_m1["next_hash"])
        ):
            confirmed_2cycle = "cycle_p2" in str(wake_reason) or (
                len(tfs) >= 3
                and tfs[-3]["next_hash"] == tf_m1["next_hash"]
                and tfs[-3]["prev_hash"] == tf_m1["prev_hash"]
            )
            if confirmed_2cycle:
                cyc_act = tf_m2["action_key"]
                for ak in cand_keys:
                    if ak not in verified_action_vetoes and _action_matches(cyc_act, ak):
                        verified_action_vetoes[ak] = "empirical_2cycle_trap"
                        action_priors[ak] = -1.5

    # 2. Compile strictly verified (100% retrodiction, support >= 1) symbolic DSL rules
    bc = np.bincount(grid.ravel(), minlength=16)
    cur_counts = {c: int(bc[c]) for c in range(16)}
    yy, xx = np.meshgrid(
        np.arange(h_grid, dtype=np.float32),
        np.arange(w_grid, dtype=np.float32),
        indexing="ij",
    )

    strict_rules = [
        vr
        for vr in verified_rules
        if vr.verified and vr.support_count >= 1 and vr.retrodiction_accuracy >= 1.0 - 1e-9
    ]
    verified_targets: List[Tuple[float, float, Optional[int]]] = []
    for vr in strict_rules:
        if vr.kind in ("subgoal", "subgoal_match") and "x" in vr.params and "y" in vr.params:
            verified_targets.append(
                (float(vr.params["x"]), float(vr.params["y"]), vr.params.get("color"))
            )

    hard_veto_floor = max(1, int(min_hard_veto_support))
    has_discrete_cands = any(
        isinstance(ak, int) and ak in (1, 2, 3, 4, 5) for ak in cand_keys
    )
    tried_from_cur: set = set()
    if effective_cur_hash:
        for tf in tfs:
            if tf["prev_hash"] == effective_cur_hash:
                tried_from_cur.add(_normalize_action_spec(tf["action_key"]))
    arch_boost = np.zeros(5, dtype=np.float32)

    for vr in strict_rules:
        p = vr.params
        if vr.kind == "latch_guard":
            req_col = int(p["require_color"])
            op = str(p["op"]).lower()
            val = float(p.get("value", 0.0))
            effect = str(p.get("effect", "change")).lower()
            if not _eval_numeric_op(float(cur_counts.get(req_col, 0)), op, val):
                continue
            for ak in cand_keys:
                if not _action_matches(p.get("action", "*"), ak):
                    continue
                if effect in ("noop", "reset"):
                    # Prevent under-supported (support < 3) latch rules from poisoning self_loops/game_over_actions
                    if vr.support_count >= hard_veto_floor:
                        verified_action_vetoes[ak] = f"verified_latch_{effect}"
                        action_priors[ak] = -2.5 if effect == "reset" else -2.0
                        verified_action_bonuses.pop(ak, None)
                elif effect in ("advance", "change", "delta_pos", "delta_neg") and ak not in verified_action_vetoes:
                    if vr.support_count >= 2:
                        bonus = 0.45 if effect == "advance" else 0.30
                        verified_action_bonuses[ak] = max(verified_action_bonuses.get(ak, 0.0), bonus)
                        action_priors[ak] = verified_action_bonuses[ak]

        elif vr.kind == "hazard_zone":
            has_bbox = all(k in p for k in ("y0", "x0", "y1", "x1"))
            col_req = p.get("color", None)
            if has_bbox:
                y0, x0, y1, x1 = int(p["y0"]), int(p["x0"]), int(p["y1"]), int(p["x1"])
                ry0, ry1 = max(0, min(h_grid, y0)), max(0, min(h_grid, y1 + 1))
                rx0, rx1 = max(0, min(w_grid, x0)), max(0, min(w_grid, x1 + 1))
                if ry1 > ry0 and rx1 > rx0 and (col_req is None or np.any(grid[ry0:ry1, rx0:rx1] == int(col_req))):
                    pi_map[ry0:ry1, rx0:rx1] *= 0.40
                    spatial_map_verified = True
            if vr.support_count >= hard_veto_floor:
                for ak in cand_keys:
                    act_spec = p.get("action", None)
                    is_hit = False
                    if act_spec is not None and _action_matches(act_spec, ak):
                        if has_bbox and isinstance(ak, tuple) and len(ak) == 3 and int(ak[0]) == 6:
                            cx, cy = int(ak[1]), int(ak[2])
                            is_hit = (int(p["x0"]) <= cx <= int(p["x1"])) and (int(p["y0"]) <= cy <= int(p["y1"]))
                        elif col_req is None or cur_counts.get(int(col_req), 0) > 0:
                            is_hit = True
                    elif act_spec is None and has_bbox and isinstance(ak, tuple) and len(ak) == 3 and int(ak[0]) == 6:
                        cx, cy = int(ak[1]), int(ak[2])
                        if (int(p["x0"]) <= cx <= int(p["x1"])) and (int(p["y0"]) <= cy <= int(p["y1"])):
                            if col_req is None or (0 <= cy < h_grid and 0 <= cx < w_grid and int(grid[cy, cx]) == int(col_req)):
                                is_hit = True
                    if is_hit:
                        verified_action_vetoes[ak] = "verified_hazard_zone"
                        action_priors[ak] = -2.5
                        verified_action_bonuses.pop(ak, None)

        elif vr.kind == "operator_delta":
            if "from_color" in p and cur_counts.get(int(p["from_color"]), 0) <= 0:
                continue
            if "color" in p and ("dy" in p or "dx" in p) and cur_counts.get(int(p["color"]), 0) <= 0:
                continue
            is_noop_op = (
                ("delta_pixels" in p and float(p["delta_pixels"]) == 0.0 and str(p.get("op", "eq")).lower() in ("eq", "le"))
                or ("max_delta_pixels" in p and int(p["max_delta_pixels"]) == 0)
                or (
                    "dy" in p
                    and "dx" in p
                    and abs(float(p["dy"])) < 1e-6
                    and abs(float(p["dx"])) < 1e-6
                    and "from_color" not in p
                    and "delta" not in p
                )
            )
            for ak in cand_keys:
                if not _action_matches(p.get("action"), ak):
                    continue
                if is_noop_op:
                    if vr.support_count >= hard_veto_floor:
                        verified_action_vetoes[ak] = "verified_operator_noop"
                        action_priors[ak] = -1.5
                        verified_action_bonuses.pop(ak, None)
                elif ak not in verified_action_vetoes:
                    bonus = 0.35
                    if ("dy" in p or "dx" in p) and "color" in p and verified_targets:
                        rs_c, cs_c = np.nonzero(grid == int(p["color"]))
                        if rs_c.size > 0:
                            cy_c, cx_c = float(rs_c.mean()), float(cs_c.mean())
                            dy_v, dx_v = float(p.get("dy", 0.0)), float(p.get("dx", 0.0))
                            for tx, ty, _ in verified_targets:
                                if math.hypot((cx_c + dx_v) - tx, (cy_c + dy_v) - ty) + 1e-6 < math.hypot(cx_c - tx, cy_c - ty):
                                    bonus = 0.55
                    verified_action_bonuses[ak] = max(verified_action_bonuses.get(ak, 0.0), bonus)
                    action_priors[ak] = verified_action_bonuses[ak]

        elif vr.kind in ("subgoal_match", "subgoal", "spatial_focus"):
            wf = float(p.get("weight", 1.0))
            if vr.kind == "subgoal_match":
                wf_sp = float(min(0.35, 0.15 * max(0.0, wf)))
                if "archetype" in p:
                    ai = int(p["archetype"])
                    if 0 <= ai < 5:
                        arch_boost[ai] += min(1.5, max(0.0, wf))
                        subgoal_weights_verified = True
                if "x" in p and "y" in p:
                    sx, sy = float(p["x"]), float(p["y"])
                    gauss = np.exp(-((yy - sy) ** 2 + (xx - sx) ** 2) / (2.0 * 3.5 ** 2))
                    pi_map += wf_sp * gauss
                    spatial_map_verified = True
                elif all(k in p for k in ("y0", "x0", "y1", "x1")):
                    y0, x0, y1, x1 = int(p["y0"]), int(p["x0"]), int(p["y1"]), int(p["x1"])
                    pi_map[max(0, y0) : min(h_grid, y1 + 1), max(0, x0) : min(w_grid, x1 + 1)] += wf_sp
                    spatial_map_verified = True
                for ak in cand_keys:
                    if ak in verified_action_vetoes:
                        continue
                    matched_cand = False
                    if p.get("action") is not None and _action_matches(p["action"], ak):
                        matched_cand = True
                    elif isinstance(ak, tuple) and len(ak) == 3 and int(ak[0]) == 6:
                        cx, cy = int(ak[1]), int(ak[2])
                        if "x" in p and "y" in p:
                            if max(abs(cx - int(p["x"])), abs(cy - int(p["y"]))) <= 2:
                                matched_cand = True
                        elif all(k in p for k in ("y0", "x0", "y1", "x1")):
                            if int(p["x0"]) <= cx <= int(p["x1"]) and int(p["y0"]) <= cy <= int(p["y1"]):
                                matched_cand = True
                    if matched_cand:
                        if p.get("action") is not None:
                            bonus = float(min(0.65, 0.45 * max(0.0, wf)))
                        else:
                            bonus = float(min(0.25, 0.15 * max(0.0, wf)))
                        verified_action_bonuses[ak] = max(verified_action_bonuses.get(ak, 0.0), bonus)
                        action_priors[ak] = verified_action_bonuses[ak]
            else:
                # Generic `@subgoal` / `@spatial_focus` rules only certify local pixel motion, NOT
                # global E_target re-weighting or ACTION6 dominance over discrete ACTION1..4.
                # Preserve `spatial_map_verified = False` (preventing E_target distortion on r11l/ft09/cd82)
                # and emit only a bounded click tie-break (<= 0.05) on pure-click boards when strongly
                # supported (support >= 3), localized (area <= 64), and untried at `cur_hash`.
                if has_discrete_cands or vr.support_count < hard_veto_floor:
                    continue
                if vr.kind == "spatial_focus" and all(k in p for k in ("y0", "x0", "y1", "x1")):
                    bbox_area = max(0, int(p["y1"]) - int(p["y0"]) + 1) * max(
                        0, int(p["x1"]) - int(p["x0"]) + 1
                    )
                    if bbox_area > 64:
                        continue
                for ak in cand_keys:
                    if ak in verified_action_vetoes:
                        continue
                    if not (isinstance(ak, tuple) and len(ak) == 3 and int(ak[0]) == 6):
                        continue
                    if _normalize_action_spec(ak) in tried_from_cur:
                        continue
                    cx, cy = int(ak[1]), int(ak[2])
                    matched_click = False
                    if "x" in p and "y" in p:
                        matched_click = max(abs(cx - int(p["x"])), abs(cy - int(p["y"]))) <= 2
                    elif all(k in p for k in ("y0", "x0", "y1", "x1")):
                        matched_click = (
                            int(p["x0"]) <= cx <= int(p["x1"])
                            and int(p["y0"]) <= cy <= int(p["y1"])
                        )
                    if matched_click:
                        bonus = float(min(0.05, 0.025 * max(0.0, wf)))
                        verified_action_bonuses[ak] = max(verified_action_bonuses.get(ak, 0.0), bonus)
                        action_priors[ak] = verified_action_bonuses[ak]

    if subgoal_weights_verified:
        logits_sg = torch.tensor(arch_boost, dtype=torch.float32)
        subgoal_weights = F.softmax(logits_sg, dim=-1).cpu().numpy().astype(np.float32)
    if spatial_map_verified:
        pi_map = np.clip(pi_map, 0.35, 1.50).astype(np.float32)

    return {
        "verified_action_vetoes": verified_action_vetoes,
        "verified_action_bonuses": verified_action_bonuses,
        "action_priors": action_priors,
        "subgoal_weights": subgoal_weights,
        "subgoal_weights_verified": subgoal_weights_verified,
        "spatial_precision_map": pi_map,
        "spatial_map_verified": spatial_map_verified,
    }


# ---------------------------------------------------------------------------
# Main System-2 Orchestrator: `Arc3System2Bridge`
# ---------------------------------------------------------------------------


class Arc3System2Bridge:
    """
    Grounded Multimodal Neuro-Symbolic System-2 Bridge for `DarkSnailArc3Agent`.

    Supports two deliberation policies via `system2_policy`:
      - `"retrodiction_compiler"` (Zero-Regression Iteration-4 Policy; Kepler arXiv:2610.00834):
        Skips the redundant 2nd `out_blank` forward pass (`2x` faster latency), tightens
        default `max_new_tokens=48` with early post-DSL stopping, enforces strict 100.0%
        non-vacuous retrodiction (`support_count >= 1`), and suppresses all unverified soft
        `action_priors` & `subgoal_weights` (`action_priors == {}` unless backed by a
        100%-verified rule or empirical `game_over`/2-cycle hazard veto).
      - `"prior_injection"` (Legacy Soft Callosal Prior Mode):
        Runs 2-pass Blank-Image Vision-Ablation + Pathway A/B soft logit/Gram fusion.
    """

    def __init__(
        self,
        lh_model: Optional[Any] = None,
        tokenizer: Optional[Any] = None,
        processor: Optional[Any] = None,
        hook_layer: int = 29,
        d_callosal: int = 512,
        stiefel_rank: int = 8,
        blueprint_size: int = 256,
        briefing_max_tokens: int = 380,
        vision_ablation_beta: float = 1.0,
        enable_vision_ablation: bool = True,
        enable_dsl_generation: bool = True,
        max_new_tokens: Optional[int] = None,
        ontology_threshold: float = 0.25,
        stall_steps_threshold: int = 12,
        system2_mode: str = "multimodal",
        system2_policy: str = "prior_injection",
        enable_prior_injection: Optional[bool] = None,
        goal_dsl_mode: bool = False,
        goal_dsl_best_of_k: int = 1,
        seed: int = 1729,
    ):
        if enable_prior_injection is not None:
            resolved_policy = "prior_injection" if bool(enable_prior_injection) else "retrodiction_compiler"
        else:
            resolved_policy = str(system2_policy).strip().lower()
        if resolved_policy not in VALID_SYSTEM2_POLICIES:
            raise ValueError(
                f"Unsupported system2_policy={system2_policy!r}; expected one of {VALID_SYSTEM2_POLICIES}"
            )

        self.lh_model = lh_model
        self.tokenizer = tokenizer
        self.processor = processor
        self.hook_layer = int(hook_layer)
        self.d_callosal = int(d_callosal)
        self.stiefel_rank = int(stiefel_rank)
        self.blueprint_size = int(blueprint_size)
        self.briefing_max_tokens = int(briefing_max_tokens)
        self.vision_ablation_beta = float(vision_ablation_beta)
        self.enable_vision_ablation = bool(enable_vision_ablation)
        self.enable_dsl_generation = bool(enable_dsl_generation)
        self.system2_policy = resolved_policy
        self._explicit_max_new_tokens = max_new_tokens is not None
        if max_new_tokens is None:
            self.max_new_tokens = 48 if self.system2_policy == "retrodiction_compiler" else 96
        else:
            self.max_new_tokens = int(max_new_tokens)
        self.ontology_threshold = float(ontology_threshold)
        self.stall_steps_threshold = int(stall_steps_threshold)
        self.system2_mode = str(system2_mode)
        self.goal_dsl_mode = bool(goal_dsl_mode)
        self.goal_dsl_best_of_k = max(1, int(goal_dsl_best_of_k))
        self.seed = int(seed)

        self.ontology_tracker = OpineOntologyTracker()
        self.stiefel_aligner = StiefelCallosalAligner(
            d_in=self.d_callosal,
            r=self.stiefel_rank,
            seed=self.seed,
        )
        self.verified_rules: List[DSLRule] = []
        self.verified_goal_rules: List[DSLRule] = []
        self.carried_goal_rules: List[DSLRule] = []
        self.cumulative_verified_goal_sigs: Set[str] = set()
        self.cumulative_verified_goal_rules_count: int = 0
        self._falsified_rule_latches: Set[Tuple[str, str]] = set()
        self.rejected_rules_count: int = 0
        self.best_of_k_backup_calls: int = 0
        self.best_of_k_backup_hits: int = 0
        self.best_of_k_backup_fallbacks: int = 0
        self.best_of_k_generation_errors: int = 0
        self.best_of_k_candidates_evaluated: int = 0
        self.best_of_k_candidates_rejected_total: int = 0
        self.best_of_k_unique_backup_candidates: int = 0
        self.last_best_of_k_selected_rank: Optional[int] = None
        self.failure_buffer: deque = deque(maxlen=64)
        self.calls_made: int = 0
        self.calls_this_level: int = 0
        self.last_result: Optional[System2DeliberationResult] = None
        self._last_deliberate_grid: Optional[np.ndarray] = None
        self._last_deliberate_init_frame: Optional[np.ndarray] = None
        self._last_deliberate_ego_colors: Optional[Tuple[int, ...]] = None
        self._last_deliberate_moved_colors: Optional[Tuple[int, ...]] = None
        self._last_generation_error: Optional[str] = None

    def attach_model(
        self,
        lh_model: Any,
        tokenizer: Optional[Any] = None,
        processor: Optional[Any] = None,
        hook_layer: Optional[int] = None,
    ) -> None:
        self.lh_model = lh_model
        if tokenizer is not None:
            self.tokenizer = tokenizer
        if processor is not None:
            self.processor = processor
        if hook_layer is not None:
            self.hook_layer = int(hook_layer)

    def reset_game_state(self) -> None:
        """Clears ALL per-game state including `carried_goal_rules` so goals never leak across games."""
        self.calls_made = 0
        self.calls_this_level = 0
        self.rejected_rules_count = 0
        self.best_of_k_backup_calls = 0
        self.best_of_k_backup_hits = 0
        self.best_of_k_backup_fallbacks = 0
        self.best_of_k_generation_errors = 0
        self.best_of_k_candidates_evaluated = 0
        self.best_of_k_candidates_rejected_total = 0
        self.best_of_k_unique_backup_candidates = 0
        self.last_best_of_k_selected_rank = None
        self.ontology_tracker.reset()
        self.verified_rules.clear()
        self.verified_goal_rules.clear()
        self.carried_goal_rules.clear()
        self.cumulative_verified_goal_sigs.clear()
        self.cumulative_verified_goal_rules_count = 0
        self._falsified_rule_latches.clear()
        self.failure_buffer.clear()
        self.last_result = None
        self._last_deliberate_grid = None
        self._last_deliberate_init_frame = None
        self._last_deliberate_ego_colors = None
        self._last_deliberate_moved_colors = None
        self._last_generation_error = None

    def _record_cumulative_verified_goal(self, rule: DSLRule) -> None:
        if rule.kind in GOAL_DSL_KINDS:
            self.cumulative_verified_goal_sigs.add(str(rule.signature()))
            self.cumulative_verified_goal_rules_count = len(self.cumulative_verified_goal_sigs)

    def reset(self) -> None:
        """Alias for `reset_game_state()`."""
        self.reset_game_state()

    def reset_level_state(
        self,
        prev_win_frame: Optional[np.ndarray] = None,
        ego_colors: Optional[Iterable[int]] = None,
        *,
        prev_init_frame: Optional[np.ndarray] = None,
        moved_colors: Optional[Iterable[int]] = None,
        clear_carried: bool = False,
    ) -> None:
        """
        Clears per-level counters & level-local rules while preserving cross-level Stiefel
        alignment, `@fluent` invariants, and promoting verified `@goal_*` rules (both original
        and role-abstracted copies, capped at 6 unique signatures) into `self.carried_goal_rules`.

        Prioritizes `prev_init_frame` over `prev_win_frame` as the primary role-abstraction
        reference so cleared/merged/count-matched colors remain present in their initial roles.
        """
        self.calls_this_level = 0
        self.ontology_tracker.reset()
        self.verified_rules = [r for r in self.verified_rules if r.kind == "fluent"]

        if clear_carried:
            self.carried_goal_rules.clear()
        elif self.verified_goal_rules:
            existing_sigs = {r.signature() for r in self.carried_goal_rules}
            ref_frames: List[np.ndarray] = []
            if prev_init_frame is not None:
                ref_frames.append(_normalize_grid_2d(prev_init_frame))
            if self._last_deliberate_init_frame is not None:
                ref_frames.append(self._last_deliberate_init_frame)
            if self._last_deliberate_grid is not None:
                ref_frames.append(self._last_deliberate_grid)
            if prev_win_frame is not None:
                ref_frames.append(_normalize_grid_2d(prev_win_frame))

            eff_ego = ego_colors if ego_colors is not None else self._last_deliberate_ego_colors
            eff_moved = moved_colors if moved_colors is not None else self._last_deliberate_moved_colors

            for vr in self.verified_goal_rules:
                if vr.kind not in GOAL_DSL_KINDS:
                    continue
                orig_copy = DSLRule(
                    kind=vr.kind,
                    raw=vr.raw,
                    params=dict(vr.params),
                    verified=False,
                    retrodiction_accuracy=0.0,
                    support_count=0,
                )
                sig_orig = orig_copy.signature()
                if sig_orig not in existing_sigs:
                    self.carried_goal_rules.append(orig_copy)
                    existing_sigs.add(sig_orig)

                if not _rule_uses_roles(vr):
                    role_copy: Optional[DSLRule] = None
                    for rf in ref_frames:
                        role_copy = abstract_goal_rule_to_roles(
                            vr, rf, ego_colors=eff_ego, moved_colors=eff_moved
                        )
                        if role_copy is not None:
                            break
                    if role_copy is not None:
                        setattr(role_copy, "_origin_concrete_sig", sig_orig)
                        sig_role = role_copy.signature()
                        if sig_role not in existing_sigs:
                            self.carried_goal_rules.append(role_copy)
                            existing_sigs.add(sig_role)

            if len(self.carried_goal_rules) > 6:
                self.carried_goal_rules = self.carried_goal_rules[-6:]

        self.verified_goal_rules.clear()
        self._falsified_rule_latches.clear()
        self._last_deliberate_grid = None
        self._last_deliberate_init_frame = None
        self._last_deliberate_ego_colors = None
        self._last_deliberate_moved_colors = None

    def get_carried_goal_rules(self) -> List[DSLRule]:
        return list(self.carried_goal_rules)

    def revalidate_carried_goals(
        self,
        frame_init_nope: np.ndarray,
        observed_transitions: Sequence[Any],
        prior_win_transitions: Optional[Sequence[Any]] = None,
        ego_colors: Optional[Iterable[int]] = None,
        moved_colors: Optional[Iterable[int]] = None,
    ) -> List[DSLRule]:
        """
        Zero-VLM-call cross-level goal carryover: re-binds carried role-abstracted and literal
        `@goal_*` rules to `frame_init_nope`'s palette and reactivates any rule passing
        presence, controllability, and prior-win consistency.

        Evaluates role-abstracted rules first; when a role rule re-binds to a different color
        than its concrete origin sibling (partial palette shift), suppresses the stale concrete
        origin rule so it cannot poison Level k+1.
        """
        if not self.carried_goal_rules or not observed_transitions:
            return []

        init_grid = _normalize_grid_2d(frame_init_nope)
        bg_color = int(np.argmax(np.bincount(init_grid.ravel(), minlength=16)))
        tfs = [_extract_transition_fields(tr) for tr in observed_transitions]
        eff_moved = _infer_moved_colors_from_tfs(tfs, bg_color)
        if moved_colors is not None:
            eff_moved.update(int(c) for c in moved_colors if 0 <= int(c) <= 15 and int(c) != bg_color)

        existing_goal_sigs = {r.signature() for r in self.verified_goal_rules}
        existing_rule_sigs = {r.signature() for r in self.verified_rules}
        reactivated: List[DSLRule] = []
        suppressed_concrete_sigs: Set[Tuple[Any, ...]] = set()

        role_carried = [r for r in self.carried_goal_rules if r.kind in GOAL_DSL_KINDS and _rule_uses_roles(r)]
        concrete_carried = [r for r in self.carried_goal_rules if r.kind in GOAL_DSL_KINDS and not _rule_uses_roles(r)]

        for carried in role_carried + concrete_carried:
            uses_roles = _rule_uses_roles(carried)
            if not uses_roles and carried.signature() in suppressed_concrete_sigs:
                continue
            candidate = resolve_goal_rule_colors(
                carried,
                init_grid,
                ego_colors=ego_colors,
                moved_colors=eff_moved if eff_moved else None,
            )
            if candidate is None:
                continue

            if uses_roles:
                # Verify role-transfer consistency against prior wins (each win re-bound to its own palette)
                if prior_win_transitions:
                    role_probe = DSLRule(kind=carried.kind, raw=carried.raw, params=dict(carried.params))
                    ok_role, _, _ = verify_goal_predicate(
                        role_probe,
                        observed_transitions,
                        prior_win_transitions=prior_win_transitions,
                        ego_colors=ego_colors,
                        moved_colors=eff_moved if eff_moved else None,
                        reference_frame=init_grid,
                    )
                    if not ok_role:
                        continue
                ok, _, _ = verify_goal_predicate(
                    candidate,
                    observed_transitions,
                    prior_win_transitions=None,
                    ego_colors=ego_colors,
                    moved_colors=eff_moved if eff_moved else None,
                    reference_frame=init_grid,
                )
            else:
                ok, _, _ = verify_goal_predicate(
                    candidate,
                    observed_transitions,
                    prior_win_transitions=prior_win_transitions,
                    ego_colors=ego_colors,
                    moved_colors=eff_moved if eff_moved else None,
                    reference_frame=init_grid,
                )

            if not ok:
                continue

            sig = candidate.signature()
            if uses_roles:
                origin_sig = getattr(carried, "_origin_concrete_sig", None)
                if origin_sig is not None and origin_sig != sig:
                    suppressed_concrete_sigs.add(origin_sig)

            setattr(candidate, "selected_rank", 0)
            if sig not in existing_goal_sigs:
                self.verified_goal_rules.append(candidate)
                existing_goal_sigs.add(sig)
                self._record_cumulative_verified_goal(candidate)
            if sig not in existing_rule_sigs:
                self.verified_rules.append(candidate)
                existing_rule_sigs.add(sig)
            reactivated.append(candidate)

        return reactivated

    def should_wake(
        self,
        prediction_error: float,
        surprise_count: int,
        recent_state_hashes: Sequence[str],
        clock_ratio: float,
        steps_since_progress: int,
        jepa_shift_score: Optional[float] = None,
        drift_risk: Optional[float] = None,
        jepa_shift_threshold: float = 0.35,
        drift_risk_threshold: float = 0.45,
        jepa_gate_strict: bool = False,
    ) -> Tuple[bool, str]:
        return should_wake_system2(
            prediction_error=prediction_error,
            surprise_count=surprise_count,
            recent_state_hashes=recent_state_hashes,
            clock_ratio=clock_ratio,
            steps_since_progress=steps_since_progress,
            ontology_threshold=self.ontology_threshold,
            stall_steps_threshold=self.stall_steps_threshold,
            jepa_shift_score=jepa_shift_score,
            drift_risk=drift_risk,
            jepa_shift_threshold=jepa_shift_threshold,
            drift_risk_threshold=drift_risk_threshold,
            jepa_gate_strict=jepa_gate_strict,
        )

    def render_blueprint(
        self,
        grid_64x64: np.ndarray,
        components: Optional[Sequence[Any]] = None,
        cursor_pos: Optional[Tuple[int, int]] = None,
        size: Optional[int] = None,
    ) -> Image.Image:
        return render_annotated_blueprint(
            grid_64x64=grid_64x64,
            components=components,
            cursor_pos=cursor_pos,
            size=self.blueprint_size if size is None else int(size),
        )

    def build_briefing(
        self,
        state_summary: Mapping[str, Any],
        recent_transitions: Sequence[Any],
        invariants: Mapping[str, Any] | Sequence[Any],
        candidate_actions: Sequence[Any],
        extended_dsl: Optional[bool] = None,
        prior_win_summaries: Optional[Sequence[Any]] = None,
        goal_dsl_mode: Optional[bool] = None,
        grid_nope: Optional[np.ndarray] = None,
        falsified_goal_rules: Optional[Sequence[str]] = None,
    ) -> str:
        use_ext = (
            (self.system2_policy == "retrodiction_compiler")
            if extended_dsl is None
            else bool(extended_dsl)
        )
        use_goal = self.goal_dsl_mode if goal_dsl_mode is None else bool(goal_dsl_mode)
        return build_measured_guessed_briefing(
            state_summary=state_summary,
            recent_transitions=recent_transitions,
            invariants=invariants,
            candidate_actions=candidate_actions,
            max_tokens=self.briefing_max_tokens,
            extended_dsl=use_ext,
            prior_win_summaries=prior_win_summaries,
            goal_dsl_mode=use_goal,
            grid_nope=grid_nope,
            falsified_goal_rules=falsified_goal_rules,
        )

    def record_failure_episode(
        self,
        callosal_vec: Union[torch.Tensor, np.ndarray],
        target_vec: Union[torch.Tensor, np.ndarray],
        weight: float = 1.0,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> None:
        self.failure_buffer.append(
            {
                "source": torch.as_tensor(callosal_vec, dtype=torch.float32).detach().cpu(),
                "target": torch.as_tensor(target_vec, dtype=torch.float32).detach().cpu(),
                "weight": float(weight),
                "metadata": dict(metadata) if metadata else {},
            }
        )

    def consolidate_on_reset(
        self,
        n_steps: int = 10,
        lr: Optional[float] = None,
    ) -> Dict[str, float]:
        """Runs `TTT-Consolidate` sweep over recorded failure/reset experiences."""
        return self.stiefel_aligner.consolidate_failure_buffer(
            list(self.failure_buffer),
            n_steps=n_steps,
            lr=lr,
        )

    def get_verified_rules(self) -> List[DSLRule]:
        return list(self.verified_rules)

    def get_verified_goal_rules(self) -> List[DSLRule]:
        return list(self.verified_goal_rules)

    def record_falsified_goal_rule_latch(
        self,
        rule_sig: Any,
        latch_id: Union[str, int],
    ) -> None:
        """Records a per-rule `(rule_sig, latch_id)` falsification preserved across re-deliberation."""
        sig_key = str(rule_sig.signature()) if isinstance(rule_sig, DSLRule) else str(rule_sig)
        self._falsified_rule_latches.add((sig_key, str(latch_id)))

    def get_falsified_rule_latches(self) -> Set[Tuple[str, str]]:
        """Returns a copy of recorded `(rule_sig, latch_id)` falsifications for the current level."""
        return set(self._falsified_rule_latches)

    def get_executable_goal_heuristic(
        self,
        *,
        reference_frame: Optional[np.ndarray] = None,
        ego_colors: Optional[Iterable[int]] = None,
        moved_colors: Optional[Iterable[int]] = None,
    ) -> Optional[Callable[..., float]]:
        return compile_executable_goal_heuristic(
            self.verified_goal_rules,
            reference_frame=reference_frame if reference_frame is not None else self._last_deliberate_init_frame,
            ego_colors=ego_colors if ego_colors is not None else self._last_deliberate_ego_colors,
            moved_colors=moved_colors if moved_colors is not None else self._last_deliberate_moved_colors,
            falsified_rule_latches=self._falsified_rule_latches,
        )

    def _encode_inputs(
        self,
        briefing: str,
        image: Optional[Image.Image],
        device: torch.device,
        *,
        include_dsl_system_prompt: bool = False,
        goal_dsl_mode: bool = False,
    ) -> Tuple[Dict[str, Any], bool]:
        """Encodes multimodal or text-only inputs safely for HuggingFace or mock models."""
        used_image = False
        enc: Any = None
        sys_prompt = GOAL_DSL_SYSTEM_PROMPT if goal_dsl_mode else RETRODICTION_DSL_SYSTEM_PROMPT
        use_sys = bool(include_dsl_system_prompt or goal_dsl_mode)
        if use_sys and sys_prompt not in briefing:
            body_text = f"{sys_prompt}\n\n{briefing}"
        else:
            body_text = briefing
        prompt_text = (
            f"{body_text}\nDSL Rules:\n"
            if use_sys and not body_text.rstrip().endswith("DSL Rules:")
            else body_text
        )
        if self.processor is not None and image is not None and self.system2_mode == "multimodal":
            if hasattr(self.processor, "apply_chat_template"):
                try:
                    messages = [
                        {
                            "role": "user",
                            "content": [
                                {"type": "image"},
                                {"type": "text", "text": body_text},
                            ],
                        }
                    ]
                    try:
                        templated = self.processor.apply_chat_template(
                            messages,
                            add_generation_prompt=True,
                            tokenize=False,
                            enable_thinking=False,
                        )
                    except TypeError:
                        templated = self.processor.apply_chat_template(
                            messages,
                            add_generation_prompt=True,
                            tokenize=False,
                        )
                    if isinstance(templated, str) and templated:
                        prompt_text = templated
                except (TypeError, ValueError, AttributeError, RuntimeError):
                    pass
            try:
                enc = self.processor(text=prompt_text, images=image, return_tensors="pt")
                used_image = True
            except TypeError:
                try:
                    enc = self.processor(prompt_text, image, return_tensors="pt")
                    used_image = True
                except (TypeError, ValueError, AttributeError, RuntimeError):
                    enc = None
            except (ValueError, AttributeError, RuntimeError):
                enc = None

        if enc is None:
            tok = self.tokenizer if self.tokenizer is not None else getattr(self.processor, "tokenizer", None)
            if (
                use_sys
                and tok is not None
                and hasattr(tok, "apply_chat_template")
                and callable(tok.apply_chat_template)
                and getattr(tok, "chat_template", None)
            ):
                try:
                    text_msgs = [{"role": "user", "content": body_text}]
                    try:
                        templated_txt = tok.apply_chat_template(
                            text_msgs,
                            add_generation_prompt=True,
                            tokenize=False,
                            enable_thinking=False,
                        )
                    except TypeError:
                        templated_txt = tok.apply_chat_template(
                            text_msgs,
                            add_generation_prompt=True,
                            tokenize=False,
                        )
                    if isinstance(templated_txt, str) and templated_txt:
                        prompt_text = templated_txt
                except (TypeError, ValueError, AttributeError, RuntimeError):
                    pass
            elif not use_sys:
                prompt_text = briefing
            if tok is not None:
                try:
                    enc = tok(prompt_text, return_tensors="pt")
                except Exception:
                    ids = tok.encode(prompt_text) if hasattr(tok, "encode") else [0]
                    enc = {"input_ids": torch.tensor([ids], dtype=torch.long)}
            else:
                enc = {"input_ids": torch.zeros((1, 8), dtype=torch.long)}

        self._last_encoded_text = prompt_text
        model_dtype: Optional[torch.dtype] = None
        if self.lh_model is not None and hasattr(self.lh_model, "parameters"):
            try:
                for p in self.lh_model.parameters():
                    if isinstance(p, torch.Tensor) and p.is_floating_point():
                        model_dtype = p.dtype
                        break
            except Exception:
                model_dtype = None

        out_dict: Dict[str, Any] = {}
        if isinstance(enc, Mapping):
            for k, v in enc.items():
                if k == "offset_mapping":
                    continue
                if isinstance(v, torch.Tensor):
                    if v.is_floating_point() and model_dtype is not None:
                        out_dict[k] = v.to(device=device, dtype=model_dtype)
                    else:
                        out_dict[k] = v.to(device=device)
                elif hasattr(v, "to"):
                    out_dict[k] = v.to(device)
                else:
                    out_dict[k] = v
        else:
            out_dict["input_ids"] = torch.zeros((1, 8), dtype=torch.long, device=device)
        return out_dict, used_image

    def _extract_candidate_digit_logits(
        self,
        last_logits: torch.Tensor,
        valid_k: int,
    ) -> torch.Tensor:
        tok = self.tokenizer if self.tokenizer is not None else getattr(self.processor, "tokenizer", None)
        vocab_n = int(last_logits.shape[-1])
        scores: List[float] = []
        for k_idx in range(valid_k):
            tok_id: Optional[int] = None
            if tok is not None and hasattr(tok, "encode"):
                try:
                    ids = tok.encode(str(k_idx), add_special_tokens=False)
                    if ids:
                        tok_id = int(ids[-1])
                except Exception:
                    tok_id = None
            if tok_id is None or not (0 <= tok_id < vocab_n):
                tok_id = k_idx % max(1, vocab_n)
            scores.append(float(last_logits[tok_id].item()))
        return torch.tensor(scores, dtype=torch.float32, device=last_logits.device)

    def _all_but_the_top_sphere(self, h_tokens: torch.Tensor) -> torch.Tensor:
        """Centers Layer-L hidden states, removes top-1 common mode, and projects onto unit sphere."""
        h_f = h_tokens.float()
        mu = h_f.mean(dim=0, keepdim=True)
        hc = h_f - mu
        if hc.shape[0] >= 3:
            v1 = F.normalize(hc[0:1].t(), p=2, dim=0)
            for _ in range(4):
                v1 = F.normalize(hc.t() @ (hc @ v1), p=2, dim=0)
            hc = hc - (hc @ v1) @ v1.t()
        return F.normalize(hc, p=2, dim=-1)

    @staticmethod
    def _goal_rule_match_keys(
        rule: DSLRule,
        reference_frame: Optional[np.ndarray] = None,
        ego_colors: Optional[Iterable[int]] = None,
        moved_colors: Optional[Iterable[int]] = None,
    ) -> Set[str]:
        keys: Set[str] = {
            str(rule.signature()),
            str(rule.raw).strip(),
            re.sub(r"\s+", "", str(rule.raw).strip()),
        }
        sym_kinds = (
            "goal_contact",
            "goal_match_color_count",
            "goal_align_bbox",
            "goal_match_pattern",
        )
        if rule.kind in sym_kinds:
            p = rule.params
            if "color_a" in p and "color_b" in p:
                ca = _parse_color_id(p.get("color_a"))
                cb = _parse_color_id(p.get("color_b"))
                if ca is not None and cb is not None:
                    keys.add(f"sym_color:{rule.kind}:{min(ca, cb)}:{max(ca, cb)}")
                    swapped_p = dict(p)
                    swapped_p["color_a"] = cb
                    swapped_p["color_b"] = ca
                    swapped_rule = DSLRule(
                        kind=rule.kind,
                        raw=_format_goal_rule_raw(rule.kind, swapped_p),
                        params=swapped_p,
                    )
                    keys.add(str(swapped_rule.signature()))
                    keys.add(re.sub(r"\s+", "", swapped_rule.raw.strip()))
            if "role_a" in p and "role_b" in p:
                ra, rb = str(p["role_a"]), str(p["role_b"])
                s_ra, s_rb = sorted((ra, rb))
                keys.add(f"sym_role:{rule.kind}:{s_ra}:{s_rb}")
                swapped_p = dict(p)
                swapped_p["role_a"] = rb
                swapped_p["role_b"] = ra
                swapped_rule = DSLRule(
                    kind=rule.kind,
                    raw=_format_goal_rule_raw(rule.kind, swapped_p),
                    params=swapped_p,
                )
                keys.add(str(swapped_rule.signature()))
                keys.add(re.sub(r"\s+", "", swapped_rule.raw.strip()))
        if _rule_uses_roles(rule) and reference_frame is not None:
            resolved = resolve_goal_rule_colors(
                rule,
                reference_frame,
                ego_colors=ego_colors,
                moved_colors=moved_colors,
            )
            if resolved is not None:
                keys.update(
                    Arc3System2Bridge._goal_rule_match_keys(
                        resolved,
                        reference_frame=None,
                        ego_colors=None,
                        moved_colors=None,
                    )
                )
        return keys

    def _build_falsified_goal_keyset(
        self,
        falsified_goal_rules: Optional[Sequence[str]],
        active_latch_id: Optional[Union[str, int]],
        reference_frame: Optional[np.ndarray],
        ego_colors: Optional[Iterable[int]],
        moved_colors: Optional[Iterable[int]],
    ) -> Set[str]:
        f_keys: Set[str] = set()
        for raw_item in (falsified_goal_rules or ()):
            s_item = str(raw_item or "").strip()
            if not s_item:
                continue
            f_keys.add(s_item)
            f_keys.add(re.sub(r"\s+", "", s_item))
            for fr in parse_dsl_hypotheses(s_item):
                if fr.kind in GOAL_DSL_KINDS:
                    f_keys.update(
                        self._goal_rule_match_keys(
                            fr,
                            reference_frame=reference_frame,
                            ego_colors=ego_colors,
                            moved_colors=moved_colors,
                        )
                    )
        latch_filter = None if active_latch_id is None else str(active_latch_id)
        for sig_k, latch_k in self._falsified_rule_latches:
            if latch_filter is not None and str(latch_k) != latch_filter:
                continue
            s_k = str(sig_k or "").strip()
            if not s_k:
                continue
            f_keys.add(s_k)
            f_keys.add(re.sub(r"\s+", "", s_k))
            if "@" in s_k:
                for fr in parse_dsl_hypotheses(s_k):
                    if fr.kind in GOAL_DSL_KINDS:
                        f_keys.update(
                            self._goal_rule_match_keys(
                                fr,
                                reference_frame=reference_frame,
                                ego_colors=ego_colors,
                                moved_colors=moved_colors,
                            )
                        )
        return f_keys

    def _decode_generated_sequences(
        self,
        gen_ids: Any,
        tokenizer: Any,
        prompt_len: int,
        truncate_dsl: bool,
    ) -> List[str]:
        texts: List[str] = []
        if isinstance(gen_ids, str):
            texts.append(gen_ids)
        elif isinstance(gen_ids, (list, tuple)) and all(isinstance(x, str) for x in gen_ids):
            texts.extend(str(x) for x in gen_ids)
        elif tokenizer is not None and hasattr(tokenizer, "decode"):
            if hasattr(gen_ids, "ndim") and int(gen_ids.ndim) >= 2:
                rows = [gen_ids[i] for i in range(int(gen_ids.shape[0]))]
            else:
                rows = [gen_ids]
            for seq_row in rows:
                if hasattr(seq_row, "__len__") and len(seq_row) > prompt_len:
                    seq_row = seq_row[prompt_len:]
                texts.append(str(tokenizer.decode(seq_row, skip_special_tokens=True)))
        if truncate_dsl:
            return [_truncate_after_dsl_block(t) if t else "" for t in texts]
        return texts

    def deliberate(
        self,
        grid_64x64: np.ndarray,
        candidate_actions: Sequence[Any],
        state_summary: Optional[Mapping[str, Any]] = None,
        recent_transitions: Optional[Sequence[Any]] = None,
        invariants: Optional[Mapping[str, Any] | Sequence[Any]] = None,
        components: Optional[Sequence[Any]] = None,
        cursor_pos: Optional[Tuple[int, int]] = None,
        z_H_super: Optional[torch.Tensor] = None,
        amygdala_state: Optional[Mapping[str, Any]] = None,
        wake_reason: str = "explicit",
        system2_policy: Optional[str] = None,
        return_callosal_embedding: bool = False,
        prior_win_transitions: Optional[Sequence[Any]] = None,
        prior_win_summaries: Optional[Sequence[Any]] = None,
        goal_dsl_mode: Optional[bool] = None,
        ego_colors: Optional[Iterable[int]] = None,
        moved_colors: Optional[Iterable[int]] = None,
        level_init_frame: Optional[np.ndarray] = None,
        falsified_goal_rules: Optional[Sequence[str]] = None,
        goal_dsl_best_of_k: Optional[int] = None,
        active_latch_id: Optional[Union[str, int]] = None,
    ) -> System2DeliberationResult:
        """
        Executes a full grounded multimodal System-2 deliberation pass and returns a calibrated
        `System2DeliberationResult` consumable directly by `DarkSnailArc3Agent` from Level 1 onward.
        """
        active_policy = (
            str(system2_policy).strip().lower()
            if system2_policy is not None
            else self.system2_policy
        )
        if active_policy not in VALID_SYSTEM2_POLICIES:
            raise ValueError(
                f"Unsupported system2_policy={active_policy!r}; expected one of {VALID_SYSTEM2_POLICIES}"
            )
        is_retro_compiler = active_policy == "retrodiction_compiler"
        active_goal_dsl = self.goal_dsl_mode if goal_dsl_mode is None else bool(goal_dsl_mode)

        grid = _normalize_grid_2d(grid_64x64)
        self._last_deliberate_grid = grid.copy()
        self._last_generation_error = None
        h_grid, w_grid = grid.shape
        comp_list = _coerce_component_list(grid, components)
        trans_list = list(recent_transitions) if recent_transitions is not None else []
        state_info = dict(state_summary) if state_summary is not None else {}
        if "components" not in state_info and "objects" not in state_info:
            state_info["components"] = comp_list

        raw_ego = ego_colors if ego_colors is not None else state_info.get("ego_colors")
        eff_ego: Optional[Tuple[int, ...]] = (
            tuple(sorted({int(c) for c in raw_ego if 0 <= int(c) <= 15}))
            if raw_ego is not None
            else None
        )
        if eff_ego == ():
            eff_ego = None
        raw_moved = moved_colors if moved_colors is not None else state_info.get("moved_colors")
        eff_moved: Optional[Tuple[int, ...]] = (
            tuple(sorted({int(c) for c in raw_moved if 0 <= int(c) <= 15}))
            if raw_moved is not None
            else None
        )
        if eff_moved == ():
            eff_moved = None
        raw_init_f = (
            level_init_frame
            if level_init_frame is not None
            else state_info.get("level_init_frame", state_info.get("frame_init_nope"))
        )
        eff_init_frame: Optional[np.ndarray] = (
            _normalize_grid_2d(raw_init_f) if raw_init_f is not None else None
        )
        self._last_deliberate_init_frame = eff_init_frame.copy() if eff_init_frame is not None else None
        self._last_deliberate_ego_colors = eff_ego
        self._last_deliberate_moved_colors = eff_moved

        if eff_ego is not None and "ego_colors" not in state_info:
            state_info["ego_colors"] = eff_ego
        if eff_moved is not None and "moved_colors" not in state_info:
            state_info["moved_colors"] = eff_moved
        if active_goal_dsl and not state_info.get("topo_hud"):
            state_info["topo_hud"] = format_topological_hud(
                grid,
                ego_colors=eff_ego,
                moved_colors=eff_moved,
                roles_reference_frame=eff_init_frame,
            )

        # 1. Render 256x256 annotated Blueprint + <400-token Measured-Guessed Briefing
        blueprint_img = self.render_blueprint(grid, components=comp_list, cursor_pos=cursor_pos)
        inv_payload: Any = invariants if invariants is not None else {"verified_rules": self.verified_rules}
        cands_list = list(candidate_actions)[:8]
        briefing = self.build_briefing(
            state_summary=state_info,
            recent_transitions=trans_list,
            invariants=inv_payload,
            candidate_actions=cands_list,
            extended_dsl=is_retro_compiler,
            prior_win_summaries=prior_win_summaries,
            goal_dsl_mode=active_goal_dsl,
            grid_nope=grid,
            falsified_goal_rules=falsified_goal_rules,
        )
        approx_tokens = estimate_token_count(briefing)

        # Default calibrated outputs (always non-empty even in symbolic_offline mode)
        valid_k = len(cands_list)
        subgoal_weights = np.full(5, 0.2, dtype=np.float32)
        pi_map = np.ones((h_grid, w_grid), dtype=np.float32)
        action_priors: Dict[Any, float] = {}

        if self.lh_model is None or self.system2_mode == "symbolic_offline":
            exec_goal_off = compile_executable_goal_heuristic(
                self.verified_goal_rules,
                reference_frame=eff_init_frame if eff_init_frame is not None else grid,
                ego_colors=eff_ego,
                moved_colors=eff_moved,
                falsified_rule_latches=self._falsified_rule_latches,
            )
            if is_retro_compiler:
                compiled_off = compile_retrodiction_guidance(
                    grid,
                    cands_list,
                    self.verified_rules,
                    trans_list,
                    cur_hash=str(state_info.get("state_hash", state_info.get("cur_hash", "")) or ""),
                    wake_reason=str(wake_reason),
                )
                res = System2DeliberationResult(
                    called=False,
                    wake_reason=wake_reason,
                    action_priors=compiled_off["action_priors"],
                    subgoal_weights=compiled_off["subgoal_weights"],
                    spatial_precision_map=compiled_off["spatial_precision_map"],
                    verified_rules=list(self.verified_rules),
                    rejected_rules=[],
                    vision_margin=0.0,
                    briefing_text=briefing,
                    briefing_approx_tokens=approx_tokens,
                    blueprint_image=blueprint_img,
                    z_H_modulated=z_H_super,
                    stiefel_orthogonality_error=self.stiefel_aligner.orthogonality_error(),
                    diagnostics={
                        "mode": "symbolic_offline",
                        "system2_policy": active_policy,
                        "goal_dsl_mode": active_goal_dsl,
                        "verified_goal_rules_count": len(self.verified_goal_rules),
                        "verified_goal_rules_cumulative_count": int(self.cumulative_verified_goal_rules_count),
                    },
                    system2_policy=active_policy,
                    verified_action_vetoes=compiled_off["verified_action_vetoes"],
                    verified_action_bonuses=compiled_off["verified_action_bonuses"],
                    subgoal_weights_verified=compiled_off["subgoal_weights_verified"],
                    spatial_map_verified=compiled_off["spatial_map_verified"],
                    verified_goal_rules=list(self.verified_goal_rules),
                    executable_goal_heuristic=exec_goal_off,
                )
                self.last_result = res
                return res

            # Legacy prior_injection offline fallback
            for idx_k, cand in enumerate(cands_list):
                ak = _extract_candidate_action_key(cand, idx_k)
                action_priors[ak] = 0.0
            res = System2DeliberationResult(
                called=False,
                wake_reason=wake_reason,
                action_priors=action_priors,
                subgoal_weights=subgoal_weights,
                spatial_precision_map=pi_map,
                verified_rules=list(self.verified_rules),
                rejected_rules=[],
                vision_margin=0.0,
                briefing_text=briefing,
                briefing_approx_tokens=approx_tokens,
                blueprint_image=blueprint_img,
                z_H_modulated=z_H_super,
                stiefel_orthogonality_error=self.stiefel_aligner.orthogonality_error(),
                diagnostics={
                    "mode": "symbolic_offline",
                    "system2_policy": active_policy,
                    "goal_dsl_mode": active_goal_dsl,
                    "verified_goal_rules_count": len(self.verified_goal_rules),
                    "verified_goal_rules_cumulative_count": int(self.cumulative_verified_goal_rules_count),
                },
                system2_policy=active_policy,
                verified_goal_rules=list(self.verified_goal_rules),
                executable_goal_heuristic=exec_goal_off,
            )
            self.last_result = res
            return res

        self.calls_made += 1
        self.calls_this_level += 1

        try:
            dev = next(self.lh_model.parameters()).device
        except Exception:
            dev = z_H_super.device if isinstance(z_H_super, torch.Tensor) else torch.device("cpu")

        g_e = float(amygdala_state.get("gamma_E", 1.0)) if amygdala_state else 1.0
        g_i = float(amygdala_state.get("gamma_I", 0.5)) if amygdala_state else 0.5
        alpha_ei = g_e / max(1e-6, g_e + g_i)
        temp_g = max(0.08, float(amygdala_state.get("temperature", 0.5)) if amygdala_state else 0.5)

        enc_img, used_image = self._encode_inputs(
            briefing,
            blueprint_img,
            dev,
            include_dsl_system_prompt=is_retro_compiler,
            goal_dsl_mode=active_goal_dsl,
        )
        tok_for_spans = self.tokenizer if self.tokenizer is not None else getattr(self.processor, "tokenizer", None)

        p_gram_np: Optional[np.ndarray] = None
        p_lh_np: Optional[np.ndarray] = None
        vision_margin = 0.0
        pathway_a_injected = False
        gram_resonance_computed = False
        token_spans: Dict[str, Tuple[int, int]] = {}
        raw_generation = ""
        new_verified: List[DSLRule] = []
        new_rejected: List[DSLRule] = []
        z_H_out = z_H_super
        eff_max_new_tokens = (
            self.max_new_tokens
            if self._explicit_max_new_tokens
            else (48 if is_retro_compiler else self.max_new_tokens)
        )
        eff_best_of_k = max(
            1,
            int(self.goal_dsl_best_of_k if goal_dsl_best_of_k is None else goal_dsl_best_of_k),
        )
        use_best_of_k = bool(
            eff_best_of_k > 1
            and is_retro_compiler
            and active_goal_dsl
            and bool(prior_win_transitions)
            and self.enable_dsl_generation
            and hasattr(self.lh_model, "generate")
        )
        skipped_blank_ablation = False
        skip_unused_prefill = bool(
            is_retro_compiler
            and self.enable_dsl_generation
            and hasattr(self.lh_model, "generate")
            and not bool(return_callosal_embedding)
        )
        callosal_embedding: Optional[torch.Tensor] = None
        gen_pad_id: Optional[int] = None
        gen_extra_stop_ids: Set[int] = set()
        gen_prompt_len: int = int(enc_img["input_ids"].shape[-1]) if "input_ids" in enc_img else 0

        with torch.no_grad():
            logits_img = None
            hidden_states = None
            if not skip_unused_prefill:
                out_img = self.lh_model(**enc_img, output_hidden_states=True)
                logits_img = getattr(out_img, "logits", None)
                hidden_states = getattr(out_img, "hidden_states", None)

            # Optional Blank-Image Vision-Ablation pass (arXiv:2606.31257)
            # Skipped in `retrodiction_compiler` mode (2x faster VLM latency: ~13s -> ~6s/call!)
            logits_blank = None
            h_blank_layer = None
            if is_retro_compiler:
                skipped_blank_ablation = bool(self.enable_vision_ablation and used_image)
            elif self.enable_vision_ablation and used_image:
                blank_img = render_blank_blueprint(self.blueprint_size)
                enc_blank, _ = self._encode_inputs(briefing, blank_img, dev)
                out_blank = self.lh_model(**enc_blank, output_hidden_states=True)
                logits_blank = getattr(out_blank, "logits", None)
                hs_blank = getattr(out_blank, "hidden_states", None)
                if hs_blank is not None and len(hs_blank) > 0:
                    idx_lb = min(self.hook_layer + 1, len(hs_blank) - 1)
                    h_blank_layer = hs_blank[idx_lb].float()

            # Pathway A: Exact token-span alignment & Callosal features
            if hidden_states is not None and len(hidden_states) > 0:
                idx_l = min(self.hook_layer + 1, len(hidden_states) - 1)
                h_layer = hidden_states[idx_l].float()
                if return_callosal_embedding:
                    if h_layer.ndim == 3:
                        callosal_embedding = h_layer[0].mean(dim=0).detach().cpu()
                    elif h_layer.ndim == 2:
                        callosal_embedding = h_layer.mean(dim=0).detach().cpu()
                    else:
                        callosal_embedding = h_layer.detach().cpu()
                if h_layer.ndim == 3 and h_layer.shape[1] >= 2:
                    t_seq = int(h_layer.shape[1])
                    sg_markers = [f"[G{i}]" for i in range(5)]
                    cand_markers = [f"[{i}]" for i in range(valid_k)]
                    span_text = str(getattr(self, "_last_encoded_text", briefing) or briefing)
                    token_spans = locate_token_spans(
                        tok_for_spans,
                        span_text,
                        sg_markers + cand_markers,
                        seq_len=t_seq,
                    )
                    if used_image and token_spans and tok_for_spans is not None:
                        try:
                            raw_txt_ids = (
                                tok_for_spans.encode(span_text)
                                if hasattr(tok_for_spans, "encode")
                                else None
                            )
                            if raw_txt_ids is not None and t_seq > len(raw_txt_ids):
                                img_shift = int(t_seq - len(raw_txt_ids))
                                token_spans = {
                                    mk: (
                                        min(t_seq - 1, a + img_shift),
                                        min(t_seq, b + img_shift),
                                    )
                                    for mk, (a, b) in token_spans.items()
                                }
                        except (TypeError, ValueError, AttributeError, RuntimeError):
                            pass

                    if not is_retro_compiler:
                        h_tok_raw = h_layer[0]
                        if h_blank_layer is not None and h_blank_layer.shape == h_layer.shape:
                            h_diff = h_tok_raw - h_blank_layer[0]
                            h_for_gram = h_tok_raw + 0.5 * self.vision_ablation_beta * h_diff
                        else:
                            h_for_gram = h_tok_raw

                        h_sphere = self._all_but_the_top_sphere(h_for_gram)
                        h_query = F.normalize(h_sphere[-1], p=2, dim=-1)

                        sg_scores: List[float] = []
                        for g_idx in range(5):
                            mk = f"[G{g_idx}]"
                            if mk in token_spans:
                                ga, gb = token_spans[mk]
                                ga = min(ga, t_seq - 1)
                                gb = max(ga + 1, min(gb, t_seq))
                                h_sub = F.normalize(h_sphere[ga:gb].mean(dim=0), p=2, dim=-1)
                                sg_scores.append(float(torch.dot(h_sub, h_query).item()))
                            else:
                                sg_scores.append(0.0)
                        sg_t = torch.tensor(sg_scores, dtype=torch.float32) / max(0.08, 0.5 * temp_g)
                        subgoal_weights = F.softmax(sg_t, dim=-1).cpu().numpy().astype(np.float32)

                        if valid_k > 0:
                            gram_scores: List[float] = []
                            for k_idx in range(valid_k):
                                mk = f"[{k_idx}]"
                                if mk in token_spans:
                                    ta, tb = token_spans[mk]
                                    ta = min(ta, t_seq - 1)
                                    tb = max(ta + 1, min(tb, t_seq))
                                    h_c = F.normalize(h_sphere[ta:tb].mean(dim=0), p=2, dim=-1)
                                    gram_scores.append(float(torch.dot(h_c, h_query).item()))
                                else:
                                    gram_scores.append(0.0)
                            d_hidden = max(1, int(h_sphere.shape[-1]))
                            dim_noise_scale = math.sqrt(max(1.0, 128.0 / float(d_hidden)))
                            g_t = torch.tensor(gram_scores, dtype=torch.float32) / (
                                max(0.08, 0.5 * temp_g) * dim_noise_scale
                            )
                            p_gram_np = F.softmax(g_t, dim=-1).cpu().numpy()
                            gram_resonance_computed = True

                        pooled_h = h_for_gram.mean(dim=0)
                        if pooled_h.numel() >= self.d_callosal:
                            d_src = int(pooled_h.numel())
                            stride = max(1, d_src // self.d_callosal)
                            trimmed = pooled_h[: stride * self.d_callosal].view(self.d_callosal, stride).mean(dim=-1)
                        else:
                            trimmed = torch.zeros(self.d_callosal, device=pooled_h.device, dtype=torch.float32)
                            trimmed[: pooled_h.numel()] = pooled_h

                        aligned_r = self.stiefel_aligner.project(trimmed.to(self.stiefel_aligner.device))
                        lifted_d = self.stiefel_aligner.lift(aligned_r)
                        if z_H_super is not None and z_H_super.shape[-1] == self.d_callosal:
                            inj = lifted_d.to(device=z_H_super.device, dtype=z_H_super.dtype)
                            while inj.ndim < z_H_super.ndim:
                                inj = inj.unsqueeze(0)
                            alpha_shell = 0.25 * alpha_ei
                            z_H_out = F.normalize(
                                z_H_super.float() + alpha_shell * inj.float(), p=2, dim=-1
                            ).to(dtype=z_H_super.dtype) * math.sqrt(float(z_H_super.shape[-1]))
                            pathway_a_injected = True

            # Pathway B: Soft Digit Logit Prior (only computed in `prior_injection` mode)
            if not is_retro_compiler and logits_img is not None and logits_img.ndim == 3 and valid_k > 0:
                cand_logits_img = self._extract_candidate_digit_logits(logits_img[0, -1, :], valid_k)
                if logits_blank is not None and logits_blank.ndim == 3:
                    cand_logits_blank = self._extract_candidate_digit_logits(logits_blank[0, -1, :], valid_k)
                    cand_logits_grounded, vision_margin = vision_ablation_contrast(
                        cand_logits_img, cand_logits_blank, beta=self.vision_ablation_beta
                    )
                else:
                    cand_logits_grounded = cand_logits_img
                p_lh_np = F.softmax(cand_logits_grounded / max(0.05, temp_g), dim=-1).cpu().numpy()

            # Pathway C: Fixed-DSL Hypothesis Generation + 100% Retrodiction Gate
            if self.enable_dsl_generation and hasattr(self.lh_model, "generate"):
                try:
                    pad_id = getattr(tok_for_spans, "pad_token_id", None)
                    eos_cfg = getattr(
                        getattr(self.lh_model, "config", None), "eos_token_id", None
                    )
                    if isinstance(eos_cfg, (list, tuple)):
                        for _eid in eos_cfg:
                            if _eid is not None:
                                gen_extra_stop_ids.add(int(_eid))
                    elif eos_cfg is not None:
                        gen_extra_stop_ids.add(int(eos_cfg))
                    if pad_id is None:
                        eos_raw = getattr(tok_for_spans, "eos_token_id", None)
                        if eos_raw is None:
                            eos_raw = eos_cfg
                        if isinstance(eos_raw, (list, tuple)):
                            pad_id = int(eos_raw[0]) if eos_raw else None
                        elif eos_raw is not None:
                            pad_id = int(eos_raw)
                    gen_pad_id = int(pad_id) if pad_id is not None else None
                    prompt_len = gen_prompt_len
                    gen_kwargs: Dict[str, Any] = {
                        "max_new_tokens": int(eff_max_new_tokens),
                        "do_sample": False,
                    }
                    if gen_pad_id is not None:
                        gen_kwargs["pad_token_id"] = gen_pad_id
                    if is_retro_compiler:
                        stop_crit = _build_dsl_stopping_criteria(
                            tok_for_spans,
                            prompt_len,
                            extra_stop_token_ids=gen_extra_stop_ids if gen_extra_stop_ids else None,
                        )
                        if stop_crit is not None:
                            gen_kwargs["stopping_criteria"] = stop_crit
                    try:
                        gen_ids = self.lh_model.generate(**enc_img, **gen_kwargs)
                    except TypeError:
                        gen_kwargs.pop("stopping_criteria", None)
                        try:
                            gen_ids = self.lh_model.generate(**enc_img, **gen_kwargs)
                        except TypeError:
                            gen_kwargs.pop("pad_token_id", None)
                            gen_ids = self.lh_model.generate(**enc_img, **gen_kwargs)
                    decoded_rank0 = self._decode_generated_sequences(
                        gen_ids,
                        tok_for_spans,
                        prompt_len,
                        truncate_dsl=is_retro_compiler,
                    )
                    raw_generation = decoded_rank0[0] if decoded_rank0 else ""
                except Exception as exc:
                    self._last_generation_error = f"{type(exc).__name__}: {exc}"
                    raw_generation = ""

        # Parse & strictly verify any emitted DSL rules against empirical transition buffer
        eff_goal_ref = eff_init_frame if eff_init_frame is not None else grid
        if use_best_of_k:
            eff_latch_id = (
                active_latch_id
                if active_latch_id is not None
                else state_info.get("active_latch_id", state_info.get("latch_id"))
            )
            eff_falsified_list = (
                falsified_goal_rules
                if falsified_goal_rules is not None
                else state_info.get("falsified_goal_rules")
            )
            falsified_goal_keys = self._build_falsified_goal_keyset(
                eff_falsified_list,
                active_latch_id=eff_latch_id,
                reference_frame=eff_goal_ref,
                ego_colors=eff_ego,
                moved_colors=eff_moved,
            )

            def _eval_goal_candidate_text(cand_txt: str) -> Tuple[List[DSLRule], List[DSLRule], List[DSLRule]]:
                if not cand_txt:
                    return [], [], []
                parsed_c = parse_dsl_hypotheses(cand_txt)
                if not parsed_c:
                    return [], [], []
                non_falsified_c: List[DSLRule] = []
                rejected_c: List[DSLRule] = []
                for rule_c in parsed_c:
                    if rule_c.kind in GOAL_DSL_KINDS and falsified_goal_keys:
                        r_keys = self._goal_rule_match_keys(
                            rule_c,
                            reference_frame=eff_goal_ref,
                            ego_colors=eff_ego,
                            moved_colors=eff_moved,
                        )
                        if r_keys & falsified_goal_keys:
                            rule_c.verified = False
                            rule_c.retrodiction_accuracy = 0.0
                            rule_c.support_count = 0
                            rejected_c.append(rule_c)
                            continue
                    non_falsified_c.append(rule_c)
                ver_c, rej_ver_c = verify_rules_batch(
                    non_falsified_c,
                    trans_list,
                    strict_retrodiction=True,
                    prior_win_transitions=prior_win_transitions,
                    ego_colors=eff_ego,
                    moved_colors=eff_moved,
                    reference_frame=eff_goal_ref,
                )
                rejected_c.extend(rej_ver_c)
                ver_goals_c = [vr for vr in ver_c if vr.kind in GOAL_DSL_KINDS]
                return ver_c, rejected_c, ver_goals_c

            # Step 1 (Rank-0 Greedy Anchor): early-exit if >= 1 verified non-falsified @goal_* rule
            self.best_of_k_candidates_evaluated += 1
            rank0_verified, rank0_rejected, rank0_verified_goals = _eval_goal_candidate_text(
                raw_generation
            )
            if rank0_verified_goals:
                self.last_best_of_k_selected_rank = 0
                for vr in rank0_verified:
                    setattr(vr, "selected_rank", 0)
                new_verified = rank0_verified
                new_rejected = rank0_rejected
                self.rejected_rules_count += len(rank0_rejected)
            else:
                self.best_of_k_candidates_rejected_total += 1
                self.last_best_of_k_selected_rank = None
                self.best_of_k_backup_calls += 1
                backup_texts: List[str] = []
                n_backup = int(eff_best_of_k - 1)
                fork_devices = (
                    [dev]
                    if (isinstance(dev, torch.device) and dev.type == "cuda" and torch.cuda.is_available())
                    else []
                )
                try:
                    with torch.no_grad():
                        with torch.random.fork_rng(devices=fork_devices):
                            torch.manual_seed(int(self.seed) + 7919 * int(self.calls_made))
                            need_seq_fallback = False
                            try:
                                backup_kwargs: Dict[str, Any] = {
                                    "max_new_tokens": int(eff_max_new_tokens),
                                    "do_sample": True,
                                    "temperature": 1.10,
                                    "top_k": 12,
                                    "num_return_sequences": n_backup,
                                }
                                if gen_pad_id is not None:
                                    backup_kwargs["pad_token_id"] = gen_pad_id
                                stop_crit_backup = _build_dsl_stopping_criteria(
                                    tok_for_spans,
                                    gen_prompt_len,
                                    extra_stop_token_ids=gen_extra_stop_ids if gen_extra_stop_ids else None,
                                )
                                if stop_crit_backup is not None:
                                    backup_kwargs["stopping_criteria"] = stop_crit_backup
                                try:
                                    backup_ids = self.lh_model.generate(**enc_img, **backup_kwargs)
                                except TypeError:
                                    backup_kwargs.pop("stopping_criteria", None)
                                    try:
                                        backup_ids = self.lh_model.generate(**enc_img, **backup_kwargs)
                                    except TypeError:
                                        backup_kwargs.pop("pad_token_id", None)
                                        backup_ids = self.lh_model.generate(**enc_img, **backup_kwargs)
                                backup_texts = self._decode_generated_sequences(
                                    backup_ids,
                                    tok_for_spans,
                                    gen_prompt_len,
                                    truncate_dsl=True,
                                )
                                if len(backup_texts) < n_backup:
                                    need_seq_fallback = True
                            except (ValueError, RuntimeError, IndexError):
                                need_seq_fallback = True

                            if need_seq_fallback:
                                self.best_of_k_backup_fallbacks += 1
                                seq_texts: List[str] = []
                                for _ in range(n_backup):
                                    seq_kwargs: Dict[str, Any] = {
                                        "max_new_tokens": int(eff_max_new_tokens),
                                        "do_sample": True,
                                        "temperature": 1.10,
                                        "top_k": 12,
                                    }
                                    if gen_pad_id is not None:
                                        seq_kwargs["pad_token_id"] = gen_pad_id
                                    stop_crit_seq = _build_dsl_stopping_criteria(
                                        tok_for_spans,
                                        gen_prompt_len,
                                        extra_stop_token_ids=gen_extra_stop_ids if gen_extra_stop_ids else None,
                                    )
                                    if stop_crit_seq is not None:
                                        seq_kwargs["stopping_criteria"] = stop_crit_seq
                                    try:
                                        try:
                                            seq_ids = self.lh_model.generate(**enc_img, **seq_kwargs)
                                        except TypeError:
                                            seq_kwargs.pop("stopping_criteria", None)
                                            try:
                                                seq_ids = self.lh_model.generate(**enc_img, **seq_kwargs)
                                            except TypeError:
                                                seq_kwargs.pop("pad_token_id", None)
                                                seq_ids = self.lh_model.generate(**enc_img, **seq_kwargs)
                                        decoded_one = self._decode_generated_sequences(
                                            seq_ids,
                                            tok_for_spans,
                                            gen_prompt_len,
                                            truncate_dsl=True,
                                        )
                                        seq_texts.append(decoded_one[0] if decoded_one else "")
                                    except Exception as seq_exc:
                                        self.best_of_k_generation_errors += 1
                                        self._last_generation_error = f"{type(seq_exc).__name__}: {seq_exc}"
                                        seq_texts.append("")
                                backup_texts = seq_texts
                except Exception as exc:
                    self.best_of_k_generation_errors += 1
                    self._last_generation_error = f"{type(exc).__name__}: {exc}"
                    backup_texts = []

                # Step 2 (First-Verified Non-Falsified Selection — ZERO multi-rule union dilution)
                seen_cand_texts: Set[str] = set()
                rank0_norm = str(raw_generation or "").strip()
                if rank0_norm:
                    seen_cand_texts.add(rank0_norm)
                backup_hit = False
                for row_offset, cand_txt in enumerate(backup_texts[:n_backup]):
                    rank_j = row_offset + 1
                    self.best_of_k_candidates_evaluated += 1
                    cand_norm = str(cand_txt or "").strip()
                    if not cand_norm or cand_norm in seen_cand_texts:
                        self.best_of_k_candidates_rejected_total += 1
                        continue
                    seen_cand_texts.add(cand_norm)
                    self.best_of_k_unique_backup_candidates += 1
                    cand_ver, cand_rej, cand_ver_goals = _eval_goal_candidate_text(cand_txt)
                    if cand_ver_goals:
                        self.last_best_of_k_selected_rank = int(rank_j)
                        self.best_of_k_backup_hits += 1
                        for vr in cand_ver:
                            setattr(vr, "selected_rank", int(rank_j))
                        raw_generation = cand_txt
                        new_verified = cand_ver
                        new_rejected = cand_rej
                        backup_hit = True
                        break
                    self.best_of_k_candidates_rejected_total += 1

                if not backup_hit:
                    # Apples-to-apples rejection accounting with v0.7.0 when all K rows fail
                    for vr in rank0_verified:
                        setattr(vr, "selected_rank", 0)
                    new_verified = rank0_verified
                    new_rejected = rank0_rejected
                    self.rejected_rules_count += len(rank0_rejected)

            existing_sigs = {r.signature() for r in self.verified_rules}
            existing_goal_by_sig = {r.signature(): r for r in self.verified_goal_rules}
            for vr in new_verified:
                sig_vr = vr.signature()
                if sig_vr not in existing_sigs:
                    self.verified_rules.append(vr)
                    existing_sigs.add(sig_vr)
                if vr.kind in GOAL_DSL_KINDS:
                    if sig_vr not in existing_goal_by_sig:
                        self.verified_goal_rules.append(vr)
                        existing_goal_by_sig[sig_vr] = vr
                        self._record_cumulative_verified_goal(vr)
                    else:
                        prev_r = existing_goal_by_sig[sig_vr]
                        prev_rank = max(0, int(getattr(prev_r, "selected_rank", 0)))
                        new_rank = max(0, int(getattr(vr, "selected_rank", 0)))
                        setattr(prev_r, "selected_rank", min(prev_rank, new_rank))
        elif raw_generation:
            parsed_rules = parse_dsl_hypotheses(raw_generation)
            new_verified, new_rejected = verify_rules_batch(
                parsed_rules,
                trans_list,
                strict_retrodiction=is_retro_compiler,
                prior_win_transitions=prior_win_transitions,
                ego_colors=eff_ego,
                moved_colors=eff_moved,
                reference_frame=eff_goal_ref,
            )
            self.rejected_rules_count += len(new_rejected)
            existing_sigs = {r.signature() for r in self.verified_rules}
            existing_goal_by_sig = {r.signature(): r for r in self.verified_goal_rules}
            for vr in new_verified:
                setattr(vr, "selected_rank", 0)
                sig_vr = vr.signature()
                if sig_vr not in existing_sigs:
                    self.verified_rules.append(vr)
                    existing_sigs.add(sig_vr)
                if vr.kind in GOAL_DSL_KINDS:
                    if sig_vr not in existing_goal_by_sig:
                        self.verified_goal_rules.append(vr)
                        existing_goal_by_sig[sig_vr] = vr
                        self._record_cumulative_verified_goal(vr)
                    else:
                        setattr(existing_goal_by_sig[sig_vr], "selected_rank", 0)

        eff_latch_compile = (
            active_latch_id
            if active_latch_id is not None
            else state_info.get("active_latch_id", state_info.get("latch_id"))
        )
        active_goal_rank: Optional[int] = None
        if self.verified_goal_rules:
            if eff_latch_compile is not None and self._falsified_rule_latches:
                l_key_c = str(eff_latch_compile)
                unfal_ranks = [
                    max(0, int(getattr(r, "selected_rank", 0)))
                    for r in self.verified_goal_rules
                    if (str(r.signature()), l_key_c) not in self._falsified_rule_latches
                    and (str(r.raw).strip(), l_key_c) not in self._falsified_rule_latches
                ]
                if unfal_ranks:
                    active_goal_rank = min(unfal_ranks)
            if active_goal_rank is None:
                active_goal_rank = min(
                    max(0, int(getattr(r, "selected_rank", 0)))
                    for r in self.verified_goal_rules
                )
        exec_goal_h = compile_executable_goal_heuristic(
            self.verified_goal_rules,
            reference_frame=eff_goal_ref,
            ego_colors=eff_ego,
            moved_colors=eff_moved,
            falsified_rule_latches=self._falsified_rule_latches,
            selected_rank=active_goal_rank,
        )

        if is_retro_compiler:
            compiled = compile_retrodiction_guidance(
                grid,
                cands_list,
                self.verified_rules,
                trans_list,
                cur_hash=str(state_info.get("state_hash", state_info.get("cur_hash", "")) or ""),
                wake_reason=str(wake_reason),
            )
            res = System2DeliberationResult(
                called=True,
                wake_reason=str(wake_reason),
                action_priors=compiled["action_priors"],
                subgoal_weights=compiled["subgoal_weights"],
                spatial_precision_map=compiled["spatial_precision_map"],
                verified_rules=list(self.verified_rules),
                rejected_rules=new_rejected,
                vision_margin=0.0,
                briefing_text=briefing,
                briefing_approx_tokens=approx_tokens,
                blueprint_image=blueprint_img,
                raw_generation=raw_generation,
                token_spans=token_spans,
                pathway_a_injected=False,
                gram_resonance_computed=False,
                z_H_modulated=z_H_out,
                stiefel_orthogonality_error=self.stiefel_aligner.orthogonality_error(),
                diagnostics={
                    "system2_policy": active_policy,
                    "goal_dsl_mode": active_goal_dsl,
                    "used_image": used_image,
                    "skipped_blank_ablation": skipped_blank_ablation,
                    "skipped_unused_prefill": skip_unused_prefill,
                    "effective_max_new_tokens": int(eff_max_new_tokens),
                    "num_components": len(comp_list),
                    "new_verified_count": len(new_verified),
                    "new_rejected_count": len(new_rejected),
                    "verified_goal_rules_count": len(self.verified_goal_rules),
                    "verified_goal_rules_cumulative_count": int(self.cumulative_verified_goal_rules_count),
                    "goal_dsl_best_of_k": int(eff_best_of_k),
                    "best_of_k_backup_calls": int(self.best_of_k_backup_calls),
                    "best_of_k_backup_hits": int(self.best_of_k_backup_hits),
                    "best_of_k_backup_fallbacks": int(self.best_of_k_backup_fallbacks),
                    "best_of_k_generation_errors": int(self.best_of_k_generation_errors),
                    "best_of_k_candidates_evaluated": int(self.best_of_k_candidates_evaluated),
                    "best_of_k_candidates_rejected_total": int(self.best_of_k_candidates_rejected_total),
                    "best_of_k_unique_backup_candidates": int(self.best_of_k_unique_backup_candidates),
                    "last_best_of_k_selected_rank": self.last_best_of_k_selected_rank,
                    "verified_veto_count": len(compiled["verified_action_vetoes"]),
                    "verified_bonus_count": len(compiled["verified_action_bonuses"]),
                    "calls_made": self.calls_made,
                    "calls_this_level": self.calls_this_level,
                    "generation_error": self._last_generation_error,
                },
                system2_policy=active_policy,
                verified_action_vetoes=compiled["verified_action_vetoes"],
                verified_action_bonuses=compiled["verified_action_bonuses"],
                subgoal_weights_verified=compiled["subgoal_weights_verified"],
                spatial_map_verified=compiled["spatial_map_verified"],
                callosal_embedding=callosal_embedding,
                verified_goal_rules=list(self.verified_goal_rules),
                executable_goal_heuristic=exec_goal_h,
            )
            self.last_result = res
            return res

        # Legacy `prior_injection` mode: Fuse Pathway A + Pathway B into calibrated action_priors
        vision_conf = 1.0
        if self.enable_vision_ablation and used_image:
            vision_conf = float(1.0 - math.exp(-vision_margin / 0.05)) if vision_margin > 0.0 else 0.15

        if valid_k > 0 and (p_lh_np is not None or p_gram_np is not None):
            if p_lh_np is not None and p_gram_np is not None:
                if valid_k >= 2:
                    max_ent = math.log(float(valid_k))
                    p_lh_c = np.clip(p_lh_np, 1e-12, 1.0)
                    p_gr_c = np.clip(p_gram_np, 1e-12, 1.0)
                    cert_lh = max(0.05, 1.0 - float(-np.sum(p_lh_c * np.log(p_lh_c))) / max_ent)
                    cert_gr = max(0.05, 1.0 - float(-np.sum(p_gr_c * np.log(p_gr_c))) / max_ent)
                else:
                    cert_lh = 1.0
                    cert_gr = 1.0
                w_lh = (1.0 - alpha_ei) * vision_conf * cert_lh
                w_gr = alpha_ei * cert_gr
                w_sum = max(1e-6, w_lh + w_gr)
                p_fused = (w_lh * p_lh_np + w_gr * p_gram_np) / w_sum
            elif p_lh_np is not None:
                p_fused = vision_conf * p_lh_np + (1.0 - vision_conf) * np.full(valid_k, 1.0 / valid_k)
            else:
                p_fused = p_gram_np  # type: ignore[assignment]

            p_unif = 1.0 / float(valid_k)
            yy, xx = np.meshgrid(
                np.arange(h_grid, dtype=np.float32),
                np.arange(w_grid, dtype=np.float32),
                indexing="ij",
            )
            for k_idx in range(valid_k):
                cand = cands_list[k_idx]
                ak = _extract_candidate_action_key(cand, k_idx)
                pk = float(p_fused[k_idx])
                action_priors[ak] = float(1.50 * max(0.0, pk - p_unif))
                if isinstance(ak, tuple) and len(ak) == 3 and int(ak[0]) == 6:
                    cx_k, cy_k = float(ak[1]), float(ak[2])
                    gauss = np.exp(-((yy - cy_k) ** 2 + (xx - cx_k) ** 2) / (2.0 * 4.0 ** 2))
                    pi_map += float(1.50 * pk) * gauss

            for vr in self.verified_rules:
                if vr.kind == "subgoal":
                    sx = float(vr.params["x"])
                    sy = float(vr.params["y"])
                    sw = float(vr.params["weight"])
                    gauss = np.exp(-((yy - sy) ** 2 + (xx - sx) ** 2) / (2.0 * 3.5 ** 2))
                    pi_map += sw * gauss
                elif vr.kind == "spatial_focus":
                    y0 = int(vr.params["y0"])
                    x0 = int(vr.params["x0"])
                    y1 = int(vr.params["y1"])
                    x1 = int(vr.params["x1"])
                    fw = float(vr.params["weight"])
                    pi_map[y0 : min(h_grid, y1 + 1), x0 : min(w_grid, x1 + 1)] += fw

        pi_map = np.clip(pi_map, 0.2, 4.0).astype(np.float32)

        res = System2DeliberationResult(
            called=True,
            wake_reason=str(wake_reason),
            action_priors=action_priors,
            subgoal_weights=subgoal_weights,
            spatial_precision_map=pi_map,
            verified_rules=list(self.verified_rules),
            rejected_rules=new_rejected,
            vision_margin=float(vision_margin),
            briefing_text=briefing,
            briefing_approx_tokens=approx_tokens,
            blueprint_image=blueprint_img,
            raw_generation=raw_generation,
            token_spans=token_spans,
            pathway_a_injected=pathway_a_injected,
            gram_resonance_computed=gram_resonance_computed,
            z_H_modulated=z_H_out,
            stiefel_orthogonality_error=self.stiefel_aligner.orthogonality_error(),
            diagnostics={
                "system2_policy": active_policy,
                "goal_dsl_mode": active_goal_dsl,
                "used_image": used_image,
                "vision_confidence": vision_conf,
                "skipped_unused_prefill": False,
                "effective_max_new_tokens": int(eff_max_new_tokens),
                "num_components": len(comp_list),
                "new_verified_count": len(new_verified),
                "new_rejected_count": len(new_rejected),
                "verified_goal_rules_count": len(self.verified_goal_rules),
                "verified_goal_rules_cumulative_count": int(self.cumulative_verified_goal_rules_count),
                "calls_made": self.calls_made,
                "calls_this_level": self.calls_this_level,
            },
            system2_policy=active_policy,
            subgoal_weights_verified=True,
            spatial_map_verified=True,
            callosal_embedding=callosal_embedding,
            verified_goal_rules=list(self.verified_goal_rules),
            executable_goal_heuristic=exec_goal_h,
        )
        self.last_result = res
        return res


__all__ = [
    "ARC3_PALETTE_RGB",
    "SUBGOAL_ARCHETYPE_LABELS",
    "RETRODICTION_DSL_SYSTEM_PROMPT",
    "GOAL_DSL_KINDS",
    "VALID_GOAL_ROLES",
    "GOAL_DSL_SYSTEM_PROMPT",
    "VALID_SYSTEM2_POLICIES",
    "BlueprintComponent",
    "DSLRule",
    "ObservedTransition",
    "System2DeliberationResult",
    "OpineOntologyTracker",
    "StiefelCallosalAligner",
    "Arc3System2Bridge",
    "extract_grid_components",
    "render_annotated_blueprint",
    "render_blank_blueprint",
    "estimate_token_count",
    "build_measured_guessed_briefing",
    "should_wake_system2",
    "parse_dsl_hypotheses",
    "resolve_goal_rule_colors",
    "abstract_goal_rule_to_roles",
    "eval_goal_predicate_distance",
    "verify_goal_predicate",
    "compile_executable_goal_heuristic",
    "verify_hypothesis_retrodiction",
    "verify_rules_batch",
    "compile_retrodiction_guidance",
    "locate_token_spans",
    "vision_ablation_contrast",
    "project_stiefel_orthogonal",
    "cayley_retract_so",
]
