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
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple, Union

import numpy as np
from PIL import Image, ImageDraw, ImageFont
import torch
import torch.nn.functional as F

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

    def to_legacy_dict(self) -> Dict[str, Any]:
        """Compatibility adapter for telemetry loggers expecting legacy dict fields."""
        return {
            "called": bool(self.called),
            "wake_reason": str(self.wake_reason),
            "pathway_a_injected": bool(self.pathway_a_injected),
            "gram_resonance_computed": bool(self.gram_resonance_computed),
            "pathway_b_priors": len(self.action_priors),
            "subgoal_weights": self.subgoal_weights.astype(np.float32).tolist(),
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


def build_measured_guessed_briefing(
    state_summary: Mapping[str, Any],
    recent_transitions: Sequence[Any],
    invariants: Mapping[str, Any] | Sequence[Any],
    candidate_actions: Sequence[Any],
    max_tokens: int = 380,
) -> str:
    """
    Constructs a compact (< 400-token) SARBLOH Measured-Guessed Relational Briefing
    containing strictly factual telemetry, measured state transitions, conserved/changed
    color counts, subgoal markers `[G0]..[G4]`, candidate actions `[0]..[K-1]`, and a
    1-line fixed-DSL output schema cue — zero verbose boilerplate filler.
    """
    lvl = state_summary.get("level", state_summary.get("current_level", 0))
    step = state_summary.get("step", state_summary.get("step_count", 0))
    st_hash = str(state_summary.get("state_hash", state_summary.get("cur_hash", "00000000")))[:8]
    phi = float(state_summary.get("phi_topo", 0.0))
    etarg = float(state_summary.get("e_target", 0.0))
    ont_err = float(state_summary.get("ontology_error", state_summary.get("prediction_error", 0.0)))
    stall = int(state_summary.get("steps_since_progress", 0))
    clk = float(state_summary.get("clock_ratio", 0.0))

    header = (
        f"STATE L={lvl} t={step} h={st_hash} phi={phi:.2f} E={etarg:.2f} "
        f"ont={ont_err:.2f} stall={stall} clk={clk:.2f}"
    )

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

    subgoal_block = " ".join(SUBGOAL_ARCHETYPE_LABELS)
    dsl_cue = (
        "DSL: @fluent(color=c,op=conserved|delta_pos|delta_neg) "
        "@latch_guard(action=a,require_color=c,op=gt,value=0,effect=change|noop) "
        "@subgoal(x,y,c,w) @spatial_focus(y0,x0,y1,x1,w)"
    )

    sections: List[str] = [header]
    if obj_strs:
        sections.append("OBJ " + " ".join(obj_strs))
    if trans_strs:
        sections.append("TRANS " + " ; ".join(trans_strs))
    if inv_parts:
        sections.append("INV " + " ; ".join(inv_parts))
    sections.append("GOALS " + subgoal_block)
    sections.append("CANDS\n" + ("\n".join(cand_lines) if cand_lines else "[0] A1 p=0.00"))
    sections.append(dsl_cue)
    sections.append("Best[0-9]: ")

    briefing = "\n".join(sections)

    # Enforce strict token budget (< max_tokens <= 400) by trimming optional OBJ/TRANS/INV first,
    # always preserving GOALS, CANDS, and Best[0-9]: markers for exact span alignment.
    budget = min(395, max(120, int(max_tokens)))
    while estimate_token_count(briefing) > budget and (len(obj_strs) > 2 or len(trans_strs) > 1 or len(inv_parts) > 1):
        if len(obj_strs) > 2:
            obj_strs.pop()
        elif len(trans_strs) > 1:
            trans_strs.pop(0)
        elif len(inv_parts) > 1:
            inv_parts.pop()
        sections = [header]
        if obj_strs:
            sections.append("OBJ " + " ".join(obj_strs))
        if trans_strs:
            sections.append("TRANS " + " ; ".join(trans_strs))
        if inv_parts:
            sections.append("INV " + " ; ".join(inv_parts))
        sections.append("GOALS " + subgoal_block)
        sections.append("CANDS\n" + ("\n".join(cand_lines) if cand_lines else "[0] A1 p=0.00"))
        sections.append(dsl_cue)
        sections.append("Best[0-9]: ")
        briefing = "\n".join(sections)

    # Final safety guard if candidate list itself is very long
    while estimate_token_count(briefing) > budget and len(cand_lines) > 2:
        cand_lines.pop()
        sections = [header]
        if obj_strs:
            sections.append("OBJ " + " ".join(obj_strs[:2]))
        if trans_strs:
            sections.append("TRANS " + " ; ".join(trans_strs[-1:]))
        sections.append("GOALS " + subgoal_block)
        sections.append("CANDS\n" + "\n".join(cand_lines))
        sections.append("Best[0-9]: ")
        briefing = "\n".join(sections)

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
) -> Tuple[bool, str]:
    """
    Domain-general OPINE (arXiv:2607.01531) + Controllable-Graph Stall Wake Trigger.

    Wakes System-2 on:
      1. Ontology-error spike (`prediction_error > ontology_threshold`, i.e., `n_j * eta_j > tau`)
         or repeated deterministic surprise (`surprise_count >= 2` with nonzero prediction error).
      2. Controllable-graph oscillation: exact periodic cycles of period `p in [2, max_cycle_period]`
         (catching 2-cycles `A-B-A-B`, 3-cycles, 4-cycles — not just self-loops!).
      3. Controllable SCC stagnation: low unique-state diversity over the trailing window
         (trapped in a small recurrent basin without advancing).
      4. Sustained progress stall (`steps_since_progress >= stall_steps_threshold`).
      5. Clock-urgency stall (`clock_ratio >= urgent_clock_ratio` with moderate stall).
    """
    pred_err = float(prediction_error)
    surprises = int(surprise_count)
    clk = float(clock_ratio)
    stall = int(steps_since_progress)

    # 1. Ontology-error spike (n_j * eta_j > tau)
    if pred_err > float(ontology_threshold):
        return True, f"ontology_error_spike({pred_err:.3f}>{ontology_threshold:.2f})"
    if surprises >= 2 and pred_err > 0.10:
        return True, f"repeated_surprise(n={surprises},err={pred_err:.3f})"

    # 2. Controllable-graph oscillation: detect k-cycles (p = 2..max_cycle_period)
    hashes = list(recent_state_hashes)
    n_h = len(hashes)
    if n_h >= 4:
        for period in range(2, max(2, int(max_cycle_period)) + 1):
            span = period * max(2, int(min_cycle_repeats))
            if n_h >= span:
                tail = hashes[-span:]
                unit = tail[:period]
                # Require at least 2 distinct states in the cycle (genuine oscillation, not self-loop)
                if len(set(unit)) >= 2:
                    is_periodic = all(tail[i] == unit[i % period] for i in range(span))
                    if is_periodic:
                        return True, f"controllable_cycle_p{period}"

    # 3. Bounded SCC / recurrent-basin stagnation (including self-loops & mixed short loops)
    win = min(n_h, max(6, int(cycle_window)))
    if win >= 6:
        tail_win = hashes[-win:]
        uniq_cnt = len(set(tail_win))
        if uniq_cnt <= max(2, win // 3) and stall >= max(4, win // 2):
            return True, f"controllable_scc_stagnation(uniq={uniq_cnt}/{win})"

    # 4. Sustained progress stall
    if stall >= int(stall_steps_threshold):
        return True, f"progress_stall(steps={stall})"

    # 5. Clock-urgency stall
    if clk >= float(urgent_clock_ratio) and stall >= max(4, int(stall_steps_threshold) // 2):
        return True, f"clock_urgency_stall(clk={clk:.2f},steps={stall})"

    return False, "nominal"


# ---------------------------------------------------------------------------
# Replay-Verified Fixed-DSL Parser & 100% Retrodiction Gate
# (Narcissus 2608.25657 + Kepler 2610.00834 / 2611.11057 + TCIRL 2609.07461)
# ---------------------------------------------------------------------------

_DSL_PATTERN = re.compile(
    r"@(fluent|latch_guard|subgoal|spatial_focus)\s*\(([^()\n]{1,240})\)",
    flags=re.IGNORECASE,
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
    try:
        if "." not in s and "e" not in low:
            return int(s)
        return float(s)
    except ValueError:
        return s


def _parse_arg_list(arg_str: str) -> Tuple[List[Any], Dict[str, Any]]:
    pos: List[Any] = []
    kw: Dict[str, Any] = {}
    for part in arg_str.split(","):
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

        rule = DSLRule(kind=kind, raw=m.group(0).strip(), params=params)
        sig = rule.signature()
        if sig not in seen:
            seen.add(sig)
            rules.append(rule)

    return rules


def _extract_transition_fields(tr: Any) -> Dict[str, Any]:
    """Duck-typed extractor supporting `ObservedTransition`, dicts, and `TransitionRecord`."""
    if isinstance(tr, Mapping):
        prev_f = tr.get("prev_frame", tr.get("frame_before"))
        next_f = tr.get("next_frame", tr.get("frame_after"))
        act = tr.get("action_key", tr.get("action", tr.get("action_id", 0)))
        dpx = tr.get("delta_pixels", tr.get("nope_delta", None))
        cd = tr.get("color_deltas", None)
        prev_counts = tr.get("prev_color_counts", None)
        next_counts = tr.get("next_color_counts", None)
        rst = bool(tr.get("reset_occurred", tr.get("is_reset", False)))
        adv = bool(tr.get("level_advanced", tr.get("won_level", False)))
    else:
        prev_f = getattr(tr, "prev_frame", getattr(tr, "frame_before", None))
        next_f = getattr(tr, "next_frame", getattr(tr, "frame_after", None))
        act = getattr(tr, "action_key", getattr(tr, "action", getattr(tr, "action_id", 0)))
        dpx = getattr(tr, "delta_pixels", getattr(tr, "nope_delta", None))
        cd = getattr(tr, "color_deltas", None)
        prev_counts = getattr(tr, "prev_color_counts", None)
        next_counts = getattr(tr, "next_color_counts", None)
        rst = bool(getattr(tr, "reset_occurred", getattr(tr, "is_reset", False)))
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
        "action_key": act,
        "prev_frame": prev_f,
        "next_frame": next_f,
        "delta_pixels": int(dpx),
        "color_deltas": dict(cd) if cd is not None else {},
        "prev_color_counts": dict(prev_counts) if prev_counts is not None else {},
        "next_color_counts": dict(next_counts) if next_counts is not None else {},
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


def _action_matches(rule_action: Any, observed_action: Any) -> bool:
    if rule_action in ("*", "any", None, ""):
        return True
    if rule_action == observed_action:
        return True
    # Match integer action family (e.g. `6` matches `(6, x, y)`, `"A1"` matches `1`)
    if isinstance(observed_action, tuple) and len(observed_action) >= 1:
        if str(rule_action).lstrip("Aa") == str(observed_action[0]):
            return True
    if str(rule_action).lstrip("Aa") == str(observed_action).lstrip("Aa"):
        return True
    return False


def verify_hypothesis_retrodiction(
    rule: DSLRule,
    transition_buffer: Sequence[Any],
) -> Tuple[bool, float, int]:
    """
    Deterministic 100% Retrodiction Verifier (Kepler, arXiv:2610.00834).

    Checks any proposed `@fluent` or `@latch_guard` hypothesis against EVERY applicable
    observed transition in `transition_buffer`. A rule is accepted ONLY IF:
      - `support_count >= 1` (at least one applicable empirical observation), AND
      - `matched_count == support_count` (strict 100.0% retrodiction accuracy, zero counterexamples).

    Geometric `@subgoal` and `@spatial_focus` hints are validated for valid grid bounds
    and positive weights.
    """
    if rule.kind in ("subgoal", "spatial_focus"):
        p = rule.params
        if rule.kind == "subgoal":
            ok = (
                0 <= int(p.get("x", -1)) < 64
                and 0 <= int(p.get("y", -1)) < 64
                and 0 <= int(p.get("color", -1)) <= 15
                and float(p.get("weight", 0.0)) > 0.0
            )
        else:
            ok = (
                0 <= int(p.get("y0", -1)) <= int(p.get("y1", -1)) < 64
                and 0 <= int(p.get("x0", -1)) <= int(p.get("x1", -1)) < 64
                and float(p.get("weight", 0.0)) > 0.0
            )
        rule.verified = bool(ok)
        rule.retrodiction_accuracy = 1.0 if ok else 0.0
        rule.support_count = len(transition_buffer)
        return rule.verified, rule.retrodiction_accuracy, rule.support_count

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

        for tr in transition_buffer:
            tf = _extract_transition_fields(tr)
            if tf["reset_occurred"]:
                continue
            if not _action_matches(act_filter, tf["action_key"]):
                continue
            if op in ("conserved", "delta_pos", "delta_neg", "nonzero"):
                if col not in tf["color_deltas"] and not tf["color_deltas"]:
                    continue
                dc = float(tf["color_deltas"].get(col, 0))
                applicable += 1
                if _eval_numeric_op(dc, op, val):
                    matched += 1
            else:
                # State-level count invariant evaluated on next_color_counts (or prev)
                counts_map = tf["next_color_counts"] or tf["prev_color_counts"]
                if not counts_map:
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
                ok = tf["delta_pixels"] > 0
            elif effect == "noop":
                ok = tf["delta_pixels"] == 0
            elif effect == "advance":
                ok = tf["level_advanced"]
            elif effect == "reset":
                ok = tf["reset_occurred"]
            elif effect == "delta_pos":
                ok = float(tf["color_deltas"].get(targ_col, 0)) > 0.0
            elif effect == "delta_neg":
                ok = float(tf["color_deltas"].get(targ_col, 0)) < 0.0
            elif effect == "conserved":
                ok = float(tf["color_deltas"].get(targ_col, 0)) == 0.0
            else:
                ok = False
            if ok:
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
) -> Tuple[List[DSLRule], List[DSLRule]]:
    """Partitions parsed DSL rules into `(verified_rules, rejected_rules)`."""
    verified: List[DSLRule] = []
    rejected: List[DSLRule] = []
    for r in rules:
        ok, _, _ = verify_hypothesis_retrodiction(r, transition_buffer)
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
# Main System-2 Orchestrator: `Arc3System2Bridge`
# ---------------------------------------------------------------------------


class Arc3System2Bridge:
    """
    Grounded Multimodal Neuro-Symbolic System-2 Bridge for `DarkSnailArc3Agent`.

    Replaces blind text-only digit tie-breaking and overlapping token-fraction slicing with:
      - SARBLOH 256x256 Annotated Blueprint + <400-token Measured-Guessed Briefing,
      - OPINE ontology-error & controllable-cycle/SCC wake trigger,
      - Exact `offset_mapping` token-span alignment for `[G0..G4]` and `[0..K-1]`,
      - Blank-Image Vision-Ablation Contrastive Arbiter (`2606.31257`),
      - Fixed-DSL `@fluent`/`@latch_guard`/`@subgoal`/`@spatial_focus` synthesis with
        strict 100% retrodiction replay verification (`Kepler`),
      - Self-contained `bfloat16`-safe Stiefel Procrustes Callosal alignment &
        `TTT-Consolidate` episodic failure consolidation (`2607.25299`, `2611.02104`).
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
        max_new_tokens: int = 96,
        ontology_threshold: float = 0.25,
        stall_steps_threshold: int = 12,
        system2_mode: str = "multimodal",
        seed: int = 1729,
    ):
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
        self.max_new_tokens = int(max_new_tokens)
        self.ontology_threshold = float(ontology_threshold)
        self.stall_steps_threshold = int(stall_steps_threshold)
        self.system2_mode = str(system2_mode)
        self.seed = int(seed)

        self.ontology_tracker = OpineOntologyTracker()
        self.stiefel_aligner = StiefelCallosalAligner(
            d_in=self.d_callosal,
            r=self.stiefel_rank,
            seed=self.seed,
        )
        self.verified_rules: List[DSLRule] = []
        self.failure_buffer: deque = deque(maxlen=64)
        self.calls_made: int = 0
        self.calls_this_level: int = 0
        self.last_result: Optional[System2DeliberationResult] = None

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

    def reset_level_state(self) -> None:
        """Clears per-level counters while preserving cross-level Stiefel alignment & verified rules."""
        self.calls_this_level = 0
        self.ontology_tracker.reset()

    def should_wake(
        self,
        prediction_error: float,
        surprise_count: int,
        recent_state_hashes: Sequence[str],
        clock_ratio: float,
        steps_since_progress: int,
    ) -> Tuple[bool, str]:
        return should_wake_system2(
            prediction_error=prediction_error,
            surprise_count=surprise_count,
            recent_state_hashes=recent_state_hashes,
            clock_ratio=clock_ratio,
            steps_since_progress=steps_since_progress,
            ontology_threshold=self.ontology_threshold,
            stall_steps_threshold=self.stall_steps_threshold,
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
    ) -> str:
        return build_measured_guessed_briefing(
            state_summary=state_summary,
            recent_transitions=recent_transitions,
            invariants=invariants,
            candidate_actions=candidate_actions,
            max_tokens=self.briefing_max_tokens,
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

    def _encode_inputs(
        self,
        briefing: str,
        image: Optional[Image.Image],
        device: torch.device,
    ) -> Tuple[Dict[str, Any], bool]:
        """Encodes multimodal or text-only inputs safely for HuggingFace or mock models."""
        used_image = False
        enc: Any = None
        prompt_text = briefing
        if self.processor is not None and image is not None and self.system2_mode == "multimodal":
            if hasattr(self.processor, "apply_chat_template"):
                try:
                    messages = [
                        {
                            "role": "user",
                            "content": [
                                {"type": "image"},
                                {"type": "text", "text": briefing},
                            ],
                        }
                    ]
                    templated = self.processor.apply_chat_template(
                        messages,
                        add_generation_prompt=True,
                        tokenize=False,
                    )
                    if isinstance(templated, str) and templated:
                        prompt_text = templated
                except Exception:
                    prompt_text = briefing
            try:
                enc = self.processor(text=prompt_text, images=image, return_tensors="pt")
                used_image = True
            except TypeError:
                try:
                    enc = self.processor(prompt_text, image, return_tensors="pt")
                    used_image = True
                except Exception:
                    enc = None
            except Exception:
                enc = None

        if enc is None:
            prompt_text = briefing
            tok = self.tokenizer if self.tokenizer is not None else getattr(self.processor, "tokenizer", None)
            if tok is not None:
                try:
                    enc = tok(briefing, return_tensors="pt")
                except Exception:
                    ids = tok.encode(briefing) if hasattr(tok, "encode") else [0]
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
    ) -> System2DeliberationResult:
        """
        Executes a full grounded multimodal System-2 deliberation pass and returns a calibrated
        `System2DeliberationResult` consumable directly by `DarkSnailArc3Agent` from Level 1 onward.
        """
        grid = _normalize_grid_2d(grid_64x64)
        h_grid, w_grid = grid.shape
        comp_list = _coerce_component_list(grid, components)
        trans_list = list(recent_transitions) if recent_transitions is not None else []
        state_info = dict(state_summary) if state_summary is not None else {}
        if "components" not in state_info and "objects" not in state_info:
            state_info["components"] = comp_list

        # 1. Render 256x256 annotated Blueprint + <400-token Measured-Guessed Briefing
        blueprint_img = self.render_blueprint(grid, components=comp_list, cursor_pos=cursor_pos)
        inv_payload: Any = invariants if invariants is not None else {"verified_rules": self.verified_rules}
        cands_list = list(candidate_actions)[:8]
        briefing = self.build_briefing(
            state_summary=state_info,
            recent_transitions=trans_list,
            invariants=inv_payload,
            candidate_actions=cands_list,
        )
        approx_tokens = estimate_token_count(briefing)

        # Default calibrated outputs (always non-empty even in symbolic_offline mode)
        valid_k = len(cands_list)
        subgoal_weights = np.full(5, 0.2, dtype=np.float32)
        pi_map = np.ones((h_grid, w_grid), dtype=np.float32)
        action_priors: Dict[Any, float] = {}

        if self.lh_model is None or self.system2_mode == "symbolic_offline":
            # Pure offline calibrated fallback: still returns clean non-empty subgoal_weights & precision map
            for idx_k, cand in enumerate(cands_list):
                ak = cand[1] if (isinstance(cand, tuple) and len(cand) >= 2) else (
                    cand.get("action_key", idx_k) if isinstance(cand, Mapping) else cand
                )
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
                diagnostics={"mode": "symbolic_offline"},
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

        enc_img, used_image = self._encode_inputs(briefing, blueprint_img, dev)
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

        with torch.no_grad():
            out_img = self.lh_model(**enc_img, output_hidden_states=True)
            logits_img = getattr(out_img, "logits", None)
            hidden_states = getattr(out_img, "hidden_states", None)

            # Optional Blank-Image Vision-Ablation pass (arXiv:2606.31257)
            logits_blank = None
            h_blank_layer = None
            if self.enable_vision_ablation and used_image:
                blank_img = render_blank_blueprint(self.blueprint_size)
                enc_blank, _ = self._encode_inputs(briefing, blank_img, dev)
                out_blank = self.lh_model(**enc_blank, output_hidden_states=True)
                logits_blank = getattr(out_blank, "logits", None)
                hs_blank = getattr(out_blank, "hidden_states", None)
                if hs_blank is not None and len(hs_blank) > 0:
                    idx_lb = min(self.hook_layer + 1, len(hs_blank) - 1)
                    h_blank_layer = hs_blank[idx_lb].float()

            # Pathway A: Exact token-span Gram resonance (NO T_seq // 6 or T_seq // 4 slicing!)
            if hidden_states is not None and len(hidden_states) > 0:
                idx_l = min(self.hook_layer + 1, len(hidden_states) - 1)
                h_layer = hidden_states[idx_l].float()
                if h_layer.ndim == 3 and h_layer.shape[1] >= 2:
                    t_seq = int(h_layer.shape[1])
                    # Locate exact spans for [G0..G4] and [0..valid_k-1] on the encoded prompt text
                    sg_markers = [f"[G{i}]" for i in range(5)]
                    cand_markers = [f"[{i}]" for i in range(valid_k)]
                    span_text = str(getattr(self, "_last_encoded_text", briefing) or briefing)
                    token_spans = locate_token_spans(
                        tok_for_spans,
                        span_text,
                        sg_markers + cand_markers,
                        seq_len=t_seq,
                    )
                    # If multimodal processor expanded `<|image|>` into extra vision tokens before the text,
                    # shift text marker spans right by the exact vision-token expansion delta!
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
                        except Exception:
                            pass

                    # Vision-ablation hidden-state contrast when blank-image pass ran
                    h_tok_raw = h_layer[0]
                    if h_blank_layer is not None and h_blank_layer.shape == h_layer.shape:
                        h_diff = h_tok_raw - h_blank_layer[0]
                        h_for_gram = h_tok_raw + 0.5 * self.vision_ablation_beta * h_diff
                    else:
                        h_for_gram = h_tok_raw

                    h_sphere = self._all_but_the_top_sphere(h_for_gram)
                    # Query vector anchored on final non-padding prompt token(s)
                    h_query = F.normalize(h_sphere[-1], p=2, dim=-1)

                    # 5 Subgoal Archetype weights in Delta^4 (active from Level 1 onward!)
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

                    # Candidate action Gram resonance over exact [0]..[K-1] spans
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
                        g_t = torch.tensor(gram_scores, dtype=torch.float32) / max(0.08, 0.5 * temp_g)
                        p_gram_np = F.softmax(g_t, dim=-1).cpu().numpy()
                        gram_resonance_computed = True

                    # Stiefel-aligned Callosal latent modulation of `z_H_super`
                    pooled_h = h_for_gram.mean(dim=0)  # (D,)
                    if pooled_h.numel() >= self.d_callosal:
                        # Deterministic chunk-mean down-projection to d_callosal before Stiefel alignment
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

            # Pathway B: Vision-Ablation Contrastive Digit Logit Prior
            if logits_img is not None and logits_img.ndim == 3 and valid_k > 0:
                cand_logits_img = self._extract_candidate_digit_logits(logits_img[0, -1, :], valid_k)
                if logits_blank is not None and logits_blank.ndim == 3:
                    cand_logits_blank = self._extract_candidate_digit_logits(logits_blank[0, -1, :], valid_k)
                    cand_logits_grounded, vision_margin = vision_ablation_contrast(
                        cand_logits_img, cand_logits_blank, beta=self.vision_ablation_beta
                    )
                else:
                    cand_logits_grounded = cand_logits_img
                p_lh_np = F.softmax(cand_logits_grounded / max(0.05, temp_g), dim=-1).cpu().numpy()

            # Pathway C: Optional Fixed-DSL Hypothesis Generation + 100% Retrodiction Gate
            if self.enable_dsl_generation and hasattr(self.lh_model, "generate"):
                try:
                    pad_id = getattr(tok_for_spans, "pad_token_id", None)
                    if pad_id is None:
                        eos_raw = getattr(tok_for_spans, "eos_token_id", None)
                        if eos_raw is None:
                            eos_raw = getattr(
                                getattr(self.lh_model, "config", None), "eos_token_id", None
                            )
                        if isinstance(eos_raw, (list, tuple)):
                            pad_id = int(eos_raw[0]) if eos_raw else None
                        elif eos_raw is not None:
                            pad_id = int(eos_raw)
                    gen_kwargs: Dict[str, Any] = {
                        "max_new_tokens": self.max_new_tokens,
                        "do_sample": False,
                    }
                    if pad_id is not None:
                        gen_kwargs["pad_token_id"] = int(pad_id)
                    try:
                        gen_ids = self.lh_model.generate(**enc_img, **gen_kwargs)
                    except TypeError:
                        gen_kwargs.pop("pad_token_id", None)
                        gen_ids = self.lh_model.generate(**enc_img, **gen_kwargs)
                    if isinstance(gen_ids, str):
                        raw_generation = gen_ids
                    elif tok_for_spans is not None and hasattr(tok_for_spans, "decode"):
                        prompt_len = int(enc_img["input_ids"].shape[-1]) if "input_ids" in enc_img else 0
                        seq_out = gen_ids[0] if (hasattr(gen_ids, "ndim") and gen_ids.ndim >= 2) else gen_ids
                        if hasattr(seq_out, "__len__") and len(seq_out) > prompt_len:
                            seq_out = seq_out[prompt_len:]
                        raw_generation = str(tok_for_spans.decode(seq_out, skip_special_tokens=True))
                except Exception:
                    raw_generation = ""

        # Parse & strictly verify any emitted DSL rules against empirical transition buffer
        if raw_generation:
            parsed_rules = parse_dsl_hypotheses(raw_generation)
            new_verified, new_rejected = verify_rules_batch(parsed_rules, trans_list)
            existing_sigs = {r.signature() for r in self.verified_rules}
            for vr in new_verified:
                if vr.signature() not in existing_sigs:
                    self.verified_rules.append(vr)
                    existing_sigs.add(vr.signature())

        # Fuse Pathway A + Pathway B into calibrated action_priors (NO 1e-5 clamping!)
        # If vision ablation ran and detected zero grounding margin, gracefully shift weight to Gram/uniform
        vision_conf = 1.0
        if self.enable_vision_ablation and used_image:
            vision_conf = float(1.0 - math.exp(-vision_margin / 0.05)) if vision_margin > 0.0 else 0.15

        if valid_k > 0 and (p_lh_np is not None or p_gram_np is not None):
            if p_lh_np is not None and p_gram_np is not None:
                w_lh = (1.0 - alpha_ei) * vision_conf
                w_gr = alpha_ei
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
                ak = cand[1] if (isinstance(cand, tuple) and len(cand) >= 2) else (
                    cand.get("action_key", k_idx) if isinstance(cand, Mapping) else cand
                )
                pk = float(p_fused[k_idx])
                # Calibrated advantage prior in [0.0, 1.5] directly usable by System-1 scorer
                action_priors[ak] = float(1.50 * max(0.0, pk - p_unif))
                if isinstance(ak, tuple) and len(ak) == 3 and int(ak[0]) == 6:
                    cx_k, cy_k = float(ak[1]), float(ak[2])
                    gauss = np.exp(-((yy - cy_k) ** 2 + (xx - cx_k) ** 2) / (2.0 * 4.0 ** 2))
                    pi_map += float(1.50 * pk) * gauss

            # Project verified @subgoal and @spatial_focus rules into the 64x64 spatial precision map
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
                "used_image": used_image,
                "vision_confidence": vision_conf,
                "num_components": len(comp_list),
                "new_verified_count": len(new_verified),
                "new_rejected_count": len(new_rejected),
                "calls_made": self.calls_made,
                "calls_this_level": self.calls_this_level,
            },
        )
        self.last_result = res
        return res


__all__ = [
    "ARC3_PALETTE_RGB",
    "SUBGOAL_ARCHETYPE_LABELS",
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
    "verify_hypothesis_retrodiction",
    "verify_rules_batch",
    "locate_token_spans",
    "vision_ablation_contrast",
    "project_stiefel_orthogonal",
    "cayley_retract_so",
]
