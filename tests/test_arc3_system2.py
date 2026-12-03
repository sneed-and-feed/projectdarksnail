"""
Unit and Integration Test Suite for DarkSnail Dec-2026 Multimodal System-2 Bridge,
FPRM Zeno-Amygdala Controller, and ARC-AGI-3 Evaluation CLI.

All tests run 100% on CPU using domain-general synthetic 2D 16-color grids and mock
multimodal Gemma 4 forward/generate stubs (zero external data or game-ID dependencies).
"""

from __future__ import annotations

import importlib.util
from pathlib import Path
import re
from types import SimpleNamespace
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from PIL import Image
import pytest
import torch
import torch.nn as nn

from darksnail.antenna import (
    DarkSnailSchedule,
    ZenoAmygdalaController,
    project_simplex_box,
    stiefel_simplex_step,
)
from darksnail.arc3_system2 import (
    Arc3System2Bridge,
    BlueprintComponent,
    DSLRule,
    ObservedTransition,
    OpineOntologyTracker,
    StiefelCallosalAligner,
    System2DeliberationResult,
    build_measured_guessed_briefing,
    cayley_retract_so,
    estimate_token_count,
    extract_grid_components,
    locate_token_spans,
    parse_dsl_hypotheses,
    project_stiefel_orthogonal,
    render_annotated_blueprint,
    render_blank_blueprint,
    should_wake_system2,
    verify_hypothesis_retrodiction,
    verify_rules_batch,
    vision_ablation_contrast,
)


# ---------------------------------------------------------------------------
# Mock Fast Tokenizer, Slow Tokenizer, Multimodal Processor & Gemma 4 Stub
# ---------------------------------------------------------------------------


class MockFastTokenizer:
    """Word/punctuation tokenizer supporting exact `return_offsets_mapping=True`."""

    _TOK_RE = re.compile(r"\[[A-Za-z0-9_]+\]|[A-Za-z0-9_]+|[^\sA-Za-z0-9_]")

    def __init__(self, support_offsets: bool = True):
        self.support_offsets = support_offsets
        self._vocab: Dict[str, int] = {str(i): 10 + i for i in range(10)}
        self._id_to_tok: Dict[int, str] = {v: k for k, v in self._vocab.items()}
        self._next_id = 30

    def _intern(self, tok: str) -> int:
        if tok not in self._vocab:
            self._vocab[tok] = self._next_id
            self._id_to_tok[self._next_id] = tok
            self._next_id += 1
        return self._vocab[tok]

    def encode(self, text: str, add_special_tokens: bool = False) -> List[int]:
        ids = [self._intern(m.group(0)) for m in self._TOK_RE.finditer(text)]
        if add_special_tokens:
            return [1] + ids
        return ids

    def decode(self, ids: Any, skip_special_tokens: bool = True) -> str:
        if hasattr(ids, "tolist"):
            ids = ids.tolist()
        return " ".join(self._id_to_tok.get(int(i), "") for i in ids if int(i) != 1)

    def __call__(
        self,
        text: str,
        return_tensors: Optional[str] = None,
        return_offsets_mapping: bool = False,
        add_special_tokens: bool = True,
    ) -> Dict[str, Any]:
        ids: List[int] = [1] if add_special_tokens else []
        offsets: List[Tuple[int, int]] = [(0, 0)] if add_special_tokens else []
        for m in self._TOK_RE.finditer(text):
            ids.append(self._intern(m.group(0)))
            offsets.append((m.start(), m.end()))

        out: Dict[str, Any] = {
            "input_ids": torch.tensor([ids], dtype=torch.long) if return_tensors == "pt" else ids,
        }
        if return_offsets_mapping:
            if not self.support_offsets:
                raise NotImplementedError("Slow tokenizer does not support offset_mapping")
            out["offset_mapping"] = [offsets]
        return out


class MockMultimodalProcessor:
    """Packs text + PIL image summary tensor `pixel_values` cleanly for the mock Gemma 4 stub."""

    def __init__(self, tokenizer: MockFastTokenizer):
        self.tokenizer = tokenizer

    def __call__(
        self,
        text: str,
        images: Optional[Image.Image] = None,
        return_tensors: str = "pt",
    ) -> Dict[str, Any]:
        enc = self.tokenizer(text, return_tensors=return_tensors)
        if images is not None:
            arr = np.asarray(images.convert("RGB"), dtype=np.float32) / 255.0
            enc["pixel_values"] = torch.from_numpy(arr).permute(2, 0, 1).unsqueeze(0)
        return enc


class MockMultimodalGemma4(nn.Module):
    """
    Lightweight CPU multimodal stub returning `logits`, `hidden_states`, and `generate(...)`.
    Sensitive to `pixel_values` variance so blueprint vs. blank-image vision ablation yields
    a genuine positive visual grounding margin while suppressing blank-image prior bias.
    """

    def __init__(
        self,
        vocab_size: int = 256,
        hidden_dim: int = 64,
        num_layers: int = 4,
        preferred_img_digit: int = 2,
        preferred_blank_digit: int = 0,
        generated_dsl: str = "",
    ):
        super().__init__()
        self.vocab_size = vocab_size
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers
        self.preferred_img_digit = preferred_img_digit
        self.preferred_blank_digit = preferred_blank_digit
        self.generated_dsl = generated_dsl
        self.dummy_param = nn.Parameter(torch.zeros(1))
        self.forward_calls = 0

    def forward(
        self,
        input_ids: torch.Tensor,
        pixel_values: Optional[torch.Tensor] = None,
        output_hidden_states: bool = True,
        **kwargs: Any,
    ) -> SimpleNamespace:
        self.forward_calls += 1
        bsz, t_seq = input_ids.shape
        device = input_ids.device

        # Detect whether image carries real spatial structure vs. uniform blank gray
        img_std = float(pixel_values.float().std().item()) if pixel_values is not None else 0.0
        is_rich_image = img_std > 0.02

        # Deterministic token-dependent hidden states so each token span has a distinct vector
        pos = torch.arange(t_seq, device=device, dtype=torch.float32).unsqueeze(-1)
        tok_f = input_ids.float().unsqueeze(-1)
        freq = torch.linspace(0.2, 3.1, self.hidden_dim, device=device).view(1, 1, -1)
        h = torch.sin(0.37 * tok_f * freq + 0.13 * pos * freq) + 0.5 * torch.cos(0.19 * tok_f * freq)
        if is_rich_image:
            # Inject visual shift aligned with token positions so visual Gram contrast is active
            h = h + 0.45 * torch.cos(0.11 * pos * freq + 1.0)
        # Anchor query token (-1) toward token index of preferred digit span if present
        hidden_states = tuple(h + 0.02 * l_idx for l_idx in range(self.num_layers + 1))

        logits = torch.zeros(bsz, t_seq, self.vocab_size, device=device, dtype=torch.float32)
        # Digit token IDs in MockFastTokenizer are `10 + digit`
        if is_rich_image:
            logits[:, -1, 10 + self.preferred_img_digit] = 3.2
            logits[:, -1, 10 + self.preferred_blank_digit] = 1.4
        else:
            # Blank image exhibits strong language-prior bias toward preferred_blank_digit
            logits[:, -1, 10 + self.preferred_blank_digit] = 2.8
            logits[:, -1, 10 + self.preferred_img_digit] = 0.2

        return SimpleNamespace(
            logits=logits,
            hidden_states=hidden_states if output_hidden_states else None,
        )

    def generate(self, **kwargs: Any) -> str:
        return self.generated_dsl


def _make_synthetic_grid() -> np.ndarray:
    grid = np.zeros((64, 64), dtype=np.int32)
    grid[8:16, 10:18] = 2   # Component A (color 2)
    grid[24:34, 30:42] = 3  # Component B (color 3)
    grid[46:52, 12:18] = 4  # Component C (color 4)
    return grid


# ---------------------------------------------------------------------------
# 1. Blueprint Rendering & Briefing Token Budget (SARBLOH)
# ---------------------------------------------------------------------------


def test_blueprint_rendering_and_component_extraction():
    grid = _make_synthetic_grid()
    comps = extract_grid_components(grid)
    assert len(comps) == 3
    assert all(isinstance(c, BlueprintComponent) for c in comps)
    assert comps[0].color == 3  # Largest foreground area (10 x 12 = 120)
    assert comps[0].area == 120

    img = render_annotated_blueprint(grid, components=comps, cursor_pos=(14, 12), size=256)
    assert isinstance(img, Image.Image)
    assert img.mode == "RGB"
    assert img.size == (256, 256)

    arr = np.asarray(img, dtype=np.float32)
    blank = np.asarray(render_blank_blueprint(256), dtype=np.float32)
    assert arr.shape == (256, 256, 3)
    assert blank.shape == (256, 256, 3)
    assert float(arr.std()) > 15.0
    assert float(blank.std()) == 0.0

    # Custom output size check
    img_small = render_annotated_blueprint(grid, components=None, size=128)
    assert img_small.size == (128, 128)


def test_measured_guessed_briefing_under_400_tokens():
    grid = _make_synthetic_grid()
    comps = extract_grid_components(grid)
    transitions = [
        ObservedTransition(
            prev_hash=f"h{i}",
            action_key=(6, 12 + i, 10 + i) if i % 2 == 0 else (i % 4) + 1,
            next_hash=f"h{i+1}",
            delta_pixels=12 + i,
            color_deltas={2: 0, 3: 4, 4: -4},
        )
        for i in range(10)
    ]
    cands = [
        (1.2, 1, None),
        (0.9, 2, None),
        (0.8, (6, 14, 12), {"kind": "cc"}),
        (0.7, (6, 35, 28), {"kind": "cc"}),
        (0.5, (6, 15, 48), {"kind": "cc"}),
    ]
    briefing = build_measured_guessed_briefing(
        state_summary={
            "level": 1,
            "step": 42,
            "state_hash": "abcdef1234567890",
            "phi_topo": 0.42,
            "e_target": 1.75,
            "ontology_error": 0.38,
            "steps_since_progress": 12,
            "clock_ratio": 0.35,
            "components": comps,
        },
        recent_transitions=transitions,
        invariants={
            "conserved_colors": [2, 5],
            "changed_colors": {3: 4, 4: -4},
            "verified_rules": [DSLRule(kind="fluent", raw="@fluent(color=2,op=conserved)")],
        },
        candidate_actions=cands,
        max_tokens=380,
    )
    tok_est = estimate_token_count(briefing)
    assert tok_est < 400, f"Briefing exceeded 400-token budget: {tok_est}"
    for g_idx in range(5):
        assert f"[G{g_idx}]" in briefing
    for k_idx in range(len(cands)):
        assert f"[{k_idx}]" in briefing
    assert "Best[0-9]:" in briefing


# ---------------------------------------------------------------------------
# 2. OPINE Ontology-Error & Controllable-Cycle Wake Trigger
# ---------------------------------------------------------------------------


def test_opine_ontology_tracker_and_wake_triggers():
    tracker = OpineOntologyTracker(num_outcome_classes=4)
    # Deterministic identical outcomes -> zero ontology error
    assert tracker.record(("obj_a", 1, "ctx0"), "moved_east") == 0.0
    assert tracker.record(("obj_a", 1, "ctx0"), "moved_east") == 0.0
    assert tracker.total_surprises == 0

    # Conflicting outcome on same lifted tuple -> ontology error spike > 0.25
    err = tracker.record(("obj_a", 1, "ctx0"), "blocked")
    assert tracker.total_surprises == 1
    assert err > 0.25

    # 1. Nominal regime: no wake
    wake, reason = should_wake_system2(
        prediction_error=0.05,
        surprise_count=0,
        recent_state_hashes=["s0", "s1", "s2", "s3", "s4", "s5"],
        clock_ratio=0.20,
        steps_since_progress=2,
    )
    assert wake is False
    assert reason == "nominal"

    # 2. Ontology-error spike wakes System-2
    wake_ont, reason_ont = should_wake_system2(
        prediction_error=err,
        surprise_count=1,
        recent_state_hashes=["s0", "s1", "s2", "s3"],
        clock_ratio=0.10,
        steps_since_progress=1,
    )
    assert wake_ont is True
    assert "ontology_error_spike" in reason_ont

    # 3. 2-cycle oscillation (A-B-A-B) wakes even when steps_since_progress is low!
    wake_2c, reason_2c = should_wake_system2(
        prediction_error=0.0,
        surprise_count=0,
        recent_state_hashes=["s0", "A", "B", "A", "B"],
        clock_ratio=0.10,
        steps_since_progress=1,
    )
    assert wake_2c is True
    assert reason_2c == "controllable_cycle_p2"

    # 4. 3-cycle oscillation (A-B-C-A-B-C) wakes
    wake_3c, reason_3c = should_wake_system2(
        prediction_error=0.0,
        surprise_count=0,
        recent_state_hashes=["A", "B", "C", "A", "B", "C"],
        clock_ratio=0.10,
        steps_since_progress=2,
    )
    assert wake_3c is True
    assert reason_3c == "controllable_cycle_p3"

    # 5. Bounded SCC stagnation (aperiodic small recurrent basin without pure cycle/self-loop) wakes
    wake_scc, reason_scc = should_wake_system2(
        prediction_error=0.0,
        surprise_count=0,
        recent_state_hashes=["X", "Y", "Z", "X", "Z", "Y", "X", "X", "Z"],
        clock_ratio=0.20,
        steps_since_progress=6,
    )
    assert wake_scc is True
    assert "controllable_scc_stagnation" in reason_scc

    # 6. Sustained progress stall wakes
    wake_st, reason_st = should_wake_system2(
        prediction_error=0.0,
        surprise_count=0,
        recent_state_hashes=[f"u{i}" for i in range(12)],
        clock_ratio=0.20,
        steps_since_progress=12,
    )
    assert wake_st is True
    assert "progress_stall" in reason_st


# ---------------------------------------------------------------------------
# 3. Exact Token-Span Alignment (`offset_mapping` + Slow Fallback)
# ---------------------------------------------------------------------------


def test_locate_token_spans_exact_and_non_overlapping():
    briefing = (
        "STATE L=0 t=5 h=deadbeef\n"
        "GOALS [G0] align_reference [G1] transport_pack [G2] symmetry_repair [G3] clear_anomaly [G4] latch_dock\n"
        "CANDS\n"
        "[0] A1 p=0.40\n"
        "[1] A2 p=0.35\n"
        "[2] A6(14,12) p=0.90\n"
        "Best[0-9]: "
    )
    markers = [f"[G{i}]" for i in range(5)] + ["[0]", "[1]", "[2]"]

    # Fast tokenizer with return_offsets_mapping=True
    fast_tok = MockFastTokenizer(support_offsets=True)
    spans_fast = locate_token_spans(fast_tok, briefing, markers)
    assert set(spans_fast.keys()) == set(markers)

    # Verify strict ordering & ZERO overlap between [G0..G4] and [0..2]
    ordered = sorted(spans_fast.items(), key=lambda kv: kv[1][0])
    for i in range(len(ordered) - 1):
        _, (s0, e0) = ordered[i]
        _, (s1, e1) = ordered[i + 1]
        assert s0 < e0 <= s1 < e1, f"Overlapping spans detected: {ordered[i]} vs {ordered[i+1]}"

    # Verify [G4] strictly precedes [0] (unlike legacy overlapping T_seq//6 & T_seq//4)
    assert spans_fast["[G4]"][1] <= spans_fast["[0]"][0]

    # Slow tokenizer fallback without offset_mapping
    slow_tok = MockFastTokenizer(support_offsets=False)
    spans_slow = locate_token_spans(slow_tok, briefing, markers)
    assert set(spans_slow.keys()) == set(markers)
    assert spans_slow["[G4]"][1] <= spans_slow["[0]"][0]


# ---------------------------------------------------------------------------
# 4. Blank-Image Vision-Ablation Contrast
# ---------------------------------------------------------------------------


def test_vision_ablation_contrast_suppresses_text_prior_hallucination():
    # Case A: Identical logits -> zero vision margin
    l_same = torch.tensor([1.0, 2.0, 0.5, 0.1])
    out_same, margin_same = vision_ablation_contrast(l_same, l_same.clone(), beta=1.0)
    assert margin_same == pytest.approx(0.0, abs=1e-7)
    assert torch.allclose(out_same, l_same)

    # Case B: Candidate 0 has strong blank-image text prior (2.5), while Candidate 2 is visually
    # supported (2.4 with image vs 0.1 with blank image). Contrast must flip winner to Candidate 2!
    l_img = torch.tensor([2.5, 0.5, 2.4, 0.0])
    l_blank = torch.tensor([2.6, 0.5, 0.1, 0.0])
    out_contrast, margin = vision_ablation_contrast(l_img, l_blank, beta=1.0)
    assert margin > 0.05
    assert int(torch.argmax(out_contrast).item()) == 2
    assert float(out_contrast[2] - out_contrast[0]) > 2.0


# ---------------------------------------------------------------------------
# 5. Replay-Verified Fixed-DSL Parser & 100% Retrodiction Gate
# ---------------------------------------------------------------------------


def test_dsl_parser_and_100pct_retrodiction_gate():
    f0 = _make_synthetic_grid()
    f1 = f0.copy()
    f1[24:26, 30:32] = 0  # Color 3 decreases by 4, Color 2 stays conserved
    f2 = f1.copy()
    f2[26:28, 30:32] = 0  # Color 3 decreases by 4 again, Color 2 still conserved
    f3 = f2.copy()        # No-op when color 4 is absent (simulated via a frame without color 4)
    f3_no4 = f2.copy()
    f3_no4[f3_no4 == 4] = 0

    buffer = [
        ObservedTransition("h0", 1, "h1", prev_frame=f0, next_frame=f1),
        ObservedTransition("h1", 1, "h2", prev_frame=f1, next_frame=f2),
        ObservedTransition("h2", 2, "h3", prev_frame=f3_no4, next_frame=f3_no4),
    ]

    llm_text = (
        "Analysis:\n"
        "@fluent(name=c2_inv, color=2, op=conserved)\n"
        "@fluent(name=c3_false_inv, color=3, op=conserved)\n"
        "@latch_guard(action=1, require_color=3, op=gt, value=0, effect=change)\n"
        "@latch_guard(action=1, require_color=3, op=gt, value=0, effect=noop)\n"
        "@latch_guard(action=5, require_color=9, op=gt, value=0, effect=change)\n"
        "@subgoal(x=14, y=12, color=2, weight=1.5)\n"
        "@spatial_focus(y0=8, x0=10, y1=16, x1=18, weight=1.2)\n"
    )
    rules = parse_dsl_hypotheses(llm_text)
    assert len(rules) == 7

    verified, rejected = verify_rules_batch(rules, buffer)
    verified_raw = [r.raw for r in verified]
    rejected_raw = [r.raw for r in rejected]

    # True fluent (c2 conserved) and true latch_guard (action=1, c3>0 -> change) PASS 100%
    assert any("c2_inv" in s for s in verified_raw)
    assert any("effect=change" in s and "action=1" in s for s in verified_raw)
    # Valid geometric subgoal and spatial focus PASS
    assert any(r.kind == "subgoal" for r in verified)
    assert any(r.kind == "spatial_focus" for r in verified)

    # False fluent (c3 conserved), contradicting latch_guard (effect=noop), and zero-support rule REJECTED
    assert any("c3_false_inv" in s for s in rejected_raw)
    assert any("effect=noop" in s for s in rejected_raw)
    assert any("action=5" in s for s in rejected_raw)
    assert len(verified) == 4 and len(rejected) == 3

    # Verify single counterexample (3/4 = 75%) strictly fails 100% gate
    partial_rule = DSLRule(kind="fluent", raw="@fluent(color=3, op=delta_neg)", params={"color": 3, "op": "delta_neg", "value": 0.0})
    ok, acc, sup = verify_hypothesis_retrodiction(partial_rule, buffer)
    assert ok is False
    assert sup == 3
    assert acc == pytest.approx(2.0 / 3.0, abs=1e-6)


# ---------------------------------------------------------------------------
# 6. Stiefel Procrustes (`St(512, 8)` / `SO(8)`), `bfloat16` Safety & TTT-Consolidate
# ---------------------------------------------------------------------------


def test_stiefel_procrustes_orthogonality_bfloat16_and_ttt_consolidate():
    torch.manual_seed(42)
    aligner = StiefelCallosalAligner(d_in=512, r=8, lr=0.08, seed=1729, dtype=torch.float32)
    assert aligner.orthogonality_error() < 1e-5

    # Manifold-LoRA landing step preserves Stiefel orthogonality
    grad_X = torch.randn(512, 8)
    err_land = aligner.manifold_lora_landing_step(grad_X, lr=0.1)
    assert err_land < 1e-5
    assert aligner.orthogonality_error() < 1e-5

    # Cayley SO(8) retraction preserves orthogonality to machine precision
    R_next = cayley_retract_so(aligner.R, torch.randn(8, 8), lr=0.2)
    eye8 = torch.eye(8)
    assert float(torch.linalg.norm(R_next.t() @ R_next - eye8, ord="fro").item()) < 1e-5

    # Closed-form Stiefel Procrustes alignment
    src = torch.randn(24, 512)
    true_Q = project_stiefel_orthogonal(torch.randn(512, 8))
    tgt = src @ true_Q
    err_proc = aligner.procrustes_align(src, tgt)
    assert err_proc < 1e-5

    # TTT-Consolidate over episodic failure buffer reduces loss while preserving orthogonality
    aligner_ttt = StiefelCallosalAligner(d_in=512, r=8, lr=0.1, seed=7)
    failure_buf = [
        {"source": src[i], "target": tgt[i], "weight": 1.0 + 0.1 * i}
        for i in range(16)
    ]
    stats = aligner_ttt.consolidate_failure_buffer(failure_buf, n_steps=12, lr=0.1)
    assert stats["steps"] == 12
    assert stats["final_loss"] < stats["initial_loss"]
    assert stats["orthogonality_error"] < 1e-5

    # bfloat16 safety verification (no NaN/Inf, low orthogonality defect within bf16 precision)
    aligner_bf16 = StiefelCallosalAligner(d_in=64, r=8, lr=0.05, seed=13, dtype=torch.bfloat16)
    aligner_bf16.manifold_lora_landing_step(torch.randn(64, 8, dtype=torch.bfloat16))
    assert torch.isfinite(aligner_bf16.X).all()
    assert aligner_bf16.orthogonality_error() < 5e-2  # bf16 quantization floor ~1e-2


# ---------------------------------------------------------------------------
# 7. End-to-End `Arc3System2Bridge` Deliberation with Mock Multimodal Gemma 4
# ---------------------------------------------------------------------------


def test_arc3_system2_bridge_end_to_end_multimodal_deliberation():
    grid = _make_synthetic_grid()
    f_next = grid.copy()
    f_next[24:26, 30:32] = 0  # Color 2 conserved, color 3 changed
    transitions = [
        ObservedTransition("h0", (6, 14, 12), "h1", prev_frame=grid, next_frame=f_next),
    ]

    tok = MockFastTokenizer(support_offsets=True)
    proc = MockMultimodalProcessor(tok)
    dsl_out = (
        "@fluent(color=2, op=conserved) "
        "@fluent(color=3, op=conserved) "
        "@subgoal(x=14, y=12, color=2, weight=1.4) "
        "@spatial_focus(y0=8, x0=10, y1=16, x1=18, weight=0.9)"
    )
    mock_model = MockMultimodalGemma4(
        preferred_img_digit=2,
        preferred_blank_digit=0,
        generated_dsl=dsl_out,
    )

    bridge = Arc3System2Bridge(
        lh_model=mock_model,
        tokenizer=tok,
        processor=proc,
        hook_layer=2,
        d_callosal=512,
        stiefel_rank=8,
        enable_vision_ablation=True,
        enable_dsl_generation=True,
        system2_mode="multimodal",
    )

    candidates = [
        (0.8, 1, None),
        (0.7, 2, None),
        (0.5, (6, 14, 12), {"kind": "cc"}),
        (0.4, (6, 35, 28), {"kind": "cc"}),
    ]
    z_H = torch.randn(1, 32, 512, dtype=torch.float32)

    res = bridge.deliberate(
        grid_64x64=grid,
        candidate_actions=candidates,
        state_summary={"level": 0, "step": 10, "state_hash": "abc12345", "steps_since_progress": 12},
        recent_transitions=transitions,
        cursor_pos=(14, 12),
        z_H_super=z_H,
        amygdala_state={"gamma_E": 0.4, "gamma_I": 0.6, "temperature": 0.4},
        wake_reason="controllable_cycle_p2",
    )

    assert isinstance(res, System2DeliberationResult)
    assert res.called is True
    assert res.wake_reason == "controllable_cycle_p2"
    assert res.blueprint_image is not None and res.blueprint_image.size == (256, 256)
    assert res.briefing_approx_tokens < 400
    assert res.vision_margin > 0.05  # Vision ablation ran (2 forward passes: blueprint + blank)
    assert mock_model.forward_calls == 2

    # Calibrated action priors (no 1e-5 clamp!) favoring visually grounded candidate index 2: (6, 14, 12)
    assert res.action_priors[(6, 14, 12)] > 0.1
    assert res.action_priors[(6, 14, 12)] > res.action_priors[1]

    # Non-empty Level-1 subgoal weights on Delta^4
    assert res.subgoal_weights.shape == (5,)
    assert float(res.subgoal_weights.sum()) == pytest.approx(1.0, abs=1e-5)
    assert bool((res.subgoal_weights > 0.0).all())

    # 64x64 float32 spatial precision map boosted at (x=14, y=12) vs distant background (x=60, y=60)
    assert res.spatial_precision_map.shape == (64, 64)
    assert res.spatial_precision_map.dtype == np.float32
    assert float(res.spatial_precision_map[12, 14]) > float(res.spatial_precision_map[60, 60]) + 0.5

    # Retrodiction verifier accepted true fluent + subgoal + spatial_focus and rejected false fluent
    assert len(res.verified_rules) == 3
    assert len(res.rejected_rules) == 1
    assert res.pathway_a_injected is True
    assert res.gram_resonance_computed is True
    assert res.z_H_modulated is not None and res.z_H_modulated.shape == z_H.shape
    assert res.stiefel_orthogonality_error < 1e-5

    # Legacy dict adapter sanity
    legacy = res.to_legacy_dict()
    assert legacy["called"] is True
    assert legacy["pathway_b_priors"] == len(candidates)

    # Offline mode returns clean non-empty defaults without invoking model
    offline_bridge = Arc3System2Bridge(lh_model=None, system2_mode="symbolic_offline")
    res_off = offline_bridge.deliberate(grid, candidates)
    assert res_off.called is False
    assert res_off.subgoal_weights.shape == (5,)
    assert res_off.spatial_precision_map.shape == (64, 64)


# ---------------------------------------------------------------------------
# 8. `antenna.py` FPRM Cauchy Halting, Scale-Normalized `zeno_flux` & Stiefel-Simplex
# ---------------------------------------------------------------------------


def test_antenna_fprm_cauchy_halting_and_stiefel_simplex():
    ctrl = ZenoAmygdalaController()

    # Scale-normalized zeno_flux prevents 1.0000 saturation on 4096-D RMSNorm diffs (~25.0)
    normed_4096 = ctrl.normalize_zeno_flux(25.0, hidden_dim=4096)
    assert 0.20 < normed_4096 < 0.70

    sched = ctrl(
        zeno_flux=25.0,
        hidden_dim=4096,
        lca_variance=0.25,
        step0_demo_loss=3.2,
        step0_grad_norm=1.0,
        s1_demo_fit=0.72,
        test_entropy=0.45,
        canvas_cells=100,
        contraction_ratio=0.42,
    )
    assert isinstance(sched, DarkSnailSchedule)
    assert 0.0 < sched.normalized_zeno_flux < 0.90
    assert sched.cauchy_halt_eps > 0.0
    assert sched.max_fprm_iters >= 4
    assert sched.contraction_ratio == pytest.approx(0.42, abs=1e-6)

    # FPRM Cauchy halting: contracting sequence z_{k+1} = 0.25 * z_k converges & halts early
    z0 = torch.ones(32)
    z1 = 0.25 * z0
    z2 = 0.25 * z1
    h_cont = ctrl.check_fprm_cauchy_halt(z0, z1, z_prev2=None, step_idx=1, max_steps=16, eps_halt=1e-2)
    assert h_cont["should_halt"] is False

    h_contract = ctrl.check_fprm_cauchy_halt(z1, z2, z_prev2=z0, step_idx=2, max_steps=16, eps_halt=1e-2)
    assert h_contract["is_contracting"] is True
    assert h_contract["contraction_ratio"] == pytest.approx(0.25, abs=1e-4)

    z_conv = z2 + 1e-5 * torch.ones(32)
    h_done = ctrl.check_fprm_cauchy_halt(z2, z_conv, z_prev2=z1, step_idx=3, max_steps=16, eps_halt=1e-2)
    assert h_done["should_halt"] is True
    assert h_done["reason"] == "cauchy_fixed_point"

    # Elite-cost stall check (arXiv:2610.28011)
    stalled, q_imp = ctrl.check_elite_cost_stall(prev_cost=1.0, curr_cost=0.99999, eps_stall=1e-4)
    assert stalled is True and q_imp < 1e-4
    not_stalled, q_imp2 = ctrl.check_elite_cost_stall(prev_cost=1.0, curr_cost=0.90, eps_stall=1e-4)
    assert not_stalled is False and q_imp2 == pytest.approx(0.10, abs=1e-6)

    # Coupled Stiefel x Simplex adaptation helper
    torch.manual_seed(9)
    w0 = project_simplex_box(torch.tensor([0.5, 0.2, 0.1, 0.1, 0.1]), lower=1e-3, upper=1.0)
    assert float(w0.sum().item()) == pytest.approx(1.0, abs=1e-5)

    X0 = project_stiefel_orthogonal(torch.randn(64, 8))
    w1, X1, diag = stiefel_simplex_step(
        w0,
        grad_weights=torch.tensor([-0.5, 0.3, 0.2, 0.1, -0.1]),
        X_stiefel=X0,
        grad_X=torch.randn(64, 8),
        lr_simplex=0.1,
        lr_stiefel=0.05,
        min_weight=1e-3,
    )
    assert diag["simplex_sum_error"] < 1e-5
    assert diag["stiefel_orthogonality_error"] < 1e-5
    assert bool((w1 >= 1e-3 - 1e-6).all())
    assert float(torch.linalg.norm(X1.t() @ X1 - torch.eye(8), ord="fro").item()) < 1e-5


# ---------------------------------------------------------------------------
# 9. `scripts/evaluate_darksnail_arc3.py` CLI Arg Parsing
# ---------------------------------------------------------------------------


def _load_eval_script_module():
    script_path = Path(__file__).resolve().parents[1] / "scripts" / "evaluate_darksnail_arc3.py"
    spec = importlib.util.spec_from_file_location("eval_darksnail_arc3_cli", script_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_evaluate_darksnail_arc3_cli_args():
    mod = _load_eval_script_module()
    parser = mod.build_arg_parser()

    # 1. Default offline invocation
    args_off = parser.parse_args([])
    assert args_off.gemma4_model is None
    assert args_off.gemma4_dtype == "bfloat16"
    assert mod.resolve_system2_mode(args_off) == "symbolic_offline"

    # 2. Live multimodal Gemma 4 invocation
    args_mm = parser.parse_args(
        [
            "--condition",
            "darksnail_v2_arc3",
            "--gemma4-model",
            "google/gemma-4-31B-it",
            "--gemma4-dtype",
            "bfloat16",
            "--hook-layer",
            "29",
        ]
    )
    assert args_mm.gemma4_model == "google/gemma-4-31B-it"
    assert args_mm.gemma4_dtype == "bfloat16"
    assert args_mm.hook_layer == 29
    assert mod.resolve_system2_mode(args_mm) == "multimodal"

    # 3. Explicit text_only override & dtype resolver
    args_txt = parser.parse_args(
        [
            "--gemma4-model",
            "google/gemma-4-31B-it",
            "--system2-mode",
            "text_only",
            "--gemma4-dtype",
            "float16",
        ]
    )
    assert mod.resolve_system2_mode(args_txt) == "text_only"
    assert mod.resolve_torch_dtype("bfloat16") == torch.bfloat16
    assert mod.resolve_torch_dtype("float16") == torch.float16
    assert mod.resolve_torch_dtype("float32") == torch.float32
    assert mod.resolve_torch_dtype("auto") == "auto"


# ---------------------------------------------------------------------------
# 10. Regression Tests: Live `step_history` `ObservedTransition` & Strict `Gemma4Processor`
# ---------------------------------------------------------------------------


def test_agent_deliberate_with_step_history_invokes_live_system2_bridge():
    """
    Regression test for live Colab bug where `deliberate_with_gemma4_system2` passed invalid
    `ObservedTransition(prev_grid=..., next_grid=..., is_game_over=...)` kwargs whenever
    `world_model.step_history` was non-empty, causing silent `TypeError` swallowing.
    """
    from darksnail.arc3 import DarkSnailArc3Agent

    tok = MockFastTokenizer(support_offsets=True)
    proc = MockMultimodalProcessor(tok)
    mock_model = MockMultimodalGemma4(
        preferred_img_digit=1,
        preferred_blank_digit=0,
        generated_dsl="@fluent(color=2, op=conserved) @subgoal(x=14, y=12, color=2, weight=1.2)",
    )
    agent = DarkSnailArc3Agent(
        max_gemma4_calls_per_level=4,
    )
    agent.attach_gemma4_system2(
        lh_model=mock_model,
        tokenizer=tok,
        processor=proc,
        hook_layer=2,
        system2_mode="multimodal",
    )

    f0 = _make_synthetic_grid()
    f1 = f0.copy()
    f1[24:26, 30:32] = 0  # Color 3 changed, color 2 conserved
    f2 = f1.copy()
    f2[12:14, 14:16] = 2

    # Populate real `world_model.step_history` (normal transition + game_over transition)
    agent.world_model.register_state(f0, step_idx=0)
    agent.world_model.record_transition(f0, f1, action_key=(6, 30, 24), is_game_over=False)
    agent.world_model.record_transition(f1, f2, action_key=1, is_game_over=True)
    assert len(agent.world_model.step_history) == 2

    sh = agent.world_model.register_state(f1, step_idx=2)
    cands = [
        (0.6, 1, None),
        (0.5, (6, 14, 12), {"kind": "cc", "x": 14, "y": 12, "bbox": (4, 4), "area": 16, "color": 2}),
        (0.4, (6, 35, 28), {"kind": "cc", "x": 35, "y": 28, "bbox": (4, 4), "area": 16, "color": 3}),
    ]
    res = agent.deliberate_with_gemma4_system2(
        cur_hash=sh,
        frame_2d=f1,
        candidate_actions=cands,
    )

    assert agent._last_s2_error is None
    assert res["called"] is True
    assert res["pathway_b_priors"] == len(cands)
    assert mock_model.forward_calls >= 1
    assert (sh, (6, 14, 12)) in agent.world_model.gemma4_action_priors


def test_strict_gemma4_processor_chat_template_image_token_and_dtype_cast():
    """
    Regression test for HuggingFace `Gemma4Processor`:
      - Requires `apply_chat_template` image placeholder token when `images` is passed
        (raises `ValueError: Number of images does not match number of image tokens` otherwise).
      - Casts floating-point `pixel_values` to model dtype (`bfloat16`) while keeping `input_ids` int64.
      - Resolves scalar `pad_token_id` safely when `config.eos_token_id` is a list (`[1, 106]`).
    """
    IMAGE_TOK = "<|image|>"

    class StrictGemma4Processor:
        def __init__(self, tokenizer: MockFastTokenizer):
            self.tokenizer = tokenizer
            self.tokenizer.pad_token_id = None
            self.template_calls = 0
            self.call_count = 0

        def apply_chat_template(self, messages, add_generation_prompt=True, tokenize=False):
            self.template_calls += 1
            assert isinstance(messages, list) and len(messages) == 1
            content = messages[0]["content"]
            has_img = any(isinstance(part, dict) and part.get("type") == "image" for part in content)
            txt_parts = [part["text"] for part in content if isinstance(part, dict) and part.get("type") == "text"]
            assert has_img and txt_parts
            return f"{IMAGE_TOK}\n{txt_parts[0]}" + ("\nmodel:\n" if add_generation_prompt else "")

        def __call__(self, text=None, images=None, return_tensors="pt"):
            self.call_count += 1
            if images is not None and (not isinstance(text, str) or IMAGE_TOK not in text):
                raise ValueError("Number of images does not match number of image tokens")
            enc = self.tokenizer(text or "", return_tensors=return_tensors)
            ids = enc["input_ids"]
            # Simulate expanding `<|image|>` into 4 vision tokens prepended to text tokens
            vision_prefix = torch.full((1, 4), 2, dtype=torch.long)
            ids_exp = torch.cat([vision_prefix, ids], dim=1)
            out = {"input_ids": ids_exp, "attention_mask": torch.ones_like(ids_exp)}
            if images is not None:
                arr = np.asarray(images, dtype=np.float32) / 255.0
                # Deliberately return float32 pixel_values to verify automatic cast to bfloat16
                out["pixel_values"] = torch.from_numpy(arr).permute(2, 0, 1).unsqueeze(0).to(torch.float32)
            return out

    class StrictBf16Gemma4Model(nn.Module):
        def __init__(self, d_model: int = 32, vocab_size: int = 128):
            super().__init__()
            self.weight = nn.Parameter(torch.ones((1, d_model), dtype=torch.bfloat16))
            self.vocab_size = vocab_size
            self.config = type("Cfg", (), {"eos_token_id": [1, 106]})()
            self.forward_calls = 0
            self.generate_calls = 0
            self.seen_pixel_dtypes: list[torch.dtype] = []
            self.seen_pad_token_ids: list[Any] = []

        def forward(self, input_ids=None, attention_mask=None, pixel_values=None, output_hidden_states=False, **kwargs):
            self.forward_calls += 1
            assert input_ids is not None and input_ids.dtype == torch.long
            assert pixel_values is not None
            self.seen_pixel_dtypes.append(pixel_values.dtype)
            assert pixel_values.dtype == torch.bfloat16
            B, T = input_ids.shape
            is_non_blank = float(pixel_values.float().std().item()) > 1e-4
            logits = torch.zeros((B, T, self.vocab_size), dtype=torch.bfloat16)
            pref_tok = tok.encode("2", add_special_tokens=False)[-1] if is_non_blank else tok.encode("0", add_special_tokens=False)[-1]
            logits[0, -1, pref_tok] = 4.0
            hs = tuple(
                torch.randn((B, T, 32), dtype=torch.bfloat16) * (0.2 + 0.05 * l)
                for l in range(4)
            )
            return type("Out", (), {"logits": logits, "hidden_states": hs})()

        def generate(self, input_ids=None, pixel_values=None, pad_token_id=None, **kwargs):
            self.generate_calls += 1
            assert pixel_values is not None and pixel_values.dtype == torch.bfloat16
            self.seen_pad_token_ids.append(pad_token_id)
            assert isinstance(pad_token_id, int) and pad_token_id == 1
            return "@subgoal(x=14, y=12, color=2, weight=1.5)"

    tok = MockFastTokenizer(support_offsets=True)
    strict_proc = StrictGemma4Processor(tok)
    bf16_model = StrictBf16Gemma4Model()
    bridge = Arc3System2Bridge(
        lh_model=bf16_model,
        tokenizer=tok,
        processor=strict_proc,
        hook_layer=2,
        d_callosal=64,
        stiefel_rank=4,
        enable_vision_ablation=True,
        enable_dsl_generation=True,
        system2_mode="multimodal",
    )

    grid = _make_synthetic_grid()
    candidates = [
        (0.8, 1, None),
        (0.7, 2, None),
        (0.5, (6, 14, 12), {"kind": "cc"}),
    ]
    res = bridge.deliberate(
        grid_64x64=grid,
        candidate_actions=candidates,
        state_summary={"level": 0, "step": 5, "state_hash": "strict01"},
        z_H_super=torch.randn(1, 32, 64, dtype=torch.float32),
    )

    assert res.called is True
    assert strict_proc.template_calls == 2  # Blueprint + blank-image ablation pass
    assert bf16_model.forward_calls == 2
    assert bf16_model.generate_calls == 1
    assert bf16_model.seen_pixel_dtypes == [torch.bfloat16, torch.bfloat16]
    assert bf16_model.seen_pad_token_ids == [1]
    assert res.vision_margin > 0.05
    assert res.action_priors[(6, 14, 12)] > res.action_priors[1]
