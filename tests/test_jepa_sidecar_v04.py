"""
Comprehensive invariant & integration test suite for DarkSnail v0.4 JEPA execution swarm.

Covers:
1. SphericalForkJEPASidecar exact spherical norm conservation (<= 1e-6 radial drift across K=1..16 rollouts).
2. Fork-JEPA additive nuisance background cancellation & counterfactual action-comparison advantage over passive updates.
3. Slow SVReg 40-step dormant-slot variance preservation (> floor) under repeated avatar movement.
4. Causal-JEPA object-slot masking ranking the true switch slot #1 for predicting door state changes on a synthetic switch-door grid.
5. Drift-JEPA geodesic drift diagnostics & tangent recovery in SlowFastTriadCascade + WagnerAnswerabilityProbe calibration_mode="conformal_split".
6. Arc3System2Bridge single-prefill fix verification + VL-JEPA wake hook + evaluate_darksnail_arc3.py CLI flag parsing.
7. generate_fork_curriculum exact root-frame cloning, distinct initial actions, and zero-leakage guard.
8. notebooks/darksnail_v04_jepa_colab.ipynb valid JSON + run_headless_notebook.py --dry-run check.
"""

from __future__ import annotations

import ast
import json
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pytest
import torch
import torch.nn as nn

from darksnail.arc3 import DarkSnailArc3Agent
from darksnail.arc3_system2 import (
    Arc3System2Bridge,
    ObservedTransition,
    should_wake_system2,
)
from darksnail.jepa_sidecar import (
    ForkExperienceBuffer,
    ForkPair,
    ObjectSlotTokenizer,
    SphericalForkJEPASidecar,
    VLJEPACallosalGate,
    compute_fork_difference_loss,
    compute_slow_svreg_loss,
    train_offline_fork_pairs,
)
from darksnail.longbench import WagnerAnswerabilityProbe
from darksnail.readout import SlowFastTriadCascade
from darksnail.synthetic_pomdp_curriculum import (
    MECHANIC_FAMILIES,
    ForkCurriculumPair,
    generate_fork_curriculum,
)
from scripts.evaluate_darksnail_arc3 import build_arg_parser

REPO_ROOT = Path(__file__).resolve().parent.parent


# ============================================================================
# Shared Lightweight Helpers / Mocks
# ============================================================================


class _SimpleTok:
    pad_token_id = 0
    eos_token_id = 1

    def __init__(self) -> None:
        self._vocab: Dict[str, int] = {"<pad>": 0, "<eos>": 1, "<bos>": 2}
        self._inv: Dict[int, str] = {v: k for k, v in self._vocab.items()}

    def _intern(self, tok: str) -> int:
        if tok not in self._vocab:
            idx = len(self._vocab)
            self._vocab[tok] = idx
            self._inv[idx] = tok
        return self._vocab[tok]

    def encode(self, text: str, add_special_tokens: bool = False) -> List[int]:
        ids = [self._intern(t) for t in str(text).split()]
        return ([2] + ids) if add_special_tokens else ids

    def decode(self, ids: Any, skip_special_tokens: bool = True) -> str:
        if hasattr(ids, "tolist"):
            ids = ids.tolist()
        skip = {0, 1, 2} if skip_special_tokens else set()
        return " ".join(self._inv.get(int(i), "") for i in ids if int(i) not in skip)

    def __call__(
        self,
        text: str,
        return_tensors: Optional[str] = None,
        add_special_tokens: bool = True,
        **kwargs: Any,
    ) -> Dict[str, Any]:
        ids = self.encode(text, add_special_tokens=add_special_tokens)
        if return_tensors == "pt":
            return {"input_ids": torch.tensor([ids], dtype=torch.long)}
        return {"input_ids": ids}


class _SimpleProcessor:
    def __init__(self, tok: _SimpleTok) -> None:
        self.tokenizer = tok
        self.calls = 0

    def __call__(
        self,
        text: str,
        images: Any = None,
        return_tensors: str = "pt",
        **kwargs: Any,
    ) -> Dict[str, Any]:
        self.calls += 1
        out = self.tokenizer(text, return_tensors=return_tensors)
        if images is not None:
            out["pixel_values"] = torch.ones((1, 3, 8, 8), dtype=torch.float32)
        return out


class _CountingVLMStub(nn.Module):
    """Minimal mock VLM counting `__call__` vs `generate` invocations."""

    def __init__(self, tok: _SimpleTok, generated_text: str, d_model: int = 32, n_layers: int = 4) -> None:
        super().__init__()
        self._p = nn.Parameter(torch.zeros(1))
        self.tok = tok
        self.generated_text = generated_text
        self.d_model = d_model
        self.n_layers = n_layers
        self.forward_calls = 0
        self.generate_calls = 0

    def forward(
        self,
        input_ids: torch.Tensor,
        pixel_values: Optional[torch.Tensor] = None,
        output_hidden_states: bool = False,
        **kwargs: Any,
    ) -> SimpleNamespace:
        self.forward_calls += 1
        bsz, seq = input_ids.shape
        vocab_size = max(128, len(self.tok._vocab) + 16)
        logits = torch.zeros((bsz, seq, vocab_size), dtype=torch.float32)
        hs = None
        if output_hidden_states:
            base = torch.linspace(0.1, 1.0, self.d_model, dtype=torch.float32).view(1, 1, self.d_model)
            hs = tuple(base.expand(bsz, seq, self.d_model).clone() for _ in range(self.n_layers + 1))
        return SimpleNamespace(logits=logits, hidden_states=hs)

    def generate(self, input_ids: torch.Tensor, **kwargs: Any) -> torch.Tensor:
        self.generate_calls += 1
        gen_ids = self.tok.encode(self.generated_text, add_special_tokens=False)
        gen_t = torch.tensor([gen_ids], dtype=torch.long, device=input_ids.device)
        return torch.cat([input_ids, gen_t], dim=-1)


def _make_simple_move_frames() -> Tuple[np.ndarray, np.ndarray]:
    f0 = np.zeros((64, 64), dtype=np.int32)
    f0[20:24, 20:24] = 2
    f0[4:8, 4:8] = 5
    f1 = np.zeros((64, 64), dtype=np.int32)
    f1[20:24, 22:26] = 2
    f1[4:8, 4:8] = 5
    return f0, f1


# ============================================================================
# Section 6: Phase 0 — Single-Prefill Fix, VL-JEPA Wake Hook & CLI Flags
# ============================================================================


def test_phase0_single_prefill_fix_retrodiction_compiler():
    f0, f1 = _make_simple_move_frames()
    transitions = [ObservedTransition("s0", 4, "s1", prev_frame=f0, next_frame=f1)]
    tok = _SimpleTok()
    proc = _SimpleProcessor(tok)
    dsl_text = "@fluent(color=5, op=conserved)\n@operator_delta(action=4, dy=0, dx=2, color=2)\n\n"
    stub = _CountingVLMStub(tok, generated_text=dsl_text)

    bridge = Arc3System2Bridge(
        lh_model=stub,
        tokenizer=tok,
        processor=proc,
        hook_layer=2,
        d_callosal=32,
        stiefel_rank=4,
        enable_vision_ablation=True,
        enable_dsl_generation=True,
        system2_mode="multimodal",
        system2_policy="retrodiction_compiler",
    )

    res = bridge.deliberate(
        grid_64x64=f1,
        candidate_actions=[(0.8, 1, None), (0.7, 4, None)],
        state_summary={"state_hash": "s1"},
        recent_transitions=transitions,
    )
    assert stub.forward_calls == 0, f"Expected 0 redundant prefills, got {stub.forward_calls}"
    assert stub.generate_calls == 1
    assert res.diagnostics["skipped_unused_prefill"] is True
    assert res.callosal_embedding is None
    assert len(res.verified_rules) >= 1

    # Explicit opt-in return_callosal_embedding=True runs exactly 1 forward pass and returns embedding
    res_emb = bridge.deliberate(
        grid_64x64=f1,
        candidate_actions=[(0.8, 1, None), (0.7, 4, None)],
        state_summary={"state_hash": "s1"},
        recent_transitions=transitions,
        return_callosal_embedding=True,
    )
    assert stub.forward_calls == 1
    assert stub.generate_calls == 2
    assert res_emb.diagnostics["skipped_unused_prefill"] is False
    assert isinstance(res_emb.callosal_embedding, torch.Tensor)
    assert res_emb.callosal_embedding.shape == (stub.d_model,)

    # prior_injection mode preserves forward prefill behavior
    stub_prior = _CountingVLMStub(tok, generated_text=dsl_text)
    bridge_prior = Arc3System2Bridge(
        lh_model=stub_prior,
        tokenizer=tok,
        processor=proc,
        hook_layer=2,
        d_callosal=32,
        stiefel_rank=4,
        enable_vision_ablation=False,
        enable_dsl_generation=True,
        system2_mode="multimodal",
        system2_policy="prior_injection",
    )
    bridge_prior.deliberate(
        grid_64x64=f1,
        candidate_actions=[(0.8, 1, None), (0.7, 4, None)],
        state_summary={"state_hash": "s1"},
        recent_transitions=transitions,
    )
    assert stub_prior.forward_calls == 1
    assert stub_prior.generate_calls == 1


def test_phase0_vljepa_wake_hook_strict_and_additive():
    # Nominal OPINE, no JEPA -> False
    wake, reason = should_wake_system2(
        prediction_error=0.05,
        surprise_count=0,
        recent_state_hashes=["a", "b", "c"],
        clock_ratio=0.1,
        steps_since_progress=1,
    )
    assert wake is False and reason == "nominal"

    # Non-strict additive VL-JEPA callosal shift wake
    wake_s, reason_s = should_wake_system2(
        prediction_error=0.05,
        surprise_count=0,
        recent_state_hashes=["a", "b", "c"],
        clock_ratio=0.1,
        steps_since_progress=1,
        jepa_shift_score=0.40,
        jepa_shift_threshold=0.35,
        jepa_gate_strict=False,
    )
    assert wake_s is True and reason_s == "vljepa_callosal_shift"

    # Non-strict additive Drift-JEPA risk wake
    wake_d, reason_d = should_wake_system2(
        prediction_error=0.05,
        surprise_count=0,
        recent_state_hashes=["a", "b", "c"],
        clock_ratio=0.1,
        steps_since_progress=1,
        jepa_shift_score=0.10,
        drift_risk=0.50,
        drift_risk_threshold=0.45,
        jepa_gate_strict=False,
    )
    assert wake_d is True and reason_d == "drift_jepa_risk"

    # Non-strict preserves OPINE ontology spike even if JEPA scores are low
    wake_opine, reason_opine = should_wake_system2(
        prediction_error=0.95,
        surprise_count=3,
        recent_state_hashes=["a", "b", "c"],
        clock_ratio=0.1,
        steps_since_progress=1,
        jepa_shift_score=0.10,
        drift_risk=0.10,
        jepa_gate_strict=False,
    )
    assert wake_opine is True and "ontology" in reason_opine

    # Strict mode suppresses OPINE spike when JEPA shift & drift are below thresholds
    wake_strict_sup, reason_strict_sup = should_wake_system2(
        prediction_error=0.95,
        surprise_count=3,
        recent_state_hashes=["a", "b", "c"],
        clock_ratio=0.9,
        steps_since_progress=50,
        jepa_shift_score=0.10,
        drift_risk=0.10,
        jepa_gate_strict=True,
    )
    assert wake_strict_sup is False and reason_strict_sup == "nominal"

    # Bridge method mirrors strict selective-filter VL-JEPA and Drift-JEPA triggers:
    # 1) Without a base OPINE/stall trigger, strict mode suppresses even high shift/drift (0 spurious wakes)
    bridge = Arc3System2Bridge(system2_mode="symbolic_offline")
    w0, r0 = bridge.should_wake(
        prediction_error=0.0,
        surprise_count=0,
        recent_state_hashes=["s0"],
        clock_ratio=0.0,
        steps_since_progress=0,
        jepa_shift_score=0.55,
        drift_risk=0.60,
        jepa_gate_strict=True,
    )
    assert w0 is False and r0 == "nominal"

    # 2) With a base stall trigger + high shift or high drift, strict mode wakes cleanly
    w1, r1 = bridge.should_wake(
        prediction_error=0.0,
        surprise_count=0,
        recent_state_hashes=["s0"],
        clock_ratio=0.0,
        steps_since_progress=20,
        jepa_shift_score=0.55,
        jepa_gate_strict=True,
    )
    assert w1 is True and r1 == "vljepa_callosal_shift"

    w2, r2 = bridge.should_wake(
        prediction_error=0.0,
        surprise_count=0,
        recent_state_hashes=["s0"],
        clock_ratio=0.0,
        steps_since_progress=20,
        jepa_shift_score=0.10,
        drift_risk=0.60,
        jepa_gate_strict=True,
    )
    assert w2 is True and r2 == "drift_jepa_risk"


def test_phase0_evaluate_cli_flag_parsing():
    parser = build_arg_parser()
    defaults = parser.parse_args([])
    assert defaults.stiefel_lora is None
    assert defaults.gcs_model_uri is None
    assert defaults.enable_jepa_sidecar is False
    assert defaults.jepa_checkpoint is None
    assert defaults.enable_vljepa_gate is False

    parsed = parser.parse_args(
        [
            "--stiefel-lora",
            "checkpoints/weight_space_surgery/gemma4_arc3_dsl_stageB1_offline_stiefel_lora.safetensors",
            "--gcs-model-uri",
            "gs://darksnail-models/gemma-4-31B-it",
            "--enable-jepa-sidecar",
            "--jepa-checkpoint",
            "checkpoints/jepa_v04.safetensors",
            "--enable-vljepa-gate",
        ]
    )
    assert parsed.stiefel_lora.endswith("gemma4_arc3_dsl_stageB1_offline_stiefel_lora.safetensors")
    assert parsed.gcs_model_uri == "gs://darksnail-models/gemma-4-31B-it"
    assert parsed.enable_jepa_sidecar is True
    assert parsed.jepa_checkpoint == "checkpoints/jepa_v04.safetensors"
    assert parsed.enable_vljepa_gate is True


# ============================================================================
# Section 7: Phase 3 — Zero-Leakage Cloned-State Fork Curriculum
# ============================================================================


def test_fork_curriculum_exact_root_cloning_and_distinct_actions():
    pairs = generate_fork_curriculum(n_forks=25, horizon=4, seed=2026, split="train")
    assert len(pairs) == 25

    families_seen = {p.mechanic_family for p in pairs}
    assert families_seen == set(MECHANIC_FAMILIES)

    for p in pairs:
        assert isinstance(p, ForkCurriculumPair)
        assert p.horizon == 4
        assert p.root_frame.shape == (64, 64)
        assert int(p.root_frame.min()) >= 0 and int(p.root_frame.max()) <= 15
        assert len(p.actions_a) == 4 and len(p.actions_b) == 4
        assert len(p.frames_a) == 5 and len(p.frames_b) == 5
        assert np.array_equal(p.frames_a[0], p.root_frame)
        assert np.array_equal(p.frames_b[0], p.root_frame)
        assert np.array_equal(p.frames_a[0], p.frames_b[0])
        assert p.actions_a[0] != p.actions_b[0]
        assert p.split == "train"
        assert "synthetic" in p.source_tag.lower()

    # Deterministic repeatability across calls
    pairs_repeat = generate_fork_curriculum(n_forks=10, horizon=4, seed=2026, split="train")
    for p1, p2 in zip(pairs[:10], pairs_repeat):
        assert p1.fork_id == p2.fork_id
        assert p1.actions_a == p2.actions_a and p1.actions_b == p2.actions_b
        assert np.array_equal(p1.root_frame, p2.root_frame)


@pytest.mark.parametrize("bad_split", ["eval", "test", "arc3", "held_out", "ls20", "sb26"])
def test_fork_curriculum_zero_leakage_guard(bad_split: str):
    with pytest.raises(ValueError):
        generate_fork_curriculum(n_forks=5, horizon=3, seed=2026, split=bad_split)


# ============================================================================
# Section 5: Phase 2 — Drift-JEPA in SlowFastTriadCascade & Conformal Wagner
# ============================================================================


def test_drift_jepa_slowfast_triad_cascade_geodesic_and_homotopy():
    torch.manual_seed(42)
    d_reasoner = 32
    d_shell = 8
    cascade = SlowFastTriadCascade(
        d_reasoner=d_reasoner,
        d_shell=d_shell,
        preserve_exact_sphere_norm=True,
    )
    cascade.eval()

    # 1. Direct helper unit checks: orthogonality, Step-0 homotopy, radial conservation, error reduction
    v_pred = torch.randn(4, 5, d_shell)
    v_pred = v_pred / v_pred.norm(dim=-1, keepdim=True) * 2.5
    v_ref = torch.randn(4, 5, d_shell)
    v_ref = v_ref / v_ref.norm(dim=-1, keepdim=True) * 2.5

    angle_pre, d_tan = SlowFastTriadCascade.compute_geodesic_drift(v_pred, v_ref)
    ortho_err = float((v_pred * d_tan).sum(dim=-1).abs().max().item())
    assert ortho_err <= 1e-5, f"Tangent excess not orthogonal to v_pred: {ortho_err}"
    assert float(angle_pre.min().item()) >= 0.0

    # Step-0 homotopy: gain == 0.0 returns exact v_pred
    v_gain0 = SlowFastTriadCascade.apply_geodesic_drift_recovery(v_pred, d_tan, gain=0.0)
    assert torch.equal(v_gain0, v_pred)

    # Nonzero gain reduces geodesic drift while conserving exact spherical norm (<= 1e-6)
    v_rec = SlowFastTriadCascade.apply_geodesic_drift_recovery(v_pred, d_tan, gain=0.5)
    radial_drift = float((v_rec.norm(dim=-1) - v_pred.norm(dim=-1)).abs().max().item())
    assert radial_drift <= 1e-6, f"Radial drift {radial_drift} exceeded 1e-6"
    angle_post, _ = SlowFastTriadCascade.compute_geodesic_drift(v_rec, v_ref)
    assert float(angle_post.mean().item()) < float(angle_pre.mean().item())

    # 2. End-to-end SlowFastTriadCascade forward pass: Step-0 homotopy + AR drift reduction
    B, T = 2, 6
    z_H = torch.randn(B, T, d_reasoner)
    z_L = torch.randn(B, T, d_reasoner)
    delta_z = 0.25 * torch.randn(B, 8192)

    with torch.no_grad():
        out_default, diag_default = cascade(z_H, z_L, delta_z, return_diagnostics=True, unroll_steps=4)
        out_g0, diag_g0 = cascade(
            z_H,
            z_L,
            delta_z,
            return_diagnostics=True,
            unroll_steps=4,
            drift_recovery_gain=0.0,
        )
    assert torch.equal(out_default, out_g0), "drift_recovery_gain=0.0 violated exact Step-0 homotopy"
    for k in ("geodesic_drift_rad", "drift_tangent_ortho_err", "drift_risk_score"):
        assert k in diag_g0
        assert np.isfinite(float(diag_g0[k]))

    # Multi-step AR drift against a perturbed reference target shell
    v_ref_shell = diag_default["v_shell_0"] + 0.35 * torch.randn_like(diag_default["v_shell_0"])
    v_ref_shell = (
        v_ref_shell
        / v_ref_shell.norm(dim=-1, keepdim=True).clamp(min=1e-6)
        * diag_default["v_shell_0"].norm(dim=-1, keepdim=True)
    )
    with torch.no_grad():
        _, diag_ar_raw = cascade(
            z_H,
            z_L,
            delta_z,
            return_diagnostics=True,
            unroll_steps=4,
            drift_recovery_gain=0.0,
            ref_v_shell=v_ref_shell,
        )
        _, diag_ar_rec = cascade(
            z_H,
            z_L,
            delta_z,
            return_diagnostics=True,
            unroll_steps=4,
            drift_recovery_gain=0.5,
            ref_v_shell=v_ref_shell,
        )

    assert float(diag_ar_rec["drift_tangent_ortho_err"]) <= 1e-5
    assert float(diag_ar_rec["max_norm_drift"]) <= 1e-6
    assert float(diag_ar_rec["geodesic_drift_rad"]) < float(diag_ar_raw["geodesic_drift_rad"])
    assert 0.0 <= float(diag_ar_rec["drift_risk_score"]) <= 1.0


def test_wagner_answerability_probe_conformal_split():
    torch.manual_seed(123)
    D = 64
    n_pos, n_neg = 200, 60
    signal = torch.zeros(D)
    signal[0] = 3.0
    signal[1] = 1.5

    X_pos = signal.unsqueeze(0) + 0.55 * torch.randn(n_pos, D)
    X_neg = -signal.unsqueeze(0) + 0.55 * torch.randn(n_neg, D)
    X_train = torch.cat([X_pos, X_neg], dim=0)
    y_train = torch.cat([torch.ones(n_pos), torch.zeros(n_neg)], dim=0)

    probe = WagnerAnswerabilityProbe(
        hidden_dim=D,
        max_false_abstention_rate=0.05,
        calibration_mode="conformal_split",
        drift_risk_weight=0.30,
    )
    metrics = probe.fit(X_train, y_train, steps=120)
    assert probe.is_fitted
    assert probe.train_centroid is not None
    assert probe.conformal_quantile is not None
    assert 0.0 < probe.conformal_quantile < 1.0
    assert "conformal_quantile" in metrics
    assert "cal_false_abstention_rate" in metrics
    assert metrics["cal_false_abstention_rate"] <= 0.10

    # Held-out in-distribution answerable vs unanswerable vs template-shifted OOD queries
    X_test_pos = signal.unsqueeze(0) + 0.55 * torch.randn(150, D)
    X_test_neg = -signal.unsqueeze(0) + 0.55 * torch.randn(50, D)
    # Orthogonal template shift
    shift_vec = torch.zeros(D)
    shift_vec[2] = 6.0
    X_ood = shift_vec.unsqueeze(0) + 0.3 * torch.randn(30, D)

    drift_in = probe.compute_angular_drift(X_test_pos)
    drift_ood = probe.compute_angular_drift(X_ood)
    assert float(drift_ood.mean().item()) > float(drift_in.mean().item()) + 0.3

    abstain_pos = probe.should_abstain(X_test_pos, two_axis_gate=False)
    abstain_neg = probe.should_abstain(X_test_neg, two_axis_gate=False)
    fa_rate = float(abstain_pos.float().mean().item())
    neg_recall = float(abstain_neg.float().mean().item())
    assert fa_rate <= 0.10, f"False abstention rate too high: {fa_rate}"
    assert neg_recall >= 0.85, f"Unanswerable recall too low: {neg_recall}"

    # State dict roundtrip preserves conformal_split attributes
    sd = probe.to_state_dict()
    restored = WagnerAnswerabilityProbe.from_state_dict(sd)
    assert restored.calibration_mode == "conformal_split"
    assert restored.conformal_quantile == pytest.approx(probe.conformal_quantile, rel=1e-6)
    assert torch.allclose(restored.train_centroid, probe.train_centroid, atol=1e-6)
    assert torch.equal(
        restored.should_abstain(X_test_pos, two_axis_gate=False),
        abstain_pos,
    )


# ============================================================================
# Sections 1-4: Phase 1 — Spherical Fork-JEPA, Slow SVReg, Causal-JEPA & Gate
# ============================================================================


def _make_multi_object_grid(avatar_y: int = 28, avatar_x: int = 28, door_color: int = 5) -> np.ndarray:
    grid = np.zeros((64, 64), dtype=np.int32)
    # Fast avatar (color 2)
    grid[avatar_y : avatar_y + 4, avatar_x : avatar_x + 4] = 2
    # True switch (color 4)
    grid[10:14, 10:14] = 4
    # Door (color 5 or 9)
    grid[46:54, 48:52] = door_color
    # Distractor 1 (color 7)
    grid[10:14, 48:53] = 7
    # Distractor 2 (color 8)
    grid[48:53, 10:16] = 8
    return grid


def test_spherical_fork_jepa_norm_conservation_k1_to_k16():
    sidecar = SphericalForkJEPASidecar(backbone_mode="online", seed=2026)
    sidecar.eval()
    assert sidecar.count_trainable_params() <= 64_000, (
        f"Online sidecar exceeded 64K param budget: {sidecar.count_trainable_params()}"
    )

    frame = _make_multi_object_grid()
    tok = sidecar.tokenizer.tokenize(frame, update_tracker=True, ego_colors={2})
    assert tok.z.shape == (16, 16)
    tok_radial_drift = float(np.max(np.abs(np.linalg.norm(tok.z, axis=-1) - 1.0)))
    assert tok_radial_drift <= 1e-6

    z0 = torch.from_numpy(tok.z)
    sm = torch.from_numpy(tok.slow_mask)
    am = torch.from_numpy(tok.mask)

    action_cycle = [1, 2, 3, 4, (6, 12, 12), 5, 3, 1, 4, 2, (6, 50, 50), 1, 2, 3, 4, 5]
    with torch.no_grad():
        for apply_drift in (False, True):
            for K in range(1, 17):
                traj = sidecar.rollout(
                    z0,
                    action_cycle[:K],
                    slow_mask=sm,
                    active_mask=am,
                    apply_drift_recovery=apply_drift,
                )
                assert traj.shape == (K + 1, 16, 16)
                norms = torch.linalg.vector_norm(traj, dim=-1)
                radial_drift = float(torch.abs(norms - 1.0).max().item())
                assert radial_drift <= 1e-6, (
                    f"Radial drift {radial_drift:.3e} > 1e-6 at K={K} (drift_rec={apply_drift})"
                )

    # Verify NumPy CPU fast-path matches PyTorch path and preserves exact unit norm
    with torch.no_grad():
        z_pt = sidecar.predict_next_slots(
            z0, torch.tensor(4, dtype=torch.long), slow_mask=sm, active_mask=am
        ).numpy()
    z_np = sidecar._predict_next_slots_np(tok.z, 4, 0.0, 0.0, False, tok.slow_mask, tok.mask)
    assert float(np.max(np.abs(np.linalg.norm(z_np, axis=-1) - 1.0))) <= 1e-6
    assert float(np.max(np.abs(z_pt - z_np))) <= 1e-5


def test_fork_jepa_nuisance_cancellation_and_counterfactual_advantage():
    torch.manual_seed(77)

    # Part A: Exact additive nuisance background cancellation in Fork-JEPA loss
    B, K, D = 8, 16, 16
    z_hat_a1 = torch.nn.functional.normalize(torch.randn(B, K, D), dim=-1)
    z_hat_a2 = torch.nn.functional.normalize(torch.randn(B, K, D), dim=-1)
    z_true_a1 = torch.nn.functional.normalize(torch.randn(B, K, D), dim=-1)
    z_true_a2 = torch.nn.functional.normalize(torch.randn(B, K, D), dim=-1)
    mask = torch.ones(B, K, dtype=torch.bool)
    nuisance_b = 12.5 * torch.randn(B, K, D)  # large shared state-dependent additive confound

    loss_clean = compute_fork_difference_loss(z_hat_a1, z_hat_a2, z_true_a1, z_true_a2, mask=mask)
    loss_confounded = compute_fork_difference_loss(
        z_hat_a1, z_hat_a2, z_true_a1 + nuisance_b, z_true_a2 + nuisance_b, mask=mask
    )
    assert float(torch.abs(loss_clean - loss_confounded).item()) <= 1e-5

    # Part B: Counterfactual Fork-JEPA advantage over passive single-transition updates
    # under strong state-dependent exogenous confound b(s)
    rng = np.random.RandomState(2026)
    n_roots = 24
    # Build clean action-specific rotations on S^15 + strong random state-dependent confound
    def _rand_skew(r: np.random.RandomState) -> np.ndarray:
        m = r.randn(D, D).astype(np.float32) * 0.25
        return 0.5 * (m - m.T)

    A1 = _rand_skew(rng)
    A2 = _rand_skew(rng)
    I = np.eye(D, dtype=np.float32)
    R1 = np.linalg.solve(I - 0.5 * A1, I + 0.5 * A1)
    R2 = np.linalg.solve(I - 0.5 * A2, I + 0.5 * A2)

    z_roots = rng.randn(n_roots, K, D).astype(np.float32)
    z_roots /= np.linalg.norm(z_roots, axis=-1, keepdims=True)
    m_all = np.zeros((n_roots, K), dtype=np.bool_)
    m_all[:, :4] = True
    sm_all = np.zeros((n_roots, K), dtype=np.bool_)  # fast slots

    # Clean post-action targets vs confounded targets (shared exogenous shift b(s) per root)
    z_clean_1 = np.einsum("ij,bkj->bki", R1, z_roots)
    z_clean_2 = np.einsum("ij,bkj->bki", R2, z_roots)
    z_clean_1 /= np.linalg.norm(z_clean_1, axis=-1, keepdims=True)
    z_clean_2 /= np.linalg.norm(z_clean_2, axis=-1, keepdims=True)

    # Large shared exogenous additive confound b(s) added equally to BOTH branches from root s
    confound = rng.randn(n_roots, K, D).astype(np.float32) * 1.2
    z_obs_1 = z_clean_1 + confound
    z_obs_2 = z_clean_2 + confound

    sidecar_fork = SphericalForkJEPASidecar(backbone_mode="online", seed=99, lr=5e-3)
    sidecar_passive = SphericalForkJEPASidecar(backbone_mode="online", seed=99, lr=5e-3)
    opt_fork = torch.optim.Adam(sidecar_fork.parameters(), lr=5e-3)
    opt_passive = torch.optim.Adam(sidecar_passive.parameters(), lr=5e-3)

    tr_n = 16
    z_tr = torch.from_numpy(z_roots[:tr_n])
    m_tr = torch.from_numpy(m_all[:tr_n])
    sm_tr = torch.from_numpy(sm_all[:tr_n])
    y1_tr = torch.from_numpy(z_obs_1[:tr_n])
    y2_tr = torch.from_numpy(z_obs_2[:tr_n])
    a1_tr = torch.full((tr_n,), 1, dtype=torch.long)
    a2_tr = torch.full((tr_n,), 2, dtype=torch.long)

    # Train both for 40 steps on the exact same confounded targets
    for _ in range(40):
        # Fork-JEPA: counterfactual difference loss cancels confound b(s) identically
        opt_fork.zero_grad()
        p1_f = sidecar_fork.predict_next_slots(z_tr, a1_tr, slow_mask=sm_tr, active_mask=m_tr)
        p2_f = sidecar_fork.predict_next_slots(z_tr, a2_tr, slow_mask=sm_tr, active_mask=m_tr)
        loss_f = compute_fork_difference_loss(p1_f, p2_f, y1_tr, y2_tr, mask=m_tr)
        loss_f.backward()
        opt_fork.step()

        # Passive baseline: regresses directly against confounded next states without fork subtraction
        opt_passive.zero_grad()
        p1_p = sidecar_passive.predict_next_slots(z_tr, a1_tr, slow_mask=sm_tr, active_mask=m_tr)
        p2_p = sidecar_passive.predict_next_slots(z_tr, a2_tr, slow_mask=sm_tr, active_mask=m_tr)
        mf = m_tr.float()
        loss_p = (
            ((p1_p - y1_tr).pow(2).sum(dim=-1) * mf).sum()
            + ((p2_p - y2_tr).pow(2).sum(dim=-1) * mf).sum()
        ) / (2.0 * mf.sum().clamp(min=1.0))
        loss_p.backward()
        opt_passive.step()

    # Evaluate counterfactual action-difference accuracy on held-out roots
    z_te = torch.from_numpy(z_roots[tr_n:])
    m_te = torch.from_numpy(m_all[tr_n:])
    sm_te = torch.from_numpy(sm_all[tr_n:])
    c1_te = torch.from_numpy(z_clean_1[tr_n:])
    c2_te = torch.from_numpy(z_clean_2[tr_n:])
    a1_te = torch.full((n_roots - tr_n,), 1, dtype=torch.long)
    a2_te = torch.full((n_roots - tr_n,), 2, dtype=torch.long)

    with torch.no_grad():
        err_fork = float(
            compute_fork_difference_loss(
                sidecar_fork.predict_next_slots(z_te, a1_te, slow_mask=sm_te, active_mask=m_te),
                sidecar_fork.predict_next_slots(z_te, a2_te, slow_mask=sm_te, active_mask=m_te),
                c1_te,
                c2_te,
                mask=m_te,
            ).item()
        )
        err_passive = float(
            compute_fork_difference_loss(
                sidecar_passive.predict_next_slots(z_te, a1_te, slow_mask=sm_te, active_mask=m_te),
                sidecar_passive.predict_next_slots(z_te, a2_te, slow_mask=sm_te, active_mask=m_te),
                c1_te,
                c2_te,
                mask=m_te,
            ).item()
        )

    assert err_fork < err_passive, (
        f"Expected Fork-JEPA counterfactual error ({err_fork:.4f}) < passive ({err_passive:.4f})"
    )


def test_slow_svreg_40_step_dormant_slot_variance_preservation():
    variance_floor = 0.15
    sidecar = SphericalForkJEPASidecar(
        backbone_mode="online",
        slow_gate_init=0.1,
        variance_floor=variance_floor,
        online_update_every=4,
        seed=2026,
    )

    # Repeated avatar motion for 40 steps while 4 dormant objects remain stationary
    ay, ax = 28, 28
    prev_frame = _make_multi_object_grid(avatar_y=ay, avatar_x=ax, door_color=5)
    moves = [(4, 0, 2), (2, 2, 0), (3, 0, -2), (1, -2, 0)]

    for step in range(40):
        act, dy, dx = moves[step % 4]
        ay = max(18, min(38, ay + dy))
        ax = max(18, min(38, ax + dx))
        next_frame = _make_multi_object_grid(avatar_y=ay, avatar_x=ax, door_color=5)
        sidecar.observe_transition(
            prev_frame,
            next_frame,
            act,
            ego_colors={2},
            force_update=(step % 4 == 3),
        )
        prev_frame = next_frame

    assert sidecar.num_steps_observed == 40
    assert sidecar.num_online_updates >= 10

    # Inspect predicted dormant slow slots after 40 steps of avatar movement
    tok = sidecar.tokenizer.tokenize(prev_frame, update_tracker=False, ego_colors={2})
    slow_active = tok.slow_mask & tok.mask
    assert int(np.sum(slow_active)) >= 4, "Expected >= 4 dormant slow slots"

    z_t = torch.from_numpy(tok.z)
    sm_t = torch.from_numpy(tok.slow_mask)
    am_t = torch.from_numpy(tok.mask)
    with torch.no_grad():
        preds = [
            sidecar.predict_next_slots(
                z_t, torch.tensor(a, dtype=torch.long), slow_mask=sm_t, active_mask=am_t
            )
            for a in (1, 2, 3, 4)
        ]
    z_pred_stack = torch.stack(preds, dim=0)  # (4, K, D)
    z_prev_stack = z_t.unsqueeze(0).expand_as(z_pred_stack)
    sm_stack = sm_t.unsqueeze(0).expand(4, -1)
    am_stack = am_t.unsqueeze(0).expand(4, -1)

    _, sv_stats = compute_slow_svreg_loss(
        z_pred_stack,
        z_prev_stack,
        sm_stack,
        active_mask=am_stack,
        variance_floor=variance_floor,
        proj_directions=sidecar.svreg_proj_bank,
    )
    assert sv_stats["sliced_std_mean"] > variance_floor, (
        f"Dormant-slot sliced std collapsed below floor: {sv_stats}"
    )
    # Also confirm pairwise angular separation across the 4 dormant slots remains healthy
    z_dormant = preds[0][slow_active]  # (N_slow, D)
    dots = torch.matmul(z_dormant, z_dormant.t()).clamp(-1.0, 1.0)
    off_diag = dots[~torch.eye(dots.shape[0], dtype=torch.bool)]
    assert float(off_diag.max().item()) < 0.98, "Dormant slots collapsed onto the same direction"


def test_causal_jepa_switch_door_ranks_switch_slot_number_one():
    sidecar = SphericalForkJEPASidecar(
        backbone_mode="online",
        online_update_every=4,
        seed=2026,
    )

    door_open = False
    ay, ax = 28, 28
    prev_frame = _make_multi_object_grid(avatar_y=ay, avatar_x=ax, door_color=5)
    # Prime tokenizer once so slot IDs stabilize
    init_tok = sidecar.tokenizer.tokenize(prev_frame, update_tracker=True, ego_colors={2})
    slot_by_color = {s.color: s.slot_id for s in init_tok.slots}
    assert {2, 4, 5, 7, 8}.issubset(slot_by_color.keys())
    switch_sid = slot_by_color[4]
    door_sid = slot_by_color[5]
    distractor1_sid = slot_by_color[7]
    distractor2_sid = slot_by_color[8]

    # Run 24 transitions: avatar moves around, clicks distractors (no door change),
    # and clicks true switch (door toggles 5 <-> 9 every time).
    for step in range(24):
        if step % 4 == 0:
            # Click true switch at (x=12, y=12) -> toggles door!
            act: Any = (6, 12, 12)
            door_open = not door_open
        elif step % 4 == 1:
            # Click distractor 1 at (x=50, y=12) -> door does NOT change
            act = (6, 50, 12)
        elif step % 4 == 2:
            # Click distractor 2 at (x=12, y=50) -> door does NOT change
            act = (6, 12, 50)
        else:
            # Avatar moves locally -> door does NOT change
            act = 4 if (step // 4) % 2 == 0 else 3
            ax = 30 if act == 4 else 28

        next_frame = _make_multi_object_grid(
            avatar_y=ay, avatar_x=ax, door_color=(9 if door_open else 5)
        )
        sidecar.observe_transition(
            prev_frame,
            next_frame,
            act,
            ego_colors={2},
        )
        prev_frame = next_frame

    M = sidecar.causal_influence_matrix
    assert M.shape == (16, 16)
    col_door = M[:, door_sid]
    ranked_top = int(np.argmax(col_door))
    assert ranked_top == switch_sid, (
        f"Expected true switch slot {switch_sid} ranked #1 for door slot {door_sid}, "
        f"got slot {ranked_top} (scores={col_door.round(3).tolist()})"
    )
    assert col_door[switch_sid] > col_door[distractor1_sid] + 0.1
    assert col_door[switch_sid] > col_door[distractor2_sid] + 0.1

    # Planner Method 3: spatial click influence map peaks on the true switch bbox
    click_map = sidecar.compute_slot_click_influence(prev_frame)
    assert click_map.shape == (64, 64)
    switch_score = float(click_map[10:14, 10:14].mean())
    d1_score = float(click_map[10:14, 48:53].mean())
    d2_score = float(click_map[48:53, 10:16].mean())
    assert switch_score > max(d1_score, d2_score) + 0.1


def test_jepa_planner_methods_checkpoint_and_agent_wiring(tmp_path: Path):
    sidecar = SphericalForkJEPASidecar(backbone_mode="online", enable_vljepa_gate=True, seed=2026)
    assert sidecar.vljepa_gate is not None
    assert sidecar.vljepa_gate.count_trainable_params() < 1_000_000

    # Planner Method 2: attribute_upstream_trap_forks never bans init_hash exits
    traj = [(f"s{i}", (i % 4) + 1) for i in range(10)]
    out_edges = {
        "s0": {1: "s1", 2: "s_alt"},
        "s5": {2: "s6", 3: "s_safe"},
    }
    penalties = sidecar.attribute_upstream_trap_forks(
        traj, init_hash="s0", out_edges=out_edges, max_penalty=0.30
    )
    assert len(penalties) >= 1
    assert all(sh != "s0" for sh, _, _ in penalties), "init_hash exit must NEVER be penalized"
    assert all(0.0 < pen <= 0.30 for _, _, pen in penalties)

    # Offline training smoke test on ForkCurriculumPair + checkpoint roundtrip
    pairs = generate_fork_curriculum(n_forks=10, horizon=3, seed=2026, split="train")
    ckpt_path = tmp_path / "sidecar_v04.safetensors"
    gate_path = tmp_path / "vljepa_gate.safetensors"
    gate = VLJEPACallosalGate()
    res = train_offline_fork_pairs(
        pairs,
        sidecar=sidecar,
        backbone_mode="online",
        epochs=2,
        batch_size=5,
        device="cpu",
        save_path=ckpt_path,
        callosal_gate=gate,
        gate_save_path=gate_path,
    )
    assert res["max_radial_drift"] <= 1e-6
    assert "best_epoch" in res and "best_loss" in res
    assert res["best_loss"] <= min(h["loss"] for h in res["epoch_history"]) + 1e-9
    assert len(res["epoch_history"]) == 2
    assert res["epoch_history"][1]["lr"] < res["epoch_history"][0]["lr"]
    assert ckpt_path.exists() and gate_path.exists()

    reloaded = SphericalForkJEPASidecar.load_checkpoint(ckpt_path, enable_vljepa_gate=True)
    assert reloaded.loaded_from_checkpoint is True
    assert reloaded.vljepa_gate is not None
    reloaded_gate = VLJEPACallosalGate.load_checkpoint(gate_path)
    assert reloaded_gate.tau_wake.item() == pytest.approx(gate.tau_wake.item(), rel=1e-5)

    # DarkSnailArc3Agent opt-in integration wiring + zero global torch RNG leak
    torch.manual_seed(777)
    base_agent = DarkSnailArc3Agent(max_actions=20, seed=0, enable_jepa_sidecar=False)
    torch.manual_seed(777)
    agent = DarkSnailArc3Agent(
        max_actions=20,
        seed=0,
        enable_jepa_sidecar=True,
        jepa_checkpoint=str(ckpt_path),
        enable_vljepa_gate=True,
    )
    for mod_name in ("cascade", "action_triad"):
        m_base = getattr(base_agent.world_model, mod_name)
        m_jepa = getattr(agent.world_model, mod_name)
        for (n1, p1), (n2, p2) in zip(m_base.named_parameters(), m_jepa.named_parameters()):
            assert n1 == n2 and torch.equal(p1, p2), f"Global torch RNG leak in {mod_name}.{n1}"
    diag = agent.get_jepa_diagnostics()
    assert isinstance(diag, dict)
    assert diag.get("loaded_from_checkpoint") is True
    assert diag.get("vljepa_gate_enabled") is True

    # Wide checkpoint reload freezes wide_blocks & excludes vljepa_gate from online Adam updates
    wide_sc = SphericalForkJEPASidecar(backbone_mode="wide", enable_vljepa_gate=True, seed=2026)
    wide_sc.vljepa_gate.tau_wake.fill_(0.42)
    wide_ckpt = tmp_path / "sidecar_v04_wide.safetensors"
    wide_sc.save_checkpoint(wide_ckpt)
    wide_loaded = SphericalForkJEPASidecar.load_checkpoint(wide_ckpt, enable_vljepa_gate=True)
    assert wide_loaded.backbone_mode == "wide"
    assert wide_loaded.wide_blocks is not None
    assert all(not p.requires_grad for p in wide_loaded.wide_blocks.parameters())
    assert wide_loaded.vljepa_gate is not None
    wb_before = [p.detach().clone() for p in wide_loaded.wide_blocks.parameters()]
    gate_before = [p.detach().clone() for p in wide_loaded.vljepa_gate.parameters()]
    f0 = _make_multi_object_grid(avatar_y=28, avatar_x=28)
    f1 = _make_multi_object_grid(avatar_y=28, avatar_x=30)
    wide_loaded.observe_transition(f0, f1, 4, force_update=True)
    for p_b, p_a in zip(wb_before, wide_loaded.wide_blocks.parameters()):
        assert torch.equal(p_b, p_a), "wide_blocks should stay frozen during online updates"
    for p_b, p_a in zip(gate_before, wide_loaded.vljepa_gate.parameters()):
        assert torch.equal(p_b, p_a), "vljepa_gate should stay frozen during online updates"
    assert wide_loaded.vljepa_gate.tau_wake.item() == pytest.approx(0.42, rel=1e-5)


# ============================================================================
# Section 8: Phase 3 — v0.4 JEPA Colab Notebook Validation & Dry-Run Check
# ============================================================================


def test_v04_jepa_colab_notebook_valid_json_ast_and_dry_run():
    nb_path = REPO_ROOT / "notebooks" / "darksnail_v04_jepa_colab.ipynb"
    assert nb_path.is_file(), f"Missing notebook: {nb_path}"

    nb = json.loads(nb_path.read_text(encoding="utf-8"))
    assert isinstance(nb, dict)
    assert nb.get("nbformat") == 4
    cells = nb.get("cells")
    assert isinstance(cells, list) and len(cells) >= 8

    has_parameters_tag = False
    code_cells = 0
    full_source_parts: List[str] = []
    for idx, cell in enumerate(cells):
        ctype = cell.get("cell_type")
        assert ctype in {"code", "markdown", "raw"}
        meta = cell.get("metadata", {})
        if "parameters" in (meta.get("tags") or []):
            has_parameters_tag = True
        raw_src = cell.get("source", [])
        src = "".join(raw_src) if isinstance(raw_src, list) else str(raw_src)
        full_source_parts.append(src)
        if ctype == "code":
            code_cells += 1
            cleaned = "\n".join(
                ("# " + ln) if ln.lstrip().startswith(("%", "!")) else ln
                for ln in src.splitlines()
            )
            ast.parse(cleaned, filename=f"darksnail_v04_jepa_colab.ipynb#cell_{idx}")

    assert code_cells >= 5
    assert has_parameters_tag, "Expected papermill 'parameters' tag on parameter cell"

    full_text = "\n".join(full_source_parts)
    for required_token in (
        "SMOKE_TEST",
        "ARC3_SEED",
        "drift_risk_threshold",
        "SphericalForkJEPASidecar",
        "VLJEPACallosalGate",
        "train_offline_fork_pairs",
        "generate_fork_curriculum",
        "load_hf_model_fast_from_gcs",
        "gemma4_arc3_dsl_stageB1_offline_stiefel_lora.safetensors",
    ):
        assert required_token in full_text, f"Notebook missing expected reference: {required_token}"

    # Verify headless Cloud Run notebook runner accepts it cleanly in --dry-run mode
    runner = REPO_ROOT / "scripts" / "gcp_gpu_runner" / "run_headless_notebook.py"
    assert runner.is_file(), f"Missing runner script: {runner}"
    proc = subprocess.run(
        [sys.executable, str(runner), "--notebook", str(nb_path), "--dry-run"],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    assert proc.returncode == 0, f"run_headless_notebook --dry-run failed:\n{proc.stdout}\n{proc.stderr}"



