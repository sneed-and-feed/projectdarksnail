"""
Iteration-4 Unit & Integration Tests for Zero-Regression `retrodiction_compiler` System-2 Policy.

Verifies:
  1. Backward compatibility with `prior_injection` policy & `evaluate_darksnail_arc3.py` `--system2-policy` CLI.
  2. Zero False-Perturbation Guarantee: noisy/hallucinated VLM logits, false DSL rules, and vacuous
     tautologies produce exact `action_priors == {}` and zero state/subgoal/precision perturbation.
  3. Expanded Fixed-DSL (`@fluent`, `@latch_guard`, `@hazard_zone`, `@operator_delta`, `@subgoal_match`)
     strict 100.0% non-vacuous retrodiction (`support_count >= 1`) and targeted action guidance.
  4. Empirical `game_over` (state-matched & 5x5 patch-matched) and 2-cycle oscillation vetoes.
  5. Single-forward-pass (`out_blank` skipped, `forward_calls == 1`) + `max_new_tokens == 48` +
     early post-DSL stopping criteria (`~2x` VLM call latency reduction).

100% synthetic domain-general CPU tests with zero external environment files or game-specific constants.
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

from darksnail.arc3_system2 import (
    VALID_SYSTEM2_POLICIES,
    Arc3System2Bridge,
    ObservedTransition,
    System2DeliberationResult,
    _build_dsl_stopping_criteria,
    _has_closed_dsl_block_for_early_stop,
    _truncate_after_dsl_block,
    compile_retrodiction_guidance,
    parse_dsl_hypotheses,
    verify_hypothesis_retrodiction,
    verify_rules_batch,
)


# ---------------------------------------------------------------------------
# Lightweight Synthetic Multimodal Stubs
# ---------------------------------------------------------------------------


class _SyntheticTokenizer:
    _TOK_RE = re.compile(r"\[[A-Za-z0-9_]+\]|[A-Za-z0-9_]+|[^\sA-Za-z0-9_]|\n")

    def __init__(self) -> None:
        self._vocab: Dict[str, int] = {str(i): 10 + i for i in range(10)}
        self._id_to_tok: Dict[int, str] = {v: k for k, v in self._vocab.items()}
        self._next_id = 32
        self.pad_token_id = 0
        self.eos_token_id = 1

    def _intern(self, tok: str) -> int:
        if tok not in self._vocab:
            self._vocab[tok] = self._next_id
            self._id_to_tok[self._next_id] = tok
            self._next_id += 1
        return self._vocab[tok]

    def encode(self, text: str, add_special_tokens: bool = False) -> List[int]:
        ids = [self._intern(m.group(0)) for m in self._TOK_RE.finditer(text)]
        return ([2] + ids) if add_special_tokens else ids

    def decode(self, ids: Any, skip_special_tokens: bool = True) -> str:
        if hasattr(ids, "tolist"):
            ids = ids.tolist()
        pieces: List[str] = []
        for raw_i in ids:
            tid = int(raw_i)
            if skip_special_tokens and tid in (0, 1, 2):
                continue
            pieces.append(self._id_to_tok.get(tid, ""))
        # Reconstruct compactly without inserting spaces inside `@rule(...)`
        out = "".join(
            (p if p in ("\n", "(", ")", ",", "=", "@") else p + " ") for p in pieces
        )
        return out.replace("@ ", "@").replace("( ", "(").replace("= ", "=")

    def __call__(
        self,
        text: str,
        return_tensors: Optional[str] = None,
        return_offsets_mapping: bool = False,
        add_special_tokens: bool = True,
    ) -> Dict[str, Any]:
        ids: List[int] = [2] if add_special_tokens else []
        offsets: List[Tuple[int, int]] = [(0, 0)] if add_special_tokens else []
        for m in self._TOK_RE.finditer(text):
            if m.group(0) == "\n":
                continue
            ids.append(self._intern(m.group(0)))
            offsets.append((m.start(), m.end()))
        out: Dict[str, Any] = {
            "input_ids": torch.tensor([ids], dtype=torch.long) if return_tensors == "pt" else ids
        }
        if return_offsets_mapping:
            out["offset_mapping"] = [offsets]
        return out


class _SyntheticMultimodalProcessor:
    def __init__(self, tokenizer: _SyntheticTokenizer) -> None:
        self.tokenizer = tokenizer
        self.calls = 0

    def __call__(
        self,
        text: str,
        images: Optional[Image.Image] = None,
        return_tensors: str = "pt",
    ) -> Dict[str, Any]:
        self.calls += 1
        enc = self.tokenizer(text, return_tensors=return_tensors)
        if images is not None:
            arr = np.asarray(images.convert("RGB"), dtype=np.float32) / 255.0
            enc["pixel_values"] = torch.from_numpy(arr).permute(2, 0, 1).unsqueeze(0)
        return enc


class _NoisyVLMStub(nn.Module):
    """
    Synthetic VLM stub with extreme skewed next-token digit logits, noisy hidden states,
    and configurable generated DSL text + call telemetry.
    """

    def __init__(
        self,
        generated_text: str = "",
        skew_digit: int = 1,
        hidden_dim: int = 64,
        vocab_size: int = 256,
    ) -> None:
        super().__init__()
        self.generated_text = generated_text
        self.skew_digit = skew_digit
        self.hidden_dim = hidden_dim
        self.vocab_size = vocab_size
        self.anchor = nn.Parameter(torch.zeros(1))
        self.forward_calls = 0
        self.generate_calls = 0
        self.last_generate_kwargs: Dict[str, Any] = {}

    def forward(
        self,
        input_ids: torch.Tensor,
        pixel_values: Optional[torch.Tensor] = None,
        output_hidden_states: bool = True,
        **kwargs: Any,
    ) -> SimpleNamespace:
        self.forward_calls += 1
        bsz, t_seq = input_ids.shape
        gen = torch.Generator(device="cpu").manual_seed(101 + self.forward_calls)
        h = torch.randn(bsz, t_seq, self.hidden_dim, generator=gen) * 3.5
        hs = tuple(h * (1.0 + 0.1 * i) for i in range(5)) if output_hidden_states else None
        logits = torch.full((bsz, t_seq, self.vocab_size), -5.0, dtype=torch.float32)
        # Inject extreme hallucinated confidence (+25 logit) on `skew_digit`
        logits[:, -1, 10 + self.skew_digit] = 25.0
        return SimpleNamespace(logits=logits, hidden_states=hs)

    def generate(self, **kwargs: Any) -> str:
        self.generate_calls += 1
        self.last_generate_kwargs = dict(kwargs)
        return self.generated_text


def _build_synthetic_frames(seed: int = 7) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Creates three deterministic 64x64 synthetic boards with conserved & moving sprites."""
    rng = np.random.RandomState(seed)
    h, w = 64, 64
    f0 = np.zeros((h, w), dtype=np.int32)
    c_actor, c_beacon, c_anomaly = 2, 5, 7
    r_a, c_a = int(rng.randint(12, 20)), int(rng.randint(12, 20))
    # Actor sprite (2x2) shifts +2 along x on each step; beacon stays conserved; anomaly shrinks
    f0[r_a : r_a + 2, c_a : c_a + 2] = c_actor
    f0[36:40, 36:40] = c_beacon
    f0[48:52, 10:14] = c_anomaly

    f1 = f0.copy()
    f1[r_a : r_a + 2, c_a : c_a + 2] = 0
    f1[r_a : r_a + 2, c_a + 2 : c_a + 4] = c_actor
    f1[48:50, 10:12] = 0  # Anomaly shrinks by 4 pixels

    f2 = f1.copy()
    f2[r_a : r_a + 2, c_a + 2 : c_a + 4] = 0
    f2[r_a : r_a + 2, c_a + 4 : c_a + 6] = c_actor
    f2[48:50, 12:14] = 0  # Anomaly shrinks by 4 pixels again
    return f0, f1, f2


def _load_eval_cli_module():
    script_path = Path(__file__).resolve().parents[1] / "scripts" / "evaluate_darksnail_arc3.py"
    spec = importlib.util.spec_from_file_location("eval_darksnail_arc3_r4_cli", script_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


# ---------------------------------------------------------------------------
# 1. Policy Configuration, Validation & CLI Default (`retrodiction_compiler`)
# ---------------------------------------------------------------------------


def test_system2_policy_flags_and_cli_defaults():
    assert VALID_SYSTEM2_POLICIES == ("retrodiction_compiler", "prior_injection")

    # Low-level class default preserves legacy test compatibility (`prior_injection`, 96 tokens)
    b_legacy = Arc3System2Bridge()
    assert b_legacy.system2_policy == "prior_injection"
    assert b_legacy.max_new_tokens == 96

    # Explicit `retrodiction_compiler` tightens default `max_new_tokens` to 48
    b_retro = Arc3System2Bridge(system2_policy="retrodiction_compiler")
    assert b_retro.system2_policy == "retrodiction_compiler"
    assert b_retro.max_new_tokens == 48

    # `enable_prior_injection` alias maps cleanly in both directions
    b_alias_off = Arc3System2Bridge(enable_prior_injection=False)
    assert b_alias_off.system2_policy == "retrodiction_compiler"
    assert b_alias_off.max_new_tokens == 48

    b_alias_on = Arc3System2Bridge(
        system2_policy="retrodiction_compiler", enable_prior_injection=True
    )
    assert b_alias_on.system2_policy == "prior_injection"

    with pytest.raises(ValueError, match="system2_policy"):
        Arc3System2Bridge(system2_policy="invalid_policy_name")

    # CLI `--system2-policy` defaults to `retrodiction_compiler`
    mod = _load_eval_cli_module()
    parser = mod.build_arg_parser()
    args_default = parser.parse_args([])
    assert args_default.system2_policy == "retrodiction_compiler"

    args_prior = parser.parse_args(["--system2-policy", "prior_injection"])
    assert args_prior.system2_policy == "prior_injection"


# ---------------------------------------------------------------------------
# 2. Zero False-Perturbation Guarantee (`action_priors == {}` on Noise/False/Vacuous DSL)
# ---------------------------------------------------------------------------


def test_retrodiction_compiler_zero_perturbation_on_noisy_logits_and_false_or_vacuous_dsl():
    f0, f1, f2 = _build_synthetic_frames(seed=11)
    transitions = [
        ObservedTransition("s0", 4, "s1", prev_frame=f0, next_frame=f1),
        ObservedTransition("s1", 4, "s2", prev_frame=f1, next_frame=f2),
    ]

    # Emit a adversarial mix of false claims AND vacuous tautologies:
    #   - False conservation on changing color 7
    #   - Vacuous conservation on absent color 13 (0 pixels in every frame)
    #   - Vacuous count inequality `color=5, op=ge, value=0`
    #   - Vacuous latch guard `op=ge, value=0`
    #   - False operator_delta (wrong dx=-2 instead of +2)
    #   - Vacuous operator_delta (`min_delta_pixels=0`)
    #   - False hazard_zone on safe transition
    #   - False subgoal_match (`op=delta_pos` when color 7 strictly decreased)
    #   - Untouched static-corner `@subgoal` (vacuous spatial support = 0)
    adversarial_dsl = "\n".join(
        [
            "@fluent(color=7, op=conserved)",
            "@fluent(color=13, op=conserved)",
            "@fluent(color=5, op=ge, value=0)",
            "@latch_guard(action=4, require_color=5, op=ge, value=0, effect=change)",
            "@operator_delta(action=4, dy=0, dx=-2, color=2)",
            "@operator_delta(action=4, min_delta_pixels=0)",
            "@hazard_zone(y0=0, x0=0, y1=63, x1=63, action=4)",
            "@subgoal_match(archetype=3, color=7, op=delta_pos, action=4, weight=2.0)",
            "@subgoal(x=61, y=61, color=0, weight=2.5)",
        ]
    )

    tok = _SyntheticTokenizer()
    proc = _SyntheticMultimodalProcessor(tok)
    stub = _NoisyVLMStub(generated_text=adversarial_dsl, skew_digit=1)
    bridge = Arc3System2Bridge(
        lh_model=stub,
        tokenizer=tok,
        processor=proc,
        hook_layer=2,
        d_callosal=64,
        stiefel_rank=4,
        enable_vision_ablation=True,
        enable_dsl_generation=True,
        system2_mode="multimodal",
        system2_policy="retrodiction_compiler",
    )

    cands = [
        (0.9, 1, None),
        (0.8, 2, None),
        (0.7, 4, None),
        (0.6, (6, 37, 37), {"kind": "cc"}),
    ]
    z_H = torch.randn(1, 16, 64, dtype=torch.float32)
    res = bridge.deliberate(
        grid_64x64=f2,
        candidate_actions=cands,
        state_summary={"level": 0, "step": 8, "state_hash": "s2"},
        recent_transitions=transitions,
        z_H_super=z_H.clone(),
        wake_reason="progress_stall(steps=12)",
    )

    assert isinstance(res, System2DeliberationResult)
    assert res.called is True
    assert res.system2_policy == "retrodiction_compiler"
    assert res.verified_rules == []
    assert len(res.rejected_rules) == 9

    # Exact Zero False-Perturbation Guarantee:
    assert res.action_priors == {}
    assert res.verified_action_vetoes == {}
    assert res.verified_action_bonuses == {}
    assert res.subgoal_weights_verified is False
    assert np.allclose(res.subgoal_weights, np.full(5, 0.2, dtype=np.float32))
    assert res.spatial_map_verified is False
    assert np.allclose(res.spatial_precision_map, np.ones((64, 64), dtype=np.float32))
    assert res.pathway_a_injected is False
    assert res.z_H_modulated is not None and torch.equal(res.z_H_modulated, z_H)

    # Even if a passive state fluent (`color=5` conserved) IS 100%-verified, it must NOT
    # fabricate action priors on unrelated actions:
    stub_passive = _NoisyVLMStub(generated_text="@fluent(color=5, op=conserved)", skew_digit=0)
    bridge_passive = Arc3System2Bridge(
        lh_model=stub_passive,
        tokenizer=tok,
        processor=proc,
        hook_layer=2,
        d_callosal=64,
        stiefel_rank=4,
        system2_mode="multimodal",
        system2_policy="retrodiction_compiler",
    )
    res_passive = bridge_passive.deliberate(
        grid_64x64=f2,
        candidate_actions=cands,
        state_summary={"state_hash": "s2"},
        recent_transitions=transitions,
    )
    assert len(res_passive.verified_rules) == 1
    assert res_passive.verified_rules[0].kind == "fluent"
    assert res_passive.verified_rules[0].support_count == 2
    assert res_passive.action_priors == {}


# ---------------------------------------------------------------------------
# 3. 100%-Consistent Non-Vacuous Expanded DSL Acceptance & Counterexample Gate
# ---------------------------------------------------------------------------


def test_expanded_dsl_100pct_retrodiction_and_targeted_action_guidance():
    f0, f1, f2 = _build_synthetic_frames(seed=19)
    # Locate actor sprite in f2 so we can test verified directional progress toward a target
    r_actor, c_actor = np.nonzero(f2 == 2)
    target_x = int(round(float(c_actor.mean()))) + 6
    target_y = int(round(float(r_actor.mean())))

    # Create a lethal click transition at `(28, 28)` and a blocked action=3 transition
    f_dead = f2.copy()
    transitions = [
        ObservedTransition("s0", 4, "s1", prev_frame=f0, next_frame=f1),
        ObservedTransition("s1", 4, "s2", prev_frame=f1, next_frame=f2),
        ObservedTransition("s2", 3, "s2", prev_frame=f2, next_frame=f2),
        ObservedTransition(
            "s2",
            (6, 28, 28),
            "s0",
            prev_frame=f2,
            next_frame=f_dead,
            outcome_tag="game_over",
            reset_occurred=True,
        ),
    ]

    valid_dsl = "\n".join(
        [
            "@fluent(color=5, op=conserved)",
            "@operator_delta(action=4, dy=0, dx=2, color=2)",
            "@latch_guard(action=3, require_color=5, op=gt, value=0, effect=noop)",
            "@hazard_zone(x=28, y=28, radius=1)",
            "@subgoal_match(archetype=3, color=7, op=delta_neg, action=4, weight=1.5)",
        ]
    )

    parsed = parse_dsl_hypotheses(valid_dsl)
    assert [r.kind for r in parsed] == [
        "fluent",
        "operator_delta",
        "latch_guard",
        "hazard_zone",
        "subgoal_match",
    ]

    verified, rejected = verify_rules_batch(parsed, transitions, strict_retrodiction=True)
    assert len(verified) == 5
    assert rejected == []
    assert all(r.support_count >= 1 and r.retrodiction_accuracy == 1.0 for r in verified)

    tok = _SyntheticTokenizer()
    proc = _SyntheticMultimodalProcessor(tok)
    stub = _NoisyVLMStub(generated_text=valid_dsl, skew_digit=0)
    bridge = Arc3System2Bridge(
        lh_model=stub,
        tokenizer=tok,
        processor=proc,
        hook_layer=2,
        d_callosal=64,
        stiefel_rank=4,
        system2_mode="multimodal",
        system2_policy="retrodiction_compiler",
    )

    cands = [
        (0.9, 1, None),            # Unverified action -> must NOT be perturbed!
        (0.8, 3, None),            # Verified noop latch + empirical self-loop -> vetoed!
        (0.7, 4, None),            # Verified operator_delta + subgoal_match -> positive bonus!
        (0.6, (6, 28, 28), None),  # Verified hazard_zone -> vetoed!
        (0.5, (6, target_x, target_y), None),  # Unverified click -> untouched!
    ]
    res = bridge.deliberate(
        grid_64x64=f2,
        candidate_actions=cands,
        state_summary={"state_hash": "s2"},
        recent_transitions=transitions,
    )

    assert len(res.verified_rules) == 5
    # Action 4 receives positive verified bonus; Action 1 & unverified click remain completely absent from priors
    assert 4 in res.verified_action_bonuses and res.verified_action_bonuses[4] > 0.6
    assert res.action_priors[4] == pytest.approx(res.verified_action_bonuses[4])
    assert 1 not in res.action_priors
    assert (6, target_x, target_y) not in res.action_priors

    # Action 3 and lethal click (6, 28, 28) are strictly vetoed
    assert 3 in res.verified_action_vetoes
    assert res.action_priors[3] < -1.0
    assert (6, 28, 28) in res.verified_action_vetoes
    assert res.action_priors[(6, 28, 28)] <= -2.5

    # Verified subgoal_match(archetype=3) activates subgoal_weights_verified & boosts archetype 3
    assert res.subgoal_weights_verified is True
    assert int(np.argmax(res.subgoal_weights)) == 3
    assert res.spatial_map_verified is True
    assert float(res.spatial_precision_map[28, 28]) < 0.5

    # Single-counterexample strictness check: add ONE transition where action=4 does NOT shift dx=+2
    f_blocked = f2.copy()
    transitions_with_counterexample = transitions + [
        ObservedTransition("s2", 4, "s2", prev_frame=f2, next_frame=f_blocked)
    ]
    op_rule = parse_dsl_hypotheses("@operator_delta(action=4, dy=0, dx=2, color=2)")[0]
    ok_ce, acc_ce, sup_ce = verify_hypothesis_retrodiction(
        op_rule, transitions_with_counterexample, strict_retrodiction=True
    )
    assert ok_ce is False
    assert sup_ce == 3
    assert acc_ce == pytest.approx(2.0 / 3.0, abs=1e-6)


# ---------------------------------------------------------------------------
# 4. Empirical `game_over` Hazard (State + 5x5 Patch) & 2-Cycle Loop Vetoes
# ---------------------------------------------------------------------------


def test_empirical_game_over_patch_transfer_and_2cycle_trap_vetoes():
    f0, f1, _ = _build_synthetic_frames(seed=23)
    # Place a distinct 3x3 hazard pattern centered at (22, 22)
    f0[21:24, 21:24] = 9
    f1[21:24, 21:24] = 9  # Same local 5x5 patch at (22, 22), even though board hash changed!

    transitions = [
        # Lethal simple action 2 from `h_cur`
        ObservedTransition(
            "h_cur", 2, "h_init", prev_frame=f1, next_frame=f0, outcome_tag="game_over", reset_occurred=True
        ),
        # Lethal click `(6, 22, 22)` observed earlier on `h_prev` (`f0`), whose 5x5 patch matches `f1`
        ObservedTransition(
            "h_prev",
            (6, 22, 22),
            "h_init",
            prev_frame=f0,
            next_frame=f0,
            outcome_tag="game_over",
            reset_occurred=True,
        ),
    ]
    cands = [(0.9, 1, None), (0.8, 2, None), (0.7, (6, 22, 22), None)]
    compiled = compile_retrodiction_guidance(
        f1,
        cands,
        verified_rules=[],
        recent_transitions=transitions,
        cur_hash="h_cur",
    )

    assert compiled["verified_action_vetoes"][2] == "empirical_game_over"
    assert compiled["verified_action_vetoes"][(6, 22, 22)] == "empirical_patch_game_over"
    assert compiled["action_priors"][2] == -3.0
    assert compiled["action_priors"][(6, 22, 22)] == -3.0
    assert 1 not in compiled["action_priors"]

    # If the local 5x5 patch around (22, 22) changes on a new board `f_changed`, do NOT falsely veto!
    f_changed = f1.copy()
    f_changed[21:24, 21:24] = 11
    compiled_changed = compile_retrodiction_guidance(
        f_changed,
        cands,
        verified_rules=[],
        recent_transitions=transitions,
        cur_hash="h_new_safe",
    )
    assert compiled_changed["verified_action_vetoes"] == {}
    assert compiled_changed["action_priors"] == {}

    # Active 2-cycle trap (`A -1-> B -2-> A`) under `controllable_cycle_p2` wake trigger
    cyc_transitions = [
        ObservedTransition("hA", 1, "hB", delta_pixels=8),
        ObservedTransition("hB", 2, "hA", delta_pixels=8),
    ]
    compiled_cyc = compile_retrodiction_guidance(
        f0,
        [(0.9, 1, None), (0.8, 3, None)],
        verified_rules=[],
        recent_transitions=cyc_transitions,
        cur_hash="hA",
        wake_reason="controllable_cycle_p2",
    )
    assert compiled_cyc["verified_action_vetoes"][1] == "empirical_2cycle_trap"
    assert compiled_cyc["action_priors"][1] == -1.5
    assert 3 not in compiled_cyc["action_priors"]


# ---------------------------------------------------------------------------
# 5. Latency Optimization: Single Forward Pass (Skip `out_blank`), 48 Tokens & Early DSL Stop
# ---------------------------------------------------------------------------


def test_single_forward_pass_skips_blank_ablation_and_early_stops_after_dsl():
    f0, f1, _ = _build_synthetic_frames(seed=31)
    transitions = [ObservedTransition("s0", 4, "s1", prev_frame=f0, next_frame=f1)]
    tok = _SyntheticTokenizer()
    proc = _SyntheticMultimodalProcessor(tok)

    dsl_with_trailing_prose = (
        "@fluent(color=5, op=conserved)\n"
        "@operator_delta(action=4, dy=0, dx=2, color=2)\n\n"
        "Verbose explanation that should be truncated immediately after the DSL block."
    )
    stub = _NoisyVLMStub(generated_text=dsl_with_trailing_prose, skew_digit=2)

    bridge = Arc3System2Bridge(
        lh_model=stub,
        tokenizer=tok,
        processor=proc,
        hook_layer=2,
        d_callosal=64,
        stiefel_rank=4,
        enable_vision_ablation=True,  # Even when True, retrodiction_compiler MUST skip out_blank!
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

    # Single-prefill fix: 0 redundant forward passes + 1 generate call + 1 processor call
    # (vs 2 forward passes + 1 generate call in `prior_injection` mode!)
    assert stub.forward_calls == 0
    assert stub.generate_calls == 1
    assert proc.calls == 1
    assert stub.last_generate_kwargs["max_new_tokens"] == 48
    assert res.diagnostics["skipped_blank_ablation"] is True
    assert res.diagnostics["skipped_unused_prefill"] is True
    assert res.diagnostics["effective_max_new_tokens"] == 48
    assert "Verbose explanation" not in res.raw_generation
    assert len(res.verified_rules) == 2

    # Direct unit test of `_has_closed_dsl_block_for_early_stop`, `_truncate_after_dsl_block`,
    # and HuggingFace `StoppingCriteriaList` wrapper
    assert _has_closed_dsl_block_for_early_stop("@fluent(color=5, op=conserved)") is False
    assert _has_closed_dsl_block_for_early_stop("@fluent(color=5, op=conserved)\n@operator_delta(") is False
    assert _has_closed_dsl_block_for_early_stop("@fluent(color=5, op=conserved)\n\n") is True
    assert _has_closed_dsl_block_for_early_stop("@fluent(color=5, op=conserved)\nNote: done") is True
    assert _truncate_after_dsl_block(dsl_with_trailing_prose).count("@") == 2

    stop_list = _build_dsl_stopping_criteria(tok, prompt_len=2)
    if stop_list is not None:
        prefix = [2, 2]
        inc_ids = torch.tensor([prefix + tok.encode("@fluent(color=5,op=conserved)")], dtype=torch.long)
        assert bool(stop_list(inc_ids, torch.zeros(1, 64))) is False
        done_ids = torch.tensor(
            [prefix + tok.encode("@fluent(color=5,op=conserved)\n\nExtra")], dtype=torch.long
        )
        assert bool(stop_list(done_ids, torch.zeros(1, 64))) is True


def test_retrodiction_compiler_dsl_system_prompt_and_disable_thinking():
    """Verifies Stage B1 DSL prompt alignment (`DSL_SYSTEM_PROMPT`, no `Best[0-9]:`, `enable_thinking=False`)."""
    from darksnail.arc3_system2 import RETRODICTION_DSL_SYSTEM_PROMPT
    from darksnail.synthetic_pomdp_curriculum import DSL_SYSTEM_PROMPT

    assert RETRODICTION_DSL_SYSTEM_PROMPT == DSL_SYSTEM_PROMPT

    f0, f1, _ = _build_synthetic_frames(seed=41)
    transitions = [ObservedTransition("s0", 4, "s1", prev_frame=f0, next_frame=f1)]
    tok = _SyntheticTokenizer()

    class _ThinkingChatProcessor(_SyntheticMultimodalProcessor):
        def __init__(self, tokenizer: _SyntheticTokenizer) -> None:
            super().__init__(tokenizer)
            self.chat_calls: List[Dict[str, Any]] = []

        def apply_chat_template(
            self,
            messages: List[Dict[str, Any]],
            *,
            add_generation_prompt: bool = True,
            tokenize: bool = False,
            enable_thinking: Optional[bool] = None,
        ) -> str:
            self.chat_calls.append(
                {
                    "messages": messages,
                    "add_generation_prompt": add_generation_prompt,
                    "tokenize": tokenize,
                    "enable_thinking": enable_thinking,
                }
            )
            txt = "".join(
                p["text"] for p in messages[0]["content"] if isinstance(p, dict) and p.get("type") == "text"
            )
            return f"<|image|>\n{txt}\n<model>\n"

    proc = _ThinkingChatProcessor(tok)
    stub = _NoisyVLMStub(generated_text="@fluent(color=5, op=conserved)", skew_digit=0)
    bridge = Arc3System2Bridge(
        lh_model=stub,
        tokenizer=tok,
        processor=proc,
        hook_layer=2,
        d_callosal=64,
        stiefel_rank=4,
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

    assert len(proc.chat_calls) == 1
    assert proc.chat_calls[0]["enable_thinking"] is False
    assert proc.chat_calls[0]["add_generation_prompt"] is True
    assert proc.chat_calls[0]["tokenize"] is False
    encoded_txt = bridge._last_encoded_text
    for predicate in ("@fluent", "@latch_guard", "@subgoal", "@spatial_focus"):
        assert predicate in encoded_txt
    assert "Output ONLY 1-2 verified" in encoded_txt
    assert "Best[0-9]:" not in res.briefing_text
    assert "Verified @... rules:" in res.briefing_text
    assert len(res.verified_rules) == 1


def test_compile_retrodiction_guidance_hard_veto_support_floor_and_bounded_guidance():
    """Verifies hard veto support_count >= 3 floor, bounded spatial/action guidance, and level rule pruning."""
    from darksnail.arc3_system2 import DSLRule

    f0, _, _ = _build_synthetic_frames(seed=53)
    cands = [(0.9, 1, None), (0.8, (6, 28, 28), None), (0.7, (6, 15, 15), None)]

    # Support=1 and Support=2 latch_guard/hazard_zone rules MUST NOT emit hard vetoes on unseen states
    weak_latch = DSLRule(
        kind="latch_guard",
        raw="@latch_guard(action=1, require_color=5, op=gt, value=0, effect=noop)",
        params={"action": 1, "require_color": 5, "op": "gt", "value": 0, "effect": "noop"},
        verified=True,
        support_count=2,
        retrodiction_accuracy=1.0,
    )
    weak_hazard = DSLRule(
        kind="hazard_zone",
        raw="@hazard_zone(y0=26, x0=26, y1=30, x1=30)",
        params={"y0": 26, "x0": 26, "y1": 30, "x1": 30},
        verified=True,
        support_count=2,
        retrodiction_accuracy=1.0,
    )
    spatial_focus = DSLRule(
        kind="spatial_focus",
        raw="@spatial_focus(y0=10, x0=10, y1=20, x1=20, weight=2.0)",
        params={"y0": 10, "x0": 10, "y1": 20, "x1": 20, "weight": 2.0},
        verified=True,
        support_count=2,
        retrodiction_accuracy=1.0,
    )
    compiled_weak = compile_retrodiction_guidance(
        f0, cands, [weak_latch, weak_hazard, spatial_focus], recent_transitions=[], cur_hash="h_new"
    )
    assert 1 not in compiled_weak["verified_action_vetoes"]
    assert (6, 28, 28) not in compiled_weak["verified_action_vetoes"]
    # Hybrid discrete+click candidates or under-supported/broad spatial_focus must NOT inflate clicks
    assert (6, 15, 15) not in compiled_weak["verified_action_bonuses"]
    assert float(compiled_weak["spatial_precision_map"].max()) <= 1.50 + 1e-6
    assert float(compiled_weak["spatial_precision_map"].min()) >= 0.35 - 1e-6

    # Localized (<= 64 px) strongly supported (support >= 3) spatial_focus on pure-click board gives <= 0.05 tie-break
    local_focus = DSLRule(
        kind="spatial_focus",
        raw="@spatial_focus(y0=12, x0=12, y1=18, x1=18, weight=2.0)",
        params={"y0": 12, "x0": 12, "y1": 18, "x1": 18, "weight": 2.0},
        verified=True,
        support_count=3,
        retrodiction_accuracy=1.0,
    )
    compiled_click = compile_retrodiction_guidance(
        f0, [(0.8, (6, 15, 15), None), (0.7, (6, 40, 40), None)], [local_focus], recent_transitions=[], cur_hash="h_new"
    )
    assert compiled_click["spatial_map_verified"] is False
    assert 0.0 < compiled_click["verified_action_bonuses"][(6, 15, 15)] <= 0.05 + 1e-6
    assert (6, 40, 40) not in compiled_click["verified_action_bonuses"]

    # Support=3 DOES emit hard vetoes cleanly
    strong_latch = DSLRule(
        kind="latch_guard",
        raw=weak_latch.raw,
        params=dict(weak_latch.params),
        verified=True,
        support_count=3,
        retrodiction_accuracy=1.0,
    )
    strong_hazard = DSLRule(
        kind="hazard_zone",
        raw=weak_hazard.raw,
        params=dict(weak_hazard.params),
        verified=True,
        support_count=3,
        retrodiction_accuracy=1.0,
    )
    compiled_strong = compile_retrodiction_guidance(
        f0, cands, [strong_latch, strong_hazard], recent_transitions=[], cur_hash="h_new"
    )
    assert compiled_strong["verified_action_vetoes"][1] == "verified_latch_noop"
    assert compiled_strong["verified_action_vetoes"][(6, 28, 28)] == "verified_hazard_zone"

    # reset_level_state() prunes level-local rules while preserving cross-level @fluent invariants
    bridge = Arc3System2Bridge(system2_policy="retrodiction_compiler", system2_mode="symbolic_offline")
    fluent_rule = DSLRule(
        kind="fluent",
        raw="@fluent(color=5, op=conserved)",
        params={"color": 5, "op": "conserved"},
        verified=True,
        support_count=4,
        retrodiction_accuracy=1.0,
    )
    bridge.verified_rules = [fluent_rule, spatial_focus, strong_latch]
    bridge.reset_level_state()
    assert [r.kind for r in bridge.verified_rules] == ["fluent"]


def test_should_wake_system2_strict_selective_filter_semantics():
    """Verifies `jepa_gate_strict=True` acts strictly as a selective filter ON TOP of OPINE/stall wake."""
    from darksnail.arc3_system2 import should_wake_system2

    # 1. No base OPINE/stall condition -> MUST NOT wake even with high JEPA shift & drift!
    w_nom, r_nom = should_wake_system2(
        prediction_error=0.0,
        surprise_count=0,
        recent_state_hashes=["s0", "s1", "s2"],
        clock_ratio=0.1,
        steps_since_progress=1,
        jepa_shift_score=0.95,
        drift_risk=0.95,
        jepa_gate_strict=True,
    )
    assert w_nom is False and r_nom == "nominal"

    # 2. Base OPINE/stall fires, but JEPA shift & drift are below thresholds -> suppressed!
    w_sup, r_sup = should_wake_system2(
        prediction_error=0.90,
        surprise_count=2,
        recent_state_hashes=["s0", "s1", "s0", "s1"],
        clock_ratio=0.8,
        steps_since_progress=15,
        jepa_shift_score=0.10,
        drift_risk=0.10,
        jepa_gate_strict=True,
    )
    assert w_sup is False and r_sup == "nominal"

    # 3. Base OPINE/stall fires AND jepa_shift_score >= threshold -> wakes with vljepa_callosal_shift
    w_sh, r_sh = should_wake_system2(
        prediction_error=0.0,
        surprise_count=0,
        recent_state_hashes=["s0"],
        clock_ratio=0.1,
        steps_since_progress=12,
        jepa_shift_score=0.50,
        drift_risk=0.10,
        jepa_gate_strict=True,
    )
    assert w_sh is True and r_sh == "vljepa_callosal_shift"

    # 4. Base OPINE/stall fires AND drift_risk >= threshold -> wakes with drift_jepa_risk
    w_dr, r_dr = should_wake_system2(
        prediction_error=0.0,
        surprise_count=0,
        recent_state_hashes=["s0"],
        clock_ratio=0.1,
        steps_since_progress=12,
        jepa_shift_score=0.10,
        drift_risk=0.60,
        jepa_gate_strict=True,
    )
    assert w_dr is True and r_dr == "drift_jepa_risk"

    # 5. Non-strict mode still preserves additive JEPA wake when base_wake is False
    w_add, r_add = should_wake_system2(
        prediction_error=0.0,
        surprise_count=0,
        recent_state_hashes=["s0"],
        clock_ratio=0.1,
        steps_since_progress=1,
        jepa_shift_score=0.50,
        drift_risk=0.10,
        jepa_gate_strict=False,
    )
    assert w_add is True and r_add == "vljepa_callosal_shift"


def test_executable_goal_dsl_parse_verify_compile_and_cli_flags():
    """Verifies DarkSnail v0.5 Option 4: all 6 `@goal_*` predicates, verification, compilation, briefing, & CLI."""
    from darksnail.arc3_system2 import (
        GOAL_DSL_KINDS,
        GOAL_DSL_SYSTEM_PROMPT,
        build_measured_guessed_briefing,
        compile_executable_goal_heuristic,
        eval_goal_predicate_distance,
        verify_goal_predicate,
    )

    assert len(GOAL_DSL_KINDS) == 8
    for pred in (
        "@goal_clear",
        "@goal_contact",
        "@goal_match_color_count",
        "@goal_merge",
        "@goal_align_bbox",
        "@goal_sequence",
        "@goal_match_pattern",
        "@goal_uniform_color",
    ):
        assert pred in GOAL_DSL_SYSTEM_PROMPT

    # 1. Parse all 8 schemas cleanly
    all_eight_text = " ".join(
        [
            "@goal_clear(color=3)",
            "@goal_contact(color_a=2, color_b=5)",
            "@goal_match_color_count(color_a=4, color_b=6)",
            "@goal_merge(color=7)",
            "@goal_align_bbox(color_a=2, color_b=5)",
            "@goal_sequence(first_color=8, then_color=9)",
            "@goal_match_pattern(color_a=4, color_b=6)",
            "@goal_uniform_color(color=3)",
        ]
    )
    parsed = parse_dsl_hypotheses(all_eight_text)
    assert [r.kind for r in parsed] == list(GOAL_DSL_KINDS)

    # 2. Construct synthetic 64x64 grids verifying monotone distance -> 0.0 at goal for every predicate
    f_init = np.zeros((64, 64), dtype=np.int32)
    f_init[10:12, 10:12] = 2   # ego / mover
    f_init[10:12, 20:22] = 5   # target
    f_init[30:32, 30:32] = 3   # clearable anomaly
    f_init[40:42, 10:12] = 4   # 4 px of color 4
    f_init[40:42, 20:24] = 6   # 8 px of color 6
    f_init[50:52, 10:12] = 7   # component 1 of color 7
    f_init[50:52, 18:20] = 7   # component 2 of color 7
    f_init[5:7, 50:52] = 8     # stage-1 key color 8
    f_init[15:17, 50:52] = 9   # stage-2 door color 9

    f_mid = f_init.copy()
    f_mid[10:12, 10:12] = 0
    f_mid[10:12, 14:16] = 2    # color 2 moved closer to color 5
    f_mid[30:31, 30:32] = 0    # color 3 shrank
    f_mid[40:42, 12:13] = 4    # color 4 grew toward color 6 count
    f_mid[50:52, 18:20] = 0
    f_mid[50:52, 14:16] = 7    # color 7 blobs moved closer
    f_mid[5:7, 50:52] = 0      # stage-1 color 8 cleared!

    f_win = f_mid.copy()
    f_win[10:12, 14:16] = 0
    f_win[10:12, 18:20] = 2    # adjacent to color 5 (contact=0)
    f_win[30:32, 30:32] = 0    # color 3 cleared (clear=0)
    f_win[40:42, 12:14] = 4    # count(4)==8==count(6) (match=0)
    f_win[50:52, 12:14] = 7    # color 7 merged into 1 component (merge=0)
    f_win[15:17, 50:52] = 0    # stage-2 color 9 cleared (sequence=0)

    f_win_align = f_win.copy()
    f_win_align[10:12, 18:20] = 0
    f_win_align[10, 20] = 2  # intertwined with color 5 at (10,21),(11,20) -> identical bbox, both present
    f_win_align[11, 21] = 2

    f_destroyed_align = f_win.copy()
    f_destroyed_align[10:12, 18:20] = 0
    f_destroyed_align[10:12, 20:22] = 2  # destroys all pixels of color 5 (nb == 0 -> penalty 128.0)

    obs_trs = [
        ObservedTransition("s0", 4, "s1", prev_frame=f_init, next_frame=f_mid),
        ObservedTransition("s1", 4, "s2", prev_frame=f_mid, next_frame=f_win, level_advanced=True),
    ]
    prior_wins = [{"init_frame": f_init, "win_frame": f_win}]

    # Check exact distances & strict decrease from f_init -> f_mid -> f_win
    by_kind = {r.kind: r for r in parsed}
    assert eval_goal_predicate_distance(by_kind["goal_clear"], f_init) == 4.0
    assert eval_goal_predicate_distance(by_kind["goal_clear"], f_mid) == 2.0
    assert eval_goal_predicate_distance(by_kind["goal_clear"], f_win) == 0.0

    assert eval_goal_predicate_distance(by_kind["goal_contact"], f_init) > eval_goal_predicate_distance(by_kind["goal_contact"], f_mid)
    assert eval_goal_predicate_distance(by_kind["goal_contact"], f_win) == 0.0

    assert eval_goal_predicate_distance(by_kind["goal_match_color_count"], f_init) == 4.0
    assert eval_goal_predicate_distance(by_kind["goal_match_color_count"], f_win) == 0.0

    assert eval_goal_predicate_distance(by_kind["goal_merge"], f_init) > eval_goal_predicate_distance(by_kind["goal_merge"], f_mid)
    assert eval_goal_predicate_distance(by_kind["goal_merge"], f_win) == 0.0

    assert eval_goal_predicate_distance(by_kind["goal_align_bbox"], f_init) > eval_goal_predicate_distance(by_kind["goal_align_bbox"], f_win)
    assert eval_goal_predicate_distance(by_kind["goal_align_bbox"], f_win_align) == 0.0
    assert eval_goal_predicate_distance(by_kind["goal_align_bbox"], f_destroyed_align) == 128.0

    assert eval_goal_predicate_distance(by_kind["goal_sequence"], f_init) > 64.0
    assert eval_goal_predicate_distance(by_kind["goal_sequence"], f_mid) == 4.0
    assert eval_goal_predicate_distance(by_kind["goal_sequence"], f_win) == 0.0

    # 3. Verification accepts all 6 core v0.5 predicates (both direct & via verify_hypothesis_retrodiction dispatch!)
    for r in parsed[:6]:
        ok, acc, sup = verify_goal_predicate(r, obs_trs, prior_wins)
        assert ok is True and acc == 1.0 and sup >= 2
        ok2, acc2, _ = verify_hypothesis_retrodiction(r, obs_trs, strict_retrodiction=True)
        assert ok2 is True and acc2 == 1.0

    # Rejects background color, absent/hallucinated color, uncontrollable static color, & anti-win predicate
    f_static = f_init.copy()
    f_static[60:62, 60:62] = 11  # never changes
    f_mid_s = f_mid.copy(); f_mid_s[60:62, 60:62] = 11
    f_win_s = f_win.copy(); f_win_s[60:62, 60:62] = 11
    obs_s = [ObservedTransition("s0", 4, "s1", prev_frame=f_static, next_frame=f_mid_s)]
    prior_s = [{"init_frame": f_static, "win_frame": f_win_s}]

    bad_bg = parse_dsl_hypotheses("@goal_clear(color=0)")[0]
    bad_absent = parse_dsl_hypotheses("@goal_clear(color=14)")[0]
    bad_static = parse_dsl_hypotheses("@goal_clear(color=11)")[0]
    bad_antiwin = parse_dsl_hypotheses("@goal_clear(color=4)")[0]  # color 4 GREW from 4 -> 8 on win!
    for bad in (bad_bg, bad_absent, bad_static, bad_antiwin):
        ok_b, _, _ = verify_goal_predicate(bad, obs_s, prior_s)
        assert ok_b is False

    # 4. Compile executable heuristic + end-to-end Arc3System2Bridge.deliberate(goal_dsl_mode=True)
    h_fn = compile_executable_goal_heuristic(parsed)
    assert h_fn is not None
    assert h_fn(f_init) > h_fn(f_mid) > h_fn(f_win) >= 0.0

    brief = build_measured_guessed_briefing(
        state_summary={"level": 1, "step": 10, "state_hash": "abc12345"},
        recent_transitions=obs_trs,
        invariants={},
        candidate_actions=[(0.8, 1, None), (0.7, 4, None)],
        prior_win_summaries=[{"level": 0, "cleared_colors": [3], "contact_pairs": [(2, 5)]}],
        goal_dsl_mode=True,
    )
    assert "PRIOR_LEVEL_WINS" in brief and "L0:clr=c3,cnt=c2-c5" in brief
    assert "Verified @goal_* predicates:" in brief

    tok = _SyntheticTokenizer()
    stub = _NoisyVLMStub(generated_text="@goal_clear(color=3) @goal_contact(color_a=2, color_b=5)")
    bridge = Arc3System2Bridge(
        lh_model=stub,
        tokenizer=tok,
        hook_layer=2,
        system2_mode="text_only",
        system2_policy="retrodiction_compiler",
        goal_dsl_mode=True,
    )
    res = bridge.deliberate(
        grid_64x64=f_mid,
        candidate_actions=[(0.8, 1, None), (0.7, 4, None)],
        state_summary={"level": 1, "step": 10, "state_hash": "s1"},
        recent_transitions=obs_trs,
        prior_win_transitions=prior_wins,
        prior_win_summaries=[{"level": 0, "cleared_colors": [3]}],
    )
    assert GOAL_DSL_SYSTEM_PROMPT in bridge._last_encoded_text
    assert len(res.verified_goal_rules) == 2
    assert res.executable_goal_heuristic is not None
    assert res.executable_goal_heuristic(f_init) > res.executable_goal_heuristic(f_win) == 0.0
    assert res.diagnostics["verified_goal_rules_count"] == 2

    # 5. CLI flags `--enable-v05-stall-solver` and `--enable-vlm-goal-dsl`
    mod = _load_eval_cli_module()
    parser = mod.build_arg_parser()
    a_def = parser.parse_args([])
    assert a_def.enable_v05_stall_solver is False and a_def.enable_vlm_goal_dsl is False
    a_v05 = parser.parse_args(["--enable-v05-stall-solver", "--enable-vlm-goal-dsl"])
    assert a_v05.enable_v05_stall_solver is True and a_v05.enable_vlm_goal_dsl is True
