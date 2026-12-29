"""
Comprehensive Unit, Invariant, Integration & Zero-Leakage Audit Suite for DarkSnail v0.7.0
(Pillar 1 Empirical Sufficiency Falsification & Unstarved CausalSubgoalStack,
 Pillar 2 ComponentClickDreamer 100%-Retrodiction Click Laws + Safe Flat-H / Pure-Click Wakes,
 Pillar 3 8-Schema Executable Goal-DSL & Balanced 640/80 Anti-Dilution Curriculum,
 Hardened Cloud Run --params-json Runner, Templates, Notebook & ARC3_INTEGRITY_MANIFEST).

All tests run 100% on CPU using domain-general synthetic 64x64 16-color grids and
mock VLM stubs (zero external data or ARC-AGI-3 game-ID dependencies).
"""

from __future__ import annotations

import ast
import json
import re
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

import numpy as np
import pytest
import torch
import torch.nn as nn

from darksnail.arc3 import DarkSnailArc3Agent
from darksnail.arc3_system2 import (
    GOAL_DSL_KINDS,
    GOAL_DSL_SYSTEM_PROMPT,
    Arc3System2Bridge,
    ObservedTransition,
    abstract_goal_rule_to_roles,
    build_measured_guessed_briefing,
    compile_executable_goal_heuristic,
    eval_goal_predicate_distance,
    parse_dsl_hypotheses,
    resolve_goal_rule_colors,
    verify_goal_predicate,
    verify_hypothesis_retrodiction,
)
from darksnail.click_laws_v7 import ComponentClickDreamer, ComponentClickLaw
from darksnail.goal_distiller_v5 import (
    CrossLevelRelationalGoalDistiller,
    CrossResetPrefixTabu,
    StallGuidedBeamPlanner,
)
from darksnail.jepa_sidecar import SphericalForkJEPASidecar, hash_grid_fast
from darksnail.macro_options_v6 import CausalSubgoalStack, OptionLevelBeamPlanner
from darksnail.synthetic_pomdp_curriculum import (
    GOAL_MECHANIC_FAMILIES,
    build_balanced_val_batches,
    episodes_to_candidates,
    generate_goal_dsl_curriculum,
)
from scripts.evaluate_darksnail_arc3 import (
    PUBLIC_25_GAME_IDS,
    _aggregate_v07_diagnostics,
    build_arg_parser,
)
from scripts.gcp_gpu_runner.run_headless_notebook import (
    _parse_json_params,
    _parse_key_value_params,
    build_arg_parser as build_runner_arg_parser,
)

REPO_ROOT = Path(__file__).resolve().parent.parent


# ============================================================================
# Shared Lightweight Helpers / Mocks
# ============================================================================


class _V07Tok:
    pad_token_id = 0
    eos_token_id = 1
    unk_token_id = 3
    chat_template = "dummy-chat"

    def __init__(self) -> None:
        self._vocab: Dict[str, int] = {
            "<pad>": 0,
            "<eos>": 1,
            "<bos>": 2,
            "<unk>": 3,
            "<turn|>": 106,
            "<end_of_turn>": 107,
        }
        self._inv: Dict[int, str] = {v: k for k, v in self._vocab.items()}
        self.last_prompt: str = ""

    def _intern(self, tok: str) -> int:
        if tok not in self._vocab:
            idx = len(self._vocab)
            self._vocab[tok] = idx
            self._inv[idx] = tok
        return self._vocab[tok]

    def convert_tokens_to_ids(self, tok: str) -> int:
        return int(self._vocab.get(tok, self.unk_token_id))

    def encode(self, text: str, add_special_tokens: bool = False) -> List[int]:
        ids = [self._intern(t) for t in str(text).split()]
        return ([2] + ids) if add_special_tokens else ids

    def decode(self, ids: Any, skip_special_tokens: bool = True) -> str:
        if hasattr(ids, "tolist"):
            ids = ids.tolist()
        skip = {0, 1, 2, 106, 107} if skip_special_tokens else set()
        return " ".join(self._inv.get(int(i), "") for i in ids if int(i) not in skip)

    def apply_chat_template(
        self,
        messages: List[Dict[str, Any]],
        tokenize: bool = False,
        add_generation_prompt: bool = True,
        enable_thinking: bool = True,
        **kwargs: Any,
    ) -> str:
        chunks: List[str] = []
        for m in messages:
            content = m.get("content", "")
            if isinstance(content, list):
                for item in content:
                    if isinstance(item, dict) and item.get("type") == "text":
                        chunks.append(str(item.get("text", "")))
            else:
                chunks.append(str(content))
        out = "\n".join(chunks)
        self.last_prompt = out
        return out

    def __call__(
        self,
        text: str,
        return_tensors: Optional[str] = None,
        add_special_tokens: bool = True,
        **kwargs: Any,
    ) -> Dict[str, Any]:
        self.last_prompt = text
        ids = self.encode(text, add_special_tokens=add_special_tokens)
        if return_tensors == "pt":
            return {"input_ids": torch.tensor([ids], dtype=torch.long)}
        return {"input_ids": ids}


class _V07Processor:
    def __init__(self, tok: _V07Tok) -> None:
        self.tokenizer = tok

    def apply_chat_template(self, messages: List[Dict[str, Any]], **kwargs: Any) -> str:
        return self.tokenizer.apply_chat_template(messages, **kwargs)

    def __call__(
        self,
        text: str,
        images: Any = None,
        return_tensors: str = "pt",
        **kwargs: Any,
    ) -> Dict[str, Any]:
        out = self.tokenizer(text, return_tensors=return_tensors)
        if images is not None:
            out["pixel_values"] = torch.ones((1, 3, 8, 8), dtype=torch.float32)
        return out


class _V07VLMStub(nn.Module):
    def __init__(self, tok: _V07Tok, generated_text: str) -> None:
        super().__init__()
        self._p = nn.Parameter(torch.zeros(1))
        self.tok = tok
        self.generated_text = generated_text
        self.generate_calls = 0

    def forward(self, input_ids: torch.Tensor, **kwargs: Any) -> SimpleNamespace:
        bsz, seq = input_ids.shape
        return SimpleNamespace(logits=torch.zeros((bsz, seq, 128)), hidden_states=None)

    def generate(self, input_ids: torch.Tensor, **kwargs: Any) -> torch.Tensor:
        self.generate_calls += 1
        gen_ids = self.tok.encode(self.generated_text, add_special_tokens=False)
        gen_t = torch.tensor([gen_ids], dtype=torch.long, device=input_ids.device)
        return torch.cat([input_ids, gen_t], dim=-1)


def _permute_grid_s16(grid: np.ndarray, perm: Sequence[int]) -> np.ndarray:
    lut = np.asarray(perm, dtype=np.int32)
    return lut[np.asarray(grid, dtype=np.int32)]


def _d4_variants(patch: np.ndarray) -> List[np.ndarray]:
    out: List[np.ndarray] = []
    for k in range(4):
        rot = np.rot90(patch, k=k)
        out.append(rot.copy())
        out.append(np.fliplr(rot).copy())
    return out


# ============================================================================
# Area 1: Pillar 1 Mirage Falsification, Latch Demotion, Beam Rejection & observe=False
# ============================================================================


def test_v07_pillar1_mirage_falsification_latch_demotion_beam_rejection_and_observe_false():
    # L1 win induces BOTH color_eliminated(5) AND color_eliminated(9)
    f_init = np.zeros((64, 64), dtype=np.int32)
    f_init[10:14, 10:14] = 2  # ego
    f_init[10:12, 24:26] = 5  # mirage target (4 px)
    f_init[30:32, 24:26] = 9  # real target (4 px)
    f_init[50:54, 10:30] = 8  # static wall

    f_win = f_init.copy()
    f_win[10:12, 24:26] = 0
    f_win[30:32, 24:26] = 0

    dist = CrossLevelRelationalGoalDistiller(enable_role_predicates=True, enable_v07_predicates=True)
    dist.record_level_win(f_init, f_init, 4, f_win, level_idx=1, ego_colors={2})
    dist.reset_level_reference(f_init, ego_colors={2})

    # Establish real baseline via observe=True
    h_init_a = dist.score_goal_distance(f_init, state_hash="s_init", ego_colors={2}, latch_id="latch_A", observe=True)
    assert h_init_a > 0.0

    # 1. Strict satisfaction guard: transient near-miss (1 px of color 5 remaining) MUST NOT strike!
    f_near = f_init.copy()
    f_near[10:12, 24:26] = 0
    f_near[10, 24] = 5  # 1 px still present -> NOT exact satisfaction!
    struck_near = dist.record_mirage_state("s_near", "latch_A", f_near, ego_colors={2})
    assert struck_near == [], f"Transient near-miss falsely struck predicates: {struck_near}"
    assert len(dist._falsified_pred_latches) == 0
    assert "s_near" not in dist.falsified_mirage_states

    # 2. Exact mirage frame (color 5 == 0 px, color 9 still 4 px, non-winning!) strikes color-5 predicate in latch_A
    f_mirage = f_init.copy()
    f_mirage[10:12, 24:26] = 0  # color 5 completely cleared, color 9 untouched
    h_mirage_before = dist.score_goal_distance(
        f_mirage, state_hash="s_mirage", ego_colors={2}, latch_id="latch_A", observe=False
    )
    struck = dist.record_mirage_state("s_mirage", "latch_A", f_mirage, ego_colors={2})
    assert len(struck) >= 1, "Expected exact mirage satisfaction to strike predicate(s)!"
    assert "s_mirage" in dist.falsified_mirage_states
    for pidx in struck:
        assert (pidx, "latch_A") in dist._falsified_pred_latches
        assert dist._predicate_mirage_strikes[pidx] == 1

    # 3. Latch-scoped 0.25x demotion in latch_A raises f_mirage distance (color-9 gets higher relative share),
    #    while latch_B restores full 1.0x weighting cleanly!
    h_mirage_latch_a = dist.score_goal_distance(
        f_mirage, state_hash="s_mirage", ego_colors={2}, latch_id="latch_A", observe=False
    )
    h_mirage_latch_b = dist.score_goal_distance(
        f_mirage, state_hash="s_mirage", ego_colors={2}, latch_id="latch_B", observe=False
    )
    assert h_mirage_latch_a > h_mirage_before, (
        f"Expected 0.25x demotion in latch_A to penalize mirage state: before={h_mirage_before}, after={h_mirage_latch_a}"
    )
    assert abs(h_mirage_latch_b - h_mirage_before) < 1e-6, (
        f"Expected full 1.0x weight restoration on latch_B: before={h_mirage_before}, latch_B={h_mirage_latch_b}"
    )

    # 4. Strict observe=False immutability across ALL distiller fields (including Pillar 1 & _cache)
    snap = (
        set(dist._level_ego_colors),
        set(dist._level_moved_colors),
        int(dist._level_obs_count),
        dict(dist._pred_init_vals),
        dict(dist._pred_observed_min),
        dict(dist._pred_observed_max),
        dist._observed_h_min,
        dist._observed_h_max,
        set(dist._falsified_pred_latches),
        dict(dist._predicate_mirage_strikes),
        set(dist.falsified_mirage_states),
        dict(dist._cache),
    )
    _ = dist.score_goal_distance(
        f_win,
        state_hash="spec_win",
        ego_colors={2, 7},
        moved_colors={2, 5, 9},
        latch_id="latch_A",
        observe=False,
    )
    after = (
        set(dist._level_ego_colors),
        set(dist._level_moved_colors),
        int(dist._level_obs_count),
        dict(dist._pred_init_vals),
        dict(dist._pred_observed_min),
        dict(dist._pred_observed_max),
        dist._observed_h_min,
        dist._observed_h_max,
        set(dist._falsified_pred_latches),
        dict(dist._predicate_mirage_strikes),
        set(dist.falsified_mirage_states),
        dict(dist._cache),
    )
    assert after == snap, "Speculative observe=False call mutated distiller or Pillar 1 state!"

    # 5. StallGuidedBeamPlanner & OptionLevelBeamPlanner reject terminating on a mirage hash
    #    while STILL allowing traversal THROUGH the mirage state to reach a non-mirage deeper win!
    h_init_hash = hash_grid_fast(f_init)
    h_mirage_hash = hash_grid_fast(f_mirage)
    dist.falsified_mirage_states.add(h_mirage_hash)

    # Case A: action 4 leads ONLY to the mirage terminal (dead-end mirage) -> MUST be rejected!
    def _predict_mirage_only(fr: np.ndarray, ak: Any) -> Optional[np.ndarray]:
        if np.array_equal(fr, f_init) and ak == 4:
            return f_mirage.copy()
        return None

    tabu = CrossResetPrefixTabu()
    beam = StallGuidedBeamPlanner(dist, tabu, max_depth=4, beam_width=8)
    seq_dead = beam.plan_guided_sequence(
        f_init, h_init_hash, [1, 2, 3, 4], _predict_mirage_only, min_improvement=0.01, latch_id="latch_A"
    )
    assert seq_dead is None, f"Beam planner terminated on banned mirage state: {seq_dead}"

    # Case B: action 4 -> mirage, then action 2 -> real f_win (non-mirage!) -> MUST traverse through mirage!
    def _predict_through_mirage(fr: np.ndarray, ak: Any) -> Optional[np.ndarray]:
        if np.array_equal(fr, f_init) and ak == 4:
            return f_mirage.copy()
        if np.array_equal(fr, f_mirage) and ak == 2:
            return f_win.copy()
        return None

    seq_pass = beam.plan_guided_sequence(
        f_init, h_init_hash, [1, 2, 3, 4], _predict_through_mirage, min_improvement=0.01, latch_id="latch_A"
    )
    assert seq_pass == [4, 2], f"Expected beam planner to traverse through mirage to real win, got {seq_pass}"

    # OptionLevelBeamPlanner also rejects mirage terminal states!
    wm_dead = SimpleNamespace(out_edges={}, game_over_actions={}, self_loops={})
    opt = OptionLevelBeamPlanner(dist, CrossResetPrefixTabu(), max_macro_depth=2, max_expansions=24)
    res_opt = opt.plan_macro_sequence(
        f_init,
        h_init_hash,
        [1, 2, 3, 4],
        wm_dead,
        _predict_mirage_only,
        min_improvement=0.01,
        falsified_mirage_states={h_mirage_hash},
        latch_id="latch_A",
    )
    assert res_opt is None, f"OptionLevelBeamPlanner terminated on banned mirage state: {res_opt}"

    # reset_level_reference clears Pillar 1 per-level mirage state cleanly
    dist.reset_level_reference(f_init, ego_colors={2})
    assert len(dist._falsified_pred_latches) == 0
    assert len(dist._predicate_mirage_strikes) == 0
    assert len(dist.falsified_mirage_states) == 0


# ============================================================================
# Area 2: CausalSubgoalStack Unstarvation & Mirage-Triggered Prerequisite Synthesis
# ============================================================================


def test_v07_causal_subgoal_stack_mirage_avoidance_and_unstarvation_past_64_guard():
    # Build board with ego(2), falsified mirage color(7), alternate prerequisite switch(9), target(5)
    f0 = np.zeros((64, 64), dtype=np.int32)
    f0[10:14, 10:14] = 2  # ego
    f0[10:14, 24:28] = 7  # falsified mirage candidate
    f0[30:34, 24:28] = 9  # true upstream prerequisite switch
    f0[48:52, 48:52] = 5  # terminal target

    sidecar = SphericalForkJEPASidecar(backbone_mode="online", seed=2026)
    tok = sidecar._get_cached_tokenization(f0, state_hash="s0", update_tracker=True, ego_colors={2})
    slot_by_c = {s.color: s.slot_id for s in tok.slots if s.active}
    assert {2, 7, 9, 5}.issubset(slot_by_c.keys())

    # Give falsified color 7 higher raw causal score (0.95) than prerequisite switch 9 (0.70)
    sidecar.causal_influence_matrix.fill(0.0)
    sidecar.causal_influence_matrix[slot_by_c[7], slot_by_c[5]] = 0.95
    sidecar.causal_influence_matrix[slot_by_c[9], slot_by_c[5]] = 0.70

    # With mirage_triggered=True and falsified_target_colors={7}, MUST pick switch 9 instead of 7!
    stack = CausalSubgoalStack(max_depth=2, default_ttl=12, cooldown_steps=16)
    sg = stack.maybe_synthesize_on_plateau(
        f0,
        target_colors={5},
        jepa_sidecar=sidecar,
        ego_colors={2},
        step_idx=200,
        state_hash="s0",
        mirage_triggered=True,
        falsified_target_colors={7},
    )
    assert sg is not None, "Expected mirage-triggered subgoal synthesis to push an upstream switch!"
    assert sg.color == 9, f"Expected mirage-triggered synthesis to avoid falsified color 7 and pick 9, got {sg.color}"

    # Unstarvation on DarkSnailArc3Agent: even when _v05_beam_attempted_states has >= 64 entries
    # (which starved v0.6.1b), v0.7 pushes a subgoal once v05_stall_active on a deep novelty-saturated plateau!
    agent = DarkSnailArc3Agent(
        max_actions=60,
        seed=0,
        enable_jepa_sidecar=True,
        enable_v05_stall_solver=True,
        enable_v06_macro_causal=True,
        enable_v07_falsification_click=True,
    )
    agent.current_game_id = "synthetic_unstarve"
    agent.current_level = 1
    agent.level_step_count = 250
    agent.v05_stall_active = True
    agent._v05_steps_since_best_h = 100
    agent._v07_novelty_window.clear()
    agent._v07_novelty_window.extend([0] * 64)
    assert agent.v05_goal_distiller is not None and agent.jepa_sidecar is not None
    f_win = f0.copy()
    f_win[48:52, 48:52] = 0
    agent.v05_goal_distiller.record_level_win(f0, f0, 4, f_win, level_idx=1, ego_colors={2})
    agent.v05_goal_distiller.reset_level_reference(f0, ego_colors={2})

    # Seed JEPA causal graph & saturate _v05_beam_attempted_states with 64+ dummy keys
    tok_ag = agent.jepa_sidecar._get_cached_tokenization(f0, state_hash=hash_grid_fast(f0), update_tracker=True, ego_colors={2})
    ag_slot = {s.color: s.slot_id for s in tok_ag.slots if s.active}
    agent.jepa_sidecar.causal_influence_matrix.fill(0.0)
    agent.jepa_sidecar.causal_influence_matrix[ag_slot[9], ag_slot[5]] = 0.90
    for i in range(70):
        agent._v05_beam_attempted_states.add((f"dummy_hash_{i}", 0))

    obs = SimpleNamespace(
        frame=[f0],
        available_actions=[1, 2, 3, 4],
        levels_completed=1,
        state="NOT_FINISHED",
        game_id="synthetic_unstarve",
    )
    agent.choose_action([], obs)
    assert agent.v06_subgoal_stack is not None
    assert agent.v06_subgoal_stack.subgoals_pushed >= 1, (
        "CausalSubgoalStack remained starved when _v05_beam_attempted_states >= 64!"
    )


# ============================================================================
# Area 3: ComponentClickDreamer (All 3 Families + 100% Pixel Retrodiction)
# ============================================================================


def test_v07_component_click_dreamer_all_three_families_and_exact_retrodiction():
    # --- Family 1: component_recolor (3 -> 6 -> 9 -> 3 cyclic ring) ---
    d_rec = ComponentClickDreamer()
    g0 = np.zeros((32, 32), dtype=np.int32)
    g0[4:8, 4:8] = 3     # component A
    g0[4:8, 14:18] = 3   # component B (never clicked during training!)
    g0[16:20, 4:8] = 6   # component C

    g1 = g0.copy()
    g1[4:8, 4:8] = 6     # click A: 3 -> 6
    g2 = g1.copy()
    g2[4:8, 4:8] = 9     # click A again: 6 -> 9

    d_rec.observe_click(g0, 5, 5, g1)
    assert not d_rec.is_verified_for_game()  # needs >= 2 verified transitions
    d_rec.observe_click(g1, 5, 5, g2)
    assert d_rec.is_verified_for_game()
    assert "component_recolor" in d_rec.get_diagnostics()["click_law_kinds"]

    # Predict on UNCLICKED component B (14..17, 4..7) of color 3 -> MUST recolor B to 6!
    pred_b = d_rec.predict_click(g0, 15, 5)
    assert pred_b is not None
    exp_b = g0.copy()
    exp_b[4:8, 14:18] = 6
    assert np.array_equal(pred_b, exp_b)
    assert d_rec.get_diagnostics()["click_law_predictions_used"] == 1

    # Single-pixel mismatch immediately invalidates the candidate law!
    g_bad = g2.copy()
    g_bad[16:20, 4:8] = 9
    g_bad[0, 0] = 15  # 1 spurious extra pixel!
    d_rec.observe_click(g2, 5, 17, g_bad)
    assert "component_recolor" not in d_rec.get_diagnostics()["click_law_kinds"]

    # --- Family 2a: stencil_toggle (pixel-level plus-stencil stride (1, 1)) ---
    d_pix = ComponentClickDreamer()
    p0 = np.full((16, 16), 2, dtype=np.int32)

    def _apply_plus(fr: np.ndarray, cx: int, cy: int) -> np.ndarray:
        out = fr.copy()
        for dy, dx in ((0, 0), (-1, 0), (1, 0), (0, -1), (0, 1)):
            ny, nx = cy + dy, cx + dx
            if 0 <= ny < out.shape[0] and 0 <= nx < out.shape[1]:
                out[ny, nx] = 5 if int(out[ny, nx]) == 2 else 2
        return out

    p1 = _apply_plus(p0, 4, 4)
    p2 = _apply_plus(p1, 10, 10)
    d_pix.observe_click(p0, 4, 4, p1)
    d_pix.observe_click(p1, 10, 10, p2)
    assert d_pix.is_verified_for_game()
    assert "stencil_toggle" in d_pix.get_diagnostics()["click_law_kinds"]
    pred_p = d_pix.predict_click(p2, 7, 7)
    assert pred_p is not None and np.array_equal(pred_p, _apply_plus(p2, 7, 7))

    # --- Family 2b: stencil_toggle (separated tile-block stride) ---
    d_tile = ComponentClickDreamer()
    t0 = np.zeros((32, 32), dtype=np.int32)
    # 3x3 grid of 3x3 tiles spaced by stride 5 (origin at (4, 4))
    for r in range(3):
        for c in range(3):
            t0[4 + r * 5 : 7 + r * 5, 4 + c * 5 : 7 + c * 5] = 4

    def _apply_tile_plus(fr: np.ndarray, tr: int, tc: int) -> np.ndarray:
        out = fr.copy()
        for dr, dc in ((0, 0), (-1, 0), (1, 0), (0, -1), (0, 1)):
            nr, nc = tr + dr, tc + dc
            if 0 <= nr < 3 and 0 <= nc < 3:
                ys = slice(4 + nr * 5, 7 + nr * 5)
                xs = slice(4 + nc * 5, 7 + nc * 5)
                out[ys, xs] = 9 if int(out[ys, xs][0, 0]) == 4 else 4
        return out

    t1 = _apply_tile_plus(t0, 0, 0)
    t2 = _apply_tile_plus(t1, 0, 1)  # observes BOTH 4->9 and 9->4 toggles!
    t3 = _apply_tile_plus(t2, 2, 2)  # completes all 4 cardinal offsets!
    d_tile.observe_click(t0, 5, 5, t1)
    d_tile.observe_click(t1, 10, 5, t2)
    d_tile.observe_click(t2, 15, 15, t3)
    assert d_tile.is_verified_for_game()
    assert "stencil_toggle" in d_tile.get_diagnostics()["click_law_kinds"]
    pred_t = d_tile.predict_click(t3, 10, 10)  # unclicked center tile (1, 1)
    assert pred_t is not None and np.array_equal(pred_t, _apply_tile_plus(t3, 1, 1))

    # Warm retention on reset_level() + instant pruning on L2 mismatch!
    d_tile.reset_level()
    assert d_tile.is_verified_for_game()
    bad_l2 = t0.copy()
    bad_l2[4:7, 4:7] = 11  # completely different rule on L2
    d_tile.observe_click(t0, 5, 5, bad_l2)
    assert not d_tile.is_verified_for_game(), "Warm candidate was NOT pruned on L2 mismatch!"

    # --- Family 3: selector_paint ---
    d_sel = ComponentClickDreamer()
    s0 = np.zeros((32, 32), dtype=np.int32)
    s0[2:5, 2:5] = 7      # static swatch A (color 7)
    s0[2:5, 8:11] = 11    # static swatch B (color 11)
    s0[14:18, 4:8] = 3    # mutable tile 1
    s0[14:18, 12:16] = 3  # mutable tile 2
    s0[14:18, 20:24] = 3  # mutable tile 3 (unclicked!)

    d_sel.observe_click(s0, 3, 3, s0)  # noop click on swatch 7
    s1 = s0.copy()
    s1[14:18, 4:8] = 7
    d_sel.observe_click(s0, 5, 15, s1)  # paint tile 1 with 7
    d_sel.observe_click(s1, 9, 3, s1)  # noop click on swatch 11
    s2 = s1.copy()
    s2[14:18, 12:16] = 11
    d_sel.observe_click(s1, 13, 15, s2)  # paint tile 2 with 11

    assert d_sel.is_verified_for_game()
    assert "selector_paint" in d_sel.get_diagnostics()["click_law_kinds"]
    assert d_sel.active_paint_color == 11
    pred_s = d_sel.predict_click(s2, 21, 15)  # unclicked tile 3 -> painted 11!
    exp_s = s2.copy()
    exp_s[14:18, 20:24] = 11
    assert pred_s is not None and np.array_equal(pred_s, exp_s)
    # Clicking a swatch region returns None (protected)
    assert d_sel.predict_click(s2, 3, 3) is None

    d_sel.reset_game()
    assert not d_sel.is_verified_for_game()
    assert d_sel.get_diagnostics()["observed_click_transitions"] == 0


# ============================================================================
# Area 4: @goal_match_pattern & @goal_uniform_color + Symbolic CPU Mirrors
# ============================================================================


def test_v07_match_pattern_d4_uniform_color_s16_and_symbolic_distiller():
    assert len(GOAL_DSL_KINDS) == 8
    assert "goal_match_pattern" in GOAL_DSL_KINDS
    assert "goal_uniform_color" in GOAL_DSL_KINDS

    # --- 1. @goal_match_pattern across all 8 D4 symmetries ---
    # Asymmetric L-pentomino mask (5 px)
    poly = np.array(
        [
            [1, 0, 0],
            [1, 0, 0],
            [1, 1, 1],
        ],
        dtype=np.int32,
    )
    r_pat = parse_dsl_hypotheses("@goal_match_pattern(color_a=4, color_b=7)")[0]
    assert r_pat.kind == "goal_match_pattern"

    for d4_patch in _d4_variants(poly):
        g = np.zeros((64, 64), dtype=np.int32)
        g[6:9, 6:9] = poly * 4
        ph, pw = d4_patch.shape
        g[30 : 30 + ph, 30 : 30 + pw] = d4_patch * 7
        assert eval_goal_predicate_distance(r_pat, g) == 0.0

    # Same pixel count (5 px) but WRONG shape (1x5 bar) MUST score > 0.0!
    g_wrong_shape = np.zeros((64, 64), dtype=np.int32)
    g_wrong_shape[6:9, 6:9] = poly * 4
    g_wrong_shape[30, 30:35] = 7
    assert eval_goal_predicate_distance(r_pat, g_wrong_shape) > 0.0

    # Empty mask returns 64.0 (never vacuous 0.0)
    g_empty = np.zeros((64, 64), dtype=np.int32)
    assert eval_goal_predicate_distance(r_pat, g_empty) == 64.0

    # verify_goal_predicate accepts @goal_match_pattern and rejects @goal_match_color_count when counts already matched!
    g_pat_win = np.zeros((64, 64), dtype=np.int32)
    g_pat_win[6:9, 6:9] = poly * 4
    rot_poly = np.rot90(poly, 1)
    g_pat_win[30 : 30 + rot_poly.shape[0], 30 : 30 + rot_poly.shape[1]] = rot_poly * 7
    trs_pat = [
        ObservedTransition("p0", (6, 31, 30), "p1", prev_frame=g_wrong_shape, next_frame=g_pat_win, level_advanced=True)
    ]
    ok_pat, acc_pat, _ = verify_goal_predicate(
        r_pat, trs_pat, prior_win_transitions=[{"init_frame": g_wrong_shape, "win_frame": g_pat_win}]
    )
    assert ok_pat is True and acc_pat >= 0.99
    r_cnt_fp = parse_dsl_hypotheses("@goal_match_color_count(color_a=4, color_b=7)")[0]
    ok_cnt, _, _ = verify_goal_predicate(
        r_cnt_fp, trs_pat, prior_win_transitions=[{"init_frame": g_wrong_shape, "win_frame": g_pat_win}]
    )
    assert ok_cnt is False, "@goal_match_color_count falsely passed equal-count pattern episode!"

    # --- 2. @goal_uniform_color (excluding static hollow wall) ---
    g_u0 = np.zeros((64, 64), dtype=np.int32)
    g_u0[10:26, 10:26] = 8
    g_u0[11:25, 11:25] = 0  # hollow static wall of color 8
    g_u0[13:16, 13:16] = 5  # target color 5
    g_u0[18:21, 18:21] = 3  # other mutable color 3

    g_uwin = g_u0.copy()
    g_uwin[18:21, 18:21] = 5  # all mutable interior cells now uniform color 5 (wall 8 intact)

    r_uni = parse_dsl_hypotheses("@goal_uniform_color(color=5)")[0]
    r_uni_wall = parse_dsl_hypotheses("@goal_uniform_color(color=8)")[0]
    assert eval_goal_predicate_distance(r_uni, g_u0, reference_grid=g_u0) > 0.0
    assert eval_goal_predicate_distance(r_uni, g_uwin, reference_grid=g_u0) == 0.0
    assert eval_goal_predicate_distance(r_uni, np.zeros((64, 64), dtype=np.int32)) == 64.0

    trs_u = [ObservedTransition("u0", (6, 19, 19), "u1", prev_frame=g_u0, next_frame=g_uwin, level_advanced=True)]
    ok_u, _, _ = verify_goal_predicate(
        r_uni, trs_u, prior_win_transitions=[{"init_frame": g_u0, "win_frame": g_uwin}]
    )
    ok_uw, _, _ = verify_goal_predicate(
        r_uni_wall, trs_u, prior_win_transitions=[{"init_frame": g_u0, "win_frame": g_uwin}]
    )
    assert ok_u is True and ok_uw is False

    # S16 role abstraction & resolution invariance for both new schemas
    role_pat = abstract_goal_rule_to_roles(r_pat, g_wrong_shape, moved_colors={7})
    role_uni = abstract_goal_rule_to_roles(r_uni, g_u0, moved_colors={3, 5})
    assert role_pat is not None and role_uni is not None
    perm = [0, 15, 11, 14, 13, 9, 12, 6, 4, 8, 3, 2, 1, 7, 5, 10]
    res_pat_p = resolve_goal_rule_colors(role_pat, _permute_grid_s16(g_wrong_shape, perm), moved_colors={perm[7]})
    res_uni_p = resolve_goal_rule_colors(role_uni, _permute_grid_s16(g_u0, perm), moved_colors={perm[3], perm[5]})
    assert res_pat_p is not None and res_uni_p is not None
    assert eval_goal_predicate_distance(res_pat_p, _permute_grid_s16(g_pat_win, perm)) == 0.0
    assert eval_goal_predicate_distance(
        res_uni_p, _permute_grid_s16(g_uwin, perm), reference_grid=_permute_grid_s16(g_u0, perm)
    ) == 0.0

    # --- 3. Symbolic Distiller Mirrors (subpanel_d4_match & region_uniformity) + gating ---
    # Left/right split subpanel with 90-deg rotated pattern on right half
    sp_init = np.zeros((64, 64), dtype=np.int32)
    sp_init[8:17, 6:15] = np.kron(poly, np.ones((3, 3), dtype=np.int32)) * 4
    sp_init[8:11, 38:53] = 7  # mismatched bar on right half
    sp_win = np.zeros((64, 64), dtype=np.int32)
    sp_win[8:17, 6:15] = np.kron(poly, np.ones((3, 3), dtype=np.int32)) * 4
    sp_win[8:17, 38:47] = np.kron(np.rot90(poly, 1), np.ones((3, 3), dtype=np.int32)) * 7

    d_v7_sp = CrossLevelRelationalGoalDistiller(enable_v07_predicates=True)
    preds_sp = d_v7_sp.record_level_win(sp_init, sp_init, 4, sp_win, level_idx=1)
    assert any(p.kind == "subpanel_d4_match" for p in preds_sp), f"Missing subpanel_d4_match: {[p.kind for p in preds_sp]}"

    d_v6_sp = CrossLevelRelationalGoalDistiller(enable_v07_predicates=False)
    preds_sp_off = d_v6_sp.record_level_win(sp_init, sp_init, 4, sp_win, level_idx=1)
    assert not any(p.kind == "subpanel_d4_match" for p in preds_sp_off)

    d_v7_uni = CrossLevelRelationalGoalDistiller(enable_v07_predicates=True)
    preds_uni = d_v7_uni.record_level_win(g_u0, g_u0, (6, 19, 19), g_uwin, level_idx=1)
    assert any(p.kind == "region_uniformity" for p in preds_uni), f"Missing region_uniformity: {[p.kind for p in preds_uni]}"

    d_v6_uni = CrossLevelRelationalGoalDistiller(enable_v07_predicates=False)
    preds_uni_off = d_v6_uni.record_level_win(g_u0, g_u0, (6, 19, 19), g_uwin, level_idx=1)
    assert not any(p.kind == "region_uniformity" for p in preds_uni_off)


# ============================================================================
# Area 5: FALSIFIED: Briefing Injection + Latch-Scoped VLM Heuristic Demotion
# ============================================================================


def test_v07_falsified_briefing_injection_and_vlm_heuristic_latch_demotion():
    grid = np.zeros((64, 64), dtype=np.int32)
    grid[8:12, 8:12] = 2
    grid[20:24, 20:24] = 5
    grid[40:44, 40:44] = 9

    obs = [ObservedTransition("s0", 4, "s1", prev_frame=grid, next_frame=grid)]
    falsified = ["@goal_clear(color=5)", "@goal_contact(color_a=2,color_b=5)"]
    briefing = build_measured_guessed_briefing(
        state_summary={"level": 2, "step": 220, "state_hash": "s1", "e_target": 0.4},
        recent_transitions=obs,
        invariants={"conserved_colors": [], "changed_colors": {2: 0}},
        candidate_actions=[(0.6, 4, None), (0.4, 2, None)],
        max_tokens=395,
        extended_dsl=True,
        prior_win_summaries=[{"level": 1, "cleared_colors": [5]}],
        goal_dsl_mode=True,
        grid_nope=grid,
        falsified_goal_rules=falsified,
    )
    f_lines = [ln for ln in briefing.splitlines() if ln.startswith("FALSIFIED:")]
    assert len(f_lines) == 1, f"Expected FALSIFIED: line in briefing, got:\n{briefing}"
    assert len(f_lines[0].split()) <= 24, f"FALSIFIED line exceeded 24 tokens: {f_lines[0]}"
    assert len(briefing.split()) <= 395, f"Briefing exceeded 395 tokens: {len(briefing.split())}"

    # Arc3System2Bridge.deliberate forwards falsified_goal_rules into the model prompt
    tok = _V07Tok()
    proc = _V07Processor(tok)
    stub = _V07VLMStub(tok, "@goal_clear(color=9)\n")
    bridge = Arc3System2Bridge(
        lh_model=stub,
        tokenizer=tok,
        processor=proc,
        enable_dsl_generation=True,
        system2_mode="multimodal",
        system2_policy="retrodiction_compiler",
        goal_dsl_mode=True,
    )
    bridge.deliberate(
        grid_64x64=grid,
        candidate_actions=[(0.7, 4, None)],
        state_summary={"level": 2, "step": 220, "state_hash": "s1"},
        recent_transitions=obs,
        goal_dsl_mode=True,
        falsified_goal_rules=falsified,
    )
    assert "FALSIFIED:" in tok.last_prompt

    # Latch-scoped VLM heuristic demotion & full restoration on latch transition
    rule = parse_dsl_hypotheses("@goal_clear(color=5)")[0]
    rule.verified = True
    rule.retrodiction_accuracy = 1.0
    rule.support_count = 2
    h_fn = compile_executable_goal_heuristic([rule])
    assert callable(h_fn)
    assert h_fn.is_falsified_for_latch("latch_A") is False
    assert h_fn.effective_weight_for_latch("latch_A") == 1.0
    assert h_fn.mark_vlm_goal_falsified("latch_A") is True
    assert h_fn.mark_vlm_goal_falsified("latch_A") is False  # idempotent
    assert h_fn.is_falsified_for_latch("latch_A") is True
    assert h_fn.effective_weight_for_latch("latch_A") == 0.25
    assert h_fn.is_falsified_for_latch("latch_B") is False
    assert h_fn.effective_weight_for_latch("latch_B") == 1.0


# ============================================================================
# Area 6: Safe Flat-H Stall Trigger, Reset-Safety Valve, Pure-Click Wake & CLI
# ============================================================================


def test_v07_safe_flat_h_trigger_reset_safety_valve_pure_click_wake_and_cli():
    # 1. Zero torch RNG leak & backward-compatible diagnostics when enable_v07_falsification_click=False
    torch.manual_seed(2026)
    ag_v6 = DarkSnailArc3Agent(
        max_actions=30,
        seed=0,
        enable_v05_stall_solver=True,
        enable_v06_macro_causal=True,
        enable_v07_falsification_click=False,
    )
    torch.manual_seed(2026)
    ag_v7 = DarkSnailArc3Agent(
        max_actions=30,
        seed=0,
        enable_v05_stall_solver=True,
        enable_v06_macro_causal=True,
        enable_v07_falsification_click=True,
    )
    for mod_name in ("cascade", "action_triad"):
        for (n1, p1), (n2, p2) in zip(
            getattr(ag_v6.world_model, mod_name).named_parameters(),
            getattr(ag_v7.world_model, mod_name).named_parameters(),
        ):
            assert n1 == n2 and torch.equal(p1, p2), f"RNG leak in {mod_name}.{n1}"

    assert ag_v6.get_v07_diagnostics() == {}
    assert "v07_diagnostics" not in ag_v6.get_v05_diagnostics()
    d7 = ag_v7.get_v07_diagnostics()
    assert ag_v7.get_v05_diagnostics().get("v07_diagnostics") == d7
    for key in (
        "enable_v07_falsification_click",
        "mirage_strikes_recorded",
        "mirage_triggered_subgoals",
        "click_laws_induced",
        "click_law_kinds",
        "click_law_predictions_used",
        "observed_click_transitions",
        "flat_h_stall_triggers",
        "flat_h_reset_safety_disarms",
        "pure_click_vlm_wakes",
    ):
        assert key in d7

    # 2. Safe Flat-H protects healthy novelty (e.g. long open-playfield exploration with >12 unique/64 steps)
    ag_fh = DarkSnailArc3Agent(
        max_actions=600,
        seed=0,
        enable_v05_stall_solver=True,
        enable_v06_macro_causal=True,
        enable_v07_falsification_click=True,
    )
    ag_fh.current_level = 1
    ag_fh.level_step_count = 300
    ag_fh._v05_steps_since_best_h = 140
    ag_fh.steps_since_progress = 40
    ag_fh._v07_novelty_window.clear()
    for i in range(64):
        ag_fh._v07_novelty_window.append(1 if i < 20 else 0)  # 20 > 12 unique -> MUST NOT fire!
    assert ag_fh._update_v05_stall_state([1, 2, 3, 4]) is False
    assert ag_fh.v07_flat_h_stall_triggers == 0

    # 3. Novelty-saturated Flat-H (step>=280, steps_since_best_h>=120, new_uniq_64<=12) fires cleanly!
    ag_fh._v07_novelty_window.clear()
    for i in range(64):
        ag_fh._v07_novelty_window.append(1 if i < 10 else 0)  # 10 <= 12 unique
    assert ag_fh._update_v05_stall_state([1, 2, 3, 4]) is True
    assert ag_fh._v07_stall_via_flat_h is True
    assert ag_fh.v07_flat_h_stall_triggers == 1
    assert ag_fh._v07_flat_h_vlm_disarmed is False

    # 4. Reset-Safety Valve auto-disarms Flat-H VLM boost if resets jump by >= 2 while steps_since_best_h >= 40
    ag_fh.v05_level_resets = ag_fh._v07_flat_h_resets_at_trigger + 2
    ag_fh._v05_steps_since_best_h = 50
    ag_fh._update_v05_stall_state([1, 2, 3, 4])
    assert ag_fh._v07_flat_h_vlm_disarmed is True
    assert ag_fh.v07_flat_h_reset_safety_disarms == 1

    # 5. 1-shot Pure-Click Stall VLM Wake (available_actions=[6], stall active, 0 prior VLM calls -> <= 1 wake/level)
    tok = _V07Tok()
    proc = _V07Processor(tok)
    stub = _V07VLMStub(tok, "@goal_uniform_color(color=5)\n")
    ag_pc = DarkSnailArc3Agent(
        max_actions=60,
        seed=0,
        system2_policy="retrodiction_compiler",
        enable_jepa_sidecar=True,
        enable_vljepa_gate=True,
        enable_v05_stall_solver=True,
        enable_vlm_goal_dsl=True,
        enable_v06_macro_causal=True,
        enable_v07_falsification_click=True,
    )
    ag_pc.lh_model = stub
    ag_pc.lh_tokenizer = tok
    ag_pc.gemma4_shell = SimpleNamespace(d_model=512)
    ag_pc.system2_bridge = Arc3System2Bridge(
        lh_model=stub,
        tokenizer=tok,
        processor=proc,
        enable_dsl_generation=True,
        system2_mode="multimodal",
        system2_policy="retrodiction_compiler",
        goal_dsl_mode=True,
    )
    f_click = np.zeros((64, 64), dtype=np.int32)
    f_click[12:18, 12:18] = 5
    f_click[12:18, 28:34] = 3
    ag_pc.current_game_id = "synthetic_pure_click"
    ag_pc.current_level = 1
    ag_pc.level_step_count = 300
    ag_pc.steps_since_progress = 200
    ag_pc.v05_stall_active = True
    obs_pc = SimpleNamespace(
        frame=[f_click],
        available_actions=[6],
        levels_completed=1,
        state="NOT_FINISHED",
        game_id="synthetic_pure_click",
    )
    ag_pc.choose_action([], obs_pc)
    assert ag_pc.v07_pure_click_vlm_wakes == 1, f"Expected 1 pure-click VLM wake, got {ag_pc.v07_pure_click_vlm_wakes}"
    assert stub.generate_calls >= 1
    # Second stalled pure-click step in same level MUST NOT re-fire the 1-shot forced wake!
    ag_pc.choose_action([], obs_pc)
    assert ag_pc.v07_pure_click_vlm_wakes == 1

    # 6. CLI flag & diagnostics aggregator
    parser = build_arg_parser()
    assert parser.parse_args([]).enable_v07_falsification_click is False
    assert parser.parse_args(["--enable-v07-falsification-click"]).enable_v07_falsification_click is True
    agg = _aggregate_v07_diagnostics(
        [
            {
                "v07_diagnostics": {
                    "mirage_strikes_recorded": 2,
                    "mirage_triggered_subgoals": 1,
                    "click_laws_induced": 1,
                    "click_law_kinds": ["component_recolor"],
                    "click_law_predictions_used": 7,
                    "observed_click_transitions": 40,
                    "flat_h_stall_triggers": 1,
                    "flat_h_reset_safety_disarms": 0,
                    "pure_click_vlm_wakes": 1,
                }
            },
            {
                "v07_diagnostics": {
                    "mirage_strikes_recorded": 3,
                    "mirage_triggered_subgoals": 2,
                    "click_laws_induced": 1,
                    "click_law_kinds": ["stencil_toggle"],
                    "click_law_predictions_used": 5,
                    "observed_click_transitions": 20,
                    "flat_h_stall_triggers": 0,
                    "flat_h_reset_safety_disarms": 1,
                    "pure_click_vlm_wakes": 0,
                }
            },
        ]
    )
    assert agg["mirage_strikes_recorded"] == 5
    assert agg["mirage_triggered_subgoals"] == 3
    assert agg["click_laws_induced"] == 2
    assert agg["click_law_predictions_used"] == 12
    assert agg["flat_h_stall_triggers"] == 1
    assert agg["flat_h_reset_safety_disarms"] == 1
    assert agg["pure_click_vlm_wakes"] == 1


# ============================================================================
# Area 7: 8-Family Gate-1 Curriculum Invariants (640 Train / 80 Val)
# ============================================================================


def test_v07_eight_family_curriculum_gate1_invariants_640_train_80_val():
    assert len(GOAL_MECHANIC_FAMILIES) == 8
    assert set(GOAL_MECHANIC_FAMILIES) == set(GOAL_DSL_KINDS)

    train_eps = generate_goal_dsl_curriculum(n_episodes=640, seed=2026, split="train", include_role_variants=True)
    val_eps = generate_goal_dsl_curriculum(n_episodes=80, seed=2026, split="val", include_role_variants=True)
    assert len(train_eps) == 640 and len(val_eps) == 80
    assert {e.episode_id for e in train_eps}.isdisjoint({e.episode_id for e in val_eps})

    for split_name, eps, expected_per_fam in (("train", train_eps, 80), ("val", val_eps, 10)):
        fam_counts: Dict[str, int] = {}
        n_role = 0
        n_concrete = 0
        for ep in eps:
            fam_counts[ep.mechanic_family] = fam_counts.get(ep.mechanic_family, 0) + 1
            # Strictly 1 deterministic positive target per episode
            assert len(ep.positive_dsl_completions) == 1, f"{ep.episode_id} had {len(ep.positive_dsl_completions)} positives"
            assert len(ep.hard_negative_dsl_completions) >= 1
            assert len(ep.briefing_text.split()) <= 395, f"Briefing exceeded 395 tokens in {ep.episode_id}"

            roles_lines = [ln for ln in ep.briefing_text.splitlines() if ln.startswith("ROLES:")]
            assert len(roles_lines) == 1 and "TOPO:" in ep.briefing_text and "GAPS:" in ep.briefing_text

            pos_rules = parse_dsl_hypotheses(ep.positive_dsl_completions[0])
            assert len(pos_rules) == 1
            r = pos_rules[0]
            assert r.kind == ep.mechanic_family

            role_vals = [
                str(r.params[k])
                for k in ("role", "role_a", "role_b", "first_role", "then_role")
                if k in r.params
            ]
            if role_vals:
                n_role += 1
                for rv in role_vals:
                    assert f"{rv}=c" in roles_lines[0], f"Missing {rv} in {roles_lines[0]} ({ep.episode_id})"
            else:
                n_concrete += 1

            ok_p, acc_p, _ = verify_hypothesis_retrodiction(r, ep.transitions, strict_retrodiction=True)
            assert ok_p is True and acc_p >= 0.99, f"Positive failed ({ep.episode_id}): {ep.positive_dsl_completions[0]}"

            # 0 cross-family false positives across ALL hard negatives
            for neg_txt in ep.hard_negative_dsl_completions:
                neg_rules = parse_dsl_hypotheses(neg_txt)
                if neg_rules:
                    any_rej = any(
                        not verify_hypothesis_retrodiction(nr, ep.transitions, strict_retrodiction=True)[0]
                        for nr in neg_rules
                    )
                    assert any_rej, f"Hard negative falsely passed ({ep.episode_id}): {neg_txt}"

        assert set(fam_counts.keys()) == set(GOAL_MECHANIC_FAMILIES)
        assert all(c == expected_per_fam for c in fam_counts.values()), f"Unbalanced {split_name}: {fam_counts}"
        assert n_role == len(eps) // 2 and n_concrete == len(eps) // 2, (
            f"Expected exact 50/50 role/concrete in {split_name}, got role={n_role}, concrete={n_concrete}"
        )

    # Turn-termination (<turn|>) appended in episodes_to_candidates & build_balanced_val_batches across all 8 families
    tok = _V07Tok()
    sample_val = val_eps[:8]
    cands = episodes_to_candidates(
        sample_val, tok, include_negatives=False, include_dsl_instructions=True, use_chat_template=True
    )
    assert len(cands) == 8
    for c in cands:
        assert int(c.completion_ids[-1]) == 106

    val_batches = build_balanced_val_batches(
        val_eps,
        tok,
        max_per_family=1,
        include_dsl_instructions=True,
        use_chat_template=True,
        mask_prompt_labels=True,
    )
    assert len(val_batches) == 8
    for vb in val_batches:
        assert vb["input_ids"][0].tolist()[-1] == 106
        assert vb["labels"][0].tolist()[-1] == 106


# ============================================================================
# Area 8: --params-json Runner, Templates Security, Notebook Dry-Run & AST Audit
# ============================================================================


def test_v07_params_json_runner_templates_notebook_dry_run_and_ast_integrity(tmp_path: Path):
    # 1. --params-json unit validation & merge precedence with --param
    p_json = _parse_json_params('{"SMOKE_TEST": false, "LORA_STEPS": 52, "MODEL_SOURCE": "gcs"}')
    assert p_json == {"SMOKE_TEST": False, "LORA_STEPS": 52, "MODEL_SOURCE": "gcs"}
    merged = dict(p_json)
    merged.update(_parse_key_value_params(["LORA_STEPS=40", "ARC3_SEED=0"]))
    assert merged["LORA_STEPS"] == 40 and merged["ARC3_SEED"] == 0
    with pytest.raises(ValueError):
        _parse_json_params("[1, 2, 3]")
    with pytest.raises(ValueError):
        _parse_json_params("{not valid json")
    r_args = build_runner_arg_parser().parse_args(["--params-json", '{"RUN_EVAL_ARMS": false}'])
    assert r_args.params_json == '{"RUN_EVAL_ARMS": false}'

    # 2. Declarative Cloud Build & Cloud Run templates + README + docs security & placeholder check
    template_files = [
        REPO_ROOT / "scripts" / "gcp_gpu_runner" / "cloudbuild.template.yaml",
        REPO_ROOT / "scripts" / "gcp_gpu_runner" / "gcloudignore.template",
        REPO_ROOT / "scripts" / "gcp_gpu_runner" / "job_v07_phase1.template.yaml",
        REPO_ROOT / "scripts" / "gcp_gpu_runner" / "job_v07_phase2.template.yaml",
        REPO_ROOT / "scripts" / "gcp_gpu_runner" / "README.md",
        REPO_ROOT / "docs" / "DARKSNAIL_V07_FALSIFICATION_CLICK.md",
    ]
    for path in template_files:
        assert path.is_file(), f"Missing expected v0.7 infra/doc file: {path}"
        txt = path.read_text(encoding="utf-8")
        assert not re.search(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.(iam\.gserviceaccount\.com|gmail\.com)", txt), (
            f"Potential real email leaked in {path.name}"
        )
        assert not re.search(r"hf_[A-Za-z0-9]{12,}", txt), f"Potential HF token leaked in {path.name}"

    p1_txt = (REPO_ROOT / "scripts" / "gcp_gpu_runner" / "job_v07_phase1.template.yaml").read_text(encoding="utf-8")
    p2_txt = (REPO_ROOT / "scripts" / "gcp_gpu_runner" / "job_v07_phase2.template.yaml").read_text(encoding="utf-8")
    for req in (
        "apiVersion: run.googleapis.com/v1",
        "kind: Job",
        "nvidia-rtx-pro-6000",
        "gcsfuse.run.googleapis.com",
        "maxRetries: 0",
        "timeoutSeconds: '10800'",
        "<PROJECT_ID>",
        "<PROJECT_NUMBER>",
        "<REGION>",
        "<BUCKET>",
    ):
        assert req in p1_txt and req in p2_txt, f"Missing {req!r} in Cloud Run Job templates"
    assert '"RUN_GOAL_LORA_TRAIN":true' in p1_txt and '"RUN_EVAL_ARMS":false' in p1_txt
    assert '"RUN_GOAL_LORA_TRAIN":false' in p2_txt and '"RUN_EVAL_ARMS":true' in p2_txt
    assert "<PHASE1_RUN>" in p2_txt and "v07-phase2" in p2_txt
    # [P2] Phase-2 Gate 3 strict default (ALLOW_GATE3_OVERRIDE='0') & DARKSNAIL_GIT_SHA provenance
    assert re.search(r"name:\s*ALLOW_GATE3_OVERRIDE\s+value:\s*'0'", p2_txt), (
        "job_v07_phase2.template.yaml must default ALLOW_GATE3_OVERRIDE to '0'!"
    )
    dockerfile_txt = (REPO_ROOT / "scripts" / "gcp_gpu_runner" / "Dockerfile").read_text(encoding="utf-8")
    cloudbuild_txt = (REPO_ROOT / "scripts" / "gcp_gpu_runner" / "cloudbuild.template.yaml").read_text(encoding="utf-8")
    assert 'ARG DARKSNAIL_GIT_SHA=""' in dockerfile_txt and "ENV DARKSNAIL_GIT_SHA=${DARKSNAIL_GIT_SHA}" in dockerfile_txt
    assert "DARKSNAIL_GIT_SHA=$SHORT_SHA" in cloudbuild_txt

    # [P2] LF line-ending hygiene across the 4 specified files
    for lf_rel in (
        "darksnail/goal_distiller_v5.py",
        "darksnail/macro_options_v6.py",
        "tests/test_v05_goal_solver.py",
        "tests/test_v06_macro_causal.py",
    ):
        assert b"\r\n" not in (REPO_ROOT / lf_rel).read_bytes(), f"CRLF detected in {lf_rel}!"

    # 3. Validate notebooks/darksnail_v07_falsification_click_colab.ipynb JSON, AST, pure literals & --dry-run
    nb_path = REPO_ROOT / "notebooks" / "darksnail_v07_falsification_click_colab.ipynb"
    assert nb_path.is_file(), f"Missing v0.7 notebook: {nb_path}"
    nb = json.loads(nb_path.read_text(encoding="utf-8"))
    assert nb.get("nbformat") == 4
    cells = nb.get("cells")
    assert isinstance(cells, list) and len(cells) >= 10

    has_params_tag = False
    code_cells = 0
    full_parts: List[str] = []
    for idx, cell in enumerate(cells):
        raw_src = cell.get("source", [])
        src = "".join(raw_src) if isinstance(raw_src, list) else str(raw_src)
        full_parts.append(src)
        if cell.get("cell_type") == "code":
            code_cells += 1
            tree = ast.parse(src, filename=f"darksnail_v07_falsification_click_colab.ipynb#cell_{idx}")
            if "parameters" in (cell.get("metadata", {}).get("tags") or []):
                has_params_tag = True
                for node in tree.body:
                    if isinstance(node, ast.Assign):
                        assert isinstance(node.value, ast.Constant), f"Non-literal param in Cell {idx}: {ast.dump(node)}"
    assert code_cells == 7 and has_params_tag
    full_nb_text = "\n".join(full_parts)
    for tok_req in (
        "RUN_GOAL_LORA_TRAIN",
        "RUN_EVAL_ARMS",
        "PRETRAINED_V07_LORA_PATH",
        "LORA_STEPS = 52",
        "GOAL_TRAIN_EPISODES = 640",
        "GOAL_VAL_EPISODES = 80",
        "enable_v07_falsification_click",
        "_aggregate_v07_diagnostics",
        "gemma4_arc3_v07_goal_dsl_stiefel_lora.safetensors",
        "v07_goal_lora_train_receipt.json",
        "v07_falsification_click_diagnostics.png",
        "tmpfs_delta_bytes < 64 * 1024 * 1024",
        "_as_bool",
        "per_family_min_clean_pass",
        "0.88",
        "0.80",
        "0.15",
        "DARKSNAIL_GIT_SHA",
        "phase1_gate3_receipt_checked",
        "jepa_checkpoint=str(jepa_ckpt_path)",
    ):
        assert tok_req in full_nb_text, f"v0.7 notebook missing required token: {tok_req}"

    runner = REPO_ROOT / "scripts" / "gcp_gpu_runner" / "run_headless_notebook.py"
    dry_out = tmp_path / "gcp_dry_run_v07"
    proc = subprocess.run(
        [
            sys.executable,
            str(runner),
            "--notebook",
            str(nb_path),
            "--model-dir",
            "/mnt/models/gemma-4-31B-it",
            "--output-dir",
            str(dry_out),
            "--gcs-upload",
            "gs://<BUCKET>/darksnail-runs/v07-dry-run",
            "--params-json",
            '{"SMOKE_TEST":false,"ARC3_SEED":0,"MAX_ACTIONS":1000,"RUN_GOAL_LORA_TRAIN":true,"RUN_EVAL_ARMS":false}',
            "--dry-run",
        ],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    assert proc.returncode == 0, f"v0.7 notebook --dry-run failed:\n{proc.stdout}\n{proc.stderr}"
    dry_plan = json.loads(proc.stdout)
    assert dry_plan["parameters"]["RUN_GOAL_LORA_TRAIN"] is True
    assert dry_plan["parameters"]["RUN_EVAL_ARMS"] is False

    # 4. ARC3_INTEGRITY_MANIFEST AST zero-leak check across all core modules including click_laws_v7.py
    game_id_re = re.compile(
        r"""["'](""" + "|".join(re.escape(gid) for gid in PUBLIC_25_GAME_IDS) + r""")["']"""
    )
    core_files = [
        REPO_ROOT / "darksnail" / "click_laws_v7.py",
        REPO_ROOT / "darksnail" / "goal_distiller_v5.py",
        REPO_ROOT / "darksnail" / "arc3_system2.py",
        REPO_ROOT / "darksnail" / "macro_options_v6.py",
        REPO_ROOT / "darksnail" / "jepa_sidecar.py",
        REPO_ROOT / "darksnail" / "arc3.py",
    ]
    for path in core_files:
        assert path.is_file(), f"Missing core file: {path}"
        text = path.read_text(encoding="utf-8")
        # Confirm valid AST and zero hardcoded game IDs / env inspection
        ast.parse(text, filename=str(path))
        hits = game_id_re.findall(text)
        assert not hits, f"ARC3_INTEGRITY_MANIFEST violation: game IDs {hits} in {path.name}"
        assert "arc_agi_3_environments" not in text, (
            f"ARC3_INTEGRITY_MANIFEST violation: env dir referenced in {path.name}"
        )

    # Zero wall-clock timers in click_laws_v7.py
    click_src = (REPO_ROOT / "darksnail" / "click_laws_v7.py").read_text(encoding="utf-8")
    for banned_timer in ("perf_counter", "monotonic", "time.time"):
        assert banned_timer not in click_src, f"Wall-clock timer {banned_timer!r} found in click_laws_v7.py!"


# ============================================================================
# Area 9: Pre-Cloud-Run EGM Seam-Fix Regression Tests ([P0-1], [P0-2], [P1-1], [P1-2])
# ============================================================================


def test_v07_p0_1_live_distiller_prior_win_summaries_pat_and_uni_parity():
    # 1. Rotated D4 pattern win -> live distiller emits matched_pattern_pairs & renders pat=
    poly = np.array([[1, 0, 0], [1, 0, 0], [1, 1, 1]], dtype=np.int32)
    f_pat_init = np.zeros((64, 64), dtype=np.int32)
    f_pat_init[6:9, 6:9] = poly * 4
    f_pat_init[30, 30:35] = 7  # same 5 px, wrong shape
    f_pat_win = np.zeros((64, 64), dtype=np.int32)
    f_pat_win[6:9, 6:9] = poly * 4
    rot_poly = np.rot90(poly, 1)
    f_pat_win[30 : 30 + rot_poly.shape[0], 30 : 30 + rot_poly.shape[1]] = rot_poly * 7

    d_pat_on = CrossLevelRelationalGoalDistiller(enable_v07_predicates=True)
    d_pat_on.record_level_win(f_pat_init, f_pat_init, (6, 31, 30), f_pat_win, level_idx=1)
    sums_pat_on = d_pat_on.get_prior_win_summaries()
    assert len(sums_pat_on) == 1
    assert sums_pat_on[0].get("matched_pattern_pairs"), f"Expected matched_pattern_pairs, got {sums_pat_on[0]}"

    obs_pat = [ObservedTransition("p0", (6, 31, 30), "p1", prev_frame=f_pat_init, next_frame=f_pat_init)]
    brief_pat = build_measured_guessed_briefing(
        state_summary={"level": 2, "step": 10, "state_hash": "p1"},
        recent_transitions=obs_pat,
        invariants={"conserved_colors": [4], "changed_colors": {7: 0}},
        candidate_actions=[(0.5, (6, 31, 30), None)],
        max_tokens=395,
        extended_dsl=True,
        prior_win_summaries=sums_pat_on,
        goal_dsl_mode=True,
        grid_nope=f_pat_init,
    )
    assert "pat=c4~c7" in brief_pat or "pat=c7~c4" in brief_pat, f"Missing pat= in briefing:\n{brief_pat}"

    # enable_v07_predicates=False MUST remain 100% v0.6.1b unchanged
    d_pat_off = CrossLevelRelationalGoalDistiller(enable_v07_predicates=False)
    d_pat_off.record_level_win(f_pat_init, f_pat_init, (6, 31, 30), f_pat_win, level_idx=1)
    sums_pat_off = d_pat_off.get_prior_win_summaries()
    assert "matched_pattern_pairs" not in sums_pat_off[0]
    assert "uniform_colors" not in sums_pat_off[0]

    # 2. Uniform color win with static hollow wall & conserved background -> emits uniform_colors & renders uni=,
    #    and suppresses cleared_colors/eliminated_colors/sequence_pairs when background count is conserved!
    f_u_init = np.zeros((64, 64), dtype=np.int32)
    f_u_init[10:26, 10:26] = 8
    f_u_init[11:25, 11:25] = 0
    f_u_init[13:16, 13:16] = 5
    f_u_init[18:21, 18:21] = 3
    f_u_win = f_u_init.copy()
    f_u_win[18:21, 18:21] = 5  # bg count conserved, mutable foreground uniform color 5

    d_u_on = CrossLevelRelationalGoalDistiller(enable_v07_predicates=True)
    d_u_on.record_level_win(f_u_init, f_u_init, (6, 19, 19), f_u_win, level_idx=1)
    sums_u_on = d_u_on.get_prior_win_summaries()
    assert sums_u_on[0].get("uniform_colors") == [5], f"Expected uniform_colors=[5], got {sums_u_on[0]}"
    assert not sums_u_on[0].get("cleared_colors"), f"Expected bg-conserved cleared_colors suppression: {sums_u_on[0]}"
    assert not sums_u_on[0].get("eliminated_colors")

    obs_u = [ObservedTransition("u0", (6, 19, 19), "u1", prev_frame=f_u_init, next_frame=f_u_init)]
    brief_u = build_measured_guessed_briefing(
        state_summary={"level": 2, "step": 10, "state_hash": "u1"},
        recent_transitions=obs_u,
        invariants={"conserved_colors": [8], "changed_colors": {3: -9, 5: 9}},
        candidate_actions=[(0.5, (6, 19, 19), None)],
        max_tokens=395,
        extended_dsl=True,
        prior_win_summaries=sums_u_on,
        goal_dsl_mode=True,
        grid_nope=f_u_init,
    )
    assert "uni=c5" in brief_u, f"Missing uni=c5 in briefing:\n{brief_u}"


def test_v07_p0_2_vlm_falsification_preservation_non_cancellation_requery_and_bfs_astar_exclusion():
    # --- 1. Per-rule latch falsification preservation across recompilation on Arc3System2Bridge ---
    f_grid = np.zeros((64, 64), dtype=np.int32)
    f_grid[10:14, 10:14] = 2
    f_grid[20:22, 20:22] = 9  # color 5 already cleared (0 px), color 9 has 4 px

    r_bad = parse_dsl_hypotheses("@goal_clear(color=5)")[0]
    r_fresh = parse_dsl_hypotheses("@goal_clear(color=9)")[0]
    for r in (r_bad, r_fresh):
        r.verified = True
        r.retrodiction_accuracy = 1.0
        r.support_count = 2

    bridge = Arc3System2Bridge(lh_model=None, system2_mode="symbolic_offline", goal_dsl_mode=True)
    bridge.verified_goal_rules = [r_bad]
    bridge.record_falsified_goal_rule_latch(r_bad, "latch_A")

    # Recompiling with ONLY r_bad still remembers latch_A falsification (never resets to 1.0x!)
    h_recomp_solo = bridge.get_executable_goal_heuristic()
    assert callable(h_recomp_solo)
    assert h_recomp_solo.is_falsified_for_latch("latch_A") is True
    assert h_recomp_solo.effective_weight_for_latch("latch_A") == 0.25
    assert h_recomp_solo.effective_weight_for_latch("latch_B") == 1.0

    # Recompiling with [r_bad, r_fresh] demotes r_bad (0.25x) relative to r_fresh (1.0x) on latch_A
    bridge.verified_goal_rules = [r_bad, r_fresh]
    h_mixed = bridge.get_executable_goal_heuristic()
    assert callable(h_mixed)
    assert h_mixed.is_falsified_for_latch("latch_A") is False
    assert h_mixed.effective_weight_for_latch("latch_A") == 1.0
    d_latch_a = h_mixed.eval_for_latch(f_grid, "latch_A")
    d_latch_b = h_mixed.eval_for_latch(f_grid, "latch_B")
    # On latch_A: (0.25*0 + 1.0*4) / 1.25 = 3.2 > (1.0*0 + 1.0*4) / 2.0 = 2.0 on latch_B!
    assert d_latch_a > d_latch_b, f"Expected demoted r_bad to give higher weight to r_fresh: A={d_latch_a}, B={d_latch_b}"

    # --- 2. Algebraic non-cancellation (0.25 * h_raw + 0.75 * 1.0) for solo-distiller, solo-VLM & both-falsified ---
    f_solo_init = np.zeros((64, 64), dtype=np.int32)
    f_solo_init[10:12, 10:12] = 5
    f_solo_win = np.zeros((64, 64), dtype=np.int32)

    # 2a. Solo distiller (all active predicates falsified on latch_A -> exact 0.75, latch_B -> 0.0)
    dist_solo = CrossLevelRelationalGoalDistiller(enable_role_predicates=False, enable_v07_predicates=True)
    dist_solo.record_level_win(f_solo_init, f_solo_init, 4, f_solo_win, level_idx=1)
    dist_solo.reset_level_reference(f_solo_init)
    dist_solo.score_goal_distance(f_solo_init, state_hash="s0", latch_id="latch_A", observe=True)
    struck_s = dist_solo.record_mirage_state("s_m", "latch_A", f_solo_win)
    assert len(struck_s) >= 1
    assert abs(dist_solo.score_goal_distance(f_solo_win, state_hash="s_m", latch_id="latch_A", observe=False) - 0.75) < 1e-6
    assert abs(dist_solo.score_goal_distance(f_solo_win, state_hash="s_m", latch_id="latch_B", observe=False) - 0.0) < 1e-6

    # 2b. Solo VLM (distiller.num_predicates == 0) falsified on latch_A -> exact 0.75 (not cancelled to 0.0!)
    dist_empty = CrossLevelRelationalGoalDistiller(enable_role_predicates=False, enable_v07_predicates=True)
    beam_empty = StallGuidedBeamPlanner(dist_empty, CrossResetPrefixTabu())
    h_vlm_only = compile_executable_goal_heuristic([r_bad])
    assert callable(h_vlm_only)
    h_vlm_only.mark_vlm_goal_falsified("latch_A")
    fused_a = beam_empty.evaluate_fused_heuristic(
        f_solo_win, vlm_goal_heuristic=h_vlm_only, vlm_init_scale=4.0, latch_id="latch_A", observe=False
    )
    fused_b = beam_empty.evaluate_fused_heuristic(
        f_solo_win, vlm_goal_heuristic=h_vlm_only, vlm_init_scale=4.0, latch_id="latch_B", observe=False
    )
    assert abs(fused_a - 0.75) < 1e-6, f"Solo VLM 0.25x weight cancelled on latch_A: got {fused_a}"
    assert abs(fused_b - 0.0) < 1e-6, f"Solo VLM failed to restore on latch_B: got {fused_b}"

    # 2c. Both distiller AND VLM falsified on latch_A -> exact 0.75 (no double-blending!)
    beam_both = StallGuidedBeamPlanner(dist_solo, CrossResetPrefixTabu())
    fused_both = beam_both.evaluate_fused_heuristic(
        f_solo_win, vlm_goal_heuristic=h_vlm_only, vlm_init_scale=4.0, latch_id="latch_A", observe=False
    )
    assert abs(fused_both - 0.75) < 1e-6, f"Expected single 0.75 blend when both falsified, got {fused_both}"

    # --- 3. 1-shot follow-up System-2 wake after VLM mirage strike delivering FALSIFIED: HUD ---
    tok = _V07Tok()
    proc = _V07Processor(tok)
    stub = _V07VLMStub(tok, "@goal_clear(color=9)\n")
    ag_rq = DarkSnailArc3Agent(
        max_actions=60,
        seed=0,
        enable_jepa_sidecar=True,
        enable_v05_stall_solver=True,
        enable_vlm_goal_dsl=True,
        enable_v06_macro_causal=True,
        enable_v07_falsification_click=True,
    )
    ag_rq.lh_model = stub
    ag_rq.lh_tokenizer = tok
    ag_rq.gemma4_shell = SimpleNamespace(d_model=512)
    ag_rq.system2_bridge = Arc3System2Bridge(
        lh_model=stub,
        tokenizer=tok,
        processor=proc,
        enable_dsl_generation=True,
        system2_mode="multimodal",
        system2_policy="retrodiction_compiler",
        goal_dsl_mode=True,
    )
    ag_rq.system2_bridge.verified_goal_rules = [r_bad]
    ag_rq.v05_vlm_goal_heuristic = compile_executable_goal_heuristic([r_bad])
    ag_rq._v05_vlm_init_scale = 4.0
    ag_rq.current_game_id = "synthetic_requery"
    ag_rq.current_level = 1
    ag_rq.level_step_count = 12
    ag_rq.v05_stall_active = True

    f_before_m = np.zeros((64, 64), dtype=np.int32)
    f_before_m[10:12, 10:12] = 5
    f_before_m[30:32, 30:32] = 9
    f_after_m = f_before_m.copy()
    f_after_m[10:12, 10:12] = 0  # color 5 cleared -> VLM mirage strike!
    h_prev_m = ag_rq.world_model.register_state(f_before_m, step_idx=11)
    ag_rq.prev_frame_2d = f_before_m.copy()
    ag_rq.prev_state_hash = h_prev_m
    ag_rq.prev_action_key = 4

    obs_rq = SimpleNamespace(
        frame=[f_after_m],
        available_actions=[1, 2, 3, 4],
        levels_completed=1,
        state="NOT_FINISHED",
        game_id="synthetic_requery",
    )
    ag_rq.choose_action([], obs_rq)
    assert ag_rq.v07_mirage_strikes_recorded >= 1
    assert ag_rq.get_v07_diagnostics()["mirage_vlm_requeries"] == 1
    assert stub.generate_calls == 1
    assert "FALSIFIED:" in tok.last_prompt and "@goal_clear(color=5)" in tok.last_prompt

    # Calling a second step on the same level MUST NOT exceed 1 mirage re-query/level
    ag_rq.choose_action([], obs_rq)
    assert ag_rq.get_v07_diagnostics()["mirage_vlm_requeries"] == 1

    # --- 4. BFS frontier & pure-click A* exclusion of falsified_mirage_states ---
    f_cur = np.zeros((64, 64), dtype=np.int32)
    f_cur[10:14, 10:14] = 2
    f_cur[10:12, 30:32] = 5
    f_cur[30:32, 30:32] = 9

    f_mir_node = f_cur.copy()
    f_mir_node[10:12, 30:32] = 0
    f_mir_node[30:32, 30:32] = 0  # looks like h=0.0, but banned in falsified_mirage_states!

    f_good_node = f_cur.copy()
    f_good_node[10:12, 30:32] = 0  # partial real progress (h=0.5), NOT banned!

    ag_bfs = DarkSnailArc3Agent(
        max_actions=60,
        seed=0,
        enable_v05_stall_solver=True,
        enable_v06_macro_causal=True,
        enable_v07_falsification_click=True,
    )
    ag_bfs.current_game_id = "synthetic_bfs_excl"
    ag_bfs.current_level = 1
    ag_bfs.level_step_count = 40
    ag_bfs.v05_stall_active = True
    assert ag_bfs.v05_goal_distiller is not None
    ag_bfs.world_model.relational_dreamer.ego_colors = {2}
    ag_bfs.v05_goal_distiller.record_level_win(f_cur, f_cur, 4, f_mir_node, level_idx=1, ego_colors={2})
    ag_bfs.v05_goal_distiller.reset_level_reference(f_cur, ego_colors={2})
    h_cur = ag_bfs.world_model.register_state(f_cur, step_idx=0)
    h_mir = ag_bfs.world_model.register_state(f_mir_node, step_idx=1)
    h_good = ag_bfs.world_model.register_state(f_good_node, step_idx=2)
    # Seed distiller baseline observation on f_cur & f_mir_node so h_good scores < 1.0 cleanly!
    ag_bfs.v05_goal_distiller.score_goal_distance(f_cur, state_hash=h_cur, ego_colors={2}, observe=True)
    ag_bfs.v05_goal_distiller.score_goal_distance(f_mir_node, state_hash=h_mir, ego_colors={2}, observe=True)
    ag_bfs.world_model.out_edges[h_cur] = {1: h_cur, 2: h_cur, 3: h_mir, 4: h_good}
    ag_bfs.world_model.self_loops[h_cur] = {1, 2}
    ag_bfs.world_model.tried_actions_by_state[h_cur] = {1, 2, 3, 4}  # exhaust h_cur so BFS frontier scoring runs over {h_mir, h_good}!
    # Force pure BFS frontier scoring (bypass beam/option planner) to isolate [P0-2] BFS frontier bonus=0.0 on h_mir!
    ag_bfs.v05_beam_planner.plan_guided_sequence = lambda *a, **k: None  # type: ignore[method-assign]
    if ag_bfs.v06_option_planner is not None:
        ag_bfs.v06_option_planner.plan_macro_sequence = lambda *a, **k: None  # type: ignore[method-assign]
    # Ban h_mir in falsified_mirage_states -> BFS frontier bonus for h_mir drops to 0.0, so agent picks action 4 (h_good)!
    ag_bfs.v05_goal_distiller.falsified_mirage_states.add(h_mir)
    obs_bfs = SimpleNamespace(
        frame=[f_cur],
        available_actions=[1, 2, 3, 4],
        levels_completed=1,
        state="NOT_FINISHED",
        game_id="synthetic_bfs_excl",
    )
    act_bfs = int(getattr(ag_bfs.choose_action([], obs_bfs), "value", 0))
    assert act_bfs == 4, f"BFS frontier failed to exclude falsified mirage state (picked action {act_bfs} instead of 4)!"

    # Also verify pure-click A* excludes h_mir when planning toward lower-H frontier nodes!
    ag_pc_a = DarkSnailArc3Agent(
        max_actions=60,
        seed=0,
        enable_v05_stall_solver=True,
        enable_v06_macro_causal=True,
        enable_v07_falsification_click=True,
    )
    ag_pc_a.current_game_id = "synthetic_pc_astar_excl"
    ag_pc_a.current_level = 1
    ag_pc_a.level_step_count = 40
    ag_pc_a.v05_stall_active = True
    ag_pc_a._v05_best_h_seen = 0.0
    assert ag_pc_a.v05_goal_distiller is not None
    ag_pc_a.world_model.relational_dreamer.ego_colors = {2}
    ag_pc_a.v05_goal_distiller.record_level_win(f_cur, f_cur, (6, 31, 11), f_mir_node, level_idx=1, ego_colors={2})
    ag_pc_a.v05_goal_distiller.reset_level_reference(f_cur, ego_colors={2})
    ag_pc_a.v05_goal_distiller.score_goal_distance(f_cur, state_hash="init_pc", observe=True)
    ag_pc_a.v05_goal_distiller.score_goal_distance(f_mir_node, state_hash="win_pc", observe=True)
    h_pc_cur = ag_pc_a.world_model.register_state(f_cur, step_idx=0)
    h_pc_mir = ag_pc_a.world_model.register_state(f_mir_node, step_idx=1)
    h_pc_good = ag_pc_a.world_model.register_state(f_good_node, step_idx=2)
    ak_mir = (6, 31, 11)
    ak_good = (6, 31, 31)
    ag_pc_a.world_model.out_edges[h_pc_cur] = {ak_mir: h_pc_mir, ak_good: h_pc_good}
    ag_pc_a.v05_goal_distiller.falsified_mirage_states.add(h_pc_mir)
    obs_pc_a = SimpleNamespace(
        frame=[f_cur],
        available_actions=[6],
        levels_completed=1,
        state="NOT_FINISHED",
        game_id="synthetic_pc_astar_excl",
    )
    chosen_pc = ag_pc_a.choose_action([], obs_pc_a)
    chosen_xy = (getattr(chosen_pc, "x", None), getattr(chosen_pc, "y", None))
    assert chosen_xy != (31, 11), f"Pure-click A* selected banned mirage click {chosen_xy}!"


def test_v07_p1_1_mirage_step_order_does_not_poison_best_h_seen():
    f_init = np.zeros((64, 64), dtype=np.int32)
    f_init[10:12, 10:12] = 5  # sole target (4 px)
    f_prev = np.zeros((64, 64), dtype=np.int32)
    f_prev[10:11, 10:12] = 5  # 2 px (h = 0.5)
    f_mirage = np.zeros((64, 64), dtype=np.int32)  # 0 px (h_raw = 0.0 mirage!)

    ag = DarkSnailArc3Agent(
        max_actions=60,
        seed=0,
        enable_v05_stall_solver=True,
        enable_v06_macro_causal=True,
        enable_v07_falsification_click=True,
    )
    ag.current_game_id = "synthetic_p1_1"
    ag.current_level = 1
    ag.level_step_count = 100
    ag.v05_stall_active = True
    assert ag.v05_goal_distiller is not None
    ag.v05_goal_distiller.record_level_win(f_init, f_prev, 4, f_mirage, level_idx=1)
    ag.v05_goal_distiller.reset_level_reference(f_init)
    ag.v05_goal_distiller.score_goal_distance(f_init, state_hash="init_h", observe=True)

    h_prev = ag.world_model.register_state(f_prev, step_idx=99)
    ag.prev_frame_2d = f_prev.copy()
    ag.prev_state_hash = h_prev
    ag.prev_action_key = 4
    ag._v05_best_h_seen = 0.5
    ag._v05_steps_since_best_h = 70

    obs = SimpleNamespace(
        frame=[f_mirage],
        available_actions=[1, 2, 3, 4],
        levels_completed=1,
        state="NOT_FINISHED",
        game_id="synthetic_p1_1",
    )
    ag.choose_action([], obs)
    assert ag.v07_mirage_strikes_recorded >= 1
    # [P1-1] Stepping into a mirage MUST NOT latch _v05_best_h_seen=0.0 or reset _v05_steps_since_best_h=0!
    assert ag._v05_best_h_seen >= 0.49, f"Mirage poisoned _v05_best_h_seen to {ag._v05_best_h_seen}!"
    assert ag._v05_steps_since_best_h >= 71, f"Mirage reset _v05_steps_since_best_h to {ag._v05_steps_since_best_h}!"


def test_v07_p1_2_single_block_tile_toggle_and_bg_playfield_click_laws():
    # --- 1. Touching aligned single-block tile toggle (len(blocks)==1, 4x4 tiles at origin (2, 2)) ---
    d_single = ComponentClickDreamer()
    g0 = np.zeros((32, 32), dtype=np.int32)
    # 3x3 grid of touching 4x4 tiles (rows 2..13, cols 2..13) all color 4 -> merged 12x12 under 4-CC!
    g0[2:14, 2:14] = 4

    def _toggle_tile(fr: np.ndarray, tr: int, tc: int) -> np.ndarray:
        out = fr.copy()
        ys = slice(2 + tr * 4, 2 + (tr + 1) * 4)
        xs = slice(2 + tc * 4, 2 + (tc + 1) * 4)
        out[ys, xs] = 9 if int(out[ys, xs][0, 0]) == 4 else 4
        return out

    g1 = _toggle_tile(g0, 0, 0)  # tile (0,0): 4 -> 9
    g2 = _toggle_tile(g1, 0, 0)  # tile (0,0): 9 -> 4 (observes both directions!)
    g3 = _toggle_tile(g2, 1, 2)  # tile (1,2): 4 -> 9
    d_single.observe_click(g0, 3, 3, g1)
    d_single.observe_click(g1, 3, 3, g2)
    d_single.observe_click(g2, 11, 7, g3)
    assert d_single.is_verified_for_game(), "Failed to induce aligned touching single-block tile toggle!"
    assert "stencil_toggle" in d_single.get_diagnostics()["click_law_kinds"]
    # Predict unclicked tile (2, 1) -> rows 10..13, cols 6..9
    pred_tile = d_single.predict_click(g3, 7, 11)
    assert pred_tile is not None and np.array_equal(pred_tile, _toggle_tile(g3, 2, 1))

    # --- 2. (1, 1) pixel toggle including cb == bg <-> ca != bg within playfield_bbox ---
    d_bg = ComponentClickDreamer()
    b0 = np.zeros((32, 32), dtype=np.int32)
    # Static frame defining playfield around rows 8..16, cols 8..16
    b0[7, 7:18] = 8
    b0[17, 7:18] = 8
    b0[7:18, 7] = 8
    b0[7:18, 17] = 8

    b1 = b0.copy()
    b1[10, 10] = 5  # bg (0) -> 5
    b2 = b1.copy()
    b2[10, 10] = 0  # 5 -> bg (0)
    b3 = b2.copy()
    b3[14, 14] = 5  # bg (0) -> 5
    d_bg.observe_click(b0, 10, 10, b1)
    d_bg.observe_click(b1, 10, 10, b2)
    d_bg.observe_click(b2, 14, 14, b3)
    assert d_bg.is_verified_for_game(), "Failed to induce (1,1) bg <-> non-bg pixel toggle!"
    # Predict unclicked bg pixel (12, 12) INSIDE playfield_bbox -> toggles 0 -> 5!
    pred_in = d_bg.predict_click(b3, 12, 12)
    exp_in = b3.copy()
    exp_in[12, 12] = 5
    assert pred_in is not None and np.array_equal(pred_in, exp_in)
    # Click OUTSIDE playfield_bbox (e.g. (2, 2)) returns None!
    assert d_bg.predict_click(b3, 2, 2) is None

