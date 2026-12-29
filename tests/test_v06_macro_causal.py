"""
Unit, Invariant, Integration & Zero-Leakage Audit Suite for DarkSnail v0.6.0
(Option-Level Macro-Causal Planning, S_16 Color-Role Abstraction, Topological HUD,
Causal Subgoal Synthesis, Cross-Level Goal Carryover & Adaptive Saturation Trigger).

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

from darksnail.arc3 import DarkSnailArc3Agent, TemporalClockContentSplitter
from darksnail.arc3_system2 import (
    GOAL_DSL_KINDS,
    GOAL_DSL_SYSTEM_PROMPT,
    VALID_GOAL_ROLES,
    Arc3System2Bridge,
    DSLRule,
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
from darksnail.goal_distiller_v5 import (
    COLOR_ROLE_NAMES,
    ActionEquivalencePruner,
    CrossLevelRelationalGoalDistiller,
    CrossResetPrefixTabu,
    StallGuidedBeamPlanner,
    extract_color_roles,
    extract_relational_grid_summary,
    format_topological_hud,
)
from darksnail.jepa_sidecar import SphericalForkJEPASidecar, hash_grid_fast
from darksnail.macro_options_v6 import (
    CausalSubgoal,
    CausalSubgoalStack,
    MacroOption,
    MacroOptionCompiler,
    OptionLevelBeamPlanner,
)
from darksnail.synthetic_pomdp_curriculum import (
    GOAL_MECHANIC_FAMILIES,
    build_balanced_val_batches,
    episodes_to_candidates,
    generate_goal_dsl_curriculum,
)
from scripts.evaluate_darksnail_arc3 import PUBLIC_25_GAME_IDS, build_arg_parser

REPO_ROOT = Path(__file__).resolve().parent.parent


# ============================================================================
# Shared Lightweight Helpers / Mocks
# ============================================================================


class _V06Tok:
    pad_token_id = 0
    eos_token_id = 1
    chat_template = "dummy-chat"

    def __init__(self) -> None:
        self._vocab: Dict[str, int] = {"<pad>": 0, "<eos>": 1, "<bos>": 2}
        self._inv: Dict[int, str] = {v: k for k, v in self._vocab.items()}
        self.last_messages: Optional[List[Dict[str, Any]]] = None
        self.last_enable_thinking: Optional[bool] = None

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

    def apply_chat_template(
        self,
        messages: List[Dict[str, Any]],
        tokenize: bool = False,
        add_generation_prompt: bool = True,
        enable_thinking: bool = True,
        **kwargs: Any,
    ) -> str:
        self.last_messages = messages
        self.last_enable_thinking = enable_thinking
        chunks: List[str] = []
        for m in messages:
            content = m.get("content", "")
            if isinstance(content, list):
                for item in content:
                    if isinstance(item, dict) and item.get("type") == "text":
                        chunks.append(str(item.get("text", "")))
            else:
                chunks.append(str(content))
        return "\n".join(chunks)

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


class _V06Processor:
    def __init__(self, tok: _V06Tok) -> None:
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


class _V06VLMStub(nn.Module):
    def __init__(self, tok: _V06Tok, generated_text: str) -> None:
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


# ============================================================================
# Section 1: extract_color_roles & format_topological_hud (+ 4-Corner Frame Pins)
# ============================================================================


def test_v06_color_roles_and_topological_hud_with_4corner_frame_pins():
    grid = np.zeros((64, 64), dtype=np.int32)
    # Ego: 4x4 block (16 px, beta_0 = 1)
    grid[8:12, 8:12] = 2
    # 4-corner 1x1 frame pins (4 px total, beta_0 = 4, union bbox = (10, 20, 29, 39)!)
    grid[10, 20] = 9
    grid[10, 39] = 9
    grid[29, 20] = 9
    grid[29, 39] = 9
    # Movable non-ego block (2x3 = 6 px, beta_0 = 1)
    grid[14:16, 22:25] = 4
    # Multi-component larger fragments (2 components, 8 px total)
    grid[40:42, 10:12] = 6
    grid[40:42, 20:22] = 6
    # Static larger wall (60 px)
    grid[50:53, 10:30] = 8

    summary = extract_relational_grid_summary(grid)
    assert summary.comp_counts[9] == 4
    assert summary.color_counts[9] == 4
    assert summary.color_bboxes[9] == (10, 20, 29, 39)

    roles = extract_color_roles(summary, ego_colors={2}, moved_colors={2, 4})
    assert set(roles.keys()) == set(COLOR_ROLE_NAMES)
    assert roles["ego"] == 2
    assert roles["rarest_non_ego"] == 9  # 4 px is rarest non-ego
    assert roles["immobile_target"] == 9  # 4 px static non-ego
    assert roles["movable_non_ego"] == 4  # moved non-ego
    assert roles["multi_component"] == 9  # highest beta_0 = 4 among non-ego
    assert roles["matched_pair_minor"] == 4  # movable_non_ego (6 px) paired with nearest larger (6: 8 px)
    assert roles["matched_pair_major"] == 6

    hud = format_topological_hud(grid, ego_colors={2}, moved_colors={2, 4}, max_colors=6)
    lines = hud.splitlines()
    assert len(lines) == 3
    assert lines[0].startswith("TOPO:")
    assert lines[1].startswith("GAPS:")
    assert lines[2].startswith("ROLES:")
    # Verify exact 4-corner frame pin union bbox & beta_0 appear in TOPO line
    assert "c9 b0_4 px_4 bb_10_20_29_39" in lines[0]
    # Verify pairwise Chebyshev gaps are reported
    assert "=" in lines[1] and "none" not in lines[1]
    assert "ego=c2" in lines[2] and "rarest_non_ego=c9" in lines[2]
    # Strict <= 70 token HUD budget
    hud_tokens = len(hud.split())
    assert hud_tokens <= 70, f"Topological HUD exceeded 70 tokens: {hud_tokens}"

    # Verify briefing injection stays strictly < 380 tokens
    obs = [ObservedTransition("s0", 4, "s1", prev_frame=grid, next_frame=grid)]
    briefing = build_measured_guessed_briefing(
        state_summary={"level": 2, "step": 250, "state_hash": "s1", "e_target": 0.42},
        recent_transitions=obs,
        invariants={"conserved_colors": [8], "changed_colors": {2: 0}},
        candidate_actions=[(0.7, 4, None), (0.3, 2, None)],
        max_tokens=380,
        extended_dsl=True,
        prior_win_summaries=[{"level": 1, "cleared_colors": [9], "contact_pairs": [(2, 4)]}],
        goal_dsl_mode=True,
        grid_nope=grid,
    )
    assert "TOPO:" in briefing and "GAPS:" in briefing and "ROLES:" in briefing
    assert len(briefing.split()) <= 380, f"Briefing exceeded 380 tokens: {len(briefing.split())}"


# ============================================================================
# Section 2: Role-Parameterized @goal_* Parsing, S16 Invariance & Carryover
# ============================================================================


def test_v06_role_goal_parsing_and_s16_palette_permutation_invariance():
    role_dsl_text = (
        "@goal_clear(role=rarest_non_ego)\n"
        "@goal_contact(role_a=ego, role_b=immobile_target)\n"
        "@goal_match_color_count(role_a=matched_pair_minor, role_b=matched_pair_major)\n"
        "@goal_merge(role=multi_component)\n"
        "@goal_align_bbox(role_a=movable_non_ego, role_b=immobile_target)\n"
        "@goal_sequence(first_role=rarest_non_ego, then_role=immobile_target)\n"
        "@goal_match_pattern(role_a=matched_pair_minor, role_b=matched_pair_major)\n"
        "@goal_uniform_color(role=immobile_target)\n"
    )
    rules = parse_dsl_hypotheses(role_dsl_text)
    assert {r.kind for r in rules} == set(GOAL_DSL_KINDS)
    by_kind = {r.kind: r for r in rules}
    assert GOAL_DSL_SYSTEM_PROMPT.find("role") != -1
    assert set(VALID_GOAL_ROLES) == set(COLOR_ROLE_NAMES)

    # Construct a rich grid with unambiguous, distinct roles for all 6 predicates
    g = np.zeros((64, 64), dtype=np.int32)
    g[8:12, 8:12] = 2  # ego (16 px)
    g[12:14, 30:32] = 5  # rarest_non_ego & movable_non_ego & matched_pair_minor (4 px, moved)
    g[20:22, 20:23] = 3  # immobile_target & matched_pair_major (6 px, static)
    g[30:32, 30:35] = 7  # larger static block (10 px)
    g[44:46, 10:12] = 10  # multi_component (2 components, 8 px)
    g[44:46, 20:22] = 10

    # Non-trivial S16 bijection fixing bg=0 and permuting all 15 non-bg colors
    perm = [0, 15, 11, 14, 13, 9, 12, 6, 4, 8, 3, 2, 1, 7, 5, 10]
    assert sorted(perm) == list(range(16))
    g_perm = _permute_grid_s16(g, perm)

    ego_orig = {2}
    moved_orig = {2, 5}
    ego_perm = {perm[c] for c in ego_orig}
    moved_perm = {perm[c] for c in moved_orig}

    # Verify BIT-IDENTICAL eval_goal_predicate_distance after permuting colors and re-binding roles
    for kind in GOAL_DSL_KINDS:
        rule = by_kind[kind]
        resolved_orig = resolve_goal_rule_colors(rule, g, ego_colors=ego_orig, moved_colors=moved_orig)
        resolved_perm = resolve_goal_rule_colors(rule, g_perm, ego_colors=ego_perm, moved_colors=moved_perm)
        assert resolved_orig is not None, f"Failed to resolve {kind} on original grid"
        assert resolved_perm is not None, f"Failed to resolve {kind} on permuted grid"

        d_orig = eval_goal_predicate_distance(
            resolved_orig, g, ego_colors=ego_orig, moved_colors=moved_orig
        )
        d_perm = eval_goal_predicate_distance(
            resolved_perm, g_perm, ego_colors=ego_perm, moved_colors=moved_perm
        )
        assert d_orig == d_perm, f"S16 invariance broken for {kind}: orig={d_orig}, perm={d_perm}"

        # Direct role-rule evaluation must also be bit-identical
        d_role_orig = eval_goal_predicate_distance(
            rule, g, ego_colors=ego_orig, moved_colors=moved_orig, reference_grid=g
        )
        d_role_perm = eval_goal_predicate_distance(
            rule, g_perm, ego_colors=ego_perm, moved_colors=moved_perm, reference_grid=g_perm
        )
        assert d_role_orig == d_role_perm == d_orig

    # Verify CrossLevelRelationalGoalDistiller S16 role-invariant transfer across palette shift
    f_l1_init = np.zeros((64, 64), dtype=np.int32)
    f_l1_init[10:14, 10:14] = 2  # ego (16 px)
    f_l1_init[10:12, 30:32] = 5  # rarest_non_ego (4 px)
    f_l1_init[50:54, 10:30] = 8  # static wall (80 px)
    f_l1_win = f_l1_init.copy()
    f_l1_win[10:14, 10:14] = 0
    f_l1_win[10:14, 28:32] = 2  # color 5 eliminated!

    distiller = CrossLevelRelationalGoalDistiller()
    preds = distiller.record_level_win(
        f_l1_init, f_l1_init, 4, f_l1_win, level_idx=1, ego_colors={2}
    )
    assert any(p.kind.startswith("role_") for p in preds), f"Expected role_* predicate, got {[p.kind for p in preds]}"

    # Level 2 shifts ALL non-bg colors (2 -> 11, 5 -> 14, 8 -> 4)
    f_l2_init = _permute_grid_s16(f_l1_init, perm)
    f_l2_win = _permute_grid_s16(f_l1_win, perm)
    distiller.reset_level_reference(f_l2_init, ego_colors={perm[2]})
    h_l2_init = distiller.score_goal_distance(f_l2_init, ego_colors={perm[2]})
    h_l2_win = distiller.score_goal_distance(f_l2_win, ego_colors={perm[2]})
    assert h_l2_init > h_l2_win == 0.0
    assert perm[5] in distiller.get_target_colors(f_l2_init, ego_colors={perm[2]})


def test_v06_carried_goal_rules_zero_vlm_call_cross_level_revalidation():
    # Level 1: ego=2 moves right to contact immobile_target=5
    f1_init = np.zeros((64, 64), dtype=np.int32)
    f1_init[10:14, 10:14] = 2
    f1_init[10:12, 30:32] = 5
    f1_init[50:54, 10:30] = 8

    f1_mid = f1_init.copy()
    f1_mid[10:14, 10:14] = 0
    f1_mid[10:14, 20:24] = 2

    f1_win = f1_init.copy()
    f1_win[10:14, 10:14] = 0
    f1_win[10:14, 26:30] = 2

    obs_l1 = [ObservedTransition("l1_s0", 4, "l1_s1", prev_frame=f1_init, next_frame=f1_mid)]
    prior_wins = [{"init_frame": f1_init, "win_frame": f1_win}]

    # Verify abstract_goal_rule_to_roles maps concrete colors -> roles cleanly
    concrete_r = parse_dsl_hypotheses("@goal_contact(color_a=2, color_b=5)")[0]
    role_r = abstract_goal_rule_to_roles(concrete_r, f1_init, ego_colors={2})
    assert role_r is not None and role_r.kind == "goal_contact"
    assert role_r.params.get("role_a") == "ego"
    assert role_r.params.get("role_b") in ("rarest_non_ego", "immobile_target")

    # Verify role-parameterized rule passes verify_goal_predicate and rejects invalid role
    ok_role, acc_role, _ = verify_goal_predicate(
        role_r, obs_l1, prior_win_transitions=prior_wins, ego_colors={2}
    )
    assert ok_role is True and acc_role >= 0.99
    bad_role = parse_dsl_hypotheses("@goal_clear(role=multi_component)")[0]
    ok_bad, _, _ = verify_goal_predicate(bad_role, obs_l1, prior_win_transitions=prior_wins, ego_colors={2})
    assert ok_bad is False

    # Run Level 1 deliberation (1 VLM call)
    tok = _V06Tok()
    proc = _V06Processor(tok)
    stub = _V06VLMStub(tok, "@goal_contact(color_a=2, color_b=5)\n")
    bridge = Arc3System2Bridge(
        lh_model=stub,
        tokenizer=tok,
        processor=proc,
        enable_dsl_generation=True,
        system2_mode="multimodal",
        system2_policy="retrodiction_compiler",
        goal_dsl_mode=True,
    )
    res_l1 = bridge.deliberate(
        grid_64x64=f1_mid,
        candidate_actions=[(0.8, 4, None)],
        state_summary={"level": 1, "step": 10, "state_hash": "l1_s1"},
        recent_transitions=obs_l1,
        prior_win_transitions=prior_wins,
        goal_dsl_mode=True,
    )
    assert stub.generate_calls == 1
    assert len(res_l1.verified_goal_rules) == 1

    # Level transition promotes BOTH concrete and role-abstracted copies into carried_goal_rules
    bridge.reset_level_state(prev_win_frame=f1_init, ego_colors={2})
    assert bridge.get_verified_goal_rules() == []
    carried = bridge.get_carried_goal_rules()
    assert len(carried) >= 2  # original + role-abstracted

    # Level 2 shifts palette completely (2 -> 11, 5 -> 14, 8 -> 4)
    perm = [0, 15, 11, 13, 12, 14, 9, 6, 4, 8, 3, 2, 1, 7, 5, 10]
    f2_init = _permute_grid_s16(f1_init, perm)
    f2_mid = _permute_grid_s16(f1_mid, perm)
    f2_win = _permute_grid_s16(f1_win, perm)
    obs_l2 = [ObservedTransition("l2_s0", 4, "l2_s1", prev_frame=f2_init, next_frame=f2_mid)]

    # Revalidate carried goals with ZERO VLM calls!
    reactivated = bridge.revalidate_carried_goals(
        f2_init,
        obs_l2,
        prior_win_transitions=prior_wins,
        ego_colors={11},
    )
    assert stub.generate_calls == 1  # Strictly 0 VLM calls!
    assert len(reactivated) >= 1
    h_l2 = compile_executable_goal_heuristic(bridge.get_verified_goal_rules())
    assert callable(h_l2)
    assert h_l2(f2_init) > h_l2(f2_mid) > h_l2(f2_win) == 0.0

    # Game reset MUST clear carried_goal_rules so goals never leak across games
    bridge.reset_game_state()
    assert bridge.get_carried_goal_rules() == []
    assert bridge.get_verified_goal_rules() == []


# ============================================================================
# Section 3: MacroOptionCompiler + OptionLevelBeamPlanner
# ============================================================================


def test_v06_macro_planner_solves_15step_wall_detour_where_primitive_depth6_fails():
    # Ego (4x4 color 2) at (24, 16), Target (4x4 color 5) at (24, 28)
    # Vertical color-8 wall at cols 20..23 spanning rows 4..55 forces a long U-detour:
    # UP 6 steps (y=24 -> 0), RIGHT 3 steps (x=16 -> 28), DOWN 6 steps (y=0 -> 24) => 15 steps!
    f0 = np.zeros((64, 64), dtype=np.int32)
    f0[4:56, 20:24] = 8  # blocking vertical wall (open passage only at rows 0..3)
    f0[24:28, 16:20] = 2  # ego
    f0[24:28, 28:32] = 5  # collectible target

    f_win = f0.copy()
    f_win[24:28, 16:20] = 0
    f_win[24:28, 28:32] = 2  # ego replaces target color 5

    def _predict_corridor(fr: np.ndarray, ak: Any) -> Optional[np.ndarray]:
        if ak not in (1, 2, 3, 4):
            return None
        ys, xs = np.nonzero(fr == 2)
        if ys.size == 0:
            return None
        y0, x0 = int(ys.min()), int(xs.min())
        dy, dx = {1: (-4, 0), 2: (4, 0), 3: (0, -4), 4: (0, 4)}[int(ak)]
        ny, nx = y0 + dy, x0 + dx
        if not (0 <= ny <= 60 and 0 <= nx <= 60):
            return fr.copy()
        if np.any(fr[ny : ny + 4, nx : nx + 4] == 8):
            return fr.copy()  # blocked by wall
        nxt = fr.copy()
        nxt[fr == 2] = 0
        nxt[ny : ny + 4, nx : nx + 4] = 2  # overwrites target color 5 on contact
        return nxt

    distiller = CrossLevelRelationalGoalDistiller()
    distiller.record_level_win(f0, f0, 2, f_win, level_idx=1, ego_colors={2})
    distiller.reset_level_reference(f0, ego_colors={2})

    tabu = CrossResetPrefixTabu()

    # Primitive depth-6 StallGuidedBeamPlanner MUST FAIL on this 15-step wall-detour
    # because every detour step moves UP (increasing Chebyshev distance away from target first!)
    prim_planner = StallGuidedBeamPlanner(distiller, tabu, max_depth=6, beam_width=12)
    prim_seq = prim_planner.plan_guided_sequence(
        f0, hash_grid_fast(f0), [1, 2, 3, 4], _predict_corridor, min_improvement=0.04
    )
    assert prim_seq is None, f"Primitive depth-6 unexpectedly solved 15-step detour: {prim_seq}"

    # OptionLevelBeamPlanner solves the 15-step wall-detour in <= 3 macro steps!
    wm = SimpleNamespace(
        relational_dreamer=SimpleNamespace(
            ego_colors={2},
            wall_colors={8},
            collectible_colors={5},
            kinematic_generators={1: (-4, 0, False), 2: (4, 0, False), 3: (0, -4, False), 4: (0, 4, False)},
        ),
        predict_action_outcome=_predict_corridor,
        out_edges={},
        game_over_actions={},
    )
    opt_planner = OptionLevelBeamPlanner(
        distiller, tabu, max_macro_depth=3, beam_width=8, max_primitive_len=32, time_budget_ms=50.0
    )
    res = opt_planner.plan_macro_sequence(
        f0,
        hash_grid_fast(f0),
        [1, 2, 3, 4],
        wm,
        _predict_corridor,
        min_improvement=0.04,
        target_colors={5},
    )
    assert res is not None, "OptionLevelBeamPlanner failed to solve 15-step wall-detour!"
    seq, diag = res
    assert diag["macro_depth_used"] <= 3
    assert len(seq) >= 15
    assert "nav_to_contact" in diag["macro_kinds_used"]

    # Roll out the returned primitive sequence and confirm exact win (H_goal == 0.0)!
    cur = f0
    for ak in seq:
        nxt = _predict_corridor(cur, ak)
        assert nxt is not None
        cur = nxt
    assert distiller.score_goal_distance(cur, ego_colors={2}) == 0.0


def test_v06_pure_click_cyclic_lut_board_and_tropical_latch_macros():
    # --- Part A: Pure-click cyclic 3-state LUT board (toggle_orbit_rep + click_causal_slot) ---
    f0 = np.zeros((64, 64), dtype=np.int32)
    f0[10:16, 10:16] = 3  # cyclic pad (3 -> 6 -> 9 -> 3)
    f0[10:16, 30:36] = 3  # symmetric decoy pad (same D4 orbit)
    f0[40:46, 40:46] = 9  # reference color-9 block (goal: match count of color 9 or clear 3)
    f_win = f0.copy()
    f_win[10:16, 10:16] = 9  # requires 2 clicks on (6, 12, 12)!

    ak_pad = (6, 12, 12)
    ak_decoy = (6, 32, 12)
    lut_cycle = {3: 6, 6: 9, 9: 3}

    def _predict_click(fr: np.ndarray, ak: Any) -> Optional[np.ndarray]:
        if ak == ak_pad:
            nxt = fr.copy()
            c = int(fr[12, 12])
            nxt[10:16, 10:16] = lut_cycle.get(c, c)
            return nxt
        if ak == ak_decoy:
            nxt = fr.copy()
            c = int(fr[12, 32])
            nxt[10:16, 30:36] = lut_cycle.get(c, c)
            return nxt
        return None

    wm_click = SimpleNamespace(
        learned_operators={
            ak_pad: {"type": "color_permutation", "lut": lut_cycle, "bbox": (10, 16, 10, 16)},
        },
        predict_action_outcome=_predict_click,
        out_edges={},
        game_over_actions={},
    )
    compiler = MacroOptionCompiler()
    pruner = ActionEquivalencePruner()
    click_opts = compiler.compile_click_orbit_options(
        f0,
        hash_grid_fast(f0),
        [6],
        wm_click,
        action_pruner=pruner,
        scored_click_candidates=[(0.8, ak_pad, None), (0.8, ak_decoy, None)],
        priority_bbox=(10, 10, 15, 15),
        predict_fn=_predict_click,
    )
    kinds = {o.kind for o in click_opts}
    assert "click_causal_slot" in kinds
    assert "toggle_orbit_rep" in kinds
    assert any(o.kind == "toggle_orbit_rep" and o.actions == (ak_pad, ak_pad) for o in click_opts)

    # --- Part B: TropicalStateLatchSheaf multi-step latch_transition macro ---
    f_locked = np.zeros((64, 64), dtype=np.int32)
    f_locked[10:14, 10:14] = 2
    f_locked[10:14, 30:34] = 5  # target color 5 still present while locked

    f_unlocked = np.zeros((64, 64), dtype=np.int32)
    f_unlocked[10:14, 10:14] = 2  # target color 5 eliminated once latch transitions!

    h_locked = hash_grid_fast(f_locked)
    h_unlocked = hash_grid_fast(f_unlocked)

    class _StubTropicalSheaf:
        def __init__(self) -> None:
            self.node_to_idx = {
                (h_locked, "latch_0"): 0,
                (h_unlocked, "latch_1"): 1,
            }

        def shortest_action_sequence(
            self, src: Tuple[str, str], dst: Tuple[str, str]
        ) -> Optional[List[int]]:
            if src == (h_locked, "latch_0") and dst == (h_unlocked, "latch_1"):
                return [4, 4, 2, 5]
            return None

        def get_unlocked_colors(self, latch_state: Any = None) -> Set[int]:
            return {8} if latch_state == "latch_1" else set()

    wm_latch = SimpleNamespace(
        tropical_sheaf=_StubTropicalSheaf(),
        state_frames={h_locked: f_locked, h_unlocked: f_unlocked},
        get_nope_frame=lambda h: {h_locked: f_locked, h_unlocked: f_unlocked}.get(h),
        out_edges={},
        game_over_actions={},
    )
    latch_opts = compiler.compile_latch_transition_options(h_locked, wm_latch)
    assert len(latch_opts) == 1
    assert latch_opts[0].kind == "latch_transition"
    assert latch_opts[0].actions == (4, 4, 2, 5)
    assert latch_opts[0].predicted_end_hash == h_unlocked

    # OptionLevelBeamPlanner selects the latch_transition macro directly!
    dist_l = CrossLevelRelationalGoalDistiller()
    dist_l.record_level_win(f_locked, f_locked, 5, f_unlocked, level_idx=1, ego_colors={2})
    dist_l.reset_level_reference(f_locked, ego_colors={2})
    planner_l = OptionLevelBeamPlanner(dist_l, CrossResetPrefixTabu(), max_macro_depth=2, time_budget_ms=50.0)
    plan_l = planner_l.plan_macro_sequence(
        f_locked, h_locked, [1, 2, 3, 4, 5], wm_latch, lambda f, a: None, min_improvement=0.05
    )
    assert plan_l is not None
    seq_l, diag_l = plan_l
    assert seq_l == [4, 4, 2, 5]
    assert "latch_transition" in diag_l["macro_kinds_used"]


def test_v06_jepa_rollout_lookahead_actively_wired_no_dead_code():
    f0 = np.zeros((64, 64), dtype=np.int32)
    f0[12:16, 12:16] = 2
    f0[12:16, 36:40] = 5
    f_win = f0.copy()
    f_win[12:16, 36:40] = 0

    distiller = CrossLevelRelationalGoalDistiller()
    distiller.record_level_win(f0, f0, 4, f_win, level_idx=1, ego_colors={2})
    distiller.reset_level_reference(f0, ego_colors={2})

    # Spy wrapper over real SphericalForkJEPASidecar proving score_target_slot_rollout is called!
    real_sidecar = SphericalForkJEPASidecar(backbone_mode="online", seed=2026)
    calls = {"target_slot": 0}
    orig_score = real_sidecar.score_target_slot_rollout

    def _spy_score(*args: Any, **kwargs: Any) -> float:
        calls["target_slot"] += 1
        return float(orig_score(*args, **kwargs))

    real_sidecar.score_target_slot_rollout = _spy_score  # type: ignore[method-assign]

    wm_empty = SimpleNamespace(out_edges={}, game_over_actions={})
    planner = OptionLevelBeamPlanner(distiller, CrossResetPrefixTabu(), max_macro_depth=2, time_budget_ms=50.0)
    res = planner.plan_macro_sequence(
        f0,
        hash_grid_fast(f0),
        [1, 2, 3, 4],
        wm_empty,
        lambda f, a: None,  # completely unmodeled symbolic predictor -> triggers JEPA rollout fallback!
        jepa_sidecar=real_sidecar,
        min_improvement=0.05,
    )
    assert calls["target_slot"] >= 4, f"Expected score_target_slot_rollout calls, got {calls}"
    assert planner.last_diagnostics["jepa_rollout_fallbacks_used"] >= 4
    assert res is not None
    seq, diag = res
    assert diag["used_jepa_fallback"] is True and len(seq) == 1

    # Also verify fallback to StallGuidedBeamPlanner.score_jepa_rollout_lookahead when sidecar lacks score_target_slot_rollout
    la_val = planner._base_planner.score_jepa_rollout_lookahead(f0, 4, real_sidecar, horizon=6)
    assert 0.0 <= la_val <= 1.0


# ============================================================================
# Section 4: CausalSubgoalStack + query_upstream_causal_slots
# ============================================================================


def test_v06_causal_subgoal_stack_deceptive_lock_and_key_and_ttl_cooldown_bounds():
    # Deceptive lock-and-key puzzle:
    # - Ego (color 2) at (10..13, 10..13)
    # - Upstream switch (color 7) at (10..13, 24..27)
    # - Intermediate relay (color 9) at (30..33, 24..27)
    # - Locked door target (color 5) at (48..51, 48..51)
    f0 = np.zeros((64, 64), dtype=np.int32)
    f0[10:14, 10:14] = 2  # ego
    f0[10:14, 24:28] = 7  # upstream switch u
    f0[30:34, 24:28] = 9  # intermediate relay r
    f0[48:52, 48:52] = 5  # terminal target door t

    sidecar = SphericalForkJEPASidecar(backbone_mode="online", seed=2026)
    tok = sidecar._get_cached_tokenization(f0, state_hash="s0", update_tracker=True, ego_colors={2})
    slot_by_color = {s.color: s.slot_id for s in tok.slots if s.active}
    assert {2, 7, 9, 5}.issubset(slot_by_color.keys())
    s_u = slot_by_color[7]
    s_r = slot_by_color[9]
    s_t = slot_by_color[5]

    # Seed 2-hop causal chain u -> r -> t plus direct 1-hop u -> t check
    sidecar.causal_influence_matrix.fill(0.0)
    sidecar.causal_influence_matrix[s_u, s_r] = 0.90  # 2-hop: u -> r -> t gives 0.45 * 0.9 * 0.8 = 0.324
    sidecar.causal_influence_matrix[s_r, s_t] = 0.80  # 1-hop: r -> t gives 0.80
    ranked_2hop = sidecar.query_upstream_causal_slots(f0, target_colors={5}, ego_colors={2}, top_k=3)
    ranked_ids = [s.slot_id for _, s in ranked_2hop]
    assert s_r in ranked_ids and s_u in ranked_ids
    assert slot_by_color[2] not in ranked_ids and s_t not in ranked_ids

    # Direct 1-hop switch u -> t clearly dominates
    sidecar.causal_influence_matrix.fill(0.0)
    sidecar.causal_influence_matrix[s_u, s_t] = 0.95
    ranked_1hop = sidecar.query_upstream_causal_slots(f0, target_colors={5}, ego_colors={2}, top_k=3)
    assert len(ranked_1hop) >= 1 and ranked_1hop[0][1].slot_id == s_u

    # Push temporary subgoal on H_goal plateau
    stack = CausalSubgoalStack(max_depth=2, default_ttl=4, cooldown_steps=10)
    sg = stack.maybe_synthesize_on_plateau(
        f0, target_colors={5}, jepa_sidecar=sidecar, ego_colors={2}, step_idx=200, state_hash="s0"
    )
    assert isinstance(sg, CausalSubgoal)
    assert sg.slot_id == s_u and sg.color == 7
    assert stack.subgoals_pushed == 1 and stack.is_active is True

    # Compiled subgoal heuristic decreases as ego moves toward switch slot_u
    h_sg = stack.compile_subgoal_heuristic(ego_colors={2})
    assert callable(h_sg)
    f_closer = f0.copy()
    f_closer[10:14, 10:14] = 0
    f_closer[10:14, 18:22] = 2
    assert h_sg(f0) > h_sg(f_closer)

    # Non-mutating step decrements TTL without popping
    assert stack.step_and_check_pop(f_closer, sidecar, step_idx=201, state_hash="s1") is None
    assert stack.active_subgoal is not None and stack.active_subgoal.ttl_remaining == 3

    # Switch mutates (color 7 -> 12): pops immediately with "achieved" and returns to terminal goal!
    f_mutated = f_closer.copy()
    f_mutated[10:14, 24:28] = 12
    pop_reason = stack.step_and_check_pop(f_mutated, sidecar, step_idx=202, state_hash="s2")
    assert pop_reason == "achieved"
    assert stack.is_active is False
    assert stack.subgoals_achieved == 1
    assert stack.compile_subgoal_heuristic(ego_colors={2}) is None

    # TTL & Cooldown termination bound (no infinite subgoal loops!)
    stack_ttl = CausalSubgoalStack(max_depth=2, default_ttl=3, cooldown_steps=10)
    sg2 = stack_ttl.maybe_synthesize_on_plateau(
        f0, target_colors={5}, jepa_sidecar=sidecar, ego_colors={2}, step_idx=100, state_hash="s0"
    )
    assert sg2 is not None and sg2.slot_id == s_u
    assert stack_ttl.step_and_check_pop(f0, sidecar, step_idx=101, state_hash="s0") is None
    assert stack_ttl.step_and_check_pop(f0, sidecar, step_idx=102, state_hash="s0") is None
    assert stack_ttl.step_and_check_pop(f0, sidecar, step_idx=103, state_hash="s0") == "expired"
    assert stack_ttl.subgoals_expired == 1 and stack_ttl.is_active is False
    assert stack_ttl.cooldown_until[s_u] == 113

    # During cooldown (< 113), slot s_u must NOT be re-pushed
    sg3 = stack_ttl.maybe_synthesize_on_plateau(
        f0, target_colors={5}, jepa_sidecar=sidecar, ego_colors={2}, step_idx=108, state_hash="s0"
    )
    assert sg3 is None or sg3.slot_id != s_u

    # Never bans last init_hash exit in CrossResetPrefixTabu
    tabu = CrossResetPrefixTabu()
    tabu.dead_states.add("trap")
    tabu.propagate_dead_closure({"init": {1: "trap"}, "trap": {}}, {"init": 0, "trap": 0}, init_hash="init")
    assert ("init", 1) not in tabu.closed_edges
    assert tabu.get_tabu_penalty("init", 1, init_hash="init", legal_actions_at_state=[1]) == 0.0


# ============================================================================
# Section 5: Adaptive Saturation Stall Trigger Safety, Diagnostics & CLI Flag
# ============================================================================


def test_v06_adaptive_saturation_stall_trigger_safety_and_cli_flag():
    # 1. Zero global torch RNG leak between v0.5 and v0.6 agent initialization
    torch.manual_seed(2026)
    v05_agent = DarkSnailArc3Agent(
        max_actions=20,
        seed=0,
        enable_v05_stall_solver=True,
        enable_v06_macro_causal=False,
    )
    torch.manual_seed(2026)
    v06_agent = DarkSnailArc3Agent(
        max_actions=20,
        seed=0,
        enable_v05_stall_solver=True,
        enable_v06_macro_causal=True,
    )
    for mod_name in ("cascade", "action_triad"):
        m_5 = getattr(v05_agent.world_model, mod_name)
        m_6 = getattr(v06_agent.world_model, mod_name)
        for (n1, p1), (n2, p2) in zip(m_5.named_parameters(), m_6.named_parameters()):
            assert n1 == n2 and torch.equal(p1, p2), f"RNG leak in {mod_name}.{n1}"

    assert v05_agent.get_v06_diagnostics() == {}
    d6_init = v06_agent.get_v06_diagnostics()
    for key in (
        "macro_plans_triggered",
        "mean_macro_primitive_len",
        "causal_subgoals_pushed",
        "causal_subgoals_achieved",
        "causal_subgoals_expired",
        "carried_goals_revalidated",
        "jepa_rollout_fallbacks_used",
        "adaptive_saturation_triggers",
    ):
        assert key in d6_init

    # 2. Level 0 (current_level == 0) NEVER triggers stall mode even when saturated at step >= 180
    v06_agent.current_level = 0
    for step in range(1, 220):
        v06_agent.level_step_count = step
        v06_agent._record_v06_saturation_step("h_stuck")
        assert v06_agent._update_v05_stall_state([1, 2, 3, 4]) is False

    # 3. Amendment 1: Level 2+ trigger_sat requires resets==0, step>=320, ssp>=160, uniq<=12, dtrop==0
    agent_sat = DarkSnailArc3Agent(
        max_actions=500,
        seed=0,
        enable_v05_stall_solver=True,
        enable_v06_macro_causal=True,
    )
    agent_sat.current_level = 1
    for step in range(1, 320):
        agent_sat.level_step_count = step
        agent_sat.steps_since_progress = step
        agent_sat._record_v06_saturation_step(f"h_{step % 4}")
        assert agent_sat._update_v05_stall_state([1, 2, 3, 4]) is False, (
            f"Adaptive saturation fired prematurely at step {step} < 320!"
        )
    assert agent_sat.v05_stall_active is False

    # Still False if resets > 0 or steps_since_progress < 160
    agent_sat.level_step_count = 320
    agent_sat.v05_level_resets = 1
    agent_sat.steps_since_progress = 160
    agent_sat._record_v06_saturation_step("h_0")
    assert agent_sat._update_v05_stall_state([1, 2, 3, 4]) is False
    agent_sat.v05_level_resets = 0
    agent_sat.steps_since_progress = 159
    assert agent_sat._update_v05_stall_state([1, 2, 3, 4]) is False

    # Fires strictly once resets==0, step>=320, ssp>=160, uniq<=12, dtrop==0!
    agent_sat.steps_since_progress = 160
    assert agent_sat._update_v05_stall_state([1, 2, 3, 4]) is True
    assert agent_sat.v05_stall_active is True
    assert agent_sat.get_v06_diagnostics()["adaptive_saturation_triggers"] == 1

    # Confirm v0.5 (enable_v06_macro_causal=False) stays False at step 320 under identical saturation
    v05_agent.current_level = 1
    v05_agent.level_step_count = 320
    v05_agent.steps_since_progress = 160
    assert v05_agent._update_v05_stall_state([1, 2, 3, 4]) is False

    # 4. Healthy novelty at step >= 320 (uniq > 12) MUST keep stall_active == False!
    agent_nov = DarkSnailArc3Agent(
        max_actions=450,
        seed=0,
        enable_v05_stall_solver=True,
        enable_v06_macro_causal=True,
    )
    agent_nov.current_level = 1
    for step in range(1, 360):
        agent_nov.level_step_count = step
        agent_nov.steps_since_progress = 200
        agent_nov._record_v06_saturation_step(f"unique_{step}")
        assert agent_nov._update_v05_stall_state([1, 2, 3, 4]) is False
    assert agent_nov.v05_stall_active is False

    # 5. Amendment 1 + v0.6.1b: trigger_vlm_wake & trigger_early_reset REMOVED; strict stall-gated VLM orthogonality!
    agent_vlm = DarkSnailArc3Agent(
        max_actions=450,
        seed=0,
        enable_v05_stall_solver=True,
        enable_vlm_goal_dsl=True,
        enable_v06_macro_causal=True,
    )
    agent_vlm.current_level = 1
    agent_vlm.v05_vlm_goal_heuristic = lambda f: 0.2
    agent_vlm._v05_vlm_init_scale = 1.0
    # Verified VLM goal + ssp=80 at step=220 MUST NOT trigger destructive hard stall!
    agent_vlm.level_step_count = 220
    agent_vlm.steps_since_progress = 80
    assert agent_vlm._update_v05_stall_state([1, 2, 3, 4]) is False
    assert agent_vlm.v05_stall_active is False
    # Early reset (resets=3, zero_nov_streak=2) MUST NOT trigger hard stall (reverts to v0.5 >=6 / >=3)!
    agent_vlm.v05_level_resets = 3
    assert agent_vlm.v05_prefix_tabu is not None
    agent_vlm.v05_prefix_tabu.zero_novelty_reset_streak = 2
    assert agent_vlm._update_v05_stall_state([1, 2, 3, 4]) is False

    # Verify strict 100% stall-gated VLM orthogonality:
    # (a) When v05_stall_active == False (even at ssp >= 64), attaching v05_vlm_goal_heuristic has
    #     ZERO effect on frontier scoring / action choice (0 heuristic calls, bit-identical choice, 0 tabu)!
    # (b) When v05_stall_active == True, v05_vlm_goal_heuristic actively steers frontier selection toward lower-H!
    f_cur = np.zeros((64, 64), dtype=np.int32)
    f_cur[20:24, 20:24] = 2
    f_cur[20:24, 44:48] = 5
    f_near = f_cur.copy()
    f_near[20:24, 20:24] = 0
    f_near[20:24, 36:40] = 2
    f_far = f_cur.copy()
    f_far[20:24, 20:24] = 0
    f_far[20:24, 4:8] = 2

    def _make_frontier_agent(vlm_fn: Any, *, stall_active: bool) -> DarkSnailArc3Agent:
        ag = DarkSnailArc3Agent(
            max_actions=450,
            seed=0,
            enable_v05_stall_solver=True,
            enable_vlm_goal_dsl=True,
            enable_v06_macro_causal=True,
        )
        ag.current_game_id = "synthetic_vlm_ortho"
        ag.current_level = 1
        ag.level_step_count = 200
        ag.steps_since_progress = 80
        ag.v05_stall_active = bool(stall_active)
        ag.world_model.register_state(f_cur, step_idx=0)
        ag.world_model.record_transition(f_cur, f_cur, 1)
        ag.world_model.record_transition(f_cur, f_cur, 2)
        ag.world_model.record_transition(f_cur, f_far, 3)
        ag.world_model.record_transition(f_cur, f_near, 4)
        ag.v05_vlm_goal_heuristic = vlm_fn
        ag._v05_vlm_init_scale = 1.0 if vlm_fn is not None else None
        return ag

    obs_ortho = SimpleNamespace(
        frame=[f_cur],
        available_actions=[1, 2, 3, 4],
        levels_completed=1,
        state="NOT_FINISHED",
        game_id="synthetic_vlm_ortho",
    )

    # (a) Pre-stall (v05_stall_active == False): bit-identical choice with None vs near-favoring vs far-favoring VLM!
    pre_calls_near: List[int] = []
    pre_calls_far: List[int] = []
    ag_pre_none = _make_frontier_agent(None, stall_active=False)
    ag_pre_near = _make_frontier_agent(
        lambda fr: (pre_calls_near.append(1), 0.05 if np.array_equal(fr, f_near) else 0.95)[1],
        stall_active=False,
    )
    ag_pre_far = _make_frontier_agent(
        lambda fr: (pre_calls_far.append(1), 0.05 if np.array_equal(fr, f_far) else 0.95)[1],
        stall_active=False,
    )
    act_pre_none = int(getattr(ag_pre_none.choose_action([], obs_ortho), "value", 0))
    act_pre_near = int(getattr(ag_pre_near.choose_action([], obs_ortho), "value", 0))
    act_pre_far = int(getattr(ag_pre_far.choose_action([], obs_ortho), "value", 0))
    assert act_pre_none == act_pre_near == act_pre_far, (
        f"Pre-stall VLM leaked into action choice: none={act_pre_none}, near={act_pre_near}, far={act_pre_far}"
    )
    assert len(pre_calls_near) == 0 and len(pre_calls_far) == 0, (
        f"Pre-stall VLM heuristic should not be evaluated when v05_stall_active=False: {pre_calls_near}, {pre_calls_far}"
    )
    assert ag_pre_near.get_v05_diagnostics()["tabu_penalties_applied"] == 0

    # (b) Stall active (v05_stall_active == True): VLM heuristic actively steers frontier toward lower-H state!
    stall_calls_near: List[int] = []
    stall_calls_far: List[int] = []
    ag_st_near = _make_frontier_agent(
        lambda fr: (stall_calls_near.append(1), 0.05 if np.array_equal(fr, f_near) else 0.95)[1],
        stall_active=True,
    )
    ag_st_far = _make_frontier_agent(
        lambda fr: (stall_calls_far.append(1), 0.05 if np.array_equal(fr, f_far) else 0.95)[1],
        stall_active=True,
    )
    act_st_near = int(getattr(ag_st_near.choose_action([], obs_ortho), "value", 0))
    act_st_far = int(getattr(ag_st_far.choose_action([], obs_ortho), "value", 0))
    assert len(stall_calls_near) >= 2 and len(stall_calls_far) >= 2
    assert act_st_near == 4 and act_st_far == 3, (
        f"Expected stall-active VLM heuristic to steer near->4 and far->3, got near={act_st_near}, far={act_st_far}"
    )

    # 6. CLI flag parsing for --enable-v06-macro-causal
    parser = build_arg_parser()
    assert parser.parse_args([]).enable_v06_macro_causal is False
    assert parser.parse_args(["--enable-v06-macro-causal"]).enable_v06_macro_causal is True


# ============================================================================
# Section 6: Upgraded generate_goal_dsl_curriculum (Weighted Train + Uniform Val + HUD)
# ============================================================================


def test_v06_weighted_goal_dsl_curriculum_positives_negatives_uniform_val_and_hud():
    weights = {"goal_merge": 2.0, "goal_align_bbox": 2.0}
    train_eps = generate_goal_dsl_curriculum(
        n_episodes=48,
        seed=2026,
        split="train",
        family_weights=weights,
        include_role_variants=True,
    )
    val_eps = generate_goal_dsl_curriculum(
        n_episodes=24,
        seed=2026,
        split="val",
        family_weights=weights,  # val MUST remain uniform!
        include_role_variants=True,
    )
    assert len(train_eps) == 48 and len(val_eps) == 24
    assert {e.episode_id for e in train_eps}.isdisjoint({e.episode_id for e in val_eps})

    # Verify weighted train counts upweight goal_merge and goal_align_bbox ~2x
    tr_counts: Dict[str, int] = {}
    for ep in train_eps:
        tr_counts[ep.mechanic_family] = tr_counts.get(ep.mechanic_family, 0) + 1
    assert set(tr_counts.keys()) == set(GOAL_MECHANIC_FAMILIES)
    assert tr_counts["goal_merge"] > tr_counts["goal_clear"]
    assert tr_counts["goal_align_bbox"] > tr_counts["goal_clear"]

    # Verify uniform val split (exact 3 per family for 18 eps / 6 families)
    val_counts: Dict[str, int] = {}
    for ep in val_eps:
        val_counts[ep.mechanic_family] = val_counts.get(ep.mechanic_family, 0) + 1
    assert set(val_counts.keys()) == set(GOAL_MECHANIC_FAMILIES)
    assert all(c == 3 for c in val_counts.values()), f"Expected uniform val counts, got {val_counts}"

    # Verify 100% positive pass, 100% hard-negative rejection, Topological HUD presence & role variants
    role_variant_seen = False
    for ep in train_eps + val_eps:
        assert "TOPO:" in ep.briefing_text and "GAPS:" in ep.briefing_text and "ROLES:" in ep.briefing_text
        assert len(ep.positive_dsl_completions) >= 1
        assert len(ep.hard_negative_dsl_completions) >= 1
        for pos_txt in ep.positive_dsl_completions:
            pos_rules = parse_dsl_hypotheses(pos_txt)
            assert len(pos_rules) >= 1
            for r in pos_rules:
                if any(k in r.params for k in ("role", "role_a", "role_b", "first_role", "then_role")):
                    role_variant_seen = True
                ok, acc, _ = verify_hypothesis_retrodiction(
                    r, ep.transitions, strict_retrodiction=True
                )
                assert ok is True and acc >= 0.99, f"Positive failed ({ep.mechanic_family}): {pos_txt}"

        for neg_txt in ep.hard_negative_dsl_completions:
            neg_rules = parse_dsl_hypotheses(neg_txt)
            if neg_rules:
                any_rejected = any(
                    not verify_hypothesis_retrodiction(nr, ep.transitions, strict_retrodiction=True)[0]
                    for nr in neg_rules
                )
                assert any_rejected, f"Hard negative unexpectedly passed ({ep.mechanic_family}): {neg_txt}"

    assert role_variant_seen, "Expected at least one verified role-parameterized positive variant!"


# ============================================================================
# Section 7: Zero-Leakage ARC3_INTEGRITY_MANIFEST Audit & v0.6 Colab Notebook Dry-Run
# ============================================================================


def test_v06_zero_leakage_integrity_manifest_and_colab_notebook_dry_run():
    game_id_pattern = re.compile(
        r"""["'](""" + "|".join(re.escape(gid) for gid in PUBLIC_25_GAME_IDS) + r""")["']"""
    )
    checked_files = [
        REPO_ROOT / "darksnail" / "macro_options_v6.py",
        REPO_ROOT / "darksnail" / "goal_distiller_v5.py",
        REPO_ROOT / "darksnail" / "arc3_system2.py",
        REPO_ROOT / "darksnail" / "jepa_sidecar.py",
        REPO_ROOT / "darksnail" / "arc3.py",
    ]
    for path in checked_files:
        assert path.is_file(), f"Missing expected v0.6 file: {path}"
        text = path.read_text(encoding="utf-8")
        hits = game_id_pattern.findall(text)
        assert not hits, f"ARC3_INTEGRITY_MANIFEST violation: hardcoded game IDs {hits} in {path.name}"
        assert "arc_agi_3_environments" not in text, (
            f"ARC3_INTEGRITY_MANIFEST violation: environment dir referenced in {path.name}"
        )

    # Validate notebooks/darksnail_v06_macro_causal_colab.ipynb JSON, AST, pure literals, and --dry-run
    nb_path = REPO_ROOT / "notebooks" / "darksnail_v06_macro_causal_colab.ipynb"
    assert nb_path.is_file(), f"Missing v0.6 Colab notebook: {nb_path}"

    nb = json.loads(nb_path.read_text(encoding="utf-8"))
    assert nb.get("nbformat") == 4
    cells = nb.get("cells")
    assert isinstance(cells, list) and len(cells) >= 10

    has_params_tag = False
    code_cells = 0
    full_parts: List[str] = []
    for idx, cell in enumerate(cells):
        ctype = cell.get("cell_type")
        assert ctype in {"code", "markdown", "raw"}
        meta = cell.get("metadata", {})
        raw_src = cell.get("source", [])
        src = "".join(raw_src) if isinstance(raw_src, list) else str(raw_src)
        full_parts.append(src)
        if ctype == "code":
            code_cells += 1
            cleaned = "\n".join(
                ("# " + ln) if ln.lstrip().startswith(("%", "!")) else ln
                for ln in src.splitlines()
            )
            tree = ast.parse(cleaned, filename=f"darksnail_v06_macro_causal_colab.ipynb#cell_{idx}")
            if "parameters" in (meta.get("tags") or []):
                has_params_tag = True
                for node in tree.body:
                    if isinstance(node, ast.Assign):
                        assert isinstance(node.value, ast.Constant), (
                            f"Non-literal parameter in Cell {idx}: {ast.dump(node)}"
                        )

    assert code_cells == 7, f"Expected 7 structured Colab code cells, got {code_cells}"
    assert has_params_tag
    full_text = "\n".join(full_parts)
    for tok in (
        "SMOKE_TEST",
        "RUN_GOAL_LORA_TRAIN",
        "LORA_STEPS",
        "BATCH_EPISODES",
        "ARC3_SEED",
        "MAX_ACTIONS",
        "MODEL_SOURCE",
        "HF_MODEL_ID",
        "GCS_MODEL_URI",
        "MOUNT_GOOGLE_DRIVE",
        "DRIVE_OUTPUT_DIR",
        "enable_v06_macro_causal",
        "format_topological_hud",
        "generate_goal_dsl_curriculum",
        "VerifierGatedAutoTuner",
        "adapters_enabled",
        "apply_stiefel_lora_adapter",
        "Gemma4ForConditionalGeneration",
        "_aggregate_v06_diagnostics",
        "disable_input_require_grads",
        "cand_only_wins",
        "base_only_wins",
        "darksnail/macro_options_v6.py",
        "gate3_convergence",
        "ALLOW_GATE3_OVERRIDE",
        "V061_FAMILY_WEIGHTS",
        "v061_goal_lora_train_receipt.json",
        "gemma4_arc3_v061_goal_dsl_stiefel_lora.safetensors",
        "v06_macro_causal_diagnostics.png",
        "SHA256SUMS.txt",
    ):
        assert tok in full_text, f"v0.6.1 Colab notebook missing required reference: {tok}"
    assert "LORA_STEPS = 40" in full_text, "v0.6.1 notebook must default LORA_STEPS to 40!"
    assert "L40S" not in full_text, "v0.6.1 Colab notebook must NOT recommend 48GB L40S for 31B bf16!"
    assert "def _aggregate_v06_diagnostics" not in full_text, (
        "v0.6 Colab notebook must import _aggregate_v06_diagnostics from scripts.evaluate_darksnail_arc3!"
    )

    runner = REPO_ROOT / "scripts" / "gcp_gpu_runner" / "run_headless_notebook.py"
    proc = subprocess.run(
        [sys.executable, str(runner), "--notebook", str(nb_path), "--dry-run"],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    assert proc.returncode == 0, f"v0.6 notebook --dry-run failed:\n{proc.stdout}\n{proc.stderr}"


# ============================================================================
# Section 8: Adversarial Review Regression Suite (B-2..B-6, M-1..M-5)
# ============================================================================


def test_v06_b2_live_deliberate_threads_ego_and_moved_colors_for_role_goals():
    f_init = np.zeros((64, 64), dtype=np.int32)
    f_init[10:14, 10:14] = 2  # ego (16 px)
    f_init[10:12, 30:32] = 5  # immobile_target (4 px)
    f_init[50:54, 10:30] = 8  # static wall

    f_mid = f_init.copy()
    f_mid[10:14, 10:14] = 0
    f_mid[10:14, 18:22] = 2

    f_win = f_init.copy()
    f_win[10:14, 10:14] = 0
    f_win[10:14, 26:30] = 2

    obs = [ObservedTransition("s0", 4, "s1", prev_frame=f_init, next_frame=f_mid)]
    prior_wins = [{"init_frame": f_init, "win_frame": f_win}]

    tok = _V06Tok()
    proc = _V06Processor(tok)
    stub = _V06VLMStub(tok, "@goal_contact(role_a=ego, role_b=immobile_target)\n")
    bridge = Arc3System2Bridge(
        lh_model=stub,
        tokenizer=tok,
        processor=proc,
        enable_dsl_generation=True,
        system2_mode="multimodal",
        system2_policy="retrodiction_compiler",
        goal_dsl_mode=True,
    )
    res = bridge.deliberate(
        grid_64x64=f_mid,
        candidate_actions=[(0.8, 4, None)],
        state_summary={
            "level": 2,
            "step": 20,
            "state_hash": "s1",
            "ego_colors": [2],
            "moved_colors": [2],
            "level_init_frame": f_init,
        },
        recent_transitions=obs,
        prior_win_transitions=prior_wins,
        goal_dsl_mode=True,
    )
    assert len(res.verified_goal_rules) == 1
    assert callable(res.executable_goal_heuristic)
    assert res.executable_goal_heuristic(f_init) > res.executable_goal_heuristic(f_mid) > res.executable_goal_heuristic(f_win) == 0.0


def test_v06_b3_prev_init_frame_carryover_and_stale_concrete_suppression():
    # 1. @goal_clear, @goal_merge, @goal_match_color_count all abstract cleanly using prev_init_frame
    #    even though win_frame has cleared / merged / equalized the colors!
    f_init = np.zeros((64, 64), dtype=np.int32)
    f_init[8:12, 8:12] = 2  # ego (16 px)
    f_init[20:22, 20:22] = 5  # rarest_non_ego (4 px) -> cleared on win
    f_init[36:38, 10:12] = 7  # multi_component (2 components, 8 px) -> merged on win
    f_init[36:38, 16:18] = 7
    f_init[46:48, 30:33] = 4  # movable_non_ego / matched_pair_minor (6 px)
    f_init[46:48, 40:45] = 6  # matched_pair_major (10 px)

    f_win = f_init.copy()
    f_win[20:22, 20:22] = 0  # color 5 GONE on win frame!
    f_win[36:38, 12:16] = 7  # color 7 now 1 component (beta_0 == 1) on win frame!
    f_win[46:48, 33:35] = 4  # color 4 now equals color 6 (10 px) on win frame!

    bridge = Arc3System2Bridge(
        lh_model=None,
        enable_dsl_generation=True,
        system2_mode="symbolic_offline",
        goal_dsl_mode=True,
    )
    r_clear = parse_dsl_hypotheses("@goal_clear(color=5)")[0]
    r_merge = parse_dsl_hypotheses("@goal_merge(color=7)")[0]
    r_match = parse_dsl_hypotheses("@goal_match_color_count(color_a=4, color_b=6)")[0]
    for r in (r_clear, r_merge, r_match):
        r.verified = True
        r.retrodiction_accuracy = 1.0
        r.support_count = 2
    bridge.verified_goal_rules = [r_clear, r_merge, r_match]

    bridge.reset_level_state(
        prev_win_frame=f_win,
        prev_init_frame=f_init,
        ego_colors={2},
        moved_colors={2, 4},
    )
    carried = bridge.get_carried_goal_rules()
    role_carried = [
        r for r in carried if any(k in r.params for k in ("role", "role_a", "role_b"))
    ]
    assert {r.kind for r in role_carried} == {"goal_clear", "goal_merge", "goal_match_color_count"}

    # 2. Partial palette shift: old target color 5 becomes a movable distractor while NEW rarest color 13 is target!
    #    Stale concrete @goal_clear(color=5) MUST be suppressed once @goal_clear(role=rarest_non_ego) rebinds to color 13!
    bridge2 = Arc3System2Bridge(lh_model=None, system2_mode="symbolic_offline", goal_dsl_mode=True)
    r_c = parse_dsl_hypotheses("@goal_clear(color=5)")[0]
    r_c.verified = True
    r_c.retrodiction_accuracy = 1.0
    r_c.support_count = 2
    bridge2.verified_goal_rules = [r_c]
    bridge2.reset_level_state(prev_win_frame=f_win, prev_init_frame=f_init, ego_colors={2})

    f2_init = np.zeros((64, 64), dtype=np.int32)
    f2_init[8:12, 8:12] = 2  # ego (16 px)
    f2_init[20:22, 20:22] = 13  # NEW rarest_non_ego (4 px)
    f2_init[30:33, 30:33] = 5  # OLD color 5 now larger distractor (9 px) that also shrinks slightly
    f2_mid = f2_init.copy()
    f2_mid[20, 20] = 0  # color 13 shrunk
    f2_mid[30, 30] = 0  # color 5 also shrunk (would otherwise pass naive controllability!)
    obs2 = [ObservedTransition("l2_0", 4, "l2_1", prev_frame=f2_init, next_frame=f2_mid)]
    react = bridge2.revalidate_carried_goals(
        f2_init, obs2, prior_win_transitions=[{"init_frame": f_init, "win_frame": f_win}], ego_colors={2}
    )
    react_colors = {r.params.get("color") for r in react if r.kind == "goal_clear"}
    assert 13 in react_colors
    assert 5 not in react_colors, f"Stale concrete color 5 was NOT suppressed on partial shift: {react}"


def test_v06_b4_zero_pixel_target_destruction_scores_128_not_zero():
    g_destroyed = np.zeros((64, 64), dtype=np.int32)
    g_destroyed[10:14, 10:14] = 2  # color 5 completely destroyed (0 px)!

    r_contact = parse_dsl_hypotheses("@goal_contact(color_a=2, color_b=5)")[0]
    r_align = parse_dsl_hypotheses("@goal_align_bbox(color_a=2, color_b=5)")[0]
    assert eval_goal_predicate_distance(r_contact, g_destroyed) == 128.0
    assert eval_goal_predicate_distance(r_align, g_destroyed) == 128.0


def test_v06_b5_s16_equivariance_on_equal_area_tied_sprites():
    # Three equal-area (4 px) sprites at distinct coordinates + two equal-area (8 px) 2-component sprites
    g = np.zeros((64, 64), dtype=np.int32)
    g[6:10, 6:10] = 2  # ego (16 px)
    g[12:14, 10:12] = 9  # 4 px, first_yx=(12, 10)  (higher color ID, earlier raster coord!)
    g[12:14, 24:26] = 3  # 4 px, first_yx=(12, 24)  (lower color ID, later raster coord!)
    g[20:22, 10:12] = 7  # 4 px moved, first_yx=(20, 10)
    g[32:34, 10:12] = 11  # 2cc, 8 px, first_yx=(32, 10)
    g[32:34, 18:20] = 11
    g[40:42, 10:12] = 4  # 2cc, 8 px, first_yx=(40, 10)
    g[40:42, 18:20] = 4

    s0 = extract_relational_grid_summary(g)
    assert s0.color_first_yx[9] == (12, 10)
    assert s0.color_first_yx[3] == (12, 24)
    r0 = extract_color_roles(s0, ego_colors={2}, moved_colors={2, 7})
    assert r0["rarest_non_ego"] == 9  # coordinate-order tie-break beats raw color ID 3!
    assert r0["multi_component"] == 11  # coordinate-order tie-break beats raw color ID 4!

    rng = np.random.RandomState(2026)
    for _ in range(15):
        non_bg = list(range(1, 16))
        rng.shuffle(non_bg)
        perm = [0] + non_bg
        g_p = _permute_grid_s16(g, perm)
        s_p = extract_relational_grid_summary(g_p)
        r_p = extract_color_roles(s_p, ego_colors={perm[2]}, moved_colors={perm[2], perm[7]})
        for role_name, orig_col in r0.items():
            expected = perm[orig_col] if orig_col is not None else None
            assert r_p[role_name] == expected, (
                f"S16 equivariance broken on tied sprites for {role_name}: expected {expected}, got {r_p[role_name]}"
            )


def test_v06_m1_synthetic_curriculum_ego_roles_coded_wins_no_mid_win_and_click_episodes():
    eps = generate_goal_dsl_curriculum(
        n_episodes=36,
        seed=2026,
        split="train",
        include_role_variants=True,
    )
    has_ego_role = False
    has_action6_click = False
    prose_leaks = ("cleared to 0", "aligned bboxes", "merged into 1", "equalized pixel")

    for ep in eps:
        brief = ep.briefing_text
        if ep.mechanic_family in ("goal_contact", "goal_align_bbox") and "ego=c" in brief:
            has_ego_role = True
        # No English prose target leaks in PRIOR_LEVEL_WINS
        for phrase in prose_leaks:
            assert phrase not in brief.lower(), f"English prose leak {phrase!r} in {ep.mechanic_family}: {brief}"
        # No mid-level WIN tag in TRANS lines!
        for ln in brief.splitlines():
            if ln.startswith("TRANS:"):
                assert "WIN" not in ln, f"Mid-level WIN leak in TRANS line: {ln}"
        # Check for ACTION6 click episodes
        if any(
            isinstance(tr.action_key, tuple) and len(tr.action_key) == 3 and int(tr.action_key[0]) == 6
            for tr in ep.transitions
        ):
            has_action6_click = True

    assert has_ego_role, "Expected ROLES: ego=c... in synthetic avatar episodes!"
    assert has_action6_click, "Expected ACTION6 click episodes in upgraded Goal-DSL curriculum!"


def test_v06_m2_subgoal_unchanged_patch_guard_on_slot_truncation():
    # Build frame with a switch slot at (10..13, 24..27) color 7
    f0 = np.zeros((64, 64), dtype=np.int32)
    f0[10:14, 10:14] = 2
    f0[10:14, 24:28] = 7
    f0[48:52, 48:52] = 5

    sidecar = SphericalForkJEPASidecar(backbone_mode="online", seed=2026)
    tok = sidecar._get_cached_tokenization(f0, state_hash="s0", update_tracker=True, ego_colors={2})
    s_by_c = {s.color: s.slot_id for s in tok.slots if s.active}
    sidecar.causal_influence_matrix.fill(0.0)
    sidecar.causal_influence_matrix[s_by_c[7], s_by_c[5]] = 0.95

    stack = CausalSubgoalStack(max_depth=2, default_ttl=5, cooldown_steps=10)
    sg = stack.maybe_synthesize_on_plateau(
        f0, target_colors={5}, jepa_sidecar=sidecar, ego_colors={2}, step_idx=10, state_hash="s0"
    )
    assert sg is not None and sg.initial_patch is not None

    # Now add 18 larger distracting blocks elsewhere so slot 7 drops out of top-16 slots (cur_slot is None),
    # while pixels inside sg.slot_bbox remain UNCHANGED!
    f_crowded = f0.copy()
    idx_c = 0
    for r in range(0, 60, 10):
        for c in range(0, 60, 10):
            if r < 16 and c < 30:
                continue
            if idx_c < 18:
                f_crowded[r : r + 6, c : c + 6] = 11
                idx_c += 1
    pop = stack.step_and_check_pop(f_crowded, sidecar, step_idx=11, state_hash="s_crowded")
    assert pop != "achieved", "Unchanged patch must NOT credit spurious 'achieved' on >16-component truncation!"


def test_v06_m3_m4_hash_parity_astar_no_tunneling_and_tok_cache_isolation():
    # 1. M-3 part 1: hash_grid_fast == TemporalClockContentSplitter.hash_nope (32-char blake2b int8)
    g = np.zeros((64, 64), dtype=np.int32)
    g[10:14, 10:14] = 2
    g[20:24, 30:34] = 9
    splitter = TemporalClockContentSplitter()
    splitter.initialize_level(g)
    h_fast = hash_grid_fast(g)
    h_split = splitter.hash_nope(g)
    assert len(h_fast) == 32 and h_fast == h_split

    # 2. M-3 part 2: stride >= 3 A* must NEVER tunnel over a 1-px wall!
    grid_wall = np.zeros((32, 32), dtype=np.int32)
    grid_wall[:, 12] = 8  # complete 1-px vertical wall dividing board at x=12!
    grid_wall[10:12, 8:10] = 2  # ego (2x2) on left
    grid_wall[10:12, 16:18] = 5  # target (2x2) on right
    blocked_tl = MacroOptionCompiler._build_blocked_topleft_mask(grid_wall, {8}, ego_h=2, ego_w=2)
    # Stride = 5 would jump x=8 -> x=13 (strictly past x=12, midpoint 10 not blocked!); must return None!
    strides_5 = {1: (-5, 0), 2: (5, 0), 3: (0, -5), 4: (0, 5)}
    path = MacroOptionCompiler._run_grid_astar(
        (10, 8), (2, 2), (10, 16, 11, 17), strides_5, blocked_tl, max_steps=16, max_nodes=256
    )
    assert path is None, f"Stride-5 A* tunneled through 1-px wall: {path}"

    # 3. M-4: speculative update_tracker=False, ego_colors=None MUST NOT poison tracked _tok_cache
    sidecar = SphericalForkJEPASidecar(backbone_mode="online", seed=2026)
    g2 = g.copy()
    g2[10:14, 10:14] = 0
    g2[10:14, 14:18] = 2  # ego moved right
    sh1, sh2 = hash_grid_fast(g), hash_grid_fast(g2)
    # Call speculative tokenization first with ego_colors=None
    spec_tok = sidecar._get_cached_tokenization(g, state_hash=sh1, update_tracker=False, ego_colors=None)
    assert spec_tok is not None
    # Now observe real transition with ego_colors={2} -> must NOT reuse poisoned cache lacking is_fast!
    sidecar.observe_transition(g, g2, 4, state_hash_prev=sh1, state_hash_next=sh2, ego_colors={2})
    tracked_tok = sidecar._get_cached_tokenization(g, state_hash=sh1, update_tracker=True, ego_colors={2})
    ego_slots = [s for s in tracked_tok.slots if s.active and s.color == 2]
    assert ego_slots and all(s.is_fast for s in ego_slots), "Speculative cache poisoned tracked ego is_fast!"


def test_v06_m2_closed_loop_planned_bfs_queue_abort_and_expiry_clear():
    # 1. Verify OptionLevelBeamPlanner returns exact 1-to-1 aligned diag["step_expected_hashes"]
    f0 = np.zeros((64, 64), dtype=np.int32)
    f0[20:24, 10:14] = 2
    f0[20:24, 22:26] = 5

    def _step_right(fr: np.ndarray, ak: Any) -> Optional[np.ndarray]:
        if ak not in (1, 2, 3, 4):
            return None
        ys, xs = np.nonzero(fr == 2)
        if ys.size == 0:
            return None
        y0, x0 = int(ys.min()), int(xs.min())
        dy, dx = {1: (-4, 0), 2: (4, 0), 3: (0, -4), 4: (0, 4)}[int(ak)]
        ny, nx = y0 + dy, x0 + dx
        if not (0 <= ny <= 60 and 0 <= nx <= 60):
            return fr.copy()
        nxt = fr.copy()
        nxt[fr == 2] = 0
        nxt[ny : ny + 4, nx : nx + 4] = 2
        return nxt

    f_win = f0.copy()
    f_win[20:24, 10:14] = 0
    f_win[20:24, 22:26] = 2
    dist = CrossLevelRelationalGoalDistiller()
    dist.record_level_win(f0, f0, 4, f_win, level_idx=1, ego_colors={2})
    dist.reset_level_reference(f0, ego_colors={2})
    wm = SimpleNamespace(
        relational_dreamer=SimpleNamespace(
            ego_colors={2},
            wall_colors=set(),
            collectible_colors={5},
            kinematic_generators={1: (-4, 0, False), 2: (4, 0, False), 3: (0, -4, False), 4: (0, 4, False)},
        ),
        predict_action_outcome=_step_right,
        out_edges={},
        game_over_actions={},
        self_loops={},
    )
    planner = OptionLevelBeamPlanner(dist, CrossResetPrefixTabu(), max_macro_depth=3, time_budget_ms=40.0)
    h0 = hash_grid_fast(f0)
    plan = planner.plan_macro_sequence(
        f0, h0, [1, 2, 3, 4], wm, _step_right, min_improvement=0.05, target_colors={5}
    )
    assert plan is not None
    seq, diag = plan
    exp_hashes = diag.get("step_expected_hashes", [])
    assert len(exp_hashes) == len(seq) >= 2
    assert exp_hashes[0] == h0
    # Verify step_expected_hashes[1] matches exact frame after seq[0]
    f1 = _step_right(f0, seq[0])
    assert f1 is not None and exp_hashes[1] == hash_grid_fast(f1)

    # 2. Closed-loop planned_bfs_queue abort on unexpected cur_hash
    agent = DarkSnailArc3Agent(
        max_actions=40,
        seed=0,
        enable_v05_stall_solver=True,
        enable_v06_macro_causal=True,
    )
    obs = SimpleNamespace(
        frame=[f0],
        available_actions=[1, 2, 3, 4],
        levels_completed=1,
        state="NOT_FINISHED",
        game_id="synthetic_m2",
    )
    agent.current_game_id = "synthetic_m2"
    agent.current_level = 1
    agent.v05_stall_active = True
    agent.planned_bfs_queue = [("unexpected_hash_never_matches", 4), ("other_hash", 4)]
    agent._planned_bfs_mode = "v06_option_macro"
    agent.choose_action([], obs)
    # Stale mismatched queue MUST be aborted (not blindly executed)
    assert ("unexpected_hash_never_matches", 4) not in agent.planned_bfs_queue

    # 3. Subgoal "expired" pop & _reset_v06_episode_state() MUST clear BOTH planned_bfs_queue & planned_action_sequence
    agent2 = DarkSnailArc3Agent(
        max_actions=40,
        seed=0,
        enable_v05_stall_solver=True,
        enable_v06_macro_causal=True,
    )
    agent2.current_game_id = "synthetic_m2"
    agent2.current_level = 1
    agent2.v05_stall_active = True
    cur_h0 = agent2.world_model.register_state(f0, step_idx=0)
    assert agent2.v06_subgoal_stack is not None
    agent2.v06_subgoal_stack.stack.append(
        CausalSubgoal(
            slot_id=1,
            color=5,
            slot_bbox=(20, 22, 23, 25),
            initial_z=np.ones(16, dtype=np.float32) / 4.0,
            leverage_score=0.9,
            ttl_remaining=1,  # expires on next step!
            created_step=0,
            initial_patch=f0[20:24, 22:26].copy(),
        )
    )
    agent2.planned_bfs_queue = [(cur_h0, 4), ("h_next", 4)]
    agent2.planned_action_sequence = [4, 4]
    agent2._planned_bfs_mode = "v06_option_macro"
    agent2.choose_action([], obs)
    assert agent2.v06_subgoal_stack.subgoals_expired == 1
    assert (cur_h0, 4) not in agent2.planned_bfs_queue
    assert agent2.planned_action_sequence == []

    # _reset_v06_episode_state also clears both queues cleanly
    agent2.planned_bfs_queue = [("h_a", 1)]
    agent2.planned_action_sequence = [1, 2]
    agent2._reset_v06_episode_state()
    assert agent2.planned_bfs_queue == [] and agent2.planned_action_sequence == []


# ============================================================================
# Section 9: v0.6.1 Stabilization Amendments (Amendments 2-6 & Gate 1)
# ============================================================================


def test_v061_amendment2_distiller_observe_false_immutability_and_target_colors():
    f_init = np.zeros((64, 64), dtype=np.int32)
    f_init[10:14, 10:14] = 2  # ego
    f_init[10:12, 30:32] = 5  # target
    f_init[50:54, 10:30] = 8  # static wall

    f_mid = f_init.copy()
    f_mid[10:14, 10:14] = 0
    f_mid[10:14, 20:24] = 2

    f_win = f_init.copy()
    f_win[10:14, 10:14] = 0
    f_win[10:14, 28:32] = 2  # color 5 eliminated

    dist = CrossLevelRelationalGoalDistiller(enable_role_predicates=True)
    dist.record_level_win(f_init, f_mid, 4, f_win, level_idx=1, ego_colors={2})
    dist.reset_level_reference(f_init, ego_colors={2})

    # Establish initial baseline via observe=True on f_init
    h0 = dist.score_goal_distance(f_init, state_hash="init_h", ego_colors={2}, observe=True)
    assert h0 > 0.0

    # Snapshot ALL stateful per-level fields before speculative observe=False scoring
    snap_moved = set(dist._level_moved_colors)
    snap_ego = set(dist._level_ego_colors)
    snap_obs_cnt = int(dist._level_obs_count)
    snap_pred_init = dict(dist._pred_init_vals)
    snap_pred_min = dict(dist._pred_observed_min)
    snap_pred_max = dict(dist._pred_observed_max)
    snap_h_min = dist._observed_h_min
    snap_h_max = dist._observed_h_max
    snap_cache_keys = set(dist._cache.keys())

    # Speculative rollouts with observe=False (default) MUST NOT mutate ANY of the 5+ fields or clear _cache!
    h_spec_mid = dist.score_goal_distance(
        f_mid, state_hash="spec_mid", ego_colors={2}, moved_colors={2, 9}
    )
    h_spec_win = dist.score_goal_distance(
        f_win, state_hash="spec_win", ego_colors={2}, moved_colors={2, 5, 9}, observe=False
    )
    assert h0 > h_spec_mid >= h_spec_win == 0.0
    assert dist._level_moved_colors == snap_moved
    assert dist._level_ego_colors == snap_ego
    assert dist._level_obs_count == snap_obs_cnt
    assert dist._pred_init_vals == snap_pred_init
    assert dist._pred_observed_min == snap_pred_min
    assert dist._pred_observed_max == snap_pred_max
    assert dist._observed_h_min == snap_h_min
    assert dist._observed_h_max == snap_h_max
    assert set(dist._cache.keys()) == snap_cache_keys

    # observe=True on real visited frame DOES update _level_obs_count and _observed_h_min
    dist.score_goal_distance(f_win, state_hash="real_win", ego_colors={2}, observe=True)
    assert dist._level_obs_count == snap_obs_cnt + 1
    assert dist._observed_h_min == 0.0

    # get_target_colors concrete-first vs palette-shift role fallback:
    # Train a clean merge win (color 7: 2cc -> 1cc) inducing concrete component_count_reduced(7) + role_merge(multi_component)
    fm_init = np.zeros((64, 64), dtype=np.int32)
    fm_init[20:22, 10:12] = 7
    fm_init[20:22, 16:18] = 7
    fm_win = np.zeros((64, 64), dtype=np.int32)
    fm_win[20:22, 10:18] = 7
    dist_m = CrossLevelRelationalGoalDistiller(enable_role_predicates=True)
    dist_m.record_level_win(fm_init, fm_init, 4, fm_win, level_idx=1)

    # On same palette (concrete color 7 applies), a 3-component distractor color 13 (multi_component role) MUST NOT leak!
    fm_extra = fm_init.copy()
    fm_extra[4:6, 4:6] = 13
    fm_extra[4:6, 12:14] = 13
    fm_extra[4:6, 20:22] = 13
    dist_m.reset_level_reference(fm_extra)
    tgts_concrete = dist_m.get_target_colors(fm_extra)
    assert 7 in tgts_concrete and 13 not in tgts_concrete

    # On true palette shift (color 7 absent -> 0 concrete predicates apply) -> falls back to role_merge target {14}!
    perm = [0, 15, 11, 13, 12, 14, 9, 6, 4, 8, 3, 2, 1, 7, 5, 10]
    fm_shift = _permute_grid_s16(fm_init, perm)
    dist_m.reset_level_reference(fm_shift)
    tgts_shift = dist_m.get_target_colors(fm_shift)
    assert perm[7] in tgts_shift


def test_v061_amendment3_gate1_single_target_eos_roles_and_align_geometry():
    # Verify exact 8 Goal-DSL primitives (expanded cleanly in v0.7.0)
    assert set(GOAL_DSL_KINDS) == {
        "goal_clear",
        "goal_contact",
        "goal_match_color_count",
        "goal_merge",
        "goal_align_bbox",
        "goal_sequence",
        "goal_match_pattern",
        "goal_uniform_color",
    }

    for split in ("train", "val"):
        eps = generate_goal_dsl_curriculum(n_episodes=80, seed=2026, split=split, include_role_variants=True)
        n_role = 0
        n_lit = 0
        for ep in eps:
            # 1. Strictly 1 positive target per episode
            assert len(ep.positive_dsl_completions) == 1, (
                f"Expected 1 positive completion in {ep.episode_id}, got {len(ep.positive_dsl_completions)}"
            )
            pos_txt = ep.positive_dsl_completions[0]
            rules = parse_dsl_hypotheses(pos_txt)
            assert len(rules) == 1
            r = rules[0]
            role_vals = [
                str(r.params[k])
                for k in ("role", "role_a", "role_b", "first_role", "then_role")
                if k in r.params
            ]
            roles_lines = [ln for ln in ep.briefing_text.splitlines() if ln.startswith("ROLES:")]
            assert len(roles_lines) == 1
            if role_vals:
                n_role += 1
                # 2. 100% of role= positive targets appear verbatim in ROLES: line (anchored to frames[0])!
                for rv in role_vals:
                    assert f"{rv}=c" in roles_lines[0], (
                        f"Missing role {rv!r} in ROLES line {roles_lines[0]!r} for {ep.mechanic_family}"
                    )
            else:
                n_lit += 1

            # 3. goal_align_bbox geometry: GAPS >= 3 at t=2 and 0 spurious cnt= in PRIOR_LEVEL_WINS
            if ep.mechanic_family == "goal_align_bbox":
                for ln in ep.briefing_text.splitlines():
                    if ln.startswith("PRIOR_LEVEL_WINS:"):
                        assert "cnt=" not in ln, f"Spurious cnt= cue in goal_align_bbox: {ln}"
                    if ln.startswith("GAPS:"):
                        gaps = [int(m.group(1)) for m in re.finditer(r"=(\d+)", ln)]
                        assert gaps and min(gaps) >= 3, f"Expected GAPS >= 3 in goal_align_bbox, got {ln}"
        assert n_role >= 24 and n_lit >= 24, f"Expected ~50/50 role/literal split in {split}: {n_role}/{n_lit}"

    # 4. Turn-termination / <eos> token appended to comp_ids in episodes_to_candidates & build_balanced_val_batches
    class _EotTok(_V06Tok):
        def __init__(self) -> None:
            super().__init__()
            self._vocab["<turn|>"] = 106
            self._inv[106] = "<turn|>"
            self._vocab["<end_of_turn>"] = 107
            self._inv[107] = "<end_of_turn>"
            self.unk_token_id = 3

        def convert_tokens_to_ids(self, tok: str) -> int:
            return int(self._vocab.get(tok, self.unk_token_id))

    tok_eot = _EotTok()
    sample_eps = generate_goal_dsl_curriculum(n_episodes=8, seed=2026, split="val", include_role_variants=True)
    cands = episodes_to_candidates(
        sample_eps, tok_eot, include_negatives=False, include_dsl_instructions=True, use_chat_template=True
    )
    assert len(cands) == 8
    for cand in cands:
        assert int(cand.completion_ids[-1]) == 106, f"Expected <end_of_turn> (106) at tail, got {cand.completion_ids}"

    val_batches = build_balanced_val_batches(
        sample_eps,
        tok_eot,
        max_per_family=1,
        include_dsl_instructions=True,
        use_chat_template=True,
        mask_prompt_labels=True,
    )
    assert len(val_batches) == 8
    for vb in val_batches:
        ids_list = vb["input_ids"][0].tolist()
        lbl_list = vb["labels"][0].tolist()
        assert ids_list[-1] == 106 and lbl_list[-1] == 106, "Expected <end_of_turn> in val batch ids & loss labels!"


def test_v061_amendment4_pause_stagnation_during_active_macro_advancing():
    # Default max_stagnation_steps raised from 6 to 12
    stack_def = CausalSubgoalStack()
    assert stack_def.max_stagnation_steps == 12

    f0 = np.zeros((64, 64), dtype=np.int32)
    f0[10:14, 10:14] = 2  # ego
    f0[10:14, 30:34] = 7  # switch
    f0[48:52, 48:52] = 5  # target

    sidecar = SphericalForkJEPASidecar(backbone_mode="online", seed=2026)
    tok = sidecar._get_cached_tokenization(f0, state_hash="s0", update_tracker=True, ego_colors={2})
    s_by_c = {s.color: s.slot_id for s in tok.slots if s.active}
    sidecar.causal_influence_matrix.fill(0.0)
    sidecar.causal_influence_matrix[s_by_c[7], s_by_c[5]] = 0.95

    # With active_macro_advancing=True: stagnation_steps stays 0 for 14 steps while ttl_remaining decrements!
    stack_pause = CausalSubgoalStack(max_depth=2, default_ttl=20, cooldown_steps=10)
    sg = stack_pause.maybe_synthesize_on_plateau(
        f0, target_colors={5}, jepa_sidecar=sidecar, ego_colors={2}, step_idx=0, state_hash="s0"
    )
    assert sg is not None
    for step in range(1, 15):
        pop = stack_pause.step_and_check_pop(
            f0, sidecar, step_idx=step, state_hash="s0", ego_colors={2}, active_macro_advancing=True
        )
        assert pop is None, f"Subgoal prematurely expired at step {step} while active_macro_advancing=True!"
    assert stack_pause.active_subgoal is not None
    assert stack_pause.active_subgoal.stagnation_steps == 0
    assert stack_pause.active_subgoal.ttl_remaining == 6  # TTL still decremented strictly per Theorem 15b!

    # With active_macro_advancing=False: stagnant subgoal expires once stagnation_steps reaches 12
    stack_exp = CausalSubgoalStack(max_depth=2, default_ttl=32, cooldown_steps=10)
    sg2 = stack_exp.maybe_synthesize_on_plateau(
        f0, target_colors={5}, jepa_sidecar=sidecar, ego_colors={2}, step_idx=0, state_hash="s0"
    )
    assert sg2 is not None
    popped_at = None
    for step in range(1, 20):
        pop = stack_exp.step_and_check_pop(
            f0, sidecar, step_idx=step, state_hash="s0", ego_colors={2}, active_macro_advancing=False
        )
        if pop == "expired":
            popped_at = step
            break
    assert popped_at == 13, f"Expected stagnation expiry after 1 init + 12 stagnant steps (13), got {popped_at}"


def test_v061_amendment5_deterministic_max_expansions_and_v05_primary_ordering():
    # 1. Deterministic max_expansions=48 regardless of time_budget_ms (1.0ms vs 500.0ms)
    f0 = np.zeros((64, 64), dtype=np.int32)
    f0[24:28, 24:28] = 2
    f0[4:8, 52:56] = 5
    f_win = f0.copy()
    f_win[4:8, 52:56] = 0

    def _step_open(fr: np.ndarray, ak: Any) -> Optional[np.ndarray]:
        if ak not in (1, 2, 3, 4):
            return None
        ys, xs = np.nonzero(fr == 2)
        if ys.size == 0:
            return None
        y0, x0 = int(ys.min()), int(xs.min())
        dy, dx = {1: (-4, 0), 2: (4, 0), 3: (0, -4), 4: (0, 4)}[int(ak)]
        ny, nx = y0 + dy, x0 + dx
        if not (0 <= ny <= 60 and 0 <= nx <= 60):
            return fr.copy()
        nxt = fr.copy()
        nxt[fr == 2] = 0
        nxt[ny : ny + 4, nx : nx + 4] = 2
        return nxt

    dist = CrossLevelRelationalGoalDistiller()
    dist.record_level_win(f0, f0, 4, f_win, level_idx=1, ego_colors={2})
    dist.reset_level_reference(f0, ego_colors={2})
    wm = SimpleNamespace(
        relational_dreamer=SimpleNamespace(
            ego_colors={2},
            wall_colors=set(),
            collectible_colors={5},
            kinematic_generators={1: (-4, 0, False), 2: (4, 0, False), 3: (0, -4, False), 4: (0, 4, False)},
        ),
        predict_action_outcome=_step_open,
        out_edges={},
        game_over_actions={},
        self_loops={},
    )
    h0 = hash_grid_fast(f0)
    p_tight = OptionLevelBeamPlanner(dist, CrossResetPrefixTabu(), max_macro_depth=5, time_budget_ms=1.0, max_expansions=48)
    p_wide = OptionLevelBeamPlanner(dist, CrossResetPrefixTabu(), max_macro_depth=5, time_budget_ms=500.0, max_expansions=48)
    r_tight = p_tight.plan_macro_sequence(f0, h0, [1, 2, 3, 4], wm, _step_open, min_improvement=0.01)
    r_wide = p_wide.plan_macro_sequence(f0, h0, [1, 2, 3, 4], wm, _step_open, min_improvement=0.01)
    assert p_tight.last_diagnostics["max_expansions"] == 48
    assert p_tight.last_diagnostics["macro_options_expanded"] == p_wide.last_diagnostics["macro_options_expanded"]
    if r_tight is not None and r_wide is not None:
        assert r_tight[0] == r_wide[0]

    # Explicit max_expansions=12 cap respected
    p_small = OptionLevelBeamPlanner(dist, CrossResetPrefixTabu(), max_macro_depth=5, max_expansions=12)
    p_small.plan_macro_sequence(f0, h0, [1, 2, 3, 4], wm, _step_open, min_improvement=0.99)
    assert p_small.last_diagnostics["max_expansions"] == 12
    assert p_small.last_diagnostics["macro_options_expanded"] <= 20  # depth-1 precompiled + <=12 cap

    # 2. Verify v0.5-primary / v0.6-fallback ordering on DarkSnailArc3Agent when subgoal stack is empty:
    #    If v05_beam_planner returns a plan with v05_best_h < 0.35 (good progress), v06_option_planner is NOT invoked!
    agent = DarkSnailArc3Agent(
        max_actions=40, seed=0, enable_v05_stall_solver=True, enable_v06_macro_causal=True
    )
    agent.current_game_id = "synthetic_a5"
    agent.current_level = 1
    agent.v05_stall_active = True
    assert agent.v05_goal_distiller is not None
    agent.v05_goal_distiller.record_level_win(f0, f0, 4, f_win, level_idx=1, ego_colors={2})
    agent.v05_goal_distiller.reset_level_reference(f0, ego_colors={2})

    call_log: List[str] = []
    assert agent.v05_beam_planner is not None and agent.v06_option_planner is not None

    def _stub_v05(*args: Any, **kwargs: Any) -> List[int]:
        call_log.append("v05")
        return [4, 4]

    def _stub_v06(*args: Any, **kwargs: Any) -> Any:
        call_log.append("v06")
        return ([4, 4, 4], {"macro_depth_used": 1, "best_h": 0.01, "step_expected_hashes": [h0, h0, h0]})

    agent.v05_beam_planner.plan_guided_sequence = _stub_v05  # type: ignore[method-assign]
    agent.v06_option_planner.plan_macro_sequence = _stub_v06  # type: ignore[method-assign]
    agent.world_model.predict_action_outcome = _step_open  # type: ignore[method-assign]
    obs = SimpleNamespace(
        frame=[f0],
        available_actions=[1, 2, 3, 4],
        levels_completed=1,
        state="NOT_FINISHED",
        game_id="synthetic_a5",
    )
    agent.choose_action([], obs)
    assert "v05" in call_log and call_log[0] == "v05", f"Expected v05_beam_planner to run FIRST, got {call_log}"
