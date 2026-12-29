"""
Unit, Invariant & Zero-Leakage Audit Suite for DarkSnail v0.5.0
(Option 3 Stall-Activated Goal Distiller + Option 4 Executable Goal-Predicate DSL).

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
from typing import Any, Dict, List, Optional

import numpy as np
import pytest
import torch
import torch.nn as nn

from darksnail.arc3 import DarkSnailArc3Agent
from darksnail.arc3_system2 import (
    GOAL_DSL_KINDS,
    GOAL_DSL_SYSTEM_PROMPT,
    Arc3System2Bridge,
    DSLRule,
    ObservedTransition,
    build_measured_guessed_briefing,
    compile_executable_goal_heuristic,
    eval_goal_predicate_distance,
    parse_dsl_hypotheses,
    verify_goal_predicate,
    verify_hypothesis_retrodiction,
    verify_rules_batch,
)
from darksnail.goal_distiller_v5 import (
    ActionEquivalencePruner,
    CrossLevelRelationalGoalDistiller,
    CrossResetPrefixTabu,
    StallGuidedBeamPlanner,
    extract_relational_grid_summary,
)
from darksnail.jepa_sidecar import SphericalForkJEPASidecar
from darksnail.synthetic_pomdp_curriculum import (
    GOAL_MECHANIC_FAMILIES,
    format_episode_prompt,
    generate_goal_dsl_curriculum,
)
from scripts.evaluate_darksnail_arc3 import PUBLIC_25_GAME_IDS, build_arg_parser

REPO_ROOT = Path(__file__).resolve().parent.parent


# ============================================================================
# Shared Lightweight Helpers / Mocks
# ============================================================================


class _GoalTok:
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


class _GoalProcessor:
    def __init__(self, tok: _GoalTok) -> None:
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


class _GoalVLMStub(nn.Module):
    def __init__(self, tok: _GoalTok, generated_text: str) -> None:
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


# ============================================================================
# Section 1: Option 4 — Executable Goal-Predicate DSL (All 6 Schemas)
# ============================================================================


def test_option4_parse_and_eval_all_six_goal_predicates():
    dsl_text = (
        "@goal_clear(color=4)\n"
        "@goal_contact(color_a=2, color_b=5)\n"
        "@goal_match_color_count(color_a=3, color_b=6)\n"
        "@goal_merge(color=7)\n"
        "@goal_align_bbox(color_a=2, color_b=8)\n"
        "@goal_sequence(first_color=4, then_color=9)\n"
        "@goal_match_pattern(color_a=3, color_b=6)\n"
        "@goal_uniform_color(color=4)\n"
    )
    rules = parse_dsl_hypotheses(dsl_text)
    parsed_kinds = [r.kind for r in rules]
    assert set(parsed_kinds) == set(GOAL_DSL_KINDS)
    by_kind = {r.kind: r for r in rules}

    # 1. goal_clear: pixel count decreases to 0 when color 4 is removed
    g0 = np.zeros((64, 64), dtype=np.int32)
    g0[10:14, 10:14] = 4
    g1 = np.zeros((64, 64), dtype=np.int32)
    g1[10:12, 10:12] = 4
    g2 = np.zeros((64, 64), dtype=np.int32)
    assert eval_goal_predicate_distance(by_kind["goal_clear"], g0) > eval_goal_predicate_distance(
        by_kind["goal_clear"], g1
    )
    assert eval_goal_predicate_distance(by_kind["goal_clear"], g2) == 0.0

    # 2. goal_contact: distance decreases as colors 2 & 5 approach, 0 on adjacency
    gc_far = np.zeros((64, 64), dtype=np.int32)
    gc_far[10:14, 10:14] = 2
    gc_far[10:14, 30:34] = 5
    gc_near = np.zeros((64, 64), dtype=np.int32)
    gc_near[10:14, 20:24] = 2
    gc_near[10:14, 30:34] = 5
    gc_touch = np.zeros((64, 64), dtype=np.int32)
    gc_touch[10:14, 26:30] = 2
    gc_touch[10:14, 30:34] = 5
    assert eval_goal_predicate_distance(by_kind["goal_contact"], gc_far) > eval_goal_predicate_distance(
        by_kind["goal_contact"], gc_near
    )
    assert eval_goal_predicate_distance(by_kind["goal_contact"], gc_touch) == 0.0

    # 3. goal_match_color_count: |n_a - n_b| == 0 when counts match
    gm_diff = np.zeros((64, 64), dtype=np.int32)
    gm_diff[5:9, 5:9] = 3  # 16 px
    gm_diff[20:22, 20:22] = 6  # 4 px
    gm_eq = np.zeros((64, 64), dtype=np.int32)
    gm_eq[5:9, 5:9] = 3
    gm_eq[20:24, 20:24] = 6
    assert eval_goal_predicate_distance(by_kind["goal_match_color_count"], gm_diff) == 12.0
    assert eval_goal_predicate_distance(by_kind["goal_match_color_count"], gm_eq) == 0.0

    # 4. goal_merge: two components -> >0; single connected component -> 0
    g_sep = np.zeros((64, 64), dtype=np.int32)
    g_sep[10:14, 10:14] = 7
    g_sep[10:14, 20:24] = 7
    g_one = np.zeros((64, 64), dtype=np.int32)
    g_one[10:14, 10:24] = 7
    assert eval_goal_predicate_distance(by_kind["goal_merge"], g_sep) > 0.0
    assert eval_goal_predicate_distance(by_kind["goal_merge"], g_one) == 0.0

    # 5. goal_align_bbox: identical bbox -> 0, displaced -> >0
    ga_off = np.zeros((64, 64), dtype=np.int32)
    ga_off[10:14, 10:14] = 2
    ga_off[20:24, 20:24] = 8
    ga_aligned = np.zeros((64, 64), dtype=np.int32)
    ga_aligned[20:24, 20:24] = 8
    # Same bbox via intertwined pixels
    ga_aligned[20, 20] = 2
    ga_aligned[23, 23] = 2
    assert eval_goal_predicate_distance(by_kind["goal_align_bbox"], ga_off) > 0.0
    assert eval_goal_predicate_distance(by_kind["goal_align_bbox"], ga_aligned) == 0.0

    # 6. goal_sequence: clearing first_color drops penalty strictly, clearing both reaches 0
    gs_both = np.zeros((64, 64), dtype=np.int32)
    gs_both[10:14, 10:14] = 4
    gs_both[30:34, 30:34] = 9
    gs_stage2 = np.zeros((64, 64), dtype=np.int32)
    gs_stage2[30:34, 30:34] = 9
    gs_done = np.zeros((64, 64), dtype=np.int32)
    d_both = eval_goal_predicate_distance(by_kind["goal_sequence"], gs_both)
    d_s2 = eval_goal_predicate_distance(by_kind["goal_sequence"], gs_stage2)
    d_done = eval_goal_predicate_distance(by_kind["goal_sequence"], gs_done)
    assert d_both > d_s2 > d_done == 0.0


def test_option4_verify_goal_predicate_accepts_valid_and_rejects_hallucinations():
    f_init = np.zeros((64, 64), dtype=np.int32)
    f_init[10:14, 10:14] = 2
    f_init[10:14, 30:34] = 5
    f_init[50:54, 50:54] = 8  # static uncontrollable wall

    f_mid = np.zeros((64, 64), dtype=np.int32)
    f_mid[10:14, 18:22] = 2
    f_mid[10:14, 30:34] = 5
    f_mid[50:54, 50:54] = 8

    f_win = np.zeros((64, 64), dtype=np.int32)
    f_win[10:14, 26:30] = 2
    f_win[10:14, 30:34] = 5
    f_win[50:54, 50:54] = 8

    obs = [
        ObservedTransition("s0", 4, "s1", prev_frame=f_init, next_frame=f_mid),
        ObservedTransition("s1", 4, "s2", prev_frame=f_mid, next_frame=f_win, level_advanced=True),
    ]
    prior_wins = [{"init_frame": f_init, "win_frame": f_win}]

    # Valid rule: @goal_contact(color_a=2, color_b=5)
    r_valid = parse_dsl_hypotheses("@goal_contact(color_a=2, color_b=5)")[0]
    ok, acc, sup = verify_goal_predicate(r_valid, obs, prior_win_transitions=prior_wins)
    assert ok is True and acc >= 0.99 and sup >= 1

    # Auto-dispatch via verify_hypothesis_retrodiction works out of the box
    ok_disp, _, _ = verify_hypothesis_retrodiction(
        r_valid, obs, strict_retrodiction=True, prior_win_transitions=prior_wins
    )
    assert ok_disp is True

    # Reject hallucinated color not present on non-bg H_nope
    r_halluc = parse_dsl_hypotheses("@goal_clear(color=13)")[0]
    ok_h, _, _ = verify_goal_predicate(r_halluc, obs, prior_win_transitions=prior_wins)
    assert ok_h is False

    # Reject uncontrollable predicate (static color 8 never changes)
    r_static = parse_dsl_hypotheses("@goal_clear(color=8)")[0]
    ok_s, _, _ = verify_goal_predicate(r_static, obs, prior_win_transitions=prior_wins)
    assert ok_s is False

    # Reject predicate contradicting prior win (distance strictly increased at win)
    f_win_bad = np.zeros((64, 64), dtype=np.int32)
    f_win_bad[10:14, 4:8] = 2  # moved FARTHER from color 5
    f_win_bad[10:14, 30:34] = 5
    f_win_bad[50:54, 50:54] = 8
    ok_bad, _, _ = verify_goal_predicate(
        r_valid, obs[:1], prior_win_transitions=[{"init_frame": f_init, "win_frame": f_win_bad}]
    )
    assert ok_bad is False

    # Compiled executable heuristic refuses unverified rules & compiles verified batch
    assert compile_executable_goal_heuristic([]) is None
    assert compile_executable_goal_heuristic([r_valid]) is None  # unverified guard
    verified_batch, _ = verify_rules_batch([r_valid, r_halluc, r_static], obs, prior_win_transitions=prior_wins)
    assert len(verified_batch) == 1
    h_fn = compile_executable_goal_heuristic(verified_batch)
    assert callable(h_fn)
    assert h_fn(f_init) > h_fn(f_mid) > h_fn(f_win) == 0.0
    assert len(getattr(h_fn, "rules", [])) == 1


def test_option4_bridge_goal_dsl_mode_briefing_and_cli_flags():
    f_init = np.zeros((64, 64), dtype=np.int32)
    f_init[10:14, 10:14] = 2
    f_init[10:14, 30:34] = 5
    f_mid = np.zeros((64, 64), dtype=np.int32)
    f_mid[10:14, 18:22] = 2
    f_mid[10:14, 30:34] = 5
    f_win = np.zeros((64, 64), dtype=np.int32)
    f_win[10:14, 26:30] = 2
    f_win[10:14, 30:34] = 5

    obs = [ObservedTransition("s0", 4, "s1", prev_frame=f_init, next_frame=f_mid)]
    prior_wins = [{"init_frame": f_init, "win_frame": f_win}]

    briefing = build_measured_guessed_briefing(
        state_summary={"state_hash": "s1"},
        recent_transitions=obs,
        invariants={},
        candidate_actions=[(0.8, 4, None)],
        extended_dsl=True,
        prior_win_summaries=["L1: c2 contacted c5"],
        goal_dsl_mode=True,
    )
    assert "PRIOR_LEVEL_WINS" in briefing
    assert "@goal_contact" in briefing or "@goal_clear" in briefing

    tok = _GoalTok()
    proc = _GoalProcessor(tok)
    stub = _GoalVLMStub(tok, "@goal_contact(color_a=2, color_b=5)\n\n")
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
        state_summary={"state_hash": "s1"},
        recent_transitions=obs,
        prior_win_transitions=prior_wins,
        prior_win_summaries=["L1: c2 contacted c5"],
        goal_dsl_mode=True,
    )
    assert stub.generate_calls == 1
    assert tok.last_enable_thinking is False
    assert tok.last_messages is not None
    assert GOAL_DSL_SYSTEM_PROMPT.split()[0] in str(tok.last_messages)
    assert len(res.verified_goal_rules) == 1
    assert callable(res.executable_goal_heuristic)
    assert res.executable_goal_heuristic(f_win) == 0.0
    assert res.diagnostics["verified_goal_rules_count"] == 1

    # reset_level_state clears level-local verified_goal_rules
    bridge.reset_level_state()
    assert bridge.get_verified_goal_rules() == []
    assert bridge.get_executable_goal_heuristic() is None

    # CLI flag parsing for v0.5 flags
    parser = build_arg_parser()
    defaults = parser.parse_args([])
    assert defaults.enable_v05_stall_solver is False
    assert defaults.enable_vlm_goal_dsl is False

    parsed = parser.parse_args(["--enable-v05-stall-solver", "--enable-vlm-goal-dsl"])
    assert parsed.enable_v05_stall_solver is True
    assert parsed.enable_vlm_goal_dsl is True


# ============================================================================
# Section 2: Option 3 — CrossLevelRelationalGoalDistiller, PrefixTabu & Beam
# ============================================================================


def test_option3_cross_level_relational_goal_distiller_predicates():
    # 1. Color elimination + component contact + centroid docking + ego reach rare color
    f_init = np.zeros((64, 64), dtype=np.int32)
    f_init[10:14, 10:14] = 2  # ego
    f_init[10:14, 40:44] = 5  # target/collectible
    f_init[50:54, 50:54] = 8  # static wall

    f_mid = np.zeros((64, 64), dtype=np.int32)
    f_mid[10:14, 24:28] = 2
    f_mid[10:14, 40:44] = 5
    f_mid[50:54, 50:54] = 8

    f_win = np.zeros((64, 64), dtype=np.int32)
    f_win[10:14, 40:44] = 2  # ego moved to target and eliminated color 5
    f_win[50:54, 50:54] = 8

    distiller = CrossLevelRelationalGoalDistiller()
    preds = distiller.record_level_win(
        f_init, f_mid, 4, f_win, level_idx=1, ego_colors={2}
    )
    kinds = {p.kind for p in preds}
    assert "color_eliminated" in kinds
    assert 4 in distiller.prior_winning_action_types
    assert len(distiller.get_prior_win_transitions()) == 1
    assert len(distiller.get_prior_win_summaries()) == 1

    # Level 2 reference with same target color 5 -> distance monotonically drops to 0 at win
    distiller.reset_level_reference(f_init)
    h_init = distiller.score_goal_distance(f_init)
    h_win = distiller.score_goal_distance(f_win)
    assert h_init > h_win == 0.0

    # 2. Symmetry-increase + subpanel-match + color_count_equalized induction
    f_sym_i = np.zeros((64, 64), dtype=np.int32)
    f_sym_i[6:22, 10:26] = 3  # asymmetric top half (256 px)
    f_sym_i[56:58, 10:14] = 6  # small color 6 (8 px)
    f_sym_w = f_sym_i.copy()
    f_sym_w[42:58, 10:26] = 3  # exact top-bottom mirror!
    f_sym_w[56:58, 10:14] = 3
    f_sym_w[2:18, 40:56] = 6  # equalize count with color 3? check tb_flip jump first
    f_sym_w_clean = np.zeros((64, 64), dtype=np.int32)
    f_sym_w_clean[6:22, 10:26] = 3
    f_sym_w_clean[42:58, 10:26] = 3  # exact tb_flip mirror of top half
    f_sym_i_clean = np.zeros((64, 64), dtype=np.int32)
    f_sym_i_clean[6:22, 10:26] = 3
    f_sym_i_clean[42:58, 10:26] = 9  # mismatched bottom half
    d_sym = CrossLevelRelationalGoalDistiller()
    preds_sym = d_sym.record_level_win(f_sym_i_clean, f_sym_i_clean, 1, f_sym_w_clean, level_idx=1)
    sym_kinds = {p.kind for p in preds_sym}
    assert "symmetry_increased" in sym_kinds or "subpanel_match" in sym_kinds


def test_option3_cross_reset_prefix_tabu_dead_closure_and_init_safety():
    tabu = CrossResetPrefixTabu(max_prefix_len=8)
    # Graph: init -> s_dead (via action 1), init -> s_open (via action 2)
    out_edges = {
        "init": {1: "s_dead", 2: "s_open"},
        "s_dead": {1: "s_trap"},
        "s_trap": {},
        "s_open": {},
    }
    untried = {"init": 0, "s_dead": 0, "s_trap": 0, "s_open": 2}

    # Episode 1 & 2 repeatedly go init --1--> s_dead --1--> s_trap -> tarjan_reset
    for _ in range(3):
        tabu.record_step("init", 1, "s_dead", is_new_state=False)
        tabu.record_step("s_dead", 1, "s_trap", is_new_state=False)
        tabu.record_reset(
            reason="tarjan_reset",
            init_hash="init",
            out_edges=out_edges,
            untried_counts_by_state=untried,
        )

    assert "s_trap" in tabu.dead_states
    assert "s_dead" in tabu.dead_states
    assert ("init", 1) in tabu.closed_edges
    assert ("init", 2) not in tabu.closed_edges

    # Repeated depth-0 trap gets strictly higher penalty than untried sibling
    p_trap = tabu.get_tabu_penalty("init", 1, init_hash="init", legal_actions_at_state=[1, 2])
    p_open = tabu.get_tabu_penalty("init", 2, init_hash="init", legal_actions_at_state=[1, 2])
    assert p_trap > p_open == 0.0

    # SAFETY INVARIANT: Last remaining legal exit from init_hash is NEVER banned (penalty == 0.0)
    p_last = tabu.get_tabu_penalty("init", 1, init_hash="init", legal_actions_at_state=[1])
    assert p_last == 0.0

    # Never closes the last remaining exit from init_hash during propagate_dead_closure
    tabu_single = CrossResetPrefixTabu()
    out_single = {"init": {1: "s_only"}, "s_only": {}}
    untried_single = {"init": 0, "s_only": 0}
    tabu_single.dead_states.add("s_only")
    tabu_single.propagate_dead_closure(out_single, untried_single, init_hash="init")
    assert ("init", 1) not in tabu_single.closed_edges


def test_option3_action_equivalence_pruner_and_guided_beam_with_vlm_fusion():
    # 1. Mixed-board ACTION6 click-flood detection & D4 orbit deduplication
    pruner = ActionEquivalencePruner()
    for i in range(15):
        pruner.record_outcome((6, 10 + i, 10), is_new_state=(i == 0))  # 1/15 = 6.7% yield
    pruner.record_outcome(4, is_new_state=True)  # 100% yield
    assert pruner.is_click_flooding([1, 2, 3, 4, 6]) is True
    assert pruner.is_click_flooding([6]) is False  # pure-click board is NOT flooding

    grid = np.zeros((64, 64), dtype=np.int32)
    # 4 identical 4x4 color-7 squares in symmetric positions (same D4 5x5 patch orbit)
    coords = [(10, 10), (10, 30), (30, 10), (30, 30)]
    cands: List[Any] = [(0.9, 4, None)]
    for cx, cy in coords:
        grid[cy - 2 : cy + 3, cx - 2 : cx + 3] = 7
        cands.append((0.8, (6, cx, cy), {"bbox": (cy - 2, cx - 2, cy + 2, cx + 2)}))
    pruned = pruner.prune_candidates(grid, cands, max_per_class=1, preserve_loci={(30, 30)})
    kept_actions = [ak for _, ak, _ in pruned]
    assert 4 in kept_actions  # discrete action preserved
    assert (6, 30, 30) in kept_actions  # preserve_loci preserved
    assert len(kept_actions) == 3  # discrete + 1 representative + 1 preserved locus

    # 2. StallGuidedBeamPlanner fuses relational H_goal + Option-4 VLM heuristic to solve 3-step goal
    f0 = np.zeros((64, 64), dtype=np.int32)
    f0[20:24, 10:14] = 2
    f0[20:24, 22:26] = 5  # 3 steps of +4px right reaches contact (22..26)

    def _step_fn(fr: np.ndarray, ak: Any) -> Optional[np.ndarray]:
        ys, xs = np.nonzero(fr == 2)
        if ys.size == 0:
            return None
        y0, x0 = int(ys.min()), int(xs.min())
        nxt = fr.copy()
        nxt[fr == 2] = 0
        dx = {4: 4, 3: -4}.get(ak, 0)
        dy = {2: 4, 1: -4}.get(ak, 0)
        ny, nx = y0 + dy, x0 + dx
        if 0 <= ny <= 60 and 0 <= nx <= 60:
            nxt[ny : ny + 4, nx : nx + 4] = 2
            return nxt
        return None

    f_win = f0.copy()
    f_win[20:24, 10:14] = 0
    f_win[20:24, 18:22] = 2  # adjacent to color 5 at 22..26!

    distiller = CrossLevelRelationalGoalDistiller()
    distiller.record_level_win(f0, f0, 4, f_win, level_idx=1, ego_colors={2})
    distiller.reset_level_reference(f0)

    r_vlm = parse_dsl_hypotheses("@goal_contact(color_a=2, color_b=5)")[0]
    f1 = _step_fn(f0, 4)
    assert f1 is not None
    v_batch, _ = verify_rules_batch(
        [r_vlm],
        [ObservedTransition("s0", 4, "s1", prev_frame=f0, next_frame=f1)],
        prior_win_transitions=[{"init_frame": f0, "win_frame": f_win}],
    )
    vlm_h = compile_executable_goal_heuristic(v_batch)
    assert callable(vlm_h)

    tabu = CrossResetPrefixTabu()
    planner = StallGuidedBeamPlanner(distiller, tabu, max_depth=4, beam_width=8)
    seq = planner.plan_guided_sequence(
        f0, "h0", [1, 2, 3, 4], _step_fn, vlm_goal_heuristic=vlm_h, min_improvement=0.10
    )
    assert seq is not None and len(seq) >= 1
    assert all(a == 4 for a in seq)

    # Optional H=6 JEPA rollout lookahead returns bounded finite score in [0, 1]
    sidecar = SphericalForkJEPASidecar(backbone_mode="online", seed=2026)
    la_score = planner.score_jepa_rollout_lookahead(f0, 4, sidecar, horizon=6)
    assert 0.0 <= la_score <= 1.0


def test_option3_agent_stall_activation_invariance_and_rng_isolation():
    torch.manual_seed(2026)
    base_agent = DarkSnailArc3Agent(max_actions=20, seed=0, enable_v05_stall_solver=False)
    torch.manual_seed(2026)
    v05_agent = DarkSnailArc3Agent(
        max_actions=20,
        seed=0,
        enable_v05_stall_solver=True,
        enable_vlm_goal_dsl=True,
    )

    # Zero global torch RNG leak between default v0.4 agent and v0.5 stall-solver agent
    for mod_name in ("cascade", "action_triad"):
        m_b = getattr(base_agent.world_model, mod_name)
        m_v = getattr(v05_agent.world_model, mod_name)
        for (n1, p1), (n2, p2) in zip(m_b.named_parameters(), m_v.named_parameters()):
            assert n1 == n2 and torch.equal(p1, p2), f"RNG leak in {mod_name}.{n1}"

    # Stall solver must NOT be active at Step 0 (Golden Architectural Rule!)
    diag = v05_agent.get_v05_diagnostics()
    assert isinstance(diag, dict)
    assert diag.get("enable_v05_stall_solver") is True
    assert diag.get("enable_vlm_goal_dsl") is True
    assert diag.get("stall_active_end") is False
    assert diag.get("stall_activations") == 0


# ============================================================================
# Section 3: Option 4b — Goal-DSL Synthetic Curriculum & v0.5 Colab Notebook
# ============================================================================


def test_option4b_goal_dsl_curriculum_all_six_families_and_zero_leakage():
    eps = generate_goal_dsl_curriculum(n_episodes=18, seed=2026, split="train")
    assert len(eps) == 18
    fams = {ep.mechanic_family for ep in eps}
    assert fams == set(GOAL_MECHANIC_FAMILIES)

    for ep in eps:
        assert ep.split == "train"
        assert "synthetic" in ep.source_tag.lower()
        assert len(ep.positive_dsl_completions) >= 1
        assert len(ep.hard_negative_dsl_completions) >= 1
        assert "PRIOR_LEVEL_WINS" in ep.briefing_text
        prompt = format_episode_prompt(ep)
        assert GOAL_DSL_SYSTEM_PROMPT.split()[0] in prompt

        # Every positive completion verifies 100% via verify_hypothesis_retrodiction
        pos_rules = parse_dsl_hypotheses(ep.positive_dsl_completions[0])
        assert len(pos_rules) >= 1
        for r in pos_rules:
            ok, acc, _ = verify_hypothesis_retrodiction(
                r, ep.transitions, strict_retrodiction=True
            )
            assert ok is True and acc >= 0.99, f"Positive failed for {ep.mechanic_family}: {r}"

        # Hard negative completions must be rejected
        for neg_txt in ep.hard_negative_dsl_completions:
            neg_rules = parse_dsl_hypotheses(neg_txt)
            if neg_rules:
                any_rejected = any(
                    not verify_hypothesis_retrodiction(
                        nr, ep.transitions, strict_retrodiction=True
                    )[0]
                    for nr in neg_rules
                )
                assert any_rejected, f"Hard negative unexpectedly passed: {neg_txt}"

    # Zero-leakage split guard
    for bad_split in ("eval", "test", "arc3", "held_out", "ka59", "sb26"):
        with pytest.raises(ValueError):
            generate_goal_dsl_curriculum(n_episodes=6, seed=2026, split=bad_split)


def test_v05_goal_solver_colab_notebook_valid_json_ast_and_dry_run():
    nb_path = REPO_ROOT / "notebooks" / "darksnail_v05_goal_solver_colab.ipynb"
    assert nb_path.is_file(), f"Missing v0.5 notebook: {nb_path}"

    nb = json.loads(nb_path.read_text(encoding="utf-8"))
    assert nb.get("nbformat") == 4
    cells = nb.get("cells")
    assert isinstance(cells, list) and len(cells) >= 8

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
            tree = ast.parse(cleaned, filename=f"darksnail_v05_goal_solver_colab.ipynb#cell_{idx}")
            if "parameters" in (meta.get("tags") or []):
                has_params_tag = True
                # Verify pure-literal parameter assignments (zero papermill parse warnings)
                for node in tree.body:
                    if isinstance(node, ast.Assign):
                        assert isinstance(node.value, ast.Constant), (
                            f"Non-literal parameter in Cell {idx}: {ast.dump(node)}"
                        )

    assert code_cells >= 5
    assert has_params_tag
    full_text = "\n".join(full_parts)
    for tok in (
        "SMOKE_TEST",
        "ARC3_SEED",
        "generate_goal_dsl_curriculum",
        "enable_v05_stall_solver",
        "enable_vlm_goal_dsl",
        "VerifierGatedAutoTuner",
        "load_hf_model_fast_from_gcs",
    ):
        assert tok in full_text, f"v0.5 notebook missing required reference: {tok}"

    runner = REPO_ROOT / "scripts" / "gcp_gpu_runner" / "run_headless_notebook.py"
    proc = subprocess.run(
        [sys.executable, str(runner), "--notebook", str(nb_path), "--dry-run"],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    assert proc.returncode == 0, f"v0.5 notebook --dry-run failed:\n{proc.stdout}\n{proc.stderr}"


# ============================================================================
# Section 4: Zero-Leakage & ARC3_INTEGRITY_MANIFEST Static Audit
# ============================================================================


def test_v05_zero_leakage_integrity_manifest_audit():
    """
    Strictly verifies ZERO hardcoded ARC-AGI-3 game IDs and ZERO reads of
    `arc_agi_3_environments` in production v0.5 solver / curriculum modules.
    """
    game_id_pattern = re.compile(
        r"""["'](""" + "|".join(re.escape(gid) for gid in PUBLIC_25_GAME_IDS) + r""")["']"""
    )
    checked_files = [
        REPO_ROOT / "darksnail" / "arc3_system2.py",
        REPO_ROOT / "darksnail" / "jepa_sidecar.py",
        REPO_ROOT / "darksnail" / "arc3.py",
        REPO_ROOT / "darksnail" / "goal_distiller_v5.py",
    ]
    for path in checked_files:
        assert path.is_file(), f"Missing expected v0.5 file: {path}"
        text = path.read_text(encoding="utf-8")
        hits = game_id_pattern.findall(text)
        assert not hits, f"ARC3_INTEGRITY_MANIFEST violation: hardcoded game IDs {hits} in {path.name}"
        assert "arc_agi_3_environments" not in text, (
            f"ARC3_INTEGRITY_MANIFEST violation: environment dir referenced in {path.name}"
        )

    # synthetic_pomdp_curriculum.py may list forbidden tokens in its zero-leakage guard,
    # so verify zero reads/references to `arc_agi_3_environments` there.
    curr_text = (REPO_ROOT / "darksnail" / "synthetic_pomdp_curriculum.py").read_text(encoding="utf-8")
    assert "arc_agi_3_environments" not in curr_text
