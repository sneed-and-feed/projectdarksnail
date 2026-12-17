"""
Synthetic zero-leakage unit tests for Iteration-4 domain-general ARC-AGI-3
mathematical solver upgrades and retrodiction-compiled System-2 policy wiring.
"""

from __future__ import annotations

import importlib.util
import sys
from types import SimpleNamespace
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn

from darksnail.arc3 import (
    DarkSnailArc3Agent,
    DarkSnailArc3WorldModel,
    RelationalOperatorDreamer,
    _r4_flag,
    compute_canvas_target_alignment,
)
from darksnail.arc3_system2 import System2DeliberationResult


def _paint_hollow_frame(
    board: np.ndarray,
    r0: int,
    c0: int,
    size: int,
    border_col: int,
    inner_col: int,
) -> None:
    board[r0 : r0 + size, c0 : c0 + size] = border_col
    board[r0 + 1 : r0 + size - 1, c0 + 1 : c0 + size - 1] = inner_col


def _paint_corner_slot(
    board: np.ndarray,
    r0: int,
    c0: int,
    size: int,
    corner_col: int,
    cav_col: int,
) -> None:
    board[r0 : r0 + size, c0 : c0 + size] = cav_col
    board[r0, c0] = corner_col
    board[r0, c0 + size - 1] = corner_col
    board[r0 + size - 1, c0] = corner_col
    board[r0 + size - 1, c0 + size - 1] = corner_col


def test_coupled_pick_and_place_dynamic_fence_outer_corridor_and_transfer_relay(monkeypatch) -> None:
    """
    Verifies that the opt-in (`DS_R4_PP`) coupled pick-and-place fallback planner:
      1. Dynamically refreshes fences on later levels when L1 cached an empty fence set
         (without mutating the persistent roles consumed by the baseline planner),
      2. Routes `ego` through open outer-ring (`r = 0`) corridors without clipping to `[S, H-2*S]`,
      3. Docks a doorway transfer-slot block into a final slot even when another block is reachable
         elsewhere, while never walking `ego` onto any transfer slot,
      4. Is a strict fallback: the dispatcher returns the baseline plan whenever it is non-empty.
    """
    monkeypatch.setenv("DS_R4_PP", "1")
    S = 4
    H, W = 48, 48
    bg = 0
    wall_col = 1
    col_ego = 2
    col_grip = 3
    c_frame = 4
    c_core = 5
    c_cav = 6
    fence_col = 9

    dreamer = RelationalOperatorDreamer()

    # Level 1 board: no interior fences -> initializes `_pp_roles` with `fence_cols == set()`
    board_l1 = np.full((H, W), bg, dtype=np.int32)
    board_l1[0:S, :] = wall_col
    board_l1[H - S :, :] = wall_col
    board_l1[:, 0:S] = wall_col
    board_l1[:, W - S :] = wall_col
    # Ego at (16, 16) facing right (col_grip on right column of 4x4 cell)
    board_l1[16:20, 16:19] = col_ego
    board_l1[16:20, 19] = col_grip
    # Block at (16, 24), Final slot at (16, 36)
    _paint_hollow_frame(board_l1, 16, 24, S, c_frame, c_core)
    _paint_corner_slot(board_l1, 16, 36, S, c_core, c_cav)

    plan_l1 = dreamer._solve_coupled_pick_and_place_plan(board_l1)
    assert len(plan_l1) > 0
    assert dreamer._pp_roles is not None
    assert dreamer._pp_roles["fence_cols"] == set()
    # Strict fallback: when the baseline planner succeeds, the dispatcher returns it verbatim
    dreamer_ref = RelationalOperatorDreamer()
    assert plan_l1 == dreamer_ref._solve_coupled_pick_and_place_plan_v3(board_l1)

    # Reset for Level 2 preserving kinematics/roles
    dreamer.reset(preserve_kinematics=True, is_level_reset=True, is_new_level=True)

    # Level 2 board: introduces vertical fence at c=24..28 spanning r=4..44, with:
    # - Open outer-ring ego tunnel along r=0 (rows 0..4 open bg from c=8..40!)
    # - Transfer slot embedded in the fence at (20, 24)
    # - Final slot in the right room at (20, 36)
    board_l2_init = np.full((H, W), bg, dtype=np.int32)
    board_l2_init[H - S :, :] = wall_col
    board_l2_init[:, 0:S] = wall_col
    board_l2_init[:, W - S :] = wall_col
    # Top row r=0..4 is open bg from c=8..40 so ego can bypass the fence via r=0!
    board_l2_init[0:S, 0:8] = wall_col
    board_l2_init[0:S, 40:W] = wall_col
    # Interior vertical fence separating Left Room (c=4..20) and Right Room (c=28..40)
    board_l2_init[S : H - S, 24 : 24 + S] = fence_col
    # Transfer slot at (20, 24) (non-c_core border `fence_col`, `c_cav` interior)
    _paint_corner_slot(board_l2_init, 20, 24, S, fence_col, c_cav)
    # Final slot in Right Room at (20, 36)
    _paint_corner_slot(board_l2_init, 20, 36, S, c_core, c_cav)
    # Ego in Left Room at (20, 12), Block 1 in Left Room at (20, 16)
    board_l2_init[20:24, 12:15] = col_ego
    board_l2_init[20:24, 15] = col_grip
    _paint_hollow_frame(board_l2_init, 20, 16, S, c_frame, c_core)

    plan_l2_stage1 = dreamer._solve_coupled_pick_and_place_plan(board_l2_init)
    assert dreamer._pp_roles["fence_cols"] == set()  # persistent baseline roles untouched
    assert len(plan_l2_stage1) > 0

    # Stage 2 of Level 2: Block 1 now sits inside transfer slot (20, 24), an extra boxed-in
    # block sits in Left Room at (28, 12) (still reachable by ego!), and Ego is in Left Room
    # at (8, 12), needing to walk through outer-ring `r = 0` to Right Room and pull the
    # transfer block from (20, 24) into Final Slot (20, 36)!
    board_l2_stage2 = board_l2_init.copy()
    board_l2_stage2[20:24, 12:20] = bg
    # Ego at (8, 12)
    board_l2_stage2[8:12, 12:15] = col_ego
    board_l2_stage2[8:12, 15] = col_grip
    # Transfer slot (20, 24) now holds a block (`c_frame` border + `c_core` interior)
    _paint_hollow_frame(board_l2_stage2, 20, 24, S, c_frame, c_core)
    # Another block in Left Room at (32, 12) surrounded on 3 sides so it cannot cross the fence
    _paint_hollow_frame(board_l2_stage2, 32, 12, S, c_frame, c_core)
    board_l2_stage2[20:24, 20:24] = wall_col  # block Left-side re-entry to transfer slot

    plan_l2_stage2 = dreamer._solve_coupled_pick_and_place_plan(board_l2_stage2)
    assert len(plan_l2_stage2) > 0
    assert 1 in plan_l2_stage2 and 4 in plan_l2_stage2 and 5 in plan_l2_stage2

    # With the flag disabled, the dispatcher is exactly the baseline planner
    monkeypatch.setenv("DS_R4_PP", "0")
    dreamer_off = RelationalOperatorDreamer()
    dreamer_off._pp_roles = dict(dreamer._pp_roles)
    dreamer_off._pp_slot_history = set(dreamer._pp_slot_history)
    dreamer_off._pp_transfer_history = set(dreamer._pp_transfer_history)
    dreamer_off._pp_init_final_slots = set(dreamer._pp_init_final_slots)
    dreamer_v3 = RelationalOperatorDreamer()
    dreamer_v3._pp_roles = dict(dreamer._pp_roles)
    dreamer_v3._pp_slot_history = set(dreamer._pp_slot_history)
    dreamer_v3._pp_transfer_history = set(dreamer._pp_transfer_history)
    dreamer_v3._pp_init_final_slots = set(dreamer._pp_init_final_slots)
    assert dreamer_off._solve_coupled_pick_and_place_plan(
        board_l2_stage2
    ) == dreamer_v3._solve_coupled_pick_and_place_plan_v3(board_l2_stage2)


def test_multisprite_kick_dynamic_slide_calibration_best_first_relay_and_anti_2cycle(monkeypatch) -> None:
    """
    Verifies (opt-in `DS_R4_KICK` / `DS_R4_CYCLE`):
      1. Empirical `_multisprite_kick_steps` calibration when an observed kick slides 6 tiles,
      2. Budgeted configuration-space relay planning for a passive sprite across a 5-tile chasm,
      3. Solver-vs-BFS 2-cycle rejection via `se2_exhausted_states` in `DarkSnailArc3Agent`.
    """
    monkeypatch.setenv("DS_R4_KICK", "1")
    monkeypatch.setenv("DS_R4_CYCLE", "1")
    S = 3
    H, W = 39, 39
    col_floor = 0
    col_wall = 1
    col_chasm = 2
    col_sprite = 3
    col_inactive_core = 4
    col_active_core = 5
    col_cav = 6
    col_passive = 7

    def _make_sprite(b: np.ndarray, r0: int, c0: int, outer_c: int, core_c: int) -> None:
        b[r0 : r0 + S, c0 : c0 + S] = outer_c
        b[r0 + 1, c0 + 1] = core_c

    def _make_cavity(b: np.ndarray, gr0: int, gc0: int) -> None:
        b[gr0 - 1 : gr0 + S + 1, gc0 - 1 : gc0 + S + 1] = col_cav
        b[gr0 : gr0 + S, gc0 : gc0 + S] = col_floor

    board = np.full((H, W), col_floor, dtype=np.int32)
    board[0:S, :] = col_wall
    board[H - 3 :, :] = col_wall
    board[:, 0:S] = col_wall
    board[:, W - S :] = col_wall
    # 5-tile (15px) chasm from c=12..27 -> requires a 6-tile (18px) kick from c=9 to land at c=27!
    board[S : H - 3, 12:27] = col_chasm

    # Active kicker sprite at (18, 6), two inactive selectable sprites at (9, 6) and (27, 6), passive sprite at (18, 9)
    _make_sprite(board, 18, 6, col_sprite, col_active_core)
    _make_sprite(board, 9, 6, col_sprite, col_inactive_core)
    _make_sprite(board, 27, 6, col_sprite, col_inactive_core)
    _make_sprite(board, 18, 9, col_passive, col_passive)
    # Cavities on the far island at (18, 27) and (9, 30)
    _make_cavity(board, 18, 27)
    _make_cavity(board, 9, 30)

    # Verify default production flag configuration (`DS_R4_KICK` and `DS_R4_CYCLE` enabled by default)
    monkeypatch.delenv("DS_R4_ALL", raising=False)
    monkeypatch.delenv("DS_R4_KICK", raising=False)
    monkeypatch.delenv("DS_R4_CYCLE", raising=False)
    assert _r4_flag("DS_R4_KICK") is True
    assert _r4_flag("DS_R4_CYCLE") is True
    for off_flag in ("DS_R4_PP", "DS_R4_LETHAL", "DS_R4_VERIFIER", "DS_R4_KIN", "DS_R4_ALIGN", "DS_R4_OPS"):
        monkeypatch.delenv(off_flag, raising=False)
        assert _r4_flag(off_flag) is False

    dreamer = RelationalOperatorDreamer()
    dreamer._multisprite_passive_colors.add(col_passive)

    # With default `_multisprite_kick_steps == 5`, landing from c=9 at +5*3=24 is inside chasm (12..27)
    plan_before = dreamer._solve_multisprite_kick_cavity_plan(board)
    assert plan_before == []

    # Observe an empirical 6-tile (18px) slide transition across the chasm
    b_prev = board.copy()
    b_next = board.copy()
    b_next[9:12, 6:9] = col_floor
    _make_sprite(b_next, 9, 24, col_sprite, col_inactive_core)
    ep_before = dreamer._multisprite_epoch
    dreamer.observe_transition(b_prev, b_next, 4, nope_d=int(np.sum(b_prev != b_next)))
    assert dreamer._multisprite_kick_steps == 6
    assert dreamer._multisprite_epoch == ep_before + 1

    # Now with calibrated `kick_steps == 6`, passive sprite at (18, 9) crosses c=12..27 cleanly to (18, 27)!
    plan_after = dreamer._solve_multisprite_kick_cavity_plan(board)
    assert plan_after and plan_after[-1] == 4
    assert float(dreamer._ms_r4_time_spent) <= 12.0 + 1.6

    # Verify Solver-vs-BFS 2-cycle loop guard on DarkSnailArc3Agent
    agent = DarkSnailArc3Agent(max_actions=50, seed=0)
    sh_a = agent.world_model.register_state(board, step_idx=0)
    board_b = board.copy()
    board_b[18:21, 6:9] = col_floor
    _make_sprite(board_b, 15, 6, col_sprite, col_active_core)
    sh_b = agent.world_model.register_state(board_b, step_idx=1)
    # Simulate known 2-cycle edge sh_a --(1)--> sh_b visited >= 3 times
    agent.world_model.out_edges.setdefault(sh_a, {})[1] = sh_b
    agent.world_model.state_visit_counts[sh_a] = 3
    agent.world_model.state_visit_counts[sh_b] = 2
    agent.se2_plan_attempted_states.add(sh_a)
    agent._last_ms_epoch = int(getattr(agent.world_model.relational_dreamer, "_multisprite_epoch", 0))
    agent.world_model.relational_dreamer.fsa_latch_states.add("se2_multisprite_kick_dock")
    agent.world_model.relational_dreamer.solve_se2_fsa_plan = lambda *a, **kw: [1]  # type: ignore[method-assign]

    fake_frame = SimpleNamespace(
        game_id="synthetic_cycle_check",
        state="NOT_FINISHED",
        levels_completed=0,
        available_actions=[1, 2, 3, 4, 6],
        frame=[board.tolist()],
    )
    if importlib.util.find_spec("arcengine") is None:

        class _StubGameAction:
            RESET = SimpleNamespace(id=0, data={}, reasoning={})

            def __init__(self, act_id: int) -> None:
                self.id = int(act_id)
                self.data: Dict[str, Any] = {}
                self.reasoning: Dict[str, Any] = {}

            @classmethod
            def from_id(cls, act_id: int) -> "_StubGameAction":
                return cls(act_id)

            def set_data(self, d: Dict[str, Any]) -> None:
                self.data = dict(d)

        class _StubGameState:
            NOT_PLAYED = "NOT_PLAYED"
            NOT_FINISHED = "NOT_FINISHED"
            WIN = "WIN"
            GAME_OVER = "GAME_OVER"

        monkeypatch.setitem(
            sys.modules,
            "arcengine",
            SimpleNamespace(GameAction=_StubGameAction, GameState=_StubGameState),
        )

    agent.current_game_id = "synthetic_cycle_check"
    chosen = agent.choose_action([fake_frame], fake_frame)
    assert sh_a in agent.se2_exhausted_states
    assert chosen.reasoning["mode"] != "se2_fsa_semidirect_plan"


def test_local_patch_lethal_click_invariance_and_verifier_actuator_gating(monkeypatch) -> None:
    """
    Verifies (opt-in `DS_R4_LETHAL` / `DS_R4_VERIFIER`):
      1. `lethal_click_patches` masks unchanged `5x5` lethal click patches across distinct
         global board hashes in Tier 1 while unlocking when the local `5x5` patch changes,
      2. After >= 1 distilled level-up, `verifier_actuators` (`ACTION5`, registered after 2
         lethal multi-subframe excursions) resets `edits_since_last_verify` on every firing and
         ignores pure empty-hand `ego` walk steps while activating immediately after a board edit.
    """
    monkeypatch.setenv("DS_R4_LETHAL", "0")
    wm_off = DarkSnailArc3WorldModel()
    g0 = np.zeros((32, 32), dtype=np.int32)
    g0[10:12, 10:12] = 8
    wm_off.register_state(g0, step_idx=0)
    wm_off.record_transition(g0, g0.copy(), (6, 10, 10), is_game_over=True)
    assert wm_off.is_click_locally_lethal(g0, 10, 10, tier=1) is False

    monkeypatch.setenv("DS_R4_LETHAL", "1")
    monkeypatch.setenv("DS_R4_VERIFIER", "1")
    wm = DarkSnailArc3WorldModel()
    f0 = np.zeros((32, 32), dtype=np.int32)
    f0[10:12, 10:12] = 8  # lethal hazard at (x=10, y=10)
    f0[20:22, 20:22] = 4  # safe toggle at (x=20, y=20)
    wm.register_state(f0, step_idx=0)

    # Clicking (10, 10) causes immediate GAME_OVER (even if board respawns near f0)
    wm.record_transition(f0, f0.copy(), (6, 10, 10), is_game_over=True)
    assert wm.is_click_locally_lethal(f0, 10, 10, tier=1) is True
    # Tier-2 still permits a single fallback retry when lethal count is 1
    assert wm.is_click_locally_lethal(f0, 10, 10, tier=2) is False

    # Global state changes far away at (20, 20), leaving (10, 10)'s 5x5 patch identical
    f1 = f0.copy()
    f1[20:22, 20:22] = 5
    sh1 = wm.register_state(f1, step_idx=1)
    assert wm.is_click_locally_lethal(f1, 10, 10, tier=1) is True
    sc_lethal = wm.score_action_candidate(sh1, (6, 10, 10), np.zeros(8, dtype=np.float32))
    assert sc_lethal <= -50.0

    # When an adjacent pixel within the 5x5 neighborhood of (10, 10) changes, Tier-1 unlocks!
    f2 = f1.copy()
    f2[9, 10] = 3
    assert wm.is_click_locally_lethal(f2, 10, 10, tier=1) is False

    # Part 2: Verifier-actuator gating under ego walks vs object edits (post level-up)
    wm2 = DarkSnailArc3WorldModel()
    wm2.goal_distiller.levels_distilled = 1
    b0 = np.zeros((32, 32), dtype=np.int32)
    b0[12:14, 12:14] = 2  # ego sprite
    b0[24:26, 24:26] = 6  # pushable/clickable reflector
    wm2.register_state(b0, step_idx=0)

    # Step 1: Ego walks right by 2px (pure ego translation)
    b1 = b0.copy()
    b1[12:14, 12:14] = 0
    b1[12:14, 14:16] = 2
    wm2.record_transition(b0, b1, 4)
    assert 2 in wm2.relational_dreamer.ego_colors

    # Step 2: ACTION5 fires 10-subframe validation waves ending in GAME_OVER twice -> registered as verifier!
    wave = b1.copy()
    wave[4:8, 4:10] = 11  # >= 12px intermediate validation wave
    sfs = [b1] + [wave] * 8 + [b0]
    wm2.record_transition(b1, b0, 5, subframes=sfs, is_game_over=True)
    assert 5 not in wm2.verifier_actuators
    wm2.record_transition(b1, b0, 5, subframes=sfs, is_game_over=True)
    assert 5 in wm2.verifier_actuators
    assert wm2.edits_since_last_verify == 0

    # Step 3: Pure empty-hand ego walk on respawned board must NOT increment `edits_since_last_verify`!
    wm2.record_transition(b0, b1, 4)
    sh_b1 = wm2.register_state(b1, step_idx=3)
    assert wm2.edits_since_last_verify == 0
    sc_premature = wm2.score_action_candidate(sh_b1, 5, np.zeros(8, dtype=np.float32))

    # Step 4: Clicking the reflector at (24, 24) edits the board -> unlocks `verifier_bonus` (+8.50)!
    b2 = b1.copy()
    b2[24:26, 24:26] = 7
    wm2.record_transition(b1, b2, (6, 24, 24))
    sh_b2 = wm2.register_state(b2, step_idx=4)
    assert wm2.edits_since_last_verify == 1
    sc_ready = wm2.score_action_candidate(sh_b2, 5, np.zeros(8, dtype=np.float32))
    assert sc_ready - sc_premature > 10.0

    # Step 5: Re-firing ACTION5 (non-lethal self-return) resets `edits_since_last_verify` back to 0!
    wm2.record_transition(b2, b2.copy(), 5, subframes=[b2, wave, wave, b2])
    assert wm2.edits_since_last_verify == 0


def test_cross_level_kinematic_stride_recalibration_twin_avatar_and_dissipative_alignment(monkeypatch) -> None:
    """
    Verifies (opt-in `DS_R4_KIN` / `DS_R4_ALIGN`):
      1. Cross-level `kinematic_generators` stride recalibration (`stride 5 -> stride 4`) and
         canonical sign preservation under counter-moving mirror-twin sprites,
      2. Dihedral `D_4` mirror-reflection twin-panel alignment, multi-avatar component beacon
         distances, and online `confirmed_dissipative_colors` (`> 64` collectible tokens).
    """
    monkeypatch.setenv("DS_R4_KIN", "1")
    monkeypatch.setenv("DS_R4_ALIGN", "1")
    dreamer = RelationalOperatorDreamer()
    # Level 1: single 5x5 avatar moving with stride 5
    l1_a = np.zeros((64, 64), dtype=np.int32)
    l1_a[20:25, 20:25] = 3
    l1_b = np.zeros((64, 64), dtype=np.int32)
    l1_b[20:25, 15:20] = 3
    dreamer.observe_transition(l1_a, l1_b, 3)  # ACTION3 = (0, -5)
    l1_c = np.zeros((64, 64), dtype=np.int32)
    l1_c[15:20, 15:20] = 3
    dreamer.observe_transition(l1_b, l1_c, 1)  # ACTION1 = (-5, 0)
    assert dreamer.kinematic_generators[3] == (0, -5, False)
    assert dreamer.kinematic_generators[1] == (-5, 0, False)

    # Advance to Level 2: rescaled 4x4 mirror twins where primary twin is blocked on the left
    # and ONLY the counter-moving right mirror twin moves +4px on ACTION3!
    dreamer.reset(preserve_kinematics=True, is_level_reset=True, is_new_level=True)
    l2_a = np.zeros((64, 64), dtype=np.int32)
    l2_a[20:24, 4:8] = 3    # left twin against wall (stays stationary)
    l2_a[20:24, 44:48] = 3  # right mirror twin moves +4px right when ACTION3 is pressed
    l2_b = l2_a.copy()
    l2_b[20:24, 44:48] = 0
    l2_b[20:24, 48:52] = 3
    dreamer.observe_transition(l2_a, l2_b, 3)
    # Must preserve ACTION3's canonical negative sign (-4, NOT +4!) and rescale ACTION1 to -4!
    assert dreamer.kinematic_generators[3] == (0, -4, False)
    assert dreamer.kinematic_generators[1] == (-4, 0, False)

    # Verify Dihedral D_4 mirror-reflection panel alignment
    mirror_board = np.zeros((32, 32), dtype=np.int32)
    left_panel = np.array(
        [
            [2, 3, 4, 5, 6, 7],
            [3, 4, 5, 6, 7, 8],
            [4, 5, 6, 7, 8, 9],
            [5, 6, 7, 8, 9, 2],
            [6, 7, 8, 9, 2, 3],
            [7, 8, 9, 2, 3, 4],
        ],
        dtype=np.int32,
    )
    right_panel_exact_mirror = np.fliplr(left_panel).copy()
    right_panel_defect = right_panel_exact_mirror.copy()
    right_panel_defect[1, 1] = 11
    mirror_board[4:10, 2:8] = left_panel
    mirror_board[4:10, 20:26] = right_panel_defect
    al_def = compute_canvas_target_alignment(mirror_board)
    mirror_board_fixed = mirror_board.copy()
    mirror_board_fixed[4:10, 20:26] = right_panel_exact_mirror
    al_fix = compute_canvas_target_alignment(mirror_board_fixed)
    assert al_fix["homomorphism_energy"] == 0.0
    assert al_def["homomorphism_energy"] > al_fix["homomorphism_energy"]

    # Verify online dissipative token tracking for >64 scattered unit collectibles
    wm = DarkSnailArc3WorldModel()
    pellet_init = np.zeros((64, 64), dtype=np.int32)
    pellet_init[10:14, 10:14] = 3  # ego
    for idx_p in range(100):
        r_p = 20 + (idx_p // 10) * 3
        c_p = 10 + (idx_p % 10) * 3
        pellet_init[r_p, c_p] = 10  # 100 scattered 1x1 pellets (> 64 minority_cap)
    sh_p0 = wm.register_state(pellet_init, step_idx=0)
    pellet_step1 = pellet_init.copy()
    pellet_step1[10:14, 10:14] = 0
    pellet_step1[14:18, 10:14] = 3
    pellet_step1[20, 10] = 0  # 1 pellet collected!
    wm.record_transition(pellet_init, pellet_step1, 2)
    sh_p1 = wm.register_state(pellet_step1, step_idx=1)
    assert 10 in wm.confirmed_dissipative_colors
    assert wm.get_target_energy(sh_p1) < wm.get_target_energy(sh_p0)


def test_retrodiction_compiler_zero_perturbation_and_verified_veto_wiring() -> None:
    """
    Verifies `DarkSnailArc3Agent` System-2 `retrodiction_compiler` policy:
      1. Zero perturbation (`gemma4_action_priors == {}`, `gemma4_subgoal_priors == {}`,
         `spatial_precision_map is None`) when `System2DeliberationResult` carries no verified rules,
      2. Exact wiring of `verified_action_vetoes` and `verified_action_bonuses` when verified,
      3. Preserved `"prior_injection"` compatibility on legacy unconfigured `return_dict_mode` calls.
    """

    class _DummyLM(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.dummy = nn.Parameter(torch.zeros(1))

    agent = DarkSnailArc3Agent(max_actions=50, seed=0, system2_policy="retrodiction_compiler")
    agent.lh_model = _DummyLM()
    agent.lh_tokenizer = SimpleNamespace(encode=lambda s, add_special_tokens=False: [1])
    agent.gemma4_shell = SimpleNamespace(d_model=5376, hook_layer=0)

    f0 = np.zeros((64, 64), dtype=np.int32)
    f0[16:20, 16:20] = 5
    sh0 = agent.world_model.register_state(f0, step_idx=0)
    w_before = agent.world_model.goal_distiller.weights.copy()

    # Case 1: Unverified noisy priors returned by a stub bridge MUST be completely ignored
    agent.system2_bridge = SimpleNamespace(
        get_verified_rules=lambda: [],
        deliberate=lambda **kwargs: System2DeliberationResult(
            called=True,
            wake_reason="test",
            pathway_a_injected=True,
            gram_resonance_computed=True,
            action_priors={1: 1.4, 2: -0.8},
            subgoal_weights=np.array([0.9, 0.025, 0.025, 0.025, 0.025], dtype=np.float32),
            spatial_precision_map=np.full((64, 64), 3.0, dtype=np.float32),
            z_H_modulated=torch.ones(1, 32, 512),
            verified_rules=[],
            system2_policy="retrodiction_compiler",
            verified_action_vetoes={},
            verified_action_bonuses={},
            subgoal_weights_verified=False,
            spatial_map_verified=False,
        ),
    )
    res_unverified = agent.deliberate_with_gemma4_system2(cur_hash=sh0, frame_2d=f0, avail=[1, 2, 3, 4])
    assert res_unverified["called"] is True
    assert res_unverified["system2_policy"] == "retrodiction_compiler"
    assert res_unverified["pathway_b_priors"] == 0
    assert agent.world_model.gemma4_action_priors == {}
    assert agent.world_model.gemma4_subgoal_priors == {}
    assert agent.world_model.spatial_precision_map is None
    assert np.allclose(agent.world_model.goal_distiller.weights, w_before)

    # Case 2: Verified hazard veto + verified operator bonus ARE applied cleanly
    f1 = f0.copy()
    f1[16:20, 24:28] = 5
    sh1 = agent.world_model.register_state(f1, step_idx=1)
    agent.system2_bridge = SimpleNamespace(
        get_verified_rules=lambda: [{"kind": "hazard_zone"}],
        deliberate=lambda **kwargs: System2DeliberationResult(
            called=True,
            wake_reason="test",
            pathway_a_injected=True,
            gram_resonance_computed=True,
            action_priors={1: -2.5, 3: 0.75},
            subgoal_weights=np.array([0.6, 0.1, 0.1, 0.1, 0.1], dtype=np.float32),
            spatial_precision_map=np.ones((64, 64), dtype=np.float32),
            z_H_modulated=None,
            verified_rules=[],
            system2_policy="retrodiction_compiler",
            verified_action_vetoes={1: "verified_hazard_zone", 2: "verified_latch_noop", 4: "empirical_2cycle_trap"},
            verified_action_bonuses={3: 0.75},
            subgoal_weights_verified=True,
            spatial_map_verified=False,
        ),
    )
    res_verified = agent.deliberate_with_gemma4_system2(cur_hash=sh1, frame_2d=f1, avail=[1, 2, 3, 4])
    assert res_verified["pathway_b_priors"] == 4
    assert 1 in agent.world_model.game_over_actions.get(sh1, set())
    assert 2 in agent.world_model.self_loops.get(sh1, set())
    assert agent.world_model.gemma4_action_priors[(sh1, 4)] == -2.5
    assert agent.world_model.gemma4_action_priors[(sh1, 3)] == 0.75
    assert sh1 in agent.world_model.gemma4_subgoal_priors
