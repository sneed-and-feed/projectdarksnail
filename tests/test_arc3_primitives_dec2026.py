"""
Purely synthetic mathematical unit tests for Project DarkSnail Dec-2026 ARC-3 Core,
Dynamical, Topological, Algebraic, Readout, Shell, and System-2 Bridge upgrades.

Zero game IDs, zero external dataset files, 100% domain-general synthetic 2D grids
and transition graphs.
"""

from __future__ import annotations

import math
from types import SimpleNamespace

import numpy as np
import pytest
import torch
import torch.nn as nn

from darksnail.arc3 import (
    ContactGraphSheaf,
    DarkSnailArc3Agent,
    DarkSnailArc3WorldModel,
    RelationalOperatorDreamer,
    TemporalClockContentSplitter,
    TropicalStateLatchSheaf,
    compile_chrobak_normal_form,
    compute_basic_2sym_tropical_polynomials,
    compute_first_betti_cavities,
    compute_incremental_h1_obstruction,
    compute_petri_net_incidence_invariants,
    compute_restart_pomdp_threshold,
    compute_tarjan_scc,
    compute_tik_tangent_projector,
    compute_topological_invariants,
    compute_topological_symmetry_potential,
    hungarian_linear_assignment,
    solve_gfq_linear_system,
    step_rank2_so16_cayley_rotor,
)
from darksnail.readout import SlowFastTriadCascade
from darksnail.shell import BeltramiCallosalShell


def test_gfq_linear_system_and_abelian_true_residual_planner() -> None:
    """
    Verifies:
      1. Exact finite-field GF(q) Gaussian elimination over prime moduli q in {2, 3, 5}.
      2. `synthesize_abelian_jacobian_plan` uses the true target residual `r* = G* - C_t`
         and solves a coupled non-myopic GF(2) toggle puzzle without 1-step descent lockout.
      3. Sparse operator compression handles > 8 actuators (20 actuators) on Level 1 cold start.
    """
    # 1. Exact GF(2), GF(3), GF(5) solves
    A2 = np.array([[1, 1, 0], [0, 1, 1], [1, 0, 0]], dtype=np.int64)
    x2_true = np.array([1, 0, 1], dtype=np.int64)
    b2 = (A2 @ x2_true) % 2
    x2_sol = solve_gfq_linear_system(A2, b2, q=2)
    assert x2_sol is not None
    assert np.array_equal((A2 @ x2_sol) % 2, b2)

    A3 = np.array([[1, 2, 0], [2, 1, 1], [0, 1, 2]], dtype=np.int64)
    x3_true = np.array([2, 1, 2], dtype=np.int64)
    b3 = (A3 @ x3_true) % 3
    x3_sol = solve_gfq_linear_system(A3, b3, q=3)
    assert x3_sol is not None
    assert np.array_equal((A3 @ x3_sol) % 3, b3)

    A5 = np.array([[2, 1, 3], [1, 4, 2], [3, 2, 1]], dtype=np.int64)
    x5_true = np.array([4, 3, 2], dtype=np.int64)
    b5 = (A5 @ x5_true) % 5
    x5_sol = solve_gfq_linear_system(A5, b5, q=5)
    assert x5_sol is not None
    assert np.array_equal((A5 @ x5_sol) % 5, b5)

    # Inconsistent system over GF(2) returns None
    A_inc = np.array([[1, 1], [1, 1]], dtype=np.int64)
    b_inc = np.array([0, 1], dtype=np.int64)
    assert solve_gfq_linear_system(A_inc, b_inc, q=2) is None

    # 2. Coupled 2-button overlapping GF(2) toggle puzzle where clicking only one button
    # creates an overlap discrepancy that the second button cancels (requires true r* = G* - C_t).
    wm = DarkSnailArc3WorldModel()
    f0 = np.full((32, 32), 2, dtype=np.int32)
    # Regions A=[8:12, 8:12], B=[8:12, 12:16], C=[8:12, 16:20]
    # Op1 toggles A and B (2 <-> 9); Op2 toggles B and C (2 <-> 9); Op3 toggles C only.
    # Target G* has A=9, B=2, C=9 -> unique GF(2) solution is {Op1, Op2} (NOT Op3, NOT sum of all ops!).
    f_op1 = f0.copy()
    f_op1[8:12, 8:16] = 9
    f_op2 = f0.copy()
    f_op2[8:12, 12:20] = 9
    f_op3 = f0.copy()
    f_op3[8:12, 16:20] = 9

    wm.record_transition(f0, f_op1, action_key=(6, 4, 4))
    wm.record_transition(f0, f_op2, action_key=(6, 10, 4))
    wm.record_transition(f0, f_op3, action_key=(6, 16, 4))

    g_star = f0.copy()
    g_star[8:12, 8:12] = 9
    g_star[8:12, 16:20] = 9

    plan = wm.synthesize_abelian_jacobian_plan(
        f0,
        candidate_actions=[(6, 4, 4), (6, 10, 4), (6, 16, 4)],
        target_frame_2d=g_star,
        max_steps=4,
    )
    assert set(plan) == {(6, 4, 4), (6, 10, 4)}
    assert len(plan) == 2

    # 3. Sparse operator compression on 20 operators (> 8)
    pool_20 = []
    for i in range(20):
        vec = np.zeros(64, dtype=np.float32)
        vec[i % 10] = 1.0
        pool_20.append(((6, i, 0), None, vec, f0))
    compressed = wm._compress_sparse_operator_pool(pool_20, max_basis=10)
    assert len(compressed) == 10


def test_unstranded_tropical_sheaf_chrobak_and_petri_net_invariants() -> None:
    """
    Verifies:
      1. `TropicalStateLatchSheaf.shortest_tropical_path` is actively consulted inside
         `find_shortest_path_to_frontier` even when `out_edges` is NON-empty.
      2. Tropical Chrobak Normal Form (`compile_chrobak_normal_form`) detects exact stem+cycle
         parameters and prunes frontier paths exceeding `remaining_ticks`.
      3. Petri-Net Incidence Kernel (`compute_petri_net_incidence_invariants`) computes exact
         orthogonal projectors onto conserved P-invariants (`ker B^T`) and cyclic T-invariants (`ker B`).
    """
    # 1. Unstranded tropical path when out_edges is non-empty
    wm = DarkSnailArc3WorldModel()
    wm.out_edges["s0"] = {1: "s_dead"}  # Non-empty out_edges that does NOT reach frontier "s_goal"
    wm.tropical_sheaf.observe_transition(
        "s0", "s1", action_key=2, latch_prev="l0", latch_next="l1", cost=1.0
    )
    wm.tropical_sheaf.observe_transition(
        "s1", "s_goal", action_key=3, latch_prev="l1", latch_next="l2", cost=1.0
    )
    res = wm.find_shortest_path_to_frontier("s0", {"s_goal": 10.0})
    assert res is not None
    assert res[0] == "s_goal"
    assert res[1] == [2, 3]

    # 2. Tropical Chrobak Normal Form & timer-phase pruning
    trace = [100, 99, 10, 20, 30, 10, 20, 30]
    chrobak = compile_chrobak_normal_form(trace)
    assert chrobak["stem_len"] == 2
    assert chrobak["cycle_len"] == 3
    assert chrobak["max_safe_horizon"] == 5

    # Path of length 2 is pruned when remaining_ticks=3 (safety_margin=2 -> max feasible 1)
    assert wm.tropical_sheaf.is_timer_phase_feasible(path_len=2, remaining_ticks=3) is False
    assert wm.tropical_sheaf.is_timer_phase_feasible(path_len=2, remaining_ticks=6) is True
    pruned = wm.find_shortest_path_to_frontier("s0", {"s_goal": 10.0}, remaining_ticks=3)
    assert pruned is None

    # 3. Petri-Net Incidence Kernel: 3 places, 3 transitions forming a mass-conserving cycle
    # T0: P0 -> P1, T1: P1 -> P2, T2: P2 -> P0
    # Conserved P-invariant: w = [1, 1, 1]^T (total mass constant);
    # Cyclic zero-net T-invariant: x = [1, 1, 1]^T (T0 + T1 + T2 returns to start).
    B = np.array(
        [
            [-1.0, 0.0, 1.0],
            [1.0, -1.0, 0.0],
            [0.0, 1.0, -1.0],
        ],
        dtype=np.float64,
    )
    inv = compute_petri_net_incidence_invariants(B)
    assert inv["rank"] == 2
    assert inv["dim_p_inv"] == 1
    assert inv["dim_t_inv"] == 1
    pi_p = inv["pi_p_inv"]
    pi_t = inv["pi_t_inv"]
    # Exact projection properties: idempotent, symmetric, annihilating B / B^T
    assert np.allclose(pi_p @ pi_p, pi_p, atol=1e-10)
    assert np.allclose(pi_t @ pi_t, pi_t, atol=1e-10)
    assert np.allclose(pi_p.T @ B, 0.0, atol=1e-10)
    assert np.allclose(B @ pi_t, 0.0, atol=1e-10)


def test_tri_channel_splitter_kcycle_blinkers_patrols_and_subframe_wave_mask() -> None:
    """
    Verifies:
      1. Exact 2-tick blinker toggling across distinct actions is quarantined into
         `periodic_nuisance_mask` / `clock_mask` instead of locking into `reversible_mask`,
         while controllable sprite has higher action advantage and remains in `H_nope`.
      2. Mass-conserving autonomous patrol (`Delta M_c == 0`) translating independently of
         distinct actions is quarantined into `exogenous_patrol_mask` / `clock_mask`.
      3. `record_transition` retains the exact 2D boolean spatial mask of intermediate
         subframe validation waves (`subframes[1:-1]`).
    """
    splitter = TemporalClockContentSplitter()
    base = np.full((32, 32), 1, dtype=np.int32)

    def make_frame(step: int, ego_x: int, patrol_x: int) -> np.ndarray:
        f = base.copy()
        # 2-tick blinker at (4:6, 4:6) alternating colors 7 <-> 8 every step regardless of action
        f[4:6, 4:6] = 7 if (step % 2 == 0) else 8
        # Autonomous mass-conserving 2x2 patrol of color 12 shifting +2 cols every step
        f[24:26, patrol_x : patrol_x + 2] = 12
        # Controllable 3x3 ego sprite of color 14 (moves ONLY on action 4!)
        f[14:17, ego_x : ego_x + 3] = 14
        return f

    ego_x = 10
    patrol_x = 4
    f_prev = make_frame(0, ego_x, patrol_x)
    splitter.initialize_level(f_prev)

    actions_seq = [1, 4, 2, 3, 4, 1]
    for step, act in enumerate(actions_seq, start=1):
        if act == 4:
            ego_x += 3
        patrol_x += 2
        f_next = make_frame(step, ego_x, patrol_x)
        splitter.observe_transition(f_prev, f_next, action_key=act)
        f_prev = f_next

    assert splitter.periodic_nuisance_mask is not None
    assert bool(np.all(splitter.periodic_nuisance_mask[4:6, 4:6]))
    assert splitter.clock_mask is not None
    assert bool(np.all(splitter.clock_mask[4:6, 4:6]))
    assert not bool(np.any(splitter.reversible_mask[4:6, 4:6]))

    # Patrol track quarantined into exogenous_patrol_mask & clock_mask
    assert splitter.exogenous_patrol_mask is not None
    assert int(splitter.exogenous_patrol_mask[24:26, :].sum()) >= 4

    # Controllable ego sprite remains cleanly in H_nope (not clock-masked)
    assert not bool(np.any(splitter.clock_mask[14:17, ego_x : ego_x + 3]))

    # Action-advantage map gives strictly higher controllability to ego region than blinker
    adv = splitter.compute_action_advantage_map()
    assert float(adv[14:17, 13:16].mean()) > float(adv[4:6, 4:6].mean())

    # 3. Subframe validation-wave spatial mask retention
    wm = DarkSnailArc3WorldModel()
    g0 = np.full((32, 32), 3, dtype=np.int32)
    g0[10:14, 10:14] = 9
    sf1 = g0.copy()
    sf1[20:24, 6:10] = 14  # transient wave segment 1
    sf2 = g0.copy()
    sf2[20:24, 10:14] = 14  # transient wave segment 2
    rec = wm.record_transition(g0, g0.copy(), action_key=5, subframes=[g0, sf1, sf2, g0.copy()])
    assert rec.subframe_wave_mask is not None
    assert rec.subframe_wave_mask.shape == (32, 32)
    assert bool(np.all(rec.subframe_wave_mask[20:24, 6:14]))
    assert not bool(np.any(rec.subframe_wave_mask[0:6, 0:6]))
    assert wm.last_subframe_wave_mask is not None
    assert np.array_equal(wm.last_subframe_wave_mask, rec.subframe_wave_mask)


def test_topological_beta1_h1_obstruction_scout_dag_hungarian_and_tropical_2sym() -> None:
    """
    Verifies:
      1. First-Betti cavity homology `beta_1` + source-to-sink connectivity in `compute_topological_invariants`.
      2. Incremental cellular-sheaf `H^1` obstruction (`compute_incremental_h1_obstruction`).
      3. General Blocker-Hierarchy Dependency DAG (`ContactGraphSheaf.build_blocker_dependency_dag`).
      4. Exact Hungarian anti-swap bipartite matching (`hungarian_linear_assignment`).
      5. Basic 2-symmetric tropical polynomials (`compute_basic_2sym_tropical_polynomials`)
         resolving diagonal marginal ambiguities with exact permutation invariance.
    """
    # 1. First-Betti cavities beta_1 = 0 -> 1 -> 2
    g_open = np.zeros((24, 24), dtype=np.int32)
    g_open[4:10, 4:10] = 5
    inv0 = compute_topological_invariants(g_open)
    assert inv0["beta_1"] == 0

    g_one_ring = g_open.copy()
    g_one_ring[6:8, 6:8] = 0  # enclosed cavity inside ring 1
    inv1 = compute_topological_invariants(g_one_ring)
    assert inv1["beta_1"] == 1
    assert bool(np.all(inv1["cavity_mask"][6:8, 6:8]))

    g_two_rings = g_one_ring.copy()
    g_two_rings[14:20, 14:20] = 8
    g_two_rings[16:18, 16:18] = 0  # enclosed cavity inside ring 2
    inv2 = compute_topological_invariants(g_two_rings)
    assert inv2["beta_1"] == 2
    assert compute_topological_symmetry_potential(g_two_rings) != compute_topological_symmetry_potential(g_open)

    # 2. Incremental H^1 obstruction: tree has dim H^1 = 0; frustrated cycle has dim H^1 > 0
    tree_edges = [(0, 1, 1.0), (1, 2, 1.0)]
    h1_tree, harm_tree = compute_incremental_h1_obstruction(tree_edges, n_nodes=3, stalk_dim=1)
    assert h1_tree == 0 and harm_tree == pytest.approx(0.0, abs=1e-9)

    frustrated_cycle = [(0, 1, 1.0), (1, 2, 1.0), (2, 0, -1.0)]
    h1_cyc, harm_cyc = compute_incremental_h1_obstruction(frustrated_cycle, n_nodes=3, stalk_dim=1)
    assert h1_cyc >= 1 and harm_cyc > 0.0

    # 3. General Blocker Dependency DAG on a 1-wide corridor:
    # Source at (2, 0); corridor runs along row 2: (2, 1) -> (2, 2) -> (2, 3), walled above/below.
    # Occupying (2, 1) seals off (2, 3), so DAG MUST order (2, 3) BEFORE (2, 1)!
    blocked = {(r, c) for r in (1, 3) for c in range(5)}
    ordered = ContactGraphSheaf.build_blocker_dependency_dag(
        target_cells=[(2, 1), (2, 3)],
        source_cell=(2, 0),
        blocked_cells=blocked,
        step_deltas=[(-1, 0), (1, 0), (0, -1), (0, 1)],
        bounds=(0, 4, 0, 4),
    )
    assert ordered == [(2, 3), (2, 1)]

    # 4. Hungarian anti-swap matching
    cost = np.array([[1.0, 4.0], [2.0, 1.0]], dtype=np.float64)
    r_ind, c_ind = hungarian_linear_assignment(cost)
    assert list(zip(r_ind.tolist(), c_ind.tolist())) == [(0, 0), (1, 1)]

    # 5. Basic 2-symmetric tropical polynomials: permutation-invariant & separates diagonal ambiguity
    m_diag_a = [(0.0, 1.0), (1.0, 0.0)]
    m_diag_a_perm = [(1.0, 0.0), (0.0, 1.0)]
    m_diag_b = [(0.0, 0.0), (1.0, 1.0)]
    t_a = compute_basic_2sym_tropical_polynomials(m_diag_a)
    t_a_perm = compute_basic_2sym_tropical_polynomials(m_diag_a_perm)
    t_b = compute_basic_2sym_tropical_polynomials(m_diag_b)
    assert np.allclose(t_a, t_a_perm, atol=1e-12)
    assert float(np.linalg.norm(t_a - t_b)) > 0.5


def test_tarjan_trapped_scc_restart_pomdp_and_unpenalized_action7() -> None:
    """
    Verifies:
      1. Tarjan SCC condensation detects a multi-cell trapped sink SCC `{B, C}` even when
         every node inside `{B, C}` has outgoing edges (`len(out_edges) > 0`).
      2. Restart-POMDP threshold `k^*(x)` scales monotonically with SCC size & remaining ticks.
      3. `ACTION7` is unpenalized for reversible frontier/fork probing on branching/frustrated states.
    """
    wm = DarkSnailArc3WorldModel()
    wm.initial_state_hash = "s_init"
    for sh in ("s_init", "s_frontier", "s_trap_a", "s_trap_b"):
        wm.state_frames[sh] = np.zeros((16, 16), dtype=np.int32)
    wm.out_edges = {
        "s_init": {1: "s_frontier", 2: "s_trap_a"},
        "s_trap_a": {3: "s_trap_b"},
        "s_trap_b": {4: "s_trap_a"},  # 2-node trapped sink SCC with non-empty out_edges!
    }

    sccs, node_to_scc = compute_tarjan_scc(wm.state_frames.keys(), wm.out_edges)
    assert node_to_scc["s_trap_a"] == node_to_scc["s_trap_b"]
    assert node_to_scc["s_trap_a"] != node_to_scc["s_init"]

    trap_info = wm.detect_trapped_scc("s_trap_a", frontier_nodes=["s_frontier"], remaining_ticks=10)
    assert trap_info["is_trapped"] is True
    assert trap_info["scc_size"] == 2
    assert trap_info["can_reach_frontier"] is False
    assert trap_info["can_reach_init"] is False
    assert trap_info["restart_threshold_k"] == compute_restart_pomdp_threshold(2, remaining_ticks=10)
    assert trap_info["restart_threshold_k"] == 2

    # Non-trapped initial state can reach frontier
    init_info = wm.detect_trapped_scc("s_init", frontier_nodes=["s_frontier"], remaining_ticks=10)
    assert init_info["is_trapped"] is False
    assert init_info["can_reach_frontier"] is True

    # Unpenalized ACTION7 probing on branching/frustrated state
    zero_triad = np.zeros(8, dtype=np.float32)
    s_a7 = wm.score_action_candidate("s_trap_a", 7, zero_triad)
    assert s_a7 > 0.0


def test_tik_koopman_rollout_so16_cayley_rotor_fprm_halting_and_normalized_zeno_flux() -> None:
    """
    Verifies:
      1. `TIK` orthogonal tangent complement projector `P_perp = I - J J^+` satisfies
         `P_perp^2 = P_perp`, `P_perp^T = P_perp`, `P_perp J = 0`, and `tik_latent_rollout`
         maintains bounded drift across horizon = 10.
      2. Rank-2 `so(16)` Cayley rotor achieves exact orthogonality `R^T R = I_16` and
         `0.0` radial norm drift across 50 composed updates.
      3. `SlowFastTriadCascade` FPRM Banach contraction & adaptive Cauchy halting halts early
         (`steps_executed < 16`, `cauchy_halted=True`) while keeping `max_norm_drift == 0.0`.
      4. `BeltramiCallosalShell` scale-normalized `zeno_flux` cures `1.0000` saturation on
         high-norm 4096-D RMSNorm hidden states and is strictly scale-invariant.
    """
    # 1. TIK tangent projector & 10-step rollout
    rng = np.random.RandomState(42)
    J = rng.randn(16, 4)
    J_pinv, P_perp = compute_tik_tangent_projector(J, reg=1e-6)
    assert np.allclose(P_perp @ P_perp, P_perp, atol=1e-10)
    assert np.allclose(P_perp.T, P_perp, atol=1e-10)
    assert np.allclose(P_perp @ J, 0.0, atol=1e-10)
    assert np.allclose(J @ J_pinv @ J, J, atol=1e-10)

    # 2. Exact isometric rank-2 so(16) Cayley rotor (0.0 norm drift)
    v0 = rng.randn(16)
    v0 = v0 / np.linalg.norm(v0)
    v_cur = v0.copy()
    R_accum = np.eye(16, dtype=np.float64)
    for _ in range(50):
        s_a = rng.randn(16)
        s_b = rng.randn(16)
        v_cur, R_step = step_rank2_so16_cayley_rotor(v_cur, s_a, s_b, step_scale=0.35)
        R_accum = R_step @ R_accum
    assert abs(float(np.linalg.norm(v_cur)) - float(np.linalg.norm(v0))) <= 1e-13
    assert float(np.max(np.abs(R_accum.T @ R_accum - np.eye(16)))) <= 1e-13

    # Verify DarkSnailArc3WorldModel.update_lie_generator + tik_latent_rollout (horizon=10)
    wm = DarkSnailArc3WorldModel()
    f0 = np.zeros((32, 32), dtype=np.int32)
    f0[8:12, 8:12] = 9
    f1 = np.zeros((32, 32), dtype=np.int32)
    f1[8:12, 12:16] = 9
    wm.update_lie_generator(f0, f1, act_id=4, lr_lie=0.25)
    R4 = wm.lie_rotors[4]
    O4 = wm.lie_generators[4]
    assert float(np.max(np.abs(R4.T @ R4 - np.eye(16)))) <= 1e-13
    assert float(np.max(np.abs(O4 + O4.T))) <= 1e-6
    rollout = wm.tik_latent_rollout(f0, [4] * 10)
    assert len(rollout["trajectory"]) == 11
    assert rollout["final_norm_drift"] <= 1e-12

    # 3. FPRM Banach contraction & adaptive Cauchy halting in SlowFastTriadCascade
    torch.manual_seed(7)
    cascade = SlowFastTriadCascade(
        d_reasoner=64,
        d_shell=8,
        preserve_exact_sphere_norm=True,
        unroll_steps=16,
        cauchy_halt_eps=1e-2,
        banach_contraction_alpha=0.45,
    )
    z_H = torch.randn(1, 8, 64, dtype=torch.float32)
    z_L = torch.randn(1, 8, 64, dtype=torch.float32)
    dz = torch.randn(1, 8192, dtype=torch.float32) * 0.15
    _, diag = cascade(z_H, z_L, delta_z=dz, return_diagnostics=True)
    assert diag["cauchy_halted"] is True
    assert 1 <= diag["steps_executed"] < 16
    assert diag["max_norm_drift"] == 0.0
    assert diag["max_orthogonality_error"] <= 1e-8
    assert 0.0 <= diag["contraction_ratio"] <= 1.0

    # 4. Scale-normalized zeno_flux in BeltramiCallosalShell (cures 1.0000 saturation)
    torch.manual_seed(11)
    shell = BeltramiCallosalShell(d_model=4096, target_tokens=32)
    # High-norm 4096-D RMSNorm-scale stream (L2 norm ~ 40.0 per token)
    x_unit = torch.randn(1, 48, 4096, dtype=torch.float32)
    x_unit = x_unit / x_unit.norm(dim=-1, keepdim=True)
    x_high = x_unit * 40.0
    x_const = torch.ones(1, 48, 4096, dtype=torch.float32) * 40.0

    _, d_unit = shell(x_unit, return_diagnostics=True)
    _, d_high = shell(x_high, return_diagnostics=True)
    _, d_const = shell(x_const, return_diagnostics=True)
    assert 0.0 < d_high["zeno_flux"] < 0.99  # Strictly unsaturated!
    assert d_high["zeno_flux"] == pytest.approx(d_unit["zeno_flux"], abs=1e-5)  # Scale-invariant!
    assert d_const["zeno_flux"] == pytest.approx(0.0, abs=1e-6)  # Exact zero on laminar stream!


def test_arc3_system2_bridge_level1_ungated_and_hotpath_integration() -> None:
    """
    Verifies end-to-end wiring of `Arc3System2Bridge` inside `DarkSnailArc3Agent`:
      - Level-1 (`levels_distilled == 0`) ungated `apply_system2_compiled_weights`,
      - `gemma4_subgoal_priors[cur_hash]` written and read by `get_target_alignment`,
      - `ACTION6` click prior no longer clamped to `1e-5`,
      - `spatial_precision_map` actively shifts hot-path click scores.
    """
    class MockTok:
        def __call__(self, text: str, return_tensors: str = "pt", **kwargs):
            return {"input_ids": torch.randint(0, 64, (1, 24))}

        def encode(self, text: str, add_special_tokens: bool = False):
            return [int(text) + 10] if text.isdigit() else [1, 2]

    class MockGemma4(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.emb = nn.Embedding(64, 5376)
            self.head = nn.Linear(5376, 64, bias=False)

        def forward(self, input_ids: torch.Tensor, output_hidden_states: bool = False, **kwargs):
            h = self.emb(input_ids)
            logits = self.head(h)
            logits[:, -1, 11] += 12.0  # Strongly prefer candidate [1]
            hs = tuple(h for _ in range(31)) if output_hidden_states else None
            return SimpleNamespace(logits=logits, hidden_states=hs)

    agent = DarkSnailArc3Agent(max_actions=40, seed=0)
    agent.attach_gemma4_system2(MockGemma4(), tokenizer=MockTok(), hook_layer=29, system2_mode="text_only")
    assert agent.system2_bridge is not None
    assert agent.world_model.goal_distiller.levels_distilled == 0

    frame = np.full((64, 64), 3, dtype=np.int32)
    frame[12:16, 12:16] = 11
    frame[36:40, 36:40] = 14
    sh = agent.world_model.register_state(frame, step_idx=0)
    cands = [
        (0.5, (6, 14, 14), {"x": 14, "y": 14, "kind": "cc_object", "bbox": (4, 4), "area": 16, "color": 11}),
        (0.5, (6, 38, 38), {"x": 38, "y": 38, "kind": "cc_object", "bbox": (4, 4), "area": 16, "color": 14}),
    ]
    w_before = agent.world_model.goal_distiller.weights.copy()
    delib = agent.deliberate_with_gemma4_system2(cur_hash=sh, frame_2d=frame, candidate_actions=cands)
    assert delib["called"] is True
    assert sh in agent.world_model.gemma4_subgoal_priors
    assert agent.world_model.spatial_precision_map is not None
    # Verify Level-1 ungated subgoal weight compilation updated weights even with levels_distilled == 0
    assert not np.allclose(agent.world_model.goal_distiller.weights, w_before, atol=1e-7)

    # Verify ACTION6 click prior is NOT clamped to 1e-5
    zero_triad = np.zeros(8, dtype=np.float32)
    s0 = agent.world_model.score_action_candidate(sh, (6, 14, 14), zero_triad, candidate_info=cands[0][2])
    s1 = agent.world_model.score_action_candidate(sh, (6, 38, 38), zero_triad, candidate_info=cands[1][2])
    assert (s1 - s0) > 0.05  # Orders of magnitude above legacy 1e-5 clamp!


def test_stage2_hazard_induction_overlapping_gfq_wave_spotlight_and_petri_exhaustion() -> None:
    """
    Purely synthetic tests for Stage-2 wired domain-general primitives:
      1. Empirical lethal-contact color induction + autonomous patrol 1-step collision avoidance.
      2. Overlapping GF(2) remote-actuator toggle composition + `synthesize_exact_gfq_panel_plan`.
      3. `subframe_wave_accumulator` causal spotlight boosting unclicked wave-locus medoids.
      4. `detect_dissipative_resource_exhaustion` via `tropical_sheaf.get_petri_net_invariants()`.
    """
    # 1. Empirical lethal-contact color induction & patrol collision prediction
    wm = DarkSnailArc3WorldModel()
    g0 = np.zeros((24, 24), dtype=np.int32)
    g0[10:12, 10:12] = 14  # Ego sprite
    g0[10:12, 12:14] = 8   # Hazard color 8 directly right (+2 cols)
    wm.splitter.initialize_level(g0)
    wm.relational_dreamer.ego_colors.add(14)
    wm.relational_dreamer.kinematic_generators[4] = (0, 2, 1)
    wm.relational_dreamer.kinematic_generators[3] = (0, -2, 1)

    # Record 2 GAME_OVER steps into color 8 -> confirmed lethal color
    wm.record_transition(g0, g0.copy(), action_key=4, is_game_over=True)
    wm.record_transition(g0, g0.copy(), action_key=4, is_game_over=True)
    assert 8 in wm.confirmed_lethal_colors
    assert wm.predict_directional_hazard(g0, 4) is True
    assert wm.predict_directional_hazard(g0, 3) is False

    # Score candidate 4 vs safe candidate 3 at a fresh state with color 8 on the right
    g_fresh = np.zeros((24, 24), dtype=np.int32)
    g_fresh[14:16, 10:12] = 14
    g_fresh[14:16, 12:14] = 8
    sh_f = wm.register_state(g_fresh, step_idx=5)
    zero_triad = np.zeros(8, dtype=np.float32)
    assert wm.score_action_candidate(sh_f, 3, zero_triad) > wm.score_action_candidate(sh_f, 4, zero_triad) + 3.0

    # 2. Overlapping GF(2) remote-actuator toggle composition + exact panel solver
    wm_gf = DarkSnailArc3WorldModel()
    f0 = np.zeros((32, 32), dtype=np.int32)
    # Reference panel on top-left (rows 2:8, cols 2:8)
    f0[2:8, 2:8] = 5
    f0[2:5, 2:5] = 9  # Top-left quadrant of reference is color 9
    f0[5:8, 5:8] = 9  # Bottom-right quadrant of reference is color 9
    # Editable playfield panel on bottom-right (rows 16:22, cols 16:22), initially all color 5
    f0[16:22, 16:22] = 5
    wm_gf.splitter.initialize_level(f0)

    # Button A toggles top-left + middle strip (rows 16:19, cols 16:22): 5 <-> 9
    f_a = f0.copy()
    f_a[16:19, 16:22] = 9
    wm_gf._induce_spatial_operator(f0, f_a, (6, 2, 26))
    # Button B toggles right column strip (rows 16:22, cols 19:22): 5 <-> 9 (overlaps A on 16:19, 19:22!)
    f_b = f0.copy()
    f_b[16:22, 19:22] = 9
    wm_gf._induce_spatial_operator(f0, f_b, (6, 6, 26))
    # Also teach reverse transitions so LUTs are bijective {5: 9, 9: 5}
    wm_gf.learned_operators[(6, 2, 26)]["lut"][9] = 5
    wm_gf.learned_operators[(6, 6, 26)]["lut"][9] = 5

    # Pressing A then B yields XOR: (16:19, 16:19)=9 and (19:22, 19:22)=9 -> EXACT match to reference!
    gf_plan = wm_gf.synthesize_exact_gfq_panel_plan(f0, max_steps=6)
    assert set(gf_plan) == {(6, 2, 26), (6, 6, 26)}
    assert len(gf_plan) == 2

    # 3. Subframe validation-wave causal spotlight
    wm_w = DarkSnailArc3WorldModel()
    gw = np.zeros((32, 32), dtype=np.int32)
    gw[8:12, 8:12] = 11
    gw[20:24, 20:24] = 11
    sh_w = wm_w.register_state(gw, step_idx=0)
    sf_mid = gw.copy()
    sf_mid[20:24, 20:24] = 14
    wm_w.record_transition(gw, gw.copy(), action_key=5, subframes=[gw, sf_mid, gw.copy()])
    c_quiet = {"x": 10, "y": 10, "kind": "cc_object", "bbox": (4, 4), "area": 16, "color": 11, "salience": 1.0}
    c_wave = {"x": 22, "y": 22, "kind": "cc_object", "bbox": (4, 4), "area": 16, "color": 11, "salience": 1.0}
    sc_quiet = wm_w.score_action_candidate(sh_w, (6, 10, 10), zero_triad, candidate_info=c_quiet)
    sc_wave = wm_w.score_action_candidate(sh_w, (6, 22, 22), zero_triad, candidate_info=c_wave)
    assert sc_wave > sc_quiet + 0.5

    # 4. Petri-net strictly dissipative resource exhaustion
    wm_p = DarkSnailArc3WorldModel()
    gp0 = np.zeros((16, 16), dtype=np.int32)
    gp0[2, 2] = 7
    gp0[2, 4] = 7
    gp1 = gp0.copy()
    gp1[2, 2] = 0
    gp2 = gp1.copy()
    gp2[2, 4] = 0
    wm_p.record_transition(gp0, gp1, action_key=1)
    wm_p.record_transition(gp1, gp2, action_key=1)
    exh = wm_p.detect_dissipative_resource_exhaustion(gp2)
    assert exh["exhausted"] is True
    assert 7 in exh["exhausted_colors"]


def test_phase3_elastic_anvil_locus_deformation_and_minkowski_recolor() -> None:
    """
    Purely synthetic verification of Phase-3 Elastic Anvil Locus Deformation & Config-Space BFS:
      1. Synthetic hollow square (`13x13`, semi-perimeter 26) + `5x5` anvil pad (`fill=0.80`) +
         `5x5` recolor palette box + `19x7` target receptors -> elastic config-space BFS produces
         a non-empty multi-step deformation + recolor trajectory.
      2. Synthetic symmetric `+` cross (`25x25`) + `8x8` hollow anvil pad + asymmetric `+` cross
         receptors -> broadside elastic bar-pinning law synthesizes a non-empty push sequence.
    """
    from darksnail.arc3 import RelationalOperatorDreamer

    def _draw_target_3x3(grid: np.ndarray, tr: int, tc: int, frame_col: int, inner_col: int) -> None:
        grid[tr - 1 : tr + 2, tc - 1 : tc + 2] = frame_col
        grid[tr, tc] = inner_col

    # 1. Synthetic hollow square (13x13) -> deformed hollow rect (19x7) + palette recolor
    g1 = np.zeros((64, 64), dtype=np.int32)
    # 5x5 recolor palette box (border=2, inner=11) at r=5..9, c=5..9
    g1[5:10, 5:10] = 2
    g1[6:9, 6:9] = 11
    # 5x5 diamond-cutout anvil pad (col=1, area=20, fill=0.80) at r=55..59, c=34..38
    g1[55:60, 34:39] = 1
    g1[57, 36] = 0
    g1[56, 36] = 0
    g1[58, 36] = 0
    g1[57, 35] = 0
    g1[57, 37] = 0
    # 4 corner 3x3 target receptors for 19x7 (col=11) at (39,9),(39,15),(57,9),(57,15)
    for tr, tc in ((39, 9), (39, 15), (57, 9), (57, 15)):
        _draw_target_3x3(g1, tr, tc, frame_col=3, inner_col=11)
    # 13x13 hollow square (col=10) at r=39..51, c=48..60 with 1-px active marker at (45, 54)
    g1[39:52, 48] = 10
    g1[39:52, 60] = 10
    g1[39, 48:61] = 10
    g1[51, 48:61] = 10
    g1[45, 54] = 15

    dreamer1 = RelationalOperatorDreamer()
    plan1 = dreamer1._solve_d4_locus_minkowski_cover_plan(g1, available_actions=[1, 2, 3, 4, 5])
    assert len(plan1) >= 2
    assert all(a in (1, 2, 3, 4, 5) for a in plan1)

    # 2. Synthetic symmetric `+` cross (25x25) -> asymmetric `+` targets via broadside anvil pinning
    g2 = np.zeros((64, 64), dtype=np.int32)
    # 8x8 hollow anvil pad (col=1) at r=28..35, c=28..35
    g2[28:36, 28:36] = 1
    g2[30:34, 30:34] = 0
    # Asymmetric `+` targets (col=9): hub (9, 12), need_up=3, need_dn=18, need_lt=3, need_rt=18
    for tr, tc in ((6, 12), (9, 9), (9, 30), (27, 12)):
        _draw_target_3x3(g2, tr, tc, frame_col=3, inner_col=9)
    # 25x25 symmetric `+` cross (col=9) centered at (15, 45)
    g2[3:28, 45] = 9
    g2[15, 33:58] = 9
    g2[15, 45] = 15

    dreamer2 = RelationalOperatorDreamer()
    plan2 = dreamer2._solve_d4_locus_minkowski_cover_plan(g2, available_actions=[1, 2, 3, 4, 5])
    assert len(plan2) >= 2
    assert all(a in (1, 2, 3, 4, 5) for a in plan2)


def test_phase3_d4_click_orbit_phase_safe_patrol_and_pure_cpu_opine_tcirl() -> None:
    """
    Purely synthetic verification of Phase-3 Batch-2 domain-general primitives:
      1. Local Neighborhood Groupoid `D_4` 5x5 click-orbit quotient (`compute_d4_local_patch_orbit`)
         is strictly invariant across all 8 dihedral symmetries and separates non-isomorphic patches.
      2. Time-Expanded `(H_nope, t mod P)` `predict_stay_hazard` detects imminent patrol impact at
         ego's current cell and clears when patrol moves away.
      3. Pure-CPU `OPINE` (`opine_mixed_pairs`) + `TCIRL` (`tcirl_latch_register`, `tcirl_splits`)
         detect mixed local-patch outcomes and exact non-Markovian state aliasing.
    """
    # 1. D_4 5x5 local-patch click-orbit invariance
    base_patch = np.array(
        [
            [0, 0, 4, 0, 0],
            [0, 4, 7, 0, 0],
            [0, 0, 9, 4, 0],
            [0, 0, 0, 0, 0],
            [0, 0, 0, 0, 0],
        ],
        dtype=np.int32,
    )
    orbits = set()
    cur_p = base_patch.copy()
    for _ in range(4):
        for variant in (cur_p, np.fliplr(cur_p)):
            board = np.zeros((20, 20), dtype=np.int32)
            board[5:10, 5:10] = variant
            orbits.add(DarkSnailArc3WorldModel.compute_d4_local_patch_orbit(board, 7, 7, radius=2))
        cur_p = np.rot90(cur_p)
    assert len(orbits) == 1

    diff_board = np.zeros((20, 20), dtype=np.int32)
    diff_board[5:10, 5:10] = base_patch
    diff_board[7, 7] = 12  # Non-isomorphic center color
    orb_diff = DarkSnailArc3WorldModel.compute_d4_local_patch_orbit(diff_board, 7, 7, radius=2)
    assert orb_diff not in orbits

    # 2. Time-expanded exogenous-phase patrol `predict_stay_hazard`
    wm = DarkSnailArc3WorldModel()
    gp = np.zeros((20, 20), dtype=np.int32)
    gp[8:10, 8:10] = 14  # Ego sprite
    wm.splitter.initialize_level(gp)
    wm.relational_dreamer.ego_colors.add(14)
    # Patrol moving right (+2 cols) from cols 6..7 -> hits ego at cols 8..9 on t+1!
    wm.splitter.exogenous_patrol_velocities[9] = (
        0,
        2,
        np.array([8, 8, 9, 9], dtype=np.int32),
        np.array([6, 7, 6, 7], dtype=np.int32),
    )
    assert wm.predict_stay_hazard(gp) is True
    # Reverse velocity (-2 cols, moving away) -> staying put is safe!
    wm.splitter.exogenous_patrol_velocities[9] = (
        0,
        -2,
        np.array([8, 8, 9, 9], dtype=np.int32),
        np.array([6, 7, 6, 7], dtype=np.int32),
    )
    assert wm.predict_stay_hazard(gp) is False

    # 3. Pure-CPU OPINE local-patch outcome variance & TCIRL non-Markovian hidden-latch splitting
    wm_ot = DarkSnailArc3WorldModel()
    s_base = np.zeros((16, 16), dtype=np.int32)
    s_base[6:9, 6:9] = 5  # Identical 5x5 local patch around (7, 7)
    s_out1 = s_base.copy()
    s_out1[6:9, 6:9] = 9  # Outcome 1
    s_out2 = s_base.copy()
    s_out2[6:9, 6:9] = 12  # Outcome 2 (different next state from identical (s_base, click)!)
    wm_ot.splitter.initialize_level(s_base)
    wm_ot.record_transition(s_base, s_out1, action_key=(6, 7, 7))
    diag1 = wm_ot.get_opine_tcirl_diagnostics()
    assert diag1["opine_mixed_pairs"] == 0
    assert diag1["tcirl_splits"] == 0

    wm_ot.record_transition(s_base, s_out2, action_key=(6, 7, 7))
    diag2 = wm_ot.get_opine_tcirl_diagnostics()
    assert diag2["opine_mixed_pairs"] >= 1
    assert diag2["tcirl_splits"] >= 1
    assert diag2["tcirl_latch_register"] == 1
