"""
tests/test_arc3_external_baselines.py: Verification suite for ARC-AGI-3 and
ARC-AGI-1 external baselines, zero-leakage firewall, action-budget parity,
determinism, RNG isolation, algorithmic faithfulness, and receipt integrity.
"""

from __future__ import annotations

import ast
import json
import logging
from pathlib import Path
import re
from types import SimpleNamespace
from typing import Any, List, Tuple

import numpy as np
import pytest

try:
    from arc_agi import Arcade, OperationMode
    from arcengine import GameState
    _HAS_ARC_RUNTIME = True
except ImportError:  # pragma: no cover - Python <3.12 CI runners without arc-agi SDK
    Arcade = None  # type: ignore[assignment]
    OperationMode = None  # type: ignore[assignment]
    GameState = SimpleNamespace(  # type: ignore[assignment]
        NOT_PLAYED="NOT_PLAYED",
        NOT_FINISHED="NOT_FINISHED",
        WIN="WIN",
        GAME_OVER="GAME_OVER",
    )
    _HAS_ARC_RUNTIME = False

from darksnail.arc3_external_baselines import (
    BlindCyclicProbeAgent,
    EXTERNAL_BASELINE_REGISTRY,
    EmpiricalDynaUCTAgent,
    FrontierBFSRawAgent,
    RudakovGraphExploreAgent,
    SDKRandomAgent,
    TabularUCBExplorationAgent,
    extract_cc_click_candidates,
    make_external_baseline,
    run_external_agent_episode,
)
from scripts import audit_arc1_external_anchors as arc1_audit
from scripts import evaluate_arc3_external_baselines as arc3_eval

ROOT_DIR = Path(__file__).resolve().parent.parent
ENV_DIR = ROOT_DIR / "data" / "arc_agi_3_environments"

_UNIFIED_RECEIPT_KEYS = {
    "schema_version",
    "benchmark_suite",
    "git_commit",
    "timestamp_utc",
    "execution_tier",
    "environment",
    "protocol",
    "results",
    "paired_statistics",
    "summary",
}

_LOCAL_PATH_PATTERNS = [
    re.compile(r"Users[/\\]"),
    re.compile(r"[A-Za-z]:\\"),
    re.compile(r"(?<![A-Za-z])[A-Za-z]:/"),
    re.compile(r"(?<![A-Za-z0-9_])/home/"),
    re.compile(r"(?<![A-Za-z0-9_])/content/"),
]


def _assert_zero_local_path_leaks(payload: Any) -> None:
    text = json.dumps(payload, sort_keys=True)
    for pat in _LOCAL_PATH_PATTERNS:
        match = pat.search(text)
        assert match is None, f"Local filesystem path leak matched {pat.pattern!r}: {match.group(0)!r}"


def _silent_arcade() -> Arcade:
    logger = logging.getLogger("test_arc3_external_silent")
    logger.handlers.clear()
    logger.addHandler(logging.NullHandler())
    logger.propagate = False
    return Arcade(
        operation_mode=OperationMode.OFFLINE,
        environments_dir=str(ENV_DIR),
        logger=logger,
    )


# ---------------------------------------------------------------------------
# 1. Zero-Leakage Static Firewall
# ---------------------------------------------------------------------------


def test_external_baselines_module_zero_leakage_firewall() -> None:
    src_path = ROOT_DIR / "darksnail" / "arc3_external_baselines.py"
    src = src_path.read_text(encoding="utf-8")
    tree = ast.parse(src)

    forbidden_modules = {
        "darksnail.arc3",
        "darksnail.arc3_system2",
        "darksnail.shell",
        "darksnail.readout",
        "darksnail.gemma4",
        "copy",
    }
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                assert alias.name not in forbidden_modules, f"Forbidden import: {alias.name}"
        elif isinstance(node, ast.ImportFrom):
            mod = node.module or ""
            assert mod not in forbidden_modules, f"Forbidden from-import: {mod}"
            assert not mod.startswith("darksnail."), f"External baselines must not import internal {mod}"

    # Must never inspect simulator internals or game metadata files
    for forbidden_token in ("_game", "deepcopy", "baseline_actions"):
        # Allow mention in docstring comments only if not accessed as an attribute/call
        for node in ast.walk(tree):
            if isinstance(node, ast.Attribute):
                assert node.attr != forbidden_token, f"Forbidden attribute access: .{forbidden_token}"
            if isinstance(node, ast.Name):
                assert node.id != forbidden_token, f"Forbidden identifier: {forbidden_token}"

    # Must not contain hardcoded game-ID branching over any of the 25 public ARC-3 games
    for node in ast.walk(tree):
        if isinstance(node, ast.Constant) and isinstance(node.value, str):
            val = node.value.lower()
            if len(val) == 4 and val in arc3_eval.PUBLIC_25_GAME_IDS:
                raise AssertionError(f"Hardcoded ARC-3 game ID literal found: {val!r}")


# ---------------------------------------------------------------------------
# 2. Algorithmic Faithfulness Checks (Zero Strawmen)
# ---------------------------------------------------------------------------


def test_extract_cc_click_candidates_interior_point_on_concave_l_shape() -> None:
    grid = np.zeros((16, 16), dtype=np.uint8)
    # Concave L-shape of color 3 whose geometric centroid falls outside the L
    grid[2:12, 2:4] = 3
    grid[10:12, 2:12] = 3
    pts = extract_cc_click_candidates(grid, max_candidates=8, salience_order=False)
    assert len(pts) == 1
    x, y = pts[0]
    assert int(grid[y, x]) == 3, f"Returned click ({x},{y}) fell outside concave L-shape!"


def test_blind_cyclic_probe_is_strictly_frame_invariant() -> None:
    a1 = BlindCyclicProbeAgent(include_undo=True)
    a2 = BlindCyclicProbeAgent(include_undo=True)
    a1.reset_episode(seed=7)
    a2.reset_episode(seed=7)

    rng = np.random.default_rng(123)
    for _ in range(30):
        obs_a = SimpleNamespace(
            frame=[np.zeros((64, 64), dtype=np.uint8)],
            available_actions=[1, 2, 3, 4, 6],
            state=GameState.NOT_FINISHED,
            levels_completed=0,
        )
        obs_b = SimpleNamespace(
            frame=[rng.integers(0, 16, size=(64, 64), dtype=np.uint8)],
            available_actions=[1, 2, 3, 4, 6],
            state=GameState.NOT_FINISHED,
            levels_completed=0,
        )
        assert a1.choose_action(obs_a) == a2.choose_action(obs_b)


def test_rudakov_masks_exogenous_monotonic_clock_pixel() -> None:
    agent = RudakovGraphExploreAgent(include_undo=True)
    agent.reset_episode(seed=0)
    base = np.zeros((32, 32), dtype=np.uint8)
    base[16, 16] = 4

    for step in range(8):
        g_prev = base.copy()
        g_next = base.copy()
        # Exogenous ticking pixel at (0, 0) changes every single step
        g_prev[0, 0] = (step % 15) + 1
        g_next[0, 0] = ((step + 1) % 15) + 1
        obs_prev = SimpleNamespace(frame=[g_prev], available_actions=[1, 2], state=GameState.NOT_FINISHED, levels_completed=0)
        obs_next = SimpleNamespace(frame=[g_next], available_actions=[1, 2], state=GameState.NOT_FINISHED, levels_completed=0)
        act = agent.choose_action(obs_prev)
        agent.on_transition(obs_prev, act, obs_next, level_advanced=False, died=False)

    assert agent.diagnostics()["status_mask_pixels"] >= 1
    assert agent._status_mask is not None and bool(agent._status_mask[0, 0])


def test_empirical_dyna_uct_plans_to_2step_frontier_without_simulator() -> None:
    agent = EmpiricalDynaUCTAgent(include_undo=True, n_rollouts=64, max_depth=6)
    agent.reset_episode(seed=0)

    def _obs(tag: int) -> Any:
        g = np.zeros((16, 16), dtype=np.uint8)
        g[4, 4 + tag] = 5
        return SimpleNamespace(frame=[g], available_actions=[1, 2], state=GameState.NOT_FINISHED, levels_completed=0)

    s0, s1 = _obs(0), _obs(1)
    # Teach empirical model: from s0, action 1 -> self-loop (s0); action 2 -> s1 (where both actions are untried!)
    agent.choose_action(s0)
    agent.on_transition(s0, (1, None), s0, level_advanced=False, died=False)
    agent.on_transition(s0, (2, None), s1, level_advanced=False, died=False)

    # Now from s0, both actions are known in empirical model, but action 2 leads to unexplored frontier s1
    chosen = agent.choose_action(s0)
    assert chosen == (2, None), f"Dyna-UCT should route to unexplored frontier via action 2, got {chosen}"


def test_tabular_ucb_prefers_untried_over_known_noop() -> None:
    agent = TabularUCBExplorationAgent(include_undo=True)
    agent.reset_episode(seed=0)
    g = np.zeros((16, 16), dtype=np.uint8)
    g[8, 8] = 2
    obs = SimpleNamespace(frame=[g], available_actions=[1, 2, 3], state=GameState.NOT_FINISHED, levels_completed=0)

    seen_acts = set()
    for _ in range(3):
        a = agent.choose_action(obs)
        seen_acts.add(a[0])
        agent.on_transition(obs, a, obs, level_advanced=False, died=False)
    assert seen_acts == {1, 2, 3}, "Tabular UCB should explore all untried actions before repeating no-ops"


# ---------------------------------------------------------------------------
# 3. Real Offline Environment Budget-Parity, Determinism, & RNG Isolation
# ---------------------------------------------------------------------------


@pytest.mark.skipif(
    not (_HAS_ARC_RUNTIME and ENV_DIR.exists()),
    reason="Offline ARC-AGI-3 SDK or environment_files unavailable.",
)
@pytest.mark.parametrize("baseline_name", list(EXTERNAL_BASELINE_REGISTRY.keys()))
def test_baseline_budget_parity_determinism_and_rng_isolation(baseline_name: str) -> None:

    sc_logger = logging.getLogger("arc_agi.scorecard")
    prev_lvl = sc_logger.level
    sc_logger.setLevel(logging.WARNING)
    try:
        global_rng_before = np.random.get_state()

        runs: List[Tuple[dict, dict]] = []
        for _ in range(2):
            arc = _silent_arcade()
            sc_id = arc.create_scorecard()
            env = arc.make("ar25", scorecard_id=sc_id)
            assert env is not None
            agent = make_external_baseline(baseline_name, include_undo=True)
            res = run_external_agent_episode(env, agent, max_actions=60, seed=42, include_undo=True)
            sc = arc.close_scorecard(sc_id)
            assert sc is not None
            sc_dump = sc.model_dump()
            runs.append((res, sc_dump))

        global_rng_after = np.random.get_state()
    finally:
        sc_logger.setLevel(prev_lvl)

    # Global NumPy RNG must be completely untouched
    assert global_rng_before[0] == global_rng_after[0]
    assert np.array_equal(global_rng_before[1], global_rng_after[1])
    assert global_rng_before[2:] == global_rng_after[2:]

    res0, sc0 = runs[0]
    res1, sc1 = runs[1]

    # Strict budget & scorecard single-run parity
    assert res0["actions_taken"] <= 60
    assert len(sc0["environments"]) == 1
    env_entry = sc0["environments"][0]
    assert len(env_entry["runs"]) == 1, "Multi-run full_reset detected!"
    assert int(env_entry["actions"]) == int(res0["actions_taken"])

    # Exact determinism across repeated runs with same seed
    for field in ("actions_taken", "resets_taken", "levels_completed", "unique_states_visited", "state"):
        assert res0[field] == res1[field], f"Non-deterministic {field} for {baseline_name}"
    assert sc0["score"] == sc1["score"]


def test_paired_stats_preserves_global_rng() -> None:
    before = np.random.get_state()
    stats = arc3_eval.compute_paired_stats([3, 4, 2, 5, 1], [0, 1, 0, 2, 0], seed=1729)
    after = np.random.get_state()
    assert np.array_equal(before[1], after[1])
    assert stats["n_pairs"] == 5
    assert stats["wins"] == 5 and stats["losses"] == 0
    assert 0.0 <= stats["wilcoxon_two_sided_p"] <= 1.0


# ---------------------------------------------------------------------------
# 4. End-to-End Smoke CLI & Unified Receipt Integrity
# ---------------------------------------------------------------------------


@pytest.mark.skipif(
    not (_HAS_ARC_RUNTIME and ENV_DIR.exists()),
    reason="Offline ARC-AGI-3 SDK or environment_files unavailable.",
)
def test_arc3_cli_smoke_no_write_and_receipt_schema() -> None:
    receipt = arc3_eval.main(["--smoke", "--no-write", "--max-actions", "40", "--baselines", "sdk_random", "rudakov_graph_explore"])
    assert _UNIFIED_RECEIPT_KEYS.issubset(set(receipt.keys()))
    assert receipt["environment"]["arc_agi_version"] is not None
    assert receipt["environment"]["arcengine_version"] is not None
    assert receipt["environment"]["arcengine_version"] != "0.1.0"
    assert receipt["results"]["darksnail_live_verification"] is not None
    _assert_zero_local_path_leaks(receipt)


def test_arc1_cli_smoke_no_write_and_receipt_schema() -> None:
    receipt = arc1_audit.main(["--smoke", "--no-write"])
    assert _UNIFIED_RECEIPT_KEYS.issubset(set(receipt.keys()))
    assert len(receipt["results"]["published_literature_anchors"]) >= 8
    _assert_zero_local_path_leaks(receipt)


def test_committed_wave2_arc_receipts_if_present_have_valid_schema_and_no_leaks() -> None:
    for fname in ("arc3_external_baselines_summary.json", "arc1_external_baselines_summary.json"):
        p = ROOT_DIR / "results" / fname
        if not p.exists():
            continue
        data = json.loads(p.read_text(encoding="utf-8"))
        assert _UNIFIED_RECEIPT_KEYS.issubset(set(data.keys())), f"{fname} missing unified keys"
        _assert_zero_local_path_leaks(data)
