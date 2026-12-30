"""
scripts/evaluate_darksnail_arc3.py: Offline 25-Game ARC-AGI-3 Benchmark Evaluation Suite.

Evaluates three strictly zero-leakage agent conditions across all 25 public ARC-AGI-3
environments in `OperationMode.OFFLINE`:
  1. `random_legal`: Uniform random selection over `available_actions` (with uniform
     random `(x, y)` in `[0, 63]^2` for `ACTION6`, and `RESET` on `GAME_OVER`).
  2. `unshielded_greedy`: Ablated greedy baseline without `TemporalClockContentSplitter`,
     without `extract_arc3_beltrami_medoids`, and without `Arc3EpisodicBeltramiShell` /
     `SlowFastTriadCascade` (hashes raw frames including exogenous clocks and uses
     unshielded greedy action cycling + uniform coordinate sampling).
  3. `darksnail_v2_arc3`: Full `DarkSnailArc3Agent` integrating `TemporalClockContentSplitter`,
     `extract_arc3_beltrami_medoids` (with Dyadic Quadtree Stratification),
     `Arc3EpisodicBeltramiShell`, `DarkSnailArc3WorldModel` (`SlowFastTriadCascade` +
     `SkewSymmetricTriadOperator` + 1-Step Empowerment + Topological Symmetry Potential),
     and Epistemic Frontier BFS Graph Search.

Outputs per-game and aggregate metrics plus paired statistical tests to
`results/darksnail_arc3_evaluation_summary.json`.
"""

from __future__ import annotations

import argparse
import hashlib
import inspect
import json
import math
from pathlib import Path
import sys
import time
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

import numpy as np

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

try:
    from arc_agi import Arcade, OperationMode
except ImportError as _exc:
    Arcade = None  # type: ignore[assignment]
    OperationMode = None  # type: ignore[assignment]
    _ARC_AGI_IMPORT_ERROR: Optional[ImportError] = _exc
else:
    _ARC_AGI_IMPORT_ERROR = None

try:
    from arcengine import GameAction, GameState
except ImportError as _exc:
    GameAction = None  # type: ignore[assignment]
    GameState = None  # type: ignore[assignment]
    _ARCENGINE_IMPORT_ERROR: Optional[ImportError] = _exc
else:
    _ARCENGINE_IMPORT_ERROR = None


def _require_arc_runtime() -> None:
    if Arcade is None or OperationMode is None:
        raise ImportError(
            "arc_agi is required to run live/offline ARC-AGI-3 evaluation episodes."
        ) from _ARC_AGI_IMPORT_ERROR
    if GameAction is None or GameState is None:
        raise ImportError(
            "arcengine is required to run live/offline ARC-AGI-3 evaluation episodes."
        ) from _ARCENGINE_IMPORT_ERROR

from darksnail.arc3 import DarkSnailArc3Agent, _frame_to_2d_numpy
from darksnail.arc3_system2 import VALID_SYSTEM2_POLICIES, Arc3System2Bridge


def run_random_legal_episode(env: Any, max_actions: int = 400, seed: int = 0) -> Dict[str, Any]:
    """Condition 1: Uniform random legal action baseline (`random_legal`)."""
    rng = np.random.RandomState(seed)
    obs = getattr(env, "observation_space", None)
    if obs is None or len(getattr(obs, "frame", [])) == 0:
        obs = env.reset()

    game_id = getattr(
        obs, "game_id", getattr(getattr(env, "environment_info", None), "game_id", "unknown")
    )
    actions_taken = 0
    resets_taken = 0
    level_completion_steps: List[Tuple[int, int]] = []
    last_levels_completed = int(getattr(obs, "levels_completed", 0))
    raw_hashes: Set[str] = set()

    while actions_taken < max_actions:
        state = getattr(obs, "state", GameState.NOT_FINISHED)
        if state == GameState.WIN or str(state) in ("GameState.WIN", "WIN"):
            break

        f2d = _frame_to_2d_numpy(obs)
        raw_hashes.add(hashlib.blake2b(np.ascontiguousarray(f2d, dtype=np.int8).tobytes(), digest_size=16).hexdigest())

        if state in (GameState.NOT_PLAYED, GameState.GAME_OVER) or str(state) in (
            "GameState.NOT_PLAYED",
            "NOT_PLAYED",
            "GameState.GAME_OVER",
            "GAME_OVER",
        ):
            resets_taken += 1
            obs = env.step(GameAction.RESET)
        else:
            avail = [int(a) for a in getattr(obs, "available_actions", [1, 2, 3, 4, 5, 6]) if int(a) != 0]
            if not avail:
                avail = [1, 2, 3, 4, 5, 6]
            act_id = int(avail[int(rng.randint(0, len(avail)))])
            act = GameAction.from_id(act_id)
            if act.is_complex():
                rx, ry = int(rng.randint(0, 64)), int(rng.randint(0, 64))
                act.set_data({"x": rx, "y": ry})
                obs = env.step(act, data={"x": rx, "y": ry})
            else:
                obs = env.step(act)

        actions_taken += 1
        if obs is None:
            break
        cur_lvl = int(getattr(obs, "levels_completed", 0))
        if cur_lvl > last_levels_completed:
            level_completion_steps.append((cur_lvl, actions_taken))
            last_levels_completed = cur_lvl

    final_state = getattr(obs, "state", GameState.NOT_FINISHED) if obs is not None else GameState.NOT_FINISHED
    return {
        "game_id": game_id,
        "state": final_state.name if hasattr(final_state, "name") else str(final_state),
        "won": bool(final_state == GameState.WIN or str(final_state) in ("GameState.WIN", "WIN")),
        "levels_completed": int(getattr(obs, "levels_completed", 0)) if obs is not None else last_levels_completed,
        "win_levels": int(getattr(obs, "win_levels", 0)) if obs is not None else 0,
        "actions_taken": actions_taken,
        "resets_taken": resets_taken,
        "level_completion_steps": level_completion_steps,
        "unique_nope_states_visited": len(raw_hashes),
        "clock_pixels_masked": 0,
    }


def run_unshielded_greedy_episode(env: Any, max_actions: int = 400, seed: int = 0) -> Dict[str, Any]:
    """
    Condition 2: Unshielded Greedy Baseline (`unshielded_greedy`).
    Ablates `TemporalClockContentSplitter` (hashes raw frames including exogenous clocks, so
    clock ticks alias wall-bumps into apparently new states), ablates `extract_arc3_beltrami_medoids`
    (samples uniform grid coordinates on `ACTION6`), and ablates `SlowFastTriadCascade` / BFS.
    """
    rng = np.random.RandomState(seed)
    obs = getattr(env, "observation_space", None)
    if obs is None or len(getattr(obs, "frame", [])) == 0:
        obs = env.reset()

    game_id = getattr(
        obs, "game_id", getattr(getattr(env, "environment_info", None), "game_id", "unknown")
    )
    actions_taken = 0
    resets_taken = 0
    level_completion_steps: List[Tuple[int, int]] = []
    last_levels_completed = int(getattr(obs, "levels_completed", 0))

    tried_raw: Dict[str, Set[int]] = {}
    prev_raw_hash: str | None = None
    prev_act_id: int | None = None
    prev_f2d: np.ndarray | None = None
    noop_raw: Dict[str, Set[int]] = {}

    while actions_taken < max_actions:
        state = getattr(obs, "state", GameState.NOT_FINISHED)
        if state == GameState.WIN or str(state) in ("GameState.WIN", "WIN"):
            break

        f2d = _frame_to_2d_numpy(obs)
        cur_raw_hash = hashlib.blake2b(
            np.ascontiguousarray(f2d, dtype=np.int8).tobytes(), digest_size=16
        ).hexdigest()

        if prev_raw_hash is not None and prev_act_id is not None and prev_f2d is not None:
            if int(np.sum(f2d != prev_f2d)) == 0:
                noop_raw.setdefault(prev_raw_hash, set()).add(prev_act_id)

        if state in (GameState.NOT_PLAYED, GameState.GAME_OVER) or str(state) in (
            "GameState.NOT_PLAYED",
            "NOT_PLAYED",
            "GameState.GAME_OVER",
            "GAME_OVER",
        ):
            resets_taken += 1
            prev_raw_hash = None
            prev_act_id = None
            prev_f2d = None
            obs = env.step(GameAction.RESET)
        else:
            avail = [
                int(a)
                for a in getattr(obs, "available_actions", [1, 2, 3, 4, 5, 6])
                if int(a) not in (0, 7)
            ]
            if not avail:
                avail = [1, 2, 3, 4, 5, 6]
            dead_here = noop_raw.get(cur_raw_hash, set())
            tried_here = tried_raw.setdefault(cur_raw_hash, set())
            candidates = [a for a in avail if a not in dead_here and a not in tried_here]
            if not candidates:
                candidates = [a for a in avail if a not in dead_here] or avail

            act_id = int(candidates[0])
            tried_here.add(act_id)
            act = GameAction.from_id(act_id)
            prev_raw_hash = cur_raw_hash
            prev_act_id = act_id
            prev_f2d = f2d.copy()

            if act.is_complex():
                # Uniform grid coordinate sampling (no Beltrami medoid pooler)
                rx, ry = int(rng.randint(0, 64)), int(rng.randint(0, 64))
                act.set_data({"x": rx, "y": ry})
                obs = env.step(act, data={"x": rx, "y": ry})
            else:
                obs = env.step(act)

        actions_taken += 1
        if obs is None:
            break
        cur_lvl = int(getattr(obs, "levels_completed", 0))
        if cur_lvl > last_levels_completed:
            level_completion_steps.append((cur_lvl, actions_taken))
            last_levels_completed = cur_lvl
            tried_raw.clear()
            noop_raw.clear()

    final_state = getattr(obs, "state", GameState.NOT_FINISHED) if obs is not None else GameState.NOT_FINISHED
    return {
        "game_id": game_id,
        "state": final_state.name if hasattr(final_state, "name") else str(final_state),
        "won": bool(final_state == GameState.WIN or str(final_state) in ("GameState.WIN", "WIN")),
        "levels_completed": int(getattr(obs, "levels_completed", 0)) if obs is not None else last_levels_completed,
        "win_levels": int(getattr(obs, "win_levels", 0)) if obs is not None else 0,
        "actions_taken": actions_taken,
        "resets_taken": resets_taken,
        "level_completion_steps": level_completion_steps,
        "unique_nope_states_visited": len(tried_raw),
        "clock_pixels_masked": 0,
    }


def compute_paired_stats(a_vals: Sequence[float], b_vals: Sequence[float], seed: int = 1729) -> Dict[str, Any]:
    """
    Computes paired non-parametric statistical comparison (`a_vals - b_vals`):
      - Mean difference and 10,000-sample paired bootstrap 95% CI,
      - Exact two-sided binomial sign test p-value,
      - Wilcoxon signed-rank test p-value (via scipy.stats if available).
    """
    arr_a = np.asarray(a_vals, dtype=np.float64)
    arr_b = np.asarray(b_vals, dtype=np.float64)
    diffs = arr_a - arr_b
    n = int(diffs.size)
    pos = int(np.sum(diffs > 0))
    neg = int(np.sum(diffs < 0))
    ties = int(np.sum(diffs == 0))
    n_eff = pos + neg

    # Exact two-sided binomial sign test p-value
    if n_eff == 0:
        sign_p = 1.0
    else:
        k = min(pos, neg)
        tail = sum(math.comb(n_eff, i) for i in range(k + 1)) / float(2 ** n_eff)
        sign_p = min(1.0, 2.0 * tail)

    wilcoxon_p = sign_p
    try:
        from scipy.stats import wilcoxon

        if n_eff > 0:
            res = wilcoxon(diffs, zero_method="wilcox", alternative="two-sided")
            wilcoxon_p = float(res.pvalue)
    except Exception:
        pass

    rng = np.random.RandomState(seed)
    boot_Idx = rng.randint(0, n, size=(10000, n))
    boot_means = diffs[boot_Idx].mean(axis=1)
    ci_low, ci_high = float(np.percentile(boot_means, 2.5)), float(np.percentile(boot_means, 97.5))

    return {
        "n_pairs": n,
        "mean_diff": float(diffs.mean()),
        "sum_diff": float(diffs.sum()),
        "wins": pos,
        "losses": neg,
        "ties": ties,
        "sign_test_p_value": float(sign_p),
        "wilcoxon_p_value": float(wilcoxon_p),
        "bootstrap_95_ci": [ci_low, ci_high],
    }


def resolve_torch_dtype(dtype_name: str) -> Any:
    """Maps CLI dtype string to torch dtype (or `'auto'`)."""
    import torch

    name = str(dtype_name).strip().lower()
    if name == "auto":
        return "auto"
    if name in ("bf16", "bfloat16"):
        return torch.bfloat16
    if name in ("fp16", "float16"):
        return torch.float16
    if name in ("fp32", "float32"):
        return torch.float32
    raise ValueError(f"Unsupported --gemma4-dtype: {dtype_name}")


def _json_safe(obj: Any) -> Any:
    """Recursively converts numpy/torch scalars and arrays into JSON-serializable primitives."""
    if obj is None or isinstance(obj, (bool, int, float, str)):
        return obj
    if isinstance(obj, np.generic):
        return obj.item()
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if hasattr(obj, "detach") and hasattr(obj, "cpu") and hasattr(obj, "tolist"):
        try:
            t = obj.detach().cpu()
            return t.item() if getattr(t, "ndim", 0) == 0 else t.tolist()
        except Exception:
            return str(obj)
    if isinstance(obj, dict):
        return {str(k): _json_safe(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple, set)):
        return [_json_safe(v) for v in obj]
    return str(obj)


def _instantiate_darksnail_agent(
    *,
    max_actions: int,
    seed: int,
    system2_policy: str = "retrodiction_compiler",
    enable_jepa_sidecar: bool = False,
    jepa_checkpoint: Optional[str] = None,
    enable_vljepa_gate: bool = False,
    enable_v05_stall_solver: bool = False,
    enable_vlm_goal_dsl: bool = False,
    enable_v06_macro_causal: bool = False,
    enable_v07_falsification_click: bool = False,
    enable_v08_best_of_k_click: bool = False,
    v08_best_of_k: int = 4,
) -> Any:
    """Instantiates `DarkSnailArc3Agent`, forwarding optional JEPA/System-2/v0.5/v0.6/v0.7/v0.8 kwargs safely."""
    desired_kwargs: Dict[str, Any] = {
        "max_actions": max_actions,
        "seed": seed,
        "system2_policy": system2_policy,
        "enable_jepa_sidecar": bool(enable_jepa_sidecar),
        "jepa_checkpoint": jepa_checkpoint,
        "enable_vljepa_gate": bool(enable_vljepa_gate),
        "enable_v05_stall_solver": bool(enable_v05_stall_solver),
        "enable_vlm_goal_dsl": bool(enable_vlm_goal_dsl),
        "enable_v06_macro_causal": bool(enable_v06_macro_causal),
        "enable_v07_falsification_click": bool(enable_v07_falsification_click),
        "enable_v08_best_of_k_click": bool(enable_v08_best_of_k_click),
        "v08_best_of_k": max(1, int(v08_best_of_k)),
    }
    try:
        sig = inspect.signature(DarkSnailArc3Agent.__init__)
        params = sig.parameters
        accepts_var_kw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values())
        filtered = (
            dict(desired_kwargs)
            if accepts_var_kw
            else {k: v for k, v in desired_kwargs.items() if k in params}
        )
    except (TypeError, ValueError):
        filtered = {"max_actions": max_actions, "seed": seed}

    agent = DarkSnailArc3Agent(**filtered)
    for attr_name in (
        "system2_policy",
        "enable_jepa_sidecar",
        "jepa_checkpoint",
        "enable_vljepa_gate",
        "enable_v05_stall_solver",
        "enable_vlm_goal_dsl",
        "enable_v06_macro_causal",
        "enable_v07_falsification_click",
        "enable_v08_best_of_k_click",
        "v08_best_of_k",
    ):
        if attr_name not in filtered and not hasattr(agent, attr_name):
            setattr(agent, attr_name, desired_kwargs[attr_name])
    return agent


def _extract_per_game_telemetry(agent: Any, res: Dict[str, Any]) -> None:
    """Populates per-game DSL rule counts, JEPA diagnostics, and v0.5 goal diagnostics on `res`."""
    bridge = getattr(agent, "system2_bridge", None)
    if "verified_dsl_rules_count" not in res:
        if bridge is not None:
            if hasattr(bridge, "get_verified_rules"):
                verified_rules = bridge.get_verified_rules()
            else:
                verified_rules = getattr(bridge, "verified_rules", [])
            res["verified_dsl_rules_count"] = int(len(verified_rules or []))
        else:
            res["verified_dsl_rules_count"] = 0

    if "verified_goal_rules_count" not in res:
        if bridge is not None:
            if hasattr(bridge, "get_verified_goal_rules"):
                verified_goal_rules = bridge.get_verified_goal_rules()
            else:
                verified_goal_rules = getattr(bridge, "verified_goal_rules", [])
            res["verified_goal_rules_count"] = int(len(verified_goal_rules or []))
        else:
            res["verified_goal_rules_count"] = 0

    if "rejected_dsl_rules_count" not in res:
        if bridge is not None:
            if hasattr(bridge, "rejected_rules_count"):
                res["rejected_dsl_rules_count"] = int(getattr(bridge, "rejected_rules_count", 0))
            elif getattr(bridge, "last_result", None) is not None:
                res["rejected_dsl_rules_count"] = int(
                    len(getattr(bridge.last_result, "rejected_rules", []) or [])
                )
            else:
                res["rejected_dsl_rules_count"] = 0
        else:
            res["rejected_dsl_rules_count"] = 0

    if "jepa_diagnostics" not in res or res["jepa_diagnostics"] is None:
        raw_diag: Any = None
        if hasattr(agent, "get_jepa_diagnostics") and callable(agent.get_jepa_diagnostics):
            try:
                raw_diag = agent.get_jepa_diagnostics()
            except Exception:
                raw_diag = None
        if raw_diag is None:
            raw_diag = getattr(agent, "jepa_diagnostics", None)
        if raw_diag is None:
            sidecar = getattr(agent, "jepa_sidecar", None)
            if sidecar is None:
                wm = getattr(agent, "world_model", None)
                sidecar = getattr(wm, "jepa_sidecar", None) if wm is not None else None
            if sidecar is not None:
                for method_name in ("get_diagnostics", "diagnostics"):
                    attr = getattr(sidecar, method_name, None)
                    if callable(attr):
                        try:
                            raw_diag = attr()
                            break
                        except Exception:
                            raw_diag = None
                    elif isinstance(attr, dict):
                        raw_diag = attr
                        break
        res["jepa_diagnostics"] = _json_safe(raw_diag) if isinstance(raw_diag, dict) else {}
    else:
        res["jepa_diagnostics"] = _json_safe(res["jepa_diagnostics"])

    if "v05_diagnostics" not in res or res["v05_diagnostics"] is None:
        raw_v05: Any = None
        if hasattr(agent, "get_v05_diagnostics") and callable(agent.get_v05_diagnostics):
            try:
                raw_v05 = agent.get_v05_diagnostics()
            except Exception:
                raw_v05 = None
        if raw_v05 is None:
            raw_v05 = getattr(agent, "v05_diagnostics", None)
        if raw_v05 is None:
            distiller = getattr(agent, "goal_distiller_v5", None)
            if distiller is None:
                wm = getattr(agent, "world_model", None)
                distiller = getattr(wm, "goal_distiller_v5", None) if wm is not None else None
            if distiller is not None:
                for method_name in ("get_diagnostics", "diagnostics"):
                    attr = getattr(distiller, method_name, None)
                    if callable(attr):
                        try:
                            raw_v05 = attr()
                            break
                        except Exception:
                            raw_v05 = None
                    elif isinstance(attr, dict):
                        raw_v05 = attr
                        break
        res["v05_diagnostics"] = _json_safe(raw_v05) if isinstance(raw_v05, dict) else {}
    else:
        res["v05_diagnostics"] = _json_safe(res["v05_diagnostics"])

    if "v06_diagnostics" not in res or res["v06_diagnostics"] is None:
        raw_v06: Any = None
        if hasattr(agent, "get_v06_diagnostics") and callable(agent.get_v06_diagnostics):
            try:
                raw_v06 = agent.get_v06_diagnostics()
            except Exception:
                raw_v06 = None
        if raw_v06 is None and isinstance(res.get("v05_diagnostics"), dict):
            raw_v06 = res["v05_diagnostics"].get("v06_diagnostics")
        res["v06_diagnostics"] = _json_safe(raw_v06) if isinstance(raw_v06, dict) else {}
    else:
        res["v06_diagnostics"] = _json_safe(res["v06_diagnostics"])

    if "v07_diagnostics" not in res or res["v07_diagnostics"] is None:
        raw_v07: Any = None
        if hasattr(agent, "get_v07_diagnostics") and callable(agent.get_v07_diagnostics):
            try:
                raw_v07 = agent.get_v07_diagnostics()
            except Exception:
                raw_v07 = None
        if raw_v07 is None and isinstance(res.get("v05_diagnostics"), dict):
            raw_v07 = res["v05_diagnostics"].get("v07_diagnostics")
        res["v07_diagnostics"] = _json_safe(raw_v07) if isinstance(raw_v07, dict) else {}
    else:
        res["v07_diagnostics"] = _json_safe(res["v07_diagnostics"])

    if "verified_goal_rules_cumulative_count" not in res:
        if bridge is not None and hasattr(bridge, "cumulative_verified_goal_rules_count"):
            res["verified_goal_rules_cumulative_count"] = int(
                getattr(bridge, "cumulative_verified_goal_rules_count", 0)
            )
        else:
            v05_d = res.get("v05_diagnostics")
            fallback_v05_cnt = (
                int(v05_d.get("verified_goal_rules_count", 0))
                if isinstance(v05_d, dict)
                else 0
            )
            res["verified_goal_rules_cumulative_count"] = max(
                fallback_v05_cnt, int(res.get("verified_goal_rules_count", 0))
            )

    if "zero_stall_vlm_calls" not in res:
        res["zero_stall_vlm_calls"] = int(getattr(agent, "v08_zero_stall_vlm_calls", 0))

    if "v08_diagnostics" not in res or res["v08_diagnostics"] is None:
        raw_v08: Any = None
        if hasattr(agent, "get_v08_diagnostics") and callable(agent.get_v08_diagnostics):
            try:
                raw_v08 = agent.get_v08_diagnostics()
            except Exception:
                raw_v08 = None
        if raw_v08 is None and isinstance(res.get("v05_diagnostics"), dict):
            raw_v08 = res["v05_diagnostics"].get("v08_diagnostics")
        res["v08_diagnostics"] = _json_safe(raw_v08) if isinstance(raw_v08, dict) else {}
    else:
        res["v08_diagnostics"] = _json_safe(res["v08_diagnostics"])


def _aggregate_v06_diagnostics(per_game: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    """Aggregates per-game `v06_diagnostics` into a condition-level summary dict."""
    any_enabled = False
    macro_plans = 0
    weighted_prim_len = 0.0
    subgoals_pushed = 0
    subgoals_achieved = 0
    subgoals_expired = 0
    carried_reval = 0
    jepa_fallbacks = 0
    adaptive_triggers = 0
    for g in per_game:
        d = g.get("v06_diagnostics")
        if not isinstance(d, dict) or not d:
            continue
        any_enabled = True
        mp = int(d.get("macro_plans_triggered", 0))
        macro_plans += mp
        weighted_prim_len += float(d.get("mean_macro_primitive_len", 0.0)) * float(mp)
        subgoals_pushed += int(d.get("causal_subgoals_pushed", 0))
        subgoals_achieved += int(d.get("causal_subgoals_achieved", 0))
        subgoals_expired += int(d.get("causal_subgoals_expired", 0))
        carried_reval += int(d.get("carried_goals_revalidated", 0))
        jepa_fallbacks += int(d.get("jepa_rollout_fallbacks_used", 0))
        adaptive_triggers += int(d.get("adaptive_saturation_triggers", 0))
    if not any_enabled:
        return {}
    return {
        "macro_plans_triggered": macro_plans,
        "mean_macro_primitive_len": (
            round(weighted_prim_len / float(macro_plans), 3) if macro_plans > 0 else 0.0
        ),
        "causal_subgoals_pushed": subgoals_pushed,
        "causal_subgoals_achieved": subgoals_achieved,
        "causal_subgoals_expired": subgoals_expired,
        "carried_goals_revalidated": carried_reval,
        "jepa_rollout_fallbacks_used": jepa_fallbacks,
        "adaptive_saturation_triggers": adaptive_triggers,
    }


def _aggregate_v07_diagnostics(per_game: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    """Aggregates per-game `v07_diagnostics` into a condition-level summary dict."""
    any_enabled = False
    mirage_strikes = 0
    mirage_subgoals = 0
    click_laws_induced = 0
    click_law_kinds: Dict[str, int] = {}
    click_law_predictions_used = 0
    observed_click_transitions = 0
    flat_h_stall_triggers = 0
    flat_h_reset_safety_disarms = 0
    pure_click_vlm_wakes = 0
    mirage_vlm_requeries = 0
    for g in per_game:
        d = g.get("v07_diagnostics")
        if not isinstance(d, dict) or not d:
            continue
        any_enabled = True
        mirage_strikes += int(d.get("mirage_strikes_recorded", 0))
        mirage_subgoals += int(d.get("mirage_triggered_subgoals", 0))
        click_laws_induced += int(d.get("click_laws_induced", 0))
        kinds_raw = d.get("click_law_kinds")
        if isinstance(kinds_raw, (list, tuple, set)):
            for k in kinds_raw:
                ks = str(k)
                click_law_kinds[ks] = click_law_kinds.get(ks, 0) + 1
        elif isinstance(kinds_raw, dict):
            for k, v in kinds_raw.items():
                ks = str(k)
                click_law_kinds[ks] = click_law_kinds.get(ks, 0) + int(v)
        click_law_predictions_used += int(d.get("click_law_predictions_used", 0))
        observed_click_transitions += int(d.get("observed_click_transitions", 0))
        flat_h_stall_triggers += int(d.get("flat_h_stall_triggers", 0))
        flat_h_reset_safety_disarms += int(d.get("flat_h_reset_safety_disarms", 0))
        pure_click_vlm_wakes += int(d.get("pure_click_vlm_wakes", 0))
        mirage_vlm_requeries += int(d.get("mirage_vlm_requeries", 0))
    if not any_enabled:
        return {}
    return {
        "mirage_strikes_recorded": mirage_strikes,
        "mirage_triggered_subgoals": mirage_subgoals,
        "click_laws_induced": click_laws_induced,
        "click_law_kinds": dict(sorted(click_law_kinds.items())),
        "click_law_predictions_used": click_law_predictions_used,
        "observed_click_transitions": observed_click_transitions,
        "flat_h_stall_triggers": flat_h_stall_triggers,
        "flat_h_reset_safety_disarms": flat_h_reset_safety_disarms,
        "pure_click_vlm_wakes": pure_click_vlm_wakes,
        "mirage_vlm_requeries": mirage_vlm_requeries,
    }


def _aggregate_v08_diagnostics(per_game: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    """Aggregates per-game `v08_diagnostics` into a condition-level summary dict."""
    any_enabled = False
    v08_best_of_k = 0
    zero_stall_vlm_calls = 0
    zero_stall_vlm_calls_suppressed = 0
    best_of_k_backup_calls = 0
    best_of_k_backup_hits = 0
    best_of_k_candidates_evaluated = 0
    best_of_k_candidates_rejected_total = 0
    best_of_k_unique_backup_candidates = 0
    best_of_k_backup_fallbacks = 0
    best_of_k_generation_errors = 0
    clock_mask_resyncs = 0
    playfield_scoped_laws_induced = 0
    verified_goal_rules_cumulative_count = 0
    for g in per_game:
        d = g.get("v08_diagnostics")
        if not isinstance(d, dict) or not d:
            continue
        any_enabled = True
        if v08_best_of_k <= 0 and "v08_best_of_k" in d:
            v08_best_of_k = int(d.get("v08_best_of_k", 4))
        zero_stall_vlm_calls += int(d.get("zero_stall_vlm_calls", 0))
        zero_stall_vlm_calls_suppressed += int(d.get("zero_stall_vlm_calls_suppressed", 0))
        best_of_k_backup_calls += int(d.get("best_of_k_backup_calls", 0))
        best_of_k_backup_hits += int(d.get("best_of_k_backup_hits", 0))
        best_of_k_candidates_evaluated += int(d.get("best_of_k_candidates_evaluated", 0))
        best_of_k_candidates_rejected_total += int(
            d.get("best_of_k_candidates_rejected_total", 0)
        )
        best_of_k_unique_backup_candidates += int(
            d.get("best_of_k_unique_backup_candidates", 0)
        )
        best_of_k_backup_fallbacks += int(d.get("best_of_k_backup_fallbacks", 0))
        best_of_k_generation_errors += int(d.get("best_of_k_generation_errors", 0))
        clock_mask_resyncs += int(d.get("clock_mask_resyncs", 0))
        playfield_scoped_laws_induced += int(d.get("playfield_scoped_laws_induced", 0))
        verified_goal_rules_cumulative_count += int(
            d.get("verified_goal_rules_cumulative_count", 0)
        )
    if not any_enabled:
        return {}
    return {
        "enable_v08_best_of_k_click": True,
        "v08_best_of_k": v08_best_of_k if v08_best_of_k > 0 else 4,
        "zero_stall_vlm_calls": zero_stall_vlm_calls,
        "zero_stall_vlm_calls_suppressed": zero_stall_vlm_calls_suppressed,
        "best_of_k_backup_calls": best_of_k_backup_calls,
        "best_of_k_backup_hits": best_of_k_backup_hits,
        "best_of_k_candidates_evaluated": best_of_k_candidates_evaluated,
        "best_of_k_candidates_rejected_total": best_of_k_candidates_rejected_total,
        "best_of_k_unique_backup_candidates": best_of_k_unique_backup_candidates,
        "best_of_k_backup_fallbacks": best_of_k_backup_fallbacks,
        "best_of_k_generation_errors": best_of_k_generation_errors,
        "clock_mask_resyncs": clock_mask_resyncs,
        "playfield_scoped_laws_induced": playfield_scoped_laws_induced,
        "verified_goal_rules_cumulative_count": verified_goal_rules_cumulative_count,
    }


def apply_stiefel_lora_adapter(lh_model: Any, stiefel_lora_path: str) -> Dict[str, Any]:
    """
    Injects matching Stiefel-LoRA modules (if not already present) using checkpoint metadata
    and loads the pinned `.safetensors` adapter weights via `load_stiefel_lora_adapter`.
    """
    import torch
    import torch.nn as nn

    from darksnail.auto_finetune import (
        StiefelLoRAConfig,
        inject_stiefel_lora,
        iter_stiefel_lora_modules,
        load_stiefel_lora_adapter,
    )

    path_str = str(stiefel_lora_path)
    if isinstance(lh_model, nn.Module) and not list(iter_stiefel_lora_modules(lh_model)):
        cfg: Optional[StiefelLoRAConfig] = None
        if Path(path_str).is_file():
            meta: Dict[str, Any] = {}
            try:
                from safetensors import safe_open

                with safe_open(path_str, framework="pt", device="cpu") as f:
                    meta = dict(f.metadata() or {})
            except Exception:
                try:
                    ckpt = torch.load(path_str, map_location="cpu", weights_only=False)
                    if isinstance(ckpt, dict):
                        meta = dict(ckpt.get("metadata", {}) or {})
                except Exception:
                    meta = {}
            raw_cfg = meta.get("config")
            if raw_cfg is not None:
                parsed_cfg = json.loads(raw_cfg) if isinstance(raw_cfg, str) else raw_cfg
                if isinstance(parsed_cfg, dict):
                    cfg = StiefelLoRAConfig.from_dict(parsed_cfg)
        inject_stiefel_lora(lh_model, cfg if cfg is not None else StiefelLoRAConfig())

    load_info = load_stiefel_lora_adapter(lh_model, path_str, strict=True)
    if hasattr(lh_model, "parameters") and callable(lh_model.parameters):
        for p in lh_model.parameters():
            if getattr(p, "requires_grad", False):
                p.requires_grad_(False)
    if hasattr(lh_model, "eval") and callable(lh_model.eval):
        lh_model.eval()
    print(
        f"Loaded Stiefel-LoRA adapter '{path_str}' "
        f"(modules={load_info.get('loaded_modules', 0)}, "
        f"tensors={load_info.get('loaded_tensors', 0)}).",
        flush=True,
    )
    return load_info


def load_gemma4_system2_bundle(
    model_id: str,
    dtype_name: str = "bfloat16",
    system2_mode: str = "multimodal",
    gcs_model_uri: Optional[str] = None,
) -> Tuple[Any, Any, Optional[Any]]:
    """
    Loads `(model, tokenizer, processor)` for Gemma 4 System-2 deliberation.
    Uses `AutoProcessor` + multimodal conditional generation when `system2_mode == 'multimodal'`,
    falling back gracefully to `AutoTokenizer` + `AutoModelForCausalLM` when needed.
    When `gcs_model_uri` (`gs://...`) is provided, streams weights directly via
    `darksnail.gcs_fast_loader.load_hf_model_fast_from_gcs` (0 B tmpfs writes on Cloud Run).
    """
    import torch
    import transformers

    torch_dtype = resolve_torch_dtype(dtype_name)
    processor: Optional[Any] = None
    tokenizer: Any = None
    model: Any = None

    if system2_mode == "multimodal" and hasattr(transformers, "AutoProcessor"):
        try:
            processor = transformers.AutoProcessor.from_pretrained(model_id)
            tokenizer = getattr(processor, "tokenizer", None)
        except Exception:
            processor = None

    if tokenizer is None:
        tokenizer = transformers.AutoTokenizer.from_pretrained(model_id)

    if gcs_model_uri:
        from darksnail.gcs_fast_loader import load_hf_model_fast_from_gcs

        preferred_cls: Optional[Any] = None
        if system2_mode == "multimodal":
            for cls_name in (
                "AutoModelForImageTextToText",
                "Gemma4ForConditionalGeneration",
                "AutoModelForCausalLM",
            ):
                preferred_cls = getattr(transformers, cls_name, None)
                if preferred_cls is not None:
                    break
        else:
            preferred_cls = getattr(transformers, "AutoModelForCausalLM", None)

        eff_dtype = torch.bfloat16 if torch_dtype == "auto" else torch_dtype
        target_device = "cuda:0" if torch.cuda.is_available() else "cpu"
        model, telemetry = load_hf_model_fast_from_gcs(
            model_id,
            gcs_model_uri=gcs_model_uri,
            model_class=preferred_cls,
            torch_dtype=eff_dtype,
            device=target_device,
            fallback_to_from_pretrained=True,
        )
        print(
            f"Loaded Gemma 4 via gcs_fast_loader (mode={telemetry.get('loader_mode')}, "
            f"elapsed={telemetry.get('elapsed_sec', 0.0):.2f}s, "
            f"throughput={telemetry.get('throughput_mb_s', 0.0):.1f} MB/s).",
            flush=True,
        )

    load_kwargs: Dict[str, Any] = {"device_map": "auto"}
    if torch_dtype != "auto":
        load_kwargs["torch_dtype"] = torch_dtype

    if model is None and system2_mode == "multimodal":
        for cls_name in (
            "Gemma4ForConditionalGeneration",
            "AutoModelForImageTextToText",
            "AutoModelForCausalLM",
        ):
            model_cls = getattr(transformers, cls_name, None)
            if model_cls is None:
                continue
            try:
                model = model_cls.from_pretrained(model_id, **load_kwargs)
                break
            except Exception:
                model = None

    if model is None:
        model = transformers.AutoModelForCausalLM.from_pretrained(model_id, **load_kwargs)

    model.eval()
    return model, tokenizer, processor


def evaluate_condition(
    condition_name: str,
    env_dir: Path,
    game_ids: List[str],
    max_actions: int,
    seed: int,
    lh_model: Any | None = None,
    tokenizer: Any | None = None,
    processor: Any | None = None,
    system2_mode: str = "symbolic_offline",
    hook_layer: int = 29,
    system2_policy: str = "retrodiction_compiler",
    enable_jepa_sidecar: bool = False,
    jepa_checkpoint: Optional[str] = None,
    enable_vljepa_gate: bool = False,
    enable_v05_stall_solver: bool = False,
    enable_vlm_goal_dsl: bool = False,
    enable_v06_macro_causal: bool = False,
    enable_v07_falsification_click: bool = False,
    enable_v08_best_of_k_click: bool = False,
    v08_best_of_k: int = 4,
) -> Dict[str, Any]:
    _require_arc_runtime()
    arc = Arcade(operation_mode=OperationMode.OFFLINE, environments_dir=str(env_dir))
    scorecard_id = arc.create_scorecard()
    t0 = time.perf_counter()

    per_game: List[Dict[str, Any]] = []
    for idx, gid in enumerate(game_ids):
        gt0 = time.perf_counter()
        env = arc.make(gid, scorecard_id=scorecard_id)
        if condition_name == "random_legal":
            res = run_random_legal_episode(env, max_actions=max_actions, seed=seed + idx)
            res.setdefault("verified_dsl_rules_count", 0)
            res.setdefault("verified_goal_rules_count", 0)
            res.setdefault("verified_goal_rules_cumulative_count", 0)
            res.setdefault("rejected_dsl_rules_count", 0)
            res.setdefault("zero_stall_vlm_calls", 0)
            res.setdefault("jepa_diagnostics", {})
            res.setdefault("v05_diagnostics", {})
            res.setdefault("v06_diagnostics", {})
            res.setdefault("v07_diagnostics", {})
            res.setdefault("v08_diagnostics", {})
        elif condition_name == "unshielded_greedy":
            res = run_unshielded_greedy_episode(env, max_actions=max_actions, seed=seed + idx)
            res.setdefault("verified_dsl_rules_count", 0)
            res.setdefault("verified_goal_rules_count", 0)
            res.setdefault("verified_goal_rules_cumulative_count", 0)
            res.setdefault("rejected_dsl_rules_count", 0)
            res.setdefault("zero_stall_vlm_calls", 0)
            res.setdefault("jepa_diagnostics", {})
            res.setdefault("v05_diagnostics", {})
            res.setdefault("v06_diagnostics", {})
            res.setdefault("v07_diagnostics", {})
            res.setdefault("v08_diagnostics", {})
        elif condition_name == "darksnail_v2_arc3":
            agent = _instantiate_darksnail_agent(
                max_actions=max_actions,
                seed=seed,
                system2_policy=system2_policy,
                enable_jepa_sidecar=enable_jepa_sidecar,
                jepa_checkpoint=jepa_checkpoint,
                enable_vljepa_gate=enable_vljepa_gate,
                enable_v05_stall_solver=enable_v05_stall_solver,
                enable_vlm_goal_dsl=enable_vlm_goal_dsl,
                enable_v06_macro_causal=enable_v06_macro_causal,
                enable_v07_falsification_click=enable_v07_falsification_click,
                enable_v08_best_of_k_click=enable_v08_best_of_k_click,
                v08_best_of_k=v08_best_of_k,
            )
            if lh_model is not None and system2_mode != "symbolic_offline":
                try:
                    agent.attach_gemma4_system2(
                        lh_model,
                        tokenizer=tokenizer,
                        processor=processor,
                        hook_layer=hook_layer,
                        system2_mode=system2_mode,
                        system2_policy=system2_policy,
                    )
                except TypeError:
                    try:
                        agent.attach_gemma4_system2(
                            lh_model,
                            tokenizer=tokenizer,
                            processor=processor,
                            hook_layer=hook_layer,
                            system2_mode=system2_mode,
                        )
                    except TypeError:
                        agent.attach_gemma4_system2(lh_model, tokenizer=tokenizer, hook_layer=hook_layer)
                eff_best_of_k = max(1, int(v08_best_of_k)) if enable_v08_best_of_k_click else 1
                if getattr(agent, "system2_bridge", None) is None:
                    try:
                        agent.system2_bridge = Arc3System2Bridge(
                            lh_model=lh_model,
                            tokenizer=tokenizer,
                            processor=processor,
                            hook_layer=hook_layer,
                            system2_mode=system2_mode,
                            system2_policy=system2_policy,
                            goal_dsl_mode=bool(enable_vlm_goal_dsl),
                            seed=seed,
                            goal_dsl_best_of_k=eff_best_of_k,
                        )
                    except TypeError:
                        agent.system2_bridge = Arc3System2Bridge(
                            lh_model=lh_model,
                            tokenizer=tokenizer,
                            processor=processor,
                            hook_layer=hook_layer,
                            system2_mode=system2_mode,
                            system2_policy=system2_policy,
                            goal_dsl_mode=bool(enable_vlm_goal_dsl),
                            seed=seed,
                        )
                        setattr(agent.system2_bridge, "goal_dsl_best_of_k", eff_best_of_k)
                else:
                    agent.system2_bridge.system2_policy = system2_policy
                    if enable_vlm_goal_dsl:
                        agent.system2_bridge.goal_dsl_mode = True
                    if enable_v08_best_of_k_click:
                        setattr(agent.system2_bridge, "goal_dsl_best_of_k", eff_best_of_k)
                    if not getattr(agent.system2_bridge, "_explicit_max_new_tokens", False):
                        agent.system2_bridge.max_new_tokens = (
                            48 if system2_policy == "retrodiction_compiler" else 96
                        )
            res = agent.play_game(env, max_actions=max_actions)
            _extract_per_game_telemetry(agent, res)
        else:
            raise ValueError(f"Unknown condition: {condition_name}")
        res["wall_time_sec"] = round(time.perf_counter() - gt0, 3)
        per_game.append(res)
        print(
            f"[{condition_name}] ({idx+1:02d}/{len(game_ids):02d}) {res['game_id']}: "
            f"levels={res['levels_completed']}/{res['win_levels']} won={res['won']} "
            f"actions={res['actions_taken']} clock_px={res['clock_pixels_masked']} "
            f"trop_rules={res.get('tropical_rules_induced', 0)} "
            f"latch_states={res.get('fsa_latch_states_discovered', 0)} "
            f"dsl_ok={res.get('verified_dsl_rules_count', 0)} "
            f"dsl_rej={res.get('rejected_dsl_rules_count', 0)} "
            f"({res['wall_time_sec']:.2f}s)",
            flush=True,
        )

    scorecard = arc.close_scorecard(scorecard_id)
    sc_dict = scorecard.model_dump() if scorecard is not None else {}
    env_scores_by_id = {
        item["id"]: float(item.get("score", 0.0)) for item in sc_dict.get("environments", [])
    }
    for g_res in per_game:
        g_res["official_rhae_score"] = env_scores_by_id.get(g_res["game_id"], 0.0)

    total_levels_completed = sum(int(g["levels_completed"]) for g in per_game)
    total_levels_available = sum(int(g["win_levels"]) for g in per_game)
    games_with_level_solved = sum(1 for g in per_game if int(g["levels_completed"]) >= 1)
    full_games_won = sum(1 for g in per_game if bool(g["won"]))
    total_actions = sum(int(g["actions_taken"]) for g in per_game)
    total_tropical_rules = sum(int(g.get("tropical_rules_induced", 0)) for g in per_game)
    total_latch_states = sum(int(g.get("fsa_latch_states_discovered", 0)) for g in per_game)
    total_verified_dsl_rules = sum(int(g.get("verified_dsl_rules_count", 0)) for g in per_game)
    total_verified_goal_rules = sum(int(g.get("verified_goal_rules_count", 0)) for g in per_game)
    total_verified_goal_rules_cumulative = sum(
        int(g.get("verified_goal_rules_cumulative_count", 0)) for g in per_game
    )
    total_rejected_dsl_rules = sum(int(g.get("rejected_dsl_rules_count", 0)) for g in per_game)
    total_zero_stall_vlm_calls = sum(int(g.get("zero_stall_vlm_calls", 0)) for g in per_game)

    return {
        "condition": condition_name,
        "max_actions_per_game": max_actions,
        "enable_v08_best_of_k_click": bool(enable_v08_best_of_k_click),
        "v08_best_of_k": max(1, int(v08_best_of_k)),
        "num_games": len(game_ids),
        "total_levels_available": total_levels_available,
        "total_levels_completed": total_levels_completed,
        "level_completion_rate_pct": round(
            100.0 * float(total_levels_completed) / float(max(1, total_levels_available)), 2
        ),
        "games_with_at_least_1_level_completed": games_with_level_solved,
        "games_with_at_least_1_level_pct": round(
            100.0 * float(games_with_level_solved) / float(max(1, len(game_ids))), 2
        ),
        "full_games_won": full_games_won,
        "official_rhae_scorecard_score_pct": round(float(sc_dict.get("score", 0.0)), 4),
        "total_actions_taken": total_actions,
        "total_tropical_rules_induced": total_tropical_rules,
        "total_fsa_latch_states_discovered": total_latch_states,
        "total_verified_dsl_rules": total_verified_dsl_rules,
        "total_verified_goal_rules": total_verified_goal_rules,
        "total_verified_goal_rules_cumulative": total_verified_goal_rules_cumulative,
        "total_rejected_dsl_rules": total_rejected_dsl_rules,
        "zero_stall_vlm_calls": total_zero_stall_vlm_calls,
        "v06_diagnostics": _aggregate_v06_diagnostics(per_game),
        "v07_diagnostics": _aggregate_v07_diagnostics(per_game),
        "v08_diagnostics": _aggregate_v08_diagnostics(per_game),
        "mean_actions_per_completed_level": round(
            float(total_actions) / float(total_levels_completed), 2
        )
        if total_levels_completed > 0
        else None,
        "wall_time_sec": round(time.perf_counter() - t0, 2),
        "per_game": per_game,
    }


PUBLIC_25_GAME_IDS: List[str] = [
    "ar25", "bp35", "cd82", "cn04", "dc22", "ft09", "g50t", "ka59", "lf52",
    "lp85", "ls20", "m0r0", "r11l", "re86", "s5i5", "sb26", "sc25", "sk48",
    "sp80", "su15", "tn36", "tr87", "tu93", "vc33", "wa30",
]


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Evaluate DarkSnail V2 on 25 ARC-AGI-3 offline games.")
    parser.add_argument(
        "--env-dir",
        type=str,
        default=str(ROOT_DIR / "data" / "arc_agi_3_environments"),
        help="Path to offline ARC-AGI-3 environments directory.",
    )
    parser.add_argument(
        "--max-actions",
        type=int,
        default=1000,
        help="Action budget per game.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=0,
        help="Random seed.",
    )
    parser.add_argument(
        "--output",
        type=str,
        default=str(ROOT_DIR / "results" / "darksnail_arc3_evaluation_summary.json"),
        help="Output JSON summary path.",
    )
    parser.add_argument(
        "--condition",
        type=str,
        default="all",
        choices=["all", "darksnail_v2_arc3", "random_legal", "unshielded_greedy"],
        help="Condition to evaluate (default: all).",
    )
    parser.add_argument(
        "--game-ids",
        type=str,
        nargs="*",
        default=None,
        help="Specific game IDs to evaluate (default: all discovered games).",
    )
    parser.add_argument(
        "--gemma4-model",
        type=str,
        default=None,
        help="Optional HuggingFace model ID or local path for Gemma 4 System-2 (e.g. google/gemma-4-31B-it).",
    )
    parser.add_argument(
        "--system2-mode",
        type=str,
        default=None,
        choices=["symbolic_offline", "multimodal", "text_only"],
        help="System-2 deliberation mode (default: 'multimodal' if --gemma4-model is set, else 'symbolic_offline').",
    )
    parser.add_argument(
        "--system2-policy",
        type=str,
        default="retrodiction_compiler",
        choices=list(VALID_SYSTEM2_POLICIES),
        help="System-2 gating policy: 'retrodiction_compiler' (default, 0-regression 100%% replay gate) or 'prior_injection'.",
    )
    parser.add_argument(
        "--gemma4-dtype",
        type=str,
        default="bfloat16",
        choices=["bfloat16", "float16", "float32", "auto"],
        help="Weight dtype for Gemma 4 System-2 model loading (default: bfloat16).",
    )
    parser.add_argument(
        "--hook-layer",
        type=int,
        default=29,
        help="Decoder layer index for Gemma 4 Callosal shell hook (default: 29).",
    )
    parser.add_argument(
        "--stiefel-lora",
        type=str,
        default=None,
        help=(
            "Optional path to a pinned Stiefel-LoRA safetensors adapter "
            "(e.g. checkpoints/weight_space_surgery/gemma4_arc3_dsl_stageB1_offline_stiefel_lora.safetensors) "
            "applied onto lh_model via darksnail.auto_finetune.load_stiefel_lora_adapter."
        ),
    )
    parser.add_argument(
        "--gcs-model-uri",
        type=str,
        default=None,
        help="Optional GCS URI (gs://...) passed to darksnail.gcs_fast_loader when loading Gemma 4 31B on Cloud Run.",
    )
    parser.add_argument(
        "--enable-jepa-sidecar",
        action="store_true",
        default=False,
        help="Enable online Spherical Fork-JEPA sidecar on DarkSnailArc3Agent.",
    )
    parser.add_argument(
        "--jepa-checkpoint",
        type=str,
        default=None,
        help="Optional path to a pretrained SphericalForkJEPA / VLJEPACallosalGate checkpoint.",
    )
    parser.add_argument(
        "--enable-vljepa-gate",
        action="store_true",
        default=False,
        help="Enable VL-JEPA Callosal Wake Gate on DarkSnailArc3Agent / Arc3System2Bridge.",
    )
    parser.add_argument(
        "--enable-v05-stall-solver",
        action="store_true",
        default=False,
        help="Enable DarkSnail v0.5 Stall-Activated Cross-Level Goal Distiller & Prefix Tabu solver.",
    )
    parser.add_argument(
        "--enable-vlm-goal-dsl",
        action="store_true",
        default=False,
        help="Enable DarkSnail v0.5 Executable @goal_* Predicate DSL compilation on System-2.",
    )
    parser.add_argument(
        "--enable-v06-macro-causal",
        action="store_true",
        default=False,
        help="Enable DarkSnail v0.6.0 Option-Level Macro Beam Planner, CausalSubgoalStack, Adaptive Saturation, and Role-Goal Carryover.",
    )
    parser.add_argument(
        "--enable-v07-falsification-click",
        action="store_true",
        default=False,
        help="Enable DarkSnail v0.7.0 Empirical Goal Falsification, ComponentClickDreamer, Safe Flat-H Stall Wake, and 8-Schema Predicates.",
    )
    parser.add_argument(
        "--enable-v08-best-of-k-click",
        action="store_true",
        default=False,
        help="Enable DarkSnail v0.8.0 Greedy-Anchored Conditional Best-of-K Goal Decoding, Zero-Stall Wake Gate, and Clock-Synced Playfield Click Laws.",
    )
    parser.add_argument(
        "--v08-best-of-k",
        type=int,
        default=4,
        help="Best-of-K budget for v0.8.0 Greedy-Anchored Conditional Goal Decoding (default: 4).",
    )
    return parser


def resolve_system2_mode(args: argparse.Namespace) -> str:
    if getattr(args, "system2_mode", None) is not None:
        return str(args.system2_mode)
    return "multimodal" if getattr(args, "gemma4_model", None) else "symbolic_offline"


def main(argv: Optional[Sequence[str]] = None) -> None:
    parser = build_arg_parser()
    args = parser.parse_args(argv)
    effective_system2_mode = resolve_system2_mode(args)

    lh_model: Any | None = None
    tokenizer: Any | None = None
    processor: Any | None = None
    if args.gemma4_model and effective_system2_mode != "symbolic_offline":
        print(
            f"Loading Gemma 4 System-2 model '{args.gemma4_model}' "
            f"(mode={effective_system2_mode}, dtype={args.gemma4_dtype}, "
            f"gcs_model_uri={args.gcs_model_uri})...",
            flush=True,
        )
        lh_model, tokenizer, processor = load_gemma4_system2_bundle(
            args.gemma4_model,
            dtype_name=args.gemma4_dtype,
            system2_mode=effective_system2_mode,
            gcs_model_uri=args.gcs_model_uri,
        )
        if args.stiefel_lora:
            apply_stiefel_lora_adapter(lh_model, args.stiefel_lora)

    _require_arc_runtime()
    env_dir = Path(args.env_dir)
    probe_arc = Arcade(operation_mode=OperationMode.OFFLINE, environments_dir=str(env_dir))
    all_game_ids = sorted({e.game_id.split("-")[0] for e in probe_arc.available_environments})
    game_ids = [gid for gid in all_game_ids if args.game_ids is None or any(gid.startswith(x) or x.startswith(gid) for x in args.game_ids)]
    print(f"Discovered {len(all_game_ids)} offline ARC-AGI-3 games, evaluating {len(game_ids)}: {game_ids}", flush=True)

    out_path = Path(args.output)
    existing_summary: Dict[str, Any] = {}
    if out_path.exists():
        try:
            existing_summary = json.loads(out_path.read_text(encoding="utf-8"))
        except Exception:
            existing_summary = {}

    conditions = (
        ["random_legal", "unshielded_greedy", "darksnail_v2_arc3"]
        if args.condition == "all"
        else [args.condition]
    )
    results_by_cond: Dict[str, Dict[str, Any]] = existing_summary.get("conditions", {})

    for cond in conditions:
        print(
            f"\n=== Evaluating Condition: {cond} (max_actions={args.max_actions}, "
            f"system2_mode={effective_system2_mode}, system2_policy={args.system2_policy}) ===",
            flush=True,
        )
        cond_res = evaluate_condition(
            cond,
            env_dir=env_dir,
            game_ids=game_ids,
            max_actions=args.max_actions,
            seed=args.seed,
            lh_model=lh_model if cond == "darksnail_v2_arc3" else None,
            tokenizer=tokenizer if cond == "darksnail_v2_arc3" else None,
            processor=processor if cond == "darksnail_v2_arc3" else None,
            system2_mode=effective_system2_mode if cond == "darksnail_v2_arc3" else "symbolic_offline",
            hook_layer=args.hook_layer,
            system2_policy=args.system2_policy,
            enable_jepa_sidecar=bool(args.enable_jepa_sidecar) if cond == "darksnail_v2_arc3" else False,
            jepa_checkpoint=args.jepa_checkpoint if cond == "darksnail_v2_arc3" else None,
            enable_vljepa_gate=bool(args.enable_vljepa_gate) if cond == "darksnail_v2_arc3" else False,
            enable_v05_stall_solver=bool(args.enable_v05_stall_solver) if cond == "darksnail_v2_arc3" else False,
            enable_vlm_goal_dsl=bool(args.enable_vlm_goal_dsl) if cond == "darksnail_v2_arc3" else False,
            enable_v06_macro_causal=bool(args.enable_v06_macro_causal) if cond == "darksnail_v2_arc3" else False,
            enable_v07_falsification_click=bool(args.enable_v07_falsification_click) if cond == "darksnail_v2_arc3" else False,
            enable_v08_best_of_k_click=bool(args.enable_v08_best_of_k_click) if cond == "darksnail_v2_arc3" else False,
            v08_best_of_k=max(1, int(args.v08_best_of_k)) if cond == "darksnail_v2_arc3" else 1,
        )
        if cond in existing_summary.get("conditions", {}) and len(game_ids) < len(all_game_ids):
            prev_games = {g["game_id"].split("-")[0]: g for g in existing_summary["conditions"][cond].get("per_game", [])}
            for g in cond_res["per_game"]:
                prev_games[g["game_id"].split("-")[0]] = g
            merged_per_game = [prev_games[gid] for gid in all_game_ids if gid in prev_games]
            cond_res["per_game"] = merged_per_game
            cond_res["num_games"] = len(merged_per_game)
            cond_res["total_levels_completed"] = sum(int(g["levels_completed"]) for g in merged_per_game)
            cond_res["total_levels_available"] = sum(int(g["win_levels"]) for g in merged_per_game)
            cond_res["level_completion_rate_pct"] = round(100.0 * float(cond_res["total_levels_completed"]) / float(max(1, cond_res["total_levels_available"])), 2)
            cond_res["games_with_at_least_1_level_completed"] = sum(1 for g in merged_per_game if int(g["levels_completed"]) >= 1)
            cond_res["games_with_at_least_1_level_pct"] = round(100.0 * float(cond_res["games_with_at_least_1_level_completed"]) / float(max(1, len(merged_per_game))), 2)
            cond_res["full_games_won"] = sum(1 for g in merged_per_game if bool(g["won"]))
            cond_res["total_actions_taken"] = sum(int(g["actions_taken"]) for g in merged_per_game)
            cond_res["total_verified_dsl_rules"] = sum(
                int(g.get("verified_dsl_rules_count", 0)) for g in merged_per_game
            )
            cond_res["total_verified_goal_rules"] = sum(
                int(g.get("verified_goal_rules_count", 0)) for g in merged_per_game
            )
            cond_res["total_verified_goal_rules_cumulative"] = sum(
                int(g.get("verified_goal_rules_cumulative_count", 0)) for g in merged_per_game
            )
            cond_res["total_rejected_dsl_rules"] = sum(
                int(g.get("rejected_dsl_rules_count", 0)) for g in merged_per_game
            )
            cond_res["zero_stall_vlm_calls"] = sum(
                int(g.get("zero_stall_vlm_calls", 0)) for g in merged_per_game
            )
            cond_res["v06_diagnostics"] = _aggregate_v06_diagnostics(merged_per_game)
            cond_res["v07_diagnostics"] = _aggregate_v07_diagnostics(merged_per_game)
            cond_res["v08_diagnostics"] = _aggregate_v08_diagnostics(merged_per_game)
            cond_res["mean_actions_per_completed_level"] = (
                round(float(cond_res["total_actions_taken"]) / float(cond_res["total_levels_completed"]), 2)
                if cond_res["total_levels_completed"] > 0
                else None
            )
            cond_res["official_rhae_scorecard_score_pct"] = round(
                sum(float(g.get("official_rhae_score", 0.0)) for g in merged_per_game)
                / float(max(1, len(merged_per_game))),
                4,
            )
            cond_res["wall_time_sec"] = round(
                sum(float(g.get("wall_time_sec", 0.0)) for g in merged_per_game), 2
            )
        results_by_cond[cond] = cond_res

    if "darksnail_v2_arc3" in results_by_cond and "random_legal" in results_by_cond and "unshielded_greedy" in results_by_cond:
        ds_levels = [g["levels_completed"] for g in results_by_cond["darksnail_v2_arc3"]["per_game"]]
        rnd_levels = [g["levels_completed"] for g in results_by_cond["random_legal"]["per_game"]]
        grd_levels = [g["levels_completed"] for g in results_by_cond["unshielded_greedy"]["per_game"]]

        ds_rhae = [g["official_rhae_score"] for g in results_by_cond["darksnail_v2_arc3"]["per_game"]]
        rnd_rhae = [g["official_rhae_score"] for g in results_by_cond["random_legal"]["per_game"]]
        grd_rhae = [g["official_rhae_score"] for g in results_by_cond["unshielded_greedy"]["per_game"]]

        paired_stats = {
            "darksnail_vs_random_levels_completed": compute_paired_stats(ds_levels, rnd_levels),
            "darksnail_vs_unshielded_greedy_levels_completed": compute_paired_stats(
                ds_levels, grd_levels
            ),
            "darksnail_vs_random_rhae_score": compute_paired_stats(ds_rhae, rnd_rhae),
            "darksnail_vs_unshielded_greedy_rhae_score": compute_paired_stats(ds_rhae, grd_rhae),
        }
    else:
        paired_stats = existing_summary.get("paired_statistics", {})

    summary = {
        "benchmark": "ARC-AGI-3 Public Offline Suite (25 Games, 183 Levels)",
        "max_actions_per_game": args.max_actions,
        "seed": args.seed,
        "system2_mode": effective_system2_mode,
        "system2_policy": args.system2_policy,
        "gemma4_model": args.gemma4_model,
        "gemma4_dtype": args.gemma4_dtype if args.gemma4_model else None,
        "gcs_model_uri": args.gcs_model_uri,
        "stiefel_lora_path": args.stiefel_lora,
        "enable_jepa_sidecar": bool(args.enable_jepa_sidecar),
        "jepa_checkpoint": args.jepa_checkpoint,
        "enable_vljepa_gate": bool(args.enable_vljepa_gate),
        "enable_v05_stall_solver": bool(args.enable_v05_stall_solver),
        "enable_vlm_goal_dsl": bool(args.enable_vlm_goal_dsl),
        "enable_v06_macro_causal": bool(args.enable_v06_macro_causal),
        "enable_v07_falsification_click": bool(args.enable_v07_falsification_click),
        "enable_v08_best_of_k_click": bool(args.enable_v08_best_of_k_click),
        "v08_best_of_k": max(1, int(args.v08_best_of_k)),
        "conditions": results_by_cond,
        "paired_statistics": paired_stats,
    }

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\nSaved complete evaluation summary to {out_path}", flush=True)

    print("\n| Condition | Levels Completed | Level % | Games >= 1 Level | Full Games Won | Official RHAE Score (%) |")
    print("|---|---:|---:|---:|---:|---:|")
    for cond in conditions:
        c = results_by_cond[cond]
        print(
            f"| `{cond}` | {c['total_levels_completed']} / {c['total_levels_available']} "
            f"| {c['level_completion_rate_pct']:.2f}% "
            f"| {c['games_with_at_least_1_level_completed']} / {c['num_games']} "
            f"| {c['full_games_won']} / {c['num_games']} "
            f"| {c['official_rhae_scorecard_score_pct']:.2f}% |"
        )


if __name__ == "__main__":
    main()
