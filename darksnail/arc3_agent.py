"""
darksnail.arc3_agent: Bi-Hemispheric DarkSnail V2 + Gemma 4 31B Interactive Agent (`DarkSnailArc3Agent`).
"""

from __future__ import annotations

from collections import deque
from enum import Enum
import math
from types import SimpleNamespace
from typing import Any, Dict, Iterable, List, Optional, Sequence, Set, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .antenna import DarkSnailSchedule, ZenoAmygdalaController
from .arc3_neural import Arc3AffectiveAmygdalaRouter, Arc3EpisodicBeltramiShell
from .arc3_perception import extract_arc3_beltrami_medoids
from .arc3_primitives import ActionKey, _extract_subframes_2d, _frame_to_2d_numpy, _r4_flag
from .arc3_world_model import DarkSnailArc3WorldModel
from .gemma4 import Gemma4BeltramiCallosalShell


class _FallbackGameState(Enum):
    """Lightweight CI fallback for `arcengine.GameState` when `arcengine` is not installed."""

    NOT_PLAYED = "NOT_PLAYED"
    NOT_FINISHED = "NOT_FINISHED"
    WIN = "WIN"
    GAME_OVER = "GAME_OVER"

    def __str__(self) -> str:
        return f"GameState.{self.name}"


class _FallbackActionDescriptor:
    """Returns a fresh `_FallbackGameAction` on every class-attribute read to prevent shared mutation."""

    def __init__(self, act_id: int) -> None:
        self._act_id = int(act_id)

    def __get__(self, obj: Any, objtype: Optional[type] = None) -> "_FallbackGameAction":
        cls = objtype if objtype is not None else _FallbackGameAction
        return cls(self._act_id)


class _FallbackGameAction:
    """Lightweight CI fallback for `arcengine.GameAction` when `arcengine` is not installed."""

    RESET: Any = _FallbackActionDescriptor(0)
    ACTION1: Any = _FallbackActionDescriptor(1)
    ACTION2: Any = _FallbackActionDescriptor(2)
    ACTION3: Any = _FallbackActionDescriptor(3)
    ACTION4: Any = _FallbackActionDescriptor(4)
    ACTION5: Any = _FallbackActionDescriptor(5)
    ACTION6: Any = _FallbackActionDescriptor(6)
    ACTION7: Any = _FallbackActionDescriptor(7)

    def __init__(self, act_id: int) -> None:
        aid = int(act_id)
        self.value: int = aid
        self.id: int = aid
        self.name: str = "RESET" if aid == 0 else f"ACTION{aid}"
        self.action_data: SimpleNamespace = SimpleNamespace(game_id="")
        self.data: Dict[str, Any] = {}
        self.reasoning: Dict[str, Any] = {}

    @classmethod
    def from_id(cls, act_id: Any) -> "_FallbackGameAction":
        if isinstance(act_id, cls):
            return cls(act_id.value)
        val = getattr(act_id, "value", act_id)
        return cls(int(val))

    def set_data(self, data: Optional[Dict[str, Any]] = None) -> "_FallbackGameAction":
        if data:
            self.data.update(data)
            for k, v in data.items():
                setattr(self.action_data, str(k), v)
        return self

    def is_complex(self) -> bool:
        return int(self.value) == 6

    def is_simple(self) -> bool:
        return int(self.value) != 6

    def __eq__(self, other: object) -> bool:
        if isinstance(other, _FallbackGameAction):
            return self.value == other.value
        other_val = getattr(other, "value", None)
        if other_val is not None and type(other).__name__ == "GameAction":
            return int(other_val) == self.value
        return False

    def __hash__(self) -> int:
        return hash(("_FallbackGameAction", self.value))

    def __repr__(self) -> str:
        return f"<GameAction.{self.name}: {self.value}>"


def _resolve_arcengine_types() -> Tuple[Any, Any]:
    """Resolves `(GameAction, GameState)` from `arcengine`, falling back cleanly in CPU/CI envs."""
    try:
        from arcengine import GameAction, GameState

        return GameAction, GameState
    except ImportError:
        return _FallbackGameAction, _FallbackGameState


class DarkSnailArc3Agent:
    """
    Bi-Hemispheric DarkSnail V2 + HRM/TRM + 3D Affective Amygdala + Gemma 4 31B Agent for ARC-AGI-3.

    Supports both:
      - Direct `arc_agi` environment execution via `play_game(env, max_actions=...)`, and
      - The `ARC-AGI-3-Agents` / `ARC-AGI-3-Kaggle-Starter` interface via
        `choose_action(frames, latest_frame) -> GameAction` and `is_done(frames, latest_frame) -> bool`.
    """

    def __init__(
        self,
        max_actions: int = 1000,
        initial_medoid_budget: int = 36,
        expanded_medoid_budget: int = 64,
        seed: int = 0,
        use_gemma4_shell: bool = False,
        max_gemma4_calls_per_level: int = 6,
        system2_policy: Optional[str] = None,
        enable_jepa_sidecar: bool = False,
        jepa_checkpoint: Optional[str] = None,
        enable_vljepa_gate: bool = False,
        enable_v05_stall_solver: bool = False,
        enable_vlm_goal_dsl: bool = False,
        v05_stall_step_threshold: int = 240,
        v05_stall_reset_threshold: int = 6,
        enable_v06_macro_causal: bool = False,
        v06_adaptive_stall_min_steps: int = 320,
        v06_saturation_window: int = 48,
        v06_saturation_max_unique: int = 12,
        enable_v07_falsification_click: bool = False,
        enable_v08_best_of_k_click: bool = False,
        v08_best_of_k: int = 4,
    ):
        self.max_actions = int(max_actions)
        self.initial_medoid_budget = int(initial_medoid_budget)
        self.expanded_medoid_budget = int(expanded_medoid_budget)
        self.seed = int(seed)
        self.max_gemma4_calls_per_level = int(max_gemma4_calls_per_level)
        self.enable_jepa_sidecar: bool = bool(enable_jepa_sidecar)
        self.jepa_checkpoint: Optional[str] = str(jepa_checkpoint) if jepa_checkpoint else None
        self.enable_vljepa_gate: bool = bool(enable_vljepa_gate)
        self.enable_v05_stall_solver: bool = bool(enable_v05_stall_solver)
        self.enable_vlm_goal_dsl: bool = bool(enable_vlm_goal_dsl)
        self.v05_stall_step_threshold: int = int(v05_stall_step_threshold)
        self.v05_stall_reset_threshold: int = int(v05_stall_reset_threshold)
        self.enable_v06_macro_causal: bool = bool(enable_v06_macro_causal)
        self.v06_adaptive_stall_min_steps: int = int(v06_adaptive_stall_min_steps)
        self.v06_saturation_window: int = max(2, int(v06_saturation_window))
        self.v06_saturation_max_unique: int = max(1, int(v06_saturation_max_unique))
        self.enable_v07_falsification_click: bool = bool(enable_v07_falsification_click)
        self.enable_v08_best_of_k_click: bool = bool(enable_v08_best_of_k_click)
        self.v08_best_of_k: int = max(1, int(v08_best_of_k))
        self._explicit_system2_policy: Optional[str] = (
            str(system2_policy) if system2_policy is not None else None
        )
        self.system2_policy: str = (
            str(system2_policy) if system2_policy is not None else "retrodiction_compiler"
        )
        self.rng = np.random.RandomState(self.seed)
        torch.manual_seed(1 + self.seed)

        self.controller = ZenoAmygdalaController()
        self.episodic_shell = Arc3EpisodicBeltramiShell(
            d_model=512,
            target_tokens=32,
            use_gemma4_shell=use_gemma4_shell,
        )
        self.world_model = DarkSnailArc3WorldModel(
            d_reasoner=512,
            d_shell=8,
            unroll_steps=4,
            enable_jepa_sidecar=self.enable_jepa_sidecar,
            jepa_checkpoint=self.jepa_checkpoint,
            enable_vljepa_gate=self.enable_vljepa_gate,
        )
        self.jepa_sidecar = self.world_model.jepa_sidecar
        with torch.random.fork_rng():
            torch.manual_seed(3037 + self.seed)
            self.amygdala_router = Arc3AffectiveAmygdalaRouter(hidden_dim=512, mlp_dim=256)

        self.v05_goal_distiller: Optional[Any] = None
        self.v05_prefix_tabu: Optional[Any] = None
        self.v05_action_pruner: Optional[Any] = None
        self.v05_beam_planner: Optional[Any] = None
        self.v06_subgoal_stack: Optional[Any] = None
        self.v06_option_planner: Optional[Any] = None
        self.v07_click_dreamer: Optional[Any] = None
        if (
            self.enable_v05_stall_solver
            or self.enable_vlm_goal_dsl
            or self.enable_v06_macro_causal
            or self.enable_v07_falsification_click
        ):
            from .goal_distiller_v5 import (
                ActionEquivalencePruner,
                CrossLevelRelationalGoalDistiller,
                CrossResetPrefixTabu,
                StallGuidedBeamPlanner,
            )

            if self.enable_v07_falsification_click:
                self.v05_goal_distiller = CrossLevelRelationalGoalDistiller(
                    enable_role_predicates=bool(self.enable_v06_macro_causal),
                    enable_v07_predicates=True,
                )
            else:
                self.v05_goal_distiller = CrossLevelRelationalGoalDistiller(
                    enable_role_predicates=bool(self.enable_v06_macro_causal)
                )
            self.v05_prefix_tabu = CrossResetPrefixTabu()
            self.v05_action_pruner = ActionEquivalencePruner()
            self.v05_beam_planner = StallGuidedBeamPlanner(
                self.v05_goal_distiller, self.v05_prefix_tabu
            )
        if self.enable_v06_macro_causal:
            from .macro_options_v6 import CausalSubgoalStack, OptionLevelBeamPlanner

            self.v06_subgoal_stack = CausalSubgoalStack(
                max_depth=2,
                default_ttl=32,
                cooldown_steps=64,
            )
            self.v06_option_planner = OptionLevelBeamPlanner(
                self.v05_goal_distiller,
                self.v05_prefix_tabu,
                max_macro_depth=5,
                beam_width=10,
                max_primitive_len=64,
                time_budget_ms=500.0,
            )
        if self.enable_v07_falsification_click or self.enable_v08_best_of_k_click:
            from .click_laws_v7 import ComponentClickDreamer

            try:
                self.v07_click_dreamer = ComponentClickDreamer(
                    enable_v08_playfield_laws=self.enable_v08_best_of_k_click
                )
            except TypeError:
                self.v07_click_dreamer = ComponentClickDreamer()

        self.lh_model: Optional[nn.Module] = None
        self.lh_tokenizer: Optional[Any] = None
        self.lh_processor: Optional[Any] = None
        self.gemma4_shell: Optional[Gemma4BeltramiCallosalShell] = None
        self.system2_bridge: Optional[Any] = None
        self._gemma4_down_fallback: Optional[torch.Tensor] = None

        self.reset_agent_state()

    @property
    def gemma4_deliberations(self) -> int:
        return int(self.gemma4_calls_made)

    def get_jepa_diagnostics(self) -> Dict[str, Any]:
        if getattr(self.world_model, "jepa_sidecar", None) is None:
            return {}
        diag = dict(self.world_model.jepa_sidecar.get_diagnostics())
        diag["trap_fork_penalties_active"] = len(self.world_model.jepa_trap_fork_penalties)
        return diag

    def get_v06_diagnostics(self) -> Dict[str, Any]:
        if not self.enable_v06_macro_causal:
            return {}
        sg = self.v06_subgoal_stack
        pushed = int(getattr(self, "_v06_prev_subgoals_pushed", 0)) + (
            int(sg.subgoals_pushed) if sg is not None else 0
        )
        achieved = int(getattr(self, "_v06_prev_subgoals_achieved", 0)) + (
            int(sg.subgoals_achieved) if sg is not None else 0
        )
        expired = int(getattr(self, "_v06_prev_subgoals_expired", 0)) + (
            int(sg.subgoals_expired) if sg is not None else 0
        )
        mp = int(getattr(self, "v06_macro_plans_triggered", 0))
        plen_sum = int(getattr(self, "_v06_macro_primitive_len_sum", 0))
        return {
            "enable_v06_macro_causal": True,
            "macro_plans_triggered": mp,
            "mean_macro_primitive_len": round(float(plen_sum) / float(mp), 3) if mp > 0 else 0.0,
            "causal_subgoals_pushed": pushed,
            "causal_subgoals_achieved": achieved,
            "causal_subgoals_expired": expired,
            "carried_goals_revalidated": int(getattr(self, "v06_carried_goals_revalidated", 0)),
            "jepa_rollout_fallbacks_used": int(getattr(self, "v06_jepa_rollout_fallbacks_used", 0)),
            "adaptive_saturation_triggers": int(getattr(self, "v06_adaptive_saturation_triggers", 0)),
        }

    def get_v07_diagnostics(self) -> Dict[str, Any]:
        if not self.enable_v07_falsification_click:
            return {}
        cd = self.v07_click_dreamer
        clk_diag = cd.get_diagnostics() if (cd is not None and hasattr(cd, "get_diagnostics")) else {}
        return {
            "enable_v07_falsification_click": True,
            "mirage_strikes_recorded": int(getattr(self, "v07_mirage_strikes_recorded", 0)),
            "mirage_triggered_subgoals": int(getattr(self, "v07_mirage_triggered_subgoals", 0)),
            "click_laws_induced": int(clk_diag.get("click_laws_induced", 0)),
            "click_law_kinds": list(clk_diag.get("click_law_kinds", [])),
            "click_law_predictions_used": int(getattr(self, "v07_click_law_predictions_used", 0)),
            "observed_click_transitions": int(clk_diag.get("observed_click_transitions", 0)),
            "flat_h_stall_triggers": int(getattr(self, "v07_flat_h_stall_triggers", 0)),
            "flat_h_reset_safety_disarms": int(getattr(self, "v07_flat_h_reset_safety_disarms", 0)),
            "pure_click_vlm_wakes": int(getattr(self, "v07_pure_click_vlm_wakes", 0)),
            "mirage_vlm_requeries": int(getattr(self, "v07_mirage_vlm_requeries", 0)),
        }

    def get_v08_diagnostics(self) -> Dict[str, Any]:
        if not self.enable_v08_best_of_k_click:
            return {}
        bridge = self.system2_bridge
        cd = self.v07_click_dreamer
        clk_diag = cd.get_diagnostics() if (cd is not None and hasattr(cd, "get_diagnostics")) else {}
        if bridge is not None and hasattr(bridge, "cumulative_verified_goal_rules_count"):
            cum_verified_goals = int(getattr(bridge, "cumulative_verified_goal_rules_count", 0))
        else:
            cum_verified_goals = int(getattr(self, "v05_verified_goal_rules_count", 0))
        return {
            "enable_v08_best_of_k_click": True,
            "v08_best_of_k": int(self.v08_best_of_k),
            "zero_stall_vlm_calls": int(getattr(self, "v08_zero_stall_vlm_calls", 0)),
            "zero_stall_vlm_calls_suppressed": int(
                getattr(self, "v08_zero_stall_vlm_calls_suppressed", 0)
            ),
            "best_of_k_backup_calls": (
                int(getattr(bridge, "best_of_k_backup_calls", 0)) if bridge is not None else 0
            ),
            "best_of_k_backup_hits": (
                int(getattr(bridge, "best_of_k_backup_hits", 0)) if bridge is not None else 0
            ),
            "best_of_k_candidates_evaluated": (
                int(getattr(bridge, "best_of_k_candidates_evaluated", 0))
                if bridge is not None
                else 0
            ),
            "best_of_k_candidates_rejected_total": (
                int(getattr(bridge, "best_of_k_candidates_rejected_total", 0))
                if bridge is not None
                else 0
            ),
            "best_of_k_unique_backup_candidates": (
                int(getattr(bridge, "best_of_k_unique_backup_candidates", 0))
                if bridge is not None
                else 0
            ),
            "best_of_k_backup_fallbacks": (
                int(getattr(bridge, "best_of_k_backup_fallbacks", 0))
                if bridge is not None
                else 0
            ),
            "best_of_k_generation_errors": (
                int(getattr(bridge, "best_of_k_generation_errors", 0))
                if bridge is not None
                else 0
            ),
            "clock_mask_resyncs": (
                int(clk_diag.get("clock_mask_resyncs", getattr(cd, "clock_mask_resyncs", 0)))
                if cd is not None
                else 0
            ),
            "playfield_scoped_laws_induced": (
                int(
                    clk_diag.get(
                        "playfield_scoped_laws_induced",
                        getattr(cd, "playfield_scoped_laws_induced", 0),
                    )
                )
                if cd is not None
                else 0
            ),
            "verified_goal_rules_cumulative_count": cum_verified_goals,
        }

    def get_v05_diagnostics(self) -> Dict[str, Any]:
        if not (
            self.enable_v05_stall_solver
            or self.enable_vlm_goal_dsl
            or self.enable_v06_macro_causal
            or self.enable_v07_falsification_click
        ):
            return {}
        gd = self.v05_goal_distiller
        tb = self.v05_prefix_tabu
        diag: Dict[str, Any] = {
            "enable_v05_stall_solver": bool(self.enable_v05_stall_solver),
            "enable_vlm_goal_dsl": bool(self.enable_vlm_goal_dsl),
            "stall_activations": int(getattr(self, "v05_activations_count", 0)),
            "stall_active_end": bool(getattr(self, "v05_stall_active", False)),
            "level_resets_end": int(getattr(self, "v05_level_resets", 0)),
            "prior_wins_recorded": int(gd.num_wins) if gd is not None else 0,
            "induced_predicates_count": int(gd.num_predicates) if gd is not None else 0,
            "induced_predicates": [p.kind for p in gd.predicates[:8]] if gd is not None else [],
            "prior_winning_action_types": (
                sorted(gd.prior_winning_action_types) if gd is not None else []
            ),
            "closed_edges_count": len(tb.closed_edges) if tb is not None else 0,
            "dead_states_count": len(tb.dead_states) if tb is not None else 0,
            "beam_plans_triggered": int(getattr(self, "v05_beam_plans_triggered", 0)),
            "tabu_penalties_applied": int(getattr(self, "v05_tabu_penalties_applied", 0)),
            "click_flood_gates_triggered": int(getattr(self, "v05_click_flood_gates", 0)),
            "verified_goal_rules_count": int(getattr(self, "v05_verified_goal_rules_count", 0)),
            "vlm_goal_heuristic_active": bool(getattr(self, "v05_vlm_goal_heuristic", None) is not None),
        }
        if self.enable_v06_macro_causal:
            diag["v06_diagnostics"] = self.get_v06_diagnostics()
        if self.enable_v07_falsification_click:
            diag["v07_diagnostics"] = self.get_v07_diagnostics()
        if self.enable_v08_best_of_k_click:
            diag["v08_diagnostics"] = self.get_v08_diagnostics()
        return diag

    def _get_current_latch_sig(self) -> str:
        wm_latch = getattr(self.world_model, "last_latch_signature", None)
        if wm_latch is not None:
            return str(wm_latch)
        rd = getattr(self.world_model, "relational_dreamer", None)
        if rd is not None:
            rd_latch = getattr(rd, "last_latch_signature", None)
            if rd_latch is not None:
                return str(rd_latch)
        return "latch_default"

    def _extract_v07_vlm_rule_signatures(self) -> List[str]:
        """Returns compact readable `@goal_*` rule strings for the `FALSIFIED:` VLM prompt line."""
        sigs: List[str] = []
        vlm_h = self.v05_vlm_goal_heuristic
        if vlm_h is not None:
            rules_obj = getattr(vlm_h, "rules", None)
            if rules_obj:
                for r in rules_obj:
                    r_txt = str(getattr(r, "raw", "") or getattr(r, "kind", "")).strip()
                    if r_txt and r_txt not in sigs:
                        sigs.append(r_txt)
            if not sigs:
                for attr in ("rules_raw", "rule_signatures"):
                    raw_s = getattr(vlm_h, attr, None)
                    if raw_s:
                        for item in raw_s:
                            s_txt = str(item).strip()
                            if s_txt and s_txt not in sigs:
                                sigs.append(s_txt)
        if not sigs and self.system2_bridge is not None:
            v_rules = (
                self.system2_bridge.get_verified_goal_rules()
                if hasattr(self.system2_bridge, "get_verified_goal_rules")
                else getattr(self.system2_bridge, "verified_goal_rules", [])
            )
            for r in v_rules or []:
                r_txt = str(getattr(r, "raw", "") or getattr(r, "kind", "")).strip()
                if r_txt and r_txt not in sigs:
                    sigs.append(r_txt)
        if not sigs and vlm_h is not None:
            sigs.append("@goal_vlm_active")
        return sigs

    def _record_v07_falsified_colors_from_preds(
        self,
        pred_indices: Sequence[int],
        ego_colors: Optional[Iterable[int]] = None,
    ) -> None:
        gd = self.v05_goal_distiller
        if gd is None:
            return
        ego_set = {int(c) for c in ego_colors} if ego_colors is not None else set()
        preds = getattr(gd, "predicates", []) or []
        for idx in pred_indices:
            if 0 <= int(idx) < len(preds):
                params = getattr(preds[int(idx)], "params", None)
                if isinstance(params, dict):
                    for key in ("color", "color_a", "color_b", "inner_color", "outer_color"):
                        val = params.get(key)
                        if isinstance(val, (int, np.integer)) and 0 <= int(val) <= 15:
                            ci = int(val)
                            if ci not in ego_set:
                                self._v07_falsified_target_colors.add(ci)

    def _preserve_v07_vlm_falsifications(
        self,
        prev_h: Optional[Any],
        new_h: Optional[Any],
    ) -> None:
        """Preserves latch-scoped VLM mirage falsifications across heuristic replacement/recompilation."""
        if not self.enable_v07_falsification_click or new_h is None:
            return
        mark_fn = getattr(new_h, "mark_vlm_goal_falsified", None)
        if not callable(mark_fn):
            return
        prev_latches: Set[str] = set()
        if prev_h is not None:
            raw_pl = getattr(prev_h, "_falsified_latches", None)
            if raw_pl:
                prev_latches.update(str(lid) for lid in raw_pl)
        recorded_pairs: Set[Tuple[str, str]] = set(
            getattr(self, "_v07_falsified_vlm_rule_latches", set())
        )
        if self.system2_bridge is not None and hasattr(
            self.system2_bridge, "get_falsified_rule_latches"
        ):
            try:
                for rs, lid in self.system2_bridge.get_falsified_rule_latches():
                    recorded_pairs.add((str(rs), str(lid)))
            except (TypeError, ValueError, RuntimeError):
                pass
        for _, lid in recorded_pairs:
            prev_latches.add(str(lid))
        if not prev_latches:
            return

        new_sigs = [str(s).strip() for s in (getattr(new_h, "rule_signatures", ()) or ()) if str(s).strip()]
        if not new_sigs:
            for r_obj in getattr(new_h, "rules", ()) or ():
                sig_fn = getattr(r_obj, "signature", None)
                s_val = str(sig_fn() if callable(sig_fn) else getattr(r_obj, "raw", "")).strip()
                if s_val:
                    new_sigs.append(s_val)

        if not new_sigs:
            # Custom/stub callable without rule metadata: carry over all previously falsified latches
            for lid in prev_latches:
                mark_fn(lid)
            return

        prev_sigs: Set[str] = set()
        if prev_h is not None:
            prev_sigs.update(
                str(s).strip()
                for s in (getattr(prev_h, "rule_signatures", ()) or ())
                if str(s).strip()
            )
            if not prev_sigs:
                for r_obj in getattr(prev_h, "rules", ()) or ():
                    sig_fn = getattr(r_obj, "signature", None)
                    s_val = str(sig_fn() if callable(sig_fn) else getattr(r_obj, "raw", "")).strip()
                    if s_val:
                        prev_sigs.add(s_val)
        prev_h_latches: Set[str] = (
            {str(x) for x in (getattr(prev_h, "_falsified_latches", ()) or ())}
            if prev_h is not None
            else set()
        )
        for lid in prev_latches:
            all_recorded_fal = all((s, lid) in recorded_pairs for s in new_sigs)
            all_prev_fal = (
                bool(prev_sigs)
                and lid in prev_h_latches
                and set(new_sigs).issubset(prev_sigs)
            )
            if all_recorded_fal or all_prev_fal:
                mark_fn(lid)

    def _eval_v05_fused_h(
        self,
        frame_nope: np.ndarray,
        *,
        state_hash: Optional[str] = None,
        observe: bool = True,
        allow_vlm: bool = True,
    ) -> Optional[float]:
        if self.v05_beam_planner is None:
            return None
        vlm_h = self.v05_vlm_goal_heuristic if allow_vlm else None
        if not self.enable_v07_falsification_click:
            return self.v05_beam_planner.evaluate_fused_heuristic(
                frame_nope,
                state_hash=state_hash,
                vlm_goal_heuristic=vlm_h,
                vlm_init_scale=self._v05_vlm_init_scale,
                observe=observe,
            )
        cur_latch = self._get_current_latch_sig()
        try:
            return self.v05_beam_planner.evaluate_fused_heuristic(
                frame_nope,
                state_hash=state_hash,
                vlm_goal_heuristic=vlm_h,
                vlm_init_scale=self._v05_vlm_init_scale,
                latch_id=cur_latch,
                observe=observe,
            )
        except TypeError:
            return self.v05_beam_planner.evaluate_fused_heuristic(
                frame_nope,
                state_hash=state_hash,
                vlm_goal_heuristic=vlm_h,
                vlm_init_scale=self._v05_vlm_init_scale,
                observe=observe,
            )

    def _record_v06_saturation_step(self, nope_hash: str) -> None:
        if not self.enable_v06_macro_causal:
            return
        trop_cnt = (
            int(self.world_model.tropical_sheaf.num_rules_induced)
            if hasattr(self.world_model, "tropical_sheaf")
            else 0
        )
        self._v06_saturation_window.append((str(nope_hash), trop_cnt))

    def _update_v05_stall_state(self, avail: Sequence[int]) -> bool:
        if not (
            self.enable_v05_stall_solver
            or self.enable_v06_macro_causal
            or self.enable_v07_falsification_click
        ):
            return False
        # v0.7 Pillar 2 Reset-Safety Valve: if Flat-H stall triggered on a hazard-prone level
        # and resets jump by >= 2 without improving best_h for >= 40 steps, disarm VLM frontier boost.
        if (
            self.enable_v07_falsification_click
            and self._v07_stall_via_flat_h
            and not self._v07_flat_h_vlm_disarmed
            and (self.v05_level_resets - self._v07_flat_h_resets_at_trigger) >= 2
            and self._v05_steps_since_best_h >= 40
        ):
            self._v07_flat_h_vlm_disarmed = True
            self.v07_flat_h_reset_safety_disarms += 1
        if self.v05_stall_active:
            return True
        # Golden Rule: Level 0 has 0 prior wins and 25/25 baseline solves;
        # activate strictly on Level 2+ (`current_level >= 1`) after genuine stall:
        #   - Pure-click boards (`avail` has 6 and no 1..5): resets >= 4 OR steps >= 190
        #     (baseline never exceeds 175 steps on any solved Level 2+ pure-click level).
        #   - Discrete / mixed boards: resets >= v05_stall_reset_threshold (default 6), OR
        #     >= 3 consecutive zero-novelty reset episodes, OR (>= 460 steps AND >= 160 without progress).
        if self.current_level < 1:
            return False
        tb = self.v05_prefix_tabu
        zero_nov_streak = int(getattr(tb, "zero_novelty_reset_streak", 0)) if tb is not None else 0
        is_pure_click = (6 in avail) and not any(int(a) in (1, 2, 3, 4, 5) for a in avail)
        trigger_flat_h = False
        if self.enable_v07_falsification_click and len(self._v07_novelty_window) >= 64:
            new_uniq_64 = int(sum(self._v07_novelty_window))
            trigger_flat_h = bool(
                (
                    self.level_step_count >= 280
                    and self._v05_steps_since_best_h >= 120
                    and new_uniq_64 <= 12
                )
                or (
                    self.level_step_count >= 420
                    and self._v05_steps_since_best_h >= 180
                    and new_uniq_64 <= 24
                )
            )
        if not self.enable_v06_macro_causal:
            if is_pure_click:
                trigger_v05_pc = bool(self.v05_level_resets >= 4 or self.level_step_count >= 190)
                if trigger_v05_pc or trigger_flat_h:
                    self.v05_stall_active = True
                    self.v05_activations_count += 1
                    if not trigger_v05_pc and trigger_flat_h:
                        self._v07_stall_via_flat_h = True
                        self._v07_flat_h_resets_at_trigger = int(self.v05_level_resets)
                        self.v07_flat_h_stall_triggers += 1
                return bool(self.v05_stall_active)
            trigger_resets = self.v05_level_resets >= self.v05_stall_reset_threshold
            trigger_zero_nov = zero_nov_streak >= 3
            trigger_steps = (
                self.level_step_count >= max(460, self.v05_stall_step_threshold)
                and self.steps_since_progress >= 160
            )
            trigger_v05_d = bool(trigger_resets or trigger_zero_nov or trigger_steps)
            if trigger_v05_d or trigger_flat_h:
                self.v05_stall_active = True
                self.v05_activations_count += 1
                if not trigger_v05_d and trigger_flat_h:
                    self._v07_stall_via_flat_h = True
                    self._v07_flat_h_resets_at_trigger = int(self.v05_level_resets)
                    self.v07_flat_h_stall_triggers += 1
            return bool(self.v05_stall_active)

        # v0.6.1 Hard-Stall Isolation (Level 2+ only):
        # Reset-based hard stall reverts strictly to v0.5 thresholds (`v05_stall_reset_threshold=6` /
        # `zero_nov_streak >= 3`). Adaptive saturation activates ONLY on zero-reset stagnation plateaus
        # (`resets == 0`, `step >= 320`, `steps_since_progress >= 160`, `unique_hashes <= 12`, `delta_trop == 0`).
        # Soft non-stall VLM guidance is handled separately in `_score_frontier_subset` (zero tabu/click-flood).
        if is_pure_click:
            trigger_v05 = bool(self.v05_level_resets >= 4 or self.level_step_count >= 190)
        else:
            trigger_v05 = bool(
                self.v05_level_resets >= self.v05_stall_reset_threshold
                or zero_nov_streak >= 3
                or (
                    self.level_step_count >= max(460, self.v05_stall_step_threshold)
                    and self.steps_since_progress >= 160
                )
            )
        trigger_sat = False
        win = self._v06_saturation_window
        if (
            self.v05_level_resets == 0
            and self.level_step_count >= max(320, self.v06_adaptive_stall_min_steps)
            and self.steps_since_progress >= 160
            and len(win) >= self.v06_saturation_window
        ):
            unique_hashes = len({item[0] for item in win})
            delta_trop = int(win[-1][1]) - int(win[0][1])
            if unique_hashes <= self.v06_saturation_max_unique and delta_trop == 0:
                trigger_sat = True
        if trigger_v05 or trigger_sat or trigger_flat_h:
            self.v05_stall_active = True
            self.v05_activations_count += 1
            if not trigger_v05 and trigger_sat:
                self.v06_adaptive_saturation_triggers += 1
            elif not trigger_v05 and not trigger_sat and trigger_flat_h:
                self._v07_stall_via_flat_h = True
                self._v07_flat_h_resets_at_trigger = int(self.v05_level_resets)
                self.v07_flat_h_stall_triggers += 1
        return bool(self.v05_stall_active)

    def _reset_v06_episode_state(self) -> None:
        """Clears per-episode v0.6 subgoal stack, queued macro tails, & empty-beam streak on reset (preserving cooldowns/stats & level saturation window)."""
        if not self.enable_v06_macro_causal:
            return
        self._v06_empty_beam_streak = 0
        self.planned_action_sequence.clear()
        self.planned_bfs_queue.clear()
        self._planned_bfs_mode = "bfs_frontier_navigation"
        if self.v06_subgoal_stack is not None and self.v06_subgoal_stack.stack:
            self.v06_subgoal_stack.stack.clear()

    def _get_v06_wall_colors(
        self,
        frame_nope: np.ndarray,
        ego_colors: Optional[Iterable[int]] = None,
    ) -> Set[int]:
        """Collects known blocking/wall colors from world_model / ContactGraphSheaf, excluding unlocked/ego/bg colors."""
        walls: Set[int] = set()
        unlocked: Set[int] = set()
        wm = self.world_model
        dreamer = getattr(wm, "relational_dreamer", None)
        if dreamer is not None:
            walls.update(int(c) for c in getattr(dreamer, "wall_colors", ()))
            unlocked.update(int(c) for c in getattr(dreamer, "collectible_colors", ()))
            sheaf = getattr(dreamer, "contact_sheaf", None)
            if sheaf is not None and hasattr(sheaf, "nodes"):
                for node in sheaf.nodes.values():
                    if getattr(node, "is_wall", False):
                        walls.add(int(node.color))
        for attr in ("wall_colors", "blocking_colors"):
            raw_w = getattr(wm, attr, None)
            if raw_w:
                walls.update(int(c) for c in raw_w)
        wm_sheaf = getattr(wm, "contact_sheaf", None)
        if wm_sheaf is not None and hasattr(wm_sheaf, "nodes"):
            for node in wm_sheaf.nodes.values():
                if getattr(node, "is_wall", False):
                    walls.add(int(node.color))
        tropical = getattr(wm, "tropical_sheaf", None) or getattr(wm, "tropical_latch_sheaf", None)
        if tropical is not None and hasattr(tropical, "get_unlocked_colors"):
            try:
                unlocked.update(int(c) for c in tropical.get_unlocked_colors())
            except (ValueError, TypeError, RuntimeError):
                pass
        walls.difference_update(unlocked)
        if ego_colors is not None:
            walls.difference_update(int(c) for c in ego_colors)
        if frame_nope is not None and frame_nope.size > 0:
            vals_w, cnts_w = np.unique(frame_nope, return_counts=True)
            if vals_w.size > 0:
                walls.discard(int(vals_w[int(np.argmax(cnts_w))]))
        return walls

    @staticmethod
    def _compute_transition_color_invariants(
        recent_obs: Sequence[Any],
    ) -> Tuple[List[int], List[int]]:
        """Computes `(conserved_colors, changed_colors)` across recent observed transitions (non-bg)."""
        valid_pairs: List[Tuple[np.ndarray, np.ndarray]] = []
        for tr in recent_obs:
            fp = getattr(tr, "prev_frame", None)
            fn = getattr(tr, "next_frame", None)
            if fp is not None and fn is not None and fp.shape == fn.shape:
                valid_pairs.append((fp, fn))
        if not valid_pairs:
            return [], []
        first_f = valid_pairs[0][0]
        vals0, cnts0 = np.unique(first_f, return_counts=True)
        bg_c = int(vals0[int(np.argmax(cnts0))]) if vals0.size > 0 else 0
        present: Set[int] = set()
        changed: Set[int] = set()
        for fp, fn in valid_pairs:
            up, cp = np.unique(fp, return_counts=True)
            un, cn = np.unique(fn, return_counts=True)
            mp = {int(k): int(v) for k, v in zip(up, cp) if int(k) != bg_c}
            mn = {int(k): int(v) for k, v in zip(un, cn) if int(k) != bg_c}
            all_k = set(mp.keys()) | set(mn.keys())
            present.update(all_k)
            for c_k in all_k:
                if mp.get(c_k, 0) != mn.get(c_k, 0):
                    changed.add(c_k)
        conserved = sorted(present - changed)
        return conserved, sorted(changed)

    def _build_recent_observed_transitions(self, max_items: int = 64) -> List[Any]:
        from .arc3_system2 import ObservedTransition

        recent_obs: List[Any] = []
        hist_slice = self.world_model.step_history[-max_items:] if max_items > 0 else []
        for step_item in hist_slice:
            f_p, f_n, ak_h, _, _, go_h = step_item[:6]
            np_p = self.world_model.splitter.project_nope(f_p)
            np_n = self.world_model.splitter.project_nope(f_n)
            delta_px = int(np.sum(np_p != np_n))
            recent_obs.append(
                ObservedTransition(
                    prev_hash=self.world_model.splitter.hash_nope(f_p),
                    action_key=ak_h,
                    next_hash=self.world_model.splitter.hash_nope(f_n),
                    prev_frame=np_p,
                    next_frame=np_n,
                    delta_pixels=delta_px,
                    outcome_tag=("game_over" if go_h else ("changed" if delta_px > 0 else "noop")),
                    reset_occurred=bool(go_h),
                )
            )
        return recent_obs

    def _collect_v06_target_colors(
        self,
        frame_nope: np.ndarray,
        ego_colors: Optional[Iterable[int]] = None,
    ) -> Set[int]:
        targets: Set[int] = set()
        moved_c = self._v06_moved_colors or None
        if self.v05_goal_distiller is not None and hasattr(self.v05_goal_distiller, "get_target_colors"):
            try:
                targets.update(
                    int(c)
                    for c in self.v05_goal_distiller.get_target_colors(
                        frame_nope, ego_colors=ego_colors, moved_colors=moved_c
                    )
                )
            except (ValueError, TypeError, RuntimeError):
                pass
        if self.system2_bridge is not None:
            v_rules = (
                self.system2_bridge.get_verified_goal_rules()
                if hasattr(self.system2_bridge, "get_verified_goal_rules")
                else getattr(self.system2_bridge, "verified_goal_rules", [])
            )
            for rule in v_rules or []:
                params = getattr(rule, "params", None)
                if isinstance(params, dict):
                    for key in ("color", "color_a", "color_b", "first_color", "then_color"):
                        val = params.get(key)
                        if isinstance(val, (int, np.integer)) and 0 <= int(val) <= 15:
                            targets.add(int(val))
        ego_set = {int(c) for c in ego_colors} if ego_colors is not None else set()
        targets.difference_update(ego_set)
        if not targets and frame_nope is not None:
            vals, cnts = np.unique(frame_nope, return_counts=True)
            if vals.size >= 2:
                bg_c = int(vals[int(np.argmax(cnts))])
                non_bg = sorted(
                    (int(cnt), int(v))
                    for v, cnt in zip(vals, cnts)
                    if int(v) != bg_c and int(v) not in ego_set
                )
                for _, v in non_bg[:2]:
                    targets.add(v)
        return targets

    def _maybe_revalidate_v06_carried_goals(self, cur_hash: str, frame_2d: np.ndarray) -> bool:
        """
        Revalidates carried System-2 goal rules on Level 2+ once >= 6 non-reset transitions
        have been observed (0 VLM calls!), immediately compiling `v05_vlm_goal_heuristic`.
        """
        if (
            not self.enable_v06_macro_causal
            or self.current_level < 1
            or self.v05_vlm_goal_heuristic is not None
            or self.system2_bridge is None
            or not hasattr(self.system2_bridge, "revalidate_carried_goals")
        ):
            return False
        carried = getattr(self.system2_bridge, "carried_goal_rules", None)
        if not carried:
            return False
        n_tr = int(self._v06_non_reset_transitions_on_level)
        if n_tr < 6 or self._v06_revalidation_attempts >= 4:
            return False
        if self._v06_last_revalidation_trans > 0 and (n_tr - self._v06_last_revalidation_trans) < 12:
            return False

        self._v06_last_revalidation_trans = n_tr
        self._v06_revalidation_attempts += 1
        init_h = self.world_model.initial_state_hash
        frame_init_nope = (
            self.world_model.get_nope_frame(init_h)
            if (init_h is not None and init_h in self.world_model.state_frames)
            else self.world_model.splitter.project_nope(frame_2d)
        )
        if frame_init_nope is None:
            return False
        ego_c = (
            self.world_model.relational_dreamer.ego_colors
            if hasattr(self.world_model, "relational_dreamer")
            else None
        )
        moved_c = self._v06_moved_colors or None
        recent_obs = self._build_recent_observed_transitions(max_items=64)
        prior_wins = (
            self.v05_goal_distiller.get_prior_win_transitions()
            if self.v05_goal_distiller is not None
            else None
        )
        reval_rules = self.system2_bridge.revalidate_carried_goals(
            frame_init_nope,
            recent_obs,
            prior_win_transitions=prior_wins,
            ego_colors=ego_c,
            moved_colors=moved_c,
        )
        if not reval_rules:
            return False
        from .arc3_system2 import compile_executable_goal_heuristic

        fal_latches_rv = (
            self.system2_bridge.get_falsified_rule_latches()
            if (
                self.enable_v07_falsification_click
                and self.system2_bridge is not None
                and hasattr(self.system2_bridge, "get_falsified_rule_latches")
            )
            else None
        )
        try:
            exec_h = compile_executable_goal_heuristic(
                reval_rules,
                reference_frame=frame_init_nope,
                ego_colors=ego_c,
                moved_colors=moved_c,
                falsified_rule_latches=fal_latches_rv,
            )
        except TypeError:
            exec_h = compile_executable_goal_heuristic(
                reval_rules,
                reference_frame=frame_init_nope,
                ego_colors=ego_c,
                moved_colors=moved_c,
            )
        if exec_h is None:
            return False
        self._preserve_v07_vlm_falsifications(self.v05_vlm_goal_heuristic, exec_h)
        self.v05_vlm_goal_heuristic = exec_h
        self.v05_verified_goal_rules_count = max(
            self.v05_verified_goal_rules_count, len(reval_rules)
        )
        self.v06_carried_goals_revalidated += len(reval_rules)
        try:
            v0_s = float(exec_h(frame_init_nope))
            if math.isfinite(v0_s) and v0_s > 1e-6:
                self._v05_vlm_init_scale = v0_s
        except (ValueError, TypeError, RuntimeError):
            pass
        return True

    def _record_v05_reset(self, reason: str, avail: Sequence[int]) -> None:
        if not (
            self.enable_v05_stall_solver
            or self.enable_vlm_goal_dsl
            or self.enable_v06_macro_causal
            or self.enable_v07_falsification_click
        ):
            return
        self.v05_level_resets += 1
        if self.v05_prefix_tabu is None:
            return
        init_h = self.world_model.initial_state_hash
        untried_map: Dict[str, int] = {}
        simple_non_undo = [int(a) for a in avail if int(a) not in (0, 6, 7)]
        for sh in self.world_model.out_edges.keys():
            tried = self.world_model.tried_actions_by_state.get(sh, set())
            dead = self.world_model.self_loops.get(sh, set()) | self.world_model.game_over_actions.get(
                sh, set()
            )
            rem_s = sum(1 for a in simple_non_undo if a not in tried and a not in dead)
            untried_map[sh] = rem_s
        self.v05_prefix_tabu.record_reset(
            reason=reason,
            init_hash=init_h,
            out_edges=self.world_model.out_edges,
            untried_counts_by_state=untried_map,
            clock_depletion=float(self._last_clock_depletion),
        )

    def _apply_jepa_reset_attribution(
        self, reason: str = "tarjan_reset", apply_penalties: bool = True
    ) -> None:
        jepa = getattr(self.world_model, "jepa_sidecar", None)
        if jepa is None:
            return
        init_h = self.world_model.initial_state_hash
        penalties = jepa.observe_reset_trajectory(
            reason=reason,
            init_hash=init_h,
            out_edges=self.world_model.out_edges,
        )
        if not apply_penalties:
            return
        for sh_p, ak_p, pen_val in penalties:
            if init_h is not None and sh_p == init_h:
                continue
            prev_p = self.world_model.jepa_trap_fork_penalties.get((sh_p, ak_p), 0.0)
            self.world_model.jepa_trap_fork_penalties[(sh_p, ak_p)] = min(
                0.35, prev_p + float(pen_val)
            )

    def attach_gemma4_system2(
        self,
        lh_model: nn.Module,
        tokenizer: Any = None,
        hook_layer: int = 29,
        processor: Any = None,
        system2_mode: str = "multimodal",
        system2_policy: Optional[str] = None,
    ) -> Gemma4BeltramiCallosalShell:
        """
        Attaches a live `google/gemma-4-31B-it` model for Left-Hemisphere Callosal Shell
        and grounded multimodal `Arc3System2Bridge` deliberation at Global Layer 29.
        """
        from .gemma4 import attach_gemma4_beltrami_hook

        if system2_policy is not None:
            self._explicit_system2_policy = str(system2_policy)
            self.system2_policy = str(system2_policy)
        self.lh_model = lh_model
        self.lh_tokenizer = tokenizer
        self.lh_processor = processor
        try:
            self.gemma4_shell = attach_gemma4_beltrami_hook(
                lh_model, layer_idx=hook_layer, bridge_to_callosal_4096=True
            )
        except (AttributeError, ValueError, TypeError, RuntimeError):
            self.gemma4_shell = Gemma4BeltramiCallosalShell(
                d_model=5376,
                callosal_cond_dim=4096,
                target_tokens=32,
                hook_layer=hook_layer,
                bridge_to_callosal_cond=True,
            )
        try:
            from .arc3_system2 import Arc3System2Bridge

            bridge_policy = (
                self._explicit_system2_policy
                if self._explicit_system2_policy is not None
                else "prior_injection"
            )
            eff_best_of_k = int(self.v08_best_of_k) if self.enable_v08_best_of_k_click else 1
            try:
                self.system2_bridge = Arc3System2Bridge(
                    lh_model=lh_model,
                    tokenizer=tokenizer,
                    processor=processor,
                    hook_layer=hook_layer,
                    d_callosal=self.episodic_shell.d_model,
                    system2_mode=system2_mode,
                    system2_policy=bridge_policy,
                    seed=1729 + self.seed,
                    goal_dsl_best_of_k=eff_best_of_k,
                )
            except TypeError:
                self.system2_bridge = Arc3System2Bridge(
                    lh_model=lh_model,
                    tokenizer=tokenizer,
                    processor=processor,
                    hook_layer=hook_layer,
                    d_callosal=self.episodic_shell.d_model,
                    system2_mode=system2_mode,
                    system2_policy=bridge_policy,
                    seed=1729 + self.seed,
                )
                setattr(self.system2_bridge, "goal_dsl_best_of_k", eff_best_of_k)
        except Exception as exc:
            self.system2_bridge = None
            self._last_s2_error = f"Arc3System2Bridge init failed: {type(exc).__name__}: {exc}"
            import warnings

            warnings.warn(
                f"[DarkSnailArc3Agent] {self._last_s2_error}",
                RuntimeWarning,
                stacklevel=2,
            )
        if not hasattr(self.episodic_shell, "gemma4_down"):
            self._gemma4_down_fallback = Arc3EpisodicBeltramiShell._build_orthogonal_encoder(
                4096, self.episodic_shell.d_model
            )
        return self.gemma4_shell

    def _project_callosal_4096_to_512(self, bridged_4096: torch.Tensor) -> torch.Tensor:
        if hasattr(self.episodic_shell, "gemma4_down"):
            proj_mat = self.episodic_shell.gemma4_down
        else:
            if self._gemma4_down_fallback is None:
                self._gemma4_down_fallback = Arc3EpisodicBeltramiShell._build_orthogonal_encoder(
                    4096, self.episodic_shell.d_model
                )
            proj_mat = self._gemma4_down_fallback
        return F.linear(bridged_4096.to(proj_mat.device, dtype=proj_mat.dtype), proj_mat)

    def deliberate_with_gemma4_system2(
        self,
        z_H_super: Optional[torch.Tensor] = None,
        cur_hash: str = "",
        frame_2d: Optional[np.ndarray] = None,
        avail: Optional[Sequence[int]] = None,
        candidate_actions: Optional[Sequence[Tuple[float, ActionKey, Optional[Dict[str, Any]]]]] = None,
        amygdala_state: Optional[Dict[str, Any]] = None,
        avail_set: Optional[Iterable[int]] = None,
        candidates: Optional[Sequence[Dict[str, Any]]] = None,
        amygdala_diag: Optional[Dict[str, Any]] = None,
        system2_policy: Optional[str] = None,
    ) -> Any:
        """
        Zero-Bottleneck Cortico-Subcortical Left-Hemisphere Gemma 4 31B Callosal Deliberator
        & Subgoal Precision Weight Compiler (Pillar 4):
          - Builds a structured Callosal World-Model Brief summarizing current level,
            topological symmetry potential `Phi_topo(F_t)`, target alignment energy `E_target(F_t)`,
            3D affective state `(V, U, Omega)`, discovered causal operators (`remote_actuators`
            vs. local toggles), 5 canonical Subgoal Archetypes `[G0..G4]`, and up to `K <= 10`
            numbered candidate actions `[0]..[K-1]`.
          - Runs a single forward pass `out = self.lh_model(**enc, output_hidden_states=True)`:
            * Pathway A (Native `R^5376` All-but-the-Top Centered Gram Resonance & Callosal Shell):
              Extracts `h_layer = out.hidden_states[hook_layer + 1]` in `R^{1 x T x 5376}`,
              applies All-but-the-Top common-mode centering (subtracting token mean `mu_29` and
              top-1 principal component `v_1`, normalizing onto `S^5375`), computes native
              span-to-span Gram resonance `R_29(a_k) -> p_29^gram(k)` over candidate actions AND
              5 Subgoal Archetype spans `[G0..G4] -> w_subgoal in Delta^4` (compiled into
              `world_model.goal_distiller`), and condenses `h_layer` via `Gemma4BeltramiCallosalShell`
              to modulate `z_H_super`.
            * Pathway B (Symbolic Candidate Action Logit Prior): Extracts next-token logits
              `out.logits[0, -1, :]` over digit tokens `"0".."9"` to form `p_LH(k)`.
            * Callosal E/I Fusion & Top-Down Spatial Precision Map `Pi(y, x)`:
              Fuses `P_callosal(a_k | F_t) = (1 - alpha_callosal) * p_LH(k) + alpha_callosal * p_29^gram(k)`
              with `alpha_callosal = gamma_E / (gamma_E + gamma_I)` and projects coordinate
              candidate weights into the `64x64` Top-Down Spatial Precision Map `Pi(y, x)`.
        """
        return_dict_mode = z_H_super is None
        if system2_policy is not None:
            active_policy = str(system2_policy)
        elif getattr(self, "_explicit_system2_policy", None) is not None:
            active_policy = str(self._explicit_system2_policy)
        elif return_dict_mode:
            active_policy = "prior_injection"
        else:
            active_policy = str(getattr(self, "system2_policy", "retrodiction_compiler"))
        if z_H_super is None:
            if self.world_model.z_H is not None:
                z_H_super = self.world_model.z_H
            elif self.episodic_shell.last_super_tokens is not None:
                z_H_super = self.episodic_shell.last_super_tokens
            else:
                z_H_super = torch.zeros(1, 32, self.episodic_shell.d_model, dtype=torch.float32)

        if amygdala_state is None and amygdala_diag is not None:
            amygdala_state = amygdala_diag
        if avail is None and avail_set is not None:
            avail = sorted(int(a) for a in avail_set)
        if avail is None:
            avail = [1, 2, 3, 4, 5, 6]
        if frame_2d is None:
            frame_2d = self.world_model.state_frames.get(cur_hash, np.zeros((64, 64), dtype=np.int32))

        if (
            self.lh_model is None
            or (self.lh_tokenizer is None and self.lh_processor is None)
            or self.gemma4_shell is None
            or cur_hash in self.gemma4_deliberated_states
            or self.gemma4_calls_this_level >= self.max_gemma4_calls_per_level
        ):
            if return_dict_mode:
                return {
                    "called": False,
                    "pathway_a_injected": False,
                    "pathway_b_priors": 0,
                    "gram_resonance_computed": False,
                    "subgoal_weights": None,
                }
            return z_H_super

        self.gemma4_deliberated_states.add(cur_hash)
        self.gemma4_calls_made += 1
        self.gemma4_calls_this_level += 1
        if int(self.steps_since_progress) <= 0:
            self.v08_zero_stall_vlm_calls += 1
        if self.enable_v08_best_of_k_click and self.system2_bridge is not None:
            if int(getattr(self.system2_bridge, "goal_dsl_best_of_k", 1)) <= 1:
                setattr(self.system2_bridge, "goal_dsl_best_of_k", int(self.v08_best_of_k))
        pathway_a_injected = False
        gram_resonance_computed = False
        pathway_b_count = 0
        subgoal_weights_np: Optional[np.ndarray] = None
        verified_rules_out: List[Any] = []
        vision_margin_out: float = 0.0

        self._last_s2_error = None
        try:
            phi_topo = self.world_model.get_topo_potential(cur_hash)
            e_target = self.world_model.get_target_energy(cur_hash)
            cands_list: List[Tuple[float, ActionKey, Optional[Dict[str, Any]]]] = (
                list(candidate_actions)[:10] if candidate_actions is not None else []
            )
            if not cands_list:
                for a_id in sorted(int(a) for a in avail if int(a) not in (0, 6, 7)):
                    cands_list.append((1.0, a_id, None))
                med_source = (
                    list(candidates)
                    if candidates is not None
                    else list(self._get_state_medoids(cur_hash, frame_2d, expand=False).values())
                )
                for m in med_source[: max(0, 10 - len(cands_list))]:
                    cands_list.append((float(m.get("salience", 1.0)), (6, int(m["x"]), int(m["y"])), m))

            g_e = float(amygdala_state.get("gamma_E", 1.0)) if amygdala_state else 1.0
            g_i = float(amygdala_state.get("gamma_I", 0.5)) if amygdala_state else 0.5
            alpha_ei = g_e / max(1e-6, g_e + g_i)

            # Primary Grounded Multimodal Path via `Arc3System2Bridge` (SARBLOH + OPINE + Kepler + Stiefel)
            if self.system2_bridge is not None:
                recent_obs = self._build_recent_observed_transitions(
                    max_items=64 if active_policy == "retrodiction_compiler" else 8
                )
                state_summary = {
                    "state_hash": cur_hash,
                    "level": int(self.current_level),
                    "step": int(self.level_step_count),
                    "phi_topo": float(phi_topo),
                    "e_target": float(e_target),
                    "target_energy": float(e_target),
                    "h1_dim": int(self.world_model.last_h1_dim),
                    "remote_actuators": sorted(self.world_model.remote_actuators)[:8],
                    "interactive_loci": sorted(self.world_model.interactive_loci)[:8],
                }
                s2_extra_kwargs: Dict[str, Any] = {}
                ego_c_hud: Optional[List[int]] = None
                if hasattr(self.world_model, "relational_dreamer"):
                    raw_ego = getattr(self.world_model.relational_dreamer, "ego_colors", None)
                    if raw_ego:
                        ego_c_hud = sorted(int(c) for c in raw_ego)
                raw_moved = getattr(self, "_v06_moved_colors", None)
                moved_c_hud: Optional[List[int]] = (
                    sorted(int(c) for c in raw_moved) if raw_moved else None
                )
                init_h_hud = self.world_model.initial_state_hash
                init_f_hud = (
                    self.world_model.get_nope_frame(init_h_hud)
                    if (init_h_hud is not None and init_h_hud in self.world_model.state_frames)
                    else self.world_model.splitter.project_nope(frame_2d)
                )
                if ego_c_hud is not None:
                    state_summary["ego_colors"] = ego_c_hud
                if moved_c_hud is not None:
                    state_summary["moved_colors"] = moved_c_hud
                if init_f_hud is not None:
                    state_summary["level_init_frame"] = init_f_hud
                conserved_cols_s2, changed_cols_s2 = self._compute_transition_color_invariants(
                    recent_obs
                )
                s2_invariants: Dict[str, Any] = {
                    "distilled_weights": (
                        self.world_model.goal_distiller.weights.tolist()
                        if hasattr(self.world_model, "goal_distiller")
                        else [0.2] * 5
                    ),
                    "verified_rules": self.system2_bridge.get_verified_rules(),
                    "conserved_colors": conserved_cols_s2,
                    "changed_colors": changed_cols_s2,
                }
                if self.enable_vlm_goal_dsl:
                    from .goal_distiller_v5 import format_topological_hud

                    nope_hud = self.world_model.splitter.project_nope(frame_2d)
                    hud_str = format_topological_hud(
                        nope_hud,
                        ego_colors=ego_c_hud,
                        moved_colors=moved_c_hud,
                    )
                    if init_f_hud is not None:
                        init_hud_lines = format_topological_hud(
                            init_f_hud,
                            ego_colors=ego_c_hud,
                            moved_colors=moved_c_hud,
                        ).splitlines()
                        init_roles_line = next(
                            (ln for ln in init_hud_lines if ln.startswith("ROLES:")), None
                        )
                        if init_roles_line is not None:
                            hud_lines = [
                                (init_roles_line if ln.startswith("ROLES:") else ln)
                                for ln in hud_str.splitlines()
                            ]
                            if not any(ln.startswith("ROLES:") for ln in hud_lines):
                                hud_lines.append(init_roles_line)
                            hud_str = "\n".join(hud_lines)
                    state_summary["topo_hud"] = hud_str
                    s2_extra_kwargs["goal_dsl_mode"] = True
                    s2_extra_kwargs["ego_colors"] = ego_c_hud
                    s2_extra_kwargs["moved_colors"] = moved_c_hud
                    s2_extra_kwargs["level_init_frame"] = init_f_hud
                    if self.v05_goal_distiller is not None:
                        s2_extra_kwargs["prior_win_transitions"] = (
                            self.v05_goal_distiller.get_prior_win_transitions()
                        )
                        s2_extra_kwargs["prior_win_summaries"] = (
                            self.v05_goal_distiller.get_prior_win_summaries()
                        )
                if self.enable_v07_falsification_click and getattr(
                    self, "_v07_falsified_vlm_rules", None
                ):
                    s2_extra_kwargs["falsified_goal_rules"] = list(self._v07_falsified_vlm_rules)
                    state_summary["falsified_goal_rules"] = list(self._v07_falsified_vlm_rules)
                if self.enable_v08_best_of_k_click:
                    cur_latch_s2 = self._get_current_latch_sig()
                    eff_v08_k = int(self.v08_best_of_k)
                    gd_s2 = self.v05_goal_distiller
                    if gd_s2 is not None:
                        n_prior_wins_s2 = max(
                            int(getattr(gd_s2, "num_wins", len(getattr(gd_s2, "wins", ())))),
                            len(s2_extra_kwargs.get("prior_win_transitions") or ()),
                        )
                        n_preds_s2 = int(
                            getattr(
                                gd_s2,
                                "num_predicates",
                                len(getattr(gd_s2, "predicates", ())),
                            )
                        )
                        if (
                            n_prior_wins_s2 >= 2
                            and n_preds_s2 > 0
                            and int(getattr(self, "_v05_steps_since_best_h", 0)) < 120
                        ):
                            cur_nope_s2 = self.world_model.splitter.project_nope(frame_2d)
                            all_fal_s2 = (
                                bool(
                                    gd_s2.is_all_active_falsified_for_latch(
                                        cur_nope_s2,
                                        latch_id=cur_latch_s2,
                                        state_hash=cur_hash,
                                    )
                                )
                                if hasattr(gd_s2, "is_all_active_falsified_for_latch")
                                else False
                            )
                            if not all_fal_s2:
                                eff_v08_k = 1
                    s2_extra_kwargs["active_latch_id"] = cur_latch_s2
                    s2_extra_kwargs["goal_dsl_best_of_k"] = eff_v08_k
                    state_summary["active_latch_id"] = cur_latch_s2
                try:
                    s2_res = self.system2_bridge.deliberate(
                        grid_64x64=frame_2d,
                        candidate_actions=cands_list,
                        state_summary=state_summary,
                        recent_transitions=recent_obs,
                        invariants=s2_invariants,
                        z_H_super=z_H_super,
                        amygdala_state=amygdala_state,
                        wake_reason=str(getattr(self, "_last_s2_wake_reason", "explicit")),
                        system2_policy=active_policy,
                        **s2_extra_kwargs,
                    )
                except TypeError:
                    s2_res = self.system2_bridge.deliberate(
                        grid_64x64=frame_2d,
                        candidate_actions=cands_list,
                        state_summary=state_summary,
                        recent_transitions=recent_obs,
                        invariants=s2_invariants,
                        z_H_super=z_H_super,
                        amygdala_state=amygdala_state,
                        wake_reason=str(getattr(self, "_last_s2_wake_reason", "explicit")),
                        system2_policy=active_policy,
                    )
                if s2_res.called:
                    if self.enable_vlm_goal_dsl:
                        v_goal_rules = list(getattr(s2_res, "verified_goal_rules", []) or [])
                        self.v05_verified_goal_rules_count = max(
                            self.v05_verified_goal_rules_count, len(v_goal_rules)
                        )
                        exec_h = getattr(s2_res, "executable_goal_heuristic", None)
                        if exec_h is not None:
                            prev_vlm_h = self.v05_vlm_goal_heuristic
                            self._preserve_v07_vlm_falsifications(prev_vlm_h, exec_h)
                            self.v05_vlm_goal_heuristic = exec_h
                            init_h_s2 = self.world_model.initial_state_hash
                            init_f_s2 = (
                                self.world_model.get_nope_frame(init_h_s2)
                                if init_h_s2 is not None
                                else None
                            )
                            if init_f_s2 is not None:
                                try:
                                    v0_s = float(exec_h(init_f_s2))
                                    if math.isfinite(v0_s) and v0_s > 1e-6:
                                        self._v05_vlm_init_scale = v0_s
                                except (ValueError, TypeError, RuntimeError):
                                    pass
                    pathway_a_injected = bool(s2_res.pathway_a_injected)
                    gram_resonance_computed = bool(s2_res.gram_resonance_computed)
                    vision_margin_out = float(s2_res.vision_margin)
                    verified_rules_out = list(s2_res.verified_rules)
                    if active_policy == "retrodiction_compiler":
                        vetoes_map = dict(getattr(s2_res, "verified_action_vetoes", {}) or {})
                        bonuses_map = dict(getattr(s2_res, "verified_action_bonuses", {}) or {})
                        sg_ver = bool(getattr(s2_res, "subgoal_weights_verified", False))
                        sp_ver = bool(getattr(s2_res, "spatial_map_verified", False))
                        has_verified_effect = bool(
                            verified_rules_out or vetoes_map or bonuses_map or sg_ver or sp_ver
                        )
                        if has_verified_effect and s2_res.z_H_modulated is not None:
                            z_H_super = s2_res.z_H_modulated
                            self.world_model.z_H = z_H_super.detach()
                        if (
                            sg_ver
                            and s2_res.subgoal_weights is not None
                            and len(s2_res.subgoal_weights) == 5
                        ):
                            subgoal_weights_np = np.asarray(s2_res.subgoal_weights, dtype=np.float32)
                            self.world_model.gemma4_subgoal_priors[cur_hash] = subgoal_weights_np
                            if hasattr(self.world_model, "goal_distiller"):
                                self.world_model.goal_distiller.apply_system2_compiled_weights(
                                    subgoal_weights_np, blend=float(max(0.18, 0.30 * alpha_ei))
                                )
                        for ak_v, reason_v in vetoes_map.items():
                            if reason_v in (
                                "empirical_game_over",
                                "empirical_patch_game_over",
                                "verified_hazard_zone",
                                "verified_latch_reset",
                            ):
                                self.world_model.game_over_actions.setdefault(cur_hash, set()).add(ak_v)
                            elif reason_v == "verified_latch_noop":
                                self.world_model.self_loops.setdefault(cur_hash, set()).add(ak_v)
                            else:
                                self.world_model.gemma4_action_priors[(cur_hash, ak_v)] = -2.5
                        for ak_b, bonus_b in bonuses_map.items():
                            if ak_b not in vetoes_map and float(bonus_b) > 0.0:
                                self.world_model.gemma4_action_priors[(cur_hash, ak_b)] = float(bonus_b)
                        pathway_b_count = len(vetoes_map) + len(bonuses_map)
                        if sp_ver and s2_res.spatial_precision_map is not None:
                            pi_m = np.asarray(s2_res.spatial_precision_map, dtype=np.float32)
                            self.world_model.spatial_precision_map = np.clip(pi_m, 0.2, 4.0)
                            self.world_model.state_precision_maps[cur_hash] = np.clip(pi_m, 0.5, 4.0)
                        if sg_ver or sp_ver or pathway_b_count > 0:
                            self.world_model.state_target_alignment.pop(cur_hash, None)
                            self.world_model.lookahead_energy_cache.clear()
                        if return_dict_mode:
                            return {
                                "called": True,
                                "system2_policy": active_policy,
                                "pathway_a_injected": bool(has_verified_effect and pathway_a_injected),
                                "gram_resonance_computed": gram_resonance_computed,
                                "pathway_b_priors": pathway_b_count,
                                "verified_action_vetoes": vetoes_map,
                                "verified_action_bonuses": bonuses_map,
                                "subgoal_weights": (
                                    subgoal_weights_np.tolist() if subgoal_weights_np is not None else None
                                ),
                                "vision_margin": vision_margin_out,
                                "verified_rules": verified_rules_out,
                                "wake_reason": s2_res.wake_reason,
                                "z_H": z_H_super,
                            }
                        return z_H_super

                    if s2_res.z_H_modulated is not None:
                        z_H_super = s2_res.z_H_modulated
                        self.world_model.z_H = z_H_super.detach()
                    if s2_res.subgoal_weights is not None and len(s2_res.subgoal_weights) == 5:
                        subgoal_weights_np = np.asarray(s2_res.subgoal_weights, dtype=np.float32)
                        self.world_model.gemma4_subgoal_priors[cur_hash] = subgoal_weights_np
                        # UNGATED on Level 1! Apply compiled subgoal weights immediately from Level 0/1 onward.
                        if hasattr(self.world_model, "goal_distiller"):
                            self.world_model.goal_distiller.apply_system2_compiled_weights(
                                subgoal_weights_np, blend=float(max(0.18, 0.30 * alpha_ei))
                            )
                    for ak_k, pr_v in s2_res.action_priors.items():
                        self.world_model.gemma4_action_priors[(cur_hash, ak_k)] = float(pr_v)
                    pathway_b_count = len(s2_res.action_priors)
                    if s2_res.spatial_precision_map is not None:
                        pi_m = np.asarray(s2_res.spatial_precision_map, dtype=np.float32)
                        self.world_model.spatial_precision_map = np.clip(pi_m, 0.2, 4.0)
                        self.world_model.state_precision_maps[cur_hash] = np.clip(pi_m, 0.5, 4.0)
                    # Invalidate cached alignment at `cur_hash` so new precision map & subgoal priors take effect
                    self.world_model.state_target_alignment.pop(cur_hash, None)
                    self.world_model.lookahead_energy_cache.clear()
                    if return_dict_mode:
                        return {
                            "called": True,
                            "system2_policy": active_policy,
                            "pathway_a_injected": pathway_a_injected,
                            "gram_resonance_computed": gram_resonance_computed,
                            "pathway_b_priors": pathway_b_count,
                            "subgoal_weights": (
                                subgoal_weights_np.tolist() if subgoal_weights_np is not None else None
                            ),
                            "vision_margin": vision_margin_out,
                            "verified_rules": verified_rules_out,
                            "wake_reason": s2_res.wake_reason,
                            "z_H": z_H_super,
                        }
                    return z_H_super

            if active_policy == "retrodiction_compiler":
                if return_dict_mode:
                    return {
                        "called": True,
                        "system2_policy": active_policy,
                        "pathway_a_injected": False,
                        "gram_resonance_computed": False,
                        "pathway_b_priors": 0,
                        "verified_action_vetoes": {},
                        "verified_action_bonuses": {},
                        "subgoal_weights": None,
                        "z_H": z_H_super,
                    }
                return z_H_super

            # Legacy fallback when `Arc3System2Bridge` is unavailable
            act_summary: List[str] = []
            for a_id in range(1, 6):
                tr, su = self.world_model.action_type_stats.get(a_id, [0.0, 0.0])
                if tr > 0:
                    act_summary.append(f"A{a_id}:{int(su)}/{int(tr)}")
            for lx, ly in sorted(self.world_model.interactive_loci)[:8]:
                nd = self.world_model.coord_last_delta.get((lx, ly), 0)
                eta = self.world_model.coord_nonlocal_ratio.get((lx, ly), 0.0)
                role = "remote_actuator" if (lx, ly) in self.world_model.remote_actuators else "local_toggle"
                act_summary.append(f"C6({lx},{ly})[{role},d={nd},eta={eta:.2f}]")

            subgoal_lines = [
                "[G0] template_matching: align playfield panel to reference HUD/legend template",
                "[G1] transport_packing: translate/pack mobile objects onto target marginals",
                "[G2] symmetry_repair: repair dihedral symmetry or local lattice defect",
                "[G3] minority_clearing: annihilate/clear minority-color anomaly tokens",
                "[G4] key_lock_docking: navigate ego to key/switch or dock into matching receptor frame",
            ]
            cand_lines: List[str] = []
            for idx_k, (sc_k, ak_k, info_k) in enumerate(cands_list[:10]):
                if isinstance(ak_k, tuple) and len(ak_k) == 3:
                    k_kind = info_k.get("kind", "cc") if info_k else "cc"
                    k_bbox = info_k.get("bbox", (1, 1)) if info_k else (1, 1)
                    cand_lines.append(
                        f"[{idx_k}] ACTION6({ak_k[1]},{ak_k[2]}) kind={k_kind} bbox={k_bbox} prior={sc_k:.2f}"
                    )
                else:
                    cand_lines.append(f"[{idx_k}] ACTION{ak_k} prior={sc_k:.2f}")

            v_a = amygdala_state.get("valence", 0.0) if amygdala_state else 0.0
            u_a = amygdala_state.get("uncertainty", 0.5) if amygdala_state else 0.5
            om_a = amygdala_state.get("urgency", 0.5) if amygdala_state else 0.5
            temp_g = float(amygdala_state.get("temperature", 0.5)) if amygdala_state else 0.5

            prompt = (
                f"ARC-AGI-3 Callosal World-Model Brief | State={cur_hash[:8]} | Level={self.current_level} | "
                f"Phi_topo={phi_topo:.3f} | E_target={e_target:.3f} | Amygdala(V={v_a:.2f},U={u_a:.2f},Omega={om_a:.2f})\n"
                f"Confirmed Causal Operators: {', '.join(act_summary) if act_summary else 'none_yet'}\n"
                f"Subgoal Invariant Archetypes:\n" + "\n".join(subgoal_lines) + "\n"
                f"Candidate Actions:\n" + "\n".join(cand_lines) + "\n"
                f"Best candidate index (0-9): "
            )

            try:
                dev = next(self.lh_model.parameters()).device
            except StopIteration:
                dev = z_H_super.device

            enc = self.lh_tokenizer(prompt, return_tensors="pt")
            if hasattr(enc, "to"):
                enc = enc.to(dev)
            elif isinstance(enc, dict):
                enc = {k: (v.to(dev) if hasattr(v, "to") else v) for k, v in enc.items()}

            valid_k = min(10, len(cands_list))
            p_gram_np: Optional[np.ndarray] = None
            p_lh_np: Optional[np.ndarray] = None

            with torch.no_grad():
                out = self.lh_model(**enc, output_hidden_states=True)
                hidden_states = getattr(out, "hidden_states", None)
                if hidden_states is not None and len(hidden_states) > 0:
                    idx_l = min(self.gemma4_shell.hook_layer + 1, len(hidden_states) - 1)
                    h_layer = hidden_states[idx_l].float()
                    if h_layer.ndim == 3 and h_layer.shape[1] >= 2 and valid_k > 0:
                        h_tokens = h_layer[0]
                        mu_29 = h_tokens.mean(dim=0, keepdim=True)
                        h_centered = h_tokens - mu_29
                        if h_centered.shape[0] >= 3:
                            v1 = F.normalize(h_centered[0:1].t(), p=2, dim=0)
                            for _ in range(4):
                                v1 = F.normalize(h_centered.t() @ (h_centered @ v1), p=2, dim=0)
                            h_centered = h_centered - (h_centered @ v1) @ v1.t()
                        h_sphere = F.normalize(h_centered, p=2, dim=-1)
                        h_query = F.normalize(h_sphere[-2:].mean(dim=0), p=2, dim=-1)
                        T_seq = int(h_sphere.shape[0])
                        g_start = max(0, T_seq // 6)
                        g_mid = max(g_start + 1, T_seq // 2)
                        subgoal_scores: List[float] = []
                        for g_idx in range(5):
                            ga = g_start + int((g_idx * (g_mid - g_start)) // 5)
                            gb = max(ga + 1, g_start + int(((g_idx + 1) * (g_mid - g_start)) // 5))
                            h_sub_g = F.normalize(h_sphere[ga:gb].mean(dim=0), p=2, dim=-1)
                            subgoal_scores.append(float(torch.dot(h_sub_g, h_query).item()))
                        sg_tensor = torch.tensor(subgoal_scores, dtype=torch.float32) / max(0.08, 0.5 * temp_g)
                        subgoal_weights_np = F.softmax(sg_tensor, dim=-1).cpu().numpy()
                        if hasattr(self.world_model, "goal_distiller"):
                            self.world_model.gemma4_subgoal_priors[cur_hash] = subgoal_weights_np
                            self.world_model.goal_distiller.apply_system2_compiled_weights(
                                subgoal_weights_np, blend=float(max(0.18, 0.30 * alpha_ei))
                            )
                        span_start = max(0, T_seq // 2)
                        span_end = max(span_start + 1, T_seq - 1)
                        gram_scores: List[float] = []
                        for k_idx in range(valid_k):
                            t_a = span_start + int((k_idx * (span_end - span_start)) // max(1, valid_k))
                            t_b = max(
                                t_a + 1,
                                span_start + int(((k_idx + 1) * (span_end - span_start)) // max(1, valid_k)),
                            )
                            h_cand_k = F.normalize(h_sphere[t_a:t_b].mean(dim=0), p=2, dim=-1)
                            gram_scores.append(float(torch.dot(h_cand_k, h_query).item()))
                        g_tensor = torch.tensor(gram_scores, dtype=torch.float32) / max(0.08, 0.5 * temp_g)
                        p_gram_np = F.softmax(g_tensor, dim=-1).cpu().numpy()
                        gram_resonance_computed = True

                    if h_layer.shape[-1] == self.gemma4_shell.d_model:
                        bridged_4096 = self.gemma4_shell(h_layer, return_diagnostics=False)
                        g4_proj = self._project_callosal_4096_to_512(bridged_4096).to(
                            z_H_super.device, dtype=z_H_super.dtype
                        )
                        alpha_shell = 0.25 * alpha_ei
                        z_H_super = F.normalize(
                            z_H_super + alpha_shell * g4_proj, p=2, dim=-1
                        ) * math.sqrt(float(z_H_super.shape[-1]))
                        self.world_model.z_H = z_H_super.detach()
                        pathway_a_injected = True

                logits = getattr(out, "logits", None)
                if logits is not None and logits.ndim == 3 and valid_k > 0:
                    last_logits = logits[0, -1, :].float()
                    vocab_n = int(last_logits.shape[-1])
                    digit_scores: List[float] = []
                    for k_idx in range(valid_k):
                        tok_id: Optional[int] = None
                        if hasattr(self.lh_tokenizer, "encode"):
                            tok_ids = self.lh_tokenizer.encode(str(k_idx), add_special_tokens=False)
                            if tok_ids:
                                tok_id = int(tok_ids[-1])
                        if tok_id is None or not (0 <= tok_id < vocab_n):
                            tok_id = k_idx % max(1, vocab_n)
                        digit_scores.append(float(last_logits[tok_id].item()))
                    t_tensor = torch.tensor(digit_scores, dtype=torch.float32) / max(0.05, temp_g)
                    p_lh_np = F.softmax(t_tensor, dim=-1).cpu().numpy()

                if valid_k > 0 and (p_lh_np is not None or p_gram_np is not None):
                    if p_lh_np is not None and p_gram_np is not None:
                        p_callosal = (1.0 - alpha_ei) * p_lh_np + alpha_ei * p_gram_np
                    elif p_lh_np is not None:
                        p_callosal = p_lh_np
                    else:
                        p_callosal = p_gram_np  # type: ignore[assignment]
                    H_f, W_f = frame_2d.shape
                    yy, xx = np.meshgrid(
                        np.arange(H_f, dtype=np.float32),
                        np.arange(W_f, dtype=np.float32),
                        indexing="ij",
                    )
                    pi_map = np.ones((H_f, W_f), dtype=np.float32)
                    pi_state_map = np.ones((H_f, W_f), dtype=np.float32)
                    p_unif = 1.0 / float(max(1, valid_k))
                    for k_idx in range(valid_k):
                        ak_k = cands_list[k_idx][1]
                        pk_val = float(p_callosal[k_idx])
                        pk_pos = max(0.0, pk_val - p_unif)
                        self.world_model.gemma4_action_priors[(cur_hash, ak_k)] = 1.50 * pk_pos
                        if isinstance(ak_k, tuple) and len(ak_k) == 3 and ak_k[0] == 6:
                            cx_k, cy_k = float(ak_k[1]), float(ak_k[2])
                            gauss = np.exp(-((yy - cy_k) ** 2 + (xx - cx_k) ** 2) / (2.0 * 4.0 ** 2))
                            pi_map += 1.50 * pk_val * gauss
                            pi_state_map += 1.00 * pk_pos * gauss
                    self.world_model.spatial_precision_map = np.clip(pi_map, 0.2, 4.0)
                    self.world_model.state_precision_maps[cur_hash] = np.clip(pi_state_map, 0.5, 4.0)
                    self.world_model.state_target_alignment.pop(cur_hash, None)
                    pathway_b_count = valid_k
        except Exception as exc:
            self._last_s2_error = f"{type(exc).__name__}: {exc}"
            if not getattr(self, "_s2_error_warned", False):
                self._s2_error_warned = True
                import warnings

                warnings.warn(
                    f"[DarkSnailArc3Agent] System-2 deliberation failed: {self._last_s2_error}",
                    RuntimeWarning,
                    stacklevel=2,
                )
        if return_dict_mode:
            return {
                "called": bool(self._last_s2_error is None),
                "error": self._last_s2_error,
                "pathway_a_injected": pathway_a_injected,
                "gram_resonance_computed": gram_resonance_computed,
                "pathway_b_priors": pathway_b_count,
                "subgoal_weights": (
                    subgoal_weights_np.tolist() if subgoal_weights_np is not None else None
                ),
                "z_H": z_H_super,
            }
        return z_H_super

    def _modulate_with_gemma4_system2(
        self,
        z_H_super: torch.Tensor,
        cur_hash: str,
        frame_2d: np.ndarray,
        avail: Sequence[int],
    ) -> torch.Tensor:
        """Backward-compatible wrapper around `deliberate_with_gemma4_system2`."""
        return self.deliberate_with_gemma4_system2(
            z_H_super,
            cur_hash=cur_hash,
            frame_2d=frame_2d,
            avail=avail,
            candidate_actions=None,
            amygdala_state=self.last_amygdala_state,
        )

    def reset_agent_state(self, current_game_id: Optional[str] = None) -> None:
        self.current_game_id = current_game_id
        self.rng = np.random.RandomState(self.seed)
        self.current_level: int = 0
        self.step_count: int = 0
        self.level_step_count: int = 0
        self.prev_frame_2d: Optional[np.ndarray] = None
        self.prev_state_hash: Optional[str] = None
        self.prev_action_key: Optional[ActionKey] = None
        self.prev_candidate_info: Optional[Dict[str, Any]] = None
        self.consecutive_same_action: int = 0
        self.planned_bfs_queue: deque = deque()
        self._planned_bfs_mode: str = "bfs_frontier_navigation"
        self.planned_action_sequence: deque = deque()
        self.state_medoid_cache: Dict[str, Dict[Tuple[int, int], Dict[str, Any]]] = {}
        self.state_expanded: Set[str] = set()
        self.gemma4_deliberated_states: Set[str] = set()
        self.gemma4_calls_made: int = 0
        self.gemma4_calls_this_level: int = 0
        self.consecutive_no_progress: int = 0
        self.steps_since_progress: int = 0
        self.scc_stagnation_steps: int = 0
        self.recent_state_hashes: deque = deque(maxlen=32)
        self._last_s2_wake_reason: str = "explicit"
        self._last_s2_error: Optional[str] = None
        self._s2_error_warned: bool = False
        self._last_clock_depletion: float = 0.0
        self._clock_depletion_rate: float = 0.0
        self._opine_surprise_count: int = 0
        self._opine_pred_error: float = 0.0
        self._patrol_wait_streak: int = 0
        self._action7_undo_streak: int = 0
        self.tier1_click_probes_failed: bool = False
        self.math_plan_attempted_states: Set[str] = set()
        self.exact_gfq_attempted_keys: Set[Tuple[str, int]] = set()
        self.se2_plan_attempted_states: Set[str] = set()
        self.se2_exhausted_states: Set[str] = set()
        self.se2_failed_plan_count: int = 0
        self._last_ms_epoch: int = 0
        self.last_schedule: Optional[DarkSnailSchedule] = None
        self.last_amygdala_state: Optional[Dict[str, Any]] = None
        self.last_cascade_diagnostics: Optional[Dict[str, Any]] = None
        self.v05_stall_active: bool = False
        self.v05_level_resets: int = 0
        self.v05_activations_count: int = 0
        self.v05_beam_plans_triggered: int = 0
        self.v05_tabu_penalties_applied: int = 0
        self.v05_click_flood_gates: int = 0
        self.v05_verified_goal_rules_count: int = 0
        self.v05_vlm_goal_heuristic: Optional[Any] = None
        self._v05_vlm_init_scale: Optional[float] = None
        self._v05_beam_attempted_states: Set[str] = set()
        self._v05_goal_gain_by_morph: Dict[Tuple[int, int, int], List[float]] = {}
        self._v05_goal_gain_by_act: Dict[int, List[float]] = {}
        self._v05_goal_gain_by_locus: Dict[Tuple[int, int], List[float]] = {}
        self._v05_best_h_seen: float = 1.0
        self._v05_steps_since_best_h: int = 0
        self._v06_saturation_window: deque = deque(maxlen=self.v06_saturation_window)
        self._v06_empty_beam_streak: int = 0
        self._v06_non_reset_transitions_on_level: int = 0
        self._v06_last_revalidation_trans: int = 0
        self._v06_revalidation_attempts: int = 0
        self._v06_moved_colors: Set[int] = set()
        self.v06_macro_plans_triggered: int = 0
        self._v06_macro_primitive_len_sum: int = 0
        self.v06_carried_goals_revalidated: int = 0
        self.v06_jepa_rollout_fallbacks_used: int = 0
        self._v06_level_jepa_rollouts: int = 0
        self.v06_adaptive_saturation_triggers: int = 0
        self._v06_prev_subgoals_pushed: int = 0
        self._v06_prev_subgoals_achieved: int = 0
        self._v06_prev_subgoals_expired: int = 0
        self._v07_novelty_window: deque = deque(maxlen=64)
        self._v07_stall_via_flat_h: bool = False
        self._v07_flat_h_resets_at_trigger: int = 0
        self._v07_flat_h_vlm_disarmed: bool = False
        self._v07_pure_click_wake_used_this_level: bool = False
        self._v07_mirage_vlm_requeries_this_level: int = 0
        self._v07_mirage_vlm_requery_pending: bool = False
        self._v07_falsified_vlm_rules: List[str] = []
        self._v07_falsified_vlm_rule_latches: Set[Tuple[str, str]] = set()
        self._v07_falsified_target_colors: Set[int] = set()
        self.v07_mirage_strikes_recorded: int = 0
        self.v07_mirage_triggered_subgoals: int = 0
        self.v07_click_law_predictions_used: int = 0
        self.v07_flat_h_stall_triggers: int = 0
        self.v07_flat_h_reset_safety_disarms: int = 0
        self.v07_pure_click_vlm_wakes: int = 0
        self.v07_mirage_vlm_requeries: int = 0
        self.v08_zero_stall_vlm_calls: int = 0
        self.v08_zero_stall_vlm_calls_suppressed: int = 0
        if getattr(self, "v05_goal_distiller", None) is not None:
            self.v05_goal_distiller.reset_game()
        if getattr(self, "v05_prefix_tabu", None) is not None:
            self.v05_prefix_tabu.reset_level()
        if getattr(self, "v05_action_pruner", None) is not None:
            self.v05_action_pruner.reset_level()
        if getattr(self, "v06_subgoal_stack", None) is not None:
            self.v06_subgoal_stack.reset_level()
        if getattr(self, "v07_click_dreamer", None) is not None:
            self.v07_click_dreamer.reset_game()

        self.episodic_shell.reset_episode()
        self.world_model.reset_level(clear_morphology_priors=True)
        if self.system2_bridge is not None:
            if hasattr(self.system2_bridge, "reset_game_state"):
                self.system2_bridge.reset_game_state()
            else:
                try:
                    self.system2_bridge.reset_level_state(clear_carried=True)
                except TypeError:
                    self.system2_bridge.reset_level_state()

    def _on_level_advance(
        self,
        new_level: int,
        frame_2d: np.ndarray,
        *,
        prev_win_frame: Optional[np.ndarray] = None,
        ego_colors: Optional[Iterable[int]] = None,
        prev_init_frame: Optional[np.ndarray] = None,
        moved_colors: Optional[Iterable[int]] = None,
    ) -> None:
        """
        Resets the level graph while preserving learned game-wide morphological/D_4 priors
        AND preserving the discovered exogenous `clock_mask` (`H_clock`) on keyboard-navigation
        levels where thin HUD timers (`<= 128` px) remain stationary across levels.
        """
        c6_tr, _ = self.world_model.action_type_stats.get(6, [0.0, 0.0])
        preserve_clk = (c6_tr == 0.0) and (0 < self.world_model.splitter.num_clock_pixels <= 128)
        self.current_level = int(new_level)
        self.level_step_count = 0
        self.prev_frame_2d = frame_2d.copy()
        self.prev_state_hash = None
        self.prev_action_key = None
        self.prev_candidate_info = None
        self.consecutive_same_action = 0
        self.planned_bfs_queue.clear()
        self._planned_bfs_mode = "bfs_frontier_navigation"
        self.planned_action_sequence.clear()
        self.state_medoid_cache.clear()
        self.state_expanded.clear()
        self.gemma4_deliberated_states.clear()
        self.math_plan_attempted_states.clear()
        self.exact_gfq_attempted_keys.clear()
        self.se2_plan_attempted_states.clear()
        self.se2_exhausted_states.clear()
        self.se2_failed_plan_count = 0
        self._last_ms_epoch = 0
        self._patrol_wait_streak = 0
        self._action7_undo_streak = 0
        self.gemma4_calls_this_level = 0
        self.consecutive_no_progress = 0
        self.steps_since_progress = 0
        self.scc_stagnation_steps = 0
        self.recent_state_hashes.clear()
        self._last_clock_depletion = 0.0
        self._clock_depletion_rate = 0.0
        self._opine_surprise_count = 0
        self._opine_pred_error = 0.0
        self.episodic_shell.reset_episode()
        self.world_model.reset_level(clear_morphology_priors=False)
        self.world_model.splitter.initialize_level(frame_2d, preserve_clock_mask=preserve_clk)
        self.v05_stall_active = False
        self.v05_level_resets = 0
        self.v05_vlm_goal_heuristic = None
        self._v05_vlm_init_scale = None
        self._v05_beam_attempted_states.clear()
        self._v05_goal_gain_by_morph.clear()
        self._v05_goal_gain_by_act.clear()
        self._v05_goal_gain_by_locus.clear()
        self._v05_best_h_seen = 1.0
        self._v05_steps_since_best_h = 0
        self._v06_saturation_window.clear()
        self._v06_empty_beam_streak = 0
        self._v06_non_reset_transitions_on_level = 0
        self._v06_last_revalidation_trans = 0
        self._v06_revalidation_attempts = 0
        self._v06_moved_colors.clear()
        self._v06_level_jepa_rollouts = 0
        self._v07_novelty_window.clear()
        self._v07_stall_via_flat_h = False
        self._v07_flat_h_resets_at_trigger = 0
        self._v07_flat_h_vlm_disarmed = False
        self._v07_pure_click_wake_used_this_level = False
        self._v07_mirage_vlm_requeries_this_level = 0
        self._v07_mirage_vlm_requery_pending = False
        self._v07_falsified_vlm_rules.clear()
        self._v07_falsified_vlm_rule_latches.clear()
        self._v07_falsified_target_colors.clear()
        if getattr(self, "v07_click_dreamer", None) is not None:
            self.v07_click_dreamer.reset_level()
        if getattr(self, "v06_subgoal_stack", None) is not None:
            self._v06_prev_subgoals_pushed += int(self.v06_subgoal_stack.subgoals_pushed)
            self._v06_prev_subgoals_achieved += int(self.v06_subgoal_stack.subgoals_achieved)
            self._v06_prev_subgoals_expired += int(self.v06_subgoal_stack.subgoals_expired)
            self.v06_subgoal_stack.reset_level()
        if getattr(self, "v05_prefix_tabu", None) is not None:
            self.v05_prefix_tabu.reset_level()
        if getattr(self, "v05_action_pruner", None) is not None:
            self.v05_action_pruner.reset_level()
        if getattr(self, "v05_goal_distiller", None) is not None:
            self.v05_goal_distiller.reset_level_reference(
                self.world_model.splitter.project_nope(frame_2d)
            )
        if self.system2_bridge is not None:
            if self.enable_v06_macro_causal or self.enable_vlm_goal_dsl:
                try:
                    self.system2_bridge.reset_level_state(
                        prev_win_frame=prev_win_frame,
                        ego_colors=ego_colors,
                        prev_init_frame=prev_init_frame,
                        moved_colors=(list(moved_colors) if moved_colors else None),
                    )
                except TypeError:
                    try:
                        self.system2_bridge.reset_level_state(
                            prev_win_frame=prev_win_frame,
                            ego_colors=ego_colors,
                        )
                    except TypeError:
                        self.system2_bridge.reset_level_state()
            else:
                self.system2_bridge.reset_level_state()

    def is_done(self, frames: Sequence[Any], latest_frame: Any) -> bool:
        _, GameState = _resolve_arcengine_types()

        state = getattr(latest_frame, "state", None)
        if state == GameState.WIN or str(state) in ("GameState.WIN", "WIN"):
            return True
        if self.step_count >= self.max_actions:
            return True
        return False

    def _get_state_medoids(
        self,
        state_hash: str,
        frame_2d: np.ndarray,
        expand: bool = False,
    ) -> Dict[Tuple[int, int], Dict[str, Any]]:
        budget = self.expanded_medoid_budget if expand else self.initial_medoid_budget
        existing = self.state_medoid_cache.get(state_hash)
        if existing is not None and (not expand or state_hash in self.state_expanded):
            return existing

        cands = extract_arc3_beltrami_medoids(
            frame_2d,
            prev_frame_2d=self.prev_frame_2d,
            max_candidates=budget,
            clock_mask=self.world_model.splitter.clock_mask,
        )
        cand_map: Dict[Tuple[int, int], Dict[str, Any]] = {}
        for c in cands:
            cx, cy = self.world_model.canonicalize_click_xy(int(c["x"]), int(c["y"]), frame_2d=frame_2d)
            c_copy = dict(c)
            c_copy["x"] = cx
            c_copy["y"] = cy
            if (cx, cy) not in cand_map:
                cand_map[(cx, cy)] = c_copy
        self.state_medoid_cache[state_hash] = cand_map
        if expand:
            self.state_expanded.add(state_hash)
        return cand_map

    def _get_untried_actions_for_state(
        self,
        state_hash: str,
        available_actions: Sequence[int],
        triad_priors: np.ndarray,
        tier: int = 1,
        _jepa_active: bool = True,
    ) -> List[Tuple[float, ActionKey, Optional[Dict[str, Any]]]]:
        """
        Returns ranked `(score, action_key, candidate_info)` tuples of untried actions at `state_hash`.
        Prioritizes testing low-cardinality discrete generators `ACTION1..5` before speculative
        4,096-point coordinate clicks when `ACTION6` has zero confirmed successes, and applies
        Connected-Component Lax-Bisimulation Quotienting in Tier 1.
        """
        frame_2d = self.world_model.state_frames.get(state_hash)
        if frame_2d is None:
            return []

        avail_set = [int(a) for a in available_actions if int(a) != 0]
        simple_non_undo = [a for a in avail_set if a not in (6, 7)]
        if not self.world_model.tried_actions_by_state and self.world_model.transitions:
            tried_at_state = {
                act for (sh, act) in self.world_model.transitions.keys() if sh == state_hash
            }
        else:
            tried_at_state = self.world_model.tried_actions_by_state.get(state_hash, set())
        dead_at_state = self.world_model.self_loops.get(
            state_hash, set()
        ) | self.world_model.game_over_actions.get(state_hash, set())

        scored: List[Tuple[float, ActionKey, Optional[Dict[str, Any]]]] = []

        simple_trials = sum(self.world_model.action_type_stats[a][0] for a in simple_non_undo)
        simple_succs = sum(self.world_model.action_type_stats[a][1] for a in simple_non_undo)
        c6_trials, c6_succs = self.world_model.action_type_stats.get(6, [0.0, 0.0])

        untried_simple_count = 0
        active_simple_at_state = 0
        for a_id in simple_non_undo:
            if a_id in self.world_model.out_edges.get(state_hash, {}):
                active_simple_at_state += 1
            if a_id in tried_at_state or a_id in dead_at_state:
                continue
            untried_simple_count += 1
            sc = self.world_model.score_action_candidate(
                state_hash,
                a_id,
                triad_priors,
                candidate_info=None,
                last_action_key=self.prev_action_key,
                consecutive_same_action=self.consecutive_same_action,
                _jepa_active=_jepa_active,
            )
            scored.append((sc, a_id, None))

        if 6 in avail_set:
            click_only_game = len(simple_non_undo) == 0
            simple_all_failed_here = (
                (len(simple_non_undo) > 0)
                and (untried_simple_count == 0)
                and (active_simple_at_state == 0)
            )
            # In hybrid action spaces (`ACTION1..5` + `ACTION6`), finish testing the <= 5
            # discrete actions at `state_hash` before testing speculative coordinate clicks when
            # `c6_succs == 0` (`untried_simple_count == 0 and c6_trials < 4`), and
            # expand up to 16 Beltrami medoids in Tier 2.
            include_clicks_in_tier1 = (
                click_only_game
                or c6_succs > 0
                or simple_all_failed_here
                or (simple_trials >= len(simple_non_undo) and simple_succs == 0)
                or (untried_simple_count == 0 and c6_trials < 4)
            )

            # If simple generators are confirmed active (`simple_succs > 0`) and `ACTION6` has
            # failed >= 16 times across states without a single transition, suppress clicks globally.
            suppress_clicks_globally = (
                not click_only_game
                and simple_succs > 0
                and c6_succs == 0
                and c6_trials >= 16
            )

            if (tier >= 2 or include_clicks_in_tier1) and not suppress_clicks_globally:
                expand = tier >= 2
                medoid_map = self._get_state_medoids(state_hash, frame_2d, expand=expand)
                cands_list = list(medoid_map.values())
                if c6_trials >= 4 and c6_succs == 0:
                    self.tier1_click_probes_failed = True
                if not click_only_game and c6_succs == 0 and not simple_all_failed_here:
                    cands_list = cands_list[: (16 if tier >= 2 else 4)]
                elif (
                    not click_only_game
                    and simple_succs > 0
                    and c6_succs > 0
                    and tier == 1
                    and not simple_all_failed_here
                    and getattr(self, "tier1_click_probes_failed", False)
                ):
                    # In hybrid games where initial Tier-1 click probes failed, restrict
                    # Tier-1 clicks at subsequent keyboard states to confirmed interactive loci or D_4 shapes!
                    cands_list = [
                        c
                        for c in cands_list
                        if (int(c["x"]), int(c["y"])) in self.world_model.interactive_loci
                        or self.world_model.get_d4_shape_prior(c) > 0.0
                    ]

                nope_frame = self.world_model.get_nope_frame(state_hash)
                jepa_click_infl_map: Optional[np.ndarray] = None
                if (
                    _jepa_active
                    and nope_frame is not None
                    and getattr(self.world_model, "jepa_sidecar", None) is not None
                    and self.world_model.jepa_sidecar.get_confidence_weight() > 0.0
                ):
                    jepa_click_infl_map = self.world_model.jepa_sidecar.compute_slot_click_influence(
                        nope_frame, state_hash=state_hash, copy=False
                    )
                has_inter_loci = bool(self.world_model.interactive_loci)
                # Local Neighborhood Groupoid D_4 Click-Orbit Quotient (arXiv:2609.13035):
                # Post-stall exploration ordering: once a level shows sustained stagnation,
                # prioritize 1 representative per unprobed D_4 5x5 local-patch equivalence class
                # first without perturbing early salience-guided click exploration!
                use_d4_orbit_quotient = (
                    (nope_frame is not None)
                    and (len(cands_list) >= 6)
                    and (self.level_step_count >= 220 or self.steps_since_progress >= 24)
                )
                tried_d4_orbits: Set[Tuple[int, ...]] = set()
                seen_untried_d4_orbits: Set[Tuple[int, ...]] = set()
                if use_d4_orbit_quotient and nope_frame is not None:
                    for ta in tried_at_state | dead_at_state:
                        if isinstance(ta, tuple) and len(ta) == 3 and int(ta[0]) == 6:
                            tried_d4_orbits.add(
                                self.world_model.compute_d4_local_patch_orbit(
                                    nope_frame, int(ta[1]), int(ta[2]), radius=2
                                )
                            )
                for cand in cands_list:
                    if has_inter_loci:
                        cx, cy = self.world_model.canonicalize_click_xy(
                            int(cand["x"]), int(cand["y"]), frame_2d=frame_2d
                        )
                    else:
                        cx, cy = int(cand["x"]), int(cand["y"])
                    act_key: ActionKey = (6, cx, cy)
                    if act_key in tried_at_state or act_key in dead_at_state:
                        continue
                    if self.world_model.is_click_locally_inert(
                        frame_2d, cx, cy, tier=tier, nope_frame=nope_frame
                    ):
                        continue
                    if self.world_model.is_click_locally_lethal(
                        frame_2d, cx, cy, tier=tier, nope_frame=nope_frame
                    ):
                        continue
                    if tier == 1 and self.world_model.is_driven_passive_register(
                        cx, cy, candidate_info=cand
                    ):
                        continue
                    sc = self.world_model.score_action_candidate(
                        state_hash,
                        act_key,
                        triad_priors,
                        candidate_info=cand,
                        last_action_key=self.prev_action_key,
                        consecutive_same_action=self.consecutive_same_action,
                        _prechecked_click=(tier == 1),
                        _nope_frame=nope_frame,
                        _jepa_active=_jepa_active,
                        _jepa_click_infl=jepa_click_infl_map,
                    )
                    if (
                        use_d4_orbit_quotient
                        and nope_frame is not None
                        and sc > -30.0
                        and (cx, cy) not in self.world_model.interactive_loci
                    ):
                        orb_sig = self.world_model.compute_d4_local_patch_orbit(
                            nope_frame, cx, cy, radius=2
                        )
                        if orb_sig not in tried_d4_orbits and orb_sig not in seen_untried_d4_orbits:
                            seen_untried_d4_orbits.add(orb_sig)
                            sc += 0.04
                    if tier >= 2 and sc <= -30.0:
                        # In Tier 2, allow probing once-inert targets (e.g. tool-activated targets)
                        sc = 0.25 * float(cand.get("salience", 1.0))
                    scored.append((sc, act_key, cand))

        scored.sort(key=lambda item: item[0], reverse=True)
        if (
            (
                self.enable_v05_stall_solver
                or self.enable_v06_macro_causal
                or self.enable_v07_falsification_click
            )
            and getattr(self, "v05_stall_active", False)
            and _jepa_active
            and tier == 1
            and scored
            and self.v05_action_pruner is not None
        ):
            nope_v5 = self.world_model.get_nope_frame(state_hash)
            init_h_v5 = self.world_model.initial_state_hash
            legal_aks_v5 = [it[1] for it in scored]
            click_flood = self.v05_action_pruner.is_click_flooding(avail_set)
            if click_flood:
                self.v05_click_flood_gates += 1
            prior_win_types = (
                self.v05_goal_distiller.prior_winning_action_types
                if self.v05_goal_distiller is not None
                else set()
            )
            v06_subgoal_h: Optional[Any] = None
            v06_click_bbox: Optional[Tuple[int, int, int, int]] = None
            v06_target_slots: Optional[List[int]] = None
            if (
                self.enable_v06_macro_causal
                and self.v06_subgoal_stack is not None
                and self.v06_subgoal_stack.is_active
            ):
                ego_c_t1 = (
                    self.world_model.relational_dreamer.ego_colors
                    if hasattr(self.world_model, "relational_dreamer")
                    else None
                )
                v06_subgoal_h = self.v06_subgoal_stack.compile_subgoal_heuristic(
                    ego_colors=ego_c_t1
                )
                v06_click_bbox = self.v06_subgoal_stack.active_click_target_bbox()
                sg_sid = self.v06_subgoal_stack.active_target_slot_id()
                if sg_sid is not None:
                    v06_target_slots = [int(sg_sid)]
            cur_h_v5: Optional[float] = None
            if nope_v5 is not None:
                if v06_subgoal_h is not None:
                    try:
                        val_sg = float(v06_subgoal_h(nope_v5))
                        if math.isfinite(val_sg) and val_sg >= 0.0:
                            cur_h_v5 = val_sg
                    except (ValueError, TypeError, RuntimeError):
                        cur_h_v5 = None
                elif self.v05_beam_planner is not None:
                    cur_h_v5 = self._eval_v05_fused_h(
                        nope_v5,
                        state_hash=state_hash,
                        observe=True,
                        allow_vlm=not bool(
                            self.enable_v07_falsification_click and self._v07_flat_h_vlm_disarmed
                        ),
                    )
            is_pure_click_v5 = (6 in avail_set) and not any(a in avail_set for a in (1, 2, 3, 4, 5))
            focus_confirmed_loci = (
                is_pure_click_v5
                and len(self.world_model.interactive_loci) >= 4
                and self.v05_action_pruner.tries_by_type.get(6, 0) >= 40
            )
            jepa_sc_t1 = (
                getattr(self.world_model, "jepa_sidecar", None)
                if self.enable_v06_macro_causal
                else None
            )
            jepa_fallback_calls_here = 0
            adjusted: List[Tuple[float, ActionKey, Optional[Dict[str, Any]]]] = []
            for sc_v, ak_v, info_v in scored:
                bonus_v = 0.0
                is_clk_v = isinstance(ak_v, tuple) and len(ak_v) == 3 and int(ak_v[0]) == 6
                aid_v = int(ak_v[0]) if isinstance(ak_v, tuple) else int(ak_v)
                if click_flood and not is_clk_v and aid_v in (1, 2, 3, 4, 5):
                    if aid_v in prior_win_types:
                        bonus_v += 3.50
                    elif self.v05_action_pruner.get_novelty_yield(aid_v) >= 0.25:
                        bonus_v += 2.25
                if focus_confirmed_loci and is_clk_v:
                    lxy = (int(ak_v[1]), int(ak_v[2]))
                    if lxy in self.world_model.interactive_loci:
                        bonus_v += 1.50
                    st_loc = self._v05_goal_gain_by_locus.get(lxy)
                    if st_loc is not None and st_loc[0] >= 1.0:
                        bonus_v += float(np.clip(12.0 * (st_loc[1] / st_loc[0]), -2.0, 3.0))
                if v06_click_bbox is not None and is_clk_v:
                    cx_sg, cy_sg = int(ak_v[1]), int(ak_v[2])
                    if (
                        (v06_click_bbox[0] - 1) <= cy_sg <= (v06_click_bbox[2] + 1)
                        and (v06_click_bbox[1] - 1) <= cx_sg <= (v06_click_bbox[3] + 1)
                    ):
                        bonus_v += 2.50
                # Empirical goal-progress posterior (works on ALL click & discrete puzzles!)
                st_act_v = self._v05_goal_gain_by_act.get(aid_v)
                if st_act_v is not None and st_act_v[0] >= 2.0:
                    mean_dh_a = st_act_v[1] / st_act_v[0]
                    bonus_v += float(np.clip(4.0 * mean_dh_a, -0.75, 1.50))
                if is_clk_v and info_v is not None:
                    bh_v, bw_v = self.world_model._extract_bbox_hw(info_v)
                    col_v = int(info_v.get("color", 0))
                    st_m_v = self._v05_goal_gain_by_morph.get((col_v, min(bh_v, bw_v), max(bh_v, bw_v)))
                    if st_m_v is not None and st_m_v[0] >= 1.0:
                        mean_dh_m = st_m_v[1] / st_m_v[0]
                        bonus_v += float(np.clip(8.0 * mean_dh_m, -1.50, 2.50))
                if self.v05_prefix_tabu is not None:
                    tp_v = self.v05_prefix_tabu.get_tabu_penalty(
                        state_hash, ak_v, init_hash=init_h_v5, legal_actions_at_state=legal_aks_v5
                    )
                    if tp_v > 0.0:
                        bonus_v -= tp_v
                        self.v05_tabu_penalties_applied += 1
                if (cur_h_v5 is not None or jepa_sc_t1 is not None) and self.v05_beam_planner is not None:
                    pred_v = self.world_model.predict_action_outcome(
                        frame_2d, ak_v, candidate_info=info_v
                    )
                    if (
                        pred_v is None
                        and self.enable_v07_falsification_click
                        and self.v07_click_dreamer is not None
                        and is_clk_v
                        and nope_v5 is not None
                    ):
                        pred_v = self.v07_click_dreamer.predict_click(
                            nope_v5, int(ak_v[1]), int(ak_v[2])
                        )
                        if pred_v is not None:
                            self.v07_click_law_predictions_used += 1
                    if pred_v is not None and cur_h_v5 is not None:
                        if v06_subgoal_h is not None:
                            try:
                                nh_v: Optional[float] = float(v06_subgoal_h(pred_v))
                                if not (math.isfinite(nh_v) and nh_v >= 0.0):
                                    nh_v = None
                            except (ValueError, TypeError, RuntimeError):
                                nh_v = None
                        else:
                            nh_v = self._eval_v05_fused_h(
                                pred_v,
                                observe=not bool(self.enable_v07_falsification_click),
                                allow_vlm=not bool(
                                    self.enable_v07_falsification_click
                                    and self._v07_flat_h_vlm_disarmed
                                ),
                            )
                        if nh_v is not None and nh_v < cur_h_v5:
                            bonus_v += 8.00 * (cur_h_v5 - nh_v)
                    elif (
                        pred_v is None
                        and self.enable_v06_macro_causal
                        and jepa_sc_t1 is not None
                        and nope_v5 is not None
                        and jepa_fallback_calls_here < 4
                        and self._v06_level_jepa_rollouts < 128
                    ):
                        jepa_fallback_calls_here += 1
                        self._v06_level_jepa_rollouts += 1
                        if hasattr(jepa_sc_t1, "score_target_slot_rollout"):
                            j_sc_t1 = float(
                                jepa_sc_t1.score_target_slot_rollout(
                                    nope_v5,
                                    [ak_v],
                                    target_slot_ids=v06_target_slots,
                                    state_hash=state_hash,
                                )
                            )
                        else:
                            j_sc_t1 = float(
                                self.v05_beam_planner.score_jepa_rollout_lookahead(
                                    nope_v5,
                                    ak_v,
                                    jepa_sc_t1,
                                    horizon=4,
                                    state_hash=state_hash,
                                )
                            )
                        if math.isfinite(j_sc_t1) and j_sc_t1 > 0.0:
                            bonus_v += float(min(0.65, 0.65 * j_sc_t1))
                            self.v06_jepa_rollout_fallbacks_used += 1
                adjusted.append((sc_v + bonus_v, ak_v, info_v))
            adjusted.sort(key=lambda item: item[0], reverse=True)
            if nope_v5 is not None and len(adjusted) > 12:
                adjusted = self.v05_action_pruner.prune_candidates(
                    nope_v5,
                    adjusted,
                    max_per_class=2,
                    preserve_loci=self.world_model.interactive_loci,
                )
            scored = adjusted
        return scored

    def _record_chosen_action(
        self,
        frame_2d: np.ndarray,
        cur_hash: str,
        chosen_act: ActionKey,
        chosen_info: Optional[Dict[str, Any]],
    ) -> None:
        if chosen_act == self.prev_action_key:
            self.consecutive_same_action += 1
        else:
            self.consecutive_same_action = 1
        self.prev_frame_2d = frame_2d.copy()
        self.prev_state_hash = cur_hash
        self.prev_action_key = chosen_act
        self.prev_candidate_info = chosen_info
        self.step_count += 1
        self.level_step_count += 1

    def _build_game_action(
        self,
        action_key: ActionKey,
        schedule: DarkSnailSchedule,
        mode_desc: str,
    ) -> Any:
        GameAction, _ = _resolve_arcengine_types()

        if isinstance(action_key, tuple) and len(action_key) == 3 and action_key[0] == 6:
            act = GameAction.from_id(6)
            act.set_data({"x": int(action_key[1]), "y": int(action_key[2])})
        else:
            act_id = int(action_key[0]) if isinstance(action_key, tuple) else int(action_key)
            act = GameAction.from_id(act_id)

        amyg = self.last_amygdala_state or {}
        cas = self.last_cascade_diagnostics or {}
        act.reasoning = {
            "agent": "darksnail_v2_arc3",
            "mode": mode_desc,
            "regime": schedule.regime,
            "turbulence_index": round(float(schedule.turbulence_index), 4),
            "unroll_steps": int(schedule.unroll_steps),
            "zeno_flux": round(float(self.episodic_shell.last_zeno_flux), 4),
            "clock_pixels_masked": int(
                self.world_model.splitter.clock_mask.sum()
                if self.world_model.splitter.clock_mask is not None
                else 0
            ),
            "remote_actuators_count": len(self.world_model.remote_actuators),
            "amygdala_valence": amyg.get("valence", 0.0),
            "amygdala_uncertainty": amyg.get("uncertainty", 0.0),
            "amygdala_urgency": amyg.get("urgency", 0.0),
            "callosal_gamma_E": amyg.get("gamma_E", 1.0),
            "callosal_gamma_I": amyg.get("gamma_I", 0.5),
            "hrm_steps_taken": cas.get("hrm_steps_taken", 1),
            "gemma4_calls_made": self.gemma4_calls_made,
            "tropical_rules_induced": (
                self.world_model.tropical_sheaf.num_rules_induced
                if hasattr(self.world_model, "tropical_sheaf")
                else 0
            ),
            "fsa_latch_states_discovered": (
                self.world_model.tropical_sheaf.num_latch_states
                if hasattr(self.world_model, "tropical_sheaf")
                else 0
            ),
        }
        return act

    def choose_action(self, frames: Sequence[Any], latest_frame: Any) -> Any:
        """
        Selects the next `GameAction` given the trajectory `frames` and current `latest_frame`.
        Strictly zero-leakage and 100% game-agnostic.
        """
        GameAction, GameState = _resolve_arcengine_types()

        game_id = getattr(latest_frame, "game_id", None)
        if game_id is not None and game_id != self.current_game_id:
            self.reset_agent_state(current_game_id=game_id)

        state = getattr(latest_frame, "state", GameState.NOT_FINISHED)
        levels_completed = int(getattr(latest_frame, "levels_completed", 0))

        # Case 4: Immediate RESET on NOT_PLAYED or GAME_OVER
        if state == GameState.NOT_PLAYED or str(state) in ("GameState.NOT_PLAYED", "NOT_PLAYED"):
            act = GameAction.RESET
            act.reasoning = {"agent": "darksnail_v2_arc3", "mode": "initial_reset"}
            return act

        frame_2d = _frame_to_2d_numpy(latest_frame)
        subframes = _extract_subframes_2d(latest_frame)

        if state == GameState.GAME_OVER or str(state) in ("GameState.GAME_OVER", "GAME_OVER"):
            if self.prev_frame_2d is not None and self.prev_action_key is not None:
                splitter = self.world_model.splitter
                clock_px = int(splitter.clock_mask.sum()) if splitter.clock_mask is not None else 0
                is_timer_expiry = False
                if (
                    clock_px >= 12
                    and splitter.initial_frame is not None
                    and splitter.clock_mask is not None
                ):
                    prev_clock_match = int(
                        np.sum((self.prev_frame_2d == splitter.initial_frame) & splitter.clock_mask)
                    )
                    if prev_clock_match <= clock_px // 3:
                        is_timer_expiry = True

                if not is_timer_expiry:
                    self.world_model.record_transition(
                        self.prev_frame_2d,
                        frame_2d,
                        self.prev_action_key,
                        subframes=subframes,
                        level_up=False,
                        is_game_over=True,
                        candidate_info=self.prev_candidate_info,
                    )
            self.prev_state_hash = None
            self.prev_action_key = None
            self.prev_candidate_info = None
            self.consecutive_same_action = 0
            self.scc_stagnation_steps = 0
            self.planned_bfs_queue.clear()
            self.planned_action_sequence.clear()
            self.se2_plan_attempted_states.clear()
            self.se2_exhausted_states.clear()
            self.se2_failed_plan_count = 0
            if hasattr(self.world_model, "relational_dreamer"):
                self.world_model.relational_dreamer.reset(preserve_kinematics=True, is_level_reset=True)
            self._apply_jepa_reset_attribution(reason="game_over_fork", apply_penalties=False)
            self._record_v05_reset(
                reason="game_over",
                avail=list(getattr(latest_frame, "available_actions", [1, 2, 3, 4, 5, 6])),
            )
            self._reset_v06_episode_state()
            if self.system2_bridge is not None:
                try:
                    self.system2_bridge.consolidate_on_reset(n_steps=10)
                except (AttributeError, ValueError, TypeError, RuntimeError):
                    pass
            act = GameAction.RESET
            act.reasoning = {"agent": "darksnail_v2_arc3", "mode": "game_over_recovery_reset"}
            return act

        level_up = levels_completed > self.current_level
        _real_nonreset_nonwin_step_v07 = False
        _v07_deferred_goal_ctx: Optional[
            Tuple[Optional[float], Optional[float], ActionKey, Optional[Dict[str, Any]]]
        ] = None
        if level_up:
            prev_win_frame_lv: Optional[np.ndarray] = None
            prev_init_frame_lv: Optional[np.ndarray] = None
            prev_ego_colors_lv: Optional[Any] = None
            prev_moved_colors_lv: Optional[Set[int]] = (
                set(self._v06_moved_colors) if getattr(self, "_v06_moved_colors", None) else None
            )
            if self.prev_frame_2d is not None and self.prev_action_key is not None:
                if len(subframes) >= 2:
                    win_frame_2d = subframes[-2]
                else:
                    pred_win = self.world_model.predict_action_outcome(
                        self.prev_frame_2d,
                        self.prev_action_key,
                        candidate_info=self.prev_candidate_info,
                    )
                    win_frame_2d = pred_win if pred_win is not None else self.prev_frame_2d
                self.world_model.distill_level_win(win_frame_2d)
                init_h_w = self.world_model.initial_state_hash
                f_init_w = (
                    self.world_model.get_nope_frame(init_h_w)
                    if (init_h_w is not None and init_h_w in self.world_model.state_frames)
                    else self.world_model.splitter.project_nope(self.prev_frame_2d)
                )
                f_win_w = self.world_model.splitter.project_nope(win_frame_2d)
                ego_c_w = (
                    self.world_model.relational_dreamer.ego_colors
                    if hasattr(self.world_model, "relational_dreamer")
                    else None
                )
                prev_init_frame_lv = f_init_w
                prev_win_frame_lv = f_win_w
                prev_ego_colors_lv = ego_c_w
                if getattr(self, "v05_goal_distiller", None) is not None:
                    f_bef_w = self.world_model.splitter.project_nope(self.prev_frame_2d)
                    self.v05_goal_distiller.record_level_win(
                        f_init_w,
                        f_bef_w,
                        self.prev_action_key,
                        f_win_w,
                        level_idx=self.current_level,
                        ego_colors=ego_c_w,
                    )
                self.world_model.record_transition(
                    self.prev_frame_2d,
                    frame_2d,
                    self.prev_action_key,
                    subframes=subframes,
                    level_up=True,
                    is_game_over=False,
                    candidate_info=self.prev_candidate_info,
                )
            self._on_level_advance(
                levels_completed,
                frame_2d,
                prev_win_frame=prev_win_frame_lv,
                ego_colors=prev_ego_colors_lv,
                prev_init_frame=prev_init_frame_lv,
                moved_colors=prev_moved_colors_lv,
            )
        elif self.prev_frame_2d is not None and self.prev_action_key is not None:
            prev_known_cnt = len(self.world_model.state_frames)
            pred_expected = (
                self.world_model.predict_action_outcome(
                    self.prev_frame_2d,
                    self.prev_action_key,
                    candidate_info=self.prev_candidate_info,
                )
                if self.system2_bridge is not None
                else None
            )
            rec = self.world_model.record_transition(
                self.prev_frame_2d,
                frame_2d,
                self.prev_action_key,
                subframes=subframes,
                level_up=False,
                is_game_over=False,
                candidate_info=self.prev_candidate_info,
            )
            if pred_expected is not None:
                actual_nope = self.world_model.splitter.project_nope(frame_2d)
                if pred_expected.shape == actual_nope.shape:
                    pe_val = float(np.mean(pred_expected != actual_nope))
                    self._opine_pred_error = 0.5 * self._opine_pred_error + 0.5 * pe_val
                    if pe_val > 0.01:
                        self._opine_surprise_count += 1
            if rec.is_phase_reset:
                self.planned_bfs_queue.clear()
                self.planned_action_sequence.clear()
                self.scc_stagnation_steps = 0
            is_new_discovered = len(self.world_model.state_frames) > prev_known_cnt
            if rec.is_self_loop:
                self.planned_action_sequence.clear()
                self.consecutive_no_progress += 1
                self.steps_since_progress += 1
            else:
                self.consecutive_no_progress = 0
                if is_new_discovered:
                    self.steps_since_progress = 0
                else:
                    self.steps_since_progress += 1
            if (
                self.enable_v05_stall_solver
                or self.enable_vlm_goal_dsl
                or self.enable_v06_macro_causal
                or self.enable_v07_falsification_click
                or self.enable_v08_best_of_k_click
            ) and not rec.is_phase_reset:
                if self.enable_v07_falsification_click:
                    _real_nonreset_nonwin_step_v07 = True
                    self._v07_novelty_window.append(int(is_new_discovered))
                if (
                    (self.enable_v07_falsification_click or self.enable_v08_best_of_k_click)
                    and self.v07_click_dreamer is not None
                    and isinstance(self.prev_action_key, tuple)
                    and len(self.prev_action_key) == 3
                    and int(self.prev_action_key[0]) == 6
                ):
                    clk_mask_v08 = self.world_model.splitter.clock_mask
                    if self.enable_v08_best_of_k_click and hasattr(
                        self.v07_click_dreamer, "sync_clock_mask"
                    ):
                        self.v07_click_dreamer.sync_clock_mask(clk_mask_v08)
                    np_p_clk = (
                        self.world_model.get_nope_frame(self.prev_state_hash)
                        if self.prev_state_hash is not None
                        else self.world_model.splitter.project_nope(self.prev_frame_2d)
                    )
                    np_n_clk = self.world_model.splitter.project_nope(frame_2d)
                    if np_p_clk is not None and np_n_clk is not None:
                        if self.enable_v08_best_of_k_click:
                            try:
                                self.v07_click_dreamer.observe_click(
                                    np_p_clk,
                                    int(self.prev_action_key[1]),
                                    int(self.prev_action_key[2]),
                                    np_n_clk,
                                    raw_before=self.prev_frame_2d,
                                    raw_after=frame_2d,
                                    clock_mask=clk_mask_v08,
                                )
                            except TypeError:
                                self.v07_click_dreamer.observe_click(
                                    np_p_clk,
                                    int(self.prev_action_key[1]),
                                    int(self.prev_action_key[2]),
                                    np_n_clk,
                                )
                        else:
                            self.v07_click_dreamer.observe_click(
                                np_p_clk,
                                int(self.prev_action_key[1]),
                                int(self.prev_action_key[2]),
                                np_n_clk,
                            )
                if self.enable_v06_macro_causal or self.enable_vlm_goal_dsl:
                    self._v06_non_reset_transitions_on_level += 1
                    if not rec.is_self_loop and self.prev_state_hash is not None:
                        np_p_mc = self.world_model.get_nope_frame(self.prev_state_hash)
                        np_n_mc = self.world_model.splitter.project_nope(frame_2d)
                        if np_p_mc is not None and np_p_mc.shape == np_n_mc.shape:
                            diff_mc = np_p_mc != np_n_mc
                            if bool(np.any(diff_mc)):
                                vals_mc, cnts_mc = np.unique(np_p_mc, return_counts=True)
                                bg_mc = int(vals_mc[int(np.argmax(cnts_mc))])
                                for c_mv in np.unique(np_p_mc[diff_mc]):
                                    if int(c_mv) != bg_mc:
                                        self._v06_moved_colors.add(int(c_mv))
                                for c_mv in np.unique(np_n_mc[diff_mc]):
                                    if int(c_mv) != bg_mc:
                                        self._v06_moved_colors.add(int(c_mv))
                if self.v05_prefix_tabu is not None and self.prev_state_hash is not None:
                    self.v05_prefix_tabu.record_step(
                        self.prev_state_hash,
                        self.prev_action_key,
                        rec.next_state_hash,
                        is_new_state=is_new_discovered,
                    )
                if self.v05_action_pruner is not None:
                    self.v05_action_pruner.record_outcome(
                        self.prev_action_key, is_new_state=is_new_discovered
                    )
                # Update empirical goal-progress posterior per action type & click morphology!
                # When `enable_v07_falsification_click=True`, evaluate `(hp, hn)` here but defer
                # committing `_v05_best_h_seen`, `_v05_steps_since_best_h`, and `_v05_goal_gain_*`
                # until AFTER Pillar-1 mirage detection (`[P1-1]`) so mirage visits never poison
                # `_v05_best_h_seen`, `_v05_steps_since_best_h`, or fused-mirage `dh`.
                if (
                    self.v05_beam_planner is not None
                    and self.prev_state_hash is not None
                    and (
                        (self.v05_goal_distiller is not None and self.v05_goal_distiller.num_predicates > 0)
                        or self.v05_vlm_goal_heuristic is not None
                    )
                ):
                    np_prev_g = self.world_model.get_nope_frame(self.prev_state_hash)
                    np_next_g = self.world_model.splitter.project_nope(frame_2d)
                    if np_prev_g is not None:
                        hp = self._eval_v05_fused_h(
                            np_prev_g,
                            state_hash=self.prev_state_hash,
                            observe=True,
                        )
                        hn = self._eval_v05_fused_h(
                            np_next_g,
                            state_hash=rec.next_state_hash,
                            observe=True,
                        )
                        if self.enable_v07_falsification_click:
                            _v07_deferred_goal_ctx = (
                                hp,
                                hn,
                                self.prev_action_key,
                                self.prev_candidate_info,
                            )
                        elif hp is not None and hn is not None:
                            dh = float(hp - hn)  # positive = moved closer to goal!
                            if hn < self._v05_best_h_seen - 1e-4:
                                self._v05_best_h_seen = float(hn)
                                self._v05_steps_since_best_h = 0
                            else:
                                self._v05_steps_since_best_h += 1
                            aid_g = (
                                int(self.prev_action_key[0])
                                if isinstance(self.prev_action_key, tuple)
                                else int(self.prev_action_key)
                            )
                            st_a = self._v05_goal_gain_by_act.setdefault(aid_g, [0.0, 0.0])
                            st_a[0] += 1.0
                            st_a[1] += dh
                            if isinstance(self.prev_action_key, tuple) and len(self.prev_action_key) == 3:
                                lxy_g = (int(self.prev_action_key[1]), int(self.prev_action_key[2]))
                                st_lg = self._v05_goal_gain_by_locus.setdefault(lxy_g, [0.0, 0.0])
                                st_lg[0] += 1.0
                                st_lg[1] += dh
                                if self.prev_candidate_info is not None:
                                    bh_g, bw_g = self.world_model._extract_bbox_hw(self.prev_candidate_info)
                                    col_g = int(self.prev_candidate_info.get("color", 0))
                                    mkey = (col_g, min(bh_g, bw_g), max(bh_g, bw_g))
                                    st_m = self._v05_goal_gain_by_morph.setdefault(mkey, [0.0, 0.0])
                                    st_m[0] += 1.0
                                    st_m[1] += dh

        cur_hash = self.world_model.register_state(frame_2d, step_idx=self.level_step_count)
        if (
            (
                self.enable_v05_stall_solver
                or self.enable_vlm_goal_dsl
                or self.enable_v06_macro_causal
                or self.enable_v07_falsification_click
            )
            and self.v05_goal_distiller is not None
            and self.v05_goal_distiller._level_init_summary is None
            and cur_hash == self.world_model.initial_state_hash
        ):
            self.v05_goal_distiller.reset_level_reference(self.world_model.get_nope_frame(cur_hash))
        self.recent_state_hashes.append(cur_hash)
        avail = list(getattr(latest_frame, "available_actions", [1, 2, 3, 4, 5, 6]))
        if not avail:
            avail = [1, 2, 3, 4, 5, 6]
        if self.enable_v06_macro_causal:
            self._maybe_revalidate_v06_carried_goals(cur_hash, frame_2d)
            self._record_v06_saturation_step(cur_hash)
        if (
            self.enable_v05_stall_solver
            or self.enable_v06_macro_causal
            or self.enable_v07_falsification_click
        ):
            self._update_v05_stall_state(avail)

        mirage_strike_just_fired = False
        cur_nope_m: Optional[np.ndarray] = None
        ego_c_m: Optional[Any] = None
        if (
            self.enable_v07_falsification_click
            and _real_nonreset_nonwin_step_v07
            and getattr(self, "v05_stall_active", False)
        ):
            cur_latch_sig_m = self._get_current_latch_sig()
            cur_nope_m = self.world_model.get_nope_frame(cur_hash)
            ego_c_m = (
                self.world_model.relational_dreamer.ego_colors
                if hasattr(self.world_model, "relational_dreamer")
                else None
            )
            moved_c_m = self._v06_moved_colors or None
            if (
                cur_nope_m is not None
                and self.v05_goal_distiller is not None
                and hasattr(self.v05_goal_distiller, "record_mirage_state")
            ):
                struck_idxs = self.v05_goal_distiller.record_mirage_state(
                    cur_hash,
                    cur_latch_sig_m,
                    cur_nope_m,
                    ego_colors=ego_c_m,
                    moved_colors=moved_c_m,
                )
                if struck_idxs:
                    mirage_strike_just_fired = True
                    self.v07_mirage_strikes_recorded += len(struck_idxs)
                    self._record_v07_falsified_colors_from_preds(struck_idxs, ego_colors=ego_c_m)
            if cur_nope_m is not None and self.v05_vlm_goal_heuristic is not None:
                vlm_h_m = self.v05_vlm_goal_heuristic
                already_fal_vlm = (
                    bool(vlm_h_m.is_falsified_for_latch(cur_latch_sig_m))
                    if hasattr(vlm_h_m, "is_falsified_for_latch")
                    else False
                )
                if not already_fal_vlm:
                    try:
                        if hasattr(vlm_h_m, "eval_for_latch"):
                            h_vlm_raw = float(vlm_h_m.eval_for_latch(cur_nope_m, cur_latch_sig_m))
                        else:
                            h_vlm_raw = float(vlm_h_m(cur_nope_m))
                    except (ValueError, TypeError, RuntimeError, ArithmeticError):
                        h_vlm_raw = 1.0
                    if math.isfinite(h_vlm_raw) and h_vlm_raw <= 0.02:
                        if hasattr(vlm_h_m, "mark_vlm_goal_falsified"):
                            vlm_h_m.mark_vlm_goal_falsified(cur_latch_sig_m)
                        if self.v05_goal_distiller is not None and hasattr(
                            self.v05_goal_distiller, "falsified_mirage_states"
                        ):
                            self.v05_goal_distiller.falsified_mirage_states.add(str(cur_hash))
                        for r_sig in self._extract_v07_vlm_rule_signatures():
                            if r_sig not in self._v07_falsified_vlm_rules:
                                self._v07_falsified_vlm_rules.append(r_sig)
                        vlm_sig_items = list(getattr(vlm_h_m, "rule_signatures", ()) or ())
                        if not vlm_sig_items:
                            vlm_sig_items = list(getattr(vlm_h_m, "rules", ()) or ()) or list(
                                self._extract_v07_vlm_rule_signatures()
                            )
                        for sig_item in vlm_sig_items:
                            sig_key = (
                                str(sig_item.signature())
                                if hasattr(sig_item, "signature") and callable(sig_item.signature)
                                else str(sig_item)
                            )
                            self._v07_falsified_vlm_rule_latches.add((sig_key, str(cur_latch_sig_m)))
                            if self.system2_bridge is not None and hasattr(
                                self.system2_bridge, "record_falsified_goal_rule_latch"
                            ):
                                self.system2_bridge.record_falsified_goal_rule_latch(
                                    sig_item, cur_latch_sig_m
                                )
                        ego_set_vlm = {int(c) for c in ego_c_m} if ego_c_m is not None else set()
                        for r_obj in getattr(vlm_h_m, "rules", ()) or ():
                            r_params = getattr(r_obj, "params", None)
                            if isinstance(r_params, dict):
                                for k_c in ("color", "color_a", "color_b", "first_color", "then_color"):
                                    v_c = r_params.get(k_c)
                                    if isinstance(v_c, (int, np.integer)) and 0 <= int(v_c) <= 15:
                                        if int(v_c) not in ego_set_vlm:
                                            self._v07_falsified_target_colors.add(int(v_c))
                        mirage_strike_just_fired = True
                        self._v07_mirage_vlm_requery_pending = True
                        self.v07_mirage_strikes_recorded += 1

        # Deferred v0.7 empirical goal-progress commit (`[P1-1]`): runs AFTER Pillar-1 mirage
        # detection and NEVER latches `_v05_best_h_seen` or resets `_v05_steps_since_best_h` on
        # a mirage strike or fused-goal mirage state (`hn <= 0.02`); skips positive `dh` credit
        # whenever a fused-goal mirage (`hn <= 0.02`) or VLM mirage occurred!
        if self.enable_v07_falsification_click and _v07_deferred_goal_ctx is not None:
            hp, hn, prev_ak_g, prev_info_g = _v07_deferred_goal_ctx
            cur_in_mirages_v07 = bool(
                self.v05_goal_distiller is not None
                and str(cur_hash) in getattr(self.v05_goal_distiller, "falsified_mirage_states", ())
            )
            if hp is not None and hn is not None:
                dh = float(hp - hn)
                is_mirage_cur_v07 = bool(
                    mirage_strike_just_fired or (cur_in_mirages_v07 and hn <= 0.02)
                )
                is_fused_mirage_v07 = bool(
                    (mirage_strike_just_fired and (hn <= 0.02 or self._v07_mirage_vlm_requery_pending))
                    or (cur_in_mirages_v07 and hn <= 0.02)
                )
                if is_mirage_cur_v07:
                    self._v05_steps_since_best_h += 1
                elif hn < self._v05_best_h_seen - 1e-4:
                    self._v05_best_h_seen = float(hn)
                    self._v05_steps_since_best_h = 0
                else:
                    self._v05_steps_since_best_h += 1
                if (not is_fused_mirage_v07) or dh <= 0.0:
                    aid_g = (
                        int(prev_ak_g[0])
                        if isinstance(prev_ak_g, tuple)
                        else int(prev_ak_g)
                    )
                    st_a = self._v05_goal_gain_by_act.setdefault(aid_g, [0.0, 0.0])
                    st_a[0] += 1.0
                    st_a[1] += dh
                    if isinstance(prev_ak_g, tuple) and len(prev_ak_g) == 3:
                        lxy_g = (int(prev_ak_g[1]), int(prev_ak_g[2]))
                        st_lg = self._v05_goal_gain_by_locus.setdefault(lxy_g, [0.0, 0.0])
                        st_lg[0] += 1.0
                        st_lg[1] += dh
                        if prev_info_g is not None:
                            bh_g, bw_g = self.world_model._extract_bbox_hw(prev_info_g)
                            col_g = int(prev_info_g.get("color", 0))
                            mkey = (col_g, min(bh_g, bw_g), max(bh_g, bw_g))
                            st_m = self._v05_goal_gain_by_morph.setdefault(mkey, [0.0, 0.0])
                            st_m[0] += 1.0
                            st_m[1] += dh
            if not self.v05_stall_active:
                self._update_v05_stall_state(avail)

        if self.enable_v07_falsification_click and mirage_strike_just_fired:
            self._v05_beam_attempted_states.clear()
            v07_deep_mirage_plateau = bool(
                self.level_step_count >= 180
                and self._v05_steps_since_best_h >= 64
                and self.v06_subgoal_stack is not None
                and self.v06_subgoal_stack.subgoals_pushed < 2
                and len(self._v07_novelty_window) >= 64
                and sum(self._v07_novelty_window) <= 16
            )
            if (
                v07_deep_mirage_plateau
                and self.v06_subgoal_stack is not None
                and not self.v06_subgoal_stack.is_active
                and cur_nope_m is not None
                and getattr(self.world_model, "jepa_sidecar", None) is not None
            ):
                tgt_c_m = self._collect_v06_target_colors(cur_nope_m, ego_colors=ego_c_m)
                wall_c_m = self._get_v06_wall_colors(cur_nope_m, ego_colors=ego_c_m)
                is_pc_m = (6 in avail) and not any(int(a) in (1, 2, 3, 4, 5) for a in avail)
                pushed_m = self.v06_subgoal_stack.maybe_synthesize_on_plateau(
                    cur_nope_m,
                    tgt_c_m,
                    self.world_model.jepa_sidecar,
                    ego_colors=ego_c_m,
                    wall_colors=wall_c_m,
                    is_pure_click=is_pc_m,
                    step_idx=self.level_step_count,
                    state_hash=cur_hash,
                    mirage_triggered=True,
                    falsified_target_colors=(
                        set(self._v07_falsified_target_colors)
                        if self._v07_falsified_target_colors
                        else None
                    ),
                )
                if pushed_m is not None:
                    self.v07_mirage_triggered_subgoals += 1
                    self.planned_action_sequence.clear()
                    self.planned_bfs_queue.clear()
                    self._planned_bfs_mode = "bfs_frontier_navigation"
                    self._v05_beam_attempted_states.clear()
                    self._v06_empty_beam_streak = 0
                    self._v05_steps_since_best_h = 0
        if (
            self.enable_v06_macro_causal
            and self.v05_stall_active
            and self.v06_subgoal_stack is not None
            and self.v06_subgoal_stack.is_active
        ):
            cur_nope_sg_step = self.world_model.get_nope_frame(cur_hash)
            if cur_nope_sg_step is not None:
                ego_c_sg_step = (
                    self.world_model.relational_dreamer.ego_colors
                    if hasattr(self.world_model, "relational_dreamer")
                    else None
                )
                macro_q_active = (
                    bool(self.planned_bfs_queue)
                    and getattr(self, "_planned_bfs_mode", "") == "v06_option_macro"
                )
                macro_diverged = macro_q_active and (self.planned_bfs_queue[0][0] != cur_hash)
                active_macro_advancing = macro_q_active and not macro_diverged
                try:
                    pop_res = self.v06_subgoal_stack.step_and_check_pop(
                        cur_nope_sg_step,
                        getattr(self.world_model, "jepa_sidecar", None),
                        step_idx=self.level_step_count,
                        state_hash=cur_hash,
                        ego_colors=ego_c_sg_step,
                        active_macro_advancing=active_macro_advancing,
                    )
                except TypeError:
                    pop_res = self.v06_subgoal_stack.step_and_check_pop(
                        cur_nope_sg_step,
                        getattr(self.world_model, "jepa_sidecar", None),
                        step_idx=self.level_step_count,
                        state_hash=cur_hash,
                        ego_colors=ego_c_sg_step,
                    )
                if pop_res == "achieved":
                    self.planned_action_sequence.clear()
                    self.planned_bfs_queue.clear()
                    self._planned_bfs_mode = "bfs_frontier_navigation"
                    self._v05_beam_attempted_states.clear()
                    self._v05_steps_since_best_h = 0
                    self._v06_empty_beam_streak = 0
                elif pop_res == "expired":
                    self.planned_action_sequence.clear()
                    self.planned_bfs_queue.clear()
                    self._planned_bfs_mode = "bfs_frontier_navigation"
                    self._v05_beam_attempted_states.clear()
                    self._v06_empty_beam_streak = 0

        prev_act_id = (
            int(self.prev_action_key[0])
            if isinstance(self.prev_action_key, tuple)
            else int(self.prev_action_key or 0)
        )
        prev_xy = (
            (int(self.prev_action_key[1]), int(self.prev_action_key[2]))
            if (isinstance(self.prev_action_key, tuple) and len(self.prev_action_key) == 3)
            else None
        )

        # Fast-path planned BFS queue or planned action sequence before full deliberation
        v07_mirage_requery_due = bool(
            self.enable_v07_falsification_click
            and self._v07_mirage_vlm_requery_pending
            and self._v07_mirage_vlm_requeries_this_level < 1
            and self.gemma4_calls_this_level < self.max_gemma4_calls_per_level
            and self.lh_model is not None
        )
        if self.planned_bfs_queue and not v07_mirage_requery_due:
            if self.planned_bfs_queue[0][0] == cur_hash:
                peek_bfs_act = self.planned_bfs_queue[0][1]
                mode_bfs = getattr(self, "_planned_bfs_mode", "bfs_frontier_navigation")
                chosen_bfs_act: Optional[ActionKey] = None
                # Time-Expanded `(H_nope, t mod P)` Exogenous-Phase Patrol Safety Gate (arXiv:2606.30068):
                # Never blindly step into a moving autonomous patrol along a cached H_nope BFS queue!
                if (
                    isinstance(peek_bfs_act, int)
                    and peek_bfs_act in (1, 2, 3, 4)
                    and self.world_model.splitter.exogenous_patrol_velocities
                    and self.world_model.predict_directional_hazard(frame_2d, peek_bfs_act)
                ):
                    stay_unsafe = self.world_model.predict_stay_hazard(frame_2d)
                    max_wait_allowed = 4
                    if (
                        (
                            self.enable_v05_stall_solver
                            or self.enable_v06_macro_causal
                            or self.enable_v07_falsification_click
                        )
                        and getattr(self, "v05_stall_active", False)
                        and self.v05_prefix_tabu is not None
                    ):
                        rem_pw = self.v05_prefix_tabu.remaining_clock_budget()
                        if rem_pw is not None and len(self.planned_bfs_queue) >= max(1, rem_pw - 1):
                            max_wait_allowed = 0
                        else:
                            max_wait_allowed = 2
                    if not stay_unsafe and self._patrol_wait_streak < max_wait_allowed:
                        # Prefer a safe zero-displacement wait (`self_loop` at `cur_hash`) keeping queue intact!
                        for w_act in self.world_model.self_loops.get(cur_hash, set()):
                            if (
                                isinstance(w_act, int)
                                and w_act in avail
                                and w_act in (1, 2, 3, 4, 5)
                                and not self.world_model.predict_directional_hazard(frame_2d, w_act)
                            ):
                                chosen_bfs_act = w_act
                                mode_bfs = "phase_safe_patrol_wait"
                                self._patrol_wait_streak += 1
                                break
                    if chosen_bfs_act is None:
                        # Otherwise abort unsafe BFS queue and take a safe evasive directional step!
                        self.planned_bfs_queue.clear()
                        self._planned_bfs_mode = "bfs_frontier_navigation"
                        self._patrol_wait_streak = 0
                        go_here = self.world_model.game_over_actions.get(cur_hash, set())
                        ev_cands = [
                            a_e
                            for a_e in (1, 2, 3, 4)
                            if a_e in avail
                            and a_e != peek_bfs_act
                            and a_e not in go_here
                            and not self.world_model.predict_directional_hazard(frame_2d, a_e)
                        ]
                        # Prefer known safe out_edges first
                        out_here = self.world_model.out_edges.get(cur_hash, {})
                        ev_cands.sort(key=lambda a_e: 0 if a_e in out_here else 1)
                        if ev_cands:
                            chosen_bfs_act = ev_cands[0]
                            mode_bfs = "phase_safe_patrol_evade"
                else:
                    _, chosen_bfs_act = self.planned_bfs_queue.popleft()
                    if not self.planned_bfs_queue:
                        self._planned_bfs_mode = "bfs_frontier_navigation"
                    self._patrol_wait_streak = 0

                if chosen_bfs_act is not None:
                    tok = self.episodic_shell.encode_frame_token(
                        frame_2d,
                        prev_frame_2d=self.prev_frame_2d,
                        action_id=prev_act_id,
                        click_xy=prev_xy,
                    )
                    self.episodic_shell._history_tokens.append(tok.detach())
                    if len(self.episodic_shell._history_tokens) > self.episodic_shell.max_history:
                        self.episodic_shell._history_tokens = self.episodic_shell._history_tokens[
                            -self.episodic_shell.max_history :
                        ]
                    schedule = self.last_schedule
                    if schedule is None:
                        visit_cnt = self.world_model.state_visit_counts.get(cur_hash, 1)
                        schedule = self.controller(
                            zeno_flux=float(self.episodic_shell.last_zeno_flux),
                            lca_variance=float(self.episodic_shell.last_lca_variance),
                            step0_demo_loss=min(5.0, 1.5 + 0.65 * float(visit_cnt - 1)),
                            step0_grad_norm=1.0 + 0.2 * float(visit_cnt),
                            s1_demo_fit=max(0.05, 1.0 / float(visit_cnt)),
                            test_entropy=0.45,
                            canvas_cells=64 * 64,
                            has_occlusion_tie=(visit_cnt > 1),
                        )
                        self.last_schedule = schedule
                    self._record_chosen_action(frame_2d, cur_hash, chosen_bfs_act, None)
                    return self._build_game_action(
                        chosen_bfs_act, schedule, mode_desc=mode_bfs
                    )
            else:
                self.planned_bfs_queue.clear()
                self._planned_bfs_mode = "bfs_frontier_navigation"
                self._patrol_wait_streak = 0

        if self.planned_action_sequence and not v07_mirage_requery_due:
            next_plan_act = self.planned_action_sequence.popleft()
            tok = self.episodic_shell.encode_frame_token(
                frame_2d,
                prev_frame_2d=self.prev_frame_2d,
                action_id=prev_act_id,
                click_xy=prev_xy,
            )
            self.episodic_shell._history_tokens.append(tok.detach())
            if len(self.episodic_shell._history_tokens) > self.episodic_shell.max_history:
                self.episodic_shell._history_tokens = self.episodic_shell._history_tokens[
                    -self.episodic_shell.max_history :
                ]
            schedule = self.last_schedule
            if schedule is None:
                visit_cnt = self.world_model.state_visit_counts.get(cur_hash, 1)
                schedule = self.controller(
                    zeno_flux=float(self.episodic_shell.last_zeno_flux),
                    lca_variance=float(self.episodic_shell.last_lca_variance),
                    step0_demo_loss=min(5.0, 1.5 + 0.65 * float(visit_cnt - 1)),
                    step0_grad_norm=1.0 + 0.2 * float(visit_cnt),
                    s1_demo_fit=max(0.05, 1.0 / float(visit_cnt)),
                    test_entropy=0.45,
                    canvas_cells=64 * 64,
                    has_occlusion_tie=(visit_cnt > 1),
                )
                self.last_schedule = schedule
            self._record_chosen_action(frame_2d, cur_hash, next_plan_act, None)
            return self._build_game_action(
                next_plan_act, schedule, mode_desc="sheaf_bijection_plan"
            )

        z_H_super, shell_diag = self.episodic_shell(
            frame_2d,
            prev_frame_2d=self.prev_frame_2d,
            action_id=prev_act_id,
            click_xy=prev_xy,
            return_diagnostics=True,
        )
        z_L_tok = self.episodic_shell._history_tokens[-1]

        visit_cnt = self.world_model.state_visit_counts.get(cur_hash, 1)
        init_hash = self.world_model.initial_state_hash
        init_topo = self.world_model.get_topo_potential(init_hash) if init_hash is not None else 0.0
        cur_topo = self.world_model.get_topo_potential(cur_hash)
        topo_delta = cur_topo - init_topo

        splitter = self.world_model.splitter
        clock_depletion = 0.0
        remaining_clock_ticks: Optional[int] = None
        if (
            splitter.clock_mask is not None
            and splitter.initial_frame is not None
            and int(splitter.clock_mask.sum()) > 0
        ):
            clk_total = float(splitter.clock_mask.sum())
            clk_depleted = float(
                np.sum((frame_2d != splitter.initial_frame) & splitter.clock_mask)
            )
            clock_depletion = clk_depleted / clk_total
            delta_dep = clock_depletion - self._last_clock_depletion
            if delta_dep > 1e-6:
                self._clock_depletion_rate = (
                    delta_dep
                    if self._clock_depletion_rate <= 1e-6
                    else 0.7 * self._clock_depletion_rate + 0.3 * delta_dep
                )
            # When clock refills (delta_dep < 0), retain previously estimated depletion rate.
            self._last_clock_depletion = clock_depletion
            if self._clock_depletion_rate > 1e-6:
                rem_ratio = max(0.0, 1.0 - clock_depletion)
                remaining_clock_ticks = max(1, int(math.floor(rem_ratio / self._clock_depletion_rate)))
                if hasattr(self.world_model, "tropical_sheaf"):
                    self.world_model.tropical_sheaf.record_timer_phase(remaining_clock_ticks)

        has_hazard_here = bool(self.world_model.game_over_actions.get(cur_hash))
        cached_meds = self.state_medoid_cache.get(cur_hash)
        prelim_scores = (
            [float(c.get("salience", 1.0)) for c in cached_meds.values()]
            if cached_meds
            else None
        )

        amygdala_state = self.amygdala_router(
            z_L_tok,
            candidate_scores=prelim_scores,
            topo_delta=topo_delta,
            consecutive_no_progress=self.consecutive_no_progress,
            visit_count=visit_cnt,
            has_game_over_hazard=has_hazard_here,
            clock_depletion_ratio=clock_depletion,
            planned_bfs_active=bool(self.planned_bfs_queue),
        )
        self.last_amygdala_state = amygdala_state

        stagnation_loss = min(5.0, 1.5 + 0.65 * float(visit_cnt - 1))
        s1_fit = max(0.05, 1.0 / float(visit_cnt))
        schedule = self.controller(
            zeno_flux=float(shell_diag["zeno_flux"]),
            lca_variance=float(shell_diag["lca_variance"]),
            step0_demo_loss=stagnation_loss,
            step0_grad_norm=1.0 + 0.2 * float(visit_cnt),
            s1_demo_fit=s1_fit,
            test_entropy=0.45,
            canvas_cells=64 * 64,
            has_occlusion_tie=(visit_cnt > 1),
        )
        self.last_schedule = schedule

        # Petri-Net Strictly Dissipative Resource Exhaustion -> Reversible ACTION7 Rollback (arXiv:2610.29725, 2611.28350):
        # When `ACTION7` (undo) is available and a strictly dissipative resource just hit 0 supply without
        # completing the level, step back immediately rather than exhausting budget in a dead basin.
        if (
            7 in avail
            and self.prev_action_key != 7
            and self._action7_undo_streak < 3
            and self.level_step_count >= 4
            and 7 not in self.world_model.self_loops.get(cur_hash, set())
            and 7 not in self.world_model.game_over_actions.get(cur_hash, set())
        ):
            cur_nope_a7 = self.world_model.get_nope_frame(cur_hash)
            petri_exh = self.world_model.detect_dissipative_resource_exhaustion(cur_nope_a7)
            if bool(petri_exh.get("exhausted", False)):
                self._action7_undo_streak += 1
                self._record_chosen_action(frame_2d, cur_hash, 7, None)
                return self._build_game_action(7, schedule, mode_desc="petri_dissipative_action7_rollback")
        else:
            if self.prev_action_key != 7:
                self._action7_undo_streak = 0

        # Event-Triggered Left-Hemisphere Gemma 4 Callosal Deliberation:
        # Uses OPINE ontology-error, 2/3/4-cycle oscillation, non-trivial SCC stagnation,
        # and clock-urgency triggers from `Arc3System2Bridge.should_wake(...)` (replacing
        # self-loop-only `consecutive_no_progress` triggering).
        s2_wake_trigger = False
        s2_wake_reason = "amygdala_escalation"
        jepa_sc = getattr(self.world_model, "jepa_sidecar", None)
        strict_vljepa_active = bool(
            self.enable_vljepa_gate
            and jepa_sc is not None
            and getattr(jepa_sc, "vljepa_gate", None) is not None
        )
        if self.system2_bridge is not None:
            try:
                if self.enable_vljepa_gate and jepa_sc is not None:
                    vlg = getattr(jepa_sc, "vljepa_gate", None)
                    j_thr = float(vlg.tau_wake.item()) if vlg is not None else 0.35
                    d_thr = float(vlg.drift_risk_threshold.item()) if vlg is not None else 0.45
                    try:
                        s2_wake_trigger, s2_wake_reason = self.system2_bridge.should_wake(
                            prediction_error=float(self._opine_pred_error),
                            surprise_count=int(self._opine_surprise_count),
                            recent_state_hashes=list(self.recent_state_hashes),
                            clock_ratio=float(clock_depletion),
                            steps_since_progress=int(self.steps_since_progress),
                            jepa_shift_score=float(jepa_sc.last_jepa_shift_score),
                            drift_risk=float(jepa_sc.last_drift_risk),
                            jepa_shift_threshold=j_thr,
                            drift_risk_threshold=d_thr,
                            jepa_gate_strict=strict_vljepa_active,
                        )
                    except TypeError:
                        s2_wake_trigger, s2_wake_reason = self.system2_bridge.should_wake(
                            prediction_error=float(self._opine_pred_error),
                            surprise_count=int(self._opine_surprise_count),
                            recent_state_hashes=list(self.recent_state_hashes),
                            clock_ratio=float(clock_depletion),
                            steps_since_progress=int(self.steps_since_progress),
                        )
                else:
                    s2_wake_trigger, s2_wake_reason = self.system2_bridge.should_wake(
                        prediction_error=float(self._opine_pred_error),
                        surprise_count=int(self._opine_surprise_count),
                        recent_state_hashes=list(self.recent_state_hashes),
                        clock_ratio=float(clock_depletion),
                        steps_since_progress=int(self.steps_since_progress),
                    )
            except (ValueError, TypeError, RuntimeError, AttributeError) as exc:
                self._last_s2_error = f"should_wake failed: {type(exc).__name__}: {exc}"
                s2_wake_trigger = False
        elif strict_vljepa_active and jepa_sc is not None:
            has_stall_or_opine = bool(
                self.steps_since_progress >= 12
                or self.consecutive_no_progress >= 6
                or self._opine_surprise_count >= 2
                or self._opine_pred_error >= 0.08
                or clock_depletion >= 0.70
            )
            if has_stall_or_opine:
                vlg = jepa_sc.vljepa_gate
                j_thr = float(vlg.tau_wake.item())
                d_thr = float(vlg.drift_risk_threshold.item())
                if float(jepa_sc.last_jepa_shift_score) >= j_thr:
                    s2_wake_trigger, s2_wake_reason = True, "vljepa_callosal_shift"
                elif float(jepa_sc.last_drift_risk) >= d_thr:
                    s2_wake_trigger, s2_wake_reason = True, "drift_jepa_risk"
        self._last_s2_wake_reason = s2_wake_reason

        if strict_vljepa_active:
            # Selective-decoding filter: never wake without base OPINE/stall + VL-JEPA shift/drift
            # (with an extreme-stall safety valve at steps_since_progress >= 40).
            wake_gate_ok = bool(s2_wake_trigger or self.steps_since_progress >= 40)
        else:
            wake_gate_ok = bool(
                s2_wake_trigger
                or schedule.regime == "high_turbulence_compositional"
                or self.consecutive_no_progress >= 6
                or self.steps_since_progress >= 12
                or bool(amygdala_state.get("should_call_gemma4_system2", False))
            )

        is_pure_click_wake = (6 in avail) and not any(int(a) in (1, 2, 3, 4, 5) for a in avail)
        v07_pure_click_forced = False
        v07_mirage_requery_forced = False
        if v07_mirage_requery_due:
            wake_gate_ok = True
            s2_wake_reason = "v07_mirage_falsification_requery"
            self._last_s2_wake_reason = s2_wake_reason
            v07_mirage_requery_forced = True
        elif (
            self.enable_v07_falsification_click
            and is_pure_click_wake
            and getattr(self, "v05_stall_active", False)
            and self.gemma4_calls_this_level == 0
            and not self._v07_pure_click_wake_used_this_level
            and self.lh_model is not None
        ):
            wake_gate_ok = True
            s2_wake_reason = "v07_pure_click_stall_wake"
            self._last_s2_wake_reason = s2_wake_reason
            v07_pure_click_forced = True

        should_deliberate_gemma4 = (
            self.lh_model is not None
            and (self.level_step_count >= 4 or v07_mirage_requery_forced)
            and (
                v07_pure_click_forced
                or v07_mirage_requery_forced
                or not bool(amygdala_state.get("bypass_active", False))
            )
            and wake_gate_ok
        )
        active_policy_gate = (
            str(self._explicit_system2_policy)
            if getattr(self, "_explicit_system2_policy", None) is not None
            else str(getattr(self, "system2_policy", "retrodiction_compiler"))
        )
        if (
            should_deliberate_gemma4
            and self.enable_v08_best_of_k_click
            and self.enable_vlm_goal_dsl
            and active_policy_gate == "retrodiction_compiler"
        ):
            if int(self.steps_since_progress) <= 0 and not (
                v07_mirage_requery_forced or v07_pure_click_forced
            ):
                should_deliberate_gemma4 = False
                if (
                    cur_hash not in self.gemma4_deliberated_states
                    and self.gemma4_calls_this_level < self.max_gemma4_calls_per_level
                ):
                    self.v08_zero_stall_vlm_calls_suppressed += 1
        if should_deliberate_gemma4:
            if v07_mirage_requery_forced:
                self.gemma4_deliberated_states.discard(cur_hash)
                self._v07_mirage_vlm_requery_pending = False
                self._v07_mirage_vlm_requeries_this_level += 1
                self.v07_mirage_vlm_requeries += 1
            elif v07_pure_click_forced:
                self._v07_pure_click_wake_used_this_level = True
                self.v07_pure_click_vlm_wakes += 1
            prelim_cands = self._get_untried_actions_for_state(
                cur_hash, avail, np.zeros(8, dtype=np.float32), tier=1
            )
            z_H_callosal = self.deliberate_with_gemma4_system2(
                z_H_super,
                cur_hash=cur_hash,
                frame_2d=frame_2d,
                avail=avail,
                candidate_actions=prelim_cands,
                amygdala_state=amygdala_state,
            )
        else:
            z_H_callosal = None

        hrm_unroll = max(
            1,
            min(
                2,
                int(amygdala_state.get("reasoning_steps", schedule.unroll_steps)),
            ),
        )
        triad_priors, cas_diag = self.world_model.compute_triad_action_priors(
            z_H_super,
            z_L_tok,
            unroll_steps=schedule.unroll_steps,
            hrm_steps=hrm_unroll,
            bypass_active=bool(amygdala_state.get("bypass_active", False)),
        )
        if z_H_callosal is not None:
            self.world_model.z_H = z_H_callosal.detach()
        self.last_cascade_diagnostics = cas_diag

        if 6 in avail and cur_hash == init_hash and cur_hash not in self.math_plan_attempted_states:
            self.math_plan_attempted_states.add(cur_hash)
            sheaf_plan = self.world_model.synthesize_sheaf_bijection_plan(
                frame_2d, available_actions=avail, allow_generic_triplets=False
            )
            if not sheaf_plan:
                sheaf_plan = self.world_model.synthesize_d4_monoid_homomorphism_plan(
                    frame_2d, available_actions=avail
                )
            if sheaf_plan:
                first_sheaf_act = sheaf_plan[0]
                for act_s in sheaf_plan[1:]:
                    self.planned_action_sequence.append(act_s)
                self._record_chosen_action(frame_2d, cur_hash, first_sheaf_act, None)
                return self._build_game_action(
                    first_sheaf_act, schedule, mode_desc="sheaf_bijection_plan"
                )

        # Early Exact Finite-Field GF(q) Panel / Lattice Plan Synthesis (before exponential BFS):
        # Strictly forward-verified via `predict_action_outcome` (zero false positives).
        n_ops_now = len(self.world_model.learned_operators)
        gfq_key = (cur_hash, n_ops_now)
        if (
            6 in avail
            and (n_ops_now >= 2 or len(self.world_model.lattice_operator_templates) >= 1)
            and gfq_key not in self.exact_gfq_attempted_keys
            and len(self.exact_gfq_attempted_keys) < 6
        ):
            self.exact_gfq_attempted_keys.add(gfq_key)
            med_gfq = list(self._get_state_medoids(cur_hash, frame_2d, expand=False).values())
            gfq_cands: List[Tuple[float, ActionKey, Optional[Dict[str, Any]]]] = [
                (float(m.get("salience", 1.0)), (6, int(m["x"]), int(m["y"])), m)
                for m in med_gfq
            ]
            gfq_plan = self.world_model.synthesize_exact_gfq_panel_plan(
                frame_2d, candidate_actions=gfq_cands, max_steps=16
            )
            if gfq_plan:
                first_gfq_act = gfq_plan[0]
                for act_g in gfq_plan[1:]:
                    self.planned_action_sequence.append(act_g)
                self._record_chosen_action(frame_2d, cur_hash, first_gfq_act, None)
                return self._build_game_action(
                    first_gfq_act, schedule, mode_desc="exact_gfq_panel_plan"
                )

        rd = getattr(self.world_model, "relational_dreamer", None)
        if rd is not None and int(getattr(rd, "_multisprite_epoch", 0)) != getattr(self, "_last_ms_epoch", 0):
            self._last_ms_epoch = int(getattr(rd, "_multisprite_epoch", 0))
            self.se2_plan_attempted_states.clear()
            self.se2_exhausted_states.clear()
            self.se2_failed_plan_count = 0
        has_repeatable_se2_latch = rd is not None and (
            "d4_glyph_monoid_homomorphism" in rd.fsa_latch_states
            or "d4_locus_minkowski_cover" in rd.fsa_latch_states
            or "se2_pin_matching_polyomino" in rd.fsa_latch_states
            or "skewer_rail_permutation" in rd.fsa_latch_states
            or "se2_gripper_pick_and_place" in rd.fsa_latch_states
            or "se2_multisprite_kick_dock" in rd.fsa_latch_states
        )
        if cur_hash not in getattr(self, "se2_exhausted_states", set()) and (
            cur_hash not in self.se2_plan_attempted_states
            or (has_repeatable_se2_latch and self.se2_failed_plan_count <= 4)
        ):
            has_structured_se2_roles = rd is not None and (
                rd._pp_roles is not None
                or rd._multisprite_roles is not None
                or has_repeatable_se2_latch
            )
            fail_cap = 24 if cur_hash not in self.se2_plan_attempted_states else 4
            if (
                any(a in avail for a in (1, 2, 3, 4))
                and rd is not None
                and (
                    (has_structured_se2_roles and self.se2_failed_plan_count <= fail_cap)
                    or len(self.se2_plan_attempted_states) <= 4
                )
                and (
                    cur_hash == init_hash
                    or has_structured_se2_roles
                    or len(rd.kinematic_generators) >= 2
                )
            ):
                was_already_attempted_se2 = cur_hash in self.se2_plan_attempted_states
                self.se2_plan_attempted_states.add(cur_hash)
                dead_here_se2 = self.world_model.self_loops.get(cur_hash, set()) | self.world_model.game_over_actions.get(
                    cur_hash, set()
                )
                se2_plan = rd.solve_se2_fsa_plan(
                    frame_2d,
                    available_actions=avail,
                    clock_mask=self.world_model.splitter.clock_mask,
                    tropical_sheaf=getattr(self.world_model, "tropical_sheaf", None),
                    dead_actions_here=dead_here_se2,
                )
                is_cyclic_se2_repeat = False
                if (
                    se2_plan
                    and _r4_flag("DS_R4_CYCLE")
                    and was_already_attempted_se2
                    and self.world_model.state_visit_counts.get(cur_hash, 0) >= 3
                ):
                    sim_h_se2: Optional[str] = cur_hash
                    all_known_se2 = True
                    for a_step_se2 in se2_plan:
                        nxt_h_se2 = (
                            self.world_model.out_edges.get(sim_h_se2, {}).get(a_step_se2)
                            if sim_h_se2 is not None
                            else None
                        )
                        if nxt_h_se2 is None:
                            all_known_se2 = False
                            break
                        sim_h_se2 = nxt_h_se2
                    if (
                        all_known_se2
                        and sim_h_se2 is not None
                        and (
                            sim_h_se2 == cur_hash
                            or self.world_model.state_visit_counts.get(sim_h_se2, 0) >= 2
                        )
                    ):
                        is_cyclic_se2_repeat = True
                        self.se2_exhausted_states.add(cur_hash)

                if se2_plan and se2_plan[0] not in dead_here_se2 and not is_cyclic_se2_repeat:
                    self.se2_failed_plan_count = 0
                    first_se2_act = se2_plan[0]
                    for act_s in se2_plan[1:]:
                        self.planned_action_sequence.append(act_s)
                    self._record_chosen_action(frame_2d, cur_hash, first_se2_act, None)
                    return self._build_game_action(
                        first_se2_act, schedule, mode_desc="se2_fsa_semidirect_plan"
                    )
                else:
                    self.se2_failed_plan_count += 1

        # Stall-Activated Multi-Step Guided Beam Planner (Option 3 + Option 4 VLM Goal Heuristic
        # + v0.6.1 Option-Level Macro Planner & CausalSubgoalStack):
        # Strictly runs ONLY after level stall activation (`self.v05_stall_active == True`),
        # leaving fast baseline solves 100% untouched.
        v07_unstarved_plateau_ok = bool(
            self.enable_v07_falsification_click
            and getattr(self, "v05_stall_active", False)
            and self.v06_subgoal_stack is not None
            and not self.v06_subgoal_stack.is_active
            and self.v06_subgoal_stack.subgoals_pushed < 2
            and len(self._v07_novelty_window) >= 64
            and sum(self._v07_novelty_window) <= 16
            and (
                (
                    mirage_strike_just_fired
                    and self.level_step_count >= 180
                    and self._v05_steps_since_best_h >= 64
                )
                or (
                    self.level_step_count >= 240
                    and self._v05_steps_since_best_h >= 96
                )
            )
            and getattr(self.world_model, "jepa_sidecar", None) is not None
        )
        if v07_unstarved_plateau_ok:
            cur_nope_sg_syn = self.world_model.get_nope_frame(cur_hash)
            if cur_nope_sg_syn is not None:
                ego_c_sg_syn = (
                    self.world_model.relational_dreamer.ego_colors
                    if hasattr(self.world_model, "relational_dreamer")
                    else None
                )
                tgt_c_sg_syn = self._collect_v06_target_colors(
                    cur_nope_sg_syn, ego_colors=ego_c_sg_syn
                )
                wall_c_sg_syn = self._get_v06_wall_colors(
                    cur_nope_sg_syn, ego_colors=ego_c_sg_syn
                )
                is_pc_sg_syn = (6 in avail) and not any(int(a) in (1, 2, 3, 4, 5) for a in avail)
                pushed_sg = self.v06_subgoal_stack.maybe_synthesize_on_plateau(
                    cur_nope_sg_syn,
                    tgt_c_sg_syn,
                    self.world_model.jepa_sidecar,
                    ego_colors=ego_c_sg_syn,
                    wall_colors=wall_c_sg_syn,
                    is_pure_click=is_pc_sg_syn,
                    step_idx=self.level_step_count,
                    state_hash=cur_hash,
                    mirage_triggered=bool(mirage_strike_just_fired),
                    falsified_target_colors=(
                        set(self._v07_falsified_target_colors)
                        if self._v07_falsified_target_colors
                        else None
                    ),
                )
                if pushed_sg is not None:
                    if mirage_strike_just_fired:
                        self.v07_mirage_triggered_subgoals += 1
                    self._v05_beam_attempted_states.clear()
                    self._v06_empty_beam_streak = 0
                    self._v05_steps_since_best_h = 0
        elif (
            self.enable_v06_macro_causal
            and getattr(self, "v05_stall_active", False)
            and self.v06_subgoal_stack is not None
            and not self.v06_subgoal_stack.is_active
            and self.steps_since_progress >= 32
            and self._v06_empty_beam_streak >= 4
            and getattr(self.world_model, "jepa_sidecar", None) is not None
        ):
            cur_nope_sg_syn = self.world_model.get_nope_frame(cur_hash)
            if cur_nope_sg_syn is not None:
                ego_c_sg_syn = (
                    self.world_model.relational_dreamer.ego_colors
                    if hasattr(self.world_model, "relational_dreamer")
                    else None
                )
                tgt_c_sg_syn = self._collect_v06_target_colors(
                    cur_nope_sg_syn, ego_colors=ego_c_sg_syn
                )
                wall_c_sg_syn = self._get_v06_wall_colors(
                    cur_nope_sg_syn, ego_colors=ego_c_sg_syn
                )
                is_pc_sg_syn = (6 in avail) and not any(int(a) in (1, 2, 3, 4, 5) for a in avail)
                pushed_sg = self.v06_subgoal_stack.maybe_synthesize_on_plateau(
                    cur_nope_sg_syn,
                    tgt_c_sg_syn,
                    self.world_model.jepa_sidecar,
                    ego_colors=ego_c_sg_syn,
                    wall_colors=wall_c_sg_syn,
                    is_pure_click=is_pc_sg_syn,
                    step_idx=self.level_step_count,
                    state_hash=cur_hash,
                )
                if pushed_sg is not None:
                    self._v05_beam_attempted_states.clear()
                    self._v06_empty_beam_streak = 0

        n_ops_b_bucket = len(self.world_model.learned_operators) // 4
        v06_active_sg_slot = (
            self.v06_subgoal_stack.active_target_slot_id()
            if (self.enable_v06_macro_causal and self.v06_subgoal_stack is not None)
            else None
        )
        beam_state_key = (
            f"{cur_hash}:{n_ops_b_bucket}:{v06_active_sg_slot}"
            if self.enable_v06_macro_causal
            else f"{cur_hash}:{n_ops_b_bucket}"
        )
        if (
            (
                self.enable_v05_stall_solver
                or self.enable_v06_macro_causal
                or self.enable_v07_falsification_click
            )
            and getattr(self, "v05_stall_active", False)
            and self.v05_beam_planner is not None
            and beam_state_key not in self._v05_beam_attempted_states
            and len(self._v05_beam_attempted_states) < 64
            and (
                (self.v05_goal_distiller is not None and self.v05_goal_distiller.num_predicates > 0)
                or self.v05_vlm_goal_heuristic is not None
                or (
                    self.enable_v06_macro_causal
                    and self.v06_subgoal_stack is not None
                    and self.v06_subgoal_stack.is_active
                )
            )
        ):
            self._v05_beam_attempted_states.add(beam_state_key)
            cur_nope_b = self.world_model.get_nope_frame(cur_hash)
            if cur_nope_b is not None:
                cur_latch_sig_b = (
                    self._get_current_latch_sig()
                    if self.enable_v07_falsification_click
                    else "latch_default"
                )
                v07_mirage_states_b: Optional[Set[str]] = (
                    getattr(self.v05_goal_distiller, "falsified_mirage_states", None)
                    if (self.enable_v07_falsification_click and self.v05_goal_distiller is not None)
                    else None
                )
                v07_allow_vlm_b = not bool(
                    self.enable_v07_falsification_click and self._v07_flat_h_vlm_disarmed
                )
                eff_vlm_h_b = self.v05_vlm_goal_heuristic if v07_allow_vlm_b else None

                def _v05_predict(f_in: np.ndarray, ak_in: ActionKey) -> Optional[np.ndarray]:
                    sh_in = self.world_model.splitter.hash_nope(f_in)
                    nxt_sh_obs = self.world_model.out_edges.get(sh_in, {}).get(ak_in)
                    if nxt_sh_obs is not None:
                        nf_obs = self.world_model.get_nope_frame(nxt_sh_obs)
                        if nf_obs is not None:
                            return nf_obs
                    pred_wm = self.world_model.predict_action_outcome(f_in, ak_in)
                    if pred_wm is not None:
                        return pred_wm
                    if (
                        self.enable_v07_falsification_click
                        and self.v07_click_dreamer is not None
                        and isinstance(ak_in, tuple)
                        and len(ak_in) == 3
                        and int(ak_in[0]) == 6
                    ):
                        pred_clk = self.v07_click_dreamer.predict_click(
                            f_in, int(ak_in[1]), int(ak_in[2])
                        )
                        if pred_clk is not None:
                            self.v07_click_law_predictions_used += 1
                            return pred_clk
                    return None

                h_span_b = (
                    float(self.v05_goal_distiller.observed_h_span)
                    if self.v05_goal_distiller is not None
                    else 0.25
                )
                min_imp_b = float(max(0.008, min(0.08, 0.12 * h_span_b))) if h_span_b > 0.0 else 0.04

                def _run_v06_macro_planner(
                    subgoal_h_arg: Optional[Any],
                    prio_slot_arg: Optional[int],
                    prio_bbox_arg: Optional[Tuple[int, int, int, int]],
                    ego_c_arg: Optional[Any],
                ) -> Optional[Tuple[List[ActionKey], Dict[str, Any]]]:
                    if self.v06_option_planner is None:
                        return None
                    tgt_colors_b = self._collect_v06_target_colors(cur_nope_b, ego_colors=ego_c_arg)
                    scored_clicks_b: Optional[
                        List[Tuple[float, ActionKey, Optional[Dict[str, Any]]]]
                    ] = None
                    if 6 in avail:
                        med_b = self._get_state_medoids(cur_hash, frame_2d, expand=False)
                        if med_b:
                            scored_clicks_b = sorted(
                                [
                                    (float(m.get("salience", 1.0)), (6, int(m["x"]), int(m["y"])), m)
                                    for m in med_b.values()
                                ],
                                key=lambda item: item[0],
                                reverse=True,
                            )
                    macro_kw: Dict[str, Any] = {}
                    if self.enable_v07_falsification_click:
                        macro_kw["falsified_mirage_states"] = v07_mirage_states_b
                        macro_kw["latch_id"] = cur_latch_sig_b
                    try:
                        res_m = self.v06_option_planner.plan_macro_sequence(
                            cur_nope_b,
                            cur_hash,
                            avail,
                            self.world_model,
                            _v05_predict,
                            vlm_goal_heuristic=eff_vlm_h_b,
                            vlm_init_scale=self._v05_vlm_init_scale,
                            subgoal_heuristic=subgoal_h_arg,
                            jepa_sidecar=getattr(self.world_model, "jepa_sidecar", None),
                            action_pruner=self.v05_action_pruner,
                            init_hash=init_hash,
                            min_improvement=min_imp_b,
                            target_colors=tgt_colors_b,
                            priority_slot_id=prio_slot_arg,
                            priority_bbox=prio_bbox_arg,
                            scored_click_candidates=scored_clicks_b,
                            allow_jepa_only_fallback=False,
                            max_expansions=48,
                            **macro_kw,
                        )
                    except TypeError:
                        res_m = self.v06_option_planner.plan_macro_sequence(
                            cur_nope_b,
                            cur_hash,
                            avail,
                            self.world_model,
                            _v05_predict,
                            vlm_goal_heuristic=eff_vlm_h_b,
                            vlm_init_scale=self._v05_vlm_init_scale,
                            subgoal_heuristic=subgoal_h_arg,
                            jepa_sidecar=getattr(self.world_model, "jepa_sidecar", None),
                            action_pruner=self.v05_action_pruner,
                            init_hash=init_hash,
                            min_improvement=min_imp_b,
                            target_colors=tgt_colors_b,
                            priority_slot_id=prio_slot_arg,
                            priority_bbox=prio_bbox_arg,
                            scored_click_candidates=scored_clicks_b,
                            allow_jepa_only_fallback=False,
                        )
                    if res_m is None:
                        last_m_diag = getattr(self.v06_option_planner, "last_diagnostics", None)
                        if isinstance(last_m_diag, dict):
                            self.v06_jepa_rollout_fallbacks_used += int(
                                last_m_diag.get("jepa_rollout_fallbacks_used", 0)
                            )
                    return res_m

                def _dispatch_v06_macro(
                    macro_seq: List[ActionKey], macro_diag: Dict[str, Any]
                ) -> Any:
                    self.v06_macro_plans_triggered += 1
                    self._v06_macro_primitive_len_sum += len(macro_seq)
                    self.v06_jepa_rollout_fallbacks_used += int(
                        macro_diag.get("jepa_rollout_fallbacks_used", 0)
                    )
                    self._v06_empty_beam_streak = 0
                    self.v05_beam_plans_triggered += 1
                    first_m_act = macro_seq[0]
                    step_exp_hashes = list(macro_diag.get("step_expected_hashes", []) or [])
                    if len(macro_seq) > 1:
                        if len(step_exp_hashes) >= len(macro_seq):
                            for exp_h_m, act_m in zip(step_exp_hashes[1:], macro_seq[1:]):
                                if exp_h_m is None:
                                    break
                                self.planned_bfs_queue.append((str(exp_h_m), act_m))
                        else:
                            sim_f_m = _v05_predict(cur_nope_b, first_m_act)
                            for act_m in macro_seq[1:]:
                                if sim_f_m is None:
                                    break
                                exp_h_m = self.world_model.splitter.hash_nope(sim_f_m)
                                self.planned_bfs_queue.append((exp_h_m, act_m))
                                sim_f_m = _v05_predict(sim_f_m, act_m)
                        if self.planned_bfs_queue:
                            self._planned_bfs_mode = "v06_option_macro"
                    self._record_chosen_action(frame_2d, cur_hash, first_m_act, None)
                    return self._build_game_action(
                        first_m_act, schedule, mode_desc="v06_option_macro"
                    )

                ego_c_b = (
                    self.world_model.relational_dreamer.ego_colors
                    if hasattr(self.world_model, "relational_dreamer")
                    else None
                )
                has_active_subgoal = bool(
                    self.enable_v06_macro_causal
                    and self.v06_subgoal_stack is not None
                    and self.v06_subgoal_stack.is_active
                )

                # Case 1 (Subgoal Active): plan directly toward the active CausalSubgoal via v06_option_planner.
                if has_active_subgoal and self.v06_option_planner is not None:
                    subgoal_h_b = self.v06_subgoal_stack.compile_subgoal_heuristic(ego_colors=ego_c_b)
                    prio_slot_b = self.v06_subgoal_stack.active_target_slot_id()
                    prio_bbox_b = self.v06_subgoal_stack.active_click_target_bbox()
                    macro_res = _run_v06_macro_planner(
                        subgoal_h_b, prio_slot_b, prio_bbox_b, ego_c_b
                    )
                    if macro_res is not None and macro_res[0]:
                        return _dispatch_v06_macro(macro_res[0], macro_res[1])
                    self._v06_empty_beam_streak += 1
                else:
                    # Case 2 (No Active Subgoal — Amendment 5 v0.5-Primary / v0.6-Fallback):
                    # Run depth-6 `v05_beam_planner` FIRST; invoke/prefer `v06_option_planner` ONLY when
                    # `v05` returns None OR `v06` reaches near-win `best_h <= 0.05` while `v05_best_h >= 0.35`.
                    beam_cands: List[ActionKey] = [
                        int(a)
                        for a in avail
                        if int(a) in (1, 2, 3, 4, 5)
                        and int(a) not in self.world_model.game_over_actions.get(cur_hash, set())
                    ]
                    for op_k in self.world_model.learned_operators.keys():
                        if (
                            isinstance(op_k, tuple)
                            and 6 in avail
                            and op_k not in beam_cands
                            and len(beam_cands) < 24
                        ):
                            beam_cands.append(op_k)
                    if (
                        self.enable_v07_falsification_click
                        and 6 in avail
                        and self.v07_click_dreamer is not None
                        and self.v07_click_dreamer.is_verified_for_game()
                    ):
                        med_v07 = self._get_state_medoids(cur_hash, frame_2d, expand=False)
                        go_here_v07 = self.world_model.game_over_actions.get(cur_hash, set())
                        sl_here_v07 = self.world_model.self_loops.get(cur_hash, set())
                        ranked_meds_v07 = sorted(
                            med_v07.values(),
                            key=lambda m: (-float(m.get("salience", 1.0)), int(m["y"]), int(m["x"])),
                        )
                        added_unclicked_v07 = 0
                        for m_v07 in ranked_meds_v07:
                            if added_unclicked_v07 >= 12 or len(beam_cands) >= 28:
                                break
                            mx_v07, my_v07 = int(m_v07["x"]), int(m_v07["y"])
                            ak_m_v07: ActionKey = (6, mx_v07, my_v07)
                            if (
                                ak_m_v07 in beam_cands
                                or ak_m_v07 in go_here_v07
                                or ak_m_v07 in sl_here_v07
                            ):
                                continue
                            if (
                                self.v07_click_dreamer.predict_click(cur_nope_b, mx_v07, my_v07)
                                is not None
                            ):
                                beam_cands.append(ak_m_v07)
                                added_unclicked_v07 += 1
                    can_run_v05 = bool(beam_cands) and (
                        (
                            self.v05_goal_distiller is not None
                            and self.v05_goal_distiller.num_predicates > 0
                        )
                        or eff_vlm_h_b is not None
                    )
                    beam_seq: Optional[List[ActionKey]] = None
                    if can_run_v05:
                        if self.enable_v07_falsification_click:
                            try:
                                beam_seq = self.v05_beam_planner.plan_guided_sequence(
                                    cur_nope_b,
                                    cur_hash,
                                    beam_cands,
                                    _v05_predict,
                                    vlm_goal_heuristic=eff_vlm_h_b,
                                    vlm_init_scale=self._v05_vlm_init_scale,
                                    init_hash=init_hash,
                                    min_improvement=min_imp_b,
                                    latch_id=cur_latch_sig_b,
                                )
                            except TypeError:
                                beam_seq = self.v05_beam_planner.plan_guided_sequence(
                                    cur_nope_b,
                                    cur_hash,
                                    beam_cands,
                                    _v05_predict,
                                    vlm_goal_heuristic=eff_vlm_h_b,
                                    vlm_init_scale=self._v05_vlm_init_scale,
                                    init_hash=init_hash,
                                    min_improvement=min_imp_b,
                                )
                        else:
                            beam_seq = self.v05_beam_planner.plan_guided_sequence(
                                cur_nope_b,
                                cur_hash,
                                beam_cands,
                                _v05_predict,
                                vlm_goal_heuristic=self.v05_vlm_goal_heuristic,
                                vlm_init_scale=self._v05_vlm_init_scale,
                                init_hash=init_hash,
                                min_improvement=min_imp_b,
                            )
                    if beam_seq:
                        if self.enable_v06_macro_causal and self.v06_option_planner is not None:
                            sim_v5_f: Optional[np.ndarray] = cur_nope_b
                            for act_v5 in beam_seq:
                                if sim_v5_f is None:
                                    break
                                sim_v5_f = _v05_predict(sim_v5_f, act_v5)
                            v05_best_h: Optional[float] = None
                            if sim_v5_f is not None:
                                try:
                                    v05_best_h = self._eval_v05_fused_h(
                                        sim_v5_f,
                                        observe=False,
                                        allow_vlm=v07_allow_vlm_b,
                                    )
                                except TypeError:
                                    v05_best_h = self.v05_beam_planner.evaluate_fused_heuristic(
                                        sim_v5_f,
                                        vlm_goal_heuristic=eff_vlm_h_b,
                                        vlm_init_scale=self._v05_vlm_init_scale,
                                    )
                            if v05_best_h is not None and v05_best_h >= 0.35:
                                macro_res_nw = _run_v06_macro_planner(None, None, None, ego_c_b)
                                if (
                                    macro_res_nw is not None
                                    and macro_res_nw[0]
                                    and float(macro_res_nw[1].get("best_h", 1.0)) <= 0.05
                                ):
                                    return _dispatch_v06_macro(macro_res_nw[0], macro_res_nw[1])
                        self._v06_empty_beam_streak = 0
                        self.v05_beam_plans_triggered += 1
                        first_b_act = beam_seq[0]
                        for act_b in beam_seq[1:]:
                            self.planned_action_sequence.append(act_b)
                        self._record_chosen_action(frame_2d, cur_hash, first_b_act, None)
                        return self._build_game_action(
                            first_b_act, schedule, mode_desc="v05_stall_guided_beam"
                        )

                    if self.enable_v06_macro_causal and self.v06_option_planner is not None:
                        macro_res_fb = _run_v06_macro_planner(None, None, None, ego_c_b)
                        if macro_res_fb is not None and macro_res_fb[0]:
                            return _dispatch_v06_macro(macro_res_fb[0], macro_res_fb[1])
                        self._v06_empty_beam_streak += 1
                        if (
                            self.steps_since_progress >= 32
                            and self._v06_empty_beam_streak >= 4
                            and self.v06_subgoal_stack is not None
                            and not self.v06_subgoal_stack.is_active
                            and getattr(self.world_model, "jepa_sidecar", None) is not None
                        ):
                            tgt_c_eb = self._collect_v06_target_colors(cur_nope_b, ego_colors=ego_c_b)
                            wall_c_eb = self._get_v06_wall_colors(cur_nope_b, ego_colors=ego_c_b)
                            is_pc_eb = (6 in avail) and not any(
                                int(a) in (1, 2, 3, 4, 5) for a in avail
                            )
                            pushed_eb = self.v06_subgoal_stack.maybe_synthesize_on_plateau(
                                cur_nope_b,
                                tgt_c_eb,
                                self.world_model.jepa_sidecar,
                                ego_colors=ego_c_b,
                                wall_colors=wall_c_eb,
                                is_pure_click=is_pc_eb,
                                step_idx=self.level_step_count,
                                state_hash=cur_hash,
                            )
                            if pushed_eb is not None:
                                self._v05_beam_attempted_states.clear()
                                self._v06_empty_beam_streak = 0

        # Stall-Activated Pure-Click Best-First A* Backtracking (ONLY on pure-click boards after >= 3
        # steps without improving best H_goal, preventing blind 60-step DFS drift!):
        is_pure_click_board = (6 in avail) and not any(a in avail for a in (1, 2, 3, 4, 5))
        h_span_astar = (
            float(self.v05_goal_distiller.observed_h_span)
            if self.v05_goal_distiller is not None
            else 0.0
        )
        if (
            (
                self.enable_v05_stall_solver
                or self.enable_v06_macro_causal
                or self.enable_v07_falsification_click
            )
            and getattr(self, "v05_stall_active", False)
            and is_pure_click_board
            and self._v05_steps_since_best_h >= 3
            and (h_span_astar >= 0.015 or self.v05_vlm_goal_heuristic is not None)
            and self.v05_beam_planner is not None
            and (
                (self.v05_goal_distiller is not None and self.v05_goal_distiller.num_predicates > 0)
                or self.v05_vlm_goal_heuristic is not None
            )
        ):
            cur_nope_astar = self.world_model.get_nope_frame(cur_hash)
            if cur_nope_astar is not None:
                v07_allow_vlm_a = not bool(
                    self.enable_v07_falsification_click and self._v07_flat_h_vlm_disarmed
                )
                h_cur_astar = self._eval_v05_fused_h(
                    cur_nope_astar,
                    state_hash=cur_hash,
                    observe=True,
                    allow_vlm=v07_allow_vlm_a,
                )
                imp_thr = max(0.01, 0.12 * h_span_astar)
                if h_cur_astar is not None and h_cur_astar > self._v05_best_h_seen + imp_thr:
                    vis_a: Set[str] = {cur_hash}
                    q_a: deque = deque([(cur_hash, [])])
                    best_a_path: Optional[List[ActionKey]] = None
                    best_a_score: float = h_cur_astar - imp_thr
                    checked_a = 0
                    v07_mirages_a = (
                        getattr(self.v05_goal_distiller, "falsified_mirage_states", ())
                        if (self.enable_v07_falsification_click and self.v05_goal_distiller is not None)
                        else ()
                    )
                    while q_a and checked_a < 192:
                        u_a, p_a = q_a.popleft()
                        if len(p_a) > 0:
                            checked_a += 1
                            if not (v07_mirages_a and u_a in v07_mirages_a):
                                u_nope = self.world_model.get_nope_frame(u_a)
                                if u_nope is not None:
                                    h_u = self._eval_v05_fused_h(
                                        u_nope,
                                        state_hash=u_a,
                                        observe=True,
                                        allow_vlm=v07_allow_vlm_a,
                                    )
                                    if h_u is not None:
                                        cand_cost = h_u + 0.004 * float(len(p_a))
                                        if cand_cost < best_a_score:
                                            u_untried = self._get_untried_actions_for_state(
                                                u_a, avail, triad_priors, tier=1, _jepa_active=False
                                            )
                                            if u_untried:
                                                best_a_score = cand_cost
                                                best_a_path = p_a
                        if len(p_a) >= 16:
                            continue
                        for ak_a, nxt_a in self.world_model.out_edges.get(u_a, {}).items():
                            if nxt_a not in vis_a:
                                vis_a.add(nxt_a)
                                q_a.append((nxt_a, p_a + [ak_a]))
                    if best_a_path:
                        self._v05_steps_since_best_h = 0
                        first_a_act = best_a_path[0]
                        cur_sim_a = cur_hash
                        for step_ai, act_ai in enumerate(best_a_path):
                            nxt_sim_a = self.world_model.out_edges.get(cur_sim_a, {}).get(act_ai)
                            if step_ai > 0 and cur_sim_a is not None:
                                self.planned_bfs_queue.append((cur_sim_a, act_ai))
                            if nxt_sim_a is None:
                                break
                            cur_sim_a = nxt_sim_a
                        self._record_chosen_action(frame_2d, cur_hash, first_a_act, None)
                        return self._build_game_action(
                            first_a_act, schedule, mode_desc="v05_stall_astar_frontier"
                        )

        # Case 1: Untried Tier-1 actions at `cur_hash`
        untried_here = self._get_untried_actions_for_state(cur_hash, avail, triad_priors, tier=1)
        if untried_here:
            _, chosen_act, chosen_info = untried_here[0]
            self._record_chosen_action(frame_2d, cur_hash, chosen_act, chosen_info)
            return self._build_game_action(chosen_act, schedule, mode_desc="tier1_frontier_explore")

        # Case 2: Best-First / A* Free-Energy Descent over `G = (V, E)` to a frontier state `s*`
        # Fast O(V+E) reachability pre-pass avoids re-scoring unreachable/disconnected states on
        # reset-heavy graphs (exact equivalence; tropical fallback & init reachability checked below).
        def _collect_reachable_states(root_h: str, max_hops: int = 48) -> Set[str]:
            vis_r: Set[str] = {root_h}
            q_r: deque = deque([(root_h, 0)])
            out_e = self.world_model.out_edges
            while q_r:
                u_h, d_h = q_r.popleft()
                if d_h >= max_hops:
                    continue
                for v_h in out_e.get(u_h, {}).values():
                    if v_h not in vis_r:
                        vis_r.add(v_h)
                        q_r.append((v_h, d_h + 1))
            return vis_r

        frontier_scores: Dict[str, float] = {}
        init_frame = (
            self.world_model.get_nope_frame(init_hash)
            if (init_hash is not None and init_hash in self.world_model.state_frames)
            else None
        )
        has_simple_actions = any(a in avail for a in (1, 2, 3, 4, 5))
        init_energy = (
            self.world_model.get_target_energy(init_hash)
            if (has_simple_actions and init_hash is not None)
            else 1.0
        )

        def _score_frontier_subset(state_subset: Iterable[str]) -> None:
            for sh in state_subset:
                if sh == cur_hash or sh in frontier_scores or sh not in self.world_model.state_frames:
                    continue
                u_list = self._get_untried_actions_for_state(
                    sh, avail, triad_priors, tier=1, _jepa_active=False
                )
                if u_list:
                    best_u_score = float(u_list[0][0])
                    best_ak = u_list[0][1]
                    # Remove within-state Callosal re-ranking offset when comparing across states in BFS
                    raw_g4 = float(self.world_model.gemma4_action_priors.get((sh, best_ak), 0.0))
                    if not isinstance(best_ak, tuple):
                        inv_m = {1: 2, 2: 1, 3: 4, 4: 3}
                        ent_a = self.world_model.state_entry_action.get(sh)
                        if isinstance(ent_a, int) and inv_m.get(int(best_ak)) == ent_a:
                            g4_off = min(0.0, 0.25 * raw_g4)
                        else:
                            g4_off = 0.30 * raw_g4
                    else:
                        g4_off = 0.45 * raw_g4
                    best_u_score -= g4_off
                    if init_frame is not None:
                        sh_nope = self.world_model.get_nope_frame(sh)
                        nov = float(np.mean(sh_nope != init_frame)) if sh_nope is not None else 0.0
                    else:
                        nov = 0.0
                    energy_gain = (
                        max(0.0, init_energy - self.world_model.get_target_energy(sh))
                        if has_simple_actions
                        else 0.0
                    )
                    emp = self.world_model.compute_state_empowerment(sh, untried_count=len(u_list))
                    topo_gain = max(0.0, self.world_model.get_topo_potential(sh) - init_topo)
                    vis_s = float(max(1, self.world_model.state_visit_counts.get(sh, 1)))
                    freshness = 0.25 / math.sqrt(vis_s)
                    jepa_frontier_bonus = 0.0
                    jepa_sc_f = getattr(self.world_model, "jepa_sidecar", None)
                    if jepa_sc_f is not None and len(frontier_scores) < 24:
                        jf_conf = float(jepa_sc_f.get_confidence_weight())
                        if jf_conf > 0.0 and sh in jepa_sc_f._tok_cache:
                            sh_nope_j = self.world_model.get_nope_frame(sh)
                            if sh_nope_j is not None:
                                jepa_frontier_bonus = 0.15 * jf_conf * float(
                                    jepa_sc_f.score_candidate_leverage(
                                        sh_nope_j, best_ak, state_hash=sh
                                    )
                                )
                    v05_goal_bonus = 0.0
                    v07_allow_vlm_f = not bool(
                        self.enable_v07_falsification_click and self._v07_flat_h_vlm_disarmed
                    )
                    v07_is_mirage_sh = bool(
                        self.enable_v07_falsification_click
                        and self.v05_goal_distiller is not None
                        and sh in getattr(self.v05_goal_distiller, "falsified_mirage_states", ())
                    )
                    if (
                        not v07_is_mirage_sh
                        and (
                            self.enable_v05_stall_solver
                            or self.enable_v06_macro_causal
                            or self.enable_v07_falsification_click
                        )
                        and getattr(self, "v05_stall_active", False)
                        and self.v05_beam_planner is not None
                        and (
                            (
                                self.v05_goal_distiller is not None
                                and self.v05_goal_distiller.num_predicates > 0
                            )
                            or (v07_allow_vlm_f and self.v05_vlm_goal_heuristic is not None)
                        )
                    ):
                        sh_nope_v5 = self.world_model.get_nope_frame(sh)
                        if sh_nope_v5 is not None:
                            h_sh_v5 = self._eval_v05_fused_h(
                                sh_nope_v5,
                                state_hash=sh,
                                observe=True,
                                allow_vlm=v07_allow_vlm_f,
                            )
                            if h_sh_v5 is not None:
                                v05_goal_bonus = 5.50 * max(0.0, 1.0 - h_sh_v5)
                    v05_rot_pen = (
                        self.v05_prefix_tabu.get_frontier_rotation_penalty(sh)
                        if (
                            (
                                self.enable_v05_stall_solver
                                or self.enable_v06_macro_causal
                                or self.enable_v07_falsification_click
                            )
                            and getattr(self, "v05_stall_active", False)
                            and self.v05_prefix_tabu is not None
                        )
                        else 0.0
                    )
                    frontier_scores[sh] = (
                        best_u_score
                        + 4.50 * energy_gain
                        + 1.50 * nov
                        + freshness
                        + 0.02 * emp
                        + 0.02 * topo_gain
                        + jepa_frontier_bonus
                        + v05_goal_bonus
                        - v05_rot_pen
                    )

        reachable_from_cur = _collect_reachable_states(cur_hash, max_hops=48)
        _score_frontier_subset(reachable_from_cur)

        # Keep frontier BFS horizon untruncated in baseline mode; during v0.5 stall mode,
        # enforce empirically discovered finite episode clock limit (`T_clock_obs - ep_steps`)
        # so BFS stops repeatedly dying en route to clock-unreachable frontier states!
        eff_bfs_ticks: Optional[int] = None
        v05_t_lim: Optional[int] = None
        v05_rem_c: Optional[int] = None
        if (
            (
                self.enable_v05_stall_solver
                or self.enable_v06_macro_causal
                or self.enable_v07_falsification_click
            )
            and getattr(self, "v05_stall_active", False)
            and self.v05_prefix_tabu is not None
        ):
            v05_t_lim = self.v05_prefix_tabu.observed_timer_limit
            v05_rem_c = self.v05_prefix_tabu.remaining_clock_budget()
            if v05_rem_c is not None:
                eff_bfs_ticks = max(2, int(v05_rem_c) + 1)  # allows path length <= rem_c - 1
            for sh_to, cnt_to in list(self.v05_prefix_tabu.timeout_targets.items()):
                if cnt_to >= 2 and sh_to in frontier_scores:
                    frontier_scores[sh_to] -= 2.50 * float(min(4, cnt_to - 1))

        def _v05_path_penalty(sh0: str, p_acts: Sequence[ActionKey]) -> float:
            pen_p = 3.50 * self.v05_prefix_tabu.score_path_reset_penalty(
                sh0, p_acts, init_hash=init_hash
            )
            if v05_t_lim is not None and v05_t_lim >= 6:
                # Prefer shorter paths when episode clock is tight (prevents depth-28 loops on 32-step clocks)
                pen_p += (2.50 / float(max(8, v05_t_lim))) * float(len(p_acts))
            if pen_p > 0.0:
                self.v05_tabu_penalties_applied += 1
            return pen_p

        v05_path_pen_fn = (
            _v05_path_penalty
            if (
                (
                    self.enable_v05_stall_solver
                    or self.enable_v06_macro_causal
                    or self.enable_v07_falsification_click
                )
                and getattr(self, "v05_stall_active", False)
                and self.v05_prefix_tabu is not None
            )
            else None
        )
        bfs_res = self.world_model.find_shortest_path_to_frontier(
            cur_hash,
            frontier_scores,
            remaining_ticks=eff_bfs_ticks,
            path_penalty_fn=v05_path_pen_fn,
        )
        # Smart Clock-Exhausted Early Reset: if NO frontier is reachable within remaining clock budget
        # from `cur_hash`, while `init_hash` CAN reach a frontier within a fresh clock budget,
        # reset immediately instead of wasting remaining steps walking to an unreachable timeout!
        if (
            bfs_res is None
            and eff_bfs_ticks is not None
            and v05_t_lim is not None
            and v05_rem_c is not None
            and init_hash is not None
            and cur_hash != init_hash
            and v05_rem_c < max(3, v05_t_lim - 3)
        ):
            reachable_init_clk = _collect_reachable_states(init_hash, max_hops=max(2, v05_t_lim - 1))
            _score_frontier_subset(reachable_init_clk)
            if frontier_scores and (
                init_hash in frontier_scores
                or self.world_model.find_shortest_path_to_frontier(
                    init_hash,
                    frontier_scores,
                    remaining_ticks=int(v05_t_lim) + 1,
                    path_penalty_fn=v05_path_pen_fn,
                )
                is not None
            ):
                if 7 in avail and 7 not in self.world_model.self_loops.get(cur_hash, set()):
                    self._record_chosen_action(frame_2d, cur_hash, 7, None)
                    return self._build_game_action(7, schedule, mode_desc="v05_clock_exhausted_undo")
                self._record_v05_reset(reason="clock_exhausted_reset", avail=avail)
                self._reset_v06_episode_state()
                self.prev_state_hash = None
                self.prev_action_key = None
                self.prev_candidate_info = None
                self.consecutive_same_action = 0
                self.scc_stagnation_steps = 0
                self.planned_bfs_queue.clear()
                self.planned_action_sequence.clear()
                self.step_count += 1
                self.level_step_count += 1
                act = GameAction.RESET
                act.reasoning = {"agent": "darksnail_v2_arc3", "mode": "v05_clock_exhausted_smart_reset"}
                return act

        if bfs_res is None and eff_bfs_ticks is not None:
            bfs_res = self.world_model.find_shortest_path_to_frontier(
                cur_hash, frontier_scores, path_penalty_fn=v05_path_pen_fn
            )
        if bfs_res is None and self.world_model.tropical_sheaf.num_rules_induced > 0:
            _score_frontier_subset(self.world_model.state_frames.keys())
            bfs_res = self.world_model.find_shortest_path_to_frontier(
                cur_hash,
                frontier_scores,
                remaining_ticks=eff_bfs_ticks,
                path_penalty_fn=v05_path_pen_fn,
            )
            if bfs_res is None and eff_bfs_ticks is not None:
                bfs_res = self.world_model.find_shortest_path_to_frontier(
                    cur_hash, frontier_scores, path_penalty_fn=v05_path_pen_fn
                )
        if bfs_res is not None:
            bfs_target_sh, path_actions = bfs_res
            if (
                (
                    self.enable_v05_stall_solver
                    or self.enable_v06_macro_causal
                    or self.enable_v07_falsification_click
                )
                and getattr(self, "v05_stall_active", False)
                and self.v05_prefix_tabu is not None
            ):
                self.v05_prefix_tabu.record_bfs_target(bfs_target_sh)
            first_act = path_actions[0]
            cur_sim = cur_hash
            for step_i, act_i in enumerate(path_actions):
                nxt_sim = self.world_model.out_edges.get(cur_sim, {}).get(act_i)
                if step_i > 0 and cur_sim is not None:
                    self.planned_bfs_queue.append((cur_sim, act_i))
                if nxt_sim is None:
                    break
                cur_sim = nxt_sim

            self._record_chosen_action(frame_2d, cur_hash, first_act, None)
            return self._build_game_action(first_act, schedule, mode_desc="bfs_shortest_path_start")

        # Case 2.5: Before expanding Tier-2 Medoids, attempt Multi-Step Mathematical Plan Synthesis
        # Unlocked on Level 1 (no `levels_distilled > 0` lockout) and arbitrary actuator counts
        # (no `<= 8` lockout; sparse operator compression handles arbitrarily large pools cleanly).
        if (
            cur_hash not in self.math_plan_attempted_states
            and len(self.math_plan_attempted_states) < 4
            and len(self.world_model.learned_operators) >= 2
        ):
            self.math_plan_attempted_states.add(cur_hash)
            active_cands_pre: List[ActionKey] = [
                op_key
                for op_key in self.world_model.learned_operators.keys()
                if (
                    (isinstance(op_key, int) and op_key in avail)
                    or (isinstance(op_key, tuple) and 6 in avail)
                )
            ]
            if active_cands_pre:
                lvl_dist = int(getattr(self.world_model.goal_distiller, "levels_distilled", 0))
                math_res_pre = self.world_model.synthesize_mathematical_plan(
                    frame_2d=frame_2d,
                    candidate_actions=active_cands_pre,
                    z_H_super=z_H_super,
                    z_L_token=z_L_tok,
                    max_depth=4 if lvl_dist == 0 else 6,
                )
                math_plan_pre = (
                    math_res_pre.get("plan", [])
                    if isinstance(math_res_pre, dict)
                    else list(math_res_pre or [])
                )
                math_red_pre = (
                    float(math_res_pre.get("energy_reduction", 0.0))
                    if isinstance(math_res_pre, dict)
                    else 0.0
                )
                math_method_pre = (
                    str(math_res_pre.get("method", ""))
                    if isinstance(math_res_pre, dict)
                    else ""
                )
                min_req_red = (
                    0.05
                    if math_method_pre in ("sheaf_bijection", "d4_monoid_homomorphism")
                    else (0.25 if lvl_dist == 0 else 0.15)
                )
                if math_plan_pre and math_red_pre >= min_req_red:
                    first_math_act = math_plan_pre[0]
                    for act_m in math_plan_pre[1:]:
                        self.planned_action_sequence.append(act_m)
                    self._record_chosen_action(frame_2d, cur_hash, first_math_act, None)
                    return self._build_game_action(
                        first_math_act, schedule, mode_desc="mathematical_plan_synthesis"
                    )

        # Early Tarjan Sink-SCC Escape for deadlocked directional states BEFORE Tier-2 expansion:
        # When no Tier-1 frontier is reachable from `cur_hash` and `cur_hash` lies in a strict
        # non-initial sink SCC (zero exits back to `init_hash` or any Tier-1 frontier), escape
        # immediately via `ACTION7` or `RESET` rather than probing inert Tier-2 clicks inside the trap.
        c6_succs_early = self.world_model.action_type_stats.get(6, [0.0, 0.0])[1]
        if (
            has_simple_actions
            and not (6 in avail and c6_succs_early > 0.0)
            and init_hash is not None
            and cur_hash != init_hash
        ):
            reachable_init_early = _collect_reachable_states(init_hash, max_hops=48)
            _score_frontier_subset(reachable_init_early)
            if frontier_scores and (
                init_hash in frontier_scores
                or self.world_model.find_shortest_path_to_frontier(init_hash, frontier_scores) is not None
            ):
                early_scc = self.world_model.detect_trapped_scc(
                    cur_hash,
                    frontier_scores.keys(),
                    remaining_ticks=remaining_clock_ticks,
                )
                if early_scc["is_trapped"]:
                    self.scc_stagnation_steps += 1
                    if (
                        len(self.world_model.out_edges.get(cur_hash, {})) == 0
                        or self.scc_stagnation_steps >= int(early_scc["restart_threshold_k"])
                        or bool(early_scc.get("resource_exhausted", False))
                    ):
                        if 7 in avail and 7 not in self.world_model.self_loops.get(cur_hash, set()):
                            self._record_chosen_action(frame_2d, cur_hash, 7, None)
                            return self._build_game_action(7, schedule, mode_desc="trapped_scc_undo_escape")
                        if self.prev_state_hash is not None and self.prev_action_key is not None:
                            self.world_model.game_over_actions.setdefault(self.prev_state_hash, set()).add(
                                self.prev_action_key
                            )
                            if self.prev_state_hash in self.world_model.out_edges:
                                self.world_model.out_edges[self.prev_state_hash].pop(
                                    self.prev_action_key, None
                                )
                        self._apply_jepa_reset_attribution(reason="tarjan_reset")
                        self._record_v05_reset(reason="tarjan_reset", avail=avail)
                        self._reset_v06_episode_state()
                        if self.system2_bridge is not None:
                            try:
                                self.system2_bridge.consolidate_on_reset(n_steps=10)
                            except (AttributeError, ValueError, TypeError, RuntimeError):
                                pass
                        self.prev_state_hash = None
                        self.prev_action_key = None
                        self.prev_candidate_info = None
                        self.consecutive_same_action = 0
                        self.scc_stagnation_steps = 0
                        self.planned_bfs_queue.clear()
                        self.step_count += 1
                        self.level_step_count += 1
                        act = GameAction.RESET
                        act.reasoning = {"agent": "darksnail_v2_arc3", "mode": "trapped_scc_reset_escape"}
                        return act

        # Case 3: Tier-1 Frontier Exhausted -> Expand Tier-2 Medoids!
        untried_tier2_here = self._get_untried_actions_for_state(
            cur_hash, avail, triad_priors, tier=2
        )
        if untried_tier2_here:
            _, chosen_act, chosen_info = untried_tier2_here[0]
            self._record_chosen_action(frame_2d, cur_hash, chosen_act, chosen_info)
            return self._build_game_action(chosen_act, schedule, mode_desc="tier2_medoid_expansion")

        tier2_frontier: Dict[str, float] = {}
        for sh in reachable_from_cur:
            if sh == cur_hash or sh not in self.world_model.state_frames:
                continue
            u2 = self._get_untried_actions_for_state(
                sh, avail, triad_priors, tier=2, _jepa_active=False
            )
            if u2:
                energy_gain = (
                    max(0.0, init_energy - self.world_model.get_target_energy(sh))
                    if has_simple_actions
                    else 0.0
                )
                tier2_frontier[sh] = float(u2[0][0]) + 4.50 * energy_gain

        bfs_t2 = self.world_model.find_shortest_path_to_frontier(
            cur_hash, tier2_frontier, remaining_ticks=eff_bfs_ticks
        )
        if bfs_t2 is None and eff_bfs_ticks is not None:
            bfs_t2 = self.world_model.find_shortest_path_to_frontier(cur_hash, tier2_frontier)
        if bfs_t2 is not None:
            _, path_actions = bfs_t2
            first_act = path_actions[0]
            cur_sim = cur_hash
            for step_i, act_i in enumerate(path_actions):
                nxt_sim = self.world_model.out_edges.get(cur_sim, {}).get(act_i)
                if step_i > 0 and cur_sim is not None:
                    self.planned_bfs_queue.append((cur_sim, act_i))
                if nxt_sim is None:
                    break
                cur_sim = nxt_sim
            self._record_chosen_action(frame_2d, cur_hash, first_act, None)
            return self._build_game_action(first_act, schedule, mode_desc="bfs_tier2_frontier")

        # Populate remaining reachable-from-init frontier states before trapped-SCC escape check
        if init_hash is not None and init_hash != cur_hash:
            reachable_from_init = _collect_reachable_states(init_hash, max_hops=128)
            _score_frontier_subset(reachable_from_init)
            if not frontier_scores:
                for sh in reachable_from_init:
                    if sh == cur_hash or sh in tier2_frontier or sh not in self.world_model.state_frames:
                        continue
                    u2 = self._get_untried_actions_for_state(
                        sh, avail, triad_priors, tier=2, _jepa_active=False
                    )
                    if u2:
                        energy_gain = (
                            max(0.0, init_energy - self.world_model.get_target_energy(sh))
                            if has_simple_actions
                            else 0.0
                        )
                        tier2_frontier[sh] = float(u2[0][0]) + 4.50 * energy_gain

        # Dead-End & Tarjan Trapped-SCC Sink Escape + Restart-POMDP Optimal Reset Threshold k^*(x):
        # Replaces single-node `len(out_map) == 0` check with general Tarjan SCC condensation
        # (`arXiv:2608.10936`, `2610.01373`) + incremental H^1 coboundary frustration check.
        out_map = self.world_model.out_edges.get(cur_hash, {})
        combined_frontier = frontier_scores or tier2_frontier
        init_can_reach_frontier = (
            init_hash is not None
            and bool(combined_frontier)
            and (
                init_hash in combined_frontier
                or self.world_model.find_shortest_path_to_frontier(init_hash, combined_frontier)
                is not None
            )
        )
        scc_info = self.world_model.detect_trapped_scc(
            cur_hash,
            combined_frontier.keys(),
            remaining_ticks=remaining_clock_ticks,
        )
        if scc_info["is_trapped"]:
            self.scc_stagnation_steps += 1
        else:
            self.scc_stagnation_steps = 0

        should_escape_trap = (
            cur_hash != self.world_model.initial_state_hash
            and init_can_reach_frontier
            and (
                len(out_map) == 0
                or (
                    scc_info["is_trapped"]
                    and (
                        self.scc_stagnation_steps >= int(scc_info["restart_threshold_k"])
                        or self.world_model.h1_obstruction_delta > 0
                    )
                )
            )
        )
        if should_escape_trap:
            if 7 in avail and 7 not in self.world_model.self_loops.get(cur_hash, set()):
                self._record_chosen_action(frame_2d, cur_hash, 7, None)
                return self._build_game_action(7, schedule, mode_desc="trapped_scc_undo_escape")

            if self.prev_state_hash is not None and self.prev_action_key is not None:
                self.world_model.game_over_actions.setdefault(self.prev_state_hash, set()).add(
                    self.prev_action_key
                )
                if self.prev_state_hash in self.world_model.out_edges:
                    self.world_model.out_edges[self.prev_state_hash].pop(
                        self.prev_action_key, None
                    )
            self._apply_jepa_reset_attribution(reason="tarjan_reset")
            self._record_v05_reset(reason="tarjan_reset", avail=avail)
            self._reset_v06_episode_state()
            if self.system2_bridge is not None:
                try:
                    self.system2_bridge.consolidate_on_reset(n_steps=10)
                except (AttributeError, ValueError, TypeError, RuntimeError):
                    pass
            self.prev_state_hash = None
            self.prev_action_key = None
            self.prev_candidate_info = None
            self.consecutive_same_action = 0
            self.scc_stagnation_steps = 0
            self.planned_bfs_queue.clear()
            self.step_count += 1
            self.level_step_count += 1
            act = GameAction.RESET
            act.reasoning = {"agent": "darksnail_v2_arc3", "mode": "trapped_scc_reset_escape"}
            return act

        # If all known states have exhausted Tier-1 & Tier-2 actions:
        # First attempt multi-step mathematical plan synthesis (Primitive A: Abelian Jacobian OMP,
        # Primitive B: Koopman OT Beam, Primitive C: Triad Cascade Trajectory Readout) if at least 2
        # causal operators have been induced.
        if (
            cur_hash not in self.math_plan_attempted_states
            and len(self.world_model.learned_operators) >= 2
        ):
            self.math_plan_attempted_states.add(cur_hash)
            active_cands: List[ActionKey] = [
                op_key
                for op_key in self.world_model.learned_operators.keys()
                if (
                    (isinstance(op_key, int) and op_key in avail)
                    or (isinstance(op_key, tuple) and 6 in avail)
                )
            ]
            if active_cands:
                math_res = self.world_model.synthesize_mathematical_plan(
                    frame_2d=frame_2d,
                    candidate_actions=active_cands,
                    z_H_super=z_H_super,
                    z_L_token=z_L_tok,
                    max_depth=3,
                )
                math_plan = (
                    math_res.get("plan", []) if isinstance(math_res, dict) else list(math_res or [])
                )
                if math_plan:
                    first_math_act = math_plan[0]
                    cur_sim = cur_hash
                    for step_i, act_i in enumerate(math_plan):
                        nxt_sim = self.world_model.out_edges.get(cur_sim, {}).get(act_i)
                        if step_i > 0 and cur_sim is not None:
                            self.planned_bfs_queue.append((cur_sim, act_i))
                        if nxt_sim is None:
                            break
                        cur_sim = nxt_sim
                    self._record_chosen_action(frame_2d, cur_hash, first_math_act, None)
                    return self._build_game_action(
                        first_math_act, schedule, mode_desc="mathematical_plan_synthesis"
                    )

        # In click games, propose the least-clicked confirmed interactive locus or a novel grid cell;
        # in keyboard games, transition to the least-visited neighbor state.
        out_map = self.world_model.out_edges.get(cur_hash, {})
        if out_map:
            best_act = min(
                out_map.keys(),
                key=lambda ak: (
                    self.world_model.state_visit_counts.get(out_map[ak], 0),
                    1 if ak == self.prev_action_key else 0,
                ),
            )
            chosen = best_act
        elif 6 in avail and self.world_model.interactive_loci:
            loci_list = sorted(
                self.world_model.interactive_loci,
                key=lambda xy: (
                    self.world_model.coord_click_counts.get(xy, 0),
                    1 if (6, xy[0], xy[1]) == self.prev_action_key else 0,
                ),
            )
            lx, ly = loci_list[0]
            chosen = (6, int(lx), int(ly))
        elif 6 in avail:
            rx, ry = int(self.rng.randint(0, 64)), int(self.rng.randint(0, 64))
            chosen = (6, rx, ry)
        else:
            non_zero = [int(a) for a in avail if int(a) != 0] or [1]
            chosen = non_zero[int(self.rng.randint(0, len(non_zero)))]

        self._record_chosen_action(frame_2d, cur_hash, chosen, None)
        return self._build_game_action(chosen, schedule, mode_desc="least_visited_continuation")

    def play_game(
        self,
        env: Any,
        max_actions: Optional[int] = None,
        reset_first: bool = False,
    ) -> Dict[str, Any]:
        """
        Executes a full episode on an `arc_agi` environment wrapper (`env = arcade.make(...)`)
        up to `max_actions` steps or until `GameState.WIN`.
        """
        GameAction, GameState = _resolve_arcengine_types()

        budget = int(max_actions) if max_actions is not None else self.max_actions
        obs = getattr(env, "observation_space", None)
        if obs is None or reset_first or len(getattr(obs, "frame", [])) == 0:
            obs = env.reset()

        game_id = getattr(
            obs, "game_id", getattr(getattr(env, "environment_info", None), "game_id", "unknown")
        )
        self.reset_agent_state(current_game_id=game_id)

        frames_history = [obs]
        actions_taken = 0
        resets_taken = 0
        level_completion_steps: List[Tuple[int, int]] = []
        last_levels_completed = int(getattr(obs, "levels_completed", 0))

        while actions_taken < budget:
            if getattr(obs, "state", None) == GameState.WIN or str(getattr(obs, "state", "")) in (
                "GameState.WIN",
                "WIN",
            ):
                break

            action = self.choose_action(frames_history, obs)
            reasoning = getattr(action, "reasoning", None)

            if action == GameAction.RESET:
                resets_taken += 1
                obs = env.step(GameAction.RESET, reasoning=reasoning)
            elif action.is_complex():
                ad = getattr(action, "action_data", None)
                data = {"x": int(getattr(ad, "x", 0)), "y": int(getattr(ad, "y", 0))}
                obs = env.step(action, data=data, reasoning=reasoning)
            else:
                obs = env.step(action, reasoning=reasoning)

            actions_taken += 1
            if obs is None:
                break
            frames_history.append(obs)

            cur_lvl = int(getattr(obs, "levels_completed", 0))
            if cur_lvl > last_levels_completed:
                level_completion_steps.append((cur_lvl, actions_taken))
                last_levels_completed = cur_lvl

        final_state = (
            getattr(obs, "state", GameState.NOT_FINISHED)
            if obs is not None
            else GameState.NOT_FINISHED
        )
        return {
            "game_id": game_id,
            "state": final_state.name if hasattr(final_state, "name") else str(final_state),
            "won": bool(
                final_state == GameState.WIN or str(final_state) in ("GameState.WIN", "WIN")
            ),
            "levels_completed": int(getattr(obs, "levels_completed", 0))
            if obs is not None
            else last_levels_completed,
            "win_levels": int(getattr(obs, "win_levels", 0)) if obs is not None else 0,
            "actions_taken": actions_taken,
            "resets_taken": resets_taken,
            "level_completion_steps": level_completion_steps,
            "unique_nope_states_visited": len(self.world_model.state_frames),
            "clock_pixels_masked": int(
                self.world_model.splitter.clock_mask.sum()
                if self.world_model.splitter.clock_mask is not None
                else 0
            ),
            "remote_actuators_discovered": len(self.world_model.remote_actuators),
            "tropical_rules_induced": (
                self.world_model.tropical_sheaf.num_rules_induced
                if hasattr(self.world_model, "tropical_sheaf")
                else 0
            ),
            "fsa_latch_states_discovered": (
                self.world_model.tropical_sheaf.num_latch_states
                if hasattr(self.world_model, "tropical_sheaf")
                else 0
            ),
            "gemma4_calls_made": self.gemma4_calls_made,
            "last_amygdala_state": self.last_amygdala_state,
        }
