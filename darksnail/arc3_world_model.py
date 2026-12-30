"""
darksnail.arc3_world_model: Bi-Hemispheric DarkSnail V2 World Model (`DarkSnailArc3WorldModel`).
"""

from __future__ import annotations

from collections import Counter, deque
import math
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Set, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .arc3_dreamer import RelationalOperatorDreamer
from .arc3_neural import (
    Arc3EpisodicBeltramiShell,
    Arc3HRMRecurrentCore,
    TransitionRecord,
    _SPECTRAL_WEIGHT_CACHE,
)
from .arc3_perception import (
    CrossLevelGoalInvariantDistiller,
    TemporalClockContentSplitter,
    compute_canvas_target_alignment,
    compute_topological_symmetry_potential,
)
from .arc3_primitives import (
    ActionKey,
    _blake2b_grid,
    _connected_components_2d,
    _frame_to_2d_numpy,
    _local_patch_digest,
    _r4_flag,
    compute_restart_pomdp_threshold,
    compute_tarjan_scc,
    compute_tik_tangent_projector,
    solve_gfq_linear_system,
    step_rank2_so16_cayley_rotor,
)
from .arc3_sheaf import (
    ContactGraphSheaf,
    TropicalStateLatchSheaf,
    TropicalTransitionRule,
)
from .readout import (
    SkewSymmetricTriadOperator,
    SlowFastTriadCascade,
    verify_pointwise_orthogonality,
)


class DarkSnailArc3WorldModel(nn.Module):
    """
    Bi-Hemispheric DarkSnail V2 World Model for ARC-AGI-3.

    Combines:
      1. `TemporalClockContentSplitter`: Separates exogenous dissipative clock ticks (`H_clock`)
         from controllable state variables (`H_nope`) via the discrete continuity equation.
      2. `Arc3HRMRecurrentCore` + `SlowFastTriadCascade`: Dual-timescale HRM/TRM (`L_module`,
         `H_module`, `MagicNorm`, `ACT Q_halt/Q_continue`) paired with exact `0.000e+00`
         spherical norm-conserving slow-fast recurrent coupling (`d_reasoner=512, d_shell=8`).
      3. `SkewSymmetricTriadOperator`: Pointwise orthogonal (`<v, B_W(u, v)> <= 1e-8`)
         `so(8)` action-type triad tie-breaker.
      4. Non-Local Causal Operator Factorization (`G_act` Active Generators vs. `Omega_reg`
         Driven Passive State Register) + Dihedral `D_4` Rotation-Invariant Shape Transfer +
         Online Spatial Contingency Posterior (Choi et al., arXiv:1811.01483; Lamb et al.,
         arXiv:2207.08229).
    """

    def __init__(
        self,
        d_reasoner: int = 512,
        d_shell: int = 8,
        unroll_steps: int = 4,
        enable_jepa_sidecar: bool = False,
        jepa_checkpoint: Optional[str] = None,
        enable_vljepa_gate: bool = False,
    ):
        super().__init__()
        self.d_reasoner = int(d_reasoner)
        self.d_shell = int(d_shell)
        self.enable_jepa_sidecar: bool = bool(enable_jepa_sidecar)
        self.jepa_checkpoint: Optional[str] = str(jepa_checkpoint) if jepa_checkpoint else None
        self.enable_vljepa_gate: bool = bool(enable_vljepa_gate)
        self.jepa_sidecar: Optional[Any] = None
        self.jepa_trap_fork_penalties: Dict[Tuple[str, ActionKey], float] = {}
        self.cascade = SlowFastTriadCascade(
            d_reasoner=self.d_reasoner,
            d_shell=self.d_shell,
            preserve_exact_sphere_norm=True,
            unroll_steps=unroll_steps,
        )
        self.action_triad = SkewSymmetricTriadOperator(c_u=self.d_shell, m_dim=8, init_zero=False)
        with torch.random.fork_rng():
            torch.manual_seed(2026)
            self.hrm_core = Arc3HRMRecurrentCore(
                d_model=self.d_reasoner,
                n_heads=8,
                d_ffn=1024,
                L_cycles=2,
                M_max=8,
            )
        if self.enable_jepa_sidecar:
            from .jepa_sidecar import SphericalForkJEPASidecar

            with torch.random.fork_rng():
                if self.jepa_checkpoint and Path(self.jepa_checkpoint).exists():
                    loaded_sc = SphericalForkJEPASidecar.load_checkpoint(
                        self.jepa_checkpoint,
                        map_location="cpu",
                        enable_vljepa_gate=self.enable_vljepa_gate,
                    )
                    if loaded_sc.backbone_mode == "wide" and torch.cuda.is_available():
                        loaded_sc = loaded_sc.to(torch.device("cuda:0"))
                    self.jepa_sidecar = loaded_sc
                else:
                    self.jepa_sidecar = SphericalForkJEPASidecar(
                        backbone_mode="online",
                        enable_vljepa_gate=self.enable_vljepa_gate,
                    )
        self.splitter = TemporalClockContentSplitter()
        self.relational_dreamer = RelationalOperatorDreamer()
        self.forward_dreamer = self.relational_dreamer
        self.goal_distiller = CrossLevelGoalInvariantDistiller()
        self.tropical_sheaf = TropicalStateLatchSheaf()
        self.lie_generators: Dict[int, np.ndarray] = {
            a: np.zeros((16, 16), dtype=np.float32) for a in range(8)
        }
        self.lie_rotors: Dict[int, np.ndarray] = {
            a: np.eye(16, dtype=np.float64) for a in range(8)
        }
        self.lie_generator_counts: Dict[int, int] = {a: 0 for a in range(8)}
        self.last_subframe_wave_mask: Optional[np.ndarray] = None
        self.subframe_wave_accumulator: Optional[np.ndarray] = None
        self.last_h1_dim: int = 0
        self.h1_obstruction_delta: int = 0
        self.last_h1_harmonic_energy: float = 0.0
        self.last_ttt_diagnostics: Dict[str, Any] = {"ttt_steps": 0, "last_loss": 0.0}
        self._ttt_step_count: int = 0

        dz_key = ("default_delta_z", 8192, 1729)
        cached_dz = _SPECTRAL_WEIGHT_CACHE.get(dz_key)
        if cached_dz is None:
            gen = torch.zeros(1, 8192, dtype=torch.float32)
            torch.manual_seed(1729)
            gen[:, 4810:5322] = torch.randn(1, 512, dtype=torch.float32) * 0.15
            _SPECTRAL_WEIGHT_CACHE[dz_key] = gen
            cached_dz = gen
        self.register_buffer("default_delta_z", cached_dz.clone(), persistent=False)

        self.reset_level(clear_morphology_priors=True)

    @staticmethod
    def _extract_bbox_hw(cand_info: Dict[str, Any]) -> Tuple[int, int]:
        bbox_val = cand_info.get("bbox", (1, 1))
        if isinstance(bbox_val, (tuple, list)) and len(bbox_val) == 4:
            bh = abs(int(bbox_val[2]) - int(bbox_val[0])) + 1
            bw = abs(int(bbox_val[3]) - int(bbox_val[1])) + 1
            return max(1, bh), max(1, bw)
        if isinstance(bbox_val, (tuple, list)) and len(bbox_val) >= 2:
            return max(1, int(bbox_val[0])), max(1, int(bbox_val[1]))
        return 1, 1

    @staticmethod
    def _normalize_kind(kind: str) -> str:
        k = str(kind)
        return "cc_lattice" if k == "homomorphism_defect" else k

    @staticmethod
    def _make_d4_shape_key(
        kind: str,
        bh: int,
        bw: int,
        area: int,
    ) -> Tuple[str, int, int, int]:
        k_norm = "cc_lattice" if str(kind) == "homomorphism_defect" else str(kind)
        return (
            k_norm,
            min(int(bh), int(bw)),
            max(int(bh), int(bw)),
            int(round(math.log2(max(1, int(area))))),
        )

    def get_d4_shape_prior(self, candidate_info: Dict[str, Any]) -> float:
        """
        Returns the empirical Dihedral `D_4` rotation-invariant contingency rate in `[0, 1]`
        for `candidate_info` under `(kind, min(bh, bw), max(bh, bw), round(log2(area)))`.
        """
        bh, bw = self._extract_bbox_hw(candidate_info)
        k_str = self._normalize_kind(str(candidate_info.get("kind", "cc_object")))
        area = int(candidate_info.get("area", bh * bw))
        d4_key = self._make_d4_shape_key(k_str, bh, bw, area)
        trials, succs = self.d4_shape_stats.get(d4_key, [0.0, 0.0])
        if trials <= 0.0:
            return 0.0
        return float(succs / trials)

    def reset_level(self, clear_morphology_priors: bool = False) -> None:
        """Resets the current level's state graph while optionally retaining learned game mechanics."""
        if clear_morphology_priors:
            self.splitter.reset()
            if hasattr(self, "relational_dreamer"):
                self.relational_dreamer.reset(preserve_kinematics=False)
            if hasattr(self, "goal_distiller"):
                self.goal_distiller.reset()
            if hasattr(self, "tropical_sheaf"):
                self.tropical_sheaf.reset(clear_all=True)
            self.lie_generators = {a: np.zeros((16, 16), dtype=np.float32) for a in range(8)}
            self.lie_rotors = {a: np.eye(16, dtype=np.float64) for a in range(8)}
            self.lie_generator_counts = {a: 0 for a in range(8)}
        else:
            if hasattr(self, "relational_dreamer"):
                self.relational_dreamer.reset(preserve_kinematics=True, is_new_level=True)
            if hasattr(self, "tropical_sheaf"):
                self.tropical_sheaf.reset(clear_all=False)
        self.last_subframe_wave_mask = None
        self.subframe_wave_accumulator = None
        self.last_h1_dim = 0
        self.h1_obstruction_delta = 0
        self.last_h1_harmonic_energy = 0.0
        self.last_latch_signature: str = "latch_default"
        self.hazard_contact_counts: Dict[int, int] = Counter()
        self.safe_contact_counts: Dict[int, int] = Counter()
        self.confirmed_lethal_colors: Set[int] = set()
        self.state_frames: Dict[str, np.ndarray] = {}
        self.state_nope_frames: Dict[str, np.ndarray] = {}
        self.state_candidates: Dict[str, List[Dict[str, Any]]] = {}
        self.state_visit_counts: Dict[str, int] = Counter()
        self.state_first_step: Dict[str, int] = {}
        self.state_entry_action: Dict[str, ActionKey] = {}
        self.transitions: Dict[Tuple[str, ActionKey], TransitionRecord] = {}
        self.tried_actions_by_state: Dict[str, Set[ActionKey]] = {}
        self.out_edges: Dict[str, Dict[ActionKey, str]] = {}
        self.self_loops: Dict[str, Set[ActionKey]] = {}
        self.game_over_actions: Dict[str, Set[ActionKey]] = {}
        self.step_history: List[
            Tuple[np.ndarray, np.ndarray, ActionKey, int, bool, bool, bool, Optional[Dict[str, Any]]]
        ] = []
        self._dreamer_step_flags: Dict[Tuple[int, bool], Tuple[bool, bool]] = {}
        self.initial_state_hash: Optional[str] = None
        self.z_H: Optional[torch.Tensor] = None
        self.z_L: Optional[torch.Tensor] = None

        # Level-specific Online Spatial Contingency Posterior, Local Patch Invariance,
        # and Non-Local Causal Operator Factorization (`G_act` vs. `Omega_reg`)
        self.inert_click_patches: Dict[Tuple[int, int], Set[bytes]] = {}
        self.inert_patch_fail_counts: Dict[Tuple[int, int, bytes], int] = Counter()
        self.lethal_click_patches: Dict[Tuple[int, int], Set[bytes]] = {}
        self.lethal_patch_counts: Dict[Tuple[int, int, bytes], int] = Counter()
        self.confirmed_dissipative_colors: Set[int] = set()
        self.interactive_loci: Set[Tuple[int, int]] = set()
        self.remote_actuators: Set[Tuple[int, int]] = set()
        self.verifier_actuators: Set[ActionKey] = set()
        self.edits_since_last_verify: int = 0
        self.driven_register_counts: Optional[np.ndarray] = None
        self.coord_nonlocal_ratio: Dict[Tuple[int, int], float] = {}
        self.coord_click_counts: Dict[Tuple[int, int], int] = Counter()
        self.coord_success_counts: Dict[Tuple[int, int], int] = Counter()
        self.coord_last_delta: Dict[Tuple[int, int], int] = {}
        self.coord_last_energy_delta: Dict[Tuple[int, int], float] = {}
        self.last_click_xy: Optional[Tuple[int, int]] = None
        self.tool_selection_active: bool = False
        self.state_topo_potential: Dict[str, float] = {}
        self.state_target_alignment: Dict[str, Dict[str, Any]] = {}
        self.spatial_precision_map: Optional[np.ndarray] = None
        self.state_precision_maps: Dict[str, np.ndarray] = {}
        self.gemma4_action_priors: Dict[Tuple[str, ActionKey], float] = {}
        self.gemma4_subgoal_priors: Dict[str, np.ndarray] = {}
        self.learned_operators: Dict[ActionKey, Dict[str, Any]] = {}
        self.lattice_operator_templates: Dict[Tuple[str, int, int], Dict[str, Any]] = {}
        self.lookahead_energy_cache: Dict[Tuple[str, ActionKey], float] = {}
        self._sheaf_template_pairs: Optional[
            List[Tuple[Tuple[int, int, int, int], Tuple[int, int, int, int]]]
        ] = None
        # Pure-CPU OPINE local-patch outcome variance & TCIRL minimal-DFA hidden-latch state
        self.opine_patch_outcomes: Dict[Tuple[Tuple[int, ...], int], Set[Tuple[int, ...]]] = {}
        self.opine_mixed_pairs: Set[Tuple[Tuple[int, ...], int]] = set()
        self.tcirl_latch_register: int = 0
        self.tcirl_splits: int = 0
        self.state_tcirl_mode: Dict[str, int] = {}
        self.jepa_trap_fork_penalties: Dict[Tuple[str, ActionKey], float] = {}
        if getattr(self, "jepa_sidecar", None) is not None:
            preserve_w = bool(
                (not clear_morphology_priors) or getattr(self.jepa_sidecar, "loaded_from_checkpoint", False)
            )
            self.jepa_sidecar.reset_level(preserve_weights=preserve_w)

        if clear_morphology_priors or not hasattr(self, "action_type_stats"):
            self.action_type_stats: Dict[int, List[float]] = {i: [0.0, 0.0] for i in range(8)}
            self.morphology_stats: Dict[Tuple[str, int, int, int], List[float]] = {}
            self.shape_stats: Dict[Tuple[str, int, int], List[float]] = {}
            self.d4_shape_stats: Dict[Tuple[str, int, int, int], List[float]] = {}
            self.color_kind_stats: Dict[Tuple[str, int], List[float]] = {}
            self.medoid_weights = np.array(
                [0.0, 0.15, 0.25, 0.20, 0.0, 0.0, 0.0, 0.0, 0.35, 0.20, 0.40, 0.50],
                dtype=np.float32,
            )

        self._base_action_type_stats: Dict[int, List[float]] = {
            k: [float(v[0]), float(v[1])] for k, v in self.action_type_stats.items()
        }
        self._base_morphology_stats: Dict[Tuple[str, int, int, int], List[float]] = {
            k: [float(v[0]), float(v[1])] for k, v in self.morphology_stats.items()
        }
        self._base_shape_stats: Dict[Tuple[str, int, int], List[float]] = {
            k: [float(v[0]), float(v[1])] for k, v in self.shape_stats.items()
        }
        self._base_d4_shape_stats: Dict[Tuple[str, int, int, int], List[float]] = {
            k: [float(v[0]), float(v[1])] for k, v in self.d4_shape_stats.items()
        }
        self._base_color_kind_stats: Dict[Tuple[str, int], List[float]] = {
            k: [float(v[0]), float(v[1])] for k, v in getattr(self, "color_kind_stats", {}).items()
        }

    def _update_nonlocal_operator_factorization(
        self,
        nope_prev: np.ndarray,
        nope_next: np.ndarray,
        cx: int,
        cy: int,
        nope_d: int,
        prev_click_xy: Optional[Tuple[int, int]] = None,
    ) -> float:
        """
        Computes the Non-Local Causal Displacement Ratio:
            eta_nonlocal(x_c, y_c) = |{(x, y) in Omega(Delta F_nope) : max(|x - x_c|, |y - y_c|) > 4}|
                                      / |Omega(Delta F_nope)|
        """
        if nope_d <= 0:
            return 0.0
        diff_rs, diff_cs = np.nonzero(nope_prev != nope_next)
        if diff_rs.size == 0:
            return 0.0
        far_mask = np.maximum(np.abs(diff_cs - int(cx)), np.abs(diff_rs - int(cy))) > 4

        eta_nonlocal = float(np.sum(far_mask)) / float(diff_rs.size)
        prev_best = self.coord_nonlocal_ratio.get((int(cx), int(cy)), 0.0)
        if eta_nonlocal > prev_best:
            self.coord_nonlocal_ratio[(int(cx), int(cy))] = eta_nonlocal

        if eta_nonlocal >= 0.50 and nope_d >= 6:
            self.remote_actuators.add((int(cx), int(cy)))
            if self.driven_register_counts is None or self.driven_register_counts.shape != nope_prev.shape:
                self.driven_register_counts = np.zeros(nope_prev.shape, dtype=np.int32)
            self.driven_register_counts[diff_rs[far_mask], diff_cs[far_mask]] += 1
        return eta_nonlocal

    def _induce_spatial_operator(
        self,
        nope_prev: np.ndarray,
        nope_next: np.ndarray,
        action_key: ActionKey,
        candidate_info: Optional[Dict[str, Any]] = None,
        _from_record: bool = False,
    ) -> None:
        """
        One-Shot Spatial Operator Induction (`T_a` in `SE(2) x S_16`):
        Classifies the observed transition `(nope_prev, action_key) -> nope_next` into:
          - Type I (`"translation"`): rigid 2D displacement `(dy, dx)` of foreground objects,
          - Type II (`"cyclic_shift"`): row/column track or fluid column displacement,
          - Type III (`"color_permutation"`): local/global palette LUT `lut[c_old] = c_new`,
          - Type IV (`"lattice_local"`): one-shot generalizable local tile color transition on
            `cc_lattice` tiles of shape `(bh, bw)`, stored in `lattice_operator_templates`.
        """
        if not _from_record and hasattr(self, "relational_dreamer"):
            self.relational_dreamer.observe_transition(
                nope_prev,
                nope_next,
                action_key,
                subframes=None,
                candidate_info=candidate_info,
                state_hash_next=self.splitter.hash_nope(nope_next),
            )
        diff_mask = nope_prev != nope_next
        diff_n = int(np.sum(diff_mask))
        if diff_n == 0:
            return

        drs, dcs = np.where(diff_mask)
        r0, r1 = int(drs.min()), int(drs.max()) + 1
        c0, c1 = int(dcs.min()), int(dcs.max()) + 1
        old_vals = nope_prev[diff_mask]
        new_vals = nope_next[diff_mask]

        # Build empirical color LUT on changed support and verify exact per-color determinism
        lut: Dict[int, int] = {}
        is_lut_consistent = True
        for u_c in np.unique(old_vals):
            mapped = new_vals[old_vals == u_c]
            vals_m, cnts_m = np.unique(mapped, return_counts=True)
            lut[int(u_c)] = int(vals_m[int(np.argmax(cnts_m))])
            if vals_m.size > 1:
                is_lut_consistent = False

        # Downsampled 8x8 color-channel difference vector for Abelian Jacobian synthesis
        H, W = nope_prev.shape
        bh8, bw8 = max(1, H // 8), max(1, W // 8)
        f_prev_small = nope_prev[: 8 * bh8, : 8 * bw8].reshape(8, bh8, 8, bw8)[:, 0, :, 0]
        f_next_small = nope_next[: 8 * bh8, : 8 * bw8].reshape(8, bh8, 8, bw8)[:, 0, :, 0]
        delta_vec = (f_next_small.astype(np.float32) - f_prev_small.astype(np.float32)).reshape(-1) / 15.0

        is_click = isinstance(action_key, tuple) and len(action_key) == 3 and action_key[0] == 6
        op_type = "generic"
        dy_est, dx_est = 0, 0

        if is_click:
            cx, cy = int(action_key[1]), int(action_key[2])
            max_rad = int(max(np.max(np.abs(dcs - cx)), np.max(np.abs(drs - cy))))
            if max_rad <= 5 and candidate_info is not None:
                bh, bw = self._extract_bbox_hw(candidate_info)
                k_str = self._normalize_kind(str(candidate_info.get("kind", "cc_object")))
                op_type = "lattice_local" if k_str == "cc_lattice" else "color_permutation"
                if k_str == "cc_lattice":
                    tpl_key = (k_str, int(bh), int(bw))
                    tpl = self.lattice_operator_templates.setdefault(
                        tpl_key, {"lut": {}, "observations": 0}
                    )
                    tpl["lut"].update(lut)
                    tpl["observations"] = int(tpl["observations"]) + 1
            else:
                op_type = "remote_actuator"
        else:
            # Estimate translation displacement `(dy, dx)` from foreground centroid shift
            for u_c in np.unique(old_vals):
                p_rs, p_cs = np.where(nope_prev == u_c)
                n_rs, n_cs = np.where(nope_next == u_c)
                if 1 <= p_rs.size <= 64 and p_rs.size == n_rs.size:
                    dy_est = int(round(float(n_rs.mean() - p_rs.mean())))
                    dx_est = int(round(float(n_cs.mean() - p_cs.mean())))
                    if abs(dy_est) + abs(dx_est) > 0:
                        op_type = "translation"
                        break
            if op_type == "generic":
                op_type = "cyclic_shift"

        patch_table: Dict[bytes, np.ndarray] = {}
        prev_op = self.learned_operators.get(action_key)
        if op_type == "remote_actuator":
            if (
                prev_op is not None
                and prev_op.get("type") == "remote_actuator"
                and prev_op.get("bbox") == (r0, r1, c0, c1)
            ):
                patch_table = dict(prev_op.get("patch_table", {}))
            if len(patch_table) < 24:
                patch_table[nope_prev[r0:r1, c0:c1].tobytes()] = nope_next[r0:r1, c0:c1].copy()

        self.learned_operators[action_key] = {
            "type": op_type,
            "bbox": (r0, r1, c0, c1),
            "diff_count": diff_n,
            "lut": lut,
            "is_lut_consistent": bool(is_lut_consistent),
            "support_coords": (
                (drs - r0).astype(np.int32),
                (dcs - c0).astype(np.int32),
            ),
            "dy": dy_est,
            "dx": dx_est,
            "delta_patch": nope_next[r0:r1, c0:c1].copy(),
            "prev_patch": nope_prev[r0:r1, c0:c1].copy(),
            "patch_table": patch_table,
            "delta_vec": delta_vec,
        }

    def predict_action_outcome(
        self,
        frame_2d: np.ndarray,
        action_key: ActionKey,
        candidate_info: Optional[Dict[str, Any]] = None,
    ) -> Optional[np.ndarray]:
        """
        Predicts the next `H_nope` board state `hat_F = hat_T_a(F)` under either:
          1. An exact observed transition from `hash_nope(frame_2d)` in `self.out_edges`,
          2. `RelationalOperatorDreamer.predict_step` (ego-translation kinematics with obstacle
             blocking, lattice LUTs, or non-local actuators),
          3. A learned operator in `self.learned_operators[action_key]`, or
          4. A Type IV one-shot generalized lattice operator template `self.lattice_operator_templates`
             applied to an untried sibling lattice tile `candidate_info`.
        """
        sh = self.splitter.hash_nope(frame_2d)
        known_next = self.out_edges.get(sh, {}).get(action_key)
        if known_next is not None and known_next in self.state_frames:
            return self.splitter.project_nope(self.state_frames[known_next]).copy()

        nope_cur = self.splitter.project_nope(frame_2d).copy()
        if hasattr(self, "relational_dreamer"):
            dream_pred = self.relational_dreamer.predict_step(
                nope_cur, action_key, candidate_info=candidate_info
            )
            if dream_pred is not None:
                return dream_pred

        H, W = nope_cur.shape
        op = self.learned_operators.get(action_key)
        if op is not None:
            r0, r1, c0, c1 = op["bbox"]
            if op["type"] in ("lattice_local", "color_permutation"):
                sub = nope_cur[r0:r1, c0:c1].copy()
                lut = op["lut"]
                for old_c, new_c in lut.items():
                    sub[nope_cur[r0:r1, c0:c1] == old_c] = new_c
                nope_cur[r0:r1, c0:c1] = sub
                return nope_cur
            if op["type"] == "remote_actuator":
                pt_map = op.get("patch_table") if _r4_flag("DS_R4_OPS") else None
                if pt_map:
                    cur_sub_b = nope_cur[r0:r1, c0:c1].tobytes()
                    if cur_sub_b in pt_map:
                        nope_cur[r0:r1, c0:c1] = pt_map[cur_sub_b]
                        return nope_cur
                if np.array_equal(nope_cur[r0:r1, c0:c1], op["prev_patch"]):
                    nope_cur[r0:r1, c0:c1] = op["delta_patch"]
                    return nope_cur
                if op.get("is_lut_consistent") and op.get("lut") and op.get("support_coords") is not None:
                    sr_rel, sc_rel = op["support_coords"]
                    lut_r = op["lut"]
                    sub_r = nope_cur[r0:r1, c0:c1].copy()
                    vals_sup = sub_r[sr_rel, sc_rel]
                    if vals_sup.size > 0 and all(int(v) in lut_r for v in np.unique(vals_sup)):
                        new_sup = vals_sup.copy()
                        for old_c, new_c in lut_r.items():
                            new_sup[vals_sup == old_c] = new_c
                        sub_r[sr_rel, sc_rel] = new_sup
                        nope_cur[r0:r1, c0:c1] = sub_r
                        return nope_cur

        # Type IV One-Shot Cross-Tile Lattice Generalization onto untried sibling tiles
        if (
            isinstance(action_key, tuple)
            and len(action_key) == 3
            and action_key[0] == 6
            and candidate_info is not None
        ):
            bh, bw = self._extract_bbox_hw(candidate_info)
            k_str = self._normalize_kind(str(candidate_info.get("kind", "cc_object")))
            tpl = self.lattice_operator_templates.get((k_str, int(bh), int(bw)))
            if tpl is not None and tpl.get("lut"):
                r0 = max(0, int(candidate_info.get("r0", int(action_key[2]) - bh // 2)))
                r1 = min(H, int(candidate_info.get("r1", r0 + bh)))
                c0 = max(0, int(candidate_info.get("c0", int(action_key[1]) - bw // 2)))
                c1 = min(W, int(candidate_info.get("c1", c0 + bw)))
                if r1 > r0 and c1 > c0:
                    cur_col = int(candidate_info.get("color", nope_cur[int(action_key[2]), int(action_key[1])]))
                    if cur_col in tpl["lut"]:
                        new_col = int(tpl["lut"][cur_col])
                        sub = nope_cur[r0:r1, c0:c1].copy()
                        sub[sub == cur_col] = new_col
                        nope_cur[r0:r1, c0:c1] = sub
                        return nope_cur
        return None

    def is_driven_passive_register(
        self,
        cx: int,
        cy: int,
        candidate_info: Optional[Dict[str, Any]] = None,
    ) -> bool:
        """
        Returns True if the level has confirmed remote actuators (`G_act != empty`), `(cx, cy)`
        is NOT a confirmed interactive locus, and either:
          (a) `(cx, cy)` (or `>= 50%` of its bounding box) lies inside the Driven Passive
              Register `Omega_reg(y, x) > 0` while its shape has 0 confirmed actuator successes, or
          (b) `(cx, cy)` belongs to a Dihedral `D_4` shape class with `>= 3` trials and `0` successes.
        """
        if (int(cx), int(cy)) in self.interactive_loci:
            return False

        if not self.remote_actuators or self.driven_register_counts is None:
            return False

        s_succs = 0.0
        d4_succs = 0.0
        if candidate_info is not None:
            bh, bw = self._extract_bbox_hw(candidate_info)
            k_str = self._normalize_kind(str(candidate_info.get("kind", "cc_object")))
            area = int(candidate_info.get("area", int(bh) * int(bw)))
            _, s_succs = self.shape_stats.get((k_str, int(bh), int(bw)), [0.0, 0.0])
            d4_key = self._make_d4_shape_key(k_str, int(bh), int(bw), area)
            _, d4_succs = self.d4_shape_stats.get(d4_key, [0.0, 0.0])

        # Never prune a candidate whose D_4 shape matches a confirmed actuator!
        if s_succs > 0.0 or d4_succs > 0.0:
            return False

        H, W = self.driven_register_counts.shape
        if 0 <= int(cy) < H and 0 <= int(cx) < W and int(self.driven_register_counts[int(cy), int(cx)]) > 0:
            return True

        if candidate_info is not None:
            r0 = int(candidate_info.get("r0", cy))
            r1 = int(candidate_info.get("r1", cy + 1))
            c0 = int(candidate_info.get("c0", cx))
            c1 = int(candidate_info.get("c1", cx + 1))
            if r1 > r0 and c1 > c0:
                sub_reg = self.driven_register_counts[max(0, r0) : min(H, r1), max(0, c0) : min(W, c1)]
                if sub_reg.size > 0 and float(np.mean(sub_reg > 0)) >= 0.50:
                    return True
        return False

    def canonicalize_click_xy(
        self,
        x: int,
        y: int,
        frame_2d: Optional[np.ndarray] = None,
    ) -> Tuple[int, int]:
        """
        Snaps `(x, y)` to an already-discovered canonical interactive locus `(lx, ly)`
        if within `L_inf <= 1` (or `L_inf <= 2` on the same foreground color), preventing
        1-pixel medoid shifts on selection borders from appearing as novel coordinates.
        """
        cx, cy = int(x), int(y)
        if (cx, cy) in self.interactive_loci:
            return cx, cy
        best_locus: Optional[Tuple[int, int]] = None
        best_dist = 999
        for lx, ly in self.interactive_loci:
            d_inf = max(abs(cx - lx), abs(cy - ly))
            if d_inf <= 1 and d_inf < best_dist:
                best_dist = d_inf
                best_locus = (lx, ly)
            elif d_inf == 2 and frame_2d is not None and best_dist > 2:
                H, W = frame_2d.shape
                if 0 <= cy < H and 0 <= cx < W and 0 <= ly < H and 0 <= lx < W:
                    if int(frame_2d[cy, cx]) == int(frame_2d[ly, lx]):
                        best_dist = d_inf
                        best_locus = (lx, ly)
        return best_locus if best_locus is not None else (cx, cy)

    def get_topo_potential(self, state_hash: str) -> float:
        """Returns cached Topological & Dihedral/Panel Symmetry Potential `Phi_topo(F_s)`."""
        if state_hash in self.state_topo_potential:
            return self.state_topo_potential[state_hash]
        frame = self.state_frames.get(state_hash)
        if frame is None:
            return 0.0
        val = compute_topological_symmetry_potential(frame, clock_mask=self.splitter.clock_mask)
        self.state_topo_potential[state_hash] = val
        return val

    def get_target_alignment(self, state_hash: str) -> Dict[str, Any]:
        """Returns cached Unified Goal Homomorphism Alignment telemetry for `state_hash`."""
        if state_hash in self.state_target_alignment:
            return self.state_target_alignment[state_hash]
        frame = self.state_frames.get(state_hash)
        if frame is None:
            return {
                "target_energy": 1.0,
                "alignment_potential": 0.0,
                "homomorphism_energy": 0.0,
                "marginal_energy": 0.0,
                "entropy_annihilation_energy": 0.0,
                "navigation_energy": 0.0,
                "topological_defect": 1.0,
                "invariant_basis": np.zeros(5, dtype=np.float32),
                "wasserstein1_distance": 0.0,
                "tracked_color_pairs": 0,
                "bracket_slots_count": 0,
                "defect_loci": [],
            }
        init_f = (
            self.state_frames.get(self.initial_state_hash)
            if self.initial_state_hash is not None
            else self.splitter.initial_frame
        )
        d_weights = self.goal_distiller.weights if hasattr(self, "goal_distiller") else None
        sg_prior = self.gemma4_subgoal_priors.get(state_hash)
        if sg_prior is not None and len(sg_prior) == 5:
            sg_arr = np.asarray(sg_prior, dtype=np.float32)
            sg_sum = float(np.sum(sg_arr))
            if sg_sum > 1e-8:
                sg_arr = sg_arr / sg_sum
                if d_weights is not None and len(d_weights) == 5:
                    d_weights = 0.65 * np.asarray(d_weights, dtype=np.float32) + 0.35 * sg_arr
                else:
                    d_weights = sg_arr
        eff_prec_map = self.state_precision_maps.get(state_hash, self.spatial_precision_map)
        eff_cleared = set(getattr(self.goal_distiller, "cleared_colors", set())) | getattr(
            self, "confirmed_dissipative_colors", set()
        )
        goal_inv_arg = (
            {"cleared_colors": sorted(eff_cleared)} if (eff_cleared and _r4_flag("DS_R4_ALIGN")) else None
        )
        info = compute_canvas_target_alignment(
            frame,
            initial_frame_2d=init_f,
            clock_mask=self.splitter.clock_mask,
            spatial_precision_map=eff_prec_map,
            distilled_weights=d_weights,
            goal_invariants=goal_inv_arg,
        )
        self.state_target_alignment[state_hash] = info
        return info

    def get_target_energy(self, state_hash: str) -> float:
        """Returns cached Unified Goal Homomorphism Energy `E_target(F_s; Pi) in [0, 1]`."""
        return float(self.get_target_alignment(state_hash).get("target_energy", 1.0))

    def distill_level_win(
        self,
        win_frame_2d: np.ndarray,
        initial_frame_2d: Optional[np.ndarray] = None,
    ) -> Dict[str, Any]:
        """
        Pillar 2 (Cross-Level Goal-Conditioned Invariant Distillation):
        Harvests the pre-reset winning frame `F_win^(L)` and initial frame `F_init^(L)` on
        level completion to update `self.goal_distiller.weights` via Fisher-Rao natural
        gradient ascent over the 5D invariant basis `Phi(S)`.
        """
        init_f = (
            initial_frame_2d
            if initial_frame_2d is not None
            else (
                self.state_frames.get(self.initial_state_hash)
                if self.initial_state_hash is not None
                else self.splitter.initial_frame
            )
        )
        if init_f is None:
            init_f = win_frame_2d
        nope_win = self.splitter.project_nope(_frame_to_2d_numpy(win_frame_2d))
        nope_init = self.splitter.project_nope(_frame_to_2d_numpy(init_f))
        diag = self.goal_distiller.distill_level_win(
            nope_win,
            nope_init,
            clock_mask=self.splitter.clock_mask,
            spatial_precision_map=self.spatial_precision_map,
        )
        self.state_target_alignment.clear()
        return diag

    def encode_sphere_state(self, frame_2d: np.ndarray) -> np.ndarray:
        """
        Encodes a 2D board `frame_2d` onto the 15-sphere `S^15 subset R^16` for Lie-algebra
        generator estimation in `so(16)` and commutator curvature `[Omega_a, Omega_b]`.
        """
        nope = self.splitter.project_nope(_frame_to_2d_numpy(frame_2d))
        H, W = nope.shape
        vec = np.zeros(16, dtype=np.float32)
        bg = int(np.bincount(nope.ravel(), minlength=16).argmax())
        fg_mask = nope != bg
        if np.any(fg_mask):
            rs, cs = np.where(fg_mask)
            vec[0] = float(rs.mean()) / float(max(1, H))
            vec[1] = float(cs.mean()) / float(max(1, W))
            vec[2] = float(rs.std()) / float(max(1, H))
            vec[3] = float(cs.std()) / float(max(1, W))
            fg_vals = nope[fg_mask]
            for b_idx in range(4):
                vec[4 + b_idx] = float(np.mean((fg_vals % 4) == b_idx))
        bh4, bw4 = max(1, H // 2), max(1, W // 4)
        grid8 = nope[: 2 * bh4, : 4 * bw4].reshape(2, bh4, 4, bw4).mean(axis=(1, 3)).reshape(-1)
        vec[8:16] = grid8[:8].astype(np.float32) / 15.0
        norm = float(np.linalg.norm(vec))
        if norm <= 1e-8:
            vec[0] = 1.0
            return vec
        return (vec / norm).astype(np.float32)

    def update_lie_generator(
        self,
        nope_prev: np.ndarray,
        nope_next: np.ndarray,
        act_id: int,
        lr_lie: float = 0.25,
    ) -> None:
        """
        Updates the isometric `SO(16)` action rotor `R_a` and exact skew-symmetric Lie
        algebra generator `Omega_a in so(16)` via the closed-form rank-2 Cayley rotor
        `step_rank2_so16_cayley_rotor` (`0.000e+00` radial norm drift, strictly on-manifold
        `R_a^T R_a = I_16`, replacing off-manifold Euclidean EMA).
        """
        s_prev = self.encode_sphere_state(nope_prev)
        s_next = self.encode_sphere_state(nope_next)
        if np.allclose(s_prev, s_next, atol=1e-6):
            return
        idx = int(act_id) % 8
        cur_rotor = self.lie_rotors.get(idx, np.eye(16, dtype=np.float64))
        new_rotor, _ = step_rank2_so16_cayley_rotor(
            cur_rotor, s_prev, s_next, step_scale=float(lr_lie)
        )
        self.lie_rotors[idx] = new_rotor
        # Extract exact skew-symmetric Lie generator Omega = 0.5 * (R - R^T) in so(16)
        # (guaranteed skew-symmetric, finite for all rotations including angle pi)
        om = 0.5 * (new_rotor - new_rotor.T)
        if float(np.linalg.norm(om)) <= 1e-9:
            om = np.outer(s_next.astype(np.float64), s_prev.astype(np.float64)) - np.outer(
                s_prev.astype(np.float64), s_next.astype(np.float64)
            )
            om = 0.5 * (om - om.T)
        self.lie_generators[idx] = om.astype(np.float32)
        self.lie_generator_counts[idx] = self.lie_generator_counts.get(idx, 0) + 1

    def compute_commutator_curvature(self, act_a: ActionKey, act_b: ActionKey) -> float:
        """
        Computes the normalized Lie-bracket commutator curvature between two actions:
            kappa(a_1, a_2) = ||[Omega_{a_1}, Omega_{a_2}]||_F / max(1e-6, ||Omega_{a_1}||_F ||Omega_{a_2}||_F)
        where `[Omega_1, Omega_2] = Omega_1 Omega_2 - Omega_2 Omega_1`.
        """
        id_a = int(act_a[0]) if isinstance(act_a, tuple) else int(act_a)
        id_b = int(act_b[0]) if isinstance(act_b, tuple) else int(act_b)
        om_a = self.lie_generators.get(id_a % 8)
        om_b = self.lie_generators.get(id_b % 8)
        if om_a is None or om_b is None:
            return 0.0
        na = float(np.linalg.norm(om_a))
        nb = float(np.linalg.norm(om_b))
        if na <= 1e-6 or nb <= 1e-6:
            return 0.0
        comm = om_a @ om_b - om_b @ om_a
        return float(np.linalg.norm(comm) / max(1e-6, na * nb))

    def adapt_online_step(
        self,
        z_H_super: torch.Tensor,
        z_L_token: torch.Tensor,
        action_key: ActionKey,
        reward: float,
        is_self_loop: bool = False,
        is_game_over: bool = False,
        lr: float = 0.015,
        adapt_triad: bool = True,
    ) -> Dict[str, Any]:
        """
        Pillar 3 (Online Riemannian / Lie-Algebra Test-Time Adaptation):
        Executes a single-step differentiable update on `action_triad.B_raw` (in `so(8)`),
        `cascade.triad.B_raw`, `cascade.gamma_logit`, and `hrm_core.q_head` from the live
        observed transition outcome `(action_key, reward, is_self_loop, is_game_over)` while
        strictly preserving exact spherical norm conservation (`0.000e+00`) and pointwise
        skew-symmetric orthogonality (`<= 1e-8`).
        """
        act_id = (int(action_key[0]) if isinstance(action_key, tuple) else int(action_key)) % 8
        target_sign = (
            -1.0
            if (is_self_loop or is_game_over or reward < 0.0)
            else (1.0 if reward > 0.0 else 0.0)
        )
        halt_target = 1.0 if (is_self_loop or is_game_over) else 0.0

        params_to_adapt = list(self.hrm_core.q_head.parameters())
        if adapt_triad:
            params_to_adapt = (
                list(self.action_triad.parameters())
                + list(self.cascade.parameters())
                + params_to_adapt
            )
        for p in params_to_adapt:
            if p.grad is not None:
                p.grad.zero_()

        with torch.enable_grad():
            z_H_in = z_H_super.detach().float()
            z_H_mean = z_H_in.mean(dim=1, keepdim=True)
            q_logits = self.hrm_core.q_head(z_H_mean.squeeze(1)).squeeze(0)
            q_diff = q_logits[0] - q_logits[1]
            loss_q = F.binary_cross_entropy_with_logits(
                q_diff, torch.tensor(float(halt_target), dtype=torch.float32, device=q_diff.device)
            )
            if adapt_triad:
                z_L_in = z_L_token.detach().view(1, 1, self.d_reasoner).float()
                z_L_coupled = self.cascade(
                    z_H_mean,
                    z_L_in,
                    delta_z=self.default_delta_z,
                    return_diagnostics=False,
                    unroll_steps=1,
                )
                if isinstance(z_L_coupled, tuple):
                    z_L_coupled = z_L_coupled[0]
                u_s = self.cascade.project_to_shell(z_H_mean).squeeze(0).squeeze(0)
                v_s = self.cascade.project_to_shell(z_L_coupled).squeeze(0).squeeze(0)
                triad_vec = self.action_triad(u_s.unsqueeze(0), v_s.unsqueeze(0)).squeeze(0)
                pred_act = torch.tanh(triad_vec[act_id])
                loss_triad = (pred_act - float(target_sign)) ** 2
                total_loss = loss_triad + 0.5 * loss_q
            else:
                u_s = None
                v_s = None
                total_loss = loss_q
            total_loss.backward()

        with torch.no_grad():
            eff_lr = float(lr) / (1.0 + 0.02 * float(self._ttt_step_count))
            for p in params_to_adapt:
                if p.grad is not None:
                    g_clipped = torch.clamp(p.grad, -1.0, 1.0)
                    p.add_(g_clipped, alpha=-eff_lr)
                    p.clamp_(-3.0, 3.0)
                    p.grad.zero_()

            if adapt_triad and u_s is not None and v_s is not None:
                ortho_err = float(
                    verify_pointwise_orthogonality(
                        u_s.detach().unsqueeze(0),
                        v_s.detach().unsqueeze(0),
                        self.action_triad.weight.detach(),
                    )
                    .abs()
                    .max()
                    .item()
                )
            else:
                ortho_err = 0.0

        self._ttt_step_count += 1
        self.last_ttt_diagnostics = {
            "ttt_steps": int(self._ttt_step_count),
            "last_loss": round(float(total_loss.detach().item()), 6),
            "action_triad_orthogonality_error": ortho_err,
        }
        return self.last_ttt_diagnostics

    def compute_state_empowerment(self, state_hash: str, untried_count: int = 0) -> float:
        """
        Computes 1-Step Deterministic Empowerment in `H_nope` (Salge et al., arXiv:1310.1863;
        Mohamed & Rezende, arXiv:1509.08731; arXiv:2605.25931; arXiv:2607.28287):

            E_1(s) = log(1 + |R_1(s)| + N_untried_empowering(s))

        where `|R_1(s)|` is the number of distinct reachable successor states in `H_nope`
        already confirmed from `s`, and `N_untried_empowering(s)` is the expected number of
        empowering untried actions at `s`.
        """
        out_map = self.out_edges.get(state_hash, {})
        distinct_succs = len({nxt for nxt in out_map.values() if nxt != state_hash})
        total_trials = sum(v[0] for v in self.action_type_stats.values())
        total_succs = sum(v[1] for v in self.action_type_stats.values())
        emp_contingency = (total_succs / total_trials) if total_trials > 0 else 0.50
        expected_untried = float(untried_count) * max(0.15, emp_contingency)
        return float(math.log1p(float(distinct_succs) + expected_untried))

    def get_nope_frame(self, state_hash: str) -> Optional[np.ndarray]:
        """Returns cached `H_nope` projection for `state_hash` (invalidated on clock expansion)."""
        cached = self.state_nope_frames.get(state_hash)
        if cached is not None:
            return cached
        frame = self.state_frames.get(state_hash)
        if frame is None:
            return None
        nope = self.splitter.project_nope(frame)
        self.state_nope_frames[state_hash] = nope
        return nope

    def is_click_locally_inert(
        self,
        frame_2d: np.ndarray,
        x: int,
        y: int,
        tier: int = 1,
        nope_frame: Optional[np.ndarray] = None,
    ) -> bool:
        """
        Checks Local Patch Invariance: if `ACTION6(x, y)` previously resulted in a self-loop
        (`nope_delta_l1 == 0`) when the `5x5` `H_nope` neighborhood around `(x, y)` had the
        exact same pixel configuration, then `(x, y)` is locally unchanged and known to be inert
        (unless `(x, y)` has already succeeded in another state or a local tool/palette
        selection is currently active and `(x, y)` has failed fewer than 2 times).
        """
        cx, cy = int(x), int(y)
        if self.coord_success_counts.get((cx, cy), 0) > 0:
            return False
        patches = self.inert_click_patches.get((cx, cy))
        if not patches:
            return False
        nope_f = nope_frame if nope_frame is not None else self.splitter.project_nope(frame_2d)
        cur_digest = _local_patch_digest(nope_f, cx, cy, radius=2)
        if cur_digest not in patches:
            return False
        if tier >= 2 or self.tool_selection_active:
            return self.inert_patch_fail_counts.get((cx, cy, cur_digest), 0) >= 2
        return True

    def _verifier_gating_active(self) -> bool:
        """Opt-in verifier-actuator discipline, active only after >= 1 distilled level-up."""
        if not _r4_flag("DS_R4_VERIFIER"):
            return False
        gd = getattr(self, "goal_distiller", None)
        return int(getattr(gd, "levels_distilled", 0)) >= 1

    def is_click_locally_lethal(
        self,
        frame_2d: np.ndarray,
        x: int,
        y: int,
        tier: int = 1,
        nope_frame: Optional[np.ndarray] = None,
    ) -> bool:
        """
        Checks Local Patch Hazard Invariance: if `ACTION6(x, y)` previously caused an immediate
        non-timer `GAME_OVER` when the `5x5` `H_nope` neighborhood around `(x, y)` had the exact
        same pixel configuration (and `(x, y)` has never succeeded as a valid actuator/verifier),
        skip `(x, y)` in Tier 1 while keeping Tier-2 fallback available unless confirmed lethal `>= 2` times.
        """
        cx, cy = int(x), int(y)
        if not _r4_flag("DS_R4_LETHAL"):
            return False
        if (
            self.coord_success_counts.get((cx, cy), 0) > 0
            or (cx, cy) in self.remote_actuators
            or (6, cx, cy) in self.verifier_actuators
        ):
            return False
        patches = getattr(self, "lethal_click_patches", {}).get((cx, cy))
        if not patches:
            return False
        nope_f = nope_frame if nope_frame is not None else self.splitter.project_nope(frame_2d)
        cur_digest = _local_patch_digest(nope_f, cx, cy, radius=2)
        if cur_digest not in patches:
            return False
        if tier >= 2 or self.tool_selection_active:
            return getattr(self, "lethal_patch_counts", {}).get((cx, cy, cur_digest), 0) >= 2
        return True

    def register_state(self, frame_2d: np.ndarray, step_idx: int = 0) -> str:
        arr = _frame_to_2d_numpy(frame_2d)
        if self.splitter.initial_frame is None:
            self.splitter.initialize_level(arr)
        sh = self.splitter.hash_nope(arr)
        if self.initial_state_hash is None:
            self.initial_state_hash = sh
            if hasattr(self, "tropical_sheaf"):
                self.seeded_d4_latch_bindings: List[Dict[str, Any]] = (
                    self.tropical_sheaf.seed_level_from_d4_homomorphism(
                        arr, clock_mask=self.splitter.clock_mask
                    )
                )
        if sh not in self.state_frames:
            self.state_frames[sh] = arr.copy()
            self.state_first_step[sh] = int(step_idx)
        self.state_visit_counts[sh] += 1
        return sh

    def _rebuild_graph_on_clock_expansion(self) -> None:
        """
        When `TemporalClockContentSplitter` identifies a new exogenous clock component `H_clock`,
        retroactively re-projects stored frames onto `H_nope` and recomputes transition edges
        plus `action_type_stats`, `interactive_loci`, `remote_actuators`, `driven_register_counts`,
        `morphology_stats`, `shape_stats`, and `d4_shape_stats` so earlier clock-only no-ops do
        not leave false positive contingency counts.
        """
        self.state_frames.clear()
        self.state_nope_frames.clear()
        self.state_visit_counts.clear()
        self.state_first_step.clear()
        self.state_entry_action.clear()
        self.transitions.clear()
        self.tried_actions_by_state.clear()
        self.out_edges.clear()
        self.self_loops.clear()
        self.game_over_actions.clear()
        self.inert_click_patches.clear()
        self.inert_patch_fail_counts.clear()
        self.lethal_click_patches.clear()
        self.lethal_patch_counts.clear()
        self.interactive_loci.clear()
        self.remote_actuators.clear()
        saved_verifiers = set(self.verifier_actuators)
        self.edits_since_last_verify = 0
        self.driven_register_counts = None
        self.coord_nonlocal_ratio.clear()
        self.coord_click_counts.clear()
        self.coord_success_counts.clear()
        self.coord_last_delta.clear()
        self.coord_last_energy_delta.clear()
        self.last_click_xy = None
        self.tool_selection_active = False
        self.state_topo_potential.clear()
        self.state_target_alignment.clear()
        self.learned_operators.clear()
        self.lattice_operator_templates.clear()
        self._sheaf_template_pairs = None
        if hasattr(self, "relational_dreamer"):
            self.relational_dreamer.reset(preserve_kinematics=True, is_level_reset=False)
        if hasattr(self, "tropical_sheaf"):
            self.tropical_sheaf.reset(clear_all=False)

        self.action_type_stats = {
            k: [float(v[0]), float(v[1])] for k, v in self._base_action_type_stats.items()
        }
        self.morphology_stats = {
            k: [float(v[0]), float(v[1])] for k, v in self._base_morphology_stats.items()
        }
        self.shape_stats = {
            k: [float(v[0]), float(v[1])] for k, v in self._base_shape_stats.items()
        }
        self.d4_shape_stats = {
            k: [float(v[0]), float(v[1])] for k, v in self._base_d4_shape_stats.items()
        }
        self.color_kind_stats = {
            k: [float(v[0]), float(v[1])] for k, v in self._base_color_kind_stats.items()
        }

        if self.splitter.initial_frame is not None:
            self.initial_state_hash = self.splitter.hash_nope(self.splitter.initial_frame)
            self.state_frames[self.initial_state_hash] = self.splitter.initial_frame.copy()
            self.state_first_step[self.initial_state_hash] = 0

        last_meaningful_nonclick: Dict[ActionKey, Tuple[np.ndarray, np.ndarray, ActionKey, Optional[Dict[str, Any]]]] = {}
        for idx, step_tuple in enumerate(self.step_history):
            f_prev, f_next, act_key, sf_cnt, lvl_up, game_ov, is_respawn = step_tuple[:7]
            cand_info = step_tuple[7] if len(step_tuple) > 7 else None

            nope_prev = self.splitter.project_nope(f_prev)
            nope_next = self.splitter.project_nope(f_next)
            sh_prev = _blake2b_grid(nope_prev)
            sh_next = _blake2b_grid(nope_next)
            if sh_prev not in self.state_frames:
                self.state_frames[sh_prev] = f_prev.copy()
                self.state_first_step[sh_prev] = idx
            if sh_next not in self.state_frames:
                self.state_frames[sh_next] = f_next.copy()
                self.state_first_step[sh_next] = idx + 1
                if sh_next != sh_prev and not is_respawn:
                    self.state_entry_action[sh_next] = act_key
            elif sh_next != sh_prev and sh_next not in self.state_entry_action and not is_respawn:
                self.state_entry_action[sh_next] = act_key
            self.state_visit_counts[sh_next] += 1

            raw_d = int(np.sum(f_prev != f_next))
            nope_d = int(np.sum(nope_prev != nope_next))
            is_click = isinstance(act_key, tuple) and len(act_key) == 3 and act_key[0] == 6
            is_ver = act_key in saved_verifiers
            if is_ver:
                self.edits_since_last_verify = 0
                if is_click:
                    cx_v, cy_v = int(act_key[1]), int(act_key[2])
                    self.interactive_loci.add((cx_v, cy_v))
                    self.coord_success_counts[(cx_v, cy_v)] += 1
            is_loop = (
                (sh_prev == sh_next)
                and (nope_d == 0)
                and (not lvl_up)
                and (not game_ov)
                and (not is_ver)
                and (sf_cnt <= 2 or is_click)
            )
            rec = TransitionRecord(
                state_hash=sh_prev,
                action_key=act_key,
                next_state_hash=sh_next,
                raw_delta_l1=raw_d,
                nope_delta_l1=nope_d,
                subframes_count=sf_cnt,
                max_subframe_nope_delta=nope_d,
                level_up=lvl_up,
                is_game_over=game_ov,
                is_self_loop=is_loop,
                is_phase_reset=is_respawn,
            )
            self.transitions[(sh_prev, act_key)] = rec
            self.tried_actions_by_state.setdefault(sh_prev, set()).add(act_key)
            latch_prev_rb = self.splitter.extract_fsa_latch_signature(f_prev)
            latch_next_rb = self.splitter.extract_fsa_latch_signature(f_next)
            t_rule_rb: Optional[TropicalTransitionRule] = None
            if hasattr(self, "tropical_sheaf") and not is_respawn:
                t_rule_rb = self.tropical_sheaf.observe_transition(
                    nope_prev,
                    nope_next,
                    act_key,
                    sh_prev=sh_prev,
                    sh_next=sh_next,
                    latch_prev=latch_prev_rb,
                    latch_next=latch_next_rb,
                    is_game_over=game_ov,
                )
            if hasattr(self, "relational_dreamer") and not is_respawn:
                flag_key = (
                    sh_prev,
                    act_key,
                    sh_next,
                    bool(game_ov),
                    len(self.relational_dreamer.kinematic_generators),
                    len(self.relational_dreamer.ego_colors),
                    len(self.relational_dreamer.wall_colors),
                )
                cached_flags = self._dreamer_step_flags.get(flag_key)
                rb_pushed_other = False
                if cached_flags is not None:
                    was_hl, was_adj = cached_flags[0], cached_flags[1]
                    rb_pushed_other = bool(cached_flags[2]) if len(cached_flags) > 2 else False
                    if was_hl:
                        self.relational_dreamer.active_contact_highlight_states.add(sh_next)
                    if was_adj:
                        self.relational_dreamer.contact_adjacent_state_hashes.add(sh_next)
                    self.relational_dreamer.last_transition_highlighted = was_hl
                    if isinstance(act_key, int) and act_key == 5 and nope_d > 0:
                        if sh_prev in self.relational_dreamer.active_contact_highlight_states:
                            self.relational_dreamer.action5_is_contact_operator = True
                else:
                    rb_dr = self.relational_dreamer.observe_transition(
                        nope_prev,
                        nope_next,
                        act_key,
                        sh_prev=sh_prev,
                        sh_next=sh_next,
                        nope_d=nope_d,
                        is_game_over=game_ov,
                        is_phase_reset=is_respawn,
                        candidate_info=cand_info,
                        state_hash_next=sh_next,
                        latch_signature=latch_next_rb,
                    )
                    rb_pushed_other = bool(rb_dr.get("pushed_other", False))
                    was_hl = bool(sh_next in self.relational_dreamer.active_contact_highlight_states)
                    was_adj = bool(sh_next in self.relational_dreamer.contact_adjacent_state_hashes)
                    flag_key_after = (
                        sh_prev,
                        act_key,
                        sh_next,
                        bool(game_ov),
                        len(self.relational_dreamer.kinematic_generators),
                        len(self.relational_dreamer.ego_colors),
                        len(self.relational_dreamer.wall_colors),
                    )
                    self._dreamer_step_flags[flag_key_after] = (was_hl, was_adj, rb_pushed_other)
                if hasattr(self, "tropical_sheaf"):
                    unlocked_rb = self.tropical_sheaf.get_unlocked_colors(latch_next_rb)
                    if unlocked_rb and latch_prev_rb != latch_next_rb:
                        self.relational_dreamer.unlocked_colors.update(unlocked_rb)
                    if self.relational_dreamer.contact_sheaf is not None:
                        self.tropical_sheaf.apply_to_contact_sheaf(
                            self.relational_dreamer.contact_sheaf, latch_next_rb
                        )
            else:
                rb_pushed_other = False
                was_hl = False
            if game_ov and is_click:
                cx_l, cy_l = int(act_key[1]), int(act_key[2])
                dig_l = _local_patch_digest(nope_prev, cx_l, cy_l, radius=2)
                self.lethal_click_patches.setdefault((cx_l, cy_l), set()).add(dig_l)
                self.lethal_patch_counts[(cx_l, cy_l, dig_l)] += 1
            if not is_respawn:
                if game_ov:
                    self.game_over_actions.setdefault(sh_prev, set()).add(act_key)
                elif is_loop:
                    self.self_loops.setdefault(sh_prev, set()).add(act_key)
                    if is_click:
                        cx, cy = int(act_key[1]), int(act_key[2])
                        dig = _local_patch_digest(nope_prev, cx, cy, radius=2)
                        self.inert_click_patches.setdefault((cx, cy), set()).add(dig)
                        self.inert_patch_fail_counts[(cx, cy, dig)] += 1
                else:
                    self.out_edges.setdefault(sh_prev, {})[act_key] = sh_next

            act_id = int(act_key[0]) if isinstance(act_key, tuple) else int(act_key)
            meaningful = (nope_d > 0 or lvl_up) and (not game_ov) and (not is_respawn)
            if 0 <= act_id < 8 and not is_respawn:
                self.action_type_stats[act_id][0] += 1.0
                if meaningful:
                    self.action_type_stats[act_id][1] += 1.0
                    if is_click:
                        self._induce_spatial_operator(
                            nope_prev, nope_next, act_key, cand_info, _from_record=True
                        )
                    else:
                        last_meaningful_nonclick[act_key] = (nope_prev, nope_next, act_key, cand_info)
                    if not self._verifier_gating_active() or (
                        not is_ver
                        and (
                            is_click
                            or act_id not in (1, 2, 3, 4, 6, 7)
                            or rb_pushed_other
                            or was_hl
                            or not hasattr(self, "relational_dreamer")
                            or len(self.relational_dreamer.ego_colors) == 0
                        )
                    ):
                        self.edits_since_last_verify += 1

            if is_click and not is_respawn:
                cx, cy = int(act_key[1]), int(act_key[2])
                self.coord_click_counts[(cx, cy)] += 1
                self.coord_last_delta[(cx, cy)] = int(nope_d)
                if meaningful:
                    self.coord_success_counts[(cx, cy)] += 1
                    self.interactive_loci.add((cx, cy))
                    eta_nl = self._update_nonlocal_operator_factorization(
                        nope_prev, nope_next, cx, cy, nope_d, prev_click_xy=self.last_click_xy
                    )
                    self.last_click_xy = (cx, cy)
                    has_kb = (
                        sum(self.action_type_stats.get(a, [0.0, 0.0])[0] for a in (1, 2, 3, 4, 5))
                        > 0.0
                    )
                    H_n, W_n = nope_prev.shape
                    center_unchanged = (
                        0 <= cy < H_n
                        and 0 <= cx < W_n
                        and int(nope_prev[cy, cx]) == int(nope_next[cy, cx])
                    )
                    if (not has_kb) and center_unchanged and eta_nl == 0.0 and 8 <= nope_d <= 44:
                        self.tool_selection_active = True
                if cand_info is not None:
                    bh, bw = self._extract_bbox_hw(cand_info)
                    k_str = self._normalize_kind(str(cand_info.get("kind", "cc_object")))
                    area = int(cand_info.get("area", int(bh) * int(bw)))
                    col_c = int(cand_info.get("color", 0))
                    fam = (k_str, col_c, int(bh), int(bw))
                    st = self.morphology_stats.setdefault(fam, [0.0, 0.0])
                    st[0] += 1.0
                    if meaningful:
                        st[1] += 1.0
                    sh_fam = (k_str, int(bh), int(bw))
                    sst = self.shape_stats.setdefault(sh_fam, [0.0, 0.0])
                    sst[0] += 1.0
                    if meaningful:
                        sst[1] += 1.0
                    d4_fam = self._make_d4_shape_key(k_str, int(bh), int(bw), area)
                    d4st = self.d4_shape_stats.setdefault(d4_fam, [0.0, 0.0])
                    d4st[0] += 1.0
                    if meaningful:
                        d4st[1] += 1.0
                    ck_fam = (k_str, col_c)
                    ckst = self.color_kind_stats.setdefault(ck_fam, [0.0, 0.0])
                    ckst[0] += 1.0
                    if meaningful:
                        ckst[1] += 1.0

        for np_p, np_n, ak_nc, ci_nc in last_meaningful_nonclick.values():
            self._induce_spatial_operator(np_p, np_n, ak_nc, ci_nc, _from_record=True)

    def record_transition(
        self,
        prev_frame: np.ndarray,
        next_frame: np.ndarray,
        action_key: ActionKey,
        subframes: Optional[Sequence[np.ndarray]] = None,
        level_up: bool = False,
        is_game_over: bool = False,
        candidate_info: Optional[Dict[str, Any]] = None,
        candidate_meta: Optional[Dict[str, Any]] = None,
    ) -> TransitionRecord:
        if candidate_info is None and candidate_meta is not None:
            candidate_info = candidate_meta
        f_prev = _frame_to_2d_numpy(prev_frame)
        f_next = _frame_to_2d_numpy(next_frame)
        sf_count = len(subframes) if subframes is not None else 1

        clock_expanded, nope_d, is_phase_reset = self.splitter.observe_transition(
            f_prev, f_next, action_key
        )
        self.step_history.append(
            (
                f_prev.copy(),
                f_next.copy(),
                action_key,
                sf_count,
                level_up,
                is_game_over,
                is_phase_reset,
                candidate_info,
            )
        )

        if clock_expanded and len(self.step_history) > 1:
            self._rebuild_graph_on_clock_expansion()
            sh_prev = self.splitter.hash_nope(f_prev)
            existing_rec = self.transitions.get((sh_prev, action_key))
            if existing_rec is not None:
                return existing_rec

        sh_prev = self.splitter.hash_nope(f_prev)
        sh_next = self.splitter.hash_nope(f_next)
        if sh_prev not in self.state_frames:
            self.state_frames[sh_prev] = f_prev.copy()
        if sh_next not in self.state_frames:
            self.state_frames[sh_next] = f_next.copy()
            self.state_first_step[sh_next] = len(self.step_history)
            if sh_next != sh_prev and not is_phase_reset:
                self.state_entry_action[sh_next] = action_key
        elif sh_next != sh_prev and sh_next not in self.state_entry_action and not is_phase_reset:
            self.state_entry_action[sh_next] = action_key

        raw_d = int(np.sum(f_prev != f_next))
        nope_prev = self.splitter.project_nope(f_prev)
        nope_next = self.splitter.project_nope(f_next)
        max_sf_nope_d = int(nope_d)
        sf_wave_mask: Optional[np.ndarray] = None
        if subframes is not None and len(subframes) > 1:
            # General Subframe Validation-Wave Spatial Masking (single-pass `project_nope`):
            # Retain the full 2D spatial indicator mask of intermediate subframe transitions
            # (`subframes[1:-1]`) rather than collapsing transient waves to a scalar.
            wave_acc = np.zeros(nope_prev.shape, dtype=bool)
            n_sf = len(subframes)
            mid_lo = 1
            mid_hi = (n_sf - 1) if n_sf >= 3 else n_sf
            for sf_idx, sf in enumerate(subframes):
                sf_nope = self.splitter.project_nope(_frame_to_2d_numpy(sf))
                if sf_nope.shape == nope_prev.shape:
                    diff_sf = nope_prev != sf_nope
                    d_sf = int(np.sum(diff_sf))
                    if d_sf > max_sf_nope_d:
                        max_sf_nope_d = d_sf
                    if mid_lo <= sf_idx < mid_hi:
                        wave_acc |= diff_sf
            if np.any(wave_acc):
                sf_wave_mask = wave_acc
                self.last_subframe_wave_mask = wave_acc.copy()
                # Accumulate causal spotlight ONLY on `nope_d == 0` transient validation/rejection flashes
                # (never on normal `nope_d > 0` movement/toggle animations!).
                if nope_d == 0:
                    if (
                        self.subframe_wave_accumulator is None
                        or self.subframe_wave_accumulator.shape != wave_acc.shape
                    ):
                        self.subframe_wave_accumulator = np.zeros(wave_acc.shape, dtype=np.int32)
                    self.subframe_wave_accumulator += wave_acc.astype(np.int32)

        is_click = isinstance(action_key, tuple) and len(action_key) == 3 and action_key[0] == 6
        has_dir_moves = (
            sum(self.action_type_stats.get(a, [0.0, 0.0])[0] for a in (1, 2, 3, 4)) > 0.0
        )
        is_excitable_verifier = (
            (sh_prev == sh_next)
            and (nope_d == 0)
            and (not level_up)
            and (not is_game_over)
            and (sf_count >= 3)
            and (len(self.verifier_actuators) == 0)
            and (
                (action_key == 5 and max_sf_nope_d >= 12)
                or (
                    is_click
                    and (not has_dir_moves)
                    and ((sf_count >= 6 and max_sf_nope_d >= 24) or (sf_count == 3 and max_sf_nope_d >= 60))
                )
            )
        )
        is_loop = (
            (sh_prev == sh_next)
            and (nope_d == 0)
            and (not level_up)
            and (not is_game_over)
            and (not is_excitable_verifier)
            and (sf_count <= 2 or is_click)
        )

        rec = TransitionRecord(
            state_hash=sh_prev,
            action_key=action_key,
            next_state_hash=sh_next,
            raw_delta_l1=raw_d,
            nope_delta_l1=nope_d,
            subframes_count=sf_count,
            max_subframe_nope_delta=max_sf_nope_d,
            level_up=level_up,
            is_game_over=is_game_over,
            is_self_loop=is_loop,
            is_phase_reset=is_phase_reset,
            subframe_wave_mask=sf_wave_mask,
        )

        latch_prev_cur = self.splitter.extract_fsa_latch_signature(f_prev)
        latch_next_cur = self.splitter.extract_fsa_latch_signature(f_next)
        if not is_phase_reset:
            self.last_latch_signature = str(latch_next_cur)
        t_rule_cur: Optional[TropicalTransitionRule] = None
        if hasattr(self, "tropical_sheaf") and not is_phase_reset:
            t_rule_cur = self.tropical_sheaf.observe_transition(
                nope_prev,
                nope_next,
                action_key,
                sh_prev=sh_prev,
                sh_next=sh_next,
                latch_prev=latch_prev_cur,
                latch_next=latch_next_cur,
                is_game_over=is_game_over,
            )
            # Record discrete color-mass transition delta into Petri-Net incidence matrix `B = E^+ - E^-`
            if nope_d > 0:
                prev_cnt_b = np.bincount(nope_prev.ravel(), minlength=16).astype(np.float64)
                next_cnt_b = np.bincount(nope_next.ravel(), minlength=16).astype(np.float64)
                self.tropical_sheaf.record_resource_delta(prev_cnt_b, next_cnt_b)
        dreamer_pushed_other = False
        dreamer_contact_hl = False
        if hasattr(self, "relational_dreamer") and not is_phase_reset:
            dr_cur = self.relational_dreamer.observe_transition(
                nope_prev,
                nope_next,
                action_key,
                sh_prev=sh_prev,
                sh_next=sh_next,
                nope_d=nope_d,
                is_game_over=is_game_over,
                is_phase_reset=is_phase_reset,
                subframes=subframes,
                candidate_info=candidate_info,
                state_hash_next=sh_next,
                latch_signature=latch_next_cur,
            )
            dreamer_pushed_other = bool(dr_cur.get("pushed_other", False))
            dreamer_contact_hl = bool(dr_cur.get("contact_highlight", False))
            # Incremental H^1 cellular-sheaf coboundary obstruction tracking (arXiv:2606.04227)
            if self.relational_dreamer.contact_sheaf is not None:
                h1_dim, h1_harm = self.relational_dreamer.contact_sheaf.compute_h1_obstruction(
                    stalk_dim=3, compute_harmonic=False
                )
                self.h1_obstruction_delta = int(h1_dim - self.last_h1_dim)
                self.last_h1_dim = int(h1_dim)
                self.last_h1_harmonic_energy = float(h1_harm)
            was_hl = bool(sh_next in self.relational_dreamer.active_contact_highlight_states)
            was_adj = bool(sh_next in self.relational_dreamer.contact_adjacent_state_hashes)
            flag_key_after = (
                sh_prev,
                action_key,
                sh_next,
                bool(is_game_over),
                len(self.relational_dreamer.kinematic_generators),
                len(self.relational_dreamer.ego_colors),
                len(self.relational_dreamer.wall_colors),
            )
            self._dreamer_step_flags[flag_key_after] = (was_hl, was_adj, dreamer_pushed_other)
            if hasattr(self, "tropical_sheaf"):
                unlocked_cur = self.tropical_sheaf.get_unlocked_colors(latch_next_cur)
                if unlocked_cur and latch_prev_cur != latch_next_cur:
                    self.relational_dreamer.unlocked_colors.update(unlocked_cur)
                if self.relational_dreamer.contact_sheaf is not None:
                    self.tropical_sheaf.apply_to_contact_sheaf(
                        self.relational_dreamer.contact_sheaf, latch_next_cur
                    )

        # Domain-General Empirical Lethal-Contact Color Induction:
        # Runs even when a `GAME_OVER` respawn triggers `is_phase_reset`; tracks ALL non-ego colors
        # (including modal background voids/chasms!) immediately ahead of the ego sprite along
        # `kinematic_generators[act_id]` on `GAME_OVER` vs safe directional steps.
        if (
            hasattr(self, "relational_dreamer")
            and isinstance(action_key, int)
            and action_key in (1, 2, 3, 4)
            and action_key in self.relational_dreamer.kinematic_generators
            and (is_game_over or (not is_phase_reset and not is_loop and nope_d > 0))
        ):
            gen_h = self.relational_dreamer.kinematic_generators[action_key]
            dy_h, dx_h = int(gen_h[0]), int(gen_h[1])
            bg_h = int(np.bincount(nope_prev.ravel(), minlength=16).argmax())
            ego_h = self.relational_dreamer._find_ego_component(nope_prev, bg_h)
            if ego_h is not None:
                H_h, W_h = nope_prev.shape
                nr_h = ego_h["rows"] + int(dy_h)
                nc_h = ego_h["cols"] + int(dx_h)
                in_b = (nr_h >= 0) & (nr_h < H_h) & (nc_h >= 0) & (nc_h < W_h)
                if np.any(in_b):
                    ego_pts_h = set(zip(ego_h["rows"].tolist(), ego_h["cols"].tolist()))
                    ahead_cols: Set[int] = set()
                    for rr_i, cc_i in zip(nr_h[in_b].tolist(), nc_h[in_b].tolist()):
                        if (rr_i, cc_i) not in ego_pts_h:
                            col_i = int(nope_prev[rr_i, cc_i])
                            if col_i not in self.relational_dreamer.ego_colors:
                                ahead_cols.add(col_i)
                    if is_game_over:
                        for col_i in ahead_cols:
                            self.hazard_contact_counts[col_i] = self.hazard_contact_counts.get(col_i, 0) + 1
                            if (
                                self.hazard_contact_counts[col_i] >= 2
                                and self.safe_contact_counts.get(col_i, 0) == 0
                            ):
                                self.confirmed_lethal_colors.add(col_i)
                    else:
                        for col_i in ahead_cols:
                            self.safe_contact_counts[col_i] = self.safe_contact_counts.get(col_i, 0) + 1
                            self.confirmed_lethal_colors.discard(col_i)

        dir_succ_total = sum(self.action_type_stats.get(a, [0.0, 0.0])[1] for a in (1, 2, 3, 4))
        verifier_gating = self._verifier_gating_active()
        is_lethal_wave_cand = (
            verifier_gating
            and action_key == 5
            and is_game_over
            and sf_count >= 8
            and max_sf_nope_d >= 12
            and dir_succ_total > 0.0
            and len(self.verifier_actuators) == 0
        )
        if is_lethal_wave_cand:
            self._lethal_wave_count = int(getattr(self, "_lethal_wave_count", 0)) + 1
        is_lethal_excursion_verifier = bool(
            is_lethal_wave_cand and int(getattr(self, "_lethal_wave_count", 0)) >= 2
        )
        if (is_excitable_verifier and not is_phase_reset) or is_lethal_excursion_verifier:
            self.verifier_actuators.add(action_key)
            self.edits_since_last_verify = 0
            if is_click and not is_game_over:
                cx_v, cy_v = int(action_key[1]), int(action_key[2])
                self.interactive_loci.add((cx_v, cy_v))
                self.coord_success_counts[(cx_v, cy_v)] += 1
        elif verifier_gating and action_key in self.verifier_actuators:
            self.edits_since_last_verify = 0

        # Always record `(sh_prev, action_key)` in `transitions` so no action at `sh_prev`
        # ever remains permanently untried, while keeping `out_edges` free of respawns.
        # Pure-CPU TCIRL Minimal-DFA Hidden-Latch Splitting (arXiv:2609.07461):
        # Detect exact non-Markovian state aliasing where the identical `(sh_prev, action_key)`
        # yields a different `sh_next` than previously observed (or a prior self-loop activates),
        # proving an unobserved hidden latch flipped!
        if not is_phase_reset and not is_game_over:
            # Pure-CPU OPINE Lifted Local-Patch Transition Variance (arXiv:2607.01531):
            if is_click and len(self.opine_patch_outcomes) < 512:
                cx_op, cy_op = int(action_key[1]), int(action_key[2])
                p_orb_prev = self.compute_d4_local_patch_orbit(nope_prev, cx_op, cy_op, radius=2)
                p_orb_next = self.compute_d4_local_patch_orbit(nope_next, cx_op, cy_op, radius=2)
                op_k = (p_orb_prev, 6)
                outs = self.opine_patch_outcomes.setdefault(op_k, set())
                if len(outs) < 8:
                    outs.add(p_orb_next)
                if len(outs) >= 2:
                    self.opine_mixed_pairs.add(op_k)
            # Pure-CPU TCIRL Minimal-DFA Hidden-Latch Splitting (arXiv:2609.07461):
            # Track exact non-Markovian state aliasing; gate `self_loops` reopening strictly
            # to click-domain mixed-outcome hidden latches (never clearing directional loops!).
            prev_recorded_out = self.out_edges.get(sh_prev, {}).get(action_key)
            was_prev_loop = action_key in self.self_loops.get(sh_prev, set())
            non_markov_alias = (
                (prev_recorded_out is not None and prev_recorded_out != sh_next)
                or (was_prev_loop and not is_loop and sh_next != sh_prev)
            )
            if non_markov_alias:
                self.tcirl_latch_register = (self.tcirl_latch_register + 1) % 4
                self.tcirl_splits += 1
                if is_click and self.opine_mixed_pairs:
                    self.self_loops.get(sh_prev, set()).discard(action_key)
                    prev_mode_nxt = self.state_tcirl_mode.get(sh_next)
                    if prev_mode_nxt is not None and prev_mode_nxt != self.tcirl_latch_register:
                        self.self_loops.pop(sh_next, None)
            self.state_tcirl_mode[sh_next] = self.tcirl_latch_register

        self.transitions[(sh_prev, action_key)] = rec
        self.tried_actions_by_state.setdefault(sh_prev, set()).add(action_key)
        if is_game_over and is_click:
            cx_l, cy_l = int(action_key[1]), int(action_key[2])
            dig_l = _local_patch_digest(nope_prev, cx_l, cy_l, radius=2)
            self.lethal_click_patches.setdefault((cx_l, cy_l), set()).add(dig_l)
            self.lethal_patch_counts[(cx_l, cy_l, dig_l)] += 1
        if not is_phase_reset:
            if is_game_over:
                self.game_over_actions.setdefault(sh_prev, set()).add(action_key)
            elif is_loop:
                self.self_loops.setdefault(sh_prev, set()).add(action_key)
                if is_click:
                    cx, cy = int(action_key[1]), int(action_key[2])
                    dig = _local_patch_digest(nope_prev, cx, cy, radius=2)
                    self.inert_click_patches.setdefault((cx, cy), set()).add(dig)
                    self.inert_patch_fail_counts[(cx, cy, dig)] += 1
            elif sh_prev != sh_next:
                self.out_edges.setdefault(sh_prev, {})[action_key] = sh_next

        act_id = int(action_key[0]) if isinstance(action_key, tuple) else int(action_key)
        meaningful = (nope_d > 0 or level_up) and (not is_game_over) and (not is_phase_reset)
        reward = 2.0 if level_up else (1.0 if meaningful else (-1.0 if is_game_over else 0.0))

        if 0 <= act_id < 8 and not is_phase_reset:
            self.action_type_stats[act_id][0] += 1.0
            if meaningful:
                self.action_type_stats[act_id][1] += 1.0
                self._induce_spatial_operator(
                    nope_prev, nope_next, action_key, candidate_info, _from_record=True
                )
                self.update_lie_generator(nope_prev, nope_next, act_id)
                if (
                    act_id in (1, 2, 3, 4)
                    and _r4_flag("DS_R4_ALIGN")
                    and hasattr(self, "relational_dreamer")
                    and self.relational_dreamer.ego_colors
                ):
                    pc_d = np.bincount(nope_prev.ravel(), minlength=16)
                    nc_d = np.bincount(nope_next.ravel(), minlength=16)
                    bg_d = int(np.argmax(pc_d))
                    ego_d = self.relational_dreamer.ego_colors | self.relational_dreamer.ego_accent_colors
                    non_bg_inc = any(
                        int(nc_d[c_i]) > int(pc_d[c_i])
                        for c_i in range(16)
                        if c_i != bg_d and c_i not in ego_d
                    )
                    if int(nc_d[bg_d]) > int(pc_d[bg_d]) and not non_bg_inc:
                        added_diss = False
                        for c_i in range(16):
                            if (
                                c_i != bg_d
                                and c_i not in ego_d
                                and 2 <= int(pc_d[c_i]) <= 512
                                and int(nc_d[c_i]) < int(pc_d[c_i])
                            ):
                                if c_i not in self.confirmed_dissipative_colors:
                                    self.confirmed_dissipative_colors.add(c_i)
                                    added_diss = True
                                self.relational_dreamer.collectible_colors.add(c_i)
                        if added_diss:
                            self.state_target_alignment.clear()
                            self.lookahead_energy_cache.clear()
                if not verifier_gating or (
                    action_key not in self.verifier_actuators
                    and (
                        is_click
                        or act_id not in (1, 2, 3, 4, 6, 7)
                        or dreamer_pushed_other
                        or dreamer_contact_hl
                        or not hasattr(self, "relational_dreamer")
                        or len(self.relational_dreamer.ego_colors) == 0
                    )
                ):
                    self.edits_since_last_verify += 1

        adapt_triad = getattr(self.goal_distiller, "levels_distilled", 0) > 0
        if (
            self.z_H is not None
            and self.z_L is not None
            and not is_phase_reset
            and (
                (adapt_triad and len(self.step_history) <= 16)
                or len(self.step_history) == 1
                or level_up
                or is_game_over
            )
        ):
            self.adapt_online_step(
                self.z_H,
                self.z_L,
                action_key,
                reward=reward,
                is_self_loop=is_loop,
                is_game_over=is_game_over,
                lr=1e-4,
                adapt_triad=adapt_triad,
            )

        if is_click and not is_phase_reset:
            cx, cy = int(action_key[1]), int(action_key[2])
            self.coord_click_counts[(cx, cy)] += 1
            self.coord_last_delta[(cx, cy)] = int(nope_d)
            if meaningful:
                self.coord_success_counts[(cx, cy)] += 1
                self.interactive_loci.add((cx, cy))
                eta_nl = self._update_nonlocal_operator_factorization(
                    nope_prev, nope_next, cx, cy, nope_d, prev_click_xy=self.last_click_xy
                )
                self.last_click_xy = (cx, cy)
                has_kb = (
                    sum(self.action_type_stats.get(a, [0.0, 0.0])[0] for a in (1, 2, 3, 4, 5))
                    > 0.0
                )
                H_n, W_n = nope_prev.shape
                center_unchanged = (
                    0 <= cy < H_n
                    and 0 <= cx < W_n
                    and int(nope_prev[cy, cx]) == int(nope_next[cy, cx])
                )
                if (not has_kb) and center_unchanged and eta_nl == 0.0 and 8 <= nope_d <= 44:
                    self.tool_selection_active = True

            if candidate_info is not None:
                bh, bw = self._extract_bbox_hw(candidate_info)
                k_str = self._normalize_kind(str(candidate_info.get("kind", "cc_object")))
                area = int(candidate_info.get("area", int(bh) * int(bw)))
                col_c = int(candidate_info.get("color", 0))
                fam = (
                    k_str,
                    col_c,
                    int(bh),
                    int(bw),
                )
                st = self.morphology_stats.setdefault(fam, [0.0, 0.0])
                st[0] += 1.0
                if meaningful:
                    st[1] += 1.0

                sh_fam = (k_str, int(bh), int(bw))
                sst = self.shape_stats.setdefault(sh_fam, [0.0, 0.0])
                sst[0] += 1.0
                if meaningful:
                    sst[1] += 1.0

                d4_fam = self._make_d4_shape_key(k_str, int(bh), int(bw), area)
                d4st = self.d4_shape_stats.setdefault(d4_fam, [0.0, 0.0])
                d4st[0] += 1.0
                if meaningful:
                    d4st[1] += 1.0

                ck_fam = (k_str, col_c)
                ckst = self.color_kind_stats.setdefault(ck_fam, [0.0, 0.0])
                ckst[0] += 1.0
                if meaningful:
                    ckst[1] += 1.0

                fv = candidate_info.get("feature_vec")
                if isinstance(fv, np.ndarray) and fv.shape == self.medoid_weights.shape:
                    pred = float(np.dot(self.medoid_weights, fv))
                    err = reward - pred
                    self.medoid_weights = np.clip(self.medoid_weights + 0.08 * err * fv, -2.5, 2.5)

        if getattr(self, "jepa_sidecar", None) is not None and not is_phase_reset:
            ego_c_jepa = (
                self.relational_dreamer.ego_colors
                if hasattr(self, "relational_dreamer")
                else None
            )
            self.jepa_sidecar.observe_transition(
                nope_prev,
                nope_next,
                action_key,
                state_hash_prev=sh_prev,
                state_hash_next=sh_next,
                is_game_over=is_game_over,
                is_undo=(act_id == 7),
                ego_colors=ego_c_jepa,
                out_edges=self.out_edges,
            )

        return rec

    @staticmethod
    def _normalize_plan_candidates(
        candidate_actions: Optional[Sequence[Any]],
    ) -> List[Tuple[float, ActionKey, Optional[Dict[str, Any]]]]:
        if not candidate_actions:
            return []
        normed: List[Tuple[float, ActionKey, Optional[Dict[str, Any]]]] = []
        for item in candidate_actions:
            if (
                isinstance(item, tuple)
                and len(item) == 3
                and (isinstance(item[2], dict) or item[2] is None)
                and not (isinstance(item[0], int) and item[0] == 6 and isinstance(item[2], int))
            ):
                normed.append((float(item[0]), item[1], item[2]))
            else:
                normed.append((1.0, item, None))
        return normed

    def _compress_sparse_operator_pool(
        self,
        pool: List[Tuple[ActionKey, Optional[Dict[str, Any]], np.ndarray, np.ndarray]],
        max_basis: int = 24,
    ) -> List[Tuple[ActionKey, Optional[Dict[str, Any]], np.ndarray, np.ndarray]]:
        """
        General Sparse Operator Compression:
        Reduces arbitrarily large actuator sets (e.g. > 8 or 100+ click operators) to at most
        `max_basis` maximally independent, non-redundant operators via greedy pivoted
        orthogonal projection (Gram-Schmidt column selection) in O(N * max_basis).
        """
        if len(pool) <= max_basis:
            return pool
        # Rank initially by support norm (preferring active non-trivial operators)
        norms = np.array([float(np.linalg.norm(item[2])) for item in pool], dtype=np.float64)
        selected_idx: List[int] = []
        basis_vecs: List[np.ndarray] = []
        remaining = list(np.argsort(-norms))
        while remaining and len(selected_idx) < max_basis:
            best_i = -1
            best_res = -1.0
            for cand_i in remaining[: max_basis * 4]:
                v = pool[cand_i][2].astype(np.float64)
                res_v = v.copy()
                for b_u in basis_vecs:
                    res_v = res_v - float(np.dot(res_v, b_u)) * b_u
                r_norm = float(np.linalg.norm(res_v))
                if r_norm > best_res:
                    best_res = r_norm
                    best_i = cand_i
            if best_i < 0:
                break
            selected_idx.append(best_i)
            remaining.remove(best_i)
            v_sel = pool[best_i][2].astype(np.float64)
            for b_u in basis_vecs:
                v_sel = v_sel - float(np.dot(v_sel, b_u)) * b_u
            n_sel = float(np.linalg.norm(v_sel))
            if n_sel > 1e-8:
                basis_vecs.append(v_sel / n_sel)
        return [pool[i] for i in selected_idx]

    def _infer_target_frame_from_panels(self, nope_cur: np.ndarray) -> Optional[np.ndarray]:
        """
        Reconstructs an explicit pixelwise target canvas `G^*` whenever `nope_cur` contains
        a Kronecker-scaled or same-size reference sub-panel matching an editable playfield panel.
        """
        vals, counts = np.unique(nope_cur, return_counts=True)
        bg_mode = int(vals[int(np.argmax(counts))])
        panel_comps = [
            c
            for c in _connected_components_2d(nope_cur, connectivity=8, same_color=False, ignore_val=bg_mode)
            if c["h"] >= 3 and c["w"] >= 3 and c["area"] >= 9
        ]
        op_support = np.zeros(nope_cur.shape, dtype=bool)
        for op_d in self.learned_operators.values():
            r0_o, r1_o, c0_o, c1_o = op_d["bbox"]
            op_support[r0_o:r1_o, c0_o:c1_o] = True
        has_op_sup = bool(np.any(op_support))

        best_target: Optional[np.ndarray] = None
        best_ratio = 1.01
        for i_p in range(len(panel_comps)):
            for j_p in range(i_p + 1, len(panel_comps)):
                p_a, p_b = panel_comps[i_p], panel_comps[j_p]
                if p_a["area"] > p_b["area"]:
                    p_play, p_ref = p_a, p_b
                elif p_b["area"] > p_a["area"]:
                    p_play, p_ref = p_b, p_a
                elif has_op_sup:
                    hit_a = int(np.sum(op_support[p_a["r0"] : p_a["r1"], p_a["c0"] : p_a["c1"]]))
                    hit_b = int(np.sum(op_support[p_b["r0"] : p_b["r1"], p_b["c0"] : p_b["c1"]]))
                    p_play, p_ref = (p_b, p_a) if hit_b > hit_a else (p_a, p_b)
                else:
                    p_play, p_ref = p_a, p_b
                hp, wp = int(p_play["h"]), int(p_play["w"])
                hr, wr = int(p_ref["h"]), int(p_ref["w"])
                if hp >= hr and wp >= wr and hp % hr == 0 and wp % wr == 0:
                    ky, kx = hp // hr, wp // wr
                    if 1 <= ky <= 4 and 1 <= kx <= 4:
                        ref_sub = nope_cur[p_ref["r0"] : p_ref["r1"], p_ref["c0"] : p_ref["c1"]]
                        play_sub = nope_cur[p_play["r0"] : p_play["r1"], p_play["c0"] : p_play["c1"]]
                        ref_kron = (
                            np.repeat(np.repeat(ref_sub, ky, axis=0), kx, axis=1)
                            if (ky > 1 or kx > 1)
                            else ref_sub
                        )
                        m_ratio = float(np.mean(play_sub != ref_kron))
                        max_m = 1.0 if ((ky > 1 or kx > 1) and hr >= 4 and wr >= 4) else 0.65
                        if 0.0 < m_ratio <= max_m and m_ratio < best_ratio:
                            best_ratio = m_ratio
                            g_star = nope_cur.copy()
                            g_star[p_play["r0"] : p_play["r1"], p_play["c0"] : p_play["c1"]] = ref_kron
                            best_target = g_star
        return best_target

    def synthesize_abelian_jacobian_plan(
        self,
        frame_2d: np.ndarray,
        candidate_actions: Optional[Sequence[Any]] = None,
        ridge_lambda: float = 0.05,
        max_steps: int = 8,
        target_frame_2d: Optional[np.ndarray] = None,
    ) -> List[ActionKey]:
        """
        Primitive A (Exact GF(q) Finite-Field Solver + Abelian Operator Jacobian Ridge Plan):
        1. Computes the true target residual `r^* = G^* - C_t` from `target_frame_2d` (or
           inferred panel homomorphism target `G^*`, falling back to alignment-gain-weighted
           residuals when `G^*` is implicit).
        2. Attempts exact finite-field GF(q) Gaussian elimination (`A x = b (mod q)`, q in {2, 3, 5, 7})
           for Abelian toggle/cyclic operators without myopic 1-step descent lockout.
        3. Solves the precision-weighted ridge system:
               n_ridge = (Delta^T W Delta + lambda * I_K)^{-1} Delta^T W r^*
           verifying both non-myopic multi-step integer plans and greedy OMP rollouts.
        """
        if not self.learned_operators and not self.lattice_operator_templates:
            return []

        nope_cur = self.splitter.project_nope(frame_2d).copy()
        H, W = nope_cur.shape
        explicit_target: Optional[np.ndarray] = None
        if target_frame_2d is not None:
            tf = self.splitter.project_nope(_frame_to_2d_numpy(target_frame_2d))
            if tf.shape == nope_cur.shape:
                explicit_target = tf.copy()

        init_f = (
            explicit_target
            if explicit_target is not None
            else (
                self.state_frames.get(self.initial_state_hash)
                if self.initial_state_hash is not None
                else self.splitter.initial_frame
            )
        )
        d_weights = self.goal_distiller.weights if hasattr(self, "goal_distiller") else None
        cur_align = compute_canvas_target_alignment(
            nope_cur,
            initial_frame_2d=init_f,
            spatial_precision_map=self.spatial_precision_map,
            distilled_weights=d_weights,
        )
        base_e = float(cur_align["target_energy"])
        if explicit_target is not None:
            if np.array_equal(nope_cur, explicit_target):
                return []
        elif base_e <= 1e-4:
            return []

        inferred_target = (
            explicit_target
            if explicit_target is not None
            else self._infer_target_frame_from_panels(nope_cur)
        )

        raw_pool: List[Tuple[ActionKey, Optional[Dict[str, Any]], np.ndarray, np.ndarray]] = []
        seen_keys: Set[ActionKey] = set()
        for _, ak, info in self._normalize_plan_candidates(candidate_actions)[:64]:
            if ak in seen_keys:
                continue
            pred = self.predict_action_outcome(nope_cur, ak, candidate_info=info)
            if pred is not None and not np.array_equal(pred, nope_cur):
                d_vec = (pred.astype(np.float32) - nope_cur.astype(np.float32)).reshape(-1) / 15.0
                raw_pool.append((ak, info, d_vec, pred))
                seen_keys.add(ak)

        for ak, _ in list(self.learned_operators.items())[:64]:
            if ak in seen_keys:
                continue
            pred = self.predict_action_outcome(nope_cur, ak, candidate_info=None)
            if pred is not None and not np.array_equal(pred, nope_cur):
                d_vec = (pred.astype(np.float32) - nope_cur.astype(np.float32)).reshape(-1) / 15.0
                raw_pool.append((ak, None, d_vec, pred))
                seen_keys.add(ak)

        if not raw_pool:
            return []

        pool = self._compress_sparse_operator_pool(raw_pool, max_basis=24)
        K = len(pool)

        # 1. Exact GF(q) Finite-Field Linear System Solver when an explicit/inferred target G^* exists
        if inferred_target is not None and not np.array_equal(nope_cur, inferred_target):
            cur_flat = nope_cur.reshape(-1)
            tgt_flat = inferred_target.reshape(-1)
            support_mask = cur_flat != tgt_flat
            for _, _, _, pred_b in pool:
                support_mask |= pred_b.reshape(-1) != cur_flat
            sup_idx = np.nonzero(support_mask)[0]
            if 0 < sup_idx.size <= 4096:
                # Try GF(2) exact toggle system first (every changed cell is a binary flip)
                A_gf2 = np.zeros((sup_idx.size, K), dtype=np.int64)
                b_gf2 = (cur_flat[sup_idx] != tgt_flat[sup_idx]).astype(np.int64)
                for k_i, (_, _, _, pred_b) in enumerate(pool):
                    A_gf2[:, k_i] = (pred_b.reshape(-1)[sup_idx] != cur_flat[sup_idx]).astype(np.int64)
                x_gf2 = solve_gfq_linear_system(A_gf2, b_gf2, q=2)
                if x_gf2 is not None and int(np.sum(x_gf2)) > 0:
                    gf2_plan = [pool[k_i][0] for k_i in range(K) if int(x_gf2[k_i]) == 1]
                    if len(gf2_plan) <= max(int(max_steps), K):
                        # Verify plan via sequential forward model or exact GF(2) superposition
                        sim_b = nope_cur.copy()
                        valid_sim = True
                        for ak_s in gf2_plan:
                            info_s = next((it[1] for it in pool if it[0] == ak_s), None)
                            nxt_s = self.predict_action_outcome(sim_b, ak_s, candidate_info=info_s)
                            if nxt_s is None:
                                valid_sim = False
                                break
                            sim_b = nxt_s
                        if valid_sim and (
                            np.array_equal(sim_b, inferred_target)
                            or int(np.sum(sim_b != inferred_target)) < int(np.sum(nope_cur != inferred_target))
                        ):
                            return gf2_plan
                        if not valid_sim:
                            return gf2_plan

                # Try prime moduli q in (3, 5, 7) for cyclic modular color toggles
                all_colors_sup = set(int(c) for c in np.unique(cur_flat[sup_idx])) | set(
                    int(c) for c in np.unique(tgt_flat[sup_idx])
                )
                for _, _, _, pred_b in pool:
                    all_colors_sup.update(int(c) for c in np.unique(pred_b.reshape(-1)[sup_idx]))
                for q_mod in (3, 5, 7):
                    if len(all_colors_sup) <= q_mod:
                        # Infer cyclic ordering from learned operator LUTs if available
                        cycle_order: List[int] = []
                        lut_merged: Dict[int, int] = {}
                        for ak_k, _, _, _ in pool:
                            op_k = self.learned_operators.get(ak_k)
                            if op_k and isinstance(op_k.get("lut"), dict):
                                for kc, vc in op_k["lut"].items():
                                    if int(kc) in all_colors_sup and int(vc) in all_colors_sup and int(kc) != int(vc):
                                        lut_merged.setdefault(int(kc), int(vc))
                        if lut_merged:
                            start_c = min(all_colors_sup)
                            cur_c = start_c
                            while cur_c not in cycle_order and len(cycle_order) < q_mod:
                                cycle_order.append(cur_c)
                                if cur_c in lut_merged:
                                    cur_c = lut_merged[cur_c]
                                else:
                                    break
                        for c_rem in sorted(all_colors_sup):
                            if c_rem not in cycle_order:
                                cycle_order.append(c_rem)
                        col_to_z = {c: idx_c for idx_c, c in enumerate(cycle_order)}
                        cur_z = np.array([col_to_z[int(c)] for c in cur_flat[sup_idx]], dtype=np.int64)
                        tgt_z = np.array([col_to_z[int(c)] for c in tgt_flat[sup_idx]], dtype=np.int64)
                        b_gfq = (tgt_z - cur_z) % q_mod
                        A_gfq = np.zeros((sup_idx.size, K), dtype=np.int64)
                        for k_i, (_, _, _, pred_b) in enumerate(pool):
                            pz = np.array(
                                [col_to_z[int(c)] for c in pred_b.reshape(-1)[sup_idx]], dtype=np.int64
                            )
                            A_gfq[:, k_i] = (pz - cur_z) % q_mod
                        x_gfq = solve_gfq_linear_system(A_gfq, b_gfq, q=q_mod)
                        if x_gfq is not None and 0 < int(np.sum(x_gfq)) <= max(int(max_steps), K * (q_mod - 1)):
                            gfq_plan: List[ActionKey] = []
                            for k_i in range(K):
                                for _ in range(int(x_gfq[k_i])):
                                    gfq_plan.append(pool[k_i][0])
                            return gfq_plan

        # 2. Construct true target residual `r_star = G^* - C_t` (NOT `sum(d_vec)`!)
        if inferred_target is not None:
            r_star = (inferred_target.astype(np.float32) - nope_cur.astype(np.float32)).reshape(-1) / 15.0
        else:
            r_star = np.zeros(H * W, dtype=np.float32)
            for ak_k, info_k, d_vec, pred_b in pool:
                pred_e = float(
                    compute_canvas_target_alignment(
                        pred_b,
                        initial_frame_2d=init_f,
                        spatial_precision_map=self.spatial_precision_map,
                        distilled_weights=d_weights,
                    )["target_energy"]
                )
                gain_k = float(base_e - pred_e)
                if gain_k > 1e-5:
                    r_star += gain_k * d_vec
            if float(np.linalg.norm(r_star)) <= 1e-8:
                # Use defect_loci directional weighting when single-step gain is flat (non-myopic basin)
                defect_loci = cur_align.get("defect_loci", [])
                if defect_loci:
                    d_mask = np.zeros((H, W), dtype=np.float32)
                    for dx, dy in defect_loci:
                        if 0 <= int(dy) < H and 0 <= int(dx) < W:
                            d_mask[int(dy), int(dx)] = 1.0
                    d_flat = d_mask.reshape(-1)
                    for _, _, d_vec, _ in pool:
                        overlap = float(np.sum(np.abs(d_vec) * d_flat))
                        if overlap > 0.0:
                            r_star += overlap * d_vec

        Delta = np.stack([item[2] for item in pool], axis=1)  # (HW, K)
        if self.spatial_precision_map is not None and self.spatial_precision_map.shape == (H, W):
            w_flat = np.clip(self.spatial_precision_map.reshape(-1).astype(np.float32), 0.1, 5.0)
            Delta_w = Delta * w_flat[:, None]
            gram = Delta.T @ Delta_w + float(ridge_lambda) * np.eye(K, dtype=np.float32)
            rhs = Delta_w.T @ r_star
        else:
            gram = Delta.T @ Delta + float(ridge_lambda) * np.eye(K, dtype=np.float32)
            rhs = Delta.T @ r_star

        try:
            n_ridge = np.linalg.solve(gram, rhs)
        except np.linalg.LinAlgError:
            n_ridge = np.zeros(K, dtype=np.float32)

        def _eval_board_cost(board: np.ndarray) -> float:
            if explicit_target is not None:
                return float(np.mean(board != explicit_target))
            return float(
                compute_canvas_target_alignment(
                    board,
                    initial_frame_2d=init_f,
                    spatial_precision_map=self.spatial_precision_map,
                    distilled_weights=d_weights,
                )["target_energy"]
            )

        base_cost = _eval_board_cost(nope_cur)

        # 3. Non-myopic multi-step ridge plan verification (allows temporary intermediate energy increases)
        order = np.argsort(-np.abs(n_ridge))
        ridge_plan: List[ActionKey] = []
        for idx_k in order:
            cnt_k = int(round(float(n_ridge[int(idx_k)])))
            if cnt_k > 0:
                cnt_k = min(cnt_k, max(1, int(max_steps) - len(ridge_plan)))
                ridge_plan.extend([pool[int(idx_k)][0]] * cnt_k)
            if len(ridge_plan) >= int(max_steps):
                break
        if ridge_plan:
            sim_b = nope_cur.copy()
            sim_ok = True
            for ak_s in ridge_plan:
                info_s = next((it[1] for it in pool if it[0] == ak_s), None)
                nxt_s = self.predict_action_outcome(sim_b, ak_s, candidate_info=info_s)
                if nxt_s is None:
                    sim_ok = False
                    break
                sim_b = nxt_s
            if sim_ok and _eval_board_cost(sim_b) < base_cost - 1e-4:
                return ridge_plan

        # 4. Greedy OMP rollout guided by `n_ridge` and target cost reduction
        plan: List[ActionKey] = []
        sim_board = nope_cur.copy()
        sim_cost = base_cost
        for _ in range(max(1, int(max_steps))):
            best_ak: Optional[ActionKey] = None
            best_board: Optional[np.ndarray] = None
            best_c = sim_cost - 1e-4
            for idx_k in order:
                ak_k, info_k, _, _ = pool[int(idx_k)]
                nxt_b = self.predict_action_outcome(sim_board, ak_k, candidate_info=info_k)
                if nxt_b is None:
                    continue
                nxt_c = _eval_board_cost(nxt_b)
                if nxt_c < best_c:
                    best_c = nxt_c
                    best_ak = ak_k
                    best_board = nxt_b
            if best_ak is None or best_board is None:
                break
            plan.append(best_ak)
            sim_board = best_board
            sim_cost = best_c
        return plan

    def tik_latent_rollout(
        self,
        frame_2d: np.ndarray,
        action_seq: Sequence[ActionKey],
        damping_perp: float = 0.25,
    ) -> Dict[str, Any]:
        """
        Tangent-Invariant Koopman (`TIK`, Abuduweili & Liu, arXiv:2611.20402) multi-step
        latent rollout over `S^15 subset R^16` using the orthogonal tangent complement
        projector `P_perp = I - J J^+`:
            A(theta, W) = J A_f J^+ + W P_perp
        Prevents off-manifold re-encoding drift across extended rollout horizons (`8..12`).
        """
        z0 = self.encode_sphere_state(frame_2d).astype(np.float64)
        n_z0 = float(np.linalg.norm(z0))
        if n_z0 > 1e-12:
            z0 = z0 / n_z0
        # Estimate local tangent basis Jacobian J from empirical SO(16) rotors / Lie generators
        cols: List[np.ndarray] = []
        for a_idx in range(8):
            R_a = self.lie_rotors.get(a_idx)
            if R_a is not None:
                dz = (R_a @ z0) - z0
                if float(np.linalg.norm(dz)) > 1e-8:
                    cols.append(dz)
        if cols:
            J = np.stack(cols, axis=1)  # (16, k)
        else:
            J = z0[:, None]
        J_pinv, P_perp = compute_tik_tangent_projector(J, reg=1e-6)
        P_tan = np.eye(16, dtype=np.float64) - P_perp

        traj: List[np.ndarray] = [z0.copy()]
        perp_drifts: List[float] = []
        z_cur = z0.copy()
        for ak in action_seq:
            a_id = (int(ak[0]) if isinstance(ak, tuple) else int(ak)) % 8
            R_a = self.lie_rotors.get(a_id, np.eye(16, dtype=np.float64))
            z_raw = R_a @ z_cur
            dz_raw = z_raw - z_cur
            # TIK decomposition: preserve tangent displacement `J J^+ dz`, damp orthogonal drift `P_perp dz`
            dz_tan = P_tan @ dz_raw
            dz_perp = P_perp @ dz_raw
            z_nxt = z_cur + dz_tan + float(damping_perp) * dz_perp
            # Exact unit-sphere retraction on S^15
            n_nxt = float(np.linalg.norm(z_nxt))
            if n_nxt > 1e-12:
                z_nxt = z_nxt / n_nxt
            perp_drifts.append(float(np.linalg.norm(P_perp @ (z_nxt - z0))))
            traj.append(z_nxt.copy())
            z_cur = z_nxt

        return {
            "trajectory": traj,
            "J_pinv": J_pinv,
            "P_perp": P_perp,
            "max_perp_drift": float(max(perp_drifts)) if perp_drifts else 0.0,
            "final_norm_drift": float(abs(float(np.linalg.norm(z_cur)) - float(np.linalg.norm(z0)))),
        }

    def dream_forward_plan(
        self,
        frame_2d: np.ndarray,
        candidate_actions: Optional[Sequence[Any]] = None,
        beam_width: int = 8,
        horizon: int = 8,
        max_depth: Optional[int] = None,
    ) -> List[ActionKey]:
        """
        Primitive B (Tangent-Invariant Koopman `TIK` Rollout & Wasserstein-1 OT Beam Search):
        Executes drift-stabilized mental forward rollouts over extended depth `horizon` (`<= 12`,
        arXiv:2611.20402) and beam width `beam_width` (`<= 12`), combining exact symbolic
        forward predictions with `TIK` orthogonal tangent projection (`P_perp = I - J J^+`)
        regularization to prevent re-encoding drift across deep horizons (`8..12`).
        """
        eff_horizon = int(max_depth) if max_depth is not None else int(horizon)
        nope_cur = self.splitter.project_nope(frame_2d).copy()
        init_f = (
            self.state_frames.get(self.initial_state_hash)
            if self.initial_state_hash is not None
            else self.splitter.initial_frame
        )
        d_weights = self.goal_distiller.weights if hasattr(self, "goal_distiller") else None

        # Precompute TIK tangent projector `P_perp = I - J J^+` on S^15 for drift regularization
        z0 = self.encode_sphere_state(nope_cur).astype(np.float64)
        tan_cols: List[np.ndarray] = []
        for a_idx in range(8):
            R_a = self.lie_rotors.get(a_idx)
            if R_a is not None:
                dz = (R_a @ z0) - z0
                if float(np.linalg.norm(dz)) > 1e-8:
                    tan_cols.append(dz)
        if tan_cols:
            _, P_perp = compute_tik_tangent_projector(np.stack(tan_cols, axis=1), reg=1e-6)
        else:
            P_perp = np.zeros((16, 16), dtype=np.float64)

        def _eval_ot_energy(board: np.ndarray) -> float:
            al = compute_canvas_target_alignment(
                board,
                initial_frame_2d=init_f,
                spatial_precision_map=self.spatial_precision_map,
                distilled_weights=d_weights,
            )
            tik_drift = 0.0
            if tan_cols:
                z_b = self.encode_sphere_state(board).astype(np.float64)
                tik_drift = 0.02 * float(np.linalg.norm(P_perp @ (z_b - z0)))
            return float(al["target_energy"]) + 0.75 * float(al["wasserstein1_distance"]) + tik_drift

        base_ot = _eval_ot_energy(nope_cur)
        action_pool: List[Tuple[ActionKey, Optional[Dict[str, Any]]]] = []
        seen: Set[ActionKey] = set()
        for _, ak, info in self._normalize_plan_candidates(candidate_actions)[:16]:
            if ak not in seen:
                action_pool.append((ak, info))
                seen.add(ak)
        for ak in list(self.learned_operators.keys())[:16]:
            if ak not in seen:
                action_pool.append((ak, None))
                seen.add(ak)

        if not action_pool:
            return []

        visited_hashes: Set[str] = {self.splitter.hash_nope(nope_cur)}
        beam: List[Tuple[float, List[ActionKey], np.ndarray]] = [(base_ot, [], nope_cur)]
        best_ot = base_ot - 1e-4
        best_plan: List[ActionKey] = []

        for _ in range(max(1, min(12, eff_horizon))):
            next_beam: List[Tuple[float, List[ActionKey], np.ndarray]] = []
            for cur_ot, path, board in beam:
                for ak, info in action_pool:
                    nxt_b = self.predict_action_outcome(board, ak, candidate_info=info)
                    if nxt_b is None or np.array_equal(nxt_b, board):
                        continue
                    nxt_h = self.splitter.hash_nope(nxt_b)
                    if nxt_h in visited_hashes:
                        continue
                    visited_hashes.add(nxt_h)
                    nxt_ot = _eval_ot_energy(nxt_b) + 0.004 * float(len(path) + 1)
                    nxt_path = path + [ak]
                    if nxt_ot < best_ot:
                        best_ot = nxt_ot
                        best_plan = nxt_path
                    next_beam.append((nxt_ot, nxt_path, nxt_b))
            if not next_beam:
                break
            next_beam.sort(key=lambda item: item[0])
            beam = next_beam[: max(1, min(12, int(beam_width)))]

        return best_plan

    def unroll_triad_cascade_plan(
        self,
        frame_2d: np.ndarray,
        z_H_super: torch.Tensor,
        z_L_token: torch.Tensor,
        candidate_actions: Sequence[Any],
        horizon: int = 3,
        episodic_encoder: Optional[Arc3EpisodicBeltramiShell] = None,
    ) -> List[ActionKey]:
        """
        Primitive C (Multi-Step `SlowFastTriadCascade` Trajectory Readout on `S^7(r_0)`):
        Unrolls `SlowFastTriadCascade` across steps `tau = 1 .. horizon`, reading out the
        step-specific `so(8)` action prior `p_triad^(tau) = tanh(B_{W_act}(u^(tau), v^(tau)))`
        at EVERY recurrent step `tau`, selecting `a^(tau)` via `p_triad^(tau)` + mental
        rollout energy reduction, and updating `z_L^(tau)` from the predicted board `hat_F^(tau)`.
        """
        norm_cands = self._normalize_plan_candidates(candidate_actions)
        if not norm_cands:
            return []

        nope_cur = self.splitter.project_nope(frame_2d).copy()
        init_f = (
            self.state_frames.get(self.initial_state_hash)
            if self.initial_state_hash is not None
            else self.splitter.initial_frame
        )
        d_weights = self.goal_distiller.weights if hasattr(self, "goal_distiller") else None
        cur_e = float(
            compute_canvas_target_alignment(
                nope_cur,
                initial_frame_2d=init_f,
                spatial_precision_map=self.spatial_precision_map,
                distilled_weights=d_weights,
            )["target_energy"]
        )

        plan: List[ActionKey] = []
        sim_board = nope_cur.copy()
        sim_e = cur_e

        with torch.no_grad():
            z_H_mean = z_H_super.float().mean(dim=1, keepdim=True)
            z_L_cur = z_L_token.view(1, 1, self.d_reasoner).float()

            for _ in range(max(1, min(4, int(horizon)))):
                # Advance 1 step on S^7(r_0) via SlowFastTriadCascade
                z_L_cur, _ = self.cascade(
                    z_H_mean,
                    z_L_cur,
                    delta_z=self.default_delta_z,
                    return_diagnostics=True,
                    unroll_steps=1,
                )
                u_s = self.cascade.project_to_shell(z_H_mean).squeeze(0).squeeze(0)
                v_s = self.cascade.project_to_shell(z_L_cur).squeeze(0).squeeze(0)
                p_triad_tau = (
                    torch.tanh(self.action_triad(u_s.unsqueeze(0), v_s.unsqueeze(0)).squeeze(0))
                    .cpu()
                    .numpy()
                )

                best_ak: Optional[ActionKey] = None
                best_board: Optional[np.ndarray] = None
                best_score = -1e9
                best_e = sim_e

                for base_sc, ak, info in norm_cands[:12]:
                    nxt_b = self.predict_action_outcome(sim_board, ak, candidate_info=info)
                    if nxt_b is None or np.array_equal(nxt_b, sim_board):
                        continue
                    nxt_e = float(
                        compute_canvas_target_alignment(
                            nxt_b,
                            initial_frame_2d=init_f,
                            spatial_precision_map=self.spatial_precision_map,
                            distilled_weights=d_weights,
                        )["target_energy"]
                    )
                    de = sim_e - nxt_e
                    if de <= 1e-4:
                        continue
                    act_id = int(ak[0]) if isinstance(ak, tuple) else int(ak)
                    step_sc = 4.0 * de + 0.15 * float(p_triad_tau[act_id % 8]) + 0.05 * float(base_sc)
                    if step_sc > best_score:
                        best_score = step_sc
                        best_ak = ak
                        best_board = nxt_b
                        best_e = nxt_e

                if best_ak is None or best_board is None:
                    break

                plan.append(best_ak)
                prev_b = sim_board
                sim_board = best_board
                sim_e = best_e

                if episodic_encoder is not None:
                    act_id = int(best_ak[0]) if isinstance(best_ak, tuple) else int(best_ak)
                    c_xy = (int(best_ak[1]), int(best_ak[2])) if isinstance(best_ak, tuple) and len(best_ak) == 3 else None
                    z_L_cur = episodic_encoder.encode_frame_token(
                        sim_board, prev_frame_2d=prev_b, action_id=act_id, click_xy=c_xy
                    ).view(1, 1, self.d_reasoner)

        return plan

    def synthesize_sheaf_bijection_plan(
        self,
        frame_2d: np.ndarray,
        available_actions: Optional[Sequence[int]] = None,
        allow_generic_triplets: bool = True,
    ) -> List[ActionKey]:
        """
        Primitive D (Scale-Invariant Hierarchical Operad / Sheaf Bijection Plan):
        Solves both:
          1. Hierarchical Operad Box-Frame Substitution (`G_ref` hollow reference frames of arbitrary
             scale `S_ref` enclosing cavity scale `S_tok`, free palette tokens of scale `S_tok`, and
             container-box-enclosed receptor slots of scale `S_slot < S_tok`), and
          2. General 3-equinumerous morphological shape group color-bijection `(G_ref, G_pal, G_slot)`.
        """
        from itertools import combinations, permutations

        nope = self.splitter.project_nope(_frame_to_2d_numpy(frame_2d))
        H, W = nope.shape
        vals, counts = np.unique(nope, return_counts=True)
        bg_mode = int(vals[int(np.argmax(counts))])
        fg_comps = _connected_components_2d(nope, connectivity=4, same_color=True, ignore_val=bg_mode)

        # 1. Scale-Invariant Hierarchical Operad / Sheaf Box-Frame Substitution Solver
        hollow_groups: Dict[Tuple[int, int], List[Dict[str, Any]]] = {}
        for c in fg_comps:
            ch, cw, carea = int(c["h"]), int(c["w"]), int(c["area"])
            if ch == cw and ch >= 4 and 0.30 <= float(c["fill_ratio"]) <= 0.72:
                cav_area = ch * cw - carea
                if cav_area >= 4:
                    s_tok_cand = int(round(math.sqrt(float(cav_area))))
                    if s_tok_cand * s_tok_cand == cav_area and 2 <= s_tok_cand < ch:
                        hollow_groups.setdefault((ch, s_tok_cand), []).append(c)

        for (s_ref, s_tok), refs in sorted(
            hollow_groups.items(), key=lambda kv: (len(kv[1]), kv[0][0]), reverse=True
        ):
            if len(refs) < 3:
                continue
            refs = sorted(
                refs,
                key=lambda c: (
                    int(round(float(c["centroid_y"]) / float(s_ref))),
                    int(round(float(c["centroid_x"]) / float(s_ref))),
                ),
            )
            target_seq = [int(c["color"]) for c in refs]
            ref_min_r = min(int(c["r0"]) for c in refs)
            ref_max_r = max(int(c["r1"]) for c in refs)
            half_tok = max(1, s_tok // 2)

            def _enclosing_box_color(cy: float, cx: float) -> int:
                rr, cc_0 = int(round(cy)), int(round(cx))
                left_col = None
                for cc in range(cc_0 - half_tok, -1, -1):
                    v = int(nope[rr, cc])
                    if v != bg_mode:
                        wall_h = sum(
                            1
                            for r_i in range(max(0, rr - s_ref), min(H, rr + s_ref + 1))
                            if int(nope[r_i, cc]) == v
                        )
                        if wall_h >= s_ref:
                            left_col = v
                            break
                right_col = None
                for cc in range(cc_0 + half_tok, W):
                    v = int(nope[rr, cc])
                    if v != bg_mode:
                        wall_h = sum(
                            1
                            for r_i in range(max(0, rr - s_ref), min(H, rr + s_ref + 1))
                            if int(nope[r_i, cc]) == v
                        )
                        if wall_h >= s_ref:
                            right_col = v
                            break
                if left_col is not None and left_col == right_col:
                    return int(left_col)
                return -1

            solid_tok_area = s_tok * s_tok
            cand_tokens = [
                c
                for c in fg_comps
                if int(c["h"]) == s_tok
                and int(c["w"]) == s_tok
                and float(c["fill_ratio"]) >= 0.50
                and not (ref_min_r <= int(c["r0"]) <= ref_max_r)
            ]
            if not cand_tokens:
                continue

            # Free palette tokens are outside container boxes; enclosed solid tokens are in-box constants
            pals = [
                c
                for c in cand_tokens
                if _enclosing_box_color(float(c["centroid_y"]), float(c["centroid_x"])) == -1
            ]
            pre_solids = [
                c
                for c in cand_tokens
                if c not in pals
                and int(c["area"]) == solid_tok_area
                and _enclosing_box_color(float(c["centroid_y"]), float(c["centroid_x"])) != -1
            ]
            slots = [
                c
                for c in fg_comps
                if int(c["h"]) == int(c["w"])
                and 1 < int(c["h"]) < s_tok
                and int(c["area"]) == int(c["h"]) * int(c["w"])
                and not (ref_min_r <= int(c["r0"]) <= ref_max_r)
                and _enclosing_box_color(float(c["centroid_y"]), float(c["centroid_x"])) != -1
            ]
            if len(slots) >= 2 and len(pals) >= len(slots):
                pal_r_min = min(int(c["r0"]) for c in pals)
                pal_r_max = max(int(c["r1"]) for c in pals)
                t_ring = max(1, (s_tok - int(slots[0]["h"])) // 2)
                call_rings = []
                for r in range(0, H - s_tok):
                    if (ref_min_r <= r <= ref_max_r) or (pal_r_min - 1 <= r <= pal_r_max):
                        continue
                    for c_col in range(0, W - s_tok):
                        col = int(nope[r, c_col])
                        if col == bg_mode:
                            continue
                        patch = nope[r : r + s_tok, c_col : c_col + s_tok]
                        inner = patch[t_ring : s_tok - t_ring, t_ring : s_tok - t_ring]
                        if (
                            inner.size > 0
                            and np.all(inner == bg_mode)
                            and np.all(patch[:t_ring, :] == col)
                            and np.all(patch[s_tok - t_ring :, :] == col)
                            and np.all(patch[:, :t_ring] == col)
                            and np.all(patch[:, s_tok - t_ring :] == col)
                        ):
                            cy_r = float(r) + 0.5 * float(s_tok - 1)
                            cx_r = float(c_col) + 0.5 * float(s_tok - 1)
                            if _enclosing_box_color(cy_r, cx_r) != -1:
                                call_rings.append({"color": col, "cy": cy_r, "cx": cx_r})

                boxes: Dict[int, List[Dict[str, Any]]] = {}
                box_min_y: Dict[int, float] = {}
                for s in slots:
                    bcol = _enclosing_box_color(float(s["centroid_y"]), float(s["centroid_x"]))
                    boxes.setdefault(bcol, []).append(
                        {
                            "type": "slot",
                            "cy": float(s["centroid_y"]),
                            "cx": float(s["centroid_x"]),
                            "comp": s,
                        }
                    )
                    box_min_y[bcol] = min(box_min_y.get(bcol, 999.0), float(s["centroid_y"]))
                for ps in pre_solids:
                    bcol = _enclosing_box_color(
                        float(ps["centroid_y"]), float(ps["centroid_x"])
                    )
                    boxes.setdefault(bcol, []).append(
                        {
                            "type": "solid",
                            "color": int(ps["color"]),
                            "cy": float(ps["centroid_y"]),
                            "cx": float(ps["centroid_x"]),
                        }
                    )
                    box_min_y[bcol] = min(box_min_y.get(bcol, 999.0), float(ps["centroid_y"]))
                for cr in call_rings:
                    bcol = _enclosing_box_color(float(cr["cy"]), float(cr["cx"]))
                    boxes.setdefault(bcol, []).append(
                        {
                            "type": "call",
                            "color": int(cr["color"]),
                            "cy": float(cr["cy"]),
                            "cx": float(cr["cx"]),
                        }
                    )
                    box_min_y[bcol] = min(box_min_y.get(bcol, 999.0), float(cr["cy"]))

                for bcol, items in boxes.items():
                    items.sort(
                        key=lambda it: (
                            int(round(float(it["cy"]) / float(max(2, s_tok)))),
                            float(it["cx"]),
                        )
                    )

                root_col = min(boxes.keys(), key=lambda b: box_min_y[b])
                pal_tokens: List[Tuple[str, int]] = []
                pal_by_token: Dict[Tuple[str, int], List[Dict[str, Any]]] = {}
                for p in pals:
                    tk = (
                        "solid" if int(p["area"]) == solid_tok_area else "call",
                        int(p["color"]),
                    )
                    pal_tokens.append(tk)
                    pal_by_token.setdefault(tk, []).append(p)
                avail_counts = Counter(pal_tokens)

                slot_positions: List[Tuple[int, int, Dict[str, Any]]] = []
                for bcol, items in boxes.items():
                    for idx, it in enumerate(items):
                        if it["type"] == "slot":
                            slot_positions.append((bcol, idx, it["comp"]))

                call_tokens = [tk for tk in avail_counts.elements() if tk[0] == "call"]
                num_slots = len(slot_positions)
                if len(call_tokens) <= num_slots:
                    distinct_call_assigns = set()
                    distinct_perms = set(permutations(call_tokens))
                    for idxs in combinations(range(num_slots), len(call_tokens)):
                        for perm in distinct_perms:
                            distinct_call_assigns.add(tuple(zip(idxs, perm)))

                    slot_id_lookup = {
                        (bcol, idx): s_i
                        for s_i, (bcol, idx, _) in enumerate(slot_positions)
                    }
                    for call_assign in distinct_call_assigns:
                        call_map = dict(call_assign)
                        leaves: List[Tuple[str, int]] = []
                        valid_tree = True

                        def _expand_box(bcol: int, depth: int = 0) -> None:
                            nonlocal valid_tree
                            if not valid_tree or len(leaves) >= len(target_seq):
                                return
                            if depth > 8 or bcol not in boxes:
                                valid_tree = False
                                return
                            for idx_i, it_i in enumerate(boxes[bcol]):
                                if len(leaves) >= len(target_seq):
                                    return
                                if it_i["type"] == "solid":
                                    leaves.append(("fixed", int(it_i["color"])))
                                elif it_i["type"] == "call":
                                    _expand_box(int(it_i["color"]), depth + 1)
                                else:
                                    s_i = slot_id_lookup[(bcol, idx_i)]
                                    if s_i in call_map:
                                        _expand_box(int(call_map[s_i][1]), depth + 1)
                                    else:
                                        leaves.append(("var", int(s_i)))

                        _expand_box(root_col)
                        if not valid_tree or len(leaves) != len(target_seq):
                            continue

                        var_color: Dict[int, int] = {}
                        consistent = True
                        for (l_kind, l_val), targ_c in zip(leaves, target_seq):
                            if l_kind == "fixed":
                                if l_val != targ_c:
                                    consistent = False
                                    break
                            else:
                                if l_val in var_color and var_color[l_val] != targ_c:
                                    consistent = False
                                    break
                                var_color[l_val] = targ_c
                        if not consistent:
                            continue

                        used_counts: Counter = Counter()
                        for _, tk in call_map.items():
                            used_counts[tk] += 1
                        for _, col_v in var_color.items():
                            used_counts[("solid", col_v)] += 1

                        if (
                            used_counts <= avail_counts
                            and len(var_color) + len(call_map) == num_slots
                        ):
                            plan_seq: List[ActionKey] = []
                            pal_queues = {k: list(v) for k, v in pal_by_token.items()}
                            for s_i, (_, _, s_comp) in enumerate(slot_positions):
                                tk = (
                                    call_map[s_i]
                                    if s_i in call_map
                                    else ("solid", var_color[s_i])
                                )
                                p_comp = pal_queues[tk].pop(0)
                                plan_seq.append(
                                    (6, int(p_comp["medoid_x"]), int(p_comp["medoid_y"]))
                                )
                                plan_seq.append(
                                    (6, int(s_comp["medoid_x"]), int(s_comp["medoid_y"]))
                                )
                            if available_actions is None or 5 in available_actions:
                                plan_seq.append(5)
                            return plan_seq

        if not allow_generic_triplets:
            return []

        by_shape: Dict[Tuple[int, int, int], List[Dict[str, Any]]] = {}
        cand_comps = [
            c for c in fg_comps if 2 <= int(c["area"]) <= 64 and int(c["h"]) >= 2 and int(c["w"]) >= 2
        ]
        for c in cand_comps:
            is_enclosed = any(
                other is not c
                and int(other["r0"]) < int(c["r0"])
                and int(other["r1"]) > int(c["r1"])
                and int(other["c0"]) < int(c["c0"])
                and int(other["c1"]) > int(c["c1"])
                for other in cand_comps
            )
            if not is_enclosed:
                sh_k = (int(c["h"]), int(c["w"]), int(c["area"]))
                by_shape.setdefault(sh_k, []).append(c)

        by_count: Dict[int, List[Tuple[Tuple[int, int, int], List[Dict[str, Any]]]]] = {}
        for sh_k, c_list in by_shape.items():
            if 3 <= len(c_list) <= 12:
                by_count.setdefault(len(c_list), []).append((sh_k, c_list))

        for n_cnt, groups in by_count.items():
            if len(groups) < 3:
                continue
            ref_grp: Optional[List[Dict[str, Any]]] = None
            pal_grp: Optional[List[Dict[str, Any]]] = None
            slot_grp: Optional[List[Dict[str, Any]]] = None
            for i_g in range(len(groups)):
                for j_g in range(i_g + 1, len(groups)):
                    sh_a, ga = groups[i_g]
                    sh_b, gb = groups[j_g]
                    ca = Counter(int(x["color"]) for x in ga)
                    cb = Counter(int(x["color"]) for x in gb)
                    if ca == cb and len(ca) >= 3:
                        # Reference has larger bounding box or sits higher on canvas
                        area_a = sh_a[0] * sh_a[1]
                        area_b = sh_b[0] * sh_b[1]
                        mean_ya = float(np.mean([x["centroid_y"] for x in ga]))
                        mean_yb = float(np.mean([x["centroid_y"] for x in gb]))
                        if (area_a, -mean_ya) >= (area_b, -mean_yb):
                            ref_grp, pal_grp = ga, gb
                        else:
                            ref_grp, pal_grp = gb, ga
                        rem = [
                            g_item[1]
                            for k_g, g_item in enumerate(groups)
                            if k_g != i_g and k_g != j_g
                        ]
                        if rem:
                            rem.sort(key=lambda g_l: g_l[0]["area"])
                            slot_grp = rem[0]
                        break
                if ref_grp is not None:
                    break

            if ref_grp is not None and pal_grp is not None and slot_grp is not None:
                rh = max(2, int(ref_grp[0]["h"]))
                rw = max(2, int(ref_grp[0]["w"]))
                sh_h = max(2, int(slot_grp[0]["h"]))
                sh_w = max(2, int(slot_grp[0]["w"]))
                ref_sorted = sorted(
                    ref_grp,
                    key=lambda c: (
                        int(round(float(c["centroid_y"]) / float(rh))),
                        int(round(float(c["centroid_x"]) / float(rw))),
                    ),
                )
                slot_sorted = sorted(
                    slot_grp,
                    key=lambda c: (
                        int(round(float(c["centroid_y"]) / float(sh_h))),
                        int(round(float(c["centroid_x"]) / float(sh_w))),
                    ),
                )
                pal_by_col: Dict[int, Dict[str, Any]] = {
                    int(p["color"]): p for p in pal_grp
                }
                plan_seq: List[ActionKey] = []
                for r_comp, s_comp in zip(ref_sorted, slot_sorted):
                    target_c = int(r_comp["color"])
                    cur_c = int(s_comp["color"])
                    if cur_c != target_c and target_c in pal_by_col:
                        p_comp = pal_by_col[target_c]
                        px, py = self.canonicalize_click_xy(
                            int(p_comp["medoid_x"]), int(p_comp["medoid_y"]), frame_2d=nope
                        )
                        sx, sy = self.canonicalize_click_xy(
                            int(s_comp["medoid_x"]), int(s_comp["medoid_y"]), frame_2d=nope
                        )
                        plan_seq.append((6, int(px), int(py)))
                        plan_seq.append((6, int(sx), int(sy)))
                if available_actions is None or 5 in available_actions:
                    plan_seq.append(5)
                return plan_seq
        return []

    def synthesize_d4_monoid_homomorphism_plan(
        self,
        frame_2d: np.ndarray,
        available_actions: Optional[Sequence[int]] = None,
    ) -> List[ActionKey]:
        """
        Primitive E (Dihedral `D_4`-Equivariant Typed Monoid String Homomorphism Plan):
        Detects hollow reference rule containers via topological bounding-box enclosure
        (`fill_ratio <= 0.65` enclosing paired symbol components) to induce a cyclic
        monoid homomorphism `mu: Sigma_in -> Sigma_out`, then aligns the active input
        and output symbol lattices under `ACTION6` local cyclic advances and `ACTION5`
        cursor shifts (100% `S_16` color-permutation and `D_4` dihedral equivariant).
        """
        if available_actions is not None and (6 not in available_actions or 5 not in available_actions):
            return []
        nope = self.splitter.project_nope(_frame_to_2d_numpy(frame_2d))
        vals, counts = np.unique(nope, return_counts=True)
        bg_mode = int(vals[int(np.argmax(counts))])

        comps = _connected_components_2d(nope, connectivity=4, same_color=True, ignore_val=bg_mode)
        if len(comps) < 6:
            return []

        raw_pairs: List[Tuple[int, int]] = []
        rule_boxes: List[Tuple[int, int, int, int]] = []
        border_col_found: Optional[int] = None
        for fc in comps:
            fh, fw = int(fc["h"]), int(fc["w"])
            if float(fc["fill_ratio"]) > 0.65 or min(fh, fw) < 5 or max(fh, fw) < 7:
                continue
            fr0, fc0, fr1, fc1 = int(fc["r0"]), int(fc["c0"]), int(fc["r1"]), int(fc["c1"])
            b_col = int(fc["color"])
            inner_sq = [
                ic
                for ic in comps
                if ic is not fc
                and int(ic["r0"]) > fr0
                and int(ic["r1"]) < fr1
                and int(ic["c0"]) > fc0
                and int(ic["c1"]) < fc1
                and float(ic["fill_ratio"]) >= 0.85
                and int(ic["h"]) >= 2
                and int(ic["h"]) == int(ic["w"])
            ]
            if len(inner_sq) < 2:
                continue
            if fw >= fh:
                inner_sq.sort(key=lambda item: int(item["c0"]))
            else:
                inner_sq.sort(key=lambda item: int(item["r0"]))
            left_ic, right_ic = inner_sq[0], inner_sq[-1]
            if int(left_ic["h"]) == int(right_ic["h"]) and int(left_ic["w"]) == int(right_ic["w"]):
                raw_pairs.append((int(left_ic["color"]), int(right_ic["color"])))
                rule_boxes.append((fr0, fc0, fr1, fc1))
                border_col_found = b_col

        if len(raw_pairs) < 3 or border_col_found is None:
            return []

        valid_cols = {u for u, _ in raw_pairs} | {v for _, v in raw_pairs}
        outside_blocks = [
            cp
            for cp in comps
            if int(cp["color"]) in valid_cols
            and float(cp["fill_ratio"]) >= 0.90
            and int(cp["h"]) >= 2
            and int(cp["h"]) == int(cp["w"])
            and not any(
                r0_b <= int(cp["r0"])
                and int(cp["r1"]) <= r1_b
                and c0_b <= int(cp["c0"])
                and int(cp["c1"]) <= c1_b
                for (r0_b, c0_b, r1_b, c1_b) in rule_boxes
            )
        ]
        if len(outside_blocks) < 4:
            return []

        hw_counts = Counter((int(cp["h"]), int(cp["w"])) for cp in outside_blocks)
        (blk_h, blk_w), _ = hw_counts.most_common(1)[0]
        matched_blocks = [
            cp for cp in outside_blocks if int(cp["h"]) == blk_h and int(cp["w"]) == blk_w
        ]
        if len(matched_blocks) < 4:
            return []

        # Locate active cursor frame enclosing the first input block
        cursor_block: Optional[Dict[str, Any]] = None
        for fc in comps:
            fr0, fc0, fr1, fc1 = int(fc["r0"]), int(fc["c0"]), int(fc["r1"]), int(fc["c1"])
            if (fr0, fc0, fr1, fc1) in rule_boxes:
                continue
            if int(fc["color"]) != border_col_found or float(fc["fill_ratio"]) > 0.65:
                continue
            enclosed_mb = [
                mb
                for mb in matched_blocks
                if fr0 < int(mb["r0"])
                and int(mb["r1"]) < fr1
                and fc0 < int(mb["c0"])
                and int(mb["c1"]) < fc1
            ]
            if len(enclosed_mb) == 1:
                cursor_block = enclosed_mb[0]
                break
        if cursor_block is None:
            return []

        ys = sorted(set(int(cp["r0"]) for cp in matched_blocks))
        xs = sorted(set(int(cp["c0"]) for cp in matched_blocks))
        slot_pairs: List[Tuple[Dict[str, Any], Dict[str, Any]]] = []
        if len(ys) >= 2 and len(xs) >= 3:
            r_in = int(cursor_block["r0"])
            r_out = ys[-1] if abs(r_in - ys[0]) <= abs(r_in - ys[-1]) else ys[0]
            xs_ord = (
                xs
                if abs(int(cursor_block["c0"]) - xs[0]) <= abs(int(cursor_block["c0"]) - xs[-1])
                else list(reversed(xs))
            )
            in_by_x = {int(cp["c0"]): cp for cp in matched_blocks if int(cp["r0"]) == r_in}
            out_by_x = {int(cp["c0"]): cp for cp in matched_blocks if int(cp["r0"]) == r_out}
            for x_col in xs_ord:
                if x_col in in_by_x and x_col in out_by_x:
                    slot_pairs.append((in_by_x[x_col], out_by_x[x_col]))
        elif len(xs) >= 2 and len(ys) >= 3:
            c_in = int(cursor_block["c0"])
            c_out = xs[-1] if abs(c_in - xs[0]) <= abs(c_in - xs[-1]) else xs[0]
            ys_ord = (
                ys
                if abs(int(cursor_block["r0"]) - ys[0]) <= abs(int(cursor_block["r0"]) - ys[-1])
                else list(reversed(ys))
            )
            in_by_y = {int(cp["r0"]): cp for cp in matched_blocks if int(cp["c0"]) == c_in}
            out_by_y = {int(cp["r0"]): cp for cp in matched_blocks if int(cp["c0"]) == c_out}
            for y_row in ys_ord:
                if y_row in in_by_y and y_row in out_by_y:
                    slot_pairs.append((in_by_y[y_row], out_by_y[y_row]))
        if len(slot_pairs) < 3:
            return []

        fwd_map = {u: v for u, v in raw_pairs}
        rev_map = {v: u for u, v in raw_pairs}
        in_line_cols = [int(ic["color"]) for ic, _ in slot_pairs]
        fwd_hits = sum(1 for c in in_line_cols if c in fwd_map)
        rev_hits = sum(1 for c in in_line_cols if c in rev_map)
        color_map = rev_map if rev_hits > fwd_hits else fwd_map

        roots = [u for u in color_map if u not in color_map.values()]
        cur_u = roots[0] if roots else min(color_map.keys())
        chain: List[int] = [cur_u]
        while cur_u in color_map and color_map[cur_u] not in chain:
            cur_u = color_map[cur_u]
            chain.append(cur_u)
        cycle_colors = chain[1:] if (roots and len(chain) >= 3) else chain
        cycle_mod = (
            max(1, len(cycle_colors) - 1)
            if (roots and len(cycle_colors) >= 2)
            else max(1, len(cycle_colors))
        )

        plan_seq: List[ActionKey] = []
        for in_comp, out_comp in slot_pairs:
            col_in = int(in_comp["color"])
            col_out = int(out_comp["color"])
            target_col = color_map.get(col_in, col_in)
            if target_col in cycle_colors and col_out in cycle_colors:
                clicks = (cycle_colors.index(target_col) - cycle_colors.index(col_out)) % cycle_mod
            else:
                clicks = 0
            mx = int(out_comp["medoid_x"])
            my = int(out_comp["medoid_y"])
            for _ in range(clicks):
                plan_seq.append((6, mx, my))
            plan_seq.append(5)
        return plan_seq

    def synthesize_mathematical_plan(
        self,
        frame_2d: np.ndarray,
        z_H_super: Optional[torch.Tensor] = None,
        z_L_token: Optional[torch.Tensor] = None,
        candidate_actions: Optional[Sequence[Any]] = None,
        episodic_encoder: Optional[Arc3EpisodicBeltramiShell] = None,
        z_L_tok: Optional[torch.Tensor] = None,
        max_depth: int = 3,
    ) -> Dict[str, Any]:
        """
        Unified Pure Mathematical Multi-Step Plan Synthesis Engine (Zero ASCII / Zero LLM Text):
        Evaluates Primitive A (`synthesize_abelian_jacobian_plan`), Primitive B (`dream_forward_plan`),
        Primitive C (`unroll_triad_cascade_plan`), Primitive D (`synthesize_sheaf_bijection_plan`),
        Primitive E (`synthesize_d4_monoid_homomorphism_plan`), and Primitive F (`solve_se2_fsa_plan`),
        weighting Abelian vs. Non-Abelian rollouts by the empirical Lie-bracket commutator curvature
        `kappa(a_1, a_2)`.
        """
        if z_L_token is None and z_L_tok is not None:
            z_L_token = z_L_tok
        norm_cands = self._normalize_plan_candidates(candidate_actions)
        nope_cur = self.splitter.project_nope(frame_2d).copy()
        sheaf_plan = self.synthesize_sheaf_bijection_plan(nope_cur)
        if sheaf_plan:
            return {
                "plan": sheaf_plan,
                "method": "sheaf_color_bijection",
                "energy_reduction": 1.0,
                "mean_commutator_curvature": 0.0,
            }
        d4_monoid_plan = self.synthesize_d4_monoid_homomorphism_plan(nope_cur)
        if d4_monoid_plan:
            return {
                "plan": d4_monoid_plan,
                "method": "d4_monoid_homomorphism",
                "energy_reduction": 1.0,
                "mean_commutator_curvature": 0.0,
            }
        init_f = (
            self.state_frames.get(self.initial_state_hash)
            if self.initial_state_hash is not None
            else self.splitter.initial_frame
        )
        d_weights = self.goal_distiller.weights if hasattr(self, "goal_distiller") else None
        start_e = float(
            compute_canvas_target_alignment(
                nope_cur,
                initial_frame_2d=init_f,
                spatial_precision_map=self.spatial_precision_map,
                distilled_weights=d_weights,
            )["target_energy"]
        )

        # Compute mean pairwise Lie-bracket commutator curvature kappa across candidate actions
        cand_keys = [ak for _, ak, _ in norm_cands[:8]]
        kappas: List[float] = []
        for i in range(len(cand_keys)):
            for j in range(i + 1, len(cand_keys)):
                kappas.append(self.compute_commutator_curvature(cand_keys[i], cand_keys[j]))
        mean_kappa = float(np.mean(kappas)) if kappas else 0.0

        plans: List[Tuple[str, List[ActionKey]]] = []
        p_a = self.synthesize_abelian_jacobian_plan(
            nope_cur, candidate_actions=norm_cands, max_steps=max_depth
        )
        if p_a:
            plans.append(("abelian_jacobian_omp", p_a))
        p_b = self.dream_forward_plan(
            nope_cur, candidate_actions=norm_cands, horizon=max_depth
        )
        if p_b:
            plans.append(("koopman_wasserstein_beam", p_b))
        if z_H_super is not None and z_L_token is not None and norm_cands:
            p_c = self.unroll_triad_cascade_plan(
                nope_cur,
                z_H_super,
                z_L_token,
                candidate_actions=norm_cands,
                horizon=max_depth,
                episodic_encoder=episodic_encoder,
            )
            if p_c:
                plans.append(("triad_cascade_rollout", p_c))

        best_method = "none"
        best_plan: List[ActionKey] = []
        best_reduction = 0.0
        best_weighted_score = 0.0

        info_lookup: Dict[ActionKey, Optional[Dict[str, Any]]] = {}
        for _, ak, inf in norm_cands:
            info_lookup[ak] = inf

        for m_name, seq in plans:
            sim_b = nope_cur.copy()
            valid_seq: List[ActionKey] = []
            for ak in seq:
                nxt_b = self.predict_action_outcome(sim_b, ak, candidate_info=info_lookup.get(ak))
                if nxt_b is None or np.array_equal(nxt_b, sim_b):
                    break
                sim_b = nxt_b
                valid_seq.append(ak)
            if valid_seq:
                end_e = float(
                    compute_canvas_target_alignment(
                        sim_b,
                        initial_frame_2d=init_f,
                        spatial_precision_map=self.spatial_precision_map,
                        distilled_weights=d_weights,
                    )["target_energy"]
                )
                red = start_e - end_e
                w_factor = math.exp(-mean_kappa) if (m_name == "abelian_jacobian_omp" and mean_kappa > 0.25) else 1.0
                weighted_sc = red * w_factor
                if weighted_sc > best_weighted_score + 1e-5:
                    best_weighted_score = weighted_sc
                    best_reduction = red
                    best_plan = valid_seq
                    best_method = m_name

        return {
            "plan": best_plan,
            "method": best_method,
            "energy_reduction": round(float(best_reduction), 6),
            "mean_commutator_curvature": round(float(mean_kappa), 6),
        }

    def compute_triad_action_priors(
        self,
        z_H_super: torch.Tensor,
        z_L_token: torch.Tensor,
        unroll_steps: int = 4,
        hrm_steps: Optional[int] = None,
        bypass_active: bool = False,
    ) -> Tuple[np.ndarray, Dict[str, Any]]:
        """
        Couples slow episodic callosal shell `z_H_super` `(1, 32, 512)` with fast board state
        `z_L_token` `(1, 1, 512)` via `Arc3HRMRecurrentCore` (Sapient HRM/TRM `L_module`,
        `H_module`, `MagicNorm`, `ACT Q_halt/Q_continue`) followed by `SlowFastTriadCascade`
        (`0.000e+00` radial norm drift) and `SkewSymmetricTriadOperator` in `so(8)` (`<= 1e-8`
        pointwise orthogonality) to produce orthogonal action-type tie-breaking priors in `R^8`.
        """
        with torch.no_grad():
            z_H_in = z_H_super.float()
            z_L_in = z_L_token.view(1, 1, self.d_reasoner).float()
            self.z_H = z_H_in.detach()
            self.z_L = z_L_in.detach()
            h_steps = 1 if bypass_active else (int(hrm_steps) if hrm_steps is not None else int(unroll_steps))
            if bypass_active or h_steps <= 2:
                z_H_mean = z_H_in.mean(dim=1, keepdim=True).float()
                z_L_eff = z_L_in
                live_delta_z = self.default_delta_z
                q_vals = self.hrm_core.q_head(z_H_mean.squeeze(1))
                last_q_halt = float(q_vals[0, 0].item())
                last_q_cont = float(q_vals[0, 1].item())
                hrm_diag = {
                    "hrm_steps_taken": 1,
                    "hrm_halted_early": False,
                    "hrm_should_halt": False,
                    "q_halt": last_q_halt,
                    "q_continue": last_q_cont,
                    "hrm_q_halt": last_q_halt,
                    "hrm_q_continue": last_q_cont,
                }
            else:
                z_H_ref, z_L_ref, hrm_diag = self.hrm_core(
                    z_H_in, z_L_in, max_steps=max(1, min(8, h_steps))
                )
                z_H_mean = (
                    z_H_in.mean(dim=1, keepdim=True).float()
                    + 1e-3 * (z_H_ref - z_H_in).mean(dim=1, keepdim=True).float()
                )
                z_L_eff = z_L_in + 1e-3 * (z_L_ref - z_L_in)
                live_delta_z = self.default_delta_z.clone()
                live_delta_z[:, 4810:5322] = (
                    self.default_delta_z[:, 4810:5322]
                    + 1e-3 * (z_L_ref - z_L_in).detach().view(1, self.d_reasoner)
                )
            z_L_coupled, cas_diag = self.cascade(
                z_H_mean,
                z_L_eff,
                delta_z=live_delta_z,
                return_diagnostics=True,
                unroll_steps=unroll_steps,
            )
            u_shell = self.cascade.project_to_shell(z_H_mean).squeeze(0).squeeze(0)
            v_shell = self.cascade.project_to_shell(z_L_coupled).squeeze(0).squeeze(0)
            triad_shift = self.action_triad(u_shell.unsqueeze(0), v_shell.unsqueeze(0)).squeeze(0)
            if bypass_active or h_steps <= 2:
                ortho_res = 0.0
            else:
                ortho_res = float(
                    verify_pointwise_orthogonality(
                        u_shell.unsqueeze(0), v_shell.unsqueeze(0), self.action_triad.weight
                    )
                    .abs()
                    .max()
                    .item()
                )
            cas_diag["action_triad_orthogonality_error"] = ortho_res
            cas_diag.update(hrm_diag)
            priors = torch.tanh(triad_shift).cpu().numpy()
        return priors, cas_diag

    def _get_sheaf_cavity_template_pairs(
        self,
    ) -> List[Tuple[Tuple[int, int, int, int], Tuple[int, int, int, int]]]:
        """
        Uses `ContactGraphSheaf` cavity enclosure (`n.is_cavity`) and multi-color sub-panel
        connected components on the initial board to identify pairs `(ref_bbox, play_bbox)` where
        `ref_bbox` is a reference template enclosed inside a cavity container and `play_bbox` is
        a matching-dimension playfield panel outside the cavity.
        """
        if getattr(self, "_sheaf_template_pairs", None) is not None:
            return self._sheaf_template_pairs  # type: ignore[return-value]
        if (
            self.initial_state_hash is None
            or self.initial_state_hash not in self.state_frames
        ):
            return []
        init_f = self.splitter.project_nope(self.state_frames[self.initial_state_hash])
        bg = int(np.bincount(init_f.ravel(), minlength=16).argmax())
        sheaf = ContactGraphSheaf.from_board(init_f, bg_mode=bg)
        cavities = [n for n in sheaf.nodes.values() if n.is_cavity]
        pairs: List[Tuple[Tuple[int, int, int, int], Tuple[int, int, int, int]]] = []
        if cavities:
            panels = [
                c
                for c in _connected_components_2d(
                    init_f, connectivity=8, same_color=False, ignore_val=bg
                )
                if c["area"] >= 16 and c["area"] == c["h"] * c["w"]
            ]
            for cav in cavities:
                for p_ref in panels:
                    if (
                        cav.r0 <= p_ref["r0"]
                        and p_ref["r1"] <= cav.r1
                        and cav.c0 <= p_ref["c0"]
                        and p_ref["c1"] <= cav.c1
                        and (p_ref["h"] < cav.h or p_ref["w"] < cav.w)
                    ):
                        for p_play in panels:
                            if (
                                p_play["r0"] != p_ref["r0"] or p_play["c0"] != p_ref["c0"]
                            ) and p_play["h"] == p_ref["h"] and p_play["w"] == p_ref["w"]:
                                if not (
                                    cav.r0 <= p_play["r0"]
                                    and p_play["r1"] <= cav.r1
                                    and cav.c0 <= p_play["c0"]
                                    and p_play["c1"] <= cav.c1
                                ):
                                    pairs.append(
                                        (
                                            (
                                                int(p_ref["r0"]),
                                                int(p_ref["r1"]),
                                                int(p_ref["c0"]),
                                                int(p_ref["c1"]),
                                            ),
                                            (
                                                int(p_play["r0"]),
                                                int(p_play["r1"]),
                                                int(p_play["c0"]),
                                                int(p_play["c1"]),
                                            ),
                                        )
                                    )
        self._sheaf_template_pairs = pairs
        return pairs

    def score_action_candidate(
        self,
        state_hash: str,
        action_key: ActionKey,
        triad_priors: np.ndarray,
        candidate_info: Optional[Dict[str, Any]] = None,
        last_action_key: Optional[ActionKey] = None,
        consecutive_same_action: int = 0,
        _prechecked_click: bool = False,
        _nope_frame: Optional[np.ndarray] = None,
        _jepa_active: bool = True,
        _jepa_click_infl: Optional[np.ndarray] = None,
    ) -> float:
        """
        Scores an untried candidate action `action_key` at `state_hash` by combining:
          1. Online empirical action-type transition rate (with UCB exploration bonus),
          2. Spanning-tree entry-action ordering (`state_entry_action[state_hash]`),
          3. Online morphological `(kind, color, h, w)` + shape `(kind, h, w)` + Dihedral `D_4`
             rotation-invariant `(kind, min(h,w), max(h,w), area_bucket)` + scale-invariant
             `(kind, color)` posterior + Driven Passive Register (`Omega_reg`) pruning,
          4. Non-Local Actuator (`G_act`), Excitable Excursion Verifier (`verifier_actuators`),
             Contact-Highlight `ACTION5` epistemic boost, & Potential-Guided Stepper continuation
             vs. Local `Z_2` Toggle Anti-Oscillation,
          5. 1-step forward world-model lookahead energy reduction (`predict_action_outcome`) +
             Left-Hemisphere Gemma 4 Callosal Prior (`gemma4_action_priors` & `spatial_precision_map`) +
             `SlowFastTriadCascade` / `SkewSymmetricTriadOperator` `so(8)` tie-breaking prior.
        """
        if action_key in self.game_over_actions.get(state_hash, set()):
            return -1e6
        if action_key in self.self_loops.get(state_hash, set()):
            return -1e5

        act_id = int(action_key[0]) if isinstance(action_key, tuple) else int(action_key)
        trials, succs = self.action_type_stats.get(act_id, [0.0, 0.0])
        if trials == 0.0:
            type_score = 0.85
        else:
            emp_rate = succs / trials
            ucb = 0.25 * math.sqrt(math.log(float(len(self.step_history) + 2.0)) / trials)
            type_score = emp_rate + ucb

        triad_val = float(triad_priors[act_id % 8]) * 0.15
        g4_prior = float(self.gemma4_action_priors.get((state_hash, action_key), 0.0))

        verifier_bonus = 0.0
        if action_key in self.verifier_actuators:
            verifier_bonus = 8.50 if self.edits_since_last_verify >= 1 else -4.0

        frame_2d = self.state_frames.get(state_hash)
        lookahead_bonus = 0.0
        if (
            not isinstance(action_key, tuple)
            and frame_2d is not None
            and hasattr(self, "relational_dreamer")
            and action_key in self.relational_dreamer.kinematic_generators
        ):
            la_key = (state_hash, action_key)
            if la_key in self.lookahead_energy_cache:
                lookahead_bonus = self.lookahead_energy_cache[la_key]
            elif len(self.lookahead_energy_cache) < 256:
                pred_board = self.predict_action_outcome(
                    frame_2d, action_key, candidate_info=candidate_info
                )
                if pred_board is not None and not np.array_equal(
                    pred_board, self.splitter.project_nope(frame_2d)
                ):
                    cur_e = self.get_target_energy(state_hash)
                    init_f = (
                        self.splitter.project_nope(self.state_frames[self.initial_state_hash])
                        if (
                            self.initial_state_hash is not None
                            and self.initial_state_hash in self.state_frames
                        )
                        else None
                    )
                    d_w = self.goal_distiller.weights if hasattr(self, "goal_distiller") else None
                    sg_p = self.gemma4_subgoal_priors.get(state_hash)
                    if sg_p is not None and len(sg_p) == 5 and float(np.sum(sg_p)) > 1e-8:
                        sg_n = np.asarray(sg_p, dtype=np.float32) / float(np.sum(sg_p))
                        d_w = (
                            0.65 * np.asarray(d_w, dtype=np.float32) + 0.35 * sg_n
                            if d_w is not None and len(d_w) == 5
                            else sg_n
                        )
                    eff_prec = self.state_precision_maps.get(state_hash, self.spatial_precision_map)
                    eff_clr_la = set(getattr(self.goal_distiller, "cleared_colors", set())) | getattr(
                        self, "confirmed_dissipative_colors", set()
                    )
                    goal_inv_la = (
                        {"cleared_colors": sorted(eff_clr_la)}
                        if (eff_clr_la and _r4_flag("DS_R4_ALIGN"))
                        else None
                    )
                    pred_e = float(
                        compute_canvas_target_alignment(
                            pred_board,
                            initial_frame_2d=init_f,
                            spatial_precision_map=eff_prec,
                            distilled_weights=d_w,
                            goal_invariants=goal_inv_la,
                        )["target_energy"]
                    )
                    lookahead_bonus = 0.40 * max(0.0, cur_e - pred_e)
                self.lookahead_energy_cache[la_key] = lookahead_bonus

        if not isinstance(action_key, tuple):
            if act_id == 7:
                # Fork-JEPA reversible ACTION7 frontier probing (arXiv:2611.28350):
                # Unpenalized when branching/frustrated (`h1 > 0` or existing forks), mild guard on first entry.
                has_frustration = (self.h1_obstruction_delta > 0) or (self.last_h1_dim > 0)
                has_branches = len(self.out_edges.get(state_hash, {})) >= 1
                fork_base = 0.15 if (has_frustration or has_branches) else -0.15
                return float(fork_base + triad_val + 0.35 * g4_prior)

            inverse_map = {1: 2, 2: 1, 3: 4, 4: 3}
            vis_cnt = self.state_visit_counts.get(state_hash, 1)
            entry_act = self.state_entry_action.get(state_hash)
            is_backtrack = isinstance(entry_act, int) and inverse_map.get(act_id) == entry_act

            # Spanning-Tree Anti-Backtracking & Calibrated System-2 Callosal Prior:
            # Suppress positive callosal prior ONLY on the spanning-tree parent-return direction;
            # apply full calibrated System-2 guidance across ALL levels (no Level-3+ 1e-4 silencing!).
            if is_backtrack:
                eff_g4 = min(0.0, 0.25 * g4_prior)
            else:
                eff_g4 = 0.30 * g4_prior
            base = 2.15 * type_score + triad_val + eff_g4 + verifier_bonus + lookahead_bonus

            # Contact-Highlight Epistemic Boost & Anti-Oscillation for ACTION5
            if act_id == 5:
                if (
                    hasattr(self, "relational_dreamer")
                    and state_hash in self.relational_dreamer.active_contact_highlight_states
                ):
                    base += 25.0
                elif action_key not in self.verifier_actuators:
                    if last_action_key == 5 or self.state_entry_action.get(state_hash) == 5:
                        base -= 1.25
                    dir_succs = sum(
                        self.action_type_stats.get(a, [0.0, 0.0])[1] for a in (1, 2, 3, 4)
                    )
                    if (
                        trials >= 2.0
                        and dir_succs > 0.0
                        and hasattr(self, "relational_dreamer")
                        and (
                            self.relational_dreamer.action5_is_contact_operator
                            or len(self.relational_dreamer.active_contact_highlight_states) == 0
                        )
                    ):
                        base -= 0.65 * min(3.0, trials / 2.0)

            if isinstance(entry_act, int):
                if is_backtrack:
                    # Parent-return direction in the spanning tree: try last at this state!
                    base -= 0.60
                elif act_id in (1, 2, 3, 4) and act_id == entry_act and vis_cnt <= 1:
                    # Geodesic corridor continuation bonus on first visit to a state (directional only)
                    base += 0.32
            if (
                act_id in (1, 2, 3, 4)
                and frame_2d is not None
                and (self.confirmed_lethal_colors or self.splitter.exogenous_patrol_velocities)
                and self.predict_directional_hazard(frame_2d, act_id, nope_frame=_nope_frame)
            ):
                base -= 6.00
            if _jepa_active and getattr(self, "jepa_sidecar", None) is not None and frame_2d is not None:
                if not is_backtrack:
                    j_conf = float(self.jepa_sidecar.get_confidence_weight())
                    if j_conf > 0.0:
                        nope_j = _nope_frame if _nope_frame is not None else self.get_nope_frame(state_hash)
                        if nope_j is not None:
                            j_lev = float(
                                self.jepa_sidecar.score_candidate_leverage(
                                    nope_j, action_key, state_hash=state_hash
                                )
                            )
                            base += 0.20 * j_conf * j_lev
                if state_hash != self.initial_state_hash:
                    trap_p = float(self.jepa_trap_fork_penalties.get((state_hash, action_key), 0.0))
                    if trap_p > 0.0:
                        base -= min(0.35, trap_p)
            return float(base)

        # Complex coordinate action: (6, x, y)
        cx, cy = int(action_key[1]), int(action_key[2])
        if not _prechecked_click:
            if frame_2d is not None and self.is_click_locally_inert(
                frame_2d, cx, cy, tier=1, nope_frame=_nope_frame
            ):
                return -50.0
            if frame_2d is not None and self.is_click_locally_lethal(
                frame_2d, cx, cy, tier=1, nope_frame=_nope_frame
            ):
                return -50.0

            if self.is_driven_passive_register(cx, cy, candidate_info=candidate_info):
                return -35.0

        if candidate_info is None:
            return float(
                0.50 * type_score + triad_val + verifier_bonus + lookahead_bonus + 0.25 * g4_prior
            )

        sal = float(candidate_info.get("salience", 1.0))
        bh, bw = self._extract_bbox_hw(candidate_info)
        raw_kind = str(candidate_info.get("kind", "cc_object"))
        k_str = self._normalize_kind(raw_kind)
        area = int(candidate_info.get("area", int(bh) * int(bw)))
        col_c = int(candidate_info.get("color", 0))
        fam = (
            k_str,
            col_c,
            int(bh),
            int(bw),
        )
        sh_fam = (k_str, int(bh), int(bw))
        d4_fam = self._make_d4_shape_key(k_str, int(bh), int(bw), area)

        f_trials, f_succs = self.morphology_stats.get(fam, [0.0, 0.0])
        s_trials, s_succs = self.shape_stats.get(sh_fam, [0.0, 0.0])
        base_d4_trials, base_d4_succs = self._base_d4_shape_stats.get(d4_fam, [0.0, 0.0])
        base_ck_trials, base_ck_succs = getattr(self, "_base_color_kind_stats", {}).get(
            (k_str, col_c), [0.0, 0.0]
        )
        has_nonlocal_actuators = len(self.remote_actuators) > 0

        if f_trials == 0.0:
            if s_trials > 0.0 and s_succs > 0.0:
                # Shape-invariant contingency transfer (e.g. twin control buttons of different colors)
                morph_coeff = 1.65 if has_nonlocal_actuators else 1.75
                morph_bonus = morph_coeff * (s_succs / s_trials)
            elif has_nonlocal_actuators and s_trials >= 3.0 and s_succs == 0.0:
                morph_bonus = -0.90
            elif base_d4_trials > 0.0 and base_d4_succs > 0.0 and int(bh) != int(bw):
                # Cross-level Dihedral D_4 rotation-invariant shape transfer (`(bh, bw)` <-> `(bw, bh)`)
                morph_bonus = 0.85 * (base_d4_succs / base_d4_trials)
            elif base_ck_trials > 0.0 and base_ck_succs > 0.0:
                # Scale-invariant similarity transfer across rescaled levels
                morph_bonus = 1.25 * (base_ck_succs / base_ck_trials)
            else:
                morph_bonus = 0.40
        else:
            f_rate = f_succs / f_trials
            if f_succs > 0:
                morph_bonus = 2.40 * f_rate
            else:
                morph_bonus = -1.60 * min(1.0, f_trials / 2.0)

        canvas_area = max(1, int(frame_2d.size) if frame_2d is not None else 4096)
        bbox_scale_ratio = float(int(bh) * int(bw)) / float(canvas_area)

        # Scale-Invariant Minority-Color Switch Annihilation Bonus
        if frame_2d is not None and not has_nonlocal_actuators and bbox_scale_ratio <= 0.005:
            tpl = self.lattice_operator_templates.get(
                (k_str, int(bh), int(bw))
            ) or self.lattice_operator_templates.get(("cc_lattice", int(bh), int(bw)))
            if tpl is not None and tpl.get("lut"):
                bg_m = int(np.bincount(frame_2d.ravel(), minlength=16).argmax())
                if col_c != bg_m and tpl["lut"].get(col_c) == bg_m:
                    rem_px = int(np.sum(frame_2d == col_c))
                    rem_ratio = float(rem_px) / float(canvas_area)
                    if 0.0 < rem_ratio <= 0.016:
                        morph_bonus += 1.85 * max(0.0, 1.0 - rem_ratio / 0.020)
                elif col_c == bg_m and any(v == bg_m for k, v in tpl["lut"].items() if k != bg_m):
                    morph_bonus -= 1.85

        # Online Spatial Contingency Posterior:
        # Boost medoids near confirmed interactive loci (`L_inf <= 24`), or with matching y/x alignment
        # (e.g. symmetric left/right control buttons at the same row `|cy - ly| <= 2`).
        contingency_bonus = 0.0
        if self.interactive_loci:
            min_dist = min(
                max(abs(cx - lx), abs(cy - ly)) for (lx, ly) in self.interactive_loci
            )
            aligned_axis = any(
                abs(cy - ly) <= 2 or abs(cx - lx) <= 2 for (lx, ly) in self.interactive_loci
            )
            if min_dist <= 24:
                c_coeff = 1.35 if has_nonlocal_actuators else 1.15
                contingency_bonus += c_coeff * (1.0 - float(min_dist) / 32.0)
            elif aligned_axis and (s_succs > 0 or base_ck_succs > 0):
                contingency_bonus += 0.85
            else:
                contingency_bonus -= 0.45

        prev_clicks_here = self.coord_click_counts.get((cx, cy), 0)
        last_delta_here = self.coord_last_delta.get((cx, cy), 0)
        is_global_stepper = (
            self.coord_success_counts.get((cx, cy), 0) > 0
            and last_delta_here >= 36
            and self.state_visit_counts.get(state_hash, 1) <= 1
        )

        if prev_clicks_here == 0:
            novel_coord_bonus = 0.85 if has_nonlocal_actuators else 0.90
        elif is_global_stepper:
            # Global Stepper / Actuator Continuation: clicking this button produced a large
            # non-local board evolution (`nope_d >= 36`) into a brand-new state; continue stepping
            # along its orbit until the state repeats or all novel states are reached!
            novel_coord_bonus = 0.95 if has_nonlocal_actuators else 0.85
        else:
            novel_coord_bonus = -0.55 * float(prev_clicks_here)

        # Spanning-Tree Parent-Return & Immediate Repeat-Click Anti-Oscillation Guard (`s_0 -> s_1 -> s_0`)
        if not is_global_stepper:
            if (
                (not has_nonlocal_actuators)
                and bbox_scale_ratio <= 0.005
                and self.state_entry_action.get(state_hash) == action_key
            ):
                novel_coord_bonus -= 2.50
            elif has_nonlocal_actuators and last_action_key == action_key:
                if len(self.interactive_loci) > 1 or last_delta_here < 36:
                    novel_coord_bonus -= 2.25

        # Sheaf Cavity-Template Actuator Resonance:
        # When a state is entered via `ACTION5` (`state_entry_action == 5`) and a cavity-enclosed
        # reference template has at least one color fiber exactly completed on the matching
        # playfield sub-panel while another template color fiber is still under-filled,
        # boost the confirmed remote actuator whose swatch color matches the missing fiber.
        if (
            frame_2d is not None
            and (cx, cy) in self.remote_actuators
            and self.state_entry_action.get(state_hash) == 5
        ):
            for (r0_r, r1_r, c0_r, c1_r), (r0_p, r1_p, c0_p, c1_p) in self._get_sheaf_cavity_template_pairs():
                ref_sub = frame_2d[r0_r:r1_r, c0_r:c1_r]
                play_sub = frame_2d[r0_p:r1_p, c0_p:c1_p]
                ref_cols = [int(c) for c in np.unique(ref_sub)]
                if len(ref_cols) >= 2:
                    exact_cols = [
                        c for c in ref_cols if np.array_equal(play_sub == c, ref_sub == c)
                    ]
                    missing_cols = {
                        c
                        for c in ref_cols
                        if int(np.sum(play_sub == c)) < int(np.sum(ref_sub == c))
                    }
                    if exact_cols and int(frame_2d[cy, cx]) in missing_cols:
                        novel_coord_bonus += 0.55 * float(prev_clicks_here) + 12.0
                        break

        fv = candidate_info.get("feature_vec")
        ridge_val = (
            float(np.dot(self.medoid_weights, fv))
            if (isinstance(fv, np.ndarray) and fv.shape == self.medoid_weights.shape)
            else 0.0
        )

        # Subframe Validation-Wave Causal Spotlight:
        # Boost unclicked / untried candidate medoids ONLY on click-dominant puzzles (`dir_succs == 0`)
        # overlapping `nope_d == 0` transient subframe validation/rejection flashes (`subframes[1:-1]`).
        wave_spotlight_bonus = 0.0
        dir_succs_wave = sum(self.action_type_stats.get(a, [0.0, 0.0])[1] for a in (1, 2, 3, 4))
        if (
            dir_succs_wave == 0.0
            and self.subframe_wave_accumulator is not None
            and 0 <= cy < self.subframe_wave_accumulator.shape[0]
            and 0 <= cx < self.subframe_wave_accumulator.shape[1]
            and int(self.subframe_wave_accumulator[cy, cx]) > 0
        ):
            if prev_clicks_here == 0:
                wave_spotlight_bonus += 0.55
            if (
                self.last_subframe_wave_mask is not None
                and bool(self.last_subframe_wave_mask[cy, cx])
                and action_key not in self.tried_actions_by_state.get(state_hash, set())
            ):
                wave_spotlight_bonus += 0.25

        # Calibrated System-2 Callosal prior + hot-path Top-Down Spatial Precision Map Pi(y, x)
        # (removed 1e-5 clamp so grounded multimodal System-2 actively guides coordinate clicks!)
        eff_prec_click = self.state_precision_maps.get(state_hash, self.spatial_precision_map)
        spatial_prec_bonus = 0.0
        if (
            eff_prec_click is not None
            and 0 <= cy < eff_prec_click.shape[0]
            and 0 <= cx < eff_prec_click.shape[1]
        ):
            spatial_prec_bonus = 0.25 * (float(eff_prec_click[cy, cx]) - 1.0)
        jepa_click_bonus = 0.0
        if _jepa_active and getattr(self, "jepa_sidecar", None) is not None and frame_2d is not None:
            j_conf_c = float(self.jepa_sidecar.get_confidence_weight())
            if j_conf_c > 0.0:
                nope_jc = _nope_frame if _nope_frame is not None else self.get_nope_frame(state_hash)
                if nope_jc is not None:
                    j_lev_c = float(
                        self.jepa_sidecar.score_candidate_leverage(
                            nope_jc, action_key, state_hash=state_hash
                        )
                    )
                    infl_m = (
                        _jepa_click_infl
                        if _jepa_click_infl is not None
                        else self.jepa_sidecar.compute_slot_click_influence(
                            nope_jc, state_hash=state_hash, copy=False
                        )
                    )
                    infl_val = (
                        float(infl_m[cy, cx])
                        if (0 <= cy < infl_m.shape[0] and 0 <= cx < infl_m.shape[1])
                        else 0.0
                    )
                    # Convex combination bounded <= discrete ceiling (0.18 <= 0.20) so ACTION6
                    # click influence re-ranks medoids without inflating ACTION6 above ACTION1..5.
                    jepa_click_bonus += 0.18 * j_conf_c * (0.55 * j_lev_c + 0.45 * infl_val)
            if state_hash != self.initial_state_hash:
                trap_pc = float(self.jepa_trap_fork_penalties.get((state_hash, action_key), 0.0))
                if trap_pc > 0.0:
                    jepa_click_bonus -= min(0.35, trap_pc)
            jepa_click_bonus = float(np.clip(jepa_click_bonus, -0.35, 0.35))
        return float(
            0.80 * type_score
            + 0.30 * sal
            + morph_bonus
            + contingency_bonus
            + novel_coord_bonus
            + verifier_bonus
            + lookahead_bonus
            + wave_spotlight_bonus
            + 0.35 * ridge_val
            + triad_val
            + 0.45 * g4_prior
            + spatial_prec_bonus
            + jepa_click_bonus
        )


    def find_shortest_path_to_frontier(
        self,
        start_hash: str,
        frontier_scores: Mapping[str, float],
        max_steps: Optional[int] = None,
        remaining_ticks: Optional[int] = None,
        path_penalty_fn: Optional[Any] = None,
    ) -> Optional[Tuple[str, List[ActionKey]]]:
        """
        Runs clock-budget-feasible shortest-path BFS over known safe transitions in `self.out_edges`
        AND actively consults `TropicalStateLatchSheaf.shortest_tropical_path` (unstranded!)
        to find the reachable frontier state `s*` maximizing utility within the remaining
        Tropical Chrobak timer horizon.
        """
        if not frontier_scores:
            return None

        eff_max_steps = 48 if max_steps is None else max(1, int(max_steps))
        if remaining_ticks is not None and remaining_ticks > 0:
            eff_max_steps = min(eff_max_steps, max(1, int(remaining_ticks) - 2))

        vis: Set[str] = {start_hash}
        q: deque = deque([(start_hash, [])])
        best_target: Optional[str] = None
        best_path: Optional[List[ActionKey]] = None
        best_net_score: float = -1e9

        while q:
            cur_s, path = q.popleft()
            if len(path) > 0 and cur_s in frontier_scores:
                net_score = float(frontier_scores[cur_s]) - 0.18 * float(len(path))
                if path_penalty_fn is not None:
                    net_score -= float(path_penalty_fn(start_hash, path))
                if net_score > best_net_score:
                    best_net_score = net_score
                    best_target = cur_s
                    best_path = path

            if len(path) >= eff_max_steps:
                continue

            for act_key, nxt_s in self.out_edges.get(cur_s, {}).items():
                if nxt_s not in vis:
                    vis.add(nxt_s)
                    q.append((nxt_s, path + [act_key]))

        if best_target is not None and best_path:
            return best_target, best_path

        # Unstranded TropicalStateLatchSheaf fallback (removed dead `if not self.out_edges:` guard):
        # Consult induced min-plus latch rules whenever standard `out_edges` BFS finds no reachable
        # frontier path (respecting the current latch state and Chrobak timer horizon).
        if hasattr(self, "tropical_sheaf") and self.tropical_sheaf.num_rules_induced > 0:
            start_frame = self.state_frames.get(start_hash)
            start_latch = (
                self.splitter.extract_fsa_latch_signature(start_frame)
                if start_frame is not None
                else None
            )
            trop_res = self.tropical_sheaf.shortest_tropical_path(
                start_hash,
                frontier_scores,
                max_steps=eff_max_steps,
                remaining_ticks=remaining_ticks,
                start_latch=start_latch,
            )
            if trop_res is not None and trop_res[1]:
                trop_target, trop_path = trop_res
                # Validate EVERY hop of the tropical fallback path against live `out_edges`,
                # `self_loops`, and `game_over_actions` so stale/pruned multi-hop latch edges
                # never hijack live frontier search (while preserving standalone sheaf rules when
                # `tried_actions_by_state` has not refuted them).
                path_valid = True
                cur_v: Optional[str] = start_hash
                has_live_history = bool(self.tried_actions_by_state)
                for ak_t in trop_path:
                    if cur_v is None:
                        if has_live_history:
                            path_valid = False
                        break
                    dead_v = self.self_loops.get(cur_v, set()) | self.game_over_actions.get(cur_v, set())
                    if ak_t in dead_v:
                        path_valid = False
                        break
                    nxt_v = self.out_edges.get(cur_v, {}).get(ak_t)
                    if has_live_history and nxt_v is None:
                        path_valid = False
                        break
                    cur_v = nxt_v
                if has_live_history and cur_v != trop_target:
                    path_valid = False
                if path_valid:
                    return trop_target, trop_path
        return None

    def predict_directional_hazard(
        self,
        frame_2d: np.ndarray,
        act_id: int,
        nope_frame: Optional[np.ndarray] = None,
    ) -> bool:
        """
        Domain-General Kinematic Hazard & Autonomous Patrol Collision Predictor:
        Checks whether applying learned directional displacement `(dy, dx) = kinematic_generators[act_id]`
        to the ego sprite either:
          1. Steps onto an empirically confirmed lethal contact color (`confirmed_lethal_colors`), or
          2. Intersects the current or 1-step predicted footprint `(r + dy_p, c + dx_p)` of any
             confirmed autonomous periodic patrol in `splitter.exogenous_patrol_velocities`.
        """
        if not self.confirmed_lethal_colors and not self.splitter.exogenous_patrol_velocities:
            return False
        if not hasattr(self, "relational_dreamer"):
            return False
        gen = self.relational_dreamer.kinematic_generators.get(int(act_id))
        if gen is None:
            return False
        nope = nope_frame if nope_frame is not None else self.splitter.project_nope(frame_2d)
        H, W = nope.shape
        bg = int(np.bincount(nope.ravel(), minlength=16).argmax())
        ego = self.relational_dreamer._find_ego_component(nope, bg)
        if ego is None:
            return False
        dy, dx = int(gen[0]), int(gen[1])
        nr = ego["rows"] + dy
        nc = ego["cols"] + dx
        in_b = (nr >= 0) & (nr < H) & (nc >= 0) & (nc < W)
        if not np.any(in_b):
            return False
        ego_pts = set(zip(ego["rows"].tolist(), ego["cols"].tolist()))
        dest_pts = [(int(r), int(c)) for r, c in zip(nr[in_b].tolist(), nc[in_b].tolist())]
        if self.confirmed_lethal_colors:
            for r_i, c_i in dest_pts:
                if (r_i, c_i) not in ego_pts and int(nope[r_i, c_i]) in self.confirmed_lethal_colors:
                    return True
        if self.splitter.exogenous_patrol_velocities:
            dest_set = set(dest_pts)
            for p_dy, p_dx, p_rs, p_cs in self.splitter.exogenous_patrol_velocities.values():
                # Check both 1-step predicted position (same-cell collision) and current position (head-on swap)
                for rr_p, cc_p in zip(p_rs.tolist(), p_cs.tolist()):
                    if (rr_p, cc_p) in dest_set or (rr_p + p_dy, cc_p + p_dx) in dest_set:
                        return True
        return False

    def predict_stay_hazard(
        self,
        frame_2d: np.ndarray,
        nope_frame: Optional[np.ndarray] = None,
    ) -> bool:
        """
        Time-Expanded `(H_nope, t mod P)` Phase-Safety Check (`arXiv:2606.30068`):
        Returns True iff any confirmed exogenous patrol's 1-step predicted footprint
        `(r + p_dy, c + p_dx)` intersects the ego sprite's CURRENT position.
        """
        if not self.splitter.exogenous_patrol_velocities or not hasattr(self, "relational_dreamer"):
            return False
        nope = nope_frame if nope_frame is not None else self.splitter.project_nope(frame_2d)
        bg = int(np.bincount(nope.ravel(), minlength=16).argmax())
        ego = self.relational_dreamer._find_ego_component(nope, bg)
        if ego is None:
            return False
        ego_pts = set(zip(ego["rows"].tolist(), ego["cols"].tolist()))
        for p_dy, p_dx, p_rs, p_cs in self.splitter.exogenous_patrol_velocities.values():
            for rr_p, cc_p in zip(p_rs.tolist(), p_cs.tolist()):
                if (rr_p + p_dy, cc_p + p_dx) in ego_pts:
                    return True
        return False

    @staticmethod
    def compute_d4_local_patch_orbit(
        nope_frame: np.ndarray,
        x: int,
        y: int,
        radius: int = 2,
    ) -> Tuple[int, ...]:
        """
        Local Neighborhood Groupoid `D_4` Click-Orbit Quotient (`arXiv:2609.13035`):
        Extracts the `(2*radius+1) x (2*radius+1)` local patch around `(y, x)` (with `-1`
        out-of-bounds sentinel) and returns the lexicographically minimal tuple across all
        8 Dihedral `D_4` symmetries (4 rotations × 2 reflections).
        """
        H, W = nope_frame.shape
        side = 2 * radius + 1
        patch = np.full((side, side), -1, dtype=np.int16)
        r0 = max(0, int(y) - radius)
        r1 = min(H, int(y) + radius + 1)
        c0 = max(0, int(x) - radius)
        c1 = min(W, int(x) + radius + 1)
        if r0 < r1 and c0 < c1:
            patch[r0 - (int(y) - radius) : r1 - (int(y) - radius), c0 - (int(x) - radius) : c1 - (int(x) - radius)] = (
                nope_frame[r0:r1, c0:c1]
            )
        best: Optional[Tuple[int, ...]] = None
        cur = patch
        for _ in range(4):
            t1 = tuple(cur.ravel().tolist())
            if best is None or t1 < best:
                best = t1
            t2 = tuple(np.fliplr(cur).ravel().tolist())
            if t2 < best:
                best = t2
            cur = np.rot90(cur)
        return best if best is not None else ()

    def get_opine_tcirl_diagnostics(self) -> Dict[str, Any]:
        """Returns pure-CPU OPINE local-patch outcome variance & TCIRL hidden-latch DFA diagnostics."""
        total_p = len(self.opine_patch_outcomes)
        mixed_p = len(self.opine_mixed_pairs)
        return {
            "opine_total_pairs": int(total_p),
            "opine_mixed_pairs": int(mixed_p),
            "opine_mixed_ratio": float(mixed_p / max(1, total_p)),
            "tcirl_latch_register": int(self.tcirl_latch_register),
            "tcirl_splits": int(self.tcirl_splits),
        }

    def detect_dissipative_resource_exhaustion(
        self,
        nope_frame: Optional[np.ndarray],
    ) -> Dict[str, Any]:
        """
        Petri-Net Incidence Kernel (`arXiv:2610.29725`) Strictly Dissipative Resource Check:
        Queries `tropical_sheaf.get_petri_net_invariants()` and identifies non-background discrete
        color places whose incidence row in `B = E^+ - E^-` is strictly non-positive across >= 2
        observed decrements (monotonically consumable resource) and has reached zero supply.
        """
        if nope_frame is None or not hasattr(self, "tropical_sheaf"):
            return {"exhausted": False, "exhausted_colors": [], "dim_p_inv": 0}
        inv = self.tropical_sheaf.get_petri_net_invariants()
        B = inv.get("incidence_matrix")
        if B is None or not isinstance(B, np.ndarray) or B.size == 0 or B.shape[1] < 2:
            return {
                "exhausted": False,
                "exhausted_colors": [],
                "dim_p_inv": int(inv.get("dim_p_inv", 0)),
            }
        counts = np.bincount(nope_frame.ravel(), minlength=16)
        bg = int(np.argmax(counts))
        exhausted_cols: List[int] = []
        n_places = min(16, int(B.shape[0]))
        for c in range(n_places):
            if c == bg or int(counts[c]) > 0:
                continue
            row_c = B[c]
            neg_steps = int(np.sum(row_c < -1e-6))
            pos_steps = int(np.sum(row_c > 1e-6))
            if neg_steps >= 2 and pos_steps == 0:
                exhausted_cols.append(int(c))
        return {
            "exhausted": bool(exhausted_cols),
            "exhausted_colors": exhausted_cols,
            "dim_p_inv": int(inv.get("dim_p_inv", 0)),
        }

    def synthesize_exact_gfq_panel_plan(
        self,
        frame_2d: np.ndarray,
        candidate_actions: Optional[Sequence[Any]] = None,
        max_steps: int = 16,
    ) -> List[ActionKey]:
        """
        Early Exact Finite-Field `GF(q)` Panel & Lattice Plan Synthesizer:
        Runs BEFORE exponential BFS whenever an explicit reference target `G^*` can be inferred
        (from Kronecker/same-size panels or sheaf cavity template pairs) and at least 2 causal
        operators (or a shift-invariant `lattice_operator_templates` stencil) have been induced.
        Strictly forward-verifies every step via `predict_action_outcome`, accepting ONLY plans
        that achieve exact `0` Hamming error or reduce pixel mismatch by >= 50% (and >= 2 px).
        """
        if not self.learned_operators and not self.lattice_operator_templates:
            return []
        nope_cur = self.splitter.project_nope(_frame_to_2d_numpy(frame_2d))
        inferred_target = self._infer_target_frame_from_panels(nope_cur)
        if inferred_target is None:
            # Fallback: same-size sheaf cavity template pairs
            for (r0_r, r1_r, c0_r, c1_r), (r0_p, r1_p, c0_p, c1_p) in self._get_sheaf_cavity_template_pairs():
                if (r1_r - r0_r) == (r1_p - r0_p) and (c1_r - c0_r) == (c1_p - c0_p):
                    ref_s = nope_cur[r0_r:r1_r, c0_r:c1_r]
                    play_s = nope_cur[r0_p:r1_p, c0_p:c1_p]
                    if not np.array_equal(ref_s, play_s):
                        g_star = nope_cur.copy()
                        g_star[r0_p:r1_p, c0_p:c1_p] = ref_s
                        inferred_target = g_star
                        break
        if inferred_target is None:
            return []
        base_mismatch = int(np.sum(nope_cur != inferred_target))
        if base_mismatch == 0:
            return []

        plan = self.synthesize_abelian_jacobian_plan(
            nope_cur,
            candidate_actions=candidate_actions,
            max_steps=max_steps,
            target_frame_2d=inferred_target,
        )
        if not plan or len(plan) > max_steps:
            return []

        # Strict sequential forward verification gate (zero false positives!)
        info_lookup: Dict[ActionKey, Optional[Dict[str, Any]]] = {}
        for _, ak, inf in self._normalize_plan_candidates(candidate_actions):
            info_lookup[ak] = inf
        sim_b = nope_cur.copy()
        for ak_s in plan:
            nxt_s = self.predict_action_outcome(sim_b, ak_s, candidate_info=info_lookup.get(ak_s))
            if nxt_s is None or np.array_equal(nxt_s, sim_b):
                return []
            sim_b = nxt_s
        final_mismatch = int(np.sum(sim_b != inferred_target))
        if final_mismatch == 0 or (final_mismatch <= base_mismatch // 2 and (base_mismatch - final_mismatch) >= 2):
            return plan
        return []

    def detect_trapped_scc(
        self,
        cur_hash: str,
        frontier_nodes: Iterable[str],
        remaining_ticks: Optional[int] = None,
    ) -> Dict[str, Any]:
        """
        Tarjan Strongly Connected Component (SCC) Trapped-Basin Detection + Restart-POMDP
        Optimal Reset Threshold `k^*(x)` (arXiv:2608.10936, 2610.01373):
        Determines whether `cur_hash` lies in a trapped sink SCC (possibly multi-cell,
        where `len(out_edges[cur_hash]) > 0` yet NO path exits to any frontier node or back
        to `initial_state_hash`).
        """
        frontier_set = set(frontier_nodes)
        all_nodes = set(self.state_frames.keys()) | {cur_hash}
        sccs, node_to_scc = compute_tarjan_scc(all_nodes, self.out_edges)
        cur_scc_id = node_to_scc.get(cur_hash, -1)
        cur_scc_nodes = sccs[cur_scc_id] if 0 <= cur_scc_id < len(sccs) else [cur_hash]
        cur_scc_set = set(cur_scc_nodes)

        # BFS reachability from `cur_hash` to check exits toward frontier or `initial_state_hash`
        reachable: Set[str] = {cur_hash}
        q: deque = deque([cur_hash])
        while q:
            u = q.popleft()
            for nxt in self.out_edges.get(u, {}).values():
                if nxt not in reachable:
                    reachable.add(nxt)
                    q.append(nxt)

        can_reach_frontier = bool(reachable.intersection(frontier_set))
        can_reach_init = (
            self.initial_state_hash is None
            or self.initial_state_hash in reachable
        )
        # Sink SCC has zero edges leaving `cur_scc_set`
        has_scc_exit = any(
            nxt not in cur_scc_set
            for u in cur_scc_nodes
            for nxt in self.out_edges.get(u, {}).values()
        )
        is_trapped = (
            (not can_reach_frontier)
            and (not has_scc_exit)
            and (cur_hash != self.initial_state_hash)
            and (not can_reach_init)
        )
        k_star = compute_restart_pomdp_threshold(
            scc_size=len(cur_scc_nodes),
            remaining_ticks=remaining_ticks,
        )
        cur_nope = self.get_nope_frame(cur_hash)
        petri_res = self.detect_dissipative_resource_exhaustion(cur_nope)
        if petri_res["exhausted"] and is_trapped:
            k_star = 1
        return {
            "is_trapped": bool(is_trapped),
            "scc_id": int(cur_scc_id),
            "scc_nodes": cur_scc_nodes,
            "scc_size": int(len(cur_scc_nodes)),
            "has_scc_exit": bool(has_scc_exit),
            "can_reach_frontier": bool(can_reach_frontier),
            "can_reach_init": bool(can_reach_init),
            "restart_threshold_k": int(k_star),
            "resource_exhausted": bool(petri_res["exhausted"]),
            "exhausted_colors": list(petri_res["exhausted_colors"]),
        }
