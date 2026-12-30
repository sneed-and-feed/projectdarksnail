"""
darksnail.arc3_perception: Clock-Content Splitting, Beltrami Medoids, Topology, and Goal Invariants.
"""

from __future__ import annotations

from collections import Counter, deque
import hashlib
import math
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

import numpy as np
import torch

from . import arc3_primitives as _arc3_primitives
from .arc3_primitives import (
    ActionKey,
    _NDI_STRUCT_4,
    _blake2b_grid,
    _connected_components_2d,
    _frame_to_2d_numpy,
    _mask_clock_to_bg,
    _r4_flag,
    compute_basic_2sym_tropical_polynomials,
    compute_first_betti_cavities,
)
from .readout import RoPE2DMedoidPooler


class TemporalClockContentSplitter:
    """
    Dynamical-Systems Isomorphism of `ProportionalRoPESubspaceSplitter` (`k_rope` vs `k_nope`)
    via the Discrete Continuity Equation:
        d_t rho_c(x, y) + div(J_c(x, y)) = sigma_c(x, y)

    In `darksnail.gemma4.ProportionalRoPESubspaceSplitter`, attention keys are decomposed into
    an exogenous rotary phase subspace `k_rope` (which advances deterministically at every step `t`
    regardless of token content) and a position-invariant semantic content subspace `k_nope`.

    In an interactive 2D dynamical system `F_t in Z_16^(H x W)`:
      - Conservative object translations satisfy `sigma_c == 0`, preserving global color mass:
            Delta M_c = sum_{x,y} 1[F_t(x,y) == c] - sum_{x,y} 1[F_{t-1}(x,y) == c] == 0.
      - Exogenous clocks/timers (`H_clock`, `k_rope` analogue) are dissipative sinks (`sigma_c != 0`)
        satisfying strict global color-mass non-conservation (`Delta M_{c_old} <= -|D|, Delta M_{c_new} >= |D|`)
        under three position-invariant dynamical laws:
          1. Multi-Cluster Decoupling: In a single transition `F_{t-1} -> F_t`, a small (`<= 6` px)
             dissipative sink cluster `D_small` co-occurs with a spatially disjoint content
             transition `D_main` of size `|D_main| >= 3 * |D_small|`.
          2. Cross-Action Invariance (`I(Delta; a) == 0`): Distinct actions `a_1 != a_2` (or clicks
             at distant loci `||p_click - D_small||_inf > 6`) produce the same-sized dissipative
             depletion inside the same initial connected component `C_k^(0)`.
          3. Constant-Velocity 1-Way Phase Front Propagation: Across consecutive transitions, two
             small (`<= 6` px) dissipative depletion clusters inside the same component `C_k^(0)`
             advance by L1 adjacency `dist_1(D_{t-1}, D_t) == 1`.
          4. Periodic Phase-Reset / Respawn Conservation: When an exogenous clock bar `H_clock`
             refills back to `F_0` while the board reverts to `F_0` except for a small (`<= 16` px)
             dissipative life-counter decrement `D_life`, `D_life` is added to `H_clock` as a
             slow-timescale clock harmonic and the transition is flagged as `is_phase_reset = True`.
    """

    def __init__(self, max_clock_tick_area: int = 6):
        self.max_clock_tick_area = int(max_clock_tick_area)
        self.reset()

    def reset(self) -> None:
        self.initial_frame: Optional[np.ndarray] = None
        self.comp_id_map: Optional[np.ndarray] = None
        self.comp_by_id: Dict[int, Dict[str, Any]] = {}
        self.clock_mask: Optional[np.ndarray] = None
        self.hud_latch_mask: Optional[np.ndarray] = None
        self.reversible_mask: Optional[np.ndarray] = None
        self.last_changed_from_color: Optional[np.ndarray] = None
        self.prev_nonreset_color: Optional[np.ndarray] = None
        self.clock_comp_ids: Set[int] = set()
        self.depletion_history: Dict[int, List[Tuple[ActionKey, np.ndarray, np.ndarray, int, int]]] = {}
        self.max_nope_dist_from_init: int = 0
        self.transitions_observed: int = 0
        # Tri-Channel AD-JEPA Action-Advantage & k-Cycle Bisimulation state (arXiv:2608.06706, 2606.30068)
        self.frame_ring: deque = deque(maxlen=8)
        self.action_ring: deque = deque(maxlen=8)
        self.periodic_nuisance_mask: Optional[np.ndarray] = None
        self.exogenous_hazard_mask: Optional[np.ndarray] = None
        self.exogenous_patrol_mask: Optional[np.ndarray] = None
        self.pixel_action_change_counts: Optional[np.ndarray] = None  # (8, H, W)
        self.pixel_action_signed_sum: Optional[np.ndarray] = None  # (8, H, W)
        self.action_family_counts: np.ndarray = np.zeros(8, dtype=np.int32)
        self.patrol_motion_history: Dict[Tuple[int, int, int, int], List[Tuple[int, int, int, int]]] = {}
        self.exogenous_patrol_velocities: Dict[Tuple[int, int, int, int], Tuple[int, int, np.ndarray, np.ndarray]] = {}

    def initialize_level(self, frame_2d: np.ndarray, preserve_clock_mask: bool = False) -> None:
        prev_mask: Optional[np.ndarray] = None
        prev_rev: Optional[np.ndarray] = None
        prev_latch: Optional[np.ndarray] = None
        if preserve_clock_mask and self.clock_mask is not None:
            prev_mask = self.clock_mask.copy()
            if self.reversible_mask is not None:
                prev_rev = self.reversible_mask.copy()
            if self.hud_latch_mask is not None:
                prev_latch = self.hud_latch_mask.copy()
        self.reset()
        f0 = np.asarray(frame_2d, dtype=np.int32).copy()
        H, W = f0.shape
        self.initial_frame = f0
        self.prev_nonreset_color = f0.copy()
        self.last_changed_from_color = np.full((H, W), -1, dtype=np.int32)
        self.periodic_nuisance_mask = np.zeros((H, W), dtype=bool)
        self.exogenous_hazard_mask = np.zeros((H, W), dtype=bool)
        self.exogenous_patrol_mask = np.zeros((H, W), dtype=bool)
        self.pixel_action_change_counts = np.zeros((8, H, W), dtype=np.int32)
        self.pixel_action_signed_sum = np.zeros((8, H, W), dtype=np.float32)
        self.frame_ring.append(f0.copy())
        if prev_rev is not None and prev_rev.shape == (H, W):
            self.reversible_mask = prev_rev
        else:
            self.reversible_mask = np.zeros((H, W), dtype=bool)
        if prev_latch is not None and prev_latch.shape == (H, W):
            self.hud_latch_mask = prev_latch
        else:
            self.hud_latch_mask = np.zeros((H, W), dtype=bool)
        if prev_mask is not None and prev_mask.shape == (H, W):
            self.clock_mask = prev_mask & (~self.reversible_mask) & (~self.hud_latch_mask)
        else:
            self.clock_mask = np.zeros((H, W), dtype=bool)
        self.comp_id_map = np.full((H, W), -1, dtype=np.int32)
        comps = _connected_components_2d(f0, connectivity=4, same_color=True)
        for cid, comp in enumerate(comps):
            self.comp_by_id[cid] = comp
            self.comp_id_map[comp["rows"], comp["cols"]] = cid

    def compute_action_advantage_map(self) -> np.ndarray:
        """
        AD-JEPA Action-Advantage Controllability Filter (Li et al., arXiv:2608.06706):
        Computes per-pixel action-conditioned transition variance `Var_a[P(Delta(y, x) != 0 | a)]`
        across all observed action families `a` with `count(a) >= 1`.
        Pixels driven by specific actions have positive variance (`> 0`), whereas action-independent
        blinkers and autonomous patrols that fire uniformly across distinct actions have `Var_a ~ 0`.
        """
        if self.pixel_action_change_counts is None:
            return np.zeros((64, 64), dtype=np.float32)
        active_acts = np.where(self.action_family_counts > 0)[0]
        if active_acts.size < 2:
            H, W = self.pixel_action_change_counts.shape[1:]
            return np.ones((H, W), dtype=np.float32)
        denom = np.maximum(1.0, self.action_family_counts[active_acts].astype(np.float32))[:, None, None]
        rates = self.pixel_action_change_counts[active_acts].astype(np.float32) / denom
        return np.var(rates, axis=0).astype(np.float32)

    @property
    def exogenous_phase_mask(self) -> Optional[np.ndarray]:
        """Control-relevant exogenous phase channel (clock + patrol + hazard)."""
        if self.clock_mask is None:
            return None
        out = self.clock_mask.copy()
        if self.exogenous_hazard_mask is not None and self.exogenous_hazard_mask.shape == out.shape:
            out |= self.exogenous_hazard_mask
        if self.exogenous_patrol_mask is not None and self.exogenous_patrol_mask.shape == out.shape:
            out |= self.exogenous_patrol_mask
        return out

    def get_clock_mask(self) -> Optional[np.ndarray]:
        """Returns the current boolean mask of exogenous clock pixels `H_clock`."""
        return self.clock_mask

    @property
    def num_clock_pixels(self) -> int:
        """Returns the number of pixels currently masked in `H_clock`."""
        return int(self.clock_mask.sum()) if self.clock_mask is not None else 0

    def _mark_component_as_clock(self, cid: int, rows: np.ndarray, cols: np.ndarray) -> bool:
        """
        Marks observed dissipative clock pixels `(rows, cols)` (excluding any pixel proven
        action-reversible in `self.reversible_mask`) and, if the parent initial component `cid`
        is an elongated or border-adjacent 1D/thin phase bar (`min(h, w) <= 2`, `area <= 128`,
        and zero reversible pixels), masks the entire component `cid` in `H_clock`.
        """
        if self.clock_mask is None:
            return False
        H, W = self.clock_mask.shape
        prev_sum = int(self.clock_mask.sum())
        if self.reversible_mask is not None:
            valid = ~self.reversible_mask[rows, cols]
            rows = rows[valid]
            cols = cols[valid]
        if rows.size == 0:
            return False
        self.clock_mask[rows, cols] = True
        if cid >= 0 and cid in self.comp_by_id:
            comp = self.comp_by_id[cid]
            c_rows, c_cols = comp["rows"], comp["cols"]
            has_reversible = (
                bool(np.any(self.reversible_mask[c_rows, c_cols]))
                if self.reversible_mask is not None
                else False
            )
            near_border_or_long_bar = (
                int(comp["r0"]) <= 4
                or int(comp["r1"]) >= H - 4
                or int(comp["c0"]) <= 4
                or int(comp["c1"]) >= W - 4
                or max(int(comp["h"]), int(comp["w"])) >= 8
            )
            if (
                not has_reversible
                and near_border_or_long_bar
                and comp["area"] <= 128
                and min(comp["h"], comp["w"]) <= 2
                and comp["fill_ratio"] >= 0.75
            ):
                self.clock_mask[c_rows, c_cols] = True
                self.clock_comp_ids.add(cid)
        return int(self.clock_mask.sum()) != prev_sum

    def observe_transition(
        self,
        prev_frame: np.ndarray,
        next_frame: np.ndarray,
        action_key: ActionKey,
    ) -> Tuple[bool, int, bool]:
        """
        Observes a transition `prev_frame -> next_frame` under `action_key`, updates `H_clock`
        via the Continuity Equation + 4 dynamical clock laws + Thermodynamic Irreversibility Law,
        and returns:
            `(clock_mask_changed, nope_delta_l1, is_phase_reset)`
        """
        if (
            self.initial_frame is None
            or self.clock_mask is None
            or self.hud_latch_mask is None
            or self.comp_id_map is None
            or self.reversible_mask is None
            or self.last_changed_from_color is None
        ):
            self.initialize_level(prev_frame)
        assert (
            self.initial_frame is not None
            and self.clock_mask is not None
            and self.hud_latch_mask is not None
            and self.comp_id_map is not None
            and self.reversible_mask is not None
            and self.last_changed_from_color is not None
        )

        self.transitions_observed += 1
        diff_mask = prev_frame != next_frame
        act_fam_idx = (int(action_key[0]) if isinstance(action_key, tuple) else int(action_key)) % 8
        self.action_family_counts[act_fam_idx] += 1
        if (
            self.pixel_action_change_counts is not None
            and self.pixel_action_change_counts.shape[1:] == next_frame.shape
        ):
            self.pixel_action_change_counts[act_fam_idx] += diff_mask.astype(np.int32)
            if self.pixel_action_signed_sum is not None:
                self.pixel_action_signed_sum[act_fam_idx] += np.sign(
                    next_frame.astype(np.float32) - prev_frame.astype(np.float32)
                )
        if len(self.frame_ring) == 0:
            self.frame_ring.append(prev_frame.copy())
        self.frame_ring.append(next_frame.copy())
        self.action_ring.append(action_key)

        if not np.any(diff_mask):
            return False, 0, False

        mask_expanded = False
        is_phase_reset = False

        # Law 4: Check for Periodic Phase-Reset / Respawn to `initial_frame`
        prev_dist_init = int(np.sum((prev_frame != self.initial_frame) & (~self.clock_mask)))
        if prev_dist_init > self.max_nope_dist_from_init:
            self.max_nope_dist_from_init = prev_dist_init

        cur_diff_init = (next_frame != self.initial_frame) & (~self.clock_mask)
        cur_dist_init = int(cur_diff_init.sum())
        clock_px_count = int(self.clock_mask.sum())
        clock_refilled = False
        if clock_px_count >= 4:
            prev_clock_match = int(np.sum((prev_frame == self.initial_frame) & self.clock_mask))
            next_clock_match = int(np.sum((next_frame == self.initial_frame) & self.clock_mask))
            if next_clock_match - prev_clock_match >= max(3, clock_px_count // 3):
                clock_refilled = True

        raw_step_diff = int(diff_mask.sum())
        if (clock_refilled and cur_dist_init <= 16) or (
            clock_px_count == 0
            and self.transitions_observed >= 6
            and self.max_nope_dist_from_init >= 32
            and prev_dist_init >= 32
            and raw_step_diff >= 40
            and 0 < cur_dist_init <= 8
        ):
            is_phase_reset = True
            self.last_changed_from_color.fill(-1)
            self.prev_nonreset_color = next_frame.copy()
            if cur_dist_init > 0:
                res_rs, res_cs = np.nonzero(cur_diff_init)
                cids = self.comp_id_map[res_rs, res_cs]
                for u_cid in np.unique(cids):
                    if self._mark_component_as_clock(int(u_cid), res_rs, res_cs):
                        mask_expanded = True
            nope_diff = (prev_frame != next_frame) & (~self.clock_mask)
            return mask_expanded, int(nope_diff.sum()), True

        # Tri-Channel Action-Advantage & Exact k-Cycle Periodicity Quarantine (k in {2, 3, 4}):
        # Requires >= 5 observed transitions, >= 3 active discrete action families, continuous
        # per-step cycling, non-revisit outside `cyc_k`, high min per-action activity rate,
        # and near-zero action-conditioned variance (eliminating false positives on controllable tiles).
        H, W = next_frame.shape
        exo_periodic_px = np.zeros((H, W), dtype=bool)
        num_active_fams = int(np.sum(self.action_family_counts > 0))
        if (
            self.transitions_observed >= 5
            and num_active_fams >= 3
            and len(self.frame_ring) >= 4
            and len(self.action_ring) >= 4
        ):
            frames_hist = list(self.frame_ring)
            acts_hist = list(self.action_ring)
            # Count distinct action families (not merely distinct click coords) in recent window
            recent_fams = {
                (int(a[0]) if isinstance(a, tuple) else int(a)) for a in acts_hist[-4:]
            }
            if len(recent_fams) >= 3:
                f_now = frames_hist[-1]
                f_prev1 = frames_hist[-2]
                for k_per in (2, 3, 4):
                    if len(frames_hist) >= k_per + 2:
                        f_back_k = frames_hist[-1 - k_per]
                        f_prev_back_k = frames_hist[-2 - k_per]
                        cyc_k = (
                            (f_now == f_back_k)
                            & (f_prev1 == f_prev_back_k)
                            & (f_now != f_prev1)
                            & (f_prev1 != frames_hist[-3])
                        )
                        if np.any(cyc_k):
                            other_diff = np.any((f_now != f_back_k) & (~cyc_k) & (~self.clock_mask))
                            if not other_diff:
                                continue
                            if isinstance(action_key, tuple) and len(action_key) == 3 and action_key[0] == 6:
                                cx_a, cy_a = int(action_key[1]), int(action_key[2])
                                r0_c, r1_c = max(0, cy_a - 3), min(H, cy_a + 4)
                                c0_c, c1_c = max(0, cx_a - 3), min(W, cx_a + 4)
                                cyc_k[r0_c:r1_c, c0_c:c1_c] = False
                            exo_periodic_px |= cyc_k
                if np.any(exo_periodic_px):
                    adv_map = self.compute_action_advantage_map()
                    active_acts = np.where(self.action_family_counts > 0)[0]
                    denom_a = np.maximum(1.0, self.action_family_counts[active_acts].astype(np.float32))[:, None, None]
                    rates_a = self.pixel_action_change_counts[active_acts].astype(np.float32) / denom_a
                    min_rate_a = np.min(rates_a, axis=0)
                    exo_confirmed = exo_periodic_px & (adv_map <= 0.05) & (min_rate_a >= 0.70)
                    if np.any(exo_confirmed):
                        if self.periodic_nuisance_mask is not None:
                            self.periodic_nuisance_mask |= exo_confirmed
                        self.reversible_mask[exo_confirmed] = False
                        if not bool(np.all(self.clock_mask[exo_confirmed])):
                            self.clock_mask[exo_confirmed] = True
                            mask_expanded = True

        # Mass-Conserving Autonomous Periodic Patrol Detection (`Delta M_c == 0`):
        # Operates strictly on the changed diff bounding box (O(|diff|) instead of full-frame CC),
        # pre-filters for at least one mass-conserved non-background color in the diff, and
        # requires 3 STRICTLY CONSECUTIVE steps (`step == prev_step + 1`) with identical velocity
        # `(dy, dx)` across >= 3 distinct discrete action families (`act_fam_idx`).
        # Patrol sprites are quarantined strictly into `exogenous_patrol_mask` / `exogenous_hazard_mask`
        # (and NEVER OR'd into `clock_mask`, preserving `H_nope` visibility & `clock_depletion`).
        diff_cnt_p = int(diff_mask.sum())
        if (
            self.transitions_observed >= 3
            and num_active_fams >= 3
            and 4 <= diff_cnt_p <= 160
        ):
            prev_counts_p = np.bincount(prev_frame.reshape(-1), minlength=16)
            next_counts_p = np.bincount(next_frame.reshape(-1), minlength=16)
            bg_mode_p = int(np.argmax(prev_counts_p))
            conserved_cols = {
                c
                for c in range(16)
                if c != bg_mode_p and int(prev_counts_p[c]) > 0 and int(prev_counts_p[c]) == int(next_counts_p[c])
            }
            if conserved_cols:
                drs_p, dcs_p = np.nonzero(diff_mask)
                changed_prev_cols = set(np.unique(prev_frame[drs_p, dcs_p]).tolist())
                if conserved_cols.intersection(changed_prev_cols):
                    pr0, pr1 = max(0, int(drs_p.min()) - 1), min(H, int(drs_p.max()) + 2)
                    pc0, pc1 = max(0, int(dcs_p.min()) - 1), min(W, int(dcs_p.max()) + 2)
                    p_sub = prev_frame[pr0:pr1, pc0:pc1]
                    n_sub = next_frame[pr0:pr1, pc0:pc1]
                    d_sub = diff_mask[pr0:pr1, pc0:pc1]
                    p_comps = _connected_components_2d(p_sub, connectivity=4, same_color=True, ignore_val=bg_mode_p)
                    n_comps = _connected_components_2d(n_sub, connectivity=4, same_color=True, ignore_val=bg_mode_p)
                    for pc in p_comps:
                        area_p = int(pc["area"])
                        col_p = int(pc["color"])
                        if col_p not in conserved_cols or not (1 <= area_p <= 36):
                            continue
                        if not np.any(d_sub[pc["rows"], pc["cols"]]):
                            continue
                        sig_p = (col_p, int(pc["h"]), int(pc["w"]), area_p)
                        matches_n = [
                            nc
                            for nc in n_comps
                            if int(nc["color"]) == col_p
                            and int(nc["h"]) == int(pc["h"])
                            and int(nc["w"]) == int(pc["w"])
                            and int(nc["area"]) == area_p
                            and np.any(d_sub[nc["rows"], nc["cols"]])
                        ]
                        if len(matches_n) == 1:
                            nc = matches_n[0]
                            dy_m = int(round(float(nc["centroid_y"]) - float(pc["centroid_y"])))
                            dx_m = int(round(float(nc["centroid_x"]) - float(pc["centroid_x"])))
                            if 1 <= abs(dy_m) + abs(dx_m) <= 8:
                                m_hist = self.patrol_motion_history.setdefault(sig_p, [])
                                m_hist.append((self.transitions_observed, act_fam_idx, dy_m, dx_m))
                                if len(m_hist) > 12:
                                    del m_hist[:-12]
                                if len(m_hist) >= 3:
                                    recent_m = m_hist[-3:]
                                    is_consec = (
                                        recent_m[1][0] == recent_m[0][0] + 1
                                        and recent_m[2][0] == recent_m[1][0] + 1
                                    )
                                    acts_m = {it[1] for it in recent_m}
                                    vecs_m = [(it[2], it[3]) for it in recent_m]
                                    if is_consec and len(acts_m) >= 3 and len(set(vecs_m)) == 1:
                                        nr_abs = nc["rows"] + pr0
                                        nc_abs = nc["cols"] + pc0
                                        patrol_px = np.zeros((H, W), dtype=bool)
                                        patrol_px[pc["rows"] + pr0, pc["cols"] + pc0] = True
                                        patrol_px[nr_abs, nc_abs] = True
                                        if self.exogenous_patrol_mask is not None:
                                            self.exogenous_patrol_mask |= patrol_px
                                        if self.exogenous_hazard_mask is not None:
                                            self.exogenous_hazard_mask[nr_abs, nc_abs] = True
                                        self.exogenous_patrol_velocities[sig_p] = (
                                            dy_m,
                                            dx_m,
                                            nr_abs.copy(),
                                            nc_abs.copy(),
                                        )
                                        self.reversible_mask[patrol_px] = False

        # Thermodynamic Irreversibility Law:
        # Exogenous clocks evolve monotonically until a global phase reset. Any pixel that
        # reverses its color transition (`c_old -> c_new -> c_old`) on a non-reset step AND
        # is NOT quarantined as an action-independent k-cycle oscillator has positive
        # action contingency and belongs to `H_nope` (or `H_clock^latch`).
        ch_rs, ch_cs = np.nonzero(diff_mask)
        interior_ch = (ch_rs >= 2) & (ch_rs < H - 2) & (ch_cs >= 2) & (ch_cs < W - 2)
        not_already_clock = ~self.clock_mask[ch_rs, ch_cs]
        not_periodic_nuisance = (
            (~self.periodic_nuisance_mask[ch_rs, ch_cs])
            if self.periodic_nuisance_mask is not None
            else np.ones(ch_rs.shape, dtype=bool)
        )
        not_exo_patrol = (
            (~self.exogenous_patrol_mask[ch_rs, ch_cs])
            if self.exogenous_patrol_mask is not None
            else np.ones(ch_rs.shape, dtype=bool)
        )
        reverted_any = (
            (self.last_changed_from_color[ch_rs, ch_cs] == next_frame[ch_rs, ch_cs])
            & not_periodic_nuisance
            & not_exo_patrol
        )
        reverted_mask = interior_ch & reverted_any
        border_reverted = (~interior_ch) & reverted_any & not_already_clock
        if np.any(border_reverted) and not clock_refilled:
            b_rs = ch_rs[border_reverted]
            b_cs = ch_cs[border_reverted]
            b_cids = self.comp_id_map[b_rs, b_cs]
            valid_latch = np.zeros(b_rs.shape, dtype=bool)
            for idx_b, cid_b in enumerate(b_cids.tolist()):
                if cid_b >= 0 and cid_b not in self.clock_comp_ids:
                    comp_b = self.comp_by_id.get(int(cid_b))
                    if comp_b is not None and int(comp_b["area"]) <= 16 and max(int(comp_b["h"]), int(comp_b["w"])) <= 6:
                        valid_latch[idx_b] = True
            if np.any(valid_latch):
                self.hud_latch_mask[b_rs[valid_latch], b_cs[valid_latch]] = True
                self.reversible_mask[b_rs[valid_latch], b_cs[valid_latch]] = True
        if np.any(reverted_mask):
            rev_rs = ch_rs[reverted_mask]
            rev_cs = ch_cs[reverted_mask]
            self.reversible_mask[rev_rs, rev_cs] = True
            if np.any(self.clock_mask[rev_rs, rev_cs]):
                self.clock_mask[rev_rs, rev_cs] = False
                mask_expanded = True
            rev_cids = np.unique(self.comp_id_map[rev_rs, rev_cs])
            for r_cid in rev_cids:
                cid_i = int(r_cid)
                if cid_i >= 0 and cid_i in self.clock_comp_ids:
                    comp_c = self.comp_by_id[cid_i]
                    if (
                        comp_c["r0"] >= 2
                        and comp_c["r1"] <= H - 2
                        and comp_c["c0"] >= 2
                        and comp_c["c1"] <= W - 2
                    ):
                        if np.any(self.clock_mask[comp_c["rows"], comp_c["cols"]]):
                            self.clock_mask[comp_c["rows"], comp_c["cols"]] = False
                            mask_expanded = True
                        self.clock_comp_ids.discard(cid_i)
                self.depletion_history.pop(cid_i, None)

        self.last_changed_from_color[ch_rs, ch_cs] = prev_frame[ch_rs, ch_cs]
        self.prev_nonreset_color = next_frame.copy()

        # Global color histogram counts for the Continuity Equation conservation check
        prev_counts = np.bincount(prev_frame.reshape(-1), minlength=16)
        next_counts = np.bincount(next_frame.reshape(-1), minlength=16)
        bg_mode = int(np.argmax(prev_counts))

        clusters = _connected_components_2d(
            diff_mask.astype(np.int32), connectivity=8, same_color=True, ignore_val=0
        )
        total_diff_area = int(diff_mask.sum())
        step_old_colors: Set[int] = set()
        step_new_colors: Set[int] = set()
        for cl_c in clusters:
            step_old_colors.update(int(x) for x in np.unique(prev_frame[cl_c["rows"], cl_c["cols"]]))
            step_new_colors.update(int(x) for x in np.unique(next_frame[cl_c["rows"], cl_c["cols"]]))

        for cl in clusters:
            rs, cs = cl["rows"], cl["cols"]
            area = cl["area"]
            if area > self.max_clock_tick_area or cl["h"] > 3 or cl["w"] > 3:
                continue
            if np.any(self.reversible_mask[rs, cs]) or np.any(self.hud_latch_mask[rs, cs]):
                continue

            old_vals = prev_frame[rs, cs]
            new_vals = next_frame[rs, cs]
            if len(np.unique(old_vals)) != 1 or len(np.unique(new_vals)) != 1:
                continue
            c_old = int(old_vals[0])
            c_new = int(new_vals[0])

            # If a non-background color leaves one cluster and enters another cluster in the
            # same transition (e.g. a crosshair stepping onto a colored segment),
            # it is a spatial translation, never an exogenous clock tick.
            if len(clusters) >= 2 and (
                (c_old != bg_mode and c_old in step_new_colors)
                or (c_new != bg_mode and c_new in step_old_colors)
            ):
                continue

            # Continuity Equation Check (`sigma_c != 0`):
            # Conservative sprite translations conserve global color mass (`Delta M_c == 0`).
            # A dissipative clock tick strictly decreases global mass of `c_old` and increases `c_new`.
            delta_m_old = int(next_counts[c_old]) - int(prev_counts[c_old])
            delta_m_new = int(next_counts[c_new]) - int(prev_counts[c_new])
            if not (delta_m_old <= -area and delta_m_new >= area):
                continue

            # Exclude direct ACTION6 clicks within L_inf distance <= 5 of the cursor
            if isinstance(action_key, tuple) and len(action_key) == 3 and action_key[0] == 6:
                click_x, click_y = action_key[1], action_key[2]
                dist_to_click = max(
                    abs(float(cl["medoid_y"]) - float(click_y)),
                    abs(float(cl["medoid_x"]) - float(click_x)),
                )
                if dist_to_click <= 5.0:
                    continue

            cids = self.comp_id_map[rs, cs]
            dom_cid = int(Counter(cids.tolist()).most_common(1)[0][0])
            comp_dom = self.comp_by_id.get(dom_cid)
            is_thin_or_border_comp = comp_dom is not None and (
                min(int(comp_dom["h"]), int(comp_dom["w"])) <= 2
                or int(comp_dom["r0"]) <= 4
                or int(comp_dom["r1"]) >= H - 4
                or int(comp_dom["c0"]) <= 4
                or int(comp_dom["c1"]) >= W - 4
            )
            if not is_thin_or_border_comp:
                continue

            # Law 1: Multi-Cluster Decoupling (co-ticking alongside a >= 3x larger spatially disjoint content move)
            other_area = total_diff_area - area
            if len(clusters) >= 2 and other_area >= max(4, 3 * area):
                other_mask = diff_mask.copy()
                other_mask[rs, cs] = False
                ors, ocs = np.where(other_mask)
                min_dist_inf = (
                    int(
                        np.min(
                            np.maximum(
                                np.abs(rs[:, None] - ors[None, :]),
                                np.abs(cs[:, None] - ocs[None, :]),
                            )
                        )
                    )
                    if ors.size > 0
                    else 0
                )
                if min_dist_inf > 5:
                    if self._mark_component_as_clock(dom_cid, rs, cs):
                        mask_expanded = True
                    continue

            # Law 2 (Cross-Action Invariance) & Law 3 (Constant-Velocity Phase Front Propagation)
            hist = self.depletion_history.setdefault(dom_cid, [])
            is_clock_by_hist = False
            for prev_act, prs, pcs, p_old, p_new in hist:
                if p_old == c_old and p_new == c_new and prs.size == area:
                    dist_l1 = int(
                        np.min(np.abs(rs[:, None] - prs[None, :]) + np.abs(cs[:, None] - pcs[None, :]))
                    )
                    if prev_act != action_key and dist_l1 <= 4:
                        is_clock_by_hist = True
                        break
                    if 1 <= dist_l1 <= 2:
                        is_clock_by_hist = True
                        break

            hist.append((action_key, rs, cs, c_old, c_new))
            if is_clock_by_hist:
                for _, hrs, hcs, _, _ in hist:
                    if self._mark_component_as_clock(dom_cid, hrs, hcs):
                        mask_expanded = True

        nope_diff = diff_mask & (~self.clock_mask)
        return mask_expanded, int(nope_diff.sum()), is_phase_reset

    def project_nope(self, frame_2d: np.ndarray) -> np.ndarray:
        """Projects `frame_2d` onto the action-contingent controllable subspace `H_nope`."""
        return _mask_clock_to_bg(frame_2d, self.clock_mask)

    def hash_nope(self, frame_2d: np.ndarray) -> str:
        """Computes the deterministic Blake2b state digest in `H_nope`."""
        return _blake2b_grid(self.project_nope(frame_2d))

    def extract_fsa_latch_signature(self, frame_2d: np.ndarray) -> str:
        """
        Extracts the deterministic discrete FSA latch signature `s_fsa` from `H_clock^latch`
        (`hud_latch_mask`).
        """
        arr = _frame_to_2d_numpy(frame_2d)
        if self.hud_latch_mask is not None and self.hud_latch_mask.shape == arr.shape and np.any(self.hud_latch_mask):
            vals = arr[self.hud_latch_mask].astype(np.int8)
            return hashlib.blake2b(vals.tobytes(), digest_size=8).hexdigest()
        return "latch_default"


_DEFAULT_ROPE2D_MEDOID_POOLER = RoPE2DMedoidPooler(
    patch_size=4, viscous_nu=0.05, viscous_p=2, shell_level=1
)
_MEDOID_EXTRACTION_CACHE: Dict[Tuple[str, str, str], List[Dict[str, Any]]] = {}
_RADIAL_PRIOR_CACHE: Dict[Tuple[int, int], np.ndarray] = {}


def extract_arc3_beltrami_medoids(
    frame_2d: np.ndarray,
    prev_frame_2d: Optional[np.ndarray] = None,
    max_candidates: int = 36,
    clock_mask: Optional[np.ndarray] = None,
) -> List[Dict[str, Any]]:
    """
    Discretizes a `64x64` 16-color (`0..15`) ARC-AGI-3 observation frame into at most
    `max_candidates` ranked 2D coordinate candidates `(x, y)` for `ACTION6(x, y)`.

    Combines four zero-leakage geometric & spectral channels with 2D Non-Maximum Suppression
    (NMS) and Dyadic Bruhat-Tits Quadtree + Morphological Diversity Stratification:
      1. Connected-Component Foreground Medoids (`kind="cc_object"` / `"cc_lattice"`):
         4-connected same-color components, selecting the exact 2D interior medoid pixel
         `(x*, y*) in C` minimizing Euclidean distance to the component centroid `(cx, cy)`.
      2. Enclosed Topological Cavities (`kind="enclosed_hole"`):
         4-connected background components not reaching the canvas exterior (or enclosed inside
         foreground rings/frames), selecting the interior medoid pixel of each hole.
      3. Structured Grid / Sub-Panel Symmetry & Discrepancy Defects (`kind="symmetry_defect"`):
         Detects matching-size sub-panels or mirror-symmetric objects where a single cell or
         locus breaks symmetry / panel equality, proposing the exact defect coordinate.
      4. 2D Axial RoPE Salience Patch Medoids (`kind="rope2d_patch"`):
         Applies `RoPE2DMedoidPooler(patch_size=4)` over a 20-channel 16-color + Beltrami gradient
         + temporal innovation feature field.

    Strictly projects out exogenous clock components `H_clock` across all 4 channels: any
    component/cavity/defect/patch whose medoid `(mx, my)` lies in `clock_mask` OR has `>= 50%`
    of its pixels inside `clock_mask` is excluded before NMS and quadtree selection.
    """
    arr = _frame_to_2d_numpy(frame_2d)
    H, W = arr.shape
    clk_sum = int(clock_mask.sum()) if (clock_mask is not None and clock_mask.shape == (H, W)) else 0
    has_any_clock = clock_mask is not None and clock_mask.shape == (H, W) and clk_sum > 0
    has_deep_clock = has_any_clock and (prev_frame_2d is None or (128 < clk_sum <= 450))
    medoid_cache_key = (
        _blake2b_grid(arr),
        "" if prev_frame_2d is None else _blake2b_grid(_frame_to_2d_numpy(prev_frame_2d)),
        "" if (not has_any_clock or clock_mask is None) else _blake2b_grid(clock_mask),
    )
    cached_medoids = _MEDOID_EXTRACTION_CACHE.get(medoid_cache_key)
    if cached_medoids is not None:
        return [dict(d) for d in cached_medoids[:max_candidates]]

    def _is_clock_masked(
        mx: int,
        my: int,
        rows: Optional[np.ndarray] = None,
        cols: Optional[np.ndarray] = None,
        r0: int = 0,
        r1: int = 0,
        c0: int = 0,
        c1: int = 0,
        deep_only: bool = False,
    ) -> bool:
        if not has_any_clock or clock_mask is None:
            return False
        if deep_only and not has_deep_clock:
            return False
        if 0 <= my < H and 0 <= mx < W and bool(clock_mask[my, mx]):
            return True
        if not has_deep_clock:
            return False
        if rows is not None and cols is not None and rows.size > 0:
            if float(np.mean(clock_mask[rows, cols])) >= 0.50:
                return True
        elif r1 > r0 and c1 > c0:
            if float(np.mean(clock_mask[max(0, r0) : min(H, r1), max(0, c0) : min(W, c1)])) >= 0.50:
                return True
        return False

    vals, counts = np.unique(arr, return_counts=True)
    bg_mode = int(vals[int(np.argmax(counts))])

    if prev_frame_2d is not None:
        prev_arr = _frame_to_2d_numpy(prev_frame_2d)
        if prev_arr.shape == (H, W):
            temp_diff = (arr != prev_arr).astype(np.float32)
        else:
            temp_diff = np.zeros((H, W), dtype=np.float32)
    else:
        temp_diff = np.zeros((H, W), dtype=np.float32)

    if has_any_clock and clock_mask is not None:
        temp_diff = temp_diff * (~clock_mask).astype(np.float32)

    # Local 2D Beltrami spatial boundary gradient magnitude
    grad_y = np.zeros((H, W), dtype=np.float32)
    grad_x = np.zeros((H, W), dtype=np.float32)
    grad_y[1:, :] = (arr[1:, :] != arr[:-1, :]).astype(np.float32)
    grad_y[:-1, :] = np.maximum(grad_y[:-1, :], grad_y[1:, :])
    grad_x[:, 1:] = (arr[:, 1:] != arr[:, :-1]).astype(np.float32)
    grad_x[:, :-1] = np.maximum(grad_x[:, :-1], grad_x[:, 1:])
    beltrami_grad = 0.5 * (grad_y + grad_x)

    # 1. Foreground Connected-Component Medoids
    fg_comps = _connected_components_2d(arr, connectivity=4, same_color=True, ignore_val=bg_mode)
    if not fg_comps:
        fg_comps = _connected_components_2d(arr, connectivity=4, same_color=True, ignore_val=None)

    bbox_counts: Dict[Tuple[int, int], int] = Counter(c["bbox"] for c in fg_comps if c["area"] >= 2)
    color_counts: Dict[int, int] = Counter(c["color"] for c in fg_comps)

    # Identify unique minority-color framing markers (e.g. L-brackets or cursor indicators of count <= 6)
    marker_centroids: List[Tuple[float, float]] = [
        (c["centroid_y"], c["centroid_x"])
        for c in fg_comps
        if 1 <= color_counts.get(c["color"], 0) <= 6 and 2 <= c["area"] <= 32 and c["fill_ratio"] < 0.85
    ]

    raw_candidates: List[Dict[str, Any]] = []

    for comp in fg_comps:
        mx, my = int(comp["medoid_x"]), int(comp["medoid_y"])
        if _is_clock_masked(mx, my, rows=comp["rows"], cols=comp["cols"]):
            continue

        area = int(comp["area"])
        bh, bw = comp["bbox"]
        fill_ratio = float(comp["fill_ratio"])
        aspect = float(comp["aspect_ratio"])
        col = int(comp["color"])

        if area > int(0.35 * H * W):
            continue
        is_thin_spanning_frame = (max(bh, bw) >= int(0.75 * max(H, W))) and (
            min(bh, bw) <= 2 or fill_ratio < 0.18
        )

        log_area = math.log2(max(1.0, float(area)))
        size_score = math.exp(-((log_area - 4.2) ** 2) / 7.5)
        rep_count = bbox_counts.get((bh, bw), 1)
        is_lattice_tile = (rep_count >= 2) and (2 <= area <= 256) and (fill_ratio >= 0.45)
        lattice_bonus = min(1.35, 0.28 * math.log2(float(rep_count) + 1.0)) if is_lattice_tile else 0.0

        # Morphological self-information bonus for compact low-multiplicity control widgets
        widget_bonus = (
            0.55
            if (1 <= rep_count <= 4 and 4 <= area <= 96 and fill_ratio >= 0.45 and aspect >= 0.35)
            else 0.0
        )

        col_mult = color_counts.get(col, 1)
        rarity_bonus = 0.65 / math.sqrt(float(col_mult)) if (2 <= area <= 120) else 0.15

        # Proximity bonus to framing/bracket markers if present on the canvas
        marker_bonus = 0.0
        if marker_centroids and is_lattice_tile:
            mean_my = sum(m[0] for m in marker_centroids) / len(marker_centroids)
            mean_mx = sum(m[1] for m in marker_centroids) / len(marker_centroids)
            dist_to_marker_center = math.hypot(float(my) - mean_my, float(mx) - mean_mx) / float(max(H, W))
            marker_bonus = 0.35 * max(0.0, 1.0 - 2.0 * dist_to_marker_center)

        comp_grad = float(beltrami_grad[comp["rows"], comp["cols"]].mean())
        comp_temp = float(temp_diff[comp["rows"], comp["cols"]].mean())

        # Note: Do not apply a large additive `comp_temp` boost to foreground objects,
        # as boosting the component that just changed on the previous click causes
        # immediate 2-cycle self-unclicking on multi-pixel buttons.
        salience = (
            1.40 * size_score
            + 0.90 * fill_ratio
            + 0.75 * aspect
            + lattice_bonus
            + widget_bonus
            + rarity_bonus
            + marker_bonus
            + 0.50 * comp_grad
        )
        if is_thin_spanning_frame:
            salience *= 0.20

        kind = "cc_lattice" if is_lattice_tile else "cc_object"
        feat_vec = np.array(
            [
                float(col) / 15.0,
                log_area / 12.0,
                fill_ratio,
                aspect,
                float(bh) / float(H),
                float(bw) / float(W),
                float(my) / float(H),
                float(mx) / float(W),
                1.0 if is_lattice_tile else 0.0,
                comp_grad,
                comp_temp,
                salience / 5.0,
            ],
            dtype=np.float32,
        )
        raw_candidates.append(
            {
                "x": mx,
                "y": my,
                "kind": kind,
                "color": col,
                "area": area,
                "salience": float(salience),
                "feature_vec": feat_vec,
                "bbox": (bh, bw),
                "r0": int(comp["r0"]),
                "r1": int(comp["r1"]),
                "c0": int(comp["c0"]),
                "c1": int(comp["c1"]),
            }
        )

    # 2. Enclosed Hole / Cavity Medoids (Jordan Enclosure in 4-connectivity)
    if _arc3_primitives._ndi is not None:
        holes_mask = _arc3_primitives._ndi.binary_fill_holes(arr != bg_mode, structure=_NDI_STRUCT_4) & (arr == bg_mode)
        for comp in fg_comps:
            if comp["area"] >= 6 and comp["fill_ratio"] < 0.85 and comp["h"] >= 3 and comp["w"] >= 3:
                r0, r1, c0, c1 = comp["r0"], comp["r1"], comp["c0"], comp["c1"]
                sub = arr[r0:r1, c0:c1]
                cy_i = int(round(comp["centroid_y"]))
                cx_i = int(round(comp["centroid_x"]))
                if 0 <= cy_i < H and 0 <= cx_i < W and int(arr[cy_i, cx_i]) == bg_mode:
                    holes_mask[cy_i, cx_i] = True
                local_holes = _arc3_primitives._ndi.binary_fill_holes(
                    sub == int(comp["color"]), structure=_NDI_STRUCT_4
                ) & (sub == bg_mode)
                if np.any(local_holes):
                    holes_mask[r0:r1, c0:c1] |= local_holes
    else:
        arr_list = arr.tolist()
        vis_ext_list = [[False] * W for _ in range(H)]
        q_ext_r: List[int] = []
        q_ext_c: List[int] = []
        for r in range(H):
            for c in (0, W - 1):
                if arr_list[r][c] == bg_mode and not vis_ext_list[r][c]:
                    vis_ext_list[r][c] = True
                    q_ext_r.append(r)
                    q_ext_c.append(c)
        for c in range(W):
            for r in (0, H - 1):
                if arr_list[r][c] == bg_mode and not vis_ext_list[r][c]:
                    vis_ext_list[r][c] = True
                    q_ext_r.append(r)
                    q_ext_c.append(c)
        head_ext = 0
        while head_ext < len(q_ext_r):
            cr = q_ext_r[head_ext]
            cc = q_ext_c[head_ext]
            head_ext += 1
            for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
                nr, nc = cr + dr, cc + dc
                if 0 <= nr < H and 0 <= nc < W and not vis_ext_list[nr][nc] and arr_list[nr][nc] == bg_mode:
                    vis_ext_list[nr][nc] = True
                    q_ext_r.append(nr)
                    q_ext_c.append(nc)

        vis_ext = np.asarray(vis_ext_list, dtype=bool)
        holes_mask = (arr == bg_mode) & (~vis_ext)
        for comp in fg_comps:
            if comp["area"] >= 6 and comp["fill_ratio"] < 0.85 and comp["h"] >= 3 and comp["w"] >= 3:
                r0, r1, c0, c1 = comp["r0"], comp["r1"], comp["c0"], comp["c1"]
                sub = arr[r0:r1, c0:c1]
                cy_i = int(round(comp["centroid_y"]))
                cx_i = int(round(comp["centroid_x"]))
                if 0 <= cy_i < H and 0 <= cx_i < W and arr_list[cy_i][cx_i] == bg_mode:
                    holes_mask[cy_i, cx_i] = True
                bh, bw = r1 - r0, c1 - c0
                comp_col = int(comp["color"])
                sub_list = sub.tolist()
                vis_sub_list = [[False] * bw for _ in range(bh)]
                q_sub_r: List[int] = []
                q_sub_c: List[int] = []
                for rr in range(bh):
                    for cc_i in (0, bw - 1):
                        if sub_list[rr][cc_i] != comp_col and not vis_sub_list[rr][cc_i]:
                            vis_sub_list[rr][cc_i] = True
                            q_sub_r.append(rr)
                            q_sub_c.append(cc_i)
                for cc_i in range(bw):
                    for rr in (0, bh - 1):
                        if sub_list[rr][cc_i] != comp_col and not vis_sub_list[rr][cc_i]:
                            vis_sub_list[rr][cc_i] = True
                            q_sub_r.append(rr)
                            q_sub_c.append(cc_i)
                head_sub = 0
                while head_sub < len(q_sub_r):
                    cr = q_sub_r[head_sub]
                    cc_i = q_sub_c[head_sub]
                    head_sub += 1
                    for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
                        nr, nc = cr + dr, cc_i + dc
                        if 0 <= nr < bh and 0 <= nc < bw and not vis_sub_list[nr][nc] and sub_list[nr][nc] != comp_col:
                            vis_sub_list[nr][nc] = True
                            q_sub_r.append(nr)
                            q_sub_c.append(nc)
                vis_sub = np.asarray(vis_sub_list, dtype=bool)
                local_holes = (sub == bg_mode) & (~vis_sub)
                if np.any(local_holes):
                    holes_mask[r0:r1, c0:c1] |= local_holes

    if np.any(holes_mask):
        hole_comps = _connected_components_2d(
            holes_mask.astype(np.int32), connectivity=4, same_color=True, ignore_val=0
        )
        base_hole_sal = 1.85 if len(hole_comps) >= 16 else 2.60
        for hc in hole_comps:
            if hc["area"] > int(0.25 * H * W):
                continue
            mx, my = int(hc["medoid_x"]), int(hc["medoid_y"])
            if _is_clock_masked(mx, my, rows=hc["rows"], cols=hc["cols"], deep_only=True):
                continue
            log_area = math.log2(max(1.0, float(hc["area"])))
            sal = (
                base_hole_sal
                + 0.65 * float(hc["fill_ratio"])
                + 0.50 * float(hc["aspect_ratio"])
                - 0.10 * abs(log_area - 3.5)
            )
            feat_vec = np.array(
                [
                    float(bg_mode) / 15.0,
                    log_area / 12.0,
                    float(hc["fill_ratio"]),
                    float(hc["aspect_ratio"]),
                    float(hc["h"]) / float(H),
                    float(hc["w"]) / float(W),
                    float(my) / float(H),
                    float(mx) / float(W),
                    1.0,
                    1.0,
                    float(temp_diff[my, mx]),
                    sal / 5.0,
                ],
                dtype=np.float32,
            )
            raw_candidates.append(
                {
                    "x": mx,
                    "y": my,
                    "kind": "enclosed_hole",
                    "color": int(arr[my, mx]),
                    "area": int(hc["area"]),
                    "salience": float(sal),
                    "feature_vec": feat_vec,
                    "bbox": hc["bbox"],
                    "r0": int(hc["r0"]),
                    "r1": int(hc["r1"]),
                    "c0": int(hc["c0"]),
                    "c1": int(hc["c1"]),
                }
            )

    # 3. Symmetry & Dual-Panel Pattern Discrepancy Candidates
    fg_mask = (arr != bg_mode) & (~clock_mask if (has_deep_clock and clock_mask is not None) else True)
    if np.any(fg_mask):
        frs, fcs = np.where(fg_mask)
        fr0, fr1 = int(frs.min()), int(frs.max()) + 1
        fc0, fc1 = int(fcs.min()), int(fcs.max()) + 1
        sub_fg = arr[fr0:fr1, fc0:fc1]
        sh, sw = sub_fg.shape
        if sh >= 3 and sw >= 3:
            for _, flipped in (
                ("h_mirror", np.fliplr(sub_fg)),
                ("v_mirror", np.flipud(sub_fg)),
                ("rot180", np.rot90(sub_fg, 2)),
            ):
                mismatch = sub_fg != flipped
                mismatch_ratio = float(mismatch.mean())
                if 0.0 < mismatch_ratio <= 0.22:
                    defect_comps = _connected_components_2d(
                        mismatch.astype(np.int32), connectivity=4, same_color=True, ignore_val=0
                    )
                    for dc in defect_comps[:6]:
                        dy = fr0 + int(dc["medoid_y"])
                        dx = fc0 + int(dc["medoid_x"])
                        if _is_clock_masked(
                            dx,
                            dy,
                            rows=fr0 + dc["rows"],
                            cols=fc0 + dc["cols"],
                            deep_only=True,
                        ):
                            continue
                        sal = 2.95 * (1.0 - mismatch_ratio)
                        feat_vec = np.array(
                            [
                                float(arr[dy, dx]) / 15.0,
                                math.log2(max(1.0, float(dc["area"]))) / 12.0,
                                float(dc["fill_ratio"]),
                                float(dc["aspect_ratio"]),
                                float(dc["h"]) / float(H),
                                float(dc["w"]) / float(W),
                                float(dy) / float(H),
                                float(dx) / float(W),
                                1.0,
                                float(beltrami_grad[dy, dx]),
                                float(temp_diff[dy, dx]),
                                sal / 5.0,
                            ],
                            dtype=np.float32,
                        )
                        raw_candidates.append(
                            {
                                "x": int(dx),
                                "y": int(dy),
                                "kind": "symmetry_defect",
                                "color": int(arr[dy, dx]),
                                "area": int(dc["area"]),
                                "salience": float(sal),
                                "feature_vec": feat_vec,
                                "bbox": dc["bbox"],
                                "r0": fr0 + int(dc["r0"]),
                                "r1": fr0 + int(dc["r1"]),
                                "c0": fc0 + int(dc["c0"]),
                                "c1": fc0 + int(dc["c1"]),
                            }
                        )

    # 4. 2D Axial RoPE Salience Patch Medoids via `RoPE2DMedoidPooler(patch_size=4)`
    feat_2d = np.zeros((1, H, W, 20), dtype=np.float32)
    feat_2d[0, :, :, :16] = (arr[:, :, None] == np.arange(16, dtype=arr.dtype)).astype(np.float32)
    feat_2d[0, :, :, 16] = (arr != bg_mode).astype(np.float32)
    feat_2d[0, :, :, 17] = beltrami_grad
    feat_2d[0, :, :, 18] = temp_diff
    rad_prior = _RADIAL_PRIOR_CACHE.get((H, W))
    if rad_prior is None:
        yy, xx = np.meshgrid(
            np.linspace(-1.0, 1.0, H, dtype=np.float32),
            np.linspace(-1.0, 1.0, W, dtype=np.float32),
            indexing="ij",
        )
        rad_prior = (1.0 - 0.5 * (yy ** 2 + xx ** 2)).astype(np.float32)
        _RADIAL_PRIOR_CACHE[(H, W)] = rad_prior
    feat_2d[0, :, :, 19] = rad_prior

    with torch.no_grad():
        k_t = torch.from_numpy(feat_2d)
        pooler = _DEFAULT_ROPE2D_MEDOID_POOLER
        k_rot = RoPE2DMedoidPooler.apply_axial_rope2d(k_t, H=H, W=W)
        _, v_pooled, info = pooler(k_rot, k_t)
        med_y_grid = info["medoid_y"][0].cpu().numpy()
        med_x_grid = info["medoid_x"][0].cpu().numpy()
        gamma_grid = info["gamma_2d"][0].cpu().numpy()
        patch_fg = v_pooled[0, :, :, 16].cpu().numpy()
        patch_grad = v_pooled[0, :, :, 17].cpu().numpy()
        patch_sal = gamma_grid * (1.2 * patch_fg + 0.9 * patch_grad)

        ph, pw = patch_sal.shape
        flat_order = np.argsort(-patch_sal.reshape(-1))
        for idx_p in flat_order[:16]:
            pr, pc = int(idx_p // pw), int(idx_p % pw)
            if patch_sal[pr, pc] <= 0.05:
                continue
            py = int(np.clip(med_y_grid[pr, pc], 0, H - 1))
            px = int(np.clip(med_x_grid[pr, pc], 0, W - 1))
            if _is_clock_masked(
                px,
                py,
                r0=pr * 4,
                r1=(pr + 1) * 4,
                c0=pc * 4,
                c1=(pc + 1) * 4,
            ):
                continue
            sal = float(1.35 + patch_sal[pr, pc])
            col = int(arr[py, px])
            feat_vec = np.array(
                [
                    float(col) / 15.0,
                    0.33,
                    float(gamma_grid[pr, pc]),
                    1.0,
                    4.0 / float(H),
                    4.0 / float(W),
                    float(py) / float(H),
                    float(px) / float(W),
                    0.0,
                    float(beltrami_grad[py, px]),
                    float(temp_diff[py, px]),
                    sal / 5.0,
                ],
                dtype=np.float32,
            )
            raw_candidates.append(
                {
                    "x": px,
                    "y": py,
                    "kind": "rope2d_patch",
                    "color": col,
                    "area": 16,
                    "salience": sal,
                    "feature_vec": feat_vec,
                    "bbox": (4, 4),
                    "r0": pr * 4,
                    "r1": (pr + 1) * 4,
                    "c0": pc * 4,
                    "c1": (pc + 1) * 4,
                }
            )

    # 3b. Dual-Panel Kronecker Block-Scaling Homomorphism Defect Candidates (`H_p = k_y M, W_p = k_x N`)
    panel_comps = [
        c
        for c in _connected_components_2d(arr, connectivity=8, same_color=False, ignore_val=bg_mode)
        if c["h"] >= 3 and c["w"] >= 3 and c["area"] >= 9
    ]
    for i_p in range(len(panel_comps)):
        for j_p in range(len(panel_comps)):
            if i_p == j_p:
                continue
            p_play, p_ref = panel_comps[i_p], panel_comps[j_p]
            hp, wp = int(p_play["h"]), int(p_play["w"])
            hr, wr = int(p_ref["h"]), int(p_ref["w"])
            if hp >= hr and wp >= wr and hp % hr == 0 and wp % wr == 0:
                ky, kx = hp // hr, wp // wr
                if (1 <= ky <= 4 and 1 <= kx <= 4) and (ky > 1 or kx > 1):
                    ref_sub = arr[p_ref["r0"] : p_ref["r1"], p_ref["c0"] : p_ref["c1"]]
                    play_sub = arr[p_play["r0"] : p_play["r1"], p_play["c0"] : p_play["c1"]]
                    ref_kron = np.repeat(np.repeat(ref_sub, ky, axis=0), kx, axis=1)
                    mismatch_p = play_sub != ref_kron
                    m_ratio = float(mismatch_p.mean())
                    if 0.0 < m_ratio <= 0.35:
                        for rr in range(hr):
                            for cc_i in range(wr):
                                blk = play_sub[rr * ky : (rr + 1) * ky, cc_i * kx : (cc_i + 1) * kx]
                                if int(np.sum(blk != int(ref_sub[rr, cc_i]))) > (ky * kx) // 2:
                                    dy = int(p_play["r0"] + rr * ky + ky // 2)
                                    dx = int(p_play["c0"] + cc_i * kx + kx // 2)
                                    if _is_clock_masked(dx, dy, deep_only=True):
                                        continue
                                    sal = float(0.85 * (1.0 - m_ratio))
                                    feat_vec = np.array(
                                        [
                                            float(arr[dy, dx]) / 15.0,
                                            math.log2(max(1.0, float(ky * kx))) / 12.0,
                                            1.0,
                                            float(min(ky, kx)) / float(max(ky, kx)),
                                            float(ky) / float(H),
                                            float(kx) / float(W),
                                            float(dy) / float(H),
                                            float(dx) / float(W),
                                            1.0,
                                            float(beltrami_grad[dy, dx]),
                                            float(temp_diff[dy, dx]),
                                            sal / 5.0,
                                        ],
                                        dtype=np.float32,
                                    )
                                    raw_candidates.append(
                                        {
                                            "x": dx,
                                            "y": dy,
                                            "kind": "homomorphism_defect",
                                            "color": int(arr[dy, dx]),
                                            "area": int(ky * kx),
                                            "salience": sal,
                                            "feature_vec": feat_vec,
                                            "bbox": (ky, kx),
                                            "r0": int(p_play["r0"] + rr * ky),
                                            "r1": int(p_play["r0"] + (rr + 1) * ky),
                                            "c0": int(p_play["c0"] + cc_i * kx),
                                            "c1": int(p_play["c0"] + (cc_i + 1) * kx),
                                        }
                                    )

    # Deduplicate with 2D Non-Maximum Suppression (NMS):
    # Merge concentric / overlapping sub-component medoids within L_inf <= 1 (or L_inf <= 2
    # when bounding boxes overlap or for `rope2d_patch` duplicates) so composite buttons
    # (e.g. a 5x5 outer frame + 3x3 inner core) emit a single canonical medoid.
    KindPriority = {
        "symmetry_defect": 4,
        "enclosed_hole": 3,
        "cc_lattice": 2,
        "cc_object": 1,
        "homomorphism_defect": 0,
        "rope2d_patch": 0,
    }
    sorted_raw = sorted(
        raw_candidates,
        key=lambda d: (d["salience"], KindPriority.get(d["kind"], 0)),
        reverse=True,
    )
    all_unique: List[Dict[str, Any]] = []
    for cand in sorted_raw:
        cx, cy = int(cand["x"]), int(cand["y"])
        if not (0 <= cx < W and 0 <= cy < H):
            continue
        suppressed = False
        for acc in all_unique:
            ax, ay = int(acc["x"]), int(acc["y"])
            dist_inf = max(abs(cx - ax), abs(cy - ay))
            if dist_inf == 0:
                suppressed = True
                break
            if (
                dist_inf <= 1
                and cand["kind"] == acc["kind"]
                and not (cand["area"] == 1 and acc["area"] == 1 and cand["color"] != acc["color"])
            ):
                suppressed = True
                break
            if dist_inf <= 3 and cand["kind"] == "rope2d_patch":
                suppressed = True
                break
        if not suppressed:
            all_unique.append(cand)

    # Dyadic Bruhat-Tits Quadtree + Morphological Diversity Stratification:
    # Within each quadrant, prioritize morphological diversity (first 2 instances of each
    # distinct `(kind, bbox)` shape) before taking 3rd..20th repetitions of identical lattice tiles,
    # guaranteeing unique control widgets (such as side buttons) are never crowded out by large lattices.
    mid_y, mid_x = H // 2, W // 2
    quad_buckets: List[List[Dict[str, Any]]] = [[], [], [], []]
    quad_shape_counts: List[Dict[Tuple[str, Tuple[int, int]], int]] = [
        Counter(),
        Counter(),
        Counter(),
        Counter(),
    ]
    speckle_counts: Dict[Tuple[int, Tuple[int, int]], int] = Counter()
    deferred: List[Dict[str, Any]] = []

    for cand in all_unique:
        if cand["kind"] == "homomorphism_defect":
            deferred.append(cand)
            continue
        if cand["area"] <= 1 and cand["kind"] == "cc_object":
            sk = (int(cand["color"]), cand["bbox"])
            if speckle_counts[sk] >= 4:
                deferred.append(cand)
                continue
            speckle_counts[sk] += 1
        q_idx = (2 if int(cand["y"]) >= mid_y else 0) + (1 if int(cand["x"]) >= mid_x else 0)
        sh_key = (str(cand["kind"]), cand["bbox"])
        occ_rank = quad_shape_counts[q_idx][sh_key]
        quad_shape_counts[q_idx][sh_key] += 1
        cand["_diversity_tier"] = occ_rank // 2
        quad_buckets[q_idx].append(cand)

    for q in range(4):
        quad_buckets[q].sort(
            key=lambda d: (int(d.get("_diversity_tier", 0)), -float(d["salience"]))
        )

    # Round-robin interleave across quadrants while respecting diversity tier and salience
    selected: List[Dict[str, Any]] = []
    q_ptrs = [0, 0, 0, 0]
    while any(q_ptrs[q] < len(quad_buckets[q]) for q in range(4)):
        active_qs = [q for q in range(4) if q_ptrs[q] < len(quad_buckets[q])]
        active_qs.sort(
            key=lambda q: (
                int(quad_buckets[q][q_ptrs[q]].get("_diversity_tier", 0)),
                -float(quad_buckets[q][q_ptrs[q]]["salience"]),
            )
        )
        for q in active_qs:
            selected.append(quad_buckets[q][q_ptrs[q]])
            q_ptrs[q] += 1

    if deferred:
        selected.extend(deferred)

    if len(_MEDOID_EXTRACTION_CACHE) >= 4096:
        _MEDOID_EXTRACTION_CACHE.pop(next(iter(_MEDOID_EXTRACTION_CACHE)), None)
    _MEDOID_EXTRACTION_CACHE[medoid_cache_key] = selected

    return [dict(d) for d in selected[:max_candidates]]


_TOPO_POTENTIAL_CACHE: Dict[str, float] = {}


def compute_topological_invariants(
    frame_2d: np.ndarray,
    clock_mask: Optional[np.ndarray] = None,
) -> Dict[str, Any]:
    """
    Computes domain-general cubical topological invariants for a 2D discrete grid:
      - `beta_0`: 0-th Betti number (8-connected foreground component count),
      - `beta_1`: 1st Betti cavity homology count via exterior boundary flood-fill (`toposnail`),
      - `cavity_mask`: `(H, W)` boolean mask of enclosed interior cavities,
      - `source_sink_connected`: normalized connectivity ratio (`[0, 1]`) measuring whether
        distinct foreground terminal colors/components are bridged via a single foreground component,
      - `s_dihedral`, `s_panel`, and combined `phi_topo`.
    """
    arr = _frame_to_2d_numpy(frame_2d)
    if clock_mask is not None and clock_mask.shape == arr.shape and np.any(clock_mask):
        arr = _mask_clock_to_bg(arr, clock_mask)

    vals, counts = np.unique(arr, return_counts=True)
    bg_mode = int(vals[int(np.argmax(counts))])
    fg_mask = arr != bg_mode
    if not np.any(fg_mask):
        return {
            "beta_0": 0,
            "beta_1": 0,
            "cavity_mask": np.zeros_like(fg_mask, dtype=bool),
            "source_sink_connected": 0.0,
            "s_panel": 0.0,
            "s_dihedral": 0.0,
            "phi_topo": 0.0,
        }

    # 1. Dihedral D_4 symmetry potential on foreground bounding box
    frs, fcs = np.where(fg_mask)
    fr0, fr1 = int(frs.min()), int(frs.max()) + 1
    fc0, fc1 = int(fcs.min()), int(fcs.max()) + 1
    sub_fg = arr[fr0:fr1, fc0:fc1]
    s_dihedral = max(
        float(np.mean(sub_fg == np.fliplr(sub_fg))),
        float(np.mean(sub_fg == np.flipud(sub_fg))),
        float(np.mean(sub_fg == np.rot90(sub_fg, 2))),
    )

    # 2. Multi-panel structural agreement across matching-bbox sub-boards
    all_fg_comps = _connected_components_2d(arr, connectivity=8, same_color=False, ignore_val=bg_mode)
    multi_comps = [c for c in all_fg_comps if c["h"] >= 3 and c["w"] >= 3 and c["area"] >= 6]
    agreements: List[float] = []
    for i in range(len(multi_comps)):
        for j in range(i + 1, len(multi_comps)):
            ci, cj = multi_comps[i], multi_comps[j]
            if ci["bbox"] == cj["bbox"]:
                sub_i = arr[ci["r0"] : ci["r1"], ci["c0"] : ci["c1"]]
                sub_j = arr[cj["r0"] : cj["r1"], cj["c0"] : cj["c1"]]
                agreements.append(float(np.mean(sub_i == sub_j)))
    s_panel = float(sum(agreements) / len(agreements)) if agreements else 0.0

    # 3. 0-th Betti number & 1st Betti cavity homology (`beta_1` via exterior flood-fill)
    beta_0 = len(all_fg_comps)
    beta_1, cavity_mask = compute_first_betti_cavities(fg_mask)

    # 4. General source-to-sink path connectivity: fraction of non-bg foreground colors
    # co-occurring inside the largest connected foreground component (bridge/circuit completion)
    fg_colors = [int(v) for v in vals if int(v) != bg_mode]
    if len(fg_colors) >= 2 and all_fg_comps:
        largest_c = max(all_fg_comps, key=lambda c: int(c["area"]))
        cols_in_largest = {int(v) for v in np.unique(arr[largest_c["rows"], largest_c["cols"]])}
        cols_in_largest.discard(bg_mode)
        conn_ratio = float(len(cols_in_largest)) / float(len(fg_colors))
    elif len(all_fg_comps) == 1:
        conn_ratio = 1.0
    else:
        conn_ratio = 0.0

    phi_topo = float(
        0.50 * s_panel
        + 0.35 * s_dihedral
        - 0.15 * min(1.0, float(len(multi_comps)) / 64.0)
    )
    return {
        "beta_0": int(beta_0),
        "beta_1": int(beta_1),
        "cavity_mask": cavity_mask,
        "source_sink_connected": float(conn_ratio),
        "s_panel": float(s_panel),
        "s_dihedral": float(s_dihedral),
        "phi_topo": float(phi_topo),
    }


def compute_topological_symmetry_potential(
    frame_2d: np.ndarray,
    clock_mask: Optional[np.ndarray] = None,
) -> float:
    """
    Evaluates the Topological Betti `(beta_0, beta_1)`, Source-to-Sink Path Connectivity,
    & Dihedral `D_4` / Multi-Panel Symmetry Free-Energy Potential `Phi_topo(F_t)`:

        Phi_topo(F_t) = 0.45 * S_panel(F_t) + 0.30 * S_dihedral(F_t)
                        + 0.12 * min(1, beta_1 / 8) + 0.08 * C_path(F_t)
                        - 0.15 * min(1, beta_0 / 64)
    """
    arr = _frame_to_2d_numpy(frame_2d)
    if clock_mask is not None and clock_mask.shape == arr.shape and np.any(clock_mask):
        arr = _mask_clock_to_bg(arr, clock_mask)

    cache_key = _blake2b_grid(arr)
    cached_val = _TOPO_POTENTIAL_CACHE.get(cache_key)
    if cached_val is not None:
        return cached_val

    inv = compute_topological_invariants(arr, clock_mask=None)
    res = float(inv["phi_topo"])
    if len(_TOPO_POTENTIAL_CACHE) >= 16384:
        _TOPO_POTENTIAL_CACHE.pop(next(iter(_TOPO_POTENTIAL_CACHE)), None)
    _TOPO_POTENTIAL_CACHE[cache_key] = res
    return res


def compute_marginal_wasserstein1_distance(
    frame_2d: np.ndarray,
    initial_frame_2d: Optional[np.ndarray] = None,
    clock_mask: Optional[np.ndarray] = None,
    precomputed_comps: Optional[List[Dict[str, Any]]] = None,
) -> Dict[str, Any]:
    """
    Computes the closed-form O(HW) 1D Marginal Wasserstein-1 (Earth Mover's) Distance
    `W_1^marg` and Collinear / Bracketed Slot Alignment across foreground color channels:

      1. Same-Color Dual-Component / Moving-to-Stationary 1D CDF Wasserstein-1 Distance:
         For each rare foreground color `c != c_bg` that has either:
           (a) a moving component (`(arr == c) & (init_arr != c)`) and a stationary reference
               marker/box (`(arr == c) & (init_arr == c)`), or
           (b) two compact connected components (`2 <= area <= 48`, `max(h, w) <= 16`)
               representing a movable block/column float and its stationary target marker:
         computes the exact 1D cumulative histogram L1 norm along the active alignment axis:
             W_1(p, q) = (1 / L) * sum_{u=0}^{L-1} |CDF_p(u) - CDF_q(u)|
      2. Corner-Bracketed Slot Alignment:
         Detects axis-aligned rectangular slots `(r_top, r_bot, c_left, c_right)` framed by
         stationary `1x1` corner bracket pixels of color `c_brk`, measuring both interior slot
         completion and the 1D marginal transport distance from movable `c_brk` blocks to the slot.
    """
    arr = _frame_to_2d_numpy(frame_2d)
    H, W = arr.shape
    if clock_mask is not None and clock_mask.shape == arr.shape and np.any(clock_mask):
        arr = _mask_clock_to_bg(arr, clock_mask)

    init_arr: Optional[np.ndarray] = None
    if initial_frame_2d is not None:
        init_arr = _frame_to_2d_numpy(initial_frame_2d)
        if clock_mask is not None and clock_mask.shape == init_arr.shape and np.any(clock_mask):
            init_arr = _mask_clock_to_bg(init_arr, clock_mask)

    if precomputed_comps is not None:
        fg_comps = precomputed_comps
    else:
        vals, counts = np.unique(arr, return_counts=True)
        bg_mode = int(vals[int(np.argmax(counts))])
        fg_comps = _connected_components_2d(arr, connectivity=4, same_color=True, ignore_val=bg_mode)

    def _cdf_1d(idx_a: np.ndarray, length: int) -> np.ndarray:
        ha = np.bincount(np.clip(idx_a, 0, length - 1), minlength=length).astype(np.float64)
        ha /= max(1.0, float(ha.sum()))
        return np.cumsum(ha)

    def _cdf_w1_1d(idx_a: np.ndarray, idx_b: np.ndarray, length: int) -> float:
        if idx_a.size == 0 or idx_b.size == 0 or length <= 1:
            return 0.0
        return float(np.sum(np.abs(_cdf_1d(idx_a, length) - _cdf_1d(idx_b, length)))) / float(length)

    by_color: Dict[int, List[Dict[str, Any]]] = {}
    for c in fg_comps:
        by_color.setdefault(int(c["color"]), []).append(c)

    color_w1_list: List[float] = []
    aligned_pairs = 0
    min_dim = float(min(H, W))
    adj_band = max(4.5, min_dim / 9.8)
    marker_area_cap = max(8, (H * W) // 256)
    sub_marker_cap = max(6, (H * W) // 400)
    max_compact_area = max(16, (H * W) * 3 // 256)
    max_compact_span = max(8, min(H, W) * 3 // 8)

    for col, c_list in by_color.items():
        compact = [
            c
            for c in c_list
            if 1 <= int(c["area"]) <= max_compact_area
            and max(int(c["h"]), int(c["w"])) <= max_compact_span
        ]
        if len(compact) == 2:
            c0, c1 = compact[0], compact[1]
            dx = abs(float(c0["centroid_x"]) - float(c1["centroid_x"]))
            dy = abs(float(c0["centroid_y"]) - float(c1["centroid_y"]))
            # Scale-invariant adjacent-column/row float + wall marker
            if (
                1.0 <= dx <= adj_band
                and int(c0["area"]) != int(c1["area"])
                and min(int(c0["area"]), int(c1["area"])) <= marker_area_cap
            ):
                w1_y = _cdf_w1_1d(c0["rows"], c1["rows"], H)
                color_w1_list.append(w1_y)
                if w1_y <= 1.5 / float(H):
                    aligned_pairs += 1
                continue
            elif (
                1.0 <= dy <= adj_band
                and int(c0["area"]) != int(c1["area"])
                and min(int(c0["area"]), int(c1["area"])) <= marker_area_cap
            ):
                w1_x = _cdf_w1_1d(c0["cols"], c1["cols"], W)
                color_w1_list.append(w1_x)
                if w1_x <= 1.5 / float(W):
                    aligned_pairs += 1
                continue
        elif 3 <= len(compact) <= 6:
            small_markers = [c for c in compact if int(c["area"]) <= sub_marker_cap]
            large_floats = [c for c in compact if int(c["area"]) > sub_marker_cap]
            if small_markers and large_floats:
                for sc in small_markers:
                    best_pair_w1 = 1.0
                    for mc in large_floats:
                        dx = abs(float(mc["centroid_x"]) - float(sc["centroid_x"]))
                        dy = abs(float(mc["centroid_y"]) - float(sc["centroid_y"]))
                        if 1.0 <= dx <= adj_band:
                            w1 = _cdf_w1_1d(mc["rows"], sc["rows"], H)
                        elif 1.0 <= dy <= adj_band:
                            w1 = _cdf_w1_1d(mc["cols"], sc["cols"], W)
                        else:
                            continue
                        if w1 < best_pair_w1:
                            best_pair_w1 = w1
                    if best_pair_w1 < 1.0:
                        color_w1_list.append(best_pair_w1)
                        if best_pair_w1 <= 1.5 / float(max(H, W)):
                            aligned_pairs += 1
                continue

        if init_arr is not None and init_arr.shape == arr.shape:
            mov_mask = (arr == col) & (init_arr != col)
            stat_mask = (arr == col) & (init_arr == col)
            mov_n = int(np.sum(mov_mask))
            stat_n = int(np.sum(stat_mask))
            if 2 <= mov_n <= max_compact_area and 2 <= stat_n <= max_compact_area:
                mrs, mcs = np.where(mov_mask)
                stat_comps = [
                    sc
                    for sc in compact
                    if int(np.sum(init_arr[sc["rows"], sc["cols"]] == col)) >= int(sc["area"]) // 2
                ]
                if stat_comps:
                    best_w1 = 1.0
                    cdf_mrs = _cdf_1d(mrs, H)
                    cdf_mcs = _cdf_1d(mcs, W)
                    m_cx = float(mcs.mean())
                    m_cy = float(mrs.mean())
                    for sc in stat_comps:
                        dx = abs(m_cx - float(sc["centroid_x"]))
                        dy = abs(m_cy - float(sc["centroid_y"]))
                        if dx <= adj_band and dy >= 1.0:
                            w1 = float(np.sum(np.abs(cdf_mrs - _cdf_1d(sc["rows"], H)))) / float(H)
                        elif dy <= adj_band and dx >= 1.0:
                            w1 = float(np.sum(np.abs(cdf_mcs - _cdf_1d(sc["cols"], W)))) / float(W)
                        else:
                            w1 = min(
                                float(np.sum(np.abs(cdf_mcs - _cdf_1d(sc["cols"], W)))) / float(W),
                                float(np.sum(np.abs(cdf_mrs - _cdf_1d(sc["rows"], H)))) / float(H),
                            )
                        if w1 < best_w1:
                            best_w1 = w1
                    color_w1_list.append(best_w1)
                    if best_w1 <= 2.5 / float(max(H, W)):
                        aligned_pairs += 1

    # Corner-bracketed target slots (four 1x1 pixels of color `col` at rectangle corners)
    bracket_defects: List[float] = []
    bracket_slots_found = 0
    max_bracket_span = max(3, min(H, W) // 10)
    for col, c_list in by_color.items():
        dots = [c for c in c_list if int(c["area"]) == 1]
        if 4 <= len(dots) <= 16:
            dot_set = {(int(d["r0"]), int(d["c0"])) for d in dots}
            rs_u = sorted({r for r, _ in dot_set})
            cs_u = sorted({c for _, c in dot_set})
            non_dot_mask = (arr == col).copy()
            for r_d, c_d in dot_set:
                non_dot_mask[r_d, c_d] = False

            col_slots: List[Tuple[int, int, int, int]] = []
            for i_r in range(len(rs_u)):
                for j_r in range(i_r + 1, len(rs_u)):
                    r_top, r_bot = rs_u[i_r], rs_u[j_r]
                    span_r = r_bot - r_top
                    if not (2 <= span_r <= max_bracket_span):
                        continue
                    for i_c in range(len(cs_u)):
                        for j_c in range(i_c + 1, len(cs_u)):
                            c_left, c_right = cs_u[i_c], cs_u[j_c]
                            if c_right - c_left != span_r:
                                continue
                            if (
                                (r_top, c_left) in dot_set
                                and (r_top, c_right) in dot_set
                                and (r_bot, c_left) in dot_set
                                and (r_bot, c_right) in dot_set
                            ):
                                col_slots.append((r_top, r_bot, c_left, c_right))
                                interior = arr[r_top + 1 : r_bot, c_left + 1 : c_right]
                                if interior.size > 0 and bool(np.all(interior == col)):
                                    # Mask out already-docked blocks so `nd_rs, nd_cs` tracks remaining free blocks
                                    non_dot_mask[r_top + 1 : r_bot, c_left + 1 : c_right] = False

            nd_rs, nd_cs = np.where(non_dot_mask)
            for r_top, r_bot, c_left, c_right in col_slots:
                bracket_slots_found += 1
                interior = arr[r_top + 1 : r_bot, c_left + 1 : c_right]
                if interior.size > 0:
                    fill_err = float(np.mean(interior != col))
                    dist_err = 0.0
                    if fill_err > 0.0 and nd_rs.size > 0:
                        sy = 0.5 * float(r_top + r_bot)
                        sx = 0.5 * float(c_left + c_right)
                        dy_v = np.abs(nd_rs - sy)
                        dx_v = np.abs(nd_cs - sx)
                        axis_aligned = (dy_v <= 1.0) | (dx_v <= 1.0)
                        d_eff = np.where(axis_aligned, 0.55 * (dy_v + dx_v), dy_v + dx_v)
                        k_near = min(interior.size, d_eff.size)
                        dist_err = float(np.mean(np.sort(d_eff)[:k_near])) / float(H + W)
                    bracket_defects.append(0.55 * fill_err + 0.45 * dist_err)

    # Basic 2-Symmetric Tropical Polynomials (Kubo, arXiv:2606.30184):
    # Swap-invariant multiset coordinates per color resolving diagonal marginal ambiguities.
    tropical_2sym_by_color: Dict[int, np.ndarray] = {}
    for col, c_list in by_color.items():
        if len(c_list) >= 2:
            pts_yx = [
                (float(c["centroid_y"]) / float(max(1, H)), float(c["centroid_x"]) / float(max(1, W)))
                for c in c_list
            ]
            tropical_2sym_by_color[int(col)] = compute_basic_2sym_tropical_polynomials(pts_yx)

    w1_mean = float(np.mean(color_w1_list)) if color_w1_list else 0.0
    brk_mean = float(np.mean(bracket_defects)) if bracket_defects else 0.0
    if bracket_defects:
        combined_w1 = brk_mean
    else:
        combined_w1 = w1_mean

    return {
        "wasserstein1_distance": float(combined_w1),
        "color_w1_distance": float(w1_mean),
        "bracket_slot_defect": float(brk_mean),
        "tracked_color_pairs": len(color_w1_list),
        "aligned_color_pairs": int(aligned_pairs),
        "bracket_slots_count": int(bracket_slots_found),
        "tropical_2sym_by_color": tropical_2sym_by_color,
    }


_TARGET_ALIGNMENT_CACHE: Dict[Tuple[Any, ...], Dict[str, Any]] = {}


def compute_canvas_target_alignment(
    frame_2d: np.ndarray,
    initial_frame_2d: Optional[np.ndarray] = None,
    clock_mask: Optional[np.ndarray] = None,
    spatial_precision_map: Optional[np.ndarray] = None,
    potential_weights: Optional[Sequence[float]] = None,
    distilled_weights: Optional[Sequence[float]] = None,
    goal_invariants: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """
    Evaluates the 5-Channel Unified Goal Homomorphism Energy `E_target(F_t; Pi, w)` and
    Alignment Potential `Phi_target(F_t; Pi, w) = 1.0 - E_target(F_t; Pi, w)` across the
    5D dimensionless invariant basis `Phi(S) = [Phi_1, Phi_2, Phi_3, Phi_4, Phi_5]^T in [0, 1]^5`:

      1. `Phi_1 = E_hom`: Dual-Panel Kronecker Block-Scaling (`H_p = k_y M, W_p = k_x N`),
         Spaced `cc_lattice` Homomorphism, and Factored Per-Slot Sub-Panel Template Matching.
      2. `Phi_2 = E_marginal`: 1D Marginal Wasserstein-1 (`W_1^marg`) + Corner-Bracketed Slot Alignment.
      3. `Phi_3 = 1 - Phi_topo`: Topological `(beta_0, beta_1)` & Dihedral `D_4` reflection/panel defect.
      4. `Phi_4 = H_MDL`: SMiRL / Solomonoff minority-color mass annihilation & entropy reduction.
      5. `Phi_5 = E_nav`: Avatar-to-Beacon + Same-Color Solid-Ego to Hollow-Receptor-Frame Docking.
    """
    arr = _frame_to_2d_numpy(frame_2d)
    H, W = arr.shape
    if clock_mask is not None and clock_mask.shape == arr.shape and np.any(clock_mask):
        arr = _mask_clock_to_bg(arr, clock_mask)

    eff_w = potential_weights if potential_weights is not None else distilled_weights
    r4_align = _r4_flag("DS_R4_ALIGN")
    cleared_cols_init: Tuple[int, ...] = (
        tuple(sorted(int(c) for c in goal_invariants.get("cleared_colors", [])))
        if goal_invariants is not None
        else ()
    )
    align_cache_key: Optional[Tuple[Any, ...]] = None
    if spatial_precision_map is None and (
        goal_invariants is None or set(goal_invariants.keys()).issubset({"cleared_colors"})
    ):
        init_hash_k = ""
        if initial_frame_2d is not None:
            init_tmp = _frame_to_2d_numpy(initial_frame_2d)
            if clock_mask is not None and clock_mask.shape == init_tmp.shape and np.any(clock_mask):
                init_tmp = _mask_clock_to_bg(init_tmp, clock_mask)
            init_hash_k = _blake2b_grid(init_tmp)
        align_cache_key = (
            _blake2b_grid(arr),
            init_hash_k,
            tuple(round(float(x), 4) for x in eff_w) if eff_w is not None else (),
            cleared_cols_init,
            bool(r4_align),
        )
        cached_align = _TARGET_ALIGNMENT_CACHE.get(align_cache_key)
        if cached_align is not None:
            return dict(cached_align)

    vals, counts = np.unique(arr, return_counts=True)
    bg_mode = int(vals[int(np.argmax(counts))])
    fg_comps = _connected_components_2d(arr, connectivity=4, same_color=True, ignore_val=bg_mode)

    prec_map: Optional[np.ndarray] = None
    if spatial_precision_map is not None:
        pm = np.asarray(spatial_precision_map, dtype=np.float32)
        if pm.shape == (H, W):
            prec_map = np.clip(pm, 0.1, 5.0)

    # 1. Dual-Panel Kronecker, Spaced Lattice & Factored Sub-Panel Homomorphism Energy `E_hom` (Phi_1)
    hom_defects: List[float] = []
    defect_loci: List[Tuple[int, int]] = []
    by_bbox: Dict[Tuple[int, int], List[Dict[str, Any]]] = {}
    for c in fg_comps:
        if 2 <= int(c["area"]) <= 128 and float(c["fill_ratio"]) >= 0.45:
            by_bbox.setdefault((int(c["h"]), int(c["w"])), []).append(c)

    lattice_groups = [(sz, comps) for sz, comps in by_bbox.items() if len(comps) >= 4]
    lattice_groups.sort(key=lambda item: (item[0][0] * item[0][1], len(item[1])), reverse=True)

    if len(lattice_groups) >= 2:
        (bh_p, bw_p), play_tiles = lattice_groups[0]
        (bh_r, bw_r), ref_tiles = lattice_groups[1]
        if abs(len(play_tiles) - len(ref_tiles)) <= 3:
            med_y = float(np.median([t["centroid_y"] for t in play_tiles]))
            med_x = float(np.median([t["centroid_x"] for t in play_tiles]))
            rad_thr = 3.5 * float(max(bh_p, bw_p))
            in_cluster = [
                t
                for t in play_tiles
                if max(abs(float(t["centroid_y"]) - med_y), abs(float(t["centroid_x"]) - med_x)) <= rad_thr
            ]
            out_cluster = [
                t
                for t in play_tiles
                if max(abs(float(t["centroid_y"]) - med_y), abs(float(t["centroid_x"]) - med_x)) > rad_thr
            ]
            if out_cluster:
                out_dists = [
                    (abs(float(t["centroid_y"]) - med_y) + abs(float(t["centroid_x"]) - med_x))
                    / float(H + W)
                    for t in out_cluster
                ]
                hom_defects.append(float(np.mean(out_dists)))
                for t in out_cluster:
                    defect_loci.append((int(t["medoid_x"]), int(t["medoid_y"])))

            p_sorted = sorted(
                in_cluster if len(in_cluster) == len(ref_tiles) else play_tiles,
                key=lambda t: (int(round(t["centroid_y"] / max(1, bh_p))), int(round(t["centroid_x"] / max(1, bw_p)))),
            )
            r_sorted = sorted(
                ref_tiles,
                key=lambda t: (int(round(t["centroid_y"] / max(1, bh_r))), int(round(t["centroid_x"] / max(1, bw_r)))),
            )
            n_cmp = min(len(p_sorted), len(r_sorted))
            if n_cmp >= 4:
                mismatches = 0.0
                w_total = 0.0
                for k_i in range(n_cmp):
                    pt, rt = p_sorted[k_i], r_sorted[k_i]
                    px, py = int(pt["medoid_x"]), int(pt["medoid_y"])
                    w_k = (
                        1.0 + 1e-4 * (float(prec_map[py, px]) - 1.0)
                        if prec_map is not None
                        else 1.0
                    )
                    w_total += w_k
                    if int(pt["color"]) != int(rt["color"]):
                        mismatches += w_k
                        defect_loci.append((px, py))
                hom_defects.append(float(mismatches / max(1e-6, w_total)))
    elif len(lattice_groups) == 1:
        (bh_p, bw_p), tiles = lattice_groups[0]
        if len(tiles) >= 8 and len(tiles) % 2 == 0:
            ys = [float(t["centroid_y"]) for t in tiles]
            xs = [float(t["centroid_x"]) for t in tiles]
            split_y = (max(ys) - min(ys)) >= (max(xs) - min(xs))
            if split_y:
                mid = 0.5 * (max(ys) + min(ys))
                g1 = [t for t in tiles if float(t["centroid_y"]) < mid]
                g2 = [t for t in tiles if float(t["centroid_y"]) >= mid]
            else:
                mid = 0.5 * (max(xs) + min(xs))
                g1 = [t for t in tiles if float(t["centroid_x"]) < mid]
                g2 = [t for t in tiles if float(t["centroid_x"]) >= mid]
            if len(g1) == len(g2) and len(g1) >= 4:
                g1_s = sorted(
                    g1,
                    key=lambda t: (
                        int(round(t["centroid_y"] / max(1, bh_p))),
                        int(round(t["centroid_x"] / max(1, bw_p))),
                    ),
                )
                g2_dir = sorted(
                    g2,
                    key=lambda t: (
                        int(round(t["centroid_y"] / max(1, bh_p))),
                        int(round(t["centroid_x"] / max(1, bw_p))),
                    ),
                )
                g2_mir = sorted(
                    g2,
                    key=lambda t: (
                        (-int(round(t["centroid_y"] / max(1, bh_p))) if split_y else int(round(t["centroid_y"] / max(1, bh_p)))),
                        (int(round(t["centroid_x"] / max(1, bw_p))) if split_y else -int(round(t["centroid_x"] / max(1, bw_p)))),
                    ),
                )
                mism_dir = sum(1 for a, b in zip(g1_s, g2_dir) if int(a["color"]) != int(b["color"]))
                mism_mir = (
                    sum(1 for a, b in zip(g1_s, g2_mir) if int(a["color"]) != int(b["color"]))
                    if r4_align
                    else mism_dir + 1
                )
                g2_best = g2_mir if mism_mir < mism_dir else g2_dir
                mism = min(mism_dir, mism_mir)
                hom_defects.append(float(mism) / float(len(g1_s)))
                for a, b in zip(g1_s, g2_best):
                    if int(a["color"]) != int(b["color"]):
                        defect_loci.append((int(b["medoid_x"]), int(b["medoid_y"])))

    # Factored Per-Slot Sub-Panel Template Matching (for Kronecker & multi-panel boards)
    if not hom_defects:
        panel_comps = [
            c
            for c in _connected_components_2d(arr, connectivity=8, same_color=False, ignore_val=bg_mode)
            if c["h"] >= 3 and c["w"] >= 3 and c["area"] >= 9
        ]
        for i_p in range(len(panel_comps)):
            for j_p in range(i_p + 1, len(panel_comps)):
                p_a, p_b = panel_comps[i_p], panel_comps[j_p]
                if p_a["area"] >= p_b["area"]:
                    p_play, p_ref = p_a, p_b
                else:
                    p_play, p_ref = p_b, p_a
                hp, wp = int(p_play["h"]), int(p_play["w"])
                hr, wr = int(p_ref["h"]), int(p_ref["w"])
                if hp >= hr and wp >= wr and hp % hr == 0 and wp % wr == 0:
                    ky, kx = hp // hr, wp // wr
                    if 1 <= ky <= 4 and 1 <= kx <= 4:
                        ref_sub = arr[p_ref["r0"] : p_ref["r1"], p_ref["c0"] : p_ref["c1"]]
                        play_sub = arr[p_play["r0"] : p_play["r1"], p_play["c0"] : p_play["c1"]]
                        if ky > 1 or kx > 1:
                            ref_kron = np.repeat(np.repeat(ref_sub, ky, axis=0), kx, axis=1)
                            m_ratio = float(np.mean(play_sub != ref_kron))
                            ref_cmp_base = ref_sub
                        elif r4_align and hr >= 6 and wr >= 6:
                            ref_cands_d4 = (ref_sub, np.fliplr(ref_sub), np.flipud(ref_sub))
                            ref_cmp_base = min(ref_cands_d4, key=lambda rc: float(np.mean(play_sub != rc)))
                            m_ratio = float(np.mean(play_sub != ref_cmp_base))
                        else:
                            ref_cmp_base = ref_sub
                            m_ratio = float(np.mean(play_sub != ref_sub))
                        max_m = 1.0 if ((ky > 1 or kx > 1) and hr >= 4 and wr >= 4) else 0.65
                        if 0.0 <= m_ratio <= max_m:
                            hom_defects.append(m_ratio)
                            if m_ratio > 0.0:
                                for rr in range(hr):
                                    for cc_i in range(wr):
                                        blk = play_sub[rr * ky : (rr + 1) * ky, cc_i * kx : (cc_i + 1) * kx]
                                        if int(np.sum(blk != int(ref_cmp_base[rr, cc_i]))) > (ky * kx) // 2:
                                            dy = int(p_play["r0"] + rr * ky + ky // 2)
                                            dx = int(p_play["c0"] + cc_i * kx + kx // 2)
                                            defect_loci.append((dx, dy))

    e_hom = float(np.mean(hom_defects)) if hom_defects else 0.0

    # 2. Marginal Wasserstein-1 & Bracketed Slot Alignment Energy `E_marginal` (Phi_2)
    w1_info = compute_marginal_wasserstein1_distance(
        arr, initial_frame_2d=initial_frame_2d, clock_mask=None, precomputed_comps=fg_comps
    )
    e_marginal = float(w1_info["wasserstein1_distance"])

    # 3. Topological & Dihedral Symmetry Defect `1.0 - Phi_topo` (Phi_3)
    phi_topo = compute_topological_symmetry_potential(arr, clock_mask=None)
    topo_defect = float(np.clip(1.0 - max(0.0, phi_topo), 0.0, 1.0))

    # 4. SMiRL / Solomonoff Minority-Color Mass Annihilation & Entropy Reduction `H_MDL` (Phi_4)
    e_mdl = 0.0
    has_mdl_signal = False
    cleared_cols: Set[int] = (
        set(int(c) for c in goal_invariants.get("cleared_colors", []))
        if goal_invariants is not None
        else set()
    )
    init_arr: Optional[np.ndarray] = None
    if initial_frame_2d is not None:
        init_arr = _frame_to_2d_numpy(initial_frame_2d)
        if clock_mask is not None and clock_mask.shape == init_arr.shape and np.any(clock_mask):
            init_arr = _mask_clock_to_bg(init_arr, clock_mask)
        init_cnts = np.bincount(init_arr.reshape(-1), minlength=16)
        cur_cnts = np.bincount(arr.reshape(-1), minlength=16)
        mdl_ratios: List[float] = []
        minority_cap = max(8, (H * W) // 64)
        for c_id in range(16):
            if c_id == bg_mode:
                continue
            n0 = int(init_cnts[c_id])
            nt = int(cur_cnts[c_id])
            if c_id in cleared_cols and 0 < n0 and (not r4_align or n0 <= max(256, (H * W) // 8)):
                mdl_ratios.append(float(np.clip(float(nt) / float(n0), 0.0, 1.0)))
                has_mdl_signal = True
            elif 2 <= n0 <= minority_cap and 0 <= nt < n0:
                # Dissipative collection/annihilation of a minority target color
                mdl_ratios.append(float(nt) / float(n0))
                has_mdl_signal = True
        if mdl_ratios:
            e_mdl = float(np.mean(mdl_ratios))

    # 5. Geodesic Navigation & Solid-to-Hollow Receptor Docking Energy `E_nav` (Phi_5)
    e_nav = 0.0
    has_nav_signal = False
    docking_dists: List[float] = []
    by_col_comps: Dict[int, List[Dict[str, Any]]] = {}
    for c in fg_comps:
        by_col_comps.setdefault(int(c["color"]), []).append(c)

    # 5a. Topological Cavity Containment: Same-color solid component docking into a hollow receptor cavity
    for col, c_list in by_col_comps.items():
        if len(c_list) < 2:
            continue
        solids = [
            c
            for c in c_list
            if int(c["area"]) >= 4 and float(c["fill_ratio"]) >= 0.80 and int(c["h"]) >= 2 and int(c["w"]) >= 2
        ]
        receptors = [
            c
            for c in c_list
            if int(c["area"]) >= 8 and float(c["fill_ratio"]) <= 0.68 and int(c["h"]) >= 3 and int(c["w"]) >= 3
        ]
        if solids and receptors:
            for s_comp in solids:
                sh_s, sw_s, s_area = int(s_comp["h"]), int(s_comp["w"]), int(s_comp["area"])
                valid_recs = [
                    r_comp
                    for r_comp in receptors
                    if int(r_comp["h"]) >= sh_s
                    and int(r_comp["w"]) >= sw_s
                    and (int(r_comp["h"]) * int(r_comp["w"]) - int(r_comp["area"])) >= s_area
                    and max(int(r_comp["h"]), int(r_comp["w"])) <= max(12, min(H, W) // 3)
                ]
                if valid_recs:
                    d_min = min(
                        (
                            abs(float(s_comp["centroid_y"]) - float(r_comp["centroid_y"]))
                            + abs(float(s_comp["centroid_x"]) - float(r_comp["centroid_x"]))
                        )
                        / float(H + W)
                        for r_comp in valid_recs
                    )
                    docking_dists.append(float(d_min))

    if docking_dists:
        e_nav = float(np.mean(docking_dists))
        has_nav_signal = True
    elif init_arr is not None:
        diff_mask = arr != init_arr
        diff_n = int(np.sum(diff_mask))
        if 2 <= diff_n <= max(32, (H * W) // 32):
            av_mask = diff_mask & (arr != bg_mode)
            if np.any(av_mask):
                ars, acs = np.where(av_mask)
                av_cols = set(int(c) for c in np.unique(arr[av_mask]))
                av_comps = _connected_components_2d(
                    av_mask.astype(np.int32), connectivity=8, same_color=True, ignore_val=0
                )
                if r4_align and 2 <= len(av_comps) <= 4:
                    av_centers = [(float(ac["centroid_y"]), float(ac["centroid_x"])) for ac in av_comps]
                else:
                    av_centers = [(float(ars.mean()), float(acs.mean()))]
                av_dists: List[float] = []
                for ay_i, ax_i in av_centers:
                    beacons = [
                        c
                        for c in fg_comps
                        if 4 <= int(c["area"]) <= max(16, (H * W) // 64)
                        and (int(c["color"]) not in av_cols or float(c["fill_ratio"]) < 0.70)
                        and max(abs(float(c["centroid_y"]) - ay_i), abs(float(c["centroid_x"]) - ax_i)) > 3.0
                    ]
                    if beacons:
                        av_dists.append(
                            min(
                                (abs(float(b["centroid_y"]) - ay_i) + abs(float(b["centroid_x"]) - ax_i))
                                / float(H + W)
                                for b in beacons
                            )
                        )
                if av_dists:
                    e_nav = float(np.mean(av_dists))
                    has_nav_signal = True

    phi_vector = [
        float(e_hom),
        float(e_marginal),
        float(topo_defect),
        float(e_mdl),
        float(e_nav),
    ]

    # Combine active energy channels with precision weights `w in Delta^4`
    if potential_weights is None and distilled_weights is not None:
        potential_weights = distilled_weights
    if potential_weights is not None and len(potential_weights) == 5:
        w_vec = [max(0.02, float(x)) for x in potential_weights]
    elif goal_invariants is not None and "weights" in goal_invariants and len(goal_invariants["weights"]) == 5:
        w_vec = [max(0.02, float(x)) for x in goal_invariants["weights"]]
    else:
        w_vec = [0.45, 0.45, 0.20, 0.35, 0.30]

    active_terms: List[Tuple[float, float]] = [(w_vec[2], topo_defect)]
    if hom_defects:
        active_terms.append((w_vec[0], e_hom))
    if w1_info["tracked_color_pairs"] > 0 or w1_info["bracket_slots_count"] > 0:
        active_terms.append((w_vec[1], e_marginal))
    if has_mdl_signal:
        active_terms.append((w_vec[3], e_mdl))
    if has_nav_signal or e_nav > 0.0:
        active_terms.append((w_vec[4], e_nav))

    w_sum = sum(w for w, _ in active_terms)
    target_energy = float(sum(w * val for w, val in active_terms) / max(1e-6, w_sum))
    alignment_potential = float(1.0 - target_energy)

    res_align = {
        "target_energy": round(target_energy, 6),
        "alignment_potential": round(alignment_potential, 6),
        "homomorphism_energy": round(e_hom, 6),
        "marginal_energy": round(e_marginal, 6),
        "navigation_energy": round(e_nav, 6),
        "entropy_annihilation_energy": round(e_mdl, 6),
        "topological_defect": round(topo_defect, 6),
        "phi_vector": [round(x, 6) for x in phi_vector],
        "invariant_basis": np.asarray(phi_vector, dtype=np.float32),
        "wasserstein1_distance": round(float(w1_info["wasserstein1_distance"]), 6),
        "tracked_color_pairs": int(w1_info["tracked_color_pairs"]),
        "bracket_slots_count": int(w1_info["bracket_slots_count"]),
        "defect_loci": defect_loci[:16],
    }
    if align_cache_key is not None:
        if len(_TARGET_ALIGNMENT_CACHE) >= 16384:
            _TARGET_ALIGNMENT_CACHE.pop(next(iter(_TARGET_ALIGNMENT_CACHE)), None)
        _TARGET_ALIGNMENT_CACHE[align_cache_key] = res_align
    return dict(res_align)


class CrossLevelGoalInvariantDistiller:
    """
    Pillar 2: Cross-Level Goal Invariant Distillation (`Phi_win` Induction on Level-Up)
    via Maximum-Entropy / Fisher-Rao Natural-Gradient Inverse Teleology (Ziebart et al., 2008;
    Baker, Saxe & Tenenbaum, 2009).

    Evaluates the 5D dimensionless mathematical invariant basis:
        Phi(S) = [Phi_1(S), Phi_2(S), Phi_3(S), Phi_4(S), Phi_5(S)]^T in [0, 1]^5
    on initial frame `S_0^(L)` and pre-reset winning terminal frame `hat_S_T^(L) = P_{H_nope}(F_win^(L))`,
    and updates the simplex precision weights `w^(L+1) in Delta^4` via the Fisher-Rao natural-gradient
    Boltzmann mirror-descent rule:
        w_k^(L+1) propto w_k^(L) * exp(-beta * clip((Phi_k(hat_S_T^(L)) - Phi_k(S_0^(L))) / (sigma_k + 0.03), -3, 3))
    with Laplace floor smoothing (`alpha_floor = 0.05`, `beta = 1.35`).
    """

    ARCHETYPE_NAMES: Tuple[str, ...] = (
        "G0:SHEAF_HOMOMORPHISM",
        "G1:OPTIMAL_TRANSPORT",
        "G2:DIHEDRAL_SYMMETRY",
        "G3:ENTROPY_ANNIHILATION",
        "G4:GEODESIC_DOCKING",
    )

    def __init__(self, beta: float = 1.35, alpha_floor: float = 0.05):
        self.beta = float(beta)
        self.alpha_floor = float(alpha_floor)
        self.reset()

    def reset(self) -> None:
        self.weights: np.ndarray = np.array([0.25, 0.25, 0.15, 0.15, 0.20], dtype=np.float64)
        self.cleared_colors: Set[int] = set()
        self.winning_action_types: Dict[int, int] = Counter()
        self.winning_d4_signatures: Set[Tuple[str, int, int, int]] = set()
        self.levels_distilled: int = 0
        self.last_delta_phi: np.ndarray = np.zeros(5, dtype=np.float64)

    def get_invariants_dict(self) -> Dict[str, Any]:
        return {
            "weights": [float(x) for x in self.weights],
            "cleared_colors": sorted(self.cleared_colors),
            "winning_action_types": dict(self.winning_action_types),
            "winning_d4_signatures": list(self.winning_d4_signatures),
            "levels_distilled": int(self.levels_distilled),
        }

    def apply_system2_compiled_weights(self, w_compiled: Sequence[float], blend: float = 0.25) -> np.ndarray:
        """Blends Left-Hemisphere Gemma 4 compiled subgoal precision weights into `self.weights`."""
        arr_w = np.asarray(w_compiled, dtype=np.float64).reshape(-1)
        if arr_w.size != 5 or not np.all(np.isfinite(arr_w)):
            return self.weights.copy()
        arr_w = np.maximum(arr_w, 0.0)
        s = float(arr_w.sum())
        if s <= 1e-8:
            return self.weights.copy()
        arr_w = arr_w / s
        eff_b = float(np.clip(blend, 0.05, 0.60))
        mixed = (1.0 - eff_b) * self.weights + eff_b * arr_w
        mixed = (1.0 - 5.0 * self.alpha_floor) * mixed + self.alpha_floor
        self.weights = mixed / float(mixed.sum())
        return self.weights.copy()

    def score_transition_gain(
        self,
        prev_frame_2d: np.ndarray,
        next_frame_2d: np.ndarray,
        initial_frame_2d: Optional[np.ndarray] = None,
        clock_mask: Optional[np.ndarray] = None,
    ) -> float:
        """Evaluates `E_target(prev; w) - E_target(next; w)` under the distilled precision weights."""
        inv_ctx = self.get_invariants_dict()
        e_prev = float(
            compute_canvas_target_alignment(
                prev_frame_2d,
                initial_frame_2d=initial_frame_2d,
                clock_mask=clock_mask,
                potential_weights=self.weights,
                goal_invariants=inv_ctx,
            )["target_energy"]
        )
        e_next = float(
            compute_canvas_target_alignment(
                next_frame_2d,
                initial_frame_2d=initial_frame_2d,
                clock_mask=clock_mask,
                potential_weights=self.weights,
                goal_invariants=inv_ctx,
            )["target_energy"]
        )
        return float(e_prev - e_next)

    def distill_level_win(
        self,
        initial_frame_2d: np.ndarray,
        pre_win_frame_2d: Optional[np.ndarray] = None,
        win_frame_2d: Optional[np.ndarray] = None,
        winning_action_key: Optional[ActionKey] = None,
        winning_candidate: Optional[Dict[str, Any]] = None,
        clock_mask: Optional[np.ndarray] = None,
        spatial_precision_map: Optional[np.ndarray] = None,
        level_idx: int = 0,
    ) -> Dict[str, Any]:
        """
        Induces cross-level goal invariants from a completed level's initial frame `S_0^(L)`
        and ground-truth winning frame `F_win^(L)`.
        """
        if win_frame_2d is None:
            # 2-arg call: `(win_frame_2d, initial_frame_2d)`
            if pre_win_frame_2d is not None:
                s_win = _frame_to_2d_numpy(initial_frame_2d)
                s0 = _frame_to_2d_numpy(pre_win_frame_2d)
            else:
                s0 = _frame_to_2d_numpy(initial_frame_2d)
                s_win = s0.copy()
        else:
            s0 = _frame_to_2d_numpy(initial_frame_2d)
            s_win = _frame_to_2d_numpy(win_frame_2d)
        if clock_mask is not None and clock_mask.shape == s0.shape and np.any(clock_mask):
            s0 = _mask_clock_to_bg(s0, clock_mask)
            s_win = _mask_clock_to_bg(s_win, clock_mask)

        # Detect minority foreground colors that were cleared/annihilated (>= 50% reduction)
        vals, cnts = np.unique(s0, return_counts=True)
        bg_c = int(vals[int(np.argmax(cnts))])
        c0_hist = np.bincount(s0.reshape(-1), minlength=16)
        cwin_hist = np.bincount(s_win.reshape(-1), minlength=16)
        for c_id in range(16):
            if c_id == bg_c:
                continue
            n_init = int(c0_hist[c_id])
            n_final = int(cwin_hist[c_id])
            if 2 <= n_init <= 256 and n_final <= n_init // 2:
                self.cleared_colors.add(int(c_id))

        inv_ctx = self.get_invariants_dict()
        al_0 = compute_canvas_target_alignment(
            s0,
            initial_frame_2d=s0,
            clock_mask=None,
            spatial_precision_map=spatial_precision_map,
            goal_invariants=inv_ctx,
        )
        al_win = compute_canvas_target_alignment(
            s_win,
            initial_frame_2d=s0,
            clock_mask=None,
            spatial_precision_map=spatial_precision_map,
            goal_invariants=inv_ctx,
        )
        phi_0 = np.asarray(al_0["phi_vector"], dtype=np.float64)
        phi_win = np.asarray(al_win["phi_vector"], dtype=np.float64)
        if self.cleared_colors:
            # At s0, remaining fraction of cleared_colors is 1.0
            phi_0[3] = 1.0

        delta_phi = phi_win - phi_0
        self.last_delta_phi = delta_phi.copy()
        sigma = np.maximum(np.abs(phi_0), 0.15)
        z_adv = np.clip(delta_phi / (sigma + 0.03), -3.0, 3.0)

        raw_w = self.weights * np.exp(-self.beta * z_adv)
        if float(raw_w.sum()) > 1e-9:
            raw_w = raw_w / float(raw_w.sum())
        else:
            raw_w = np.full(5, 0.20, dtype=np.float64)
        smoothed = (1.0 - 5.0 * self.alpha_floor) * raw_w + self.alpha_floor
        self.weights = smoothed / float(smoothed.sum())
        self.levels_distilled += 1

        if winning_action_key is not None:
            act_id = (
                int(winning_action_key[0])
                if isinstance(winning_action_key, tuple)
                else int(winning_action_key)
            )
            self.winning_action_types[act_id] += 1

        if winning_candidate is not None:
            bbox_v = winning_candidate.get("bbox", (1, 1))
            bh = int(bbox_v[0]) if isinstance(bbox_v, (tuple, list)) and len(bbox_v) >= 2 else 1
            bw = int(bbox_v[1]) if isinstance(bbox_v, (tuple, list)) and len(bbox_v) >= 2 else 1
            area = int(winning_candidate.get("area", bh * bw))
            k_str = str(winning_candidate.get("kind", "cc_object"))
            d4_sig = (
                "cc_lattice" if k_str == "homomorphism_defect" else k_str,
                min(bh, bw),
                max(bh, bw),
                int(round(math.log2(max(1, area)))),
            )
            self.winning_d4_signatures.add(d4_sig)

        return {
            "level_idx": int(level_idx),
            "levels_distilled": int(self.levels_distilled),
            "phi_initial": [round(float(x), 6) for x in phi_0],
            "phi_win": [round(float(x), 6) for x in phi_win],
            "delta_phi": [round(float(x), 6) for x in delta_phi],
            "updated_weights": [round(float(x), 6) for x in self.weights],
            "weights": [round(float(x), 6) for x in self.weights],
            "cleared_colors": sorted(self.cleared_colors),
            "dominant_archetype": self.ARCHETYPE_NAMES[int(np.argmax(self.weights))],
        }
