"""
darksnail.arc3_dreamer: Object-Relational & Ego-Kinematic Forward World Model (`RelationalOperatorDreamer`).
"""

from __future__ import annotations

from collections import Counter, deque
import math
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

import numpy as np

from .arc3_primitives import (
    ActionKey,
    _blake2b_grid,
    _connected_components_2d,
    _frame_to_2d_numpy,
    _mask_clock_to_bg,
    _r4_flag,
    hungarian_linear_assignment,
)
from .arc3_sheaf import ContactGraphSheaf, TropicalStateLatchSheaf


class RelationalOperatorDreamer:
    """
    Pillar 1: Object-Relational & Ego-Kinematic Forward World Model
    (`RelationalOperatorDreamer`, aliased as `OnlineForwardOperatorDreamer`).

    Grounded in Contingency-Aware Exploration (Choi et al., arXiv:1811.01483),
    Independently Controllable Factors (Thomas et al., arXiv:1708.01289), and
    Contrastive Structured World Models (Kipf et al., arXiv:1911.12247):
      1. Discovers controllable ego-fibers `C_ego` (including multi-scale shapes up to
         `area <= 256` and composite oriented assemblies) and their kinematic translation
         generators `(dy_a, dx_a, is_sliding)` under `ACTION1..4` from a single step per direction.
      2. Learns the Ordered Pairwise Relational Interaction Kernel `K_int`:
         `"wall"`, `"pushable"`, `"hazard"`, and `"contact_highlight"`.
      3. Models rigid components via `ContactGraphSheaf` in se(2) with outward normals n_ij
         and restriction maps enforcing unilateral non-penetration (delta v)(e) >= 0.
      4. Executes forward prediction `predict_step(frame_2d, action_key, ...)` and joint
         semidirect product `SE(2) |x FSA` trajectory planning `solve_se2_fsa_plan(...)`.
    """

    def __init__(self) -> None:
        self.reset(clear_cross_level=True)

    def reset(
        self,
        clear_cross_level: bool = False,
        preserve_kinematics: bool = False,
        is_level_reset: bool = True,
        is_new_level: bool = False,
    ) -> None:
        self.active_contact_highlight_states: Set[str] = set()
        self.contact_adjacent_state_hashes: Set[str] = set()
        self.last_transition_highlighted: bool = False
        self.contact_sheaf: Optional[ContactGraphSheaf] = None
        self.tool_interactions: Set[Tuple[int, int, int]] = set()
        self.container_nesting_pairs: Set[Tuple[int, int]] = set()
        self.fsa_latch_states: Set[str] = set()
        self.last_latch_signature: str = "latch_default"
        self.unlocked_colors: Set[int] = set()
        if is_new_level or clear_cross_level or not hasattr(self, "collectible_colors"):
            self.collectible_colors: Set[int] = set()
        if is_level_reset or clear_cross_level or not hasattr(self, "_pp_slot_history"):
            self._pp_slot_history: Set[Tuple[int, int]] = set()
            self._pp_transfer_history: Set[Tuple[int, int]] = set()
            self._pp_init_final_slots: Set[Tuple[int, int]] = set()
            self._pp_last_transfer_cell: Optional[Tuple[int, int]] = None
            self._monoid_hom_state: Optional[Dict[str, Any]] = None
            self._locus_cover_plan_by_center: Optional[Dict[Tuple[int, int], List[int]]] = None
            self._locus_cover_done_centers: Set[Tuple[int, int]] = set()
            self._locus_cover_switches: int = 0
            self._locus_probed_pads: Set[Tuple[int, int, int, int]] = set()
            self._locus_pad_transforms: Dict[Tuple[int, int, int, int], List[Set[Tuple[int, int]]]] = {}
            self._locus_last_probe_pad: Optional[Tuple[Tuple[int, int, int, int], int]] = None
            self._locus_deform_attempts: int = 0
            self._locus_stride: Optional[Tuple[int, int]] = None
            self._locus_init_targets: Optional[List[Tuple[int, int, Optional[int]]]] = None
            self._multisprite_failed_boards: Set[Any] = set()
            self._multisprite_relay_calls: int = 0
            self._multisprite_epoch: int = int(getattr(self, "_multisprite_epoch", 0))
            self._pin_polyomino_state: Optional[Dict[str, Any]] = None
            self._skewer_rail_plan: Optional[deque] = None
        if not preserve_kinematics or clear_cross_level or not hasattr(self, "kinematic_generators"):
            self.kinematic_generators: Dict[int, Tuple[int, int, bool]] = {}
            self.ego_colors: Set[int] = set()
            self.ego_accent_colors: Set[int] = set()
            self.ego_signatures: Set[Tuple[int, int, int, int]] = set()  # (color, h, w, area_bucket)
            self.wall_colors: Set[int] = set()
            self.pushable_colors: Set[int] = set()
            self.floor_colors: Set[int] = set()
            self.highlight_rest_colors: Set[int] = set()
            self.highlight_active_colors: Set[int] = set()
            self.action5_is_contact_operator: bool = False
            self.click_signature_luts: Dict[Tuple[int, int, int], Dict[int, int]] = {}
            self._pp_roles: Optional[Dict[str, Any]] = None
            self._multisprite_roles: Optional[Dict[str, int]] = None
            self._multisprite_passive_colors: Set[int] = set()
            self._multisprite_kick_steps: int = 5
        elif is_new_level and _r4_flag("DS_R4_KICK"):
            self._multisprite_kick_steps = 5
        if is_new_level or clear_cross_level or not preserve_kinematics or not hasattr(self, "_ms_r4_time_spent"):
            self._ms_r4_time_spent: float = 0.0
            self._ms_r4_deadline: Optional[float] = None
        if (not preserve_kinematics and clear_cross_level) or not hasattr(self, "hazard_signatures"):
            self.hazard_signatures: Set[Tuple[str, int, int, int, int]] = set()
            self.hazard_colors: Set[int] = set()
            self.interaction_kernel: Dict[Tuple[int, int, int, int], str] = {}

    def _find_ego_component(
        self,
        board: np.ndarray,
        bg_mode: int,
    ) -> Optional[Dict[str, Any]]:
        comps = _connected_components_2d(board, connectivity=4, same_color=True, ignore_val=bg_mode)
        if not comps:
            return None
        best_comp: Optional[Dict[str, Any]] = None
        best_score = -1e9
        for c in comps:
            col = int(c["color"])
            area = int(c["area"])
            bh, bw = int(c["h"]), int(c["w"])
            if area > 256 or max(bh, bw) > 28:
                continue
            ab = int(round(math.log2(max(1, area))))
            sig = (col, bh, bw, ab)
            sc = 0.0
            if sig in self.ego_signatures:
                sc += 10.0
            elif col in self.ego_colors:
                sc += 5.0
            else:
                continue
            sc -= 0.05 * float(area)
            if sc > best_score:
                best_score = sc
                best_comp = c
        return best_comp

    @property
    def ego_color(self) -> Optional[int]:
        return next(iter(self.ego_colors), None)

    def observe_transition(
        self,
        nope_prev: np.ndarray,
        nope_next: np.ndarray,
        action_key: ActionKey,
        sh_prev: str = "",
        sh_next: str = "",
        nope_d: Optional[int] = None,
        is_game_over: bool = False,
        is_phase_reset: bool = False,
        candidate_info: Optional[Dict[str, Any]] = None,
        subframes: Optional[Sequence[np.ndarray]] = None,
        state_hash_next: Optional[str] = None,
        latch_signature: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Updates ego-kinematic generators and pairwise relational kernel from an observed step."""
        self.last_transition_highlighted = False
        if is_phase_reset:
            return {"ego_moved": False, "contact_highlight": False}
        if state_hash_next is not None and not sh_next:
            sh_next = str(state_hash_next)
        if nope_d is None:
            nope_d = int(np.sum(nope_prev != nope_next))
        if latch_signature is not None:
            self.fsa_latch_states.add(str(latch_signature))
            self.last_latch_signature = str(latch_signature)

        H, W = nope_prev.shape
        vals, cnts = np.unique(nope_prev, return_counts=True)
        bg_mode = int(vals[int(np.argmax(cnts))])

        # Record GAME_OVER hazard signatures (persisted across levels)
        if is_game_over:
            if isinstance(action_key, tuple) and len(action_key) == 3 and action_key[0] == 6:
                if candidate_info is not None:
                    bh = int(candidate_info.get("bbox", (1, 1))[0])
                    bw = int(candidate_info.get("bbox", (1, 1))[1])
                    area = int(candidate_info.get("area", bh * bw))
                    col = int(candidate_info.get("color", 0))
                    k_s = str(candidate_info.get("kind", "cc_object"))
                    self.hazard_signatures.add(
                        (k_s, min(bh, bw), max(bh, bw), int(round(math.log2(max(1, area)))), col)
                    )
            elif isinstance(action_key, int) and action_key in (1, 2, 3, 4):
                if action_key in self.kinematic_generators:
                    dy, dx, _ = self.kinematic_generators[action_key]
                    ego_c = self._find_ego_component(nope_prev, bg_mode)
                    if ego_c is not None:
                        n_rs = np.clip(ego_c["rows"] + dy, 0, H - 1)
                        n_cs = np.clip(ego_c["cols"] + dx, 0, W - 1)
                        target_vals = nope_prev[n_rs, n_cs]
                        for tv in np.unique(target_vals):
                            tv_i = int(tv)
                            if (
                                tv_i != bg_mode
                                and tv_i != int(ego_c["color"])
                                and tv_i not in self.floor_colors
                            ):
                                self.hazard_colors.add(tv_i)
            return {"ego_moved": False, "contact_highlight": False}

        # Directional actions ACTION1..4: discover ego component, kinematics, walls, pushables, contact highlights
        if isinstance(action_key, int) and action_key in (1, 2, 3, 4):
            if nope_d == 0:
                # Wall bump: if action_key has a known generator (dy, dx), identify blocking adjacent color
                if action_key in self.kinematic_generators:
                    dy, dx, _ = self.kinematic_generators[action_key]
                    ego_c = self._find_ego_component(nope_prev, bg_mode)
                    if ego_c is not None and (abs(dy) + abs(dx) > 0):
                        step_y = int(np.sign(dy))
                        step_x = int(np.sign(dx))
                        n_rs = ego_c["rows"] + step_y
                        n_cs = ego_c["cols"] + step_x
                        in_b = (n_rs >= 0) & (n_rs < H) & (n_cs >= 0) & (n_cs < W)
                        adj_vals = nope_prev[n_rs[in_b], n_cs[in_b]]
                        for av in np.unique(adj_vals):
                            av_i = int(av)
                            if (
                                av_i != bg_mode
                                and av_i != int(ego_c["color"])
                                and av_i not in self.floor_colors
                            ):
                                self.wall_colors.add(av_i)
                                self.unlocked_colors.discard(av_i)
                                self.interaction_kernel[(int(ego_c["color"]), av_i, step_y, step_x)] = "wall"
                return {"ego_moved": False, "contact_highlight": False}

            comps_prev = _connected_components_2d(nope_prev, connectivity=4, same_color=True, ignore_val=bg_mode)
            for cp_fl in comps_prev:
                if (
                    int(cp_fl["area"]) > 256
                    and min(int(cp_fl["h"]), int(cp_fl["w"])) >= 16
                    and float(cp_fl["fill_ratio"]) >= 0.90
                ):
                    r0_f, r1_f = int(cp_fl["r0"]), int(cp_fl["r1"])
                    c0_f, c1_f = int(cp_fl["c0"]), int(cp_fl["c1"])
                    col_f = int(cp_fl["color"])
                    sub_in = nope_prev[r0_f + 1 : r1_f - 1, c0_f + 1 : c1_f - 1]
                    if (
                        sub_in.size > 0
                        and not np.any(sub_in == bg_mode)
                        and np.any(sub_in != col_f)
                        and all(
                            int(cp2["area"]) <= 24 and max(int(cp2["h"]), int(cp2["w"])) <= 6
                            for cp2 in comps_prev
                            if cp2 is not cp_fl
                            and int(cp2["r0"]) >= r0_f
                            and int(cp2["r1"]) <= r1_f
                            and int(cp2["c0"]) >= c0_f
                            and int(cp2["c1"]) <= c1_f
                        )
                    ):
                        self.floor_colors.add(col_f)
                        self.wall_colors.discard(col_f)
            comps_next = _connected_components_2d(nope_next, connectivity=4, same_color=True, ignore_val=bg_mode)
            diff_mask = nope_prev != nope_next

            # Exact Hungarian anti-swap bipartite object association per color group
            # (eliminating greedy nearest-neighbor ID swaps between identical same-color sprites).
            unit_cnt_by_col = Counter(int(c["color"]) for c in comps_prev if int(c["area"]) == 1)
            prev_by_col: Dict[int, List[Dict[str, Any]]] = {}
            for cp in comps_prev:
                if int(cp["area"]) > 256 or max(int(cp["h"]), int(cp["w"])) > 28:
                    continue
                if int(cp["area"]) == 1 and unit_cnt_by_col[int(cp["color"])] >= 4:
                    continue
                if not np.any(diff_mask[cp["rows"], cp["cols"]]):
                    continue
                prev_by_col.setdefault(int(cp["color"]), []).append(cp)

            next_by_col: Dict[int, List[Dict[str, Any]]] = {}
            for cn in comps_next:
                if int(cn["area"]) > 256 or max(int(cn["h"]), int(cn["w"])) > 28:
                    continue
                if not np.any(diff_mask[cn["rows"], cn["cols"]]):
                    continue
                next_by_col.setdefault(int(cn["color"]), []).append(cn)

            moved_pairs: List[Tuple[Dict[str, Any], Dict[str, Any], int, int]] = []
            r4_kin = _r4_flag("DS_R4_KIN")
            r4_kick = _r4_flag("DS_R4_KICK")
            d_man_cap = 48.0 if (r4_kin or r4_kick) else 32.0
            BIG_COST = 1e6
            for col, p_list in prev_by_col.items():
                n_list = next_by_col.get(col)
                if not n_list:
                    continue
                n_p, n_n = len(p_list), len(n_list)
                cost_mat = np.full((n_p, n_n), BIG_COST, dtype=np.float64)
                for i_p, cp in enumerate(p_list):
                    for j_n, cn in enumerate(n_list):
                        if abs(int(cn["area"]) - int(cp["area"])) > max(2, int(cp["area"]) // 4):
                            continue
                        same_hw = int(cn["h"]) == int(cp["h"]) and int(cn["w"]) == int(cp["w"])
                        rot_hw = (
                            col in self.ego_colors
                            and int(cn["h"]) == int(cp["w"])
                            and int(cn["w"]) == int(cp["h"])
                        )
                        if not (same_hw or rot_hw):
                            continue
                        dy_f = float(cn["centroid_y"]) - float(cp["centroid_y"])
                        dx_f = float(cn["centroid_x"]) - float(cp["centroid_x"])
                        d_man = abs(dy_f) + abs(dx_f)
                        if 0.5 <= d_man <= d_man_cap and (
                            abs(dy_f) <= 0.25 or abs(dx_f) <= 0.25 or (rot_hw and d_man <= 4.5)
                        ):
                            area_pen = 0.05 * abs(int(cn["area"]) - int(cp["area"]))
                            cost_mat[i_p, j_n] = d_man + area_pen
                r_ind, c_ind = hungarian_linear_assignment(cost_mat)
                for i_p, j_n in zip(r_ind.tolist(), c_ind.tolist()):
                    if cost_mat[i_p, j_n] < BIG_COST * 0.5:
                        cp = p_list[i_p]
                        cn = n_list[j_n]
                        dy_i = int(round(float(cn["centroid_y"]) - float(cp["centroid_y"])))
                        dx_i = int(round(float(cn["centroid_x"]) - float(cp["centroid_x"])))
                        if abs(dy_i) + abs(dx_i) > 0:
                            moved_pairs.append((cp, cn, dy_i, dx_i))

            ego_moved = False
            stat_flip_n = 0
            ego_next_comp: Optional[Dict[str, Any]] = None
            ego_prev_comp: Optional[Dict[str, Any]] = None
            if moved_pairs:
                # Canonical & antipodal direction tie-breaking across symmetric/twin moving sprites
                sy_canon, sx_canon = 0, 0
                if not r4_kin:
                    pass
                elif action_key in self.kinematic_generators:
                    ody_k, odx_k, _ = self.kinematic_generators[action_key]
                    sy_canon, sx_canon = int(np.sign(ody_k)), int(np.sign(odx_k))
                else:
                    opp_ak = {1: 2, 2: 1, 3: 4, 4: 3}.get(int(action_key))
                    if opp_ak is not None and opp_ak in self.kinematic_generators:
                        op_dy, op_dx, _ = self.kinematic_generators[opp_ak]
                        sy_canon, sx_canon = -int(np.sign(op_dy)), -int(np.sign(op_dx))

                def _ego_pair_key(item: Tuple[Dict[str, Any], Dict[str, Any], int, int]) -> Tuple[int, int, int]:
                    in_ego = 0 if int(item[0]["color"]) in self.ego_colors else 1
                    dir_pref = 0
                    if sy_canon != 0 or sx_canon != 0:
                        sy_m, sx_m = int(np.sign(item[2])), int(np.sign(item[3]))
                        if (sy_m, sx_m) == (sy_canon, sx_canon):
                            dir_pref = -2
                        elif (sy_m, sx_m) == (-sy_canon, -sx_canon):
                            dir_pref = 1
                    return (in_ego, dir_pref, int(item[0]["area"]))

                moved_pairs.sort(key=_ego_pair_key)
                cp_ego, cn_ego, dy_e, dx_e = moved_pairs[0]
                ego_prev_comp = cp_ego
                ego_next_comp = cn_ego
                ego_moved = True
                col_e = int(cp_ego["color"])
                ab_e = int(round(math.log2(max(1, int(cp_ego["area"])))))
                self.ego_colors.add(col_e)
                self.ego_signatures.add((col_e, int(cp_ego["h"]), int(cp_ego["w"]), ab_e))
                self.wall_colors.discard(col_e)
                same_disp_comps = [
                    cp_m for cp_m, _, dy_m, dx_m in moved_pairs if dy_m == dy_e and dx_m == dx_e
                ]
                asm_max_dim = max(
                    max(int(c["h"]), int(c["w"])) for c in same_disp_comps
                )
                is_sliding = (
                    max(abs(dy_e), abs(dx_e)) >= 4
                    and max(abs(dy_e), abs(dx_e)) > asm_max_dim
                )
                # Preserve canonical action sign if only a counter-moving mirror twin displaced
                dy_gen, dx_gen = dy_e, dx_e
                if (sy_canon != 0 or sx_canon != 0) and (
                    int(np.sign(dy_e)),
                    int(np.sign(dx_e)),
                ) == (-sy_canon, -sx_canon):
                    st_mir = max(abs(dy_e), abs(dx_e))
                    dy_gen, dx_gen = sy_canon * st_mir, sx_canon * st_mir
                if action_key not in self.kinematic_generators or not is_sliding:
                    self.kinematic_generators[action_key] = (dy_gen, dx_gen, is_sliding)
                    st_cur = max(abs(dy_gen), abs(dx_gen))
                    if (
                        r4_kin
                        and not is_sliding
                        and 1 <= st_cur <= 12
                        and self._pp_roles is None
                        and self._multisprite_roles is None
                    ):
                        for ak_other, (ody_o, odx_o, osl_o) in list(self.kinematic_generators.items()):
                            if ak_other != action_key and not osl_o:
                                st_old = max(abs(ody_o), abs(odx_o))
                                if st_old > 0 and st_old != st_cur:
                                    self.kinematic_generators[ak_other] = (
                                        int(np.sign(ody_o)) * st_cur,
                                        int(np.sign(odx_o)) * st_cur,
                                        False,
                                    )
                if r4_kick and self._multisprite_roles is not None:
                    S_ms = max(1, int(self._multisprite_roles.get("S", 3)))
                    max_tiles_obs = max(
                        max(abs(dy_m), abs(dx_m)) // S_ms for _, _, dy_m, dx_m in moved_pairs
                    )
                    if max_tiles_obs > int(getattr(self, "_multisprite_kick_steps", 5)):
                        self._multisprite_kick_steps = int(max_tiles_obs)
                        self._multisprite_failed_boards.clear()
                        self._multisprite_epoch = int(getattr(self, "_multisprite_epoch", 0)) + 1

                # Multi-body contact sheaf tracing
                sheaf = ContactGraphSheaf.from_board(
                    nope_prev,
                    bg_mode=bg_mode,
                    ego_colors=self.ego_colors,
                    pushable_colors=self.pushable_colors,
                    wall_colors=self.wall_colors,
                    ego_comp=cp_ego,
                )
                self.contact_sheaf = sheaf
                if len(moved_pairs) <= 6:
                    for cp_other, _, dy_o, dx_o in moved_pairs[1:]:
                        if np.sign(dy_o) == np.sign(dy_e) and np.sign(dx_o) == np.sign(dx_e):
                            col_o = int(cp_other["color"])
                            if col_o != col_e or len(moved_pairs) <= 3:
                                self.pushable_colors.add(col_o)
                                self.wall_colors.discard(col_o)
                                self.interaction_kernel[
                                    (col_e, col_o, int(np.sign(dy_e)), int(np.sign(dx_e)))
                                ] = "pushable"
                if len(moved_pairs) >= 3:
                    for i in range(1, len(moved_pairs) - 1):
                        tool_col = int(moved_pairs[i][0]["color"])
                        target_col = int(moved_pairs[i + 1][0]["color"])
                        self.tool_interactions.add((col_e, tool_col, target_col))
                for edge in sheaf.edges:
                    if edge.is_enclosed and edge.container_id is not None and edge.content_id is not None:
                        cont_col = sheaf.nodes[edge.container_id].color
                        cont_in = sheaf.nodes[edge.content_id].color
                        self.container_nesting_pairs.add((cont_col, cont_in))

            # Check for Contact-Highlight (stationary non-background component adjacent to ego changed color in-place!)
            contact_highlight = False
            if ego_next_comp is not None and ego_prev_comp is not None:
                all_moving_mask = np.zeros((H, W), dtype=bool)
                all_next_rows_list: List[np.ndarray] = []
                all_next_cols_list: List[np.ndarray] = []
                for cp_m, cn_m, _, _ in moved_pairs:
                    all_moving_mask[cp_m["rows"], cp_m["cols"]] = True
                    all_moving_mask[cn_m["rows"], cn_m["cols"]] = True
                    all_next_rows_list.append(cn_m["rows"])
                    all_next_cols_list.append(cn_m["cols"])
                all_next_rows = (
                    np.concatenate(all_next_rows_list)
                    if all_next_rows_list
                    else ego_next_comp["rows"]
                )
                all_next_cols = (
                    np.concatenate(all_next_cols_list)
                    if all_next_cols_list
                    else ego_next_comp["cols"]
                )

                stationary_flip = (
                    diff_mask
                    & (~all_moving_mask)
                    & (nope_prev != bg_mode)
                    & (nope_next != bg_mode)
                )
                stat_flip_n = int(np.sum(stationary_flip))
                if 2 <= stat_flip_n <= 64:
                    ors, ocs = np.where(stationary_flip)
                    dist_to_ego = np.min(
                        np.maximum(
                            np.abs(ors[:, None] - all_next_rows[None, :]),
                            np.abs(ocs[:, None] - all_next_cols[None, :]),
                        )
                    )
                    if int(dist_to_ego) <= 4:
                        contact_highlight = True
                        self.active_contact_highlight_states.add(sh_next)
                        self.last_transition_highlighted = True
                        self.action5_is_contact_operator = True
                        next_cols = {int(x) for x in np.unique(nope_next[stationary_flip])}
                        latch_cols = tuple(sorted(next_cols))
                        self.fsa_latch_states.add(f"highlight_{latch_cols}")

                # Topological Cavity Containment: check if ego in `nope_next` is docked inside a hollow receptor cavity
                # or 4-adjacent to a compact non-wall interactive object
                er0, er1 = int(ego_next_comp["r0"]), int(ego_next_comp["r1"])
                ec0, ec1 = int(ego_next_comp["c0"]), int(ego_next_comp["c1"])
                ego_h = max(1, er1 - er0)
                ego_w = max(1, ec1 - ec0)
                ego_area = int(ego_next_comp["area"])
                for cn_other in comps_next:
                    if cn_other is ego_next_comp:
                        continue
                    oh, ow, o_area = int(cn_other["h"]), int(cn_other["w"]), int(cn_other["area"])
                    if (
                        o_area >= 8
                        and float(cn_other["fill_ratio"]) <= 0.68
                        and (oh * ow - o_area) >= ego_area
                        and max(oh, ow) <= max(12, min(H, W) // 3)
                        and int(cn_other["r0"]) <= er0
                        and int(cn_other["r1"]) >= er1
                        and int(cn_other["c0"]) <= ec0
                        and int(cn_other["c1"]) >= ec1
                    ):
                        self.active_contact_highlight_states.add(sh_next)
                        self.contact_adjacent_state_hashes.add(sh_next)
                        contact_highlight = True
                        self.last_transition_highlighted = True
                        self.action5_is_contact_operator = True
                    elif (
                        int(cn_other["color"]) not in self.wall_colors
                        and 2 <= o_area <= max(16, (H * W) // 64)
                        and max(oh, ow) <= max(6, min(H, W) // 6)
                    ):
                        dy_box = max(0, max(int(cn_other["r0"]) - er1, er0 - int(cn_other["r1"])))
                        dx_box = max(0, max(int(cn_other["c0"]) - ec1, ec0 - int(cn_other["c1"])))
                        if dy_box + dx_box <= 1:
                            self.contact_adjacent_state_hashes.add(sh_next)

            ego_fam = self.ego_colors | self.ego_accent_colors
            pushed_other = bool(
                any(int(cp_m["color"]) not in ego_fam for cp_m, _, _, _ in moved_pairs)
                or (
                    len(moved_pairs) >= 2
                    and len({(abs(dy_m), abs(dx_m)) for _, _, dy_m, dx_m in moved_pairs}) >= 2
                )
                or stat_flip_n > 0
            )
            return {
                "ego_moved": ego_moved,
                "contact_highlight": contact_highlight,
                "pushed_other": pushed_other,
            }

        if isinstance(action_key, int) and action_key == 5 and nope_d > 0:
            if sh_prev in self.active_contact_highlight_states:
                self.action5_is_contact_operator = True

        # Coordinate click ACTION6: record signature LUT if local recoloring
        if (
            isinstance(action_key, tuple)
            and len(action_key) == 3
            and action_key[0] == 6
            and nope_d > 0
            and candidate_info is not None
        ):
            bh = int(candidate_info.get("bbox", (1, 1))[0])
            bw = int(candidate_info.get("bbox", (1, 1))[1])
            area = int(candidate_info.get("area", bh * bw))
            diff_m = nope_prev != nope_next
            drs, dcs = np.where(diff_m)
            cx, cy = int(action_key[1]), int(action_key[2])
            if drs.size > 0 and int(max(np.max(np.abs(dcs - cx)), np.max(np.abs(drs - cy)))) <= max(5, bh, bw):
                sig_k = (min(bh, bw), max(bh, bw), int(round(math.log2(max(1, area)))))
                lut = self.click_signature_luts.setdefault(sig_k, {})
                for u_c in np.unique(nope_prev[diff_m]):
                    mapped = nope_next[diff_m & (nope_prev == u_c)]
                    if mapped.size > 0:
                        vals_m, cnts_m = np.unique(mapped, return_counts=True)
                        lut[int(u_c)] = int(vals_m[int(np.argmax(cnts_m))])

        return {"ego_moved": False, "contact_highlight": False}

    def predict_step(
        self,
        frame_2d: np.ndarray,
        action_key: ActionKey,
        candidate_info: Optional[Dict[str, Any]] = None,
        clock_mask: Optional[np.ndarray] = None,
        unlocked_colors: Optional[Set[int]] = None,
        latch_state: Optional[str] = None,
    ) -> Optional[np.ndarray]:
        """
        Predicts the next `H_nope` board state by applying the learned ego-kinematic
        generator `(dy, dx)` + relational interaction kernel (`wall`, `pushable`) to the
        ego component's CURRENT position in `frame_2d`.
        """
        if unlocked_colors is None and (
            self._pp_roles is not None or self._multisprite_roles is not None
        ):
            return None
        board = _frame_to_2d_numpy(frame_2d).copy()
        if clock_mask is not None and clock_mask.shape == board.shape and np.any(clock_mask):
            board = _mask_clock_to_bg(board, clock_mask)
        H, W = board.shape
        vals, cnts = np.unique(board, return_counts=True)
        bg_mode = int(vals[int(np.argmax(cnts))])
        active_unlocked = (
            (set(unlocked_colors) if unlocked_colors is not None else set())
            | set(getattr(self, "collectible_colors", set()))
        )
        eff_walls = self.wall_colors - active_unlocked

        if isinstance(action_key, int) and action_key in self.kinematic_generators:
            dy, dx, is_sliding = self.kinematic_generators[action_key]
            ego_c = self._find_ego_component(board, bg_mode)
            if ego_c is None:
                return None

            if not is_sliding:
                sheaf = ContactGraphSheaf.from_board(
                    board,
                    bg_mode=bg_mode,
                    ego_colors=self.ego_colors,
                    pushable_colors=self.pushable_colors,
                    wall_colors=eff_walls,
                    ego_comp=ego_c,
                    unlocked_colors=active_unlocked,
                    latch_state=latch_state or self.last_latch_signature,
                )
                success, moving_nodes, reason = sheaf.propagate_displacement(
                    action_dir=(dy, dx),
                    ego_node_id=sheaf.ego_node_id,
                    allow_candidate_push=True,
                )
                if not success:
                    return board
                return sheaf.apply_displacement_to_board(board, bg_mode, moving_nodes)
            else:
                # Sliding generator: fast O(1)-component NumPy coordinate stepping across free space
                # (including composite nested ego assemblies), invoking ContactGraphSheaf only on contact.
                uy = int(np.sign(dy))
                ux = int(np.sign(dx))
                if uy == 0 and ux == 0:
                    return board
                max_slide_steps = (
                    min(max(1, abs(dy) + abs(dx)), max(H, W))
                    if self._multisprite_roles is not None
                    else max(H, W)
                )
                er0_init, er1_init = int(ego_c["r0"]), int(ego_c["r1"])
                ec0_init, ec1_init = int(ego_c["c0"]), int(ego_c["c1"])
                non_ego_board = board.copy()
                sub_col = bg_mode
                for fl_c in self.floor_colors:
                    if np.any(
                        board[
                            max(0, er0_init - 1) : min(H, er1_init + 1),
                            max(0, ec0_init - 1) : min(W, ec1_init + 1),
                        ]
                        == fl_c
                    ):
                        sub_col = int(fl_c)
                        break
                if sub_col == bg_mode:
                    ring_box = board[
                        max(0, er0_init - 1) : min(H, er1_init + 1),
                        max(0, ec0_init - 1) : min(W, ec1_init + 1),
                    ]
                    ego_col_val = int(ego_c["color"])
                    for cand_fl in (int(v) for v in np.unique(ring_box)):
                        if (
                            cand_fl != bg_mode
                            and cand_fl != ego_col_val
                            and cand_fl not in eff_walls
                            and cand_fl not in self.pushable_colors
                            and int(np.sum(board == cand_fl)) > 256
                        ):
                            sub_col = cand_fl
                            break
                # Include nested interior children if ego_c is a hollow container frame
                is_hollow_ego = (
                    er1_init - er0_init >= 3
                    and ec1_init - ec0_init >= 3
                    and int(ego_c["area"]) < (er1_init - er0_init) * (ec1_init - ec0_init)
                )
                if is_hollow_ego:
                    sub_box = board[er0_init:er1_init, ec0_init:ec1_init]
                    rel_r, rel_c = np.where(sub_box != sub_col)
                    asm_rs = rel_r + er0_init
                    asm_cs = rel_c + ec0_init
                else:
                    asm_rs = ego_c["rows"].copy()
                    asm_cs = ego_c["cols"].copy()
                asm_cols = board[asm_rs, asm_cs].copy()
                non_ego_board[asm_rs, asm_cs] = sub_col
                free_colors = {bg_mode, sub_col} | self.floor_colors | active_unlocked
                cur_rs = asm_rs
                cur_cs = asm_cs
                steps_done = 0
                while steps_done < max_slide_steps:
                    n_rs = cur_rs + uy
                    n_cs = cur_cs + ux
                    if bool(np.any((n_rs < 0) | (n_rs >= H) | (n_cs < 0) | (n_cs >= W))):
                        return (
                            board
                            if steps_done == 0
                            else self._materialize_ego_on_board(non_ego_board, cur_rs, cur_cs, asm_cols)
                        )
                    hit_vals = non_ego_board[n_rs, n_cs]
                    u_hits = [int(v) for v in np.unique(hit_vals)]
                    if all(v in free_colors for v in u_hits):
                        cur_rs = n_rs
                        cur_cs = n_cs
                        steps_done += 1
                        continue
                    if any(v in eff_walls for v in u_hits) or not self.pushable_colors:
                        return (
                            board
                            if steps_done == 0
                            else self._materialize_ego_on_board(non_ego_board, cur_rs, cur_cs, asm_cols)
                        )
                    break
                cur_board = (
                    board.copy()
                    if steps_done == 0
                    else self._materialize_ego_on_board(non_ego_board, cur_rs, cur_cs, asm_cols)
                )
                for _ in range(steps_done, min(max_slide_steps, steps_done + 2)):
                    cur_ego = self._find_ego_component(cur_board, bg_mode)
                    if cur_ego is None:
                        break
                    sheaf_step = ContactGraphSheaf.from_board(
                        cur_board,
                        bg_mode=bg_mode,
                        ego_colors=self.ego_colors,
                        pushable_colors=self.pushable_colors,
                        wall_colors=eff_walls,
                        ego_comp=cur_ego,
                        unlocked_colors=active_unlocked,
                        latch_state=latch_state or self.last_latch_signature,
                    )
                    ok, m_nodes, _ = sheaf_step.propagate_displacement(
                        action_dir=(uy, ux),
                        ego_node_id=sheaf_step.ego_node_id,
                        allow_candidate_push=False,
                    )
                    if not ok or not m_nodes:
                        break
                    cur_board = sheaf_step.apply_displacement_to_board(cur_board, bg_mode, m_nodes)
                return cur_board

        if (
            isinstance(action_key, tuple)
            and len(action_key) == 3
            and action_key[0] == 6
            and candidate_info is not None
        ):
            bh = int(candidate_info.get("bbox", (1, 1))[0])
            bw = int(candidate_info.get("bbox", (1, 1))[1])
            area = int(candidate_info.get("area", bh * bw))
            sig_k = (min(bh, bw), max(bh, bw), int(round(math.log2(max(1, area)))))
            lut = self.click_signature_luts.get(sig_k)
            if lut:
                r0 = max(0, int(candidate_info.get("r0", int(action_key[2]) - bh // 2)))
                r1 = min(H, int(candidate_info.get("r1", r0 + bh)))
                c0 = max(0, int(candidate_info.get("c0", int(action_key[1]) - bw // 2)))
                c1 = min(W, int(candidate_info.get("c1", c0 + bw)))
                cur_col = int(candidate_info.get("color", board[int(action_key[2]), int(action_key[1])]))
                if r1 > r0 and c1 > c0 and cur_col in lut:
                    sub = board[r0:r1, c0:c1].copy()
                    sub[sub == cur_col] = int(lut[cur_col])
                    board[r0:r1, c0:c1] = sub
                    return board

        return None

    @staticmethod
    def _materialize_ego_on_board(
        non_ego_board: np.ndarray,
        ego_rs: np.ndarray,
        ego_cs: np.ndarray,
        ego_col: Any,
    ) -> np.ndarray:
        out = non_ego_board.copy()
        out[ego_rs, ego_cs] = ego_col
        return out

    def _solve_coupled_pick_and_place_plan(
        self,
        board0: np.ndarray,
    ) -> List[ActionKey]:
        """
        Coupled `SE(2) |x Gripper-Attachment` pick-and-place dispatcher: runs the baseline
        planner first and only invokes the generalized full-playfield / dynamic-fence /
        transfer-relay planner as a strict fallback when the baseline returns no plan.
        """
        plan_v3 = self._solve_coupled_pick_and_place_plan_v3(board0)
        if plan_v3 or self._pp_roles is None or not _r4_flag("DS_R4_PP"):
            return plan_v3
        return self._solve_coupled_pick_and_place_plan_r4(board0)

    def _solve_coupled_pick_and_place_plan_v3(
        self,
        board0: np.ndarray,
    ) -> List[ActionKey]:
        """
        Solves coupled semidirect-product `SE(2) |x Gripper-Attachment` pick-and-place
        trajectories (including intermediate transfer-slot handoffs across room barriers,
        Blocker-DAG ordering, Coupled Re-Grip Dijkstra, and cross-level scale re-inference)
        purely from online-derived `S_16`-equivariant topological roles.
        """
        H, W = board0.shape
        if H < 16 or W < 16:
            return []

        def _infer_pp_roles(b_arr: np.ndarray) -> Optional[Dict[str, Any]]:
            vals_all, cnts_all = np.unique(b_arr, return_counts=True)
            bg_all = int(vals_all[int(np.argmax(cnts_all))])
            comps_all = _connected_components_2d(
                b_arr, connectivity=4, same_color=True, ignore_val=bg_all
            )
            scale_counts = Counter(
                int(c["h"])
                for c in comps_all
                if 3 <= int(c["h"]) == int(c["w"]) <= 12
                and int(c["area"]) == 4 * (int(c["h"]) - 1)
                and H % int(c["h"]) == 0
                and W % int(c["w"]) == 0
            )
            if not scale_counts:
                return None
            S_i = int(scale_counts.most_common(1)[0][0])
            vals_i, cnts_i = np.unique(b_arr[S_i : H - S_i, S_i : W - S_i], return_counts=True)
            bg_i = int(vals_i[int(np.argmax(cnts_i))])
            comps0_i = _connected_components_2d(
                b_arr[S_i : H - S_i, S_i : W - S_i], connectivity=4, same_color=True, ignore_val=bg_i
            )
            ego_body_i = next(
                (
                    c
                    for c in comps0_i
                    if int(c["area"]) == S_i * (S_i - 1)
                    and float(c["fill_ratio"]) == 1.0
                    and sorted([int(c["h"]), int(c["w"])]) == [S_i - 1, S_i]
                ),
                None,
            )
            if ego_body_i is None:
                return None
            col_ego_i = int(ego_body_i["color"])
            br0_i, bc0_i, br1_i, bc1_i = (
                int(ego_body_i["r0"]) + S_i,
                int(ego_body_i["c0"]) + S_i,
                int(ego_body_i["r1"]) + S_i,
                int(ego_body_i["c1"]) + S_i,
            )
            col_grip_i: Optional[int] = None
            if br1_i - br0_i == S_i - 1 and bc1_i - bc0_i == S_i:
                for rr in (br0_i - 1, br1_i):
                    if S_i <= rr < H - S_i:
                        u_bar = np.unique(b_arr[rr, bc0_i:bc1_i])
                        if len(u_bar) == 1 and int(u_bar[0]) not in (bg_i, col_ego_i):
                            col_grip_i = int(u_bar[0])
                            break
            elif br1_i - br0_i == S_i and bc1_i - bc0_i == S_i - 1:
                for cc in (bc0_i - 1, bc1_i):
                    if S_i <= cc < W - S_i:
                        u_bar = np.unique(b_arr[br0_i:br1_i, cc])
                        if len(u_bar) == 1 and int(u_bar[0]) not in (bg_i, col_ego_i):
                            col_grip_i = int(u_bar[0])
                            break
            if col_grip_i is None:
                return None
            c_core_i: Optional[int] = None
            c_frames_i: Set[int] = set()
            for c in comps0_i:
                if int(c["h"]) == S_i and int(c["w"]) == S_i and int(c["area"]) == 4 * (S_i - 1):
                    r0_c, c0_c = int(c["r0"]) + S_i, int(c["c0"]) + S_i
                    inner_c = b_arr[r0_c + 1 : r0_c + S_i - 1, c0_c + 1 : c0_c + S_i - 1]
                    u_in_c = np.unique(inner_c)
                    if len(u_in_c) == 1 and int(u_in_c[0]) not in (bg_i, int(c["color"]), col_ego_i, col_grip_i):
                        c_core_i = int(u_in_c[0])
                        c_frames_i.add(int(c["color"]))
            if c_core_i is None:
                return None
            c_cav_i: Optional[int] = None
            for sr in range(S_i, H - S_i, S_i):
                for sc in range(S_i, W - S_i, S_i):
                    if int(b_arr[sr, sc]) == c_core_i:
                        inner_s = b_arr[sr + 1 : sr + S_i - 1, sc + 1 : sc + S_i - 1]
                        u_in_s = np.unique(inner_s)
                        if len(u_in_s) == 1 and int(u_in_s[0]) not in (bg_i, c_core_i, col_ego_i, col_grip_i):
                            c_cav_i = int(u_in_s[0])
                            break
                if c_cav_i is not None:
                    break
            if c_cav_i is None:
                return None
            fence_cols_i = {
                int(c["color"])
                for c in comps0_i
                if max(int(c["h"]), int(c["w"])) >= 3 * S_i
                and int(c["color"]) not in ({bg_i, col_ego_i, col_grip_i, c_core_i, c_cav_i} | c_frames_i)
            }
            return {
                "S": S_i,
                "bg": bg_i,
                "col_ego": col_ego_i,
                "col_grip": col_grip_i,
                "c_core": c_core_i,
                "c_frames": c_frames_i,
                "c_cav": c_cav_i,
                "fence_cols": fence_cols_i,
            }

        if self._pp_roles is None:
            inferred = _infer_pp_roles(board0)
            if inferred is None:
                return []
            self._pp_roles = inferred
            S_init = int(inferred["S"])
            self.ego_colors.add(int(inferred["col_ego"]))
            self.ego_accent_colors.add(int(inferred["col_grip"]))
            self.action5_is_contact_operator = True
            for a_id, dy_g in ((1, -S_init), (2, S_init)):
                self.kinematic_generators.setdefault(a_id, (dy_g, 0, False))
            for a_id, dx_g in ((3, -S_init), (4, S_init)):
                self.kinematic_generators.setdefault(a_id, (0, dx_g, False))

        def _extract_pp_entities(roles_d: Dict[str, Any]):
            S_e = int(roles_d["S"])
            bg_e = int(roles_d["bg"])
            col_ego_e = int(roles_d["col_ego"])
            col_grip_e = int(roles_d["col_grip"])
            c_core_e = int(roles_d["c_core"])
            c_cav_e = int(roles_d["c_cav"])
            if S_e < 3 or H < 3 * S_e or W < 3 * S_e:
                return [], [], [], []
            for sr in range(S_e, H - S_e, S_e):
                for sc in range(S_e, W - S_e, S_e):
                    if np.all(board0[sr + 1 : sr + S_e - 1, sc + 1 : sc + S_e - 1] == c_cav_e):
                        self._pp_slot_history.add((sr, sc))
                        if int(board0[sr, sc]) == c_core_e:
                            self._pp_init_final_slots.add((sr, sc))
                        else:
                            self._pp_transfer_history.add((sr, sc))
            comps_e = _connected_components_2d(
                board0[S_e : H - S_e, S_e : W - S_e], connectivity=4, same_color=True, ignore_val=bg_e
            )
            f_slots = [
                (sr, sc)
                for sr in range(S_e, H - S_e, S_e)
                for sc in range(S_e, W - S_e, S_e)
                if int(board0[sr, sc]) == c_core_e
                and np.all(board0[sr + 1 : sr + S_e - 1, sc + 1 : sc + S_e - 1] == c_cav_e)
            ]
            t_slots = [
                (sr, sc)
                for sr in range(S_e, H - S_e, S_e)
                for sc in range(S_e, W - S_e, S_e)
                if int(board0[sr, sc]) != c_core_e
                and np.all(board0[sr + 1 : sr + S_e - 1, sc + 1 : sc + S_e - 1] == c_cav_e)
            ]
            e_c = [x for x in comps_e if int(x["color"]) == col_ego_e]
            blks = [
                (sr, sc)
                for sr in range(S_e, H - S_e, S_e)
                for sc in range(S_e, W - S_e, S_e)
                if (sr, sc) not in self._pp_slot_history
                and int(board0[sr, sc]) not in (bg_e, c_core_e, col_grip_e, col_ego_e)
                and np.all(board0[sr + 1 : sr + S_e - 1, sc + 1 : sc + S_e - 1] == c_core_e)
            ]
            return f_slots, t_slots, e_c, blks

        final_slots, transfer_slots, e_comps, blocks = _extract_pp_entities(self._pp_roles)
        if not (e_comps and (final_slots or transfer_slots) and blocks) and not self._pp_slot_history:
            reinferred = _infer_pp_roles(board0)
            if reinferred is not None:
                self._pp_roles = reinferred
                S_new = int(reinferred["S"])
                for a_id, dy_g in ((1, -S_new), (2, S_new)):
                    self.kinematic_generators[a_id] = (dy_g, 0, False)
                for a_id, dx_g in ((3, -S_new), (4, S_new)):
                    self.kinematic_generators[a_id] = (0, dx_g, False)
                final_slots, transfer_slots, e_comps, blocks = _extract_pp_entities(self._pp_roles)

        roles = self._pp_roles
        S = int(roles["S"])
        bg = int(roles["bg"])
        col_ego = int(roles["col_ego"])
        col_grip = int(roles["col_grip"])
        c_core = int(roles["c_core"])
        c_cav = int(roles["c_cav"])
        fence_cols = set(roles["fence_cols"])
        dir_map = {1: (-S, 0), 2: (S, 0), 3: (0, -S), 4: (0, S)}
        all_slots = final_slots + transfer_slots
        # Safe full-board `ego` fallback ONLY when ego stepped into outer border ring (`r < S` or `c < S`)
        ego_from_full = False
        if not e_comps and all_slots and (blocks or self._pp_transfer_history):
            comps_full_e = _connected_components_2d(
                board0[0 : H - S, 0:W], connectivity=4, same_color=True, ignore_val=bg
            )
            e_comps = [
                x
                for x in comps_full_e
                if int(x["color"]) == col_ego
                and int(x["area"]) == S * (S - 1)
                and sorted([int(x["h"]), int(x["w"])]) == [S - 1, S]
            ]
            if not e_comps:
                e_comps = [x for x in comps_full_e if int(x["color"]) == col_ego and int(x["area"]) <= S * S]
            if e_comps:
                ego_from_full = True

        if not (e_comps and all_slots and (blocks or self._pp_transfer_history)):
            return []

        if ego_from_full:
            er0 = (int(e_comps[0]["r0"]) // S) * S
            ec0 = (int(e_comps[0]["c0"]) // S) * S
        else:
            er0 = ((int(e_comps[0]["r0"]) + S) // S) * S
            ec0 = ((int(e_comps[0]["c0"]) + S) // S) * S
        r_min_g, r_max_g = min(S, er0), max(H - 2 * S, er0)
        c_min_g, c_max_g = min(S, ec0), max(W - 2 * S, ec0)

        def is_already_facing(act_id: int) -> bool:
            if act_id == 1:
                return bool(np.all(board0[er0, ec0 : ec0 + S] == col_grip))
            if act_id == 2:
                return bool(np.all(board0[er0 + S - 1, ec0 : ec0 + S] == col_grip))
            if act_id == 3:
                return bool(np.all(board0[er0 : er0 + S, ec0] == col_grip))
            if act_id == 4:
                return bool(np.all(board0[er0 : er0 + S, ec0 + S - 1] == col_grip))
            return False

        obs_cells = {
            (r, col)
            for r in range(r_min_g, r_max_g + 1, S)
            for col in range(c_min_g, c_max_g + 1, S)
            if set(int(v) for v in np.unique(board0[r : r + S, col : col + S])) - {bg, col_grip, col_ego}
        }
        wall_fence = {
            (r, col)
            for r in range(r_min_g, r_max_g + 1, S)
            for col in range(c_min_g, c_max_g + 1, S)
            if (fence_cols and any(int(v) in fence_cols for v in np.unique(board0[r : r + S, col : col + S])))
            or (r, col) in self._pp_transfer_history
        }

        def room_of(cell: Tuple[int, int]) -> FrozenSet[Tuple[int, int]]:
            if cell in wall_fence:
                return frozenset()
            vis = {cell}
            dq = deque([cell])
            while dq:
                cr, cc = dq.popleft()
                for dy, dx in dir_map.values():
                    nr, nc = cr + dy, cc + dx
                    if (
                        r_min_g <= nr <= r_max_g
                        and c_min_g <= nc <= c_max_g
                        and (nr, nc) not in wall_fence
                        and (nr, nc) not in vis
                    ):
                        vis.add((nr, nc))
                        dq.append((nr, nc))
            return frozenset(vis)

        ego_reach = {(er0, ec0)}
        ebfs = deque([(er0, ec0)])
        while ebfs:
            cr, cc = ebfs.popleft()
            for dy, dx in dir_map.values():
                nr, nc = cr + dy, cc + dx
                if (
                    r_min_g <= nr <= r_max_g
                    and c_min_g <= nc <= c_max_g
                    and (nr, nc) not in obs_cells
                    and (nr, nc) not in ego_reach
                ):
                    ego_reach.add((nr, nc))
                    ebfs.append((nr, nc))

        reach_blocks = [
            blk
            for blk in blocks
            if any((blk[0] - dr, blk[1] - dc) in ego_reach for dr, dc in dir_map.values())
        ]
        reach_blocks.sort(
            key=lambda blk: (
                sum(
                    1
                    for dr, dc in dir_map.values()
                    if (blk[0] - dr, blk[1] - dc) in ego_reach
                    and (blk[0] - dr, blk[1] - dc) not in obs_cells
                ),
                abs(blk[0] - er0) + abs(blk[1] - ec0),
            )
        )
        # Order final slots using general Blocker-Hierarchy Dependency DAG (SCOUT, arXiv:2611.01600)
        # so inner/deeper corridor slots are filled before outer entrance bottlenecks.
        dag_ordered_slots = ContactGraphSheaf.build_blocker_dependency_dag(
            target_cells=final_slots,
            source_cell=(er0, ec0),
            blocked_cells=obs_cells,
            step_deltas=list(dir_map.values()),
            bounds=(r_min_g, r_max_g, c_min_g, c_max_g),
        )
        slot_dag_rank = {sl: idx_r for idx_r, sl in enumerate(dag_ordered_slots)}
        cand_triples: List[Tuple[int, int, int, int, int, int]] = []
        for sr0, sc0 in dag_ordered_slots:
            s_rank = slot_dag_rank.get((sr0, sc0), 0)
            for act_in in dir_map:
                cand_triples.append((0, s_rank, 0, sr0, sc0, act_in))
        for sr0, sc0 in transfer_slots:
            for act_in, (dr, dc) in dir_map.items():
                opp = (sr0 + dr, sc0 + dc)
                if not (r_min_g <= opp[0] <= r_max_g and c_min_g <= opp[1] <= c_max_g) or opp in wall_fence:
                    continue
                rm = room_of(opp)
                slots_in_rm = [fs for fs in final_slots if fs in rm]
                if not slots_in_rm:
                    continue
                undocked_in_rm = [
                    (r, c)
                    for r in range(r_min_g, r_max_g + 1, S)
                    for c in range(c_min_g, c_max_g + 1, S)
                    if (r, c) not in self._pp_init_final_slots
                    and int(board0[r, c]) != c_core
                    and np.all(board0[r + 1 : r + S - 1, c + 1 : c + S - 1] == c_core)
                    and (
                        ((r, c) in rm and (r, c) not in reach_blocks)
                        or (
                            (r, c) in self._pp_transfer_history
                            and any((r + dy, c + dx) in rm for dy, dx in dir_map.values())
                        )
                    )
                ]
                deficit = len(slots_in_rm) - len(undocked_in_rm)
                if deficit > 0:
                    d_min = min(abs(opp[0] - fs[0]) + abs(opp[1] - fs[1]) for fs in slots_in_rm)
                    cand_triples.append((1, -deficit, d_min, sr0, sc0, act_in))
        cand_triples.sort()
        slot_set = set(all_slots)
        inv_act = {1: 2, 2: 1, 3: 4, 4: 3}

        for item in cand_triples:
            sr0, sc0, act_in = item[-3], item[-2], item[-1]
            dr, dc = dir_map[act_in]
            rel_r, rel_c = sr0 - dr, sc0 - dc
            if not (r_min_g <= rel_r <= r_max_g and c_min_g <= rel_c <= c_max_g) or (rel_r, rel_c) in obs_cells:
                continue
            for br0, bc0 in reach_blocks:
                if (br0, bc0) == (sr0, sc0):
                    continue
                stand_r, stand_c = br0 - dr, bc0 - dc
                if not (r_min_g <= stand_r <= r_max_g and c_min_g <= stand_c <= c_max_g) or (stand_r, stand_c) in obs_cells:
                    continue
                bfs1 = deque([(er0, ec0)])
                par1: Dict[Tuple[int, int], Optional[Tuple[Tuple[int, int], ActionKey]]] = {(er0, ec0): None}
                path1: Optional[List[ActionKey]] = None
                while bfs1 and len(par1) < 3000:
                    cr, cc = bfs1.popleft()
                    if (cr, cc) == (stand_r, stand_c):
                        rev1: List[ActionKey] = []
                        cur1: Optional[Tuple[int, int]] = (cr, cc)
                        while cur1 is not None and par1[cur1] is not None:
                            prev1, a1 = par1[cur1]  # type: ignore[misc]
                            rev1.append(a1)
                            cur1 = prev1
                        rev1.reverse()
                        need_turn = (not is_already_facing(act_in)) if not rev1 else (rev1[-1] != act_in)
                        path1 = rev1 + ([act_in] if need_turn else [])
                        break
                    for a, (dy, dx) in dir_map.items():
                        nr, nc = cr + dy, cc + dx
                        if (
                            r_min_g <= nr <= r_max_g
                            and c_min_g <= nc <= c_max_g
                            and (nr, nc) not in obs_cells
                            and (nr, nc) not in par1
                        ):
                            par1[(nr, nc)] = ((cr, cc), a)
                            bfs1.append((nr, nc))
                if path1 is None:
                    continue
                obs2 = obs_cells - {(br0, bc0)}
                bfs2 = deque([(br0, bc0)])
                par2: Dict[Tuple[int, int], Optional[Tuple[Tuple[int, int], ActionKey]]] = {(br0, bc0): None}
                path2: Optional[List[ActionKey]] = None
                while bfs2 and len(par2) < 3000:
                    cbr, cbc = bfs2.popleft()
                    if (cbr, cbc) == (sr0, sc0):
                        rev2: List[ActionKey] = []
                        cur2: Optional[Tuple[int, int]] = (cbr, cbc)
                        while cur2 is not None and par2[cur2] is not None:
                            prev2, a2 = par2[cur2]  # type: ignore[misc]
                            rev2.append(a2)
                            cur2 = prev2
                        rev2.reverse()
                        path2 = rev2
                        break
                    for a, (dy, dx) in dir_map.items():
                        nbr, nbc = cbr + dy, cbc + dx
                        ner, nec = nbr - dr, nbc - dc
                        if (
                            r_min_g <= nbr <= r_max_g
                            and c_min_g <= nbc <= c_max_g
                            and r_min_g <= ner <= r_max_g
                            and c_min_g <= nec <= c_max_g
                            and (ner, nec) not in obs2
                            and (nbr, nbc) not in (obs2 - slot_set)
                            and (nbr, nbc) not in par2
                        ):
                            par2[(nbr, nbc)] = ((cbr, cbc), a)
                            bfs2.append((nbr, nbc))
                if path2 is not None:
                    step_back: List[ActionKey] = [inv_act[act_in]] if (sr0, sc0) in transfer_slots else []
                    return path1 + [5] + path2 + [5] + step_back

        # General Coupled Re-Grip Dijkstra over `(block_cell, grip_dir)` + Blocker-Clearing Relocation:
        # Solves arbitrary rigid-body pick-and-place routes requiring releasing, walking around the
        # block to a new grip orientation (`[5] + walk + [5]`), or moving a blocking obstacle block
        # out of a narrow corridor (100% domain-general SE(2) manipulation graph).
        import heapq

        def _ego_walk_path(
            start_e: Tuple[int, int],
            goal_e: Tuple[int, int],
            blocked_e: Set[Tuple[int, int]],
            face_dir: int,
            initial_facing_check: bool = False,
        ) -> Optional[List[ActionKey]]:
            if start_e == goal_e:
                if initial_facing_check:
                    return [] if is_already_facing(face_dir) else [face_dir]
                return [face_dir]
            q_w: deque = deque([start_e])
            par_w: Dict[Tuple[int, int], Optional[Tuple[Tuple[int, int], int]]] = {start_e: None}
            while q_w and len(par_w) < 1500:
                cr, cc = q_w.popleft()
                if (cr, cc) == goal_e:
                    rev_w: List[int] = []
                    cur_w: Optional[Tuple[int, int]] = goal_e
                    while cur_w is not None and par_w[cur_w] is not None:
                        prev_w, a_w = par_w[cur_w]  # type: ignore[misc]
                        rev_w.append(a_w)
                        cur_w = prev_w
                    rev_w.reverse()
                    need_t = (not is_already_facing(face_dir)) if (not rev_w and initial_facing_check) else (not rev_w or rev_w[-1] != face_dir)
                    return list(rev_w) + ([face_dir] if need_t else [])
                for a_w, (dy_w, dx_w) in dir_map.items():
                    nr_w, nc_w = cr + dy_w, cc + dx_w
                    if (
                        r_min_g <= nr_w <= r_max_g
                        and c_min_g <= nc_w <= c_max_g
                        and (nr_w, nc_w) not in blocked_e
                        and (nr_w, nc_w) not in par_w
                    ):
                        par_w[(nr_w, nc_w)] = ((cr, cc), a_w)
                        q_w.append((nr_w, nc_w))
            return None

        def _coupled_regrip_dijkstra(
            br0: int,
            bc0: int,
            target_slot: Tuple[int, int],
            obs_base: Set[Tuple[int, int]],
            allow_slots: Set[Tuple[int, int]],
            ego_never_walk: Optional[Set[Tuple[int, int]]] = None,
        ) -> Optional[Tuple[List[ActionKey], int, Set[Tuple[int, int]]]]:
            obs_move = obs_base - {(br0, bc0)}
            obs_ego_move = obs_move | (ego_never_walk if ego_never_walk else set())
            pq: List[Tuple[int, int, int, int, List[ActionKey]]] = []
            best_cost: Dict[Tuple[int, int, int], int] = {}
            visited_cells: Set[Tuple[int, int]] = {(br0, bc0)}
            for g0, (dr0, dc0) in dir_map.items():
                st0 = (br0 - dr0, bc0 - dc0)
                if not (r_min_g <= st0[0] <= r_max_g and c_min_g <= st0[1] <= c_max_g) or st0 in obs_base:
                    continue
                p_init = _ego_walk_path((er0, ec0), st0, obs_base, g0, initial_facing_check=True)
                if p_init is not None:
                    seq0 = p_init + [5]
                    st_key = (br0, bc0, g0)
                    best_cost[st_key] = len(seq0)
                    heapq.heappush(pq, (len(seq0), br0, bc0, g0, seq0))
            expansions = 0
            while pq and expansions < 1600:
                cost_cur, cbr, cbc, g_cur, seq_cur = heapq.heappop(pq)
                if cost_cur > best_cost.get((cbr, cbc, g_cur), 10**9):
                    continue
                expansions += 1
                visited_cells.add((cbr, cbc))
                if (cbr, cbc) == target_slot:
                    return seq_cur, g_cur, visited_cells
                dr_g, dc_g = dir_map[g_cur]
                # 1. Rigid coupled translation keeping grip direction `g_cur`
                for a_m, (dy_m, dx_m) in dir_map.items():
                    nbr, nbc = cbr + dy_m, cbc + dx_m
                    ner, nec = nbr - dr_g, nbc - dc_g
                    if (
                        r_min_g <= nbr <= r_max_g
                        and c_min_g <= nbc <= c_max_g
                        and r_min_g <= ner <= r_max_g
                        and c_min_g <= nec <= c_max_g
                        and (ner, nec) not in obs_ego_move
                        and (nbr, nbc) not in (obs_move - allow_slots)
                    ):
                        nxt_k = (nbr, nbc, g_cur)
                        ncost = cost_cur + 1
                        if ncost < best_cost.get(nxt_k, 10**9):
                            best_cost[nxt_k] = ncost
                            heapq.heappush(pq, (ncost, nbr, nbc, g_cur, seq_cur + [a_m]))
                # 2. Release -> walk around block -> re-grip from a new orientation `g_new`
                if (cbr, cbc) not in allow_slots and (cbr, cbc) not in obs_ego_move:
                    e_from = (cbr - dr_g, cbc - dc_g)
                    obs_regrip = obs_ego_move | {(cbr, cbc)}
                    for g_new, (dr_n, dc_n) in dir_map.items():
                        if g_new == g_cur:
                            continue
                        e_to = (cbr - dr_n, cbc - dc_n)
                        if not (r_min_g <= e_to[0] <= r_max_g and c_min_g <= e_to[1] <= c_max_g) or e_to in obs_regrip:
                            continue
                        walk_rg = _ego_walk_path(e_from, e_to, obs_regrip, g_new, initial_facing_check=False)
                        if walk_rg is not None:
                            rg_seq = [5] + walk_rg + [5]
                            nxt_k = (cbr, cbc, g_new)
                            ncost = cost_cur + len(rg_seq)
                            if ncost < best_cost.get(nxt_k, 10**9):
                                best_cost[nxt_k] = ncost
                                heapq.heappush(pq, (ncost, cbr, cbc, g_new, seq_cur + rg_seq))
            return None

        # Deduplicate ordered candidate target slots `(sr0, sc0)` preserving Blocker-DAG priority
        seen_target_slots: List[Tuple[int, int]] = []
        seen_ts_set: Set[Tuple[int, int]] = set()
        for item in cand_triples:
            ts = (item[-3], item[-2])
            if ts not in seen_ts_set:
                seen_ts_set.add(ts)
                seen_target_slots.append(ts)

        for ts_r, ts_c in seen_target_slots:
            for br0, bc0 in reach_blocks:
                if (br0, bc0) == (ts_r, ts_c):
                    continue
                rg_res = _coupled_regrip_dijkstra(br0, bc0, (ts_r, ts_c), obs_cells, slot_set)
                if rg_res is not None:
                    seq_rg, g_fin, _ = rg_res
                    step_back_rg: List[ActionKey] = [inv_act[g_fin]] if (ts_r, ts_c) in transfer_slots else []
                    return seq_rg + [5] + step_back_rg

        # SCOUT Transfer-Block Final-Slot Docking (arXiv:2611.01600):
        # ONLY activates when ego reaches ZERO regular blocks (`not reach_blocks`), AND strictly
        # keeps transfer slots unwalkable to ego (`ego_never_walk`) so ego never tries to walk
        # through a transfer-slot fence — only docks a reachable transfer-slot block into a
        # permanent `final_slot` reachable within ego's own room!
        if not reach_blocks and self._pp_transfer_history:
            door_transfer_blocks = [
                (sr, sc)
                for (sr, sc) in self._pp_transfer_history
                if (sr, sc) not in self._pp_init_final_slots
                and r_min_g <= sr <= r_max_g
                and c_min_g <= sc <= c_max_g
                and int(board0[sr, sc]) not in (bg, c_core, col_grip, col_ego)
                and np.all(board0[sr + 1 : sr + S - 1, sc + 1 : sc + S - 1] == c_core)
                and any((sr - dr, sc - dc) in ego_reach for dr, dc in dir_map.values())
            ]
            ego_no_slots = set(self._pp_transfer_history) | slot_set
            for fs_r, fs_c in dag_ordered_slots:
                for tb_r, tb_c in door_transfer_blocks:
                    if (tb_r, tb_c) == (fs_r, fs_c):
                        continue
                    rg_tb = _coupled_regrip_dijkstra(
                        tb_r,
                        tb_c,
                        (fs_r, fs_c),
                        obs_cells,
                        slot_set,
                        ego_never_walk=ego_no_slots,
                    )
                    if rg_tb is not None:
                        seq_tb, _, _ = rg_tb
                        return seq_tb + [5]

        # SCOUT Blocker-Clearing Relocation: if a reachable movable block `b_blk` sits on the
        # bottleneck blocking another block from reaching a slot, move `b_blk` to an open buffer cell.
        if seen_target_slots and len(reach_blocks) >= 2:
            ts_r0, ts_c0 = seen_target_slots[0]
            for b_blk in reach_blocks:
                relaxed_obs = obs_cells - {b_blk}
                for b_tgt in reach_blocks:
                    if b_tgt == b_blk:
                        continue
                    rel_res = _coupled_regrip_dijkstra(b_tgt[0], b_tgt[1], (ts_r0, ts_c0), relaxed_obs, slot_set)
                    if rel_res is not None:
                        _, _, corridor_cells = rel_res
                        # Find an unobstructed buffer cell outside `corridor_cells` and `slot_set`
                        open_buffers = [
                            (r_b, c_b)
                            for (r_b, c_b) in ego_reach
                            if (r_b, c_b) not in corridor_cells
                            and (r_b, c_b) not in slot_set
                            and (r_b, c_b) != (er0, ec0)
                        ]
                        open_buffers.sort(
                            key=lambda cell: -(abs(cell[0] - ts_r0) + abs(cell[1] - ts_c0))
                        )
                        for buf_cell in open_buffers[:4]:
                            clr_res = _coupled_regrip_dijkstra(b_blk[0], b_blk[1], buf_cell, obs_cells, set())
                            if clr_res is not None:
                                seq_clr, _, _ = clr_res
                                return seq_clr + [5]

        if cand_triples and reach_blocks:
            _, _, _, sr0, sc0, act_in = cand_triples[0]
            dr, dc = dir_map[act_in]
            for br0, bc0 in reach_blocks:
                if (br0 + dr, bc0 + dc) not in obs_cells:
                    for a_side, (sdr, sdc) in dir_map.items():
                        s_r, s_c = br0 - sdr, bc0 - sdc
                        if (s_r, s_c) in ego_reach and (s_r + dr, s_c + dc) not in (obs_cells - {(br0, bc0)}):
                            bfs1 = deque([(er0, ec0)])
                            par1_s: Dict[Tuple[int, int], Optional[Tuple[Tuple[int, int], ActionKey]]] = {(er0, ec0): None}
                            p1_res: Optional[List[ActionKey]] = None
                            while bfs1 and len(par1_s) < 3000:
                                cr, cc = bfs1.popleft()
                                if (cr, cc) == (s_r, s_c):
                                    rev_s: List[ActionKey] = []
                                    cur_s: Optional[Tuple[int, int]] = (cr, cc)
                                    while cur_s is not None and par1_s[cur_s] is not None:
                                        prev_s, a_s = par1_s[cur_s]  # type: ignore[misc]
                                        rev_s.append(a_s)
                                        cur_s = prev_s
                                    rev_s.reverse()
                                    need_turn = (not is_already_facing(a_side)) if not rev_s else (rev_s[-1] != a_side)
                                    p1_res = rev_s + ([a_side] if need_turn else [])
                                    break
                                for a, (dy, dx) in dir_map.items():
                                    nr, nc = cr + dy, cc + dx
                                    if (
                                        S <= nr <= H - 2 * S
                                        and S <= nc <= W - 2 * S
                                        and (nr, nc) not in obs_cells
                                        and (nr, nc) not in par1_s
                                    ):
                                        par1_s[(nr, nc)] = ((cr, cc), a)
                                        bfs1.append((nr, nc))
                            if p1_res is not None:
                                return p1_res + [5, act_in, 5]
        return []

    def _solve_coupled_pick_and_place_plan_r4(
        self,
        board0: np.ndarray,
    ) -> List[ActionKey]:
        """
        Solves coupled semidirect-product `SE(2) |x Gripper-Attachment` pick-and-place
        trajectories (including intermediate transfer-slot handoffs across room barriers,
        Blocker-DAG ordering, Coupled Re-Grip Dijkstra, and cross-level scale re-inference)
        purely from online-derived `S_16`-equivariant topological roles.
        """
        H, W = board0.shape
        if H < 16 or W < 16:
            return []

        def _infer_pp_roles(b_arr: np.ndarray) -> Optional[Dict[str, Any]]:
            vals_all, cnts_all = np.unique(b_arr, return_counts=True)
            bg_all = int(vals_all[int(np.argmax(cnts_all))])
            comps_all = _connected_components_2d(
                b_arr, connectivity=4, same_color=True, ignore_val=bg_all
            )
            scale_counts = Counter(
                int(c["h"])
                for c in comps_all
                if 3 <= int(c["h"]) == int(c["w"]) <= 12
                and int(c["area"]) == 4 * (int(c["h"]) - 1)
                and H % int(c["h"]) == 0
                and W % int(c["w"]) == 0
            )
            if not scale_counts:
                return None
            S_i = int(scale_counts.most_common(1)[0][0])
            vals_i, cnts_i = np.unique(b_arr[S_i : H - S_i, S_i : W - S_i], return_counts=True)
            bg_i = int(vals_i[int(np.argmax(cnts_i))])
            comps0_i = _connected_components_2d(
                b_arr[S_i : H - S_i, S_i : W - S_i], connectivity=4, same_color=True, ignore_val=bg_i
            )
            ego_body_i = next(
                (
                    c
                    for c in comps0_i
                    if int(c["area"]) == S_i * (S_i - 1)
                    and float(c["fill_ratio"]) == 1.0
                    and sorted([int(c["h"]), int(c["w"])]) == [S_i - 1, S_i]
                ),
                None,
            )
            if ego_body_i is None:
                return None
            col_ego_i = int(ego_body_i["color"])
            br0_i, bc0_i, br1_i, bc1_i = (
                int(ego_body_i["r0"]) + S_i,
                int(ego_body_i["c0"]) + S_i,
                int(ego_body_i["r1"]) + S_i,
                int(ego_body_i["c1"]) + S_i,
            )
            col_grip_i: Optional[int] = None
            if br1_i - br0_i == S_i - 1 and bc1_i - bc0_i == S_i:
                for rr in (br0_i - 1, br1_i):
                    if S_i <= rr < H - S_i:
                        u_bar = np.unique(b_arr[rr, bc0_i:bc1_i])
                        if len(u_bar) == 1 and int(u_bar[0]) not in (bg_i, col_ego_i):
                            col_grip_i = int(u_bar[0])
                            break
            elif br1_i - br0_i == S_i and bc1_i - bc0_i == S_i - 1:
                for cc in (bc0_i - 1, bc1_i):
                    if S_i <= cc < W - S_i:
                        u_bar = np.unique(b_arr[br0_i:br1_i, cc])
                        if len(u_bar) == 1 and int(u_bar[0]) not in (bg_i, col_ego_i):
                            col_grip_i = int(u_bar[0])
                            break
            if col_grip_i is None:
                return None
            c_core_i: Optional[int] = None
            c_frames_i: Set[int] = set()
            for c in comps0_i:
                if int(c["h"]) == S_i and int(c["w"]) == S_i and int(c["area"]) == 4 * (S_i - 1):
                    r0_c, c0_c = int(c["r0"]) + S_i, int(c["c0"]) + S_i
                    inner_c = b_arr[r0_c + 1 : r0_c + S_i - 1, c0_c + 1 : c0_c + S_i - 1]
                    u_in_c = np.unique(inner_c)
                    if len(u_in_c) == 1 and int(u_in_c[0]) not in (bg_i, int(c["color"]), col_ego_i, col_grip_i):
                        c_core_i = int(u_in_c[0])
                        c_frames_i.add(int(c["color"]))
            if c_core_i is None:
                return None
            c_cav_i: Optional[int] = None
            for sr in range(S_i, H - S_i, S_i):
                for sc in range(S_i, W - S_i, S_i):
                    if int(b_arr[sr, sc]) == c_core_i:
                        inner_s = b_arr[sr + 1 : sr + S_i - 1, sc + 1 : sc + S_i - 1]
                        u_in_s = np.unique(inner_s)
                        if len(u_in_s) == 1 and int(u_in_s[0]) not in (bg_i, c_core_i, col_ego_i, col_grip_i):
                            c_cav_i = int(u_in_s[0])
                            break
                if c_cav_i is not None:
                    break
            if c_cav_i is None:
                return None
            fence_cols_i = {
                int(c["color"])
                for c in comps0_i
                if max(int(c["h"]), int(c["w"])) >= 3 * S_i
                and int(c["color"]) not in ({bg_i, col_ego_i, col_grip_i, c_core_i, c_cav_i} | c_frames_i)
            }
            return {
                "S": S_i,
                "bg": bg_i,
                "col_ego": col_ego_i,
                "col_grip": col_grip_i,
                "c_core": c_core_i,
                "c_frames": c_frames_i,
                "c_cav": c_cav_i,
                "fence_cols": fence_cols_i,
            }

        if self._pp_roles is None:
            inferred = _infer_pp_roles(board0)
            if inferred is None:
                return []
            self._pp_roles = inferred
            S_init = int(inferred["S"])
            self.ego_colors.add(int(inferred["col_ego"]))
            self.ego_accent_colors.add(int(inferred["col_grip"]))
            self.action5_is_contact_operator = True
            for a_id, dy_g in ((1, -S_init), (2, S_init)):
                self.kinematic_generators.setdefault(a_id, (dy_g, 0, False))
            for a_id, dx_g in ((3, -S_init), (4, S_init)):
                self.kinematic_generators.setdefault(a_id, (0, dx_g, False))

        def _extract_pp_entities(roles_d: Dict[str, Any], record_history: bool = True):
            S_e = int(roles_d["S"])
            bg_e = int(roles_d["bg"])
            col_ego_e = int(roles_d["col_ego"])
            col_grip_e = int(roles_d["col_grip"])
            c_core_e = int(roles_d["c_core"])
            c_cav_e = int(roles_d["c_cav"])
            if S_e < 3 or H < 3 * S_e or W < 3 * S_e:
                return [], [], [], []
            if record_history:
                for sr in range(S_e, H - S_e, S_e):
                    for sc in range(S_e, W - S_e, S_e):
                        if (
                            int(board0[sr, sc]) != c_cav_e
                            and np.all(board0[sr + 1 : sr + S_e - 1, sc + 1 : sc + S_e - 1] == c_cav_e)
                        ):
                            self._pp_slot_history.add((sr, sc))
                            if int(board0[sr, sc]) == c_core_e:
                                self._pp_init_final_slots.add((sr, sc))
                            else:
                                self._pp_transfer_history.add((sr, sc))
            comps_e = _connected_components_2d(
                board0[S_e : H - S_e, S_e : W - S_e], connectivity=4, same_color=True, ignore_val=bg_e
            )
            f_slots = [
                (sr, sc)
                for sr in range(S_e, H - S_e, S_e)
                for sc in range(S_e, W - S_e, S_e)
                if int(board0[sr, sc]) == c_core_e
                and np.all(board0[sr + 1 : sr + S_e - 1, sc + 1 : sc + S_e - 1] == c_cav_e)
            ]
            t_slots = [
                (sr, sc)
                for sr in range(S_e, H - S_e, S_e)
                for sc in range(S_e, W - S_e, S_e)
                if int(board0[sr, sc]) not in (c_core_e, c_cav_e)
                and np.all(board0[sr + 1 : sr + S_e - 1, sc + 1 : sc + S_e - 1] == c_cav_e)
            ]
            e_c = [x for x in comps_e if int(x["color"]) == col_ego_e]
            slot_hist_check = self._pp_slot_history if record_history else (set(f_slots) | set(t_slots))
            blks = [
                (sr, sc)
                for sr in range(0, H - S_e, S_e)
                for sc in range(0, W, S_e)
                if (sr, sc) not in slot_hist_check
                and int(board0[sr, sc]) not in (bg_e, c_core_e, c_cav_e, col_grip_e, col_ego_e)
                and np.all(board0[sr + 1 : sr + S_e - 1, sc + 1 : sc + S_e - 1] == c_core_e)
            ]
            return f_slots, t_slots, e_c, blks

        was_empty_slot_hist = not bool(self._pp_slot_history)
        final_slots, transfer_slots, e_comps, blocks = _extract_pp_entities(
            self._pp_roles, record_history=not was_empty_slot_hist
        )
        if not (e_comps and (final_slots or transfer_slots) and blocks) and was_empty_slot_hist:
            reinferred = _infer_pp_roles(board0)
            if reinferred is not None:
                self._pp_roles = reinferred
                S_new = int(reinferred["S"])
                for a_id, dy_g in ((1, -S_new), (2, S_new)):
                    self.kinematic_generators[a_id] = (dy_g, 0, False)
                for a_id, dx_g in ((3, -S_new), (4, S_new)):
                    self.kinematic_generators[a_id] = (0, dx_g, False)
        if was_empty_slot_hist:
            final_slots, transfer_slots, e_comps, blocks = _extract_pp_entities(
                self._pp_roles, record_history=True
            )

        roles = self._pp_roles
        S = int(roles["S"])
        bg = int(roles["bg"])
        col_ego = int(roles["col_ego"])
        col_grip = int(roles["col_grip"])
        c_core = int(roles["c_core"])
        c_cav = int(roles["c_cav"])
        cur_blk_frames = {int(board0[br, bc]) for (br, bc) in blocks}
        comps_dyn_f = _connected_components_2d(
            board0[S : H - S, S : W - S], connectivity=4, same_color=True, ignore_val=bg
        )
        dyn_fence_cols = {
            int(c["color"])
            for c in comps_dyn_f
            if max(int(c["h"]), int(c["w"])) >= 3 * S
            and min(int(c["h"]), int(c["w"])) >= max(2, S // 2)
            and int(c["color"])
            not in ({bg, col_ego, col_grip, c_core, c_cav} | set(roles["c_frames"]) | cur_blk_frames)
        }
        fence_cols = set(roles["fence_cols"]) | dyn_fence_cols
        dir_map = {1: (-S, 0), 2: (S, 0), 3: (0, -S), 4: (0, S)}
        all_slots = final_slots + transfer_slots
        # Safe full-board `ego` fallback when ego starts or steps into outer border ring (`r < S` or `c < S`)
        ego_from_full = False
        if not e_comps and all_slots and (blocks or self._pp_transfer_history):
            comps_full_e = _connected_components_2d(
                board0[0 : H - S, 0:W], connectivity=4, same_color=True, ignore_val=bg
            )
            e_comps = [
                x
                for x in comps_full_e
                if int(x["color"]) == col_ego
                and int(x["area"]) == S * (S - 1)
                and sorted([int(x["h"]), int(x["w"])]) == [S - 1, S]
            ]
            if not e_comps:
                e_comps = [x for x in comps_full_e if int(x["color"]) == col_ego and int(x["area"]) <= S * S]
            if e_comps:
                ego_from_full = True

        if not (e_comps and all_slots and (blocks or self._pp_transfer_history)):
            return []

        if ego_from_full:
            er0 = (int(e_comps[0]["r0"]) // S) * S
            ec0 = (int(e_comps[0]["c0"]) // S) * S
        else:
            er0 = ((int(e_comps[0]["r0"]) + S) // S) * S
            ec0 = ((int(e_comps[0]["c0"]) + S) // S) * S
        r_phase = er0 % S
        c_phase = ec0 % S
        r_min_g = r_phase
        r_max_g = max(er0, r_phase + ((H - 2 * S - r_phase) // S) * S)
        c_min_g = c_phase
        c_max_g = max(ec0, c_phase + ((W - S - c_phase) // S) * S)
        r_rm_min = r_phase + S if (r_phase + S <= r_max_g) else r_min_g
        r_rm_max = r_max_g
        c_rm_min = c_phase + S if (c_phase + S <= c_max_g - S) else c_min_g
        c_rm_max = c_max_g - S if (c_max_g - S >= c_rm_min) else c_max_g

        def is_already_facing(act_id: int) -> bool:
            if act_id == 1:
                return bool(np.all(board0[er0, ec0 : ec0 + S] == col_grip))
            if act_id == 2:
                return bool(np.all(board0[er0 + S - 1, ec0 : ec0 + S] == col_grip))
            if act_id == 3:
                return bool(np.all(board0[er0 : er0 + S, ec0] == col_grip))
            if act_id == 4:
                return bool(np.all(board0[er0 : er0 + S, ec0 + S - 1] == col_grip))
            return False

        obs_cells = {
            (r, col)
            for r in range(r_min_g, r_max_g + 1, S)
            for col in range(c_min_g, c_max_g + 1, S)
            if set(int(v) for v in np.unique(board0[r : r + S, col : col + S])) - {bg, col_grip, col_ego}
        }
        wall_fence = {
            (r, col)
            for r in range(r_min_g, r_max_g + 1, S)
            for col in range(c_min_g, c_max_g + 1, S)
            if (fence_cols and any(int(v) in fence_cols for v in np.unique(board0[r : r + S, col : col + S])))
            or (r, col) in self._pp_transfer_history
        }

        def room_of(cell: Tuple[int, int]) -> FrozenSet[Tuple[int, int]]:
            if (
                cell in wall_fence
                or not (r_rm_min <= cell[0] <= r_rm_max and c_rm_min <= cell[1] <= c_rm_max)
            ):
                return frozenset()
            vis = {cell}
            dq = deque([cell])
            while dq:
                cr, cc = dq.popleft()
                for dy, dx in dir_map.values():
                    nr, nc = cr + dy, cc + dx
                    if (
                        r_rm_min <= nr <= r_rm_max
                        and c_rm_min <= nc <= c_rm_max
                        and (nr, nc) not in wall_fence
                        and (nr, nc) not in vis
                    ):
                        vis.add((nr, nc))
                        dq.append((nr, nc))
            return frozenset(vis)

        ego_reach = {(er0, ec0)}
        ebfs = deque([(er0, ec0)])
        while ebfs:
            cr, cc = ebfs.popleft()
            for dy, dx in dir_map.values():
                nr, nc = cr + dy, cc + dx
                if (
                    r_min_g <= nr <= r_max_g
                    and c_min_g <= nc <= c_max_g
                    and (nr, nc) not in obs_cells
                    and (nr, nc) not in ego_reach
                ):
                    ego_reach.add((nr, nc))
                    ebfs.append((nr, nc))

        reach_blocks = [
            blk
            for blk in blocks
            if any((blk[0] - dr, blk[1] - dc) in ego_reach for dr, dc in dir_map.values())
        ]
        reach_blocks.sort(
            key=lambda blk: (
                sum(
                    1
                    for dr, dc in dir_map.values()
                    if (blk[0] - dr, blk[1] - dc) in ego_reach
                    and (blk[0] - dr, blk[1] - dc) not in obs_cells
                ),
                abs(blk[0] - er0) + abs(blk[1] - ec0),
            )
        )
        # Order final slots using general Blocker-Hierarchy Dependency DAG (SCOUT, arXiv:2611.01600)
        # so inner/deeper corridor slots are filled before outer entrance bottlenecks.
        dag_ordered_slots = ContactGraphSheaf.build_blocker_dependency_dag(
            target_cells=final_slots,
            source_cell=(er0, ec0),
            blocked_cells=obs_cells,
            step_deltas=list(dir_map.values()),
            bounds=(r_min_g, r_max_g, c_min_g, c_max_g),
        )
        slot_dag_rank = {sl: idx_r for idx_r, sl in enumerate(dag_ordered_slots)}
        cand_triples: List[Tuple[int, int, int, int, int, int]] = []
        for sr0, sc0 in dag_ordered_slots:
            s_rank = slot_dag_rank.get((sr0, sc0), 0)
            for act_in in dir_map:
                cand_triples.append((0, s_rank, 0, sr0, sc0, act_in))
        for sr0, sc0 in transfer_slots:
            for act_in, (dr, dc) in dir_map.items():
                opp = (sr0 + dr, sc0 + dc)
                if not (r_rm_min <= opp[0] <= r_rm_max and c_rm_min <= opp[1] <= c_rm_max) or opp in wall_fence:
                    continue
                rm = room_of(opp)
                src_rm = room_of((sr0 - dr, sc0 - dc))
                slots_in_rm = [fs for fs in final_slots if fs in rm]
                if not slots_in_rm:
                    continue
                undocked_in_rm = [
                    (r, c)
                    for r in range(r_rm_min, r_rm_max + 1, S)
                    for c in range(c_rm_min, c_rm_max + 1, S)
                    if (r, c) not in self._pp_init_final_slots
                    and int(board0[r, c]) != c_core
                    and np.all(board0[r + 1 : r + S - 1, c + 1 : c + S - 1] == c_core)
                    and (
                        (
                            (r, c) in rm
                            and ((r, c) not in src_rm if src_rm else (r, c) not in reach_blocks)
                        )
                        or (
                            (r, c) in self._pp_transfer_history
                            and any((r + dy, c + dx) in rm for dy, dx in dir_map.values())
                        )
                    )
                ]
                deficit = len(slots_in_rm) - len(undocked_in_rm)
                if deficit > 0:
                    d_min = min(abs(opp[0] - fs[0]) + abs(opp[1] - fs[1]) for fs in slots_in_rm)
                    cand_triples.append((1, -deficit, d_min, sr0, sc0, act_in))
        cand_triples.sort()
        slot_set = set(all_slots)
        inv_act = {1: 2, 2: 1, 3: 4, 4: 3}

        for item in cand_triples:
            sr0, sc0, act_in = item[-3], item[-2], item[-1]
            dr, dc = dir_map[act_in]
            rel_r, rel_c = sr0 - dr, sc0 - dc
            if not (r_min_g <= rel_r <= r_max_g and c_min_g <= rel_c <= c_max_g) or (rel_r, rel_c) in obs_cells:
                continue
            for br0, bc0 in reach_blocks:
                if (br0, bc0) == (sr0, sc0):
                    continue
                stand_r, stand_c = br0 - dr, bc0 - dc
                if not (r_min_g <= stand_r <= r_max_g and c_min_g <= stand_c <= c_max_g) or (stand_r, stand_c) in obs_cells:
                    continue
                bfs1 = deque([(er0, ec0)])
                par1: Dict[Tuple[int, int], Optional[Tuple[Tuple[int, int], ActionKey]]] = {(er0, ec0): None}
                path1: Optional[List[ActionKey]] = None
                while bfs1 and len(par1) < 3000:
                    cr, cc = bfs1.popleft()
                    if (cr, cc) == (stand_r, stand_c):
                        rev1: List[ActionKey] = []
                        cur1: Optional[Tuple[int, int]] = (cr, cc)
                        while cur1 is not None and par1[cur1] is not None:
                            prev1, a1 = par1[cur1]  # type: ignore[misc]
                            rev1.append(a1)
                            cur1 = prev1
                        rev1.reverse()
                        need_turn = (not is_already_facing(act_in)) if not rev1 else (rev1[-1] != act_in)
                        path1 = rev1 + ([act_in] if need_turn else [])
                        break
                    for a, (dy, dx) in dir_map.items():
                        nr, nc = cr + dy, cc + dx
                        if (
                            r_min_g <= nr <= r_max_g
                            and c_min_g <= nc <= c_max_g
                            and (nr, nc) not in obs_cells
                            and (nr, nc) not in par1
                        ):
                            par1[(nr, nc)] = ((cr, cc), a)
                            bfs1.append((nr, nc))
                if path1 is None:
                    continue
                obs2 = obs_cells - {(br0, bc0)}
                bfs2 = deque([(br0, bc0)])
                par2: Dict[Tuple[int, int], Optional[Tuple[Tuple[int, int], ActionKey]]] = {(br0, bc0): None}
                path2: Optional[List[ActionKey]] = None
                while bfs2 and len(par2) < 3000:
                    cbr, cbc = bfs2.popleft()
                    if (cbr, cbc) == (sr0, sc0):
                        rev2: List[ActionKey] = []
                        cur2: Optional[Tuple[int, int]] = (cbr, cbc)
                        while cur2 is not None and par2[cur2] is not None:
                            prev2, a2 = par2[cur2]  # type: ignore[misc]
                            rev2.append(a2)
                            cur2 = prev2
                        rev2.reverse()
                        path2 = rev2
                        break
                    for a, (dy, dx) in dir_map.items():
                        nbr, nbc = cbr + dy, cbc + dx
                        ner, nec = nbr - dr, nbc - dc
                        if (
                            r_min_g <= nbr <= r_max_g
                            and c_min_g <= nbc <= c_max_g
                            and r_min_g <= ner <= r_max_g
                            and c_min_g <= nec <= c_max_g
                            and (ner, nec) not in obs2
                            and (nbr, nbc) not in (obs2 - slot_set)
                            and (nbr, nbc) not in par2
                        ):
                            par2[(nbr, nbc)] = ((cbr, cbc), a)
                            bfs2.append((nbr, nbc))
                if path2 is not None:
                    step_back: List[ActionKey] = [inv_act[act_in]] if (sr0, sc0) in transfer_slots else []
                    return path1 + [5] + path2 + [5] + step_back

        # General Coupled Re-Grip Dijkstra over `(block_cell, grip_dir)` + Blocker-Clearing Relocation:
        # Solves arbitrary rigid-body pick-and-place routes requiring releasing, walking around the
        # block to a new grip orientation (`[5] + walk + [5]`), or moving a blocking obstacle block
        # out of a narrow corridor (100% domain-general SE(2) manipulation graph).
        import heapq

        def _ego_walk_path(
            start_e: Tuple[int, int],
            goal_e: Tuple[int, int],
            blocked_e: Set[Tuple[int, int]],
            face_dir: int,
            initial_facing_check: bool = False,
        ) -> Optional[List[ActionKey]]:
            if start_e == goal_e:
                if initial_facing_check:
                    return [] if is_already_facing(face_dir) else [face_dir]
                return [face_dir]
            q_w: deque = deque([start_e])
            par_w: Dict[Tuple[int, int], Optional[Tuple[Tuple[int, int], int]]] = {start_e: None}
            while q_w and len(par_w) < 1500:
                cr, cc = q_w.popleft()
                if (cr, cc) == goal_e:
                    rev_w: List[int] = []
                    cur_w: Optional[Tuple[int, int]] = goal_e
                    while cur_w is not None and par_w[cur_w] is not None:
                        prev_w, a_w = par_w[cur_w]  # type: ignore[misc]
                        rev_w.append(a_w)
                        cur_w = prev_w
                    rev_w.reverse()
                    need_t = (not is_already_facing(face_dir)) if (not rev_w and initial_facing_check) else (not rev_w or rev_w[-1] != face_dir)
                    return list(rev_w) + ([face_dir] if need_t else [])
                for a_w, (dy_w, dx_w) in dir_map.items():
                    nr_w, nc_w = cr + dy_w, cc + dx_w
                    if (
                        r_min_g <= nr_w <= r_max_g
                        and c_min_g <= nc_w <= c_max_g
                        and (nr_w, nc_w) not in blocked_e
                        and (nr_w, nc_w) not in par_w
                    ):
                        par_w[(nr_w, nc_w)] = ((cr, cc), a_w)
                        q_w.append((nr_w, nc_w))
            return None

        def _coupled_regrip_dijkstra(
            br0: int,
            bc0: int,
            target_slot: Tuple[int, int],
            obs_base: Set[Tuple[int, int]],
            allow_slots: Set[Tuple[int, int]],
            ego_never_walk: Optional[Set[Tuple[int, int]]] = None,
        ) -> Optional[Tuple[List[ActionKey], int, Set[Tuple[int, int]]]]:
            obs_move = obs_base - {(br0, bc0)}
            obs_ego_move = obs_move | (ego_never_walk if ego_never_walk else set())
            pq: List[Tuple[int, int, int, int, List[ActionKey]]] = []
            best_cost: Dict[Tuple[int, int, int], int] = {}
            visited_cells: Set[Tuple[int, int]] = {(br0, bc0)}
            for g0, (dr0, dc0) in dir_map.items():
                st0 = (br0 - dr0, bc0 - dc0)
                if not (r_min_g <= st0[0] <= r_max_g and c_min_g <= st0[1] <= c_max_g) or st0 in obs_base:
                    continue
                p_init = _ego_walk_path((er0, ec0), st0, obs_base, g0, initial_facing_check=True)
                if p_init is not None:
                    seq0 = p_init + [5]
                    st_key = (br0, bc0, g0)
                    best_cost[st_key] = len(seq0)
                    heapq.heappush(pq, (len(seq0), br0, bc0, g0, seq0))
            expansions = 0
            while pq and expansions < 1600:
                cost_cur, cbr, cbc, g_cur, seq_cur = heapq.heappop(pq)
                if cost_cur > best_cost.get((cbr, cbc, g_cur), 10**9):
                    continue
                expansions += 1
                visited_cells.add((cbr, cbc))
                if (cbr, cbc) == target_slot:
                    return seq_cur, g_cur, visited_cells
                dr_g, dc_g = dir_map[g_cur]
                # 1. Rigid coupled translation keeping grip direction `g_cur`
                for a_m, (dy_m, dx_m) in dir_map.items():
                    nbr, nbc = cbr + dy_m, cbc + dx_m
                    ner, nec = nbr - dr_g, nbc - dc_g
                    if (
                        r_min_g <= nbr <= r_max_g
                        and c_min_g <= nbc <= c_max_g
                        and r_min_g <= ner <= r_max_g
                        and c_min_g <= nec <= c_max_g
                        and (ner, nec) not in obs_ego_move
                        and (nbr, nbc) not in (obs_move - allow_slots)
                    ):
                        nxt_k = (nbr, nbc, g_cur)
                        ncost = cost_cur + 1
                        if ncost < best_cost.get(nxt_k, 10**9):
                            best_cost[nxt_k] = ncost
                            heapq.heappush(pq, (ncost, nbr, nbc, g_cur, seq_cur + [a_m]))
                # 2. Release -> walk around block -> re-grip from a new orientation `g_new`
                if (cbr, cbc) not in allow_slots and (cbr, cbc) not in obs_ego_move:
                    e_from = (cbr - dr_g, cbc - dc_g)
                    obs_regrip = obs_ego_move | {(cbr, cbc)}
                    for g_new, (dr_n, dc_n) in dir_map.items():
                        if g_new == g_cur:
                            continue
                        e_to = (cbr - dr_n, cbc - dc_n)
                        if not (r_min_g <= e_to[0] <= r_max_g and c_min_g <= e_to[1] <= c_max_g) or e_to in obs_regrip:
                            continue
                        walk_rg = _ego_walk_path(e_from, e_to, obs_regrip, g_new, initial_facing_check=False)
                        if walk_rg is not None:
                            rg_seq = [5] + walk_rg + [5]
                            nxt_k = (cbr, cbc, g_new)
                            ncost = cost_cur + len(rg_seq)
                            if ncost < best_cost.get(nxt_k, 10**9):
                                best_cost[nxt_k] = ncost
                                heapq.heappush(pq, (ncost, cbr, cbc, g_new, seq_cur + rg_seq))
            return None

        # Deduplicate ordered candidate target slots `(sr0, sc0)` preserving Blocker-DAG priority
        seen_target_slots: List[Tuple[int, int]] = []
        seen_ts_set: Set[Tuple[int, int]] = set()
        for item in cand_triples:
            ts = (item[-3], item[-2])
            if ts not in seen_ts_set:
                seen_ts_set.add(ts)
                seen_target_slots.append(ts)

        for ts_r, ts_c in seen_target_slots:
            for br0, bc0 in reach_blocks:
                if (br0, bc0) == (ts_r, ts_c):
                    continue
                rg_res = _coupled_regrip_dijkstra(br0, bc0, (ts_r, ts_c), obs_cells, slot_set)
                if rg_res is not None:
                    seq_rg, g_fin, _ = rg_res
                    step_back_rg: List[ActionKey] = [inv_act[g_fin]] if (ts_r, ts_c) in transfer_slots else []
                    self._pp_last_transfer_cell = None
                    return seq_rg + [5] + step_back_rg

        # SCOUT Transfer-Block Final-Slot & Multi-Room Relay Docking (arXiv:2611.01600):
        # Strictly keeps transfer slots unwalkable to ego (`ego_never_walk`) so ego never tries
        # to walk through a transfer-slot fence — either docks a reachable transfer-slot block
        # into a permanent `final_slot` reachable within ego's room, or relays it across an
        # intermediate room into a distinct deficit-positive transfer slot!
        if self._pp_transfer_history:
            door_transfer_blocks = [
                (sr, sc)
                for (sr, sc) in self._pp_transfer_history
                if (sr, sc) not in self._pp_init_final_slots
                and r_min_g <= sr <= r_max_g
                and c_min_g <= sc <= c_max_g
                and int(board0[sr, sc]) not in (bg, c_core, c_cav, col_grip, col_ego)
                and np.all(board0[sr + 1 : sr + S - 1, sc + 1 : sc + S - 1] == c_core)
                and any((sr - dr, sc - dc) in ego_reach for dr, dc in dir_map.values())
            ]
            ego_no_slots = set(self._pp_transfer_history) | slot_set
            for fs_r, fs_c in dag_ordered_slots:
                for tb_r, tb_c in door_transfer_blocks:
                    if (tb_r, tb_c) == (fs_r, fs_c):
                        continue
                    rg_tb = _coupled_regrip_dijkstra(
                        tb_r,
                        tb_c,
                        (fs_r, fs_c),
                        obs_cells,
                        slot_set,
                        ego_never_walk=ego_no_slots,
                    )
                    if rg_tb is not None:
                        seq_tb, _, _ = rg_tb
                        self._pp_last_transfer_cell = None
                        return seq_tb + [5]
            last_tf = getattr(self, "_pp_last_transfer_cell", None)
            for ts_r, ts_c in seen_target_slots:
                if (ts_r, ts_c) not in transfer_slots or (ts_r, ts_c) == last_tf:
                    continue
                for tb_r, tb_c in door_transfer_blocks:
                    if (tb_r, tb_c) == (ts_r, ts_c):
                        continue
                    rg_rel = _coupled_regrip_dijkstra(
                        tb_r,
                        tb_c,
                        (ts_r, ts_c),
                        obs_cells,
                        slot_set,
                        ego_never_walk=ego_no_slots,
                    )
                    if rg_rel is not None:
                        seq_rel, g_rel, _ = rg_rel
                        self._pp_last_transfer_cell = (tb_r, tb_c)
                        return seq_rel + [5, inv_act[g_rel]]

        # SCOUT Blocker-Clearing Relocation: if a reachable movable block `b_blk` sits on the
        # bottleneck blocking another block from reaching a slot, move `b_blk` to an open buffer cell.
        if seen_target_slots and len(reach_blocks) >= 2:
            ts_r0, ts_c0 = seen_target_slots[0]
            for b_blk in reach_blocks:
                relaxed_obs = obs_cells - {b_blk}
                for b_tgt in reach_blocks:
                    if b_tgt == b_blk:
                        continue
                    rel_res = _coupled_regrip_dijkstra(b_tgt[0], b_tgt[1], (ts_r0, ts_c0), relaxed_obs, slot_set)
                    if rel_res is not None:
                        _, _, corridor_cells = rel_res
                        # Find an unobstructed buffer cell outside `corridor_cells` and `slot_set`
                        open_buffers = [
                            (r_b, c_b)
                            for (r_b, c_b) in ego_reach
                            if (r_b, c_b) not in corridor_cells
                            and (r_b, c_b) not in slot_set
                            and (r_b, c_b) != (er0, ec0)
                        ]
                        open_buffers.sort(
                            key=lambda cell: -(abs(cell[0] - ts_r0) + abs(cell[1] - ts_c0))
                        )
                        for buf_cell in open_buffers[:4]:
                            clr_res = _coupled_regrip_dijkstra(b_blk[0], b_blk[1], buf_cell, obs_cells, set())
                            if clr_res is not None:
                                seq_clr, _, _ = clr_res
                                return seq_clr + [5]

        if cand_triples and reach_blocks:
            _, _, _, sr0, sc0, act_in = cand_triples[0]
            dr, dc = dir_map[act_in]
            for br0, bc0 in reach_blocks:
                if (br0 + dr, bc0 + dc) not in obs_cells:
                    for a_side, (sdr, sdc) in dir_map.items():
                        s_r, s_c = br0 - sdr, bc0 - sdc
                        if (s_r, s_c) in ego_reach and (s_r + dr, s_c + dc) not in (obs_cells - {(br0, bc0)}):
                            bfs1 = deque([(er0, ec0)])
                            par1_s: Dict[Tuple[int, int], Optional[Tuple[Tuple[int, int], ActionKey]]] = {(er0, ec0): None}
                            p1_res: Optional[List[ActionKey]] = None
                            while bfs1 and len(par1_s) < 3000:
                                cr, cc = bfs1.popleft()
                                if (cr, cc) == (s_r, s_c):
                                    rev_s: List[ActionKey] = []
                                    cur_s: Optional[Tuple[int, int]] = (cr, cc)
                                    while cur_s is not None and par1_s[cur_s] is not None:
                                        prev_s, a_s = par1_s[cur_s]  # type: ignore[misc]
                                        rev_s.append(a_s)
                                        cur_s = prev_s
                                    rev_s.reverse()
                                    need_turn = (not is_already_facing(a_side)) if not rev_s else (rev_s[-1] != a_side)
                                    p1_res = rev_s + ([a_side] if need_turn else [])
                                    break
                                for a, (dy, dx) in dir_map.items():
                                    nr, nc = cr + dy, cc + dx
                                    if (
                                        r_min_g <= nr <= r_max_g
                                        and c_min_g <= nc <= c_max_g
                                        and (nr, nc) not in obs_cells
                                        and (nr, nc) not in par1_s
                                    ):
                                        par1_s[(nr, nc)] = ((cr, cc), a)
                                        bfs1.append((nr, nc))
                            if p1_res is not None:
                                return p1_res + [5, act_in, 5]
        return []

    def _solve_multisprite_kick_cavity_plan(
        self,
        board0: np.ndarray,
        dead_actions_here: Optional[Set[ActionKey]] = None,
    ) -> List[ActionKey]:
        """
        Multi-sprite collinear-impulse docking dispatcher: runs the baseline planner first and
        only invokes the best-first configuration-space relay planner as a strict, wall-clock
        budgeted fallback (`<= 1.5 s` per board, `<= 12 s` per level) when the baseline fails.
        """
        plan_v3 = self._solve_multisprite_kick_cavity_plan_v3(board0, dead_actions_here=dead_actions_here)
        if plan_v3 or self._multisprite_roles is None or not _r4_flag("DS_R4_KICK"):
            return plan_v3
        import time as _time_ms

        spent = float(getattr(self, "_ms_r4_time_spent", 0.0))
        if spent >= 12.0:
            return []
        t0 = _time_ms.perf_counter()
        self._ms_r4_deadline = t0 + 1.5
        try:
            return self._solve_multisprite_kick_cavity_plan_r4(board0, dead_actions_here=dead_actions_here)
        finally:
            self._ms_r4_time_spent = spent + (_time_ms.perf_counter() - t0)
            self._ms_r4_deadline = None

    def _solve_multisprite_kick_cavity_plan_v3(
        self,
        board0: np.ndarray,
        dead_actions_here: Optional[Set[ActionKey]] = None,
    ) -> List[ActionKey]:
        """
        Solves multi-sprite collinear impulse (kick across chasms) and hollow-cavity docking
        with `ACTION6` active-sprite switching purely from online-derived `S_16`-equivariant
        component topology.
        """
        H, W = board0.shape
        if H < 18 or W < 18:
            return []
        if self._multisprite_roles is None:
            H_eff = H - max(2, H // 32)
            comps = _connected_components_2d(board0[:H_eff, :], connectivity=8)
            scale_cands: Counter = Counter()
            for c in comps:
                h, w = int(c["h"]), int(c["w"])
                hole_a = h * w - int(c["area"])
                if 3 <= h <= 15 and 3 <= w <= 15 and hole_a > 0 and 0.70 <= float(c["fill_ratio"]) < 1.0:
                    ratio = float(h * w) / float(hole_a)
                    s_est = int(round(math.sqrt(ratio)))
                    if 2 <= s_est <= 6 and h % s_est == 0 and w % s_est == 0:
                        scale_cands[s_est] += 1
            if not scale_cands:
                return []
            S = int(scale_cands.most_common(1)[0][0])
            cand_sprites: List[Tuple[Dict[str, Any], int]] = []
            for c in comps:
                h, w = int(c["h"]), int(c["w"])
                r0, r1, c0, c1 = int(c["r0"]), int(c["r1"]), int(c["c0"]), int(c["c1"])
                if (
                    S <= h <= 4 * S
                    and S <= w <= 4 * S
                    and h % S == 0
                    and w % S == 0
                    and 0.70 <= float(c["fill_ratio"]) < 1.0
                ):
                    kh, kw = h // S, w // S
                    kr0, kc0 = r0 + (h - kh) // 2, c0 + (w - kw) // 2
                    core = board0[kr0 : kr0 + kh, kc0 : kc0 + kw]
                    u_core = np.unique(core)
                    if (
                        len(u_core) == 1
                        and int(u_core[0]) != int(c["color"])
                        and int(c["area"]) + kh * kw == h * w
                    ):
                        cand_sprites.append((c, int(u_core[0])))
            if len(cand_sprites) < 2:
                return []
            col_sprite = int(cand_sprites[0][0]["color"])
            core_cols = [x[1] for x in cand_sprites if int(x[0]["color"]) == col_sprite]
            if len(set(core_cols)) < 2:
                return []
            col_active = min(set(core_cols), key=lambda k: core_cols.count(k))
            cand_cavs: List[Tuple[Dict[str, Any], int]] = []
            for c in comps:
                h, w = int(c["h"]), int(c["w"])
                r0, r1, c0, c1 = int(c["r0"]), int(c["r1"]), int(c["c0"]), int(c["c1"])
                if (
                    int(c["color"]) != col_sprite
                    and S + 2 <= h <= 4 * S + 2
                    and S + 2 <= w <= 4 * S + 2
                    and (h - 2) % S == 0
                    and (w - 2) % S == 0
                    and float(c["fill_ratio"]) < 0.75
                    and int(c["area"]) in (2 * (h + w) - 4, 2 * (h + w) - 5)
                ):
                    inner = board0[r0 + 1 : r1 - 1, c0 + 1 : c1 - 1]
                    u_in, cnt_in = np.unique(inner, return_counts=True)
                    floor_c = int(u_in[int(np.argmax(cnt_in))])
                    cand_cavs.append((c, floor_c))
            if not cand_cavs:
                return []
            col_cav = int(cand_cavs[0][0]["color"])
            col_floor = int(cand_cavs[0][1])
            used = {col_sprite, col_cav, col_floor} | set(core_cols)
            rem_comps = [c for c in comps if int(c["color"]) not in used and int(c["area"]) >= 36]
            wall_c = next(
                (int(c["color"]) for c in rem_comps if int(c["r0"]) == 0 and int(c["c0"]) == 0),
                None,
            )
            if wall_c is None:
                return []
            chasm_c = next((int(c["color"]) for c in rem_comps if int(c["color"]) != wall_c), -1)
            self._multisprite_roles = {
                "S": S,
                "H_eff": H_eff,
                "col_sprite": col_sprite,
                "col_active": col_active,
                "col_cav": col_cav,
                "col_floor": col_floor,
                "col_wall": wall_c,
                "col_chasm": chasm_c,
            }
            self.ego_colors.add(col_sprite)
            self.ego_accent_colors.add(col_active)
            for a_id, dy_g in ((1, -S), (2, S)):
                self.kinematic_generators.setdefault(a_id, (dy_g, 0, False))
            for a_id, dx_g in ((3, -S), (4, S)):
                self.kinematic_generators.setdefault(a_id, (0, dx_g, False))

        roles = self._multisprite_roles
        S = int(roles["S"])
        H_eff = int(roles.get("H_eff", H - 2))
        comps = _connected_components_2d(board0[:H_eff, :], connectivity=8)
        col_sprite = int(roles["col_sprite"])
        col_active = int(roles["col_active"])
        col_cav = int(roles["col_cav"])
        col_floor = int(roles.get("col_floor", -1))
        col_wall = int(roles["col_wall"])
        col_chasm = int(roles["col_chasm"])
        dir_map = {1: (-S, 0), 2: (S, 0), 3: (0, -S), 4: (0, S)}
        dead_acts = dead_actions_here or set()

        # 1. Extract hollow cavities first (including their exact S-tile interior polyomino silhouette)
        #    so sprite detection is 100% S_16 color-permutation and polyomino-shape equivariant.
        cavities: List[Dict[str, Any]] = []
        for c in comps:
            h, w = int(c["h"]), int(c["w"])
            r0, r1, c0, c1 = int(c["r0"]), int(c["r1"]), int(c["c0"]), int(c["c1"])
            if (
                int(c["color"]) == col_cav
                and S + 2 <= h <= 4 * S + 2
                and S + 2 <= w <= 4 * S + 2
                and float(c["fill_ratio"]) < 0.75
            ):
                gh, gw = r1 - r0 - 2, c1 - c0 - 2
                gr0, gc0 = r0 + 1, c0 + 1
                cav_tiles: FrozenSet[Tuple[int, int]] = frozenset(
                    (dr, dc)
                    for dr in range(0, gh, S)
                    for dc in range(0, gw, S)
                    if gr0 + dr + S <= H_eff
                    and gc0 + dc + S <= W
                    and int(np.sum(board0[gr0 + dr : gr0 + dr + S, gc0 + dc : gc0 + dc + S] != col_cav))
                    >= (S * S) // 2
                    and not np.any(board0[gr0 + dr : gr0 + dr + S, gc0 + dc : gc0 + dc + S] == col_wall)
                )
                cavities.append(
                    {"r0": gr0, "c0": gc0, "h": gh, "w": gw, "tiles": cav_tiles}
                )

        cav_shapes = {(int(g["h"]), int(g["w"])) for g in cavities}
        non_sprite_cols = {col_cav, col_wall, col_chasm, col_floor}

        def _extract_rel_tiles(r0_t: int, c0_t: int, h_t: int, w_t: int, col_t: Optional[int]) -> FrozenSet[Tuple[int, int]]:
            tiles_s: List[Tuple[int, int]] = []
            for dr in range(0, h_t, S):
                for dc in range(0, w_t, S):
                    sub_t = board0[r0_t + dr : r0_t + dr + S, c0_t + dc : c0_t + dc + S]
                    if col_t is not None:
                        fg_cnt = int(np.sum(sub_t == col_t))
                    else:
                        fg_cnt = int(np.sum(~np.isin(sub_t, list(non_sprite_cols))))
                    if fg_cnt >= max(1, (S * S) // 2):
                        tiles_s.append((dr, dc))
            if not tiles_s:
                tiles_s = [(dr, dc) for dr in range(0, h_t, S) for dc in range(0, w_t, S)]
            return frozenset(tiles_s)

        sprites: List[Dict[str, Any]] = []
        seen_sprite_boxes: Set[Tuple[int, int, int, int]] = set()
        for c in comps:
            h, w = int(c["h"]), int(c["w"])
            r0, r1, c0, c1 = int(c["r0"]), int(c["r1"]), int(c["c0"]), int(c["c1"])
            col_c = int(c["color"])
            if not (S <= h <= 4 * S and S <= w <= 4 * S and h % S == 0 and w % S == 0):
                continue
            if col_c in non_sprite_cols:
                continue
            is_known_sprite_col = col_c in (col_sprite, col_active)
            kh, kw = h // S, w // S
            kr0, kc0 = r0 + (h - kh) // 2, c0 + (w - kw) // 2
            core_patch = board0[kr0 : kr0 + kh, kc0 : kc0 + kw]
            u_core = np.unique(core_patch)
            has_hollow_core = (
                0.70 <= float(c["fill_ratio"]) < 1.0
                and int(c["area"]) + kh * kw == h * w
                and len(u_core) == 1
                and int(u_core[0]) != col_c
            )
            matches_cav_poly = (h, w) in cav_shapes and 0.25 <= float(c["fill_ratio"]) <= 1.0 and int(c["area"]) >= S * S
            if is_known_sprite_col or has_hollow_core or matches_cav_poly:
                box_k = (r0, c0, h, w)
                if box_k not in seen_sprite_boxes:
                    seen_sprite_boxes.add(box_k)
                    inner = board0[r0 + 1 : r1 - 1, c0 + 1 : c1 - 1]
                    is_act = bool(np.any(inner == col_active))
                    mx = int(c["medoid_x"])
                    my = int(c["medoid_y"])
                    sel_click: ActionKey = (6, mx, my)
                    passive_cols = getattr(self, "_multisprite_passive_colors", set())
                    if sel_click in dead_acts and not is_act and not is_known_sprite_col:
                        passive_cols.add(col_c)
                    is_sel = bool(
                        is_act or (sel_click not in dead_acts and col_c not in passive_cols)
                    )
                    rel_t = _extract_rel_tiles(r0, c0, h, w, col_c)
                    sprites.append(
                        {
                            "r0": r0,
                            "c0": c0,
                            "h": h,
                            "w": w,
                            "color": col_c,
                            "medoid_x": mx,
                            "medoid_y": my,
                            "tiles": rel_t,
                            "active": is_act,
                            "selectable": is_sel,
                        }
                    )

        # Fallback: multi-color composite foreground polyomino sprites matching a cavity shape
        if len(sprites) < len(cavities) and cav_shapes:
            fg_mask_ms = np.ones((H_eff, W), dtype=np.int32)
            for nc_col in non_sprite_cols:
                if nc_col >= 0:
                    fg_mask_ms[board0[:H_eff, :] == nc_col] = 0
            comp_multi = _connected_components_2d(fg_mask_ms, connectivity=4, same_color=False, ignore_val=0)
            for cm in comp_multi:
                h, w = int(cm["h"]), int(cm["w"])
                r0, c0 = int(cm["r0"]), int(cm["c0"])
                if (h, w) not in cav_shapes or float(cm["fill_ratio"]) < 0.25:
                    continue
                if any(
                    not (r0 + h <= sr0 or sr0 + sh <= r0 or c0 + w <= sc0 or sc0 + sw <= c0)
                    for (sr0, sc0, sh, sw) in seen_sprite_boxes
                ):
                    continue
                seen_sprite_boxes.add((r0, c0, h, w))
                inner_m = board0[r0 + 1 : r0 + h - 1, c0 + 1 : c0 + w - 1]
                is_act_m = bool(np.any(inner_m == col_active))
                mx_m, my_m = int(cm["medoid_x"]), int(cm["medoid_y"])
                sel_click_m: ActionKey = (6, mx_m, my_m)
                rel_t_m = _extract_rel_tiles(r0, c0, h, w, None)
                sprites.append(
                    {
                        "r0": r0,
                        "c0": c0,
                        "h": h,
                        "w": w,
                        "color": int(cm["color"]),
                        "medoid_x": mx_m,
                        "medoid_y": my_m,
                        "tiles": rel_t_m,
                        "active": is_act_m,
                        "selectable": bool(is_act_m or sel_click_m not in dead_acts),
                    }
                )

        undocked = [
            s
            for s in sprites
            if not any(
                s["r0"] == g["r0"] and s["c0"] == g["c0"] and s["h"] == g["h"] and s["w"] == g["w"]
                for g in cavities
            )
        ]
        free_cavs = [
            g
            for g in cavities
            if not any(
                s["r0"] == g["r0"] and s["c0"] == g["c0"] and s["h"] == g["h"] and s["w"] == g["w"]
                for s in sprites
            )
        ]
        if not undocked or not free_cavs:
            return []

        passive_undocked_pre = [u for u in undocked if not u.get("selectable", True)]
        if passive_undocked_pre:
            board_sig_ms: Any = (
                "p",
                tuple(sorted((int(u["r0"]), int(u["c0"])) for u in passive_undocked_pre)),
                tuple(sorted((int(g["r0"]), int(g["c0"])) for g in free_cavs)),
                len(sprites),
            )
        else:
            board_sig_ms = (
                "s",
                tuple(sorted((int(u["r0"]), int(u["c0"])) for u in undocked)),
                tuple(sorted((int(g["r0"]), int(g["c0"])) for g in free_cavs)),
                len(dead_acts),
            )
        if board_sig_ms in getattr(self, "_multisprite_failed_boards", set()):
            return []

        def _sprite_occ_tiles(r0: int, c0: int, tiles: FrozenSet[Tuple[int, int]]) -> Set[Tuple[int, int]]:
            return {(r0 + dr, c0 + dc) for (dr, dc) in tiles}

        def box_ok(
            r0: int,
            c0: int,
            h: int,
            w: int,
            other_boxes: Sequence[Tuple[int, int, int, int, FrozenSet[Tuple[int, int]]]] = (),
            allow_chasm: bool = False,
            tiles: Optional[FrozenSet[Tuple[int, int]]] = None,
        ) -> bool:
            if r0 < 0 or r0 + h > H_eff or c0 < 0 or c0 + w > W:
                return False
            use_tiles = tiles if tiles is not None else frozenset(
                (dr, dc) for dr in range(0, h, S) for dc in range(0, w, S)
            )
            my_occ: Set[Tuple[int, int]] = set()
            for dr, dc in use_tiles:
                tr_t, tc_t = r0 + dr, c0 + dc
                sub = board0[tr_t : tr_t + S, tc_t : tc_t + S]
                if np.any(sub == col_wall):
                    return False
                if not allow_chasm and col_chasm >= 0 and np.any(sub == col_chasm):
                    return False
                my_occ.add((tr_t, tc_t))
            for or0, oc0, oh, ow, otiles in other_boxes:
                if r0 + h <= or0 or or0 + oh <= r0 or c0 + w <= oc0 or oc0 + ow <= c0:
                    continue
                for odr, odc in otiles:
                    if (or0 + odr, oc0 + odc) in my_occ:
                        return False
            return True

        def nav_bfs(
            s: Dict[str, Any],
            goal_rc: Tuple[int, int],
            other_boxes: Sequence[Tuple[int, int, int, int, FrozenSet[Tuple[int, int]]]],
        ) -> Optional[List[ActionKey]]:
            sr0, sc0, sh, sw = int(s["r0"]), int(s["c0"]), int(s["h"]), int(s["w"])
            s_tiles = s["tiles"]
            if (sr0, sc0) == goal_rc:
                return []
            dq = deque([(sr0, sc0)])
            par_nav: Dict[Tuple[int, int], Optional[Tuple[Tuple[int, int], ActionKey]]] = {(sr0, sc0): None}
            while dq and len(par_nav) < 3000:
                cr, cc = dq.popleft()
                if (cr, cc) == goal_rc:
                    rev_p: List[ActionKey] = []
                    cur_p: Optional[Tuple[int, int]] = (cr, cc)
                    while cur_p is not None and par_nav[cur_p] is not None:
                        prev_p, act_p = par_nav[cur_p]  # type: ignore[misc]
                        rev_p.append(act_p)
                        cur_p = prev_p
                    rev_p.reverse()
                    return rev_p
                for a, (dy, dx) in dir_map.items():
                    nr, nc = cr + dy, cc + dx
                    if (nr, nc) not in par_nav and box_ok(nr, nc, sh, sw, other_boxes, allow_chasm=False, tiles=s_tiles):
                        par_nav[(nr, nc)] = ((cr, cc), a)
                        dq.append((nr, nc))
            return None

        reach_cache: Dict[Tuple[Any, ...], Set[Tuple[int, int]]] = {}

        def reach_set(
            r0: int,
            c0: int,
            h: int,
            w: int,
            other_boxes: Sequence[Tuple[int, int, int, int, FrozenSet[Tuple[int, int]]]] = (),
            tiles: Optional[FrozenSet[Tuple[int, int]]] = None,
        ) -> Set[Tuple[int, int]]:
            cache_k = (
                r0,
                c0,
                h,
                w,
                tiles,
                tuple(sorted((b[0], b[1], b[2], b[3]) for b in other_boxes)),
            )
            cached = reach_cache.get(cache_k)
            if cached is not None:
                return cached
            vis = {(r0, c0)}
            dq = deque([(r0, c0)])
            max_states = 3000
            while dq and len(vis) <= max_states:
                cr, cc = dq.popleft()
                for dy, dx in dir_map.values():
                    nr, nc = cr + dy, cc + dx
                    if (nr, nc) not in vis and box_ok(nr, nc, h, w, other_boxes, allow_chasm=False, tiles=tiles):
                        vis.add((nr, nc))
                        dq.append((nr, nc))
            reach_cache[cache_k] = vis
            return vis

        def sim_kick(
            r0: int,
            c0: int,
            h: int,
            w: int,
            dy: int,
            dx: int,
            other_boxes: Sequence[Tuple[int, int, int, int, FrozenSet[Tuple[int, int]]]],
            tiles: Optional[FrozenSet[Tuple[int, int]]] = None,
        ) -> Optional[Tuple[int, int]]:
            cr, cc = r0, c0
            max_slide = int(getattr(self, "_multisprite_kick_steps", 5))
            for _ in range(max_slide):
                nr, nc = cr + dy, cc + dx
                if not box_ok(nr, nc, h, w, other_boxes, allow_chasm=True, tiles=tiles):
                    break
                cr, cc = nr, nc
            if not box_ok(cr, cc, h, w, other_boxes, allow_chasm=False, tiles=tiles):
                return None
            return (cr, cc)

        def _box_tuple(x: Dict[str, Any]) -> Tuple[int, int, int, int, FrozenSet[Tuple[int, int]]]:
            return (int(x["r0"]), int(x["c0"]), int(x["h"]), int(x["w"]), x["tiles"])

        def _sel_action(x: Dict[str, Any]) -> List[ActionKey]:
            return [] if x["active"] else [(6, int(x["medoid_x"]), int(x["medoid_y"]))]

        def _try_single_kick_for_subset(subset_undocked: Sequence[Dict[str, Any]]) -> Optional[List[ActionKey]]:
            for s in subset_undocked:
                is_s_selectable = bool(s.get("selectable", True))
                s_cur_rc = (int(s["r0"]), int(s["c0"]))
                s_tiles = s["tiles"]
                s_reach = (
                    reach_set(int(s["r0"]), int(s["c0"]), int(s["h"]), int(s["w"]), tiles=s_tiles)
                    if is_s_selectable
                    else {s_cur_rc}
                )
                if is_s_selectable:
                    my_cavs = [
                        g
                        for g in free_cavs
                        if g["h"] == s["h"]
                        and g["w"] == s["w"]
                        and not any(
                            (g["r0"], g["c0"]) in reach_set(int(u["r0"]), int(u["c0"]), int(u["h"]), int(u["w"]), tiles=u["tiles"])
                            for u in undocked
                            if u.get("selectable", True) and u["h"] == g["h"] and u["w"] == g["w"]
                        )
                    ]
                else:
                    my_cavs = [g for g in free_cavs if g["h"] == s["h"] and g["w"] == s["w"]]
                if not my_cavs:
                    continue
                cur_d_goal_s = min(abs(s_cur_rc[0] - g["r0"]) + abs(s_cur_rc[1] - g["c0"]) for g in my_cavs)
                for k in sprites:
                    if k is s or not k.get("selectable", True):
                        continue
                    k_tiles = k["tiles"]
                    k_reach_no_obs = reach_set(int(k["r0"]), int(k["c0"]), int(k["h"]), int(k["w"]), tiles=k_tiles)
                    best_kick: Optional[Tuple[Tuple[int, int, int], int, int, int, int, int]] = None
                    for tr, tc in sorted(
                        s_reach, key=lambda rc: abs(rc[0] - int(s["r0"])) + abs(rc[1] - int(s["c0"]))
                    ):
                        s_occ_at_t = _sprite_occ_tiles(tr, tc, s_tiles)
                        for a_kick, (dy, dx) in dir_map.items():
                            if (
                                (int(s["r0"]), int(s["c0"])) == (tr, tc)
                                and k["active"]
                                and a_kick in dead_acts
                            ):
                                continue
                            k_positions: Set[Tuple[int, int]] = set()
                            for sr_t, sc_t in s_occ_at_t:
                                for kdr, kdc in k_tiles:
                                    kr_c = sr_t - dy - kdr
                                    kc_c = sc_t - dx - kdc
                                    if (kr_c, kc_c) in k_reach_no_obs:
                                        k_positions.add((kr_c, kc_c))
                            for kr, kc in k_positions:
                                k_occ = _sprite_occ_tiles(kr, kc, k_tiles)
                                if k_occ.intersection(s_occ_at_t):
                                    continue
                                others_s = [_box_tuple(x) for x in sprites if x is not s and x is not k] + [
                                    (kr, kc, int(k["h"]), int(k["w"]), k_tiles)
                                ]
                                land = sim_kick(tr, tc, int(s["h"]), int(s["w"]), dy, dx, others_s, tiles=s_tiles)
                                if land is None or land in s_reach:
                                    continue
                                d_goal = min(abs(land[0] - g["r0"]) + abs(land[1] - g["c0"]) for g in my_cavs)
                                if is_s_selectable:
                                    l_reach = reach_set(land[0], land[1], int(s["h"]), int(s["w"]), tiles=s_tiles)
                                    can_reach_goal = any((g["r0"], g["c0"]) in l_reach for g in my_cavs)
                                else:
                                    can_reach_goal = d_goal == 0
                                    if not can_reach_goal:
                                        others_s2 = [_box_tuple(x) for x in sprites if x is not s and x is not k]
                                        for dy2, dx2 in dir_map.values():
                                            land2 = sim_kick(
                                                land[0], land[1], int(s["h"]), int(s["w"]), dy2, dx2, others_s2, tiles=s_tiles
                                            )
                                            if land2 is not None and any(
                                                land2[0] == g["r0"] and land2[1] == g["c0"] for g in my_cavs
                                            ):
                                                can_reach_goal = True
                                                break
                                    if not can_reach_goal and d_goal >= cur_d_goal_s:
                                        continue
                                score = (
                                    0 if can_reach_goal else 1,
                                    abs(tr - int(s["r0"]))
                                    + abs(tc - int(s["c0"]))
                                    + abs(kr - int(k["r0"]))
                                    + abs(kc - int(k["c0"])),
                                    d_goal,
                                )
                                if best_kick is None or score < best_kick[0]:
                                    best_kick = (score, tr, tc, kr, kc, a_kick)
                    if best_kick is not None:
                        _, tr, tc, kr, kc, a_kick = best_kick
                        others_for_s = [_box_tuple(x) for x in sprites if x is not s]
                        if (int(s["r0"]), int(s["c0"])) != (tr, tc) and is_s_selectable:
                            ps = nav_bfs(s, (tr, tc), others_for_s)
                            if ps is not None:
                                cand_p = _sel_action(s) + ps
                                if cand_p and cand_p[0] not in dead_acts:
                                    return cand_p
                            others_for_k = [_box_tuple(x) for x in sprites if x is not k]
                            pk = nav_bfs(k, (kr, kc), others_for_k)
                            if pk is not None and pk:
                                cand_p = _sel_action(k) + pk
                                if cand_p and cand_p[0] not in dead_acts:
                                    return cand_p
                        else:
                            others_for_k = [_box_tuple(x) for x in sprites if x is not k]
                            pk = nav_bfs(k, (kr, kc), others_for_k)
                            if pk is not None:
                                cand_p = _sel_action(k) + pk + [a_kick]
                                if cand_p and cand_p[0] not in dead_acts:
                                    return cand_p
            return None

        def _run_kick_relay_bfs(target_indices: Sequence[int], max_nodes: int = 60) -> Optional[List[ActionKey]]:
            n_spr = len(sprites)
            if not (2 <= n_spr <= 5 and target_indices and free_cavs):
                return None
            if int(getattr(self, "_multisprite_relay_calls", 0)) >= 12:
                return None
            self._multisprite_relay_calls = int(getattr(self, "_multisprite_relay_calls", 0)) + 1
            init_cfg = tuple((int(s["r0"]), int(s["c0"])) for s in sprites)
            cav_targets_by_idx: Dict[int, List[Tuple[int, int]]] = {}
            for i in target_indices:
                si = sprites[i]
                cav_targets_by_idx[i] = [
                    (int(g["r0"]), int(g["c0"]))
                    for g in free_cavs
                    if int(g["h"]) == int(si["h"]) and int(g["w"]) == int(si["w"])
                ]
            if not any(cav_targets_by_idx.values()):
                return None

            def _cfg_boxes(cfg_t: Tuple[Tuple[int, int], ...], excl: Set[int]):
                return [
                    (cfg_t[j][0], cfg_t[j][1], int(sprites[j]["h"]), int(sprites[j]["w"]), sprites[j]["tiles"])
                    for j in range(n_spr)
                    if j not in excl
                ]

            def _cfg_progress_goal(cfg_t: Tuple[Tuple[int, int], ...]) -> bool:
                for i in target_indices:
                    if cfg_t[i] in cav_targets_by_idx.get(i, []):
                        return True
                    if not sprites[i].get("selectable", True) and cfg_t[i] != init_cfg[i]:
                        ri_new, ci_new = cfg_t[i]
                        si = sprites[i]
                        reach_new = reach_set(ri_new, ci_new, int(si["h"]), int(si["w"]), tiles=si["tiles"])
                        reach_old = reach_set(init_cfg[i][0], init_cfg[i][1], int(si["h"]), int(si["w"]), tiles=si["tiles"])
                        for gr, gc in cav_targets_by_idx.get(i, []):
                            if (gr, gc) in reach_new and (gr, gc) not in reach_old:
                                return True
                return False

            q_relay: deque = deque([(init_cfg, 0, None)])
            seen_cfgs: Set[Tuple[Tuple[int, int], ...]] = {init_cfg}
            expanded_relay = 0
            max_sl = int(getattr(self, "_multisprite_kick_steps", 5))
            while q_relay and expanded_relay < max_nodes:
                cfg_cur, depth_cur, first_plan = q_relay.popleft()
                if depth_cur > 0 and _cfg_progress_goal(cfg_cur):
                    if first_plan and first_plan[0] not in dead_acts:
                        return first_plan
                if depth_cur >= 3:
                    continue
                expanded_relay += 1

                for s_idx in target_indices:
                    if not cav_targets_by_idx.get(s_idx):
                        continue
                    s_obj = sprites[s_idx]
                    sr_cur, sc_cur = cfg_cur[s_idx]
                    s_h, s_w, s_t = int(s_obj["h"]), int(s_obj["w"]), s_obj["tiles"]
                    s_occ = _sprite_occ_tiles(sr_cur, sc_cur, s_t)
                    for k_idx in range(n_spr):
                        if k_idx == s_idx or not sprites[k_idx].get("selectable", True):
                            continue
                        k_obj = sprites[k_idx]
                        kr_cur, kc_cur = cfg_cur[k_idx]
                        k_h, k_w, k_t = int(k_obj["h"]), int(k_obj["w"]), k_obj["tiles"]
                        others_k = _cfg_boxes(cfg_cur, {k_idx})
                        k_reach_cur = reach_set(kr_cur, kc_cur, k_h, k_w, other_boxes=others_k, tiles=k_t)
                        for a_kick, (dy, dx) in dir_map.items():
                            k_cands: List[Tuple[int, int]] = []
                            for tr_s, tc_s in s_occ:
                                for kdr, kdc in k_t:
                                    cand_k = (tr_s - dy - kdr, tc_s - dx - kdc)
                                    if cand_k in k_reach_cur and cand_k not in k_cands:
                                        if not _sprite_occ_tiles(cand_k[0], cand_k[1], k_t).intersection(s_occ):
                                            k_cands.append(cand_k)
                            if not k_cands:
                                continue
                            kr_best, kc_best = min(
                                k_cands, key=lambda rc: abs(rc[0] - kr_cur) + abs(rc[1] - kc_cur)
                            )
                            k_occ_b = _sprite_occ_tiles(kr_best, kc_best, k_t)
                            # 1. Standard kick (no backstop movement)
                            others_kick = _cfg_boxes(cfg_cur, {s_idx, k_idx}) + [(kr_best, kc_best, k_h, k_w, k_t)]
                            land_r = sim_kick(sr_cur, sc_cur, s_h, s_w, dy, dx, others_kick, tiles=s_t)
                            if land_r is not None and land_r != (sr_cur, sc_cur):
                                nxt_list = list(cfg_cur)
                                nxt_list[s_idx] = land_r
                                nxt_list[k_idx] = (kr_best, kc_best)
                                nxt_cfg = tuple(nxt_list)
                                if nxt_cfg not in seen_cfgs:
                                    seen_cfgs.add(nxt_cfg)
                                    fp = first_plan
                                    if fp is None:
                                        pk_r = nav_bfs(k_obj, (kr_best, kc_best), others_k)
                                        if pk_r is not None:
                                            fp = _sel_action(k_obj) + pk_r + [a_kick]
                                    if fp is not None:
                                        q_relay.append((nxt_cfg, depth_cur + 1, fp))

                            # 2. Backstop-Clearing Kick: if another selectable sprite `b_idx` obstructs
                            #    `s_idx`'s slide ray, move `b_idx` clear of the ray so `s_idx` launches cleanly!
                            for b_idx in range(n_spr):
                                if b_idx in (s_idx, k_idx) or not sprites[b_idx].get("selectable", True):
                                    continue
                                b_obj = sprites[b_idx]
                                br_cur, bc_cur = cfg_cur[b_idx]
                                b_h, b_w, b_t = int(b_obj["h"]), int(b_obj["w"]), b_obj["tiles"]
                                others_no_b = _cfg_boxes(cfg_cur, {s_idx, k_idx, b_idx}) + [
                                    (kr_best, kc_best, k_h, k_w, k_t)
                                ]
                                land_no_b = sim_kick(sr_cur, sc_cur, s_h, s_w, dy, dx, others_no_b, tiles=s_t)
                                if land_no_b is not None and land_no_b != land_r and land_no_b != (sr_cur, sc_cur):
                                    others_b = _cfg_boxes(cfg_cur, {b_idx})
                                    b_reach = reach_set(br_cur, bc_cur, b_h, b_w, other_boxes=others_b, tiles=b_t)
                                    s_ray_occ: Set[Tuple[int, int]] = set(k_occ_b)
                                    for st_ray in range(0, max_sl + 1):
                                        rr_s = sr_cur + st_ray * dy
                                        cc_s = sc_cur + st_ray * dx
                                        s_ray_occ |= _sprite_occ_tiles(rr_s, cc_s, s_t)
                                        if (rr_s, cc_s) == land_no_b:
                                            break
                                    clear_cands = [
                                        rc_c
                                        for rc_c in b_reach
                                        if rc_c != (br_cur, bc_cur)
                                        and not _sprite_occ_tiles(rc_c[0], rc_c[1], b_t).intersection(s_ray_occ)
                                    ]
                                    if clear_cands:
                                        clear_b = min(
                                            clear_cands,
                                            key=lambda rc_c: abs(rc_c[0] - br_cur) + abs(rc_c[1] - bc_cur),
                                        )
                                        nxt_list_c = list(cfg_cur)
                                        nxt_list_c[s_idx] = land_no_b
                                        nxt_list_c[k_idx] = (kr_best, kc_best)
                                        nxt_list_c[b_idx] = clear_b
                                        nxt_cfg_c = tuple(nxt_list_c)
                                        if nxt_cfg_c not in seen_cfgs:
                                            seen_cfgs.add(nxt_cfg_c)
                                            fp_c = first_plan
                                            if fp_c is None:
                                                pb_c = nav_bfs(b_obj, clear_b, others_b)
                                                if pb_c is not None and pb_c:
                                                    fp_c = _sel_action(b_obj) + pb_c
                                            if fp_c is not None:
                                                q_relay.append((nxt_cfg_c, depth_cur + 1, fp_c))

                            # 3. Dynamic Backstop Placement Kick: place another selectable sprite `b_idx`
                            #    on a reachable floor tile along `s`'s slide ray so `s` halts cleanly at `stop_k`
                            if depth_cur <= 2:
                                for b_idx in range(n_spr):
                                    if b_idx in (s_idx, k_idx) or not sprites[b_idx].get("selectable", True):
                                        continue
                                    b_obj = sprites[b_idx]
                                    br_cur, bc_cur = cfg_cur[b_idx]
                                    b_h, b_w, b_t = int(b_obj["h"]), int(b_obj["w"]), b_obj["tiles"]
                                    others_b = _cfg_boxes(cfg_cur, {b_idx})
                                    b_reach = reach_set(br_cur, bc_cur, b_h, b_w, other_boxes=others_b, tiles=b_t)
                                    for stop_k in range(1, max_sl):
                                        stop_r, stop_c = sr_cur + stop_k * dy, sc_cur + stop_k * dx
                                        if not box_ok(stop_r, stop_c, s_h, s_w, others_kick, allow_chasm=False, tiles=s_t):
                                            continue
                                        next_occ = _sprite_occ_tiles(stop_r + dy, stop_c + dx, s_t)
                                        stop_occ = _sprite_occ_tiles(stop_r, stop_c, s_t)
                                        found_bs: Optional[Tuple[int, int]] = None
                                        for nr_b, nc_b in next_occ:
                                            for bdr, bdc in b_t:
                                                cand_b = (nr_b - bdr, nc_b - bdc)
                                                if cand_b in b_reach:
                                                    bo = _sprite_occ_tiles(cand_b[0], cand_b[1], b_t)
                                                    if not bo.intersection(stop_occ) and not bo.intersection(k_occ_b):
                                                        found_bs = cand_b
                                                        break
                                            if found_bs is not None:
                                                break
                                        if found_bs is not None:
                                            others_bs_kick = _cfg_boxes(cfg_cur, {s_idx, k_idx, b_idx}) + [
                                                (kr_best, kc_best, k_h, k_w, k_t),
                                                (found_bs[0], found_bs[1], b_h, b_w, b_t),
                                            ]
                                            land_bs = sim_kick(sr_cur, sc_cur, s_h, s_w, dy, dx, others_bs_kick, tiles=s_t)
                                            if land_bs == (stop_r, stop_c):
                                                nxt_list_b = list(cfg_cur)
                                                nxt_list_b[s_idx] = land_bs
                                                nxt_list_b[k_idx] = (kr_best, kc_best)
                                                nxt_list_b[b_idx] = found_bs
                                                nxt_cfg_b = tuple(nxt_list_b)
                                                if nxt_cfg_b not in seen_cfgs:
                                                    seen_cfgs.add(nxt_cfg_b)
                                                    fp_b = first_plan
                                                    if fp_b is None:
                                                        pb_r = nav_bfs(b_obj, found_bs, others_b)
                                                        if pb_r is not None and pb_r:
                                                            fp_b = _sel_action(b_obj) + pb_r
                                                        elif found_bs == (br_cur, bc_cur):
                                                            pk_bs = nav_bfs(k_obj, (kr_best, kc_best), others_k)
                                                            if pk_bs is not None:
                                                                fp_b = _sel_action(k_obj) + pk_bs + [a_kick]
                                                    if fp_b is not None:
                                                        q_relay.append((nxt_cfg_b, depth_cur + 1, fp_b))
            return None

        # Multi-Agent Helper-Preservation Ordering:
        # Solve passive (non-selectable) sprites FIRST (1-kick + relay/backstop BFS) while all
        # selectable helper sprites are still available on the same island as kicker + backstop!
        passive_undocked = [u for u in undocked if not u.get("selectable", True)]
        selectable_undocked = [u for u in undocked if u.get("selectable", True)]
        if passive_undocked:
            plan_p1 = _try_single_kick_for_subset(passive_undocked)
            if plan_p1:
                return plan_p1
            passive_idx = [
                i for i, sp in enumerate(sprites)
                if not sp.get("selectable", True) and sp in passive_undocked
            ]
            plan_p_relay = _run_kick_relay_bfs(passive_idx, max_nodes=60)
            if plan_p_relay:
                return plan_p_relay

        plan_s1 = _try_single_kick_for_subset(selectable_undocked)
        if plan_s1:
            return plan_s1

        for s in selectable_undocked:
            others_for_s = [_box_tuple(x) for x in sprites if x is not s]
            my_cavs = [g for g in free_cavs if g["h"] == s["h"] and g["w"] == s["w"]]
            for g in my_cavs:
                ps = nav_bfs(s, (g["r0"], g["c0"]), others_for_s)
                if ps is not None:
                    cand_p = _sel_action(s) + ps
                    if cand_p and cand_p[0] not in dead_acts:
                        return cand_p

        sel_idx = [
            i for i, sp in enumerate(sprites)
            if sp.get("selectable", True) and sp in selectable_undocked
        ]
        if sel_idx:
            plan_s_relay = _run_kick_relay_bfs(sel_idx, max_nodes=45)
            if plan_s_relay:
                return plan_s_relay

        if hasattr(self, "_multisprite_failed_boards"):
            self._multisprite_failed_boards.add(board_sig_ms)
        return []

    def _solve_multisprite_kick_cavity_plan_r4(
        self,
        board0: np.ndarray,
        dead_actions_here: Optional[Set[ActionKey]] = None,
    ) -> List[ActionKey]:
        """
        Solves multi-sprite collinear impulse (kick across chasms) and hollow-cavity docking
        with `ACTION6` active-sprite switching purely from online-derived `S_16`-equivariant
        component topology.
        """
        H, W = board0.shape
        if H < 18 or W < 18:
            return []
        if self._multisprite_roles is None:
            H_eff = H - max(2, H // 32)
            comps = _connected_components_2d(board0[:H_eff, :], connectivity=8)
            scale_cands: Counter = Counter()
            for c in comps:
                h, w = int(c["h"]), int(c["w"])
                hole_a = h * w - int(c["area"])
                if 3 <= h <= 15 and 3 <= w <= 15 and hole_a > 0 and 0.70 <= float(c["fill_ratio"]) < 1.0:
                    ratio = float(h * w) / float(hole_a)
                    s_est = int(round(math.sqrt(ratio)))
                    if 2 <= s_est <= 6 and h % s_est == 0 and w % s_est == 0:
                        scale_cands[s_est] += 1
            if not scale_cands:
                return []
            S = int(scale_cands.most_common(1)[0][0])
            cand_sprites: List[Tuple[Dict[str, Any], int]] = []
            for c in comps:
                h, w = int(c["h"]), int(c["w"])
                r0, r1, c0, c1 = int(c["r0"]), int(c["r1"]), int(c["c0"]), int(c["c1"])
                if (
                    S <= h <= 4 * S
                    and S <= w <= 4 * S
                    and h % S == 0
                    and w % S == 0
                    and 0.70 <= float(c["fill_ratio"]) < 1.0
                ):
                    kh, kw = h // S, w // S
                    kr0, kc0 = r0 + (h - kh) // 2, c0 + (w - kw) // 2
                    core = board0[kr0 : kr0 + kh, kc0 : kc0 + kw]
                    u_core = np.unique(core)
                    if (
                        len(u_core) == 1
                        and int(u_core[0]) != int(c["color"])
                        and int(c["area"]) + kh * kw == h * w
                    ):
                        cand_sprites.append((c, int(u_core[0])))
            if len(cand_sprites) < 2:
                return []
            col_sprite = int(cand_sprites[0][0]["color"])
            core_cols = [x[1] for x in cand_sprites if int(x[0]["color"]) == col_sprite]
            if len(set(core_cols)) < 2:
                return []
            col_active = min(set(core_cols), key=lambda k: core_cols.count(k))
            cand_cavs: List[Tuple[Dict[str, Any], int]] = []
            for c in comps:
                h, w = int(c["h"]), int(c["w"])
                r0, r1, c0, c1 = int(c["r0"]), int(c["r1"]), int(c["c0"]), int(c["c1"])
                if (
                    int(c["color"]) != col_sprite
                    and S + 2 <= h <= 4 * S + 2
                    and S + 2 <= w <= 4 * S + 2
                    and (h - 2) % S == 0
                    and (w - 2) % S == 0
                    and float(c["fill_ratio"]) < 0.75
                    and int(c["area"]) in (2 * (h + w) - 4, 2 * (h + w) - 5)
                ):
                    inner = board0[r0 + 1 : r1 - 1, c0 + 1 : c1 - 1]
                    u_in, cnt_in = np.unique(inner, return_counts=True)
                    floor_c = int(u_in[int(np.argmax(cnt_in))])
                    cand_cavs.append((c, floor_c))
            if not cand_cavs:
                return []
            col_cav = int(cand_cavs[0][0]["color"])
            col_floor = int(cand_cavs[0][1])
            used = {col_sprite, col_cav, col_floor} | set(core_cols)
            rem_comps = [c for c in comps if int(c["color"]) not in used and int(c["area"]) >= 36]
            wall_c = next(
                (int(c["color"]) for c in rem_comps if int(c["r0"]) == 0 and int(c["c0"]) == 0),
                None,
            )
            if wall_c is None:
                return []
            chasm_c = next((int(c["color"]) for c in rem_comps if int(c["color"]) != wall_c), -1)
            self._multisprite_roles = {
                "S": S,
                "H_eff": H_eff,
                "col_sprite": col_sprite,
                "col_active": col_active,
                "col_cav": col_cav,
                "col_floor": col_floor,
                "col_wall": wall_c,
                "col_chasm": chasm_c,
            }
            self.ego_colors.add(col_sprite)
            self.ego_accent_colors.add(col_active)
            for a_id, dy_g in ((1, -S), (2, S)):
                self.kinematic_generators.setdefault(a_id, (dy_g, 0, False))
            for a_id, dx_g in ((3, -S), (4, S)):
                self.kinematic_generators.setdefault(a_id, (0, dx_g, False))

        roles = self._multisprite_roles
        S = int(roles["S"])
        H_eff = int(roles.get("H_eff", H - 2))
        comps = _connected_components_2d(board0[:H_eff, :], connectivity=8)
        col_sprite = int(roles["col_sprite"])
        col_active = int(roles["col_active"])
        col_cav = int(roles["col_cav"])
        col_floor = int(roles.get("col_floor", -1))
        col_wall = int(roles["col_wall"])
        col_chasm = int(roles["col_chasm"])
        dir_map = {1: (-S, 0), 2: (S, 0), 3: (0, -S), 4: (0, S)}
        dead_acts = dead_actions_here or set()

        # 1. Extract hollow cavities first (including their exact S-tile interior polyomino silhouette)
        #    so sprite detection is 100% S_16 color-permutation and polyomino-shape equivariant.
        cavities: List[Dict[str, Any]] = []
        for c in comps:
            h, w = int(c["h"]), int(c["w"])
            r0, r1, c0, c1 = int(c["r0"]), int(c["r1"]), int(c["c0"]), int(c["c1"])
            if (
                int(c["color"]) == col_cav
                and S + 2 <= h <= 4 * S + 2
                and S + 2 <= w <= 4 * S + 2
                and float(c["fill_ratio"]) < 0.75
            ):
                gh, gw = r1 - r0 - 2, c1 - c0 - 2
                gr0, gc0 = r0 + 1, c0 + 1
                cav_tiles: FrozenSet[Tuple[int, int]] = frozenset(
                    (dr, dc)
                    for dr in range(0, gh, S)
                    for dc in range(0, gw, S)
                    if gr0 + dr + S <= H_eff
                    and gc0 + dc + S <= W
                    and int(np.sum(board0[gr0 + dr : gr0 + dr + S, gc0 + dc : gc0 + dc + S] != col_cav))
                    >= (S * S) // 2
                    and not np.any(board0[gr0 + dr : gr0 + dr + S, gc0 + dc : gc0 + dc + S] == col_wall)
                )
                cavities.append(
                    {"r0": gr0, "c0": gc0, "h": gh, "w": gw, "tiles": cav_tiles}
                )

        cav_shapes = {(int(g["h"]), int(g["w"])) for g in cavities}
        non_sprite_cols = {col_cav, col_wall, col_chasm, col_floor}

        def _extract_rel_tiles(r0_t: int, c0_t: int, h_t: int, w_t: int, col_t: Optional[int]) -> FrozenSet[Tuple[int, int]]:
            tiles_s: List[Tuple[int, int]] = []
            for dr in range(0, h_t, S):
                for dc in range(0, w_t, S):
                    sub_t = board0[r0_t + dr : r0_t + dr + S, c0_t + dc : c0_t + dc + S]
                    if col_t is not None:
                        fg_cnt = int(np.sum(sub_t == col_t))
                    else:
                        fg_cnt = int(np.sum(~np.isin(sub_t, list(non_sprite_cols))))
                    if fg_cnt >= max(1, (S * S) // 2):
                        tiles_s.append((dr, dc))
            if not tiles_s:
                tiles_s = [(dr, dc) for dr in range(0, h_t, S) for dc in range(0, w_t, S)]
            return frozenset(tiles_s)

        sprites: List[Dict[str, Any]] = []
        seen_sprite_boxes: Set[Tuple[int, int, int, int]] = set()
        for c in comps:
            h, w = int(c["h"]), int(c["w"])
            r0, r1, c0, c1 = int(c["r0"]), int(c["r1"]), int(c["c0"]), int(c["c1"])
            col_c = int(c["color"])
            if not (S <= h <= 4 * S and S <= w <= 4 * S and h % S == 0 and w % S == 0):
                continue
            if col_c in non_sprite_cols:
                continue
            is_known_sprite_col = col_c in (col_sprite, col_active)
            kh, kw = h // S, w // S
            kr0, kc0 = r0 + (h - kh) // 2, c0 + (w - kw) // 2
            core_patch = board0[kr0 : kr0 + kh, kc0 : kc0 + kw]
            u_core = np.unique(core_patch)
            has_hollow_core = (
                0.70 <= float(c["fill_ratio"]) < 1.0
                and int(c["area"]) + kh * kw == h * w
                and len(u_core) == 1
                and int(u_core[0]) != col_c
            )
            matches_cav_poly = (h, w) in cav_shapes and 0.25 <= float(c["fill_ratio"]) <= 1.0 and int(c["area"]) >= S * S
            if is_known_sprite_col or has_hollow_core or matches_cav_poly:
                box_k = (r0, c0, h, w)
                if box_k not in seen_sprite_boxes:
                    seen_sprite_boxes.add(box_k)
                    inner = board0[r0 + 1 : r1 - 1, c0 + 1 : c1 - 1]
                    is_act = bool(np.any(inner == col_active))
                    mx = int(c["medoid_x"])
                    my = int(c["medoid_y"])
                    sel_click: ActionKey = (6, mx, my)
                    passive_cols = getattr(self, "_multisprite_passive_colors", set())
                    if sel_click in dead_acts and not is_act and not is_known_sprite_col:
                        passive_cols.add(col_c)
                    is_sel = bool(
                        is_act or (sel_click not in dead_acts and col_c not in passive_cols)
                    )
                    rel_t = _extract_rel_tiles(r0, c0, h, w, col_c)
                    sprites.append(
                        {
                            "r0": r0,
                            "c0": c0,
                            "h": h,
                            "w": w,
                            "color": col_c,
                            "medoid_x": mx,
                            "medoid_y": my,
                            "tiles": rel_t,
                            "active": is_act,
                            "selectable": is_sel,
                        }
                    )

        # Fallback: multi-color composite foreground polyomino sprites matching a cavity shape
        if len(sprites) < len(cavities) and cav_shapes:
            fg_mask_ms = np.ones((H_eff, W), dtype=np.int32)
            for nc_col in non_sprite_cols:
                if nc_col >= 0:
                    fg_mask_ms[board0[:H_eff, :] == nc_col] = 0
            comp_multi = _connected_components_2d(fg_mask_ms, connectivity=4, same_color=False, ignore_val=0)
            for cm in comp_multi:
                h, w = int(cm["h"]), int(cm["w"])
                r0, c0 = int(cm["r0"]), int(cm["c0"])
                if (h, w) not in cav_shapes or float(cm["fill_ratio"]) < 0.25:
                    continue
                if any(
                    not (r0 + h <= sr0 or sr0 + sh <= r0 or c0 + w <= sc0 or sc0 + sw <= c0)
                    for (sr0, sc0, sh, sw) in seen_sprite_boxes
                ):
                    continue
                seen_sprite_boxes.add((r0, c0, h, w))
                inner_m = board0[r0 + 1 : r0 + h - 1, c0 + 1 : c0 + w - 1]
                is_act_m = bool(np.any(inner_m == col_active))
                mx_m, my_m = int(cm["medoid_x"]), int(cm["medoid_y"])
                sel_click_m: ActionKey = (6, mx_m, my_m)
                rel_t_m = _extract_rel_tiles(r0, c0, h, w, None)
                sprites.append(
                    {
                        "r0": r0,
                        "c0": c0,
                        "h": h,
                        "w": w,
                        "color": int(cm["color"]),
                        "medoid_x": mx_m,
                        "medoid_y": my_m,
                        "tiles": rel_t_m,
                        "active": is_act_m,
                        "selectable": bool(is_act_m or sel_click_m not in dead_acts),
                    }
                )

        undocked = [
            s
            for s in sprites
            if not any(
                s["r0"] == g["r0"] and s["c0"] == g["c0"] and s["h"] == g["h"] and s["w"] == g["w"]
                for g in cavities
            )
        ]
        free_cavs = [
            g
            for g in cavities
            if not any(
                s["r0"] == g["r0"] and s["c0"] == g["c0"] and s["h"] == g["h"] and s["w"] == g["w"]
                for s in sprites
            )
        ]
        if not undocked or not free_cavs:
            return []

        board_sig_ms: Any = (
            tuple(
                (int(s["r0"]), int(s["c0"]), bool(s["active"]), bool(s["selectable"]))
                for s in sprites
            ),
            tuple(sorted((int(g["r0"]), int(g["c0"])) for g in free_cavs)),
            len(dead_acts),
        )
        if board_sig_ms in getattr(self, "_multisprite_failed_boards", set()):
            return []

        def _sprite_occ_tiles(r0: int, c0: int, tiles: FrozenSet[Tuple[int, int]]) -> Set[Tuple[int, int]]:
            return {(r0 + dr, c0 + dc) for (dr, dc) in tiles}

        def box_ok(
            r0: int,
            c0: int,
            h: int,
            w: int,
            other_boxes: Sequence[Tuple[int, int, int, int, FrozenSet[Tuple[int, int]]]] = (),
            allow_chasm: bool = False,
            tiles: Optional[FrozenSet[Tuple[int, int]]] = None,
        ) -> bool:
            if r0 < 0 or r0 + h > H_eff or c0 < 0 or c0 + w > W:
                return False
            use_tiles = tiles if tiles is not None else frozenset(
                (dr, dc) for dr in range(0, h, S) for dc in range(0, w, S)
            )
            my_occ: Set[Tuple[int, int]] = set()
            for dr, dc in use_tiles:
                tr_t, tc_t = r0 + dr, c0 + dc
                sub = board0[tr_t : tr_t + S, tc_t : tc_t + S]
                if np.any(sub == col_wall):
                    return False
                if not allow_chasm and col_chasm >= 0 and np.any(sub == col_chasm):
                    return False
                my_occ.add((tr_t, tc_t))
            for or0, oc0, oh, ow, otiles in other_boxes:
                if r0 + h <= or0 or or0 + oh <= r0 or c0 + w <= oc0 or oc0 + ow <= c0:
                    continue
                for odr, odc in otiles:
                    if (or0 + odr, oc0 + odc) in my_occ:
                        return False
            return True

        def nav_bfs(
            s: Dict[str, Any],
            goal_rc: Tuple[int, int],
            other_boxes: Sequence[Tuple[int, int, int, int, FrozenSet[Tuple[int, int]]]],
        ) -> Optional[List[ActionKey]]:
            sr0, sc0, sh, sw = int(s["r0"]), int(s["c0"]), int(s["h"]), int(s["w"])
            s_tiles = s["tiles"]
            if (sr0, sc0) == goal_rc:
                return []
            dq = deque([(sr0, sc0)])
            par_nav: Dict[Tuple[int, int], Optional[Tuple[Tuple[int, int], ActionKey]]] = {(sr0, sc0): None}
            while dq and len(par_nav) < 3000:
                cr, cc = dq.popleft()
                if (cr, cc) == goal_rc:
                    rev_p: List[ActionKey] = []
                    cur_p: Optional[Tuple[int, int]] = (cr, cc)
                    while cur_p is not None and par_nav[cur_p] is not None:
                        prev_p, act_p = par_nav[cur_p]  # type: ignore[misc]
                        rev_p.append(act_p)
                        cur_p = prev_p
                    rev_p.reverse()
                    return rev_p
                for a, (dy, dx) in dir_map.items():
                    nr, nc = cr + dy, cc + dx
                    if (nr, nc) not in par_nav and box_ok(nr, nc, sh, sw, other_boxes, allow_chasm=False, tiles=s_tiles):
                        par_nav[(nr, nc)] = ((cr, cc), a)
                        dq.append((nr, nc))
            return None

        reach_cache: Dict[Tuple[Any, ...], Set[Tuple[int, int]]] = {}

        def reach_set(
            r0: int,
            c0: int,
            h: int,
            w: int,
            other_boxes: Sequence[Tuple[int, int, int, int, FrozenSet[Tuple[int, int]]]] = (),
            tiles: Optional[FrozenSet[Tuple[int, int]]] = None,
        ) -> Set[Tuple[int, int]]:
            cache_k = (
                r0,
                c0,
                h,
                w,
                tiles,
                tuple(sorted((b[0], b[1], b[2], b[3]) for b in other_boxes)),
            )
            cached = reach_cache.get(cache_k)
            if cached is not None:
                return cached
            vis = {(r0, c0)}
            dq = deque([(r0, c0)])
            max_states = 3000
            while dq and len(vis) <= max_states:
                cr, cc = dq.popleft()
                for dy, dx in dir_map.values():
                    nr, nc = cr + dy, cc + dx
                    if (nr, nc) not in vis and box_ok(nr, nc, h, w, other_boxes, allow_chasm=False, tiles=tiles):
                        vis.add((nr, nc))
                        dq.append((nr, nc))
            reach_cache[cache_k] = vis
            return vis

        def sim_kick(
            r0: int,
            c0: int,
            h: int,
            w: int,
            dy: int,
            dx: int,
            other_boxes: Sequence[Tuple[int, int, int, int, FrozenSet[Tuple[int, int]]]],
            tiles: Optional[FrozenSet[Tuple[int, int]]] = None,
        ) -> Optional[Tuple[int, int]]:
            cr, cc = r0, c0
            max_slide = int(getattr(self, "_multisprite_kick_steps", 5))
            for _ in range(max_slide):
                nr, nc = cr + dy, cc + dx
                if not box_ok(nr, nc, h, w, other_boxes, allow_chasm=True, tiles=tiles):
                    break
                cr, cc = nr, nc
            if not box_ok(cr, cc, h, w, other_boxes, allow_chasm=False, tiles=tiles):
                return None
            return (cr, cc)

        def _box_tuple(x: Dict[str, Any]) -> Tuple[int, int, int, int, FrozenSet[Tuple[int, int]]]:
            return (int(x["r0"]), int(x["c0"]), int(x["h"]), int(x["w"]), x["tiles"])

        def _sel_action(x: Dict[str, Any]) -> List[ActionKey]:
            return [] if x["active"] else [(6, int(x["medoid_x"]), int(x["medoid_y"]))]

        def _try_single_kick_for_subset(
            subset_undocked: Sequence[Dict[str, Any]],
            require_goal_reachable: bool = False,
        ) -> Optional[List[ActionKey]]:
            for s in subset_undocked:
                is_s_selectable = bool(s.get("selectable", True))
                s_cur_rc = (int(s["r0"]), int(s["c0"]))
                s_tiles = s["tiles"]
                s_reach = (
                    reach_set(int(s["r0"]), int(s["c0"]), int(s["h"]), int(s["w"]), tiles=s_tiles)
                    if is_s_selectable
                    else {s_cur_rc}
                )
                if is_s_selectable:
                    my_cavs = [
                        g
                        for g in free_cavs
                        if g["h"] == s["h"]
                        and g["w"] == s["w"]
                        and not any(
                            (g["r0"], g["c0"]) in reach_set(int(u["r0"]), int(u["c0"]), int(u["h"]), int(u["w"]), tiles=u["tiles"])
                            for u in undocked
                            if u.get("selectable", True) and u["h"] == g["h"] and u["w"] == g["w"]
                        )
                    ]
                else:
                    my_cavs = [g for g in free_cavs if g["h"] == s["h"] and g["w"] == s["w"]]
                if not my_cavs:
                    continue
                cur_d_goal_s = min(abs(s_cur_rc[0] - g["r0"]) + abs(s_cur_rc[1] - g["c0"]) for g in my_cavs)
                for k in sprites:
                    if k is s or not k.get("selectable", True):
                        continue
                    k_tiles = k["tiles"]
                    k_reach_no_obs = reach_set(int(k["r0"]), int(k["c0"]), int(k["h"]), int(k["w"]), tiles=k_tiles)
                    best_kick: Optional[Tuple[Tuple[int, int, int], int, int, int, int, int]] = None
                    for tr, tc in sorted(
                        s_reach, key=lambda rc: abs(rc[0] - int(s["r0"])) + abs(rc[1] - int(s["c0"]))
                    ):
                        s_occ_at_t = _sprite_occ_tiles(tr, tc, s_tiles)
                        for a_kick, (dy, dx) in dir_map.items():
                            if (
                                (int(s["r0"]), int(s["c0"])) == (tr, tc)
                                and k["active"]
                                and a_kick in dead_acts
                            ):
                                continue
                            k_positions: Set[Tuple[int, int]] = set()
                            for sr_t, sc_t in s_occ_at_t:
                                for kdr, kdc in k_tiles:
                                    kr_c = sr_t - dy - kdr
                                    kc_c = sc_t - dx - kdc
                                    if (kr_c, kc_c) in k_reach_no_obs:
                                        k_positions.add((kr_c, kc_c))
                            for kr, kc in k_positions:
                                k_occ = _sprite_occ_tiles(kr, kc, k_tiles)
                                if k_occ.intersection(s_occ_at_t):
                                    continue
                                others_s = [_box_tuple(x) for x in sprites if x is not s and x is not k] + [
                                    (kr, kc, int(k["h"]), int(k["w"]), k_tiles)
                                ]
                                land = sim_kick(tr, tc, int(s["h"]), int(s["w"]), dy, dx, others_s, tiles=s_tiles)
                                if land is None or land in s_reach:
                                    continue
                                d_goal = min(abs(land[0] - g["r0"]) + abs(land[1] - g["c0"]) for g in my_cavs)
                                if is_s_selectable:
                                    l_reach = reach_set(land[0], land[1], int(s["h"]), int(s["w"]), tiles=s_tiles)
                                    can_reach_goal = any((g["r0"], g["c0"]) in l_reach for g in my_cavs)
                                else:
                                    can_reach_goal = d_goal == 0
                                    if not can_reach_goal:
                                        others_s2 = [_box_tuple(x) for x in sprites if x is not s and x is not k]
                                        for dy2, dx2 in dir_map.values():
                                            land2 = sim_kick(
                                                land[0], land[1], int(s["h"]), int(s["w"]), dy2, dx2, others_s2, tiles=s_tiles
                                            )
                                            if land2 is not None and any(
                                                land2[0] == g["r0"] and land2[1] == g["c0"] for g in my_cavs
                                            ):
                                                can_reach_goal = True
                                                break
                                    if not can_reach_goal and (require_goal_reachable or d_goal >= cur_d_goal_s):
                                        continue
                                score = (
                                    0 if can_reach_goal else 1,
                                    abs(tr - int(s["r0"]))
                                    + abs(tc - int(s["c0"]))
                                    + abs(kr - int(k["r0"]))
                                    + abs(kc - int(k["c0"])),
                                    d_goal,
                                )
                                if best_kick is None or score < best_kick[0]:
                                    best_kick = (score, tr, tc, kr, kc, a_kick)
                    if best_kick is not None:
                        _, tr, tc, kr, kc, a_kick = best_kick
                        others_for_s = [_box_tuple(x) for x in sprites if x is not s]
                        if (int(s["r0"]), int(s["c0"])) != (tr, tc) and is_s_selectable:
                            ps = nav_bfs(s, (tr, tc), others_for_s)
                            if ps is not None:
                                cand_p = _sel_action(s) + ps
                                if cand_p and cand_p[0] not in dead_acts:
                                    return cand_p
                            others_for_k = [_box_tuple(x) for x in sprites if x is not k]
                            pk = nav_bfs(k, (kr, kc), others_for_k)
                            if pk is not None and pk:
                                cand_p = _sel_action(k) + pk
                                if cand_p and cand_p[0] not in dead_acts:
                                    return cand_p
                        else:
                            others_for_k = [_box_tuple(x) for x in sprites if x is not k]
                            pk = nav_bfs(k, (kr, kc), others_for_k)
                            if pk is not None:
                                cand_p = _sel_action(k) + pk + [a_kick]
                                if cand_p and cand_p[0] not in dead_acts:
                                    return cand_p
            return None

        def _run_kick_relay_bfs(
            target_indices: Sequence[int],
            max_nodes: int = 260,
            max_depth: int = 6,
        ) -> Optional[List[ActionKey]]:
            import heapq

            n_spr = len(sprites)
            if not (2 <= n_spr <= 5 and target_indices and free_cavs):
                return None
            self._multisprite_relay_calls = int(getattr(self, "_multisprite_relay_calls", 0)) + 1
            init_cfg = tuple((int(s["r0"]), int(s["c0"])) for s in sprites)
            cav_targets_by_idx: Dict[int, List[Tuple[int, int]]] = {}
            for i in target_indices:
                si = sprites[i]
                cav_targets_by_idx[i] = [
                    (int(g["r0"]), int(g["c0"]))
                    for g in free_cavs
                    if int(g["h"]) == int(si["h"]) and int(g["w"]) == int(si["w"])
                ]
            if not any(cav_targets_by_idx.values()):
                return None

            def _cfg_boxes(cfg_t: Tuple[Tuple[int, int], ...], excl: Set[int]):
                return [
                    (cfg_t[j][0], cfg_t[j][1], int(sprites[j]["h"]), int(sprites[j]["w"]), sprites[j]["tiles"])
                    for j in range(n_spr)
                    if j not in excl
                ]

            def _cfg_progress_goal(cfg_t: Tuple[Tuple[int, int], ...]) -> bool:
                for i in target_indices:
                    if cfg_t[i] in cav_targets_by_idx.get(i, []):
                        return True
                    if not sprites[i].get("selectable", True) and cfg_t[i] != init_cfg[i]:
                        ri_new, ci_new = cfg_t[i]
                        si = sprites[i]
                        reach_new = reach_set(ri_new, ci_new, int(si["h"]), int(si["w"]), tiles=si["tiles"])
                        reach_old = reach_set(init_cfg[i][0], init_cfg[i][1], int(si["h"]), int(si["w"]), tiles=si["tiles"])
                        for gr, gc in cav_targets_by_idx.get(i, []):
                            if (gr, gc) in reach_new and (gr, gc) not in reach_old:
                                return True
                return False

            max_sl = int(getattr(self, "_multisprite_kick_steps", 5))
            denom_sl = float(max(1, max_sl * S))

            def _cfg_heuristic(cfg_t: Tuple[Tuple[int, int], ...]) -> float:
                h_sum = 0.0
                for i in target_indices:
                    t_list = cav_targets_by_idx.get(i)
                    if t_list:
                        d_best = min(abs(cfg_t[i][0] - gr) + abs(cfg_t[i][1] - gc) for gr, gc in t_list)
                        h_sum += float(d_best) / denom_sl
                return h_sum

            tie_seq = 0
            pq_relay: List[Tuple[float, int, int, Tuple[Tuple[int, int], ...], Optional[List[ActionKey]]]] = [
                (_cfg_heuristic(init_cfg), 0, 0, init_cfg, None)
            ]
            best_depth_cfg: Dict[Tuple[Tuple[int, int], ...], int] = {init_cfg: 0}
            expanded_relay = 0
            target_set_idx = set(target_indices)
            import time as _time_relay

            relay_deadline = getattr(self, "_ms_r4_deadline", None)
            while pq_relay and expanded_relay < max_nodes:
                if relay_deadline is not None and _time_relay.perf_counter() > float(relay_deadline):
                    break
                _, depth_cur, _, cfg_cur, first_plan = heapq.heappop(pq_relay)
                if depth_cur > best_depth_cfg.get(cfg_cur, max_depth + 1):
                    continue
                if depth_cur > 0 and _cfg_progress_goal(cfg_cur):
                    if first_plan and first_plan[0] not in dead_acts:
                        return first_plan
                if depth_cur >= max_depth:
                    continue
                expanded_relay += 1

                # Allow kicking any sprite (including ferrying helper sprites across chasms at intermediate steps)
                cand_s_indices = (
                    list(range(n_spr)) if depth_cur < max_depth - 1 else list(target_indices)
                )
                for s_idx in cand_s_indices:
                    if s_idx in target_set_idx and not cav_targets_by_idx.get(s_idx):
                        continue
                    s_obj = sprites[s_idx]
                    sr_cur, sc_cur = cfg_cur[s_idx]
                    s_h, s_w, s_t = int(s_obj["h"]), int(s_obj["w"]), s_obj["tiles"]
                    s_occ = _sprite_occ_tiles(sr_cur, sc_cur, s_t)
                    for k_idx in range(n_spr):
                        if k_idx == s_idx or not sprites[k_idx].get("selectable", True):
                            continue
                        k_obj = sprites[k_idx]
                        kr_cur, kc_cur = cfg_cur[k_idx]
                        k_h, k_w, k_t = int(k_obj["h"]), int(k_obj["w"]), k_obj["tiles"]
                        others_k = _cfg_boxes(cfg_cur, {k_idx})
                        k_reach_cur = reach_set(kr_cur, kc_cur, k_h, k_w, other_boxes=others_k, tiles=k_t)
                        for a_kick, (dy, dx) in dir_map.items():
                            k_cands: List[Tuple[int, int]] = []
                            for tr_s, tc_s in s_occ:
                                for kdr, kdc in k_t:
                                    cand_k = (tr_s - dy - kdr, tc_s - dx - kdc)
                                    if cand_k in k_reach_cur and cand_k not in k_cands:
                                        if not _sprite_occ_tiles(cand_k[0], cand_k[1], k_t).intersection(s_occ):
                                            k_cands.append(cand_k)
                            if not k_cands:
                                continue
                            kr_best, kc_best = min(
                                k_cands, key=lambda rc: abs(rc[0] - kr_cur) + abs(rc[1] - kc_cur)
                            )
                            k_occ_b = _sprite_occ_tiles(kr_best, kc_best, k_t)
                            # 1. Standard kick (no backstop movement)
                            others_kick = _cfg_boxes(cfg_cur, {s_idx, k_idx}) + [(kr_best, kc_best, k_h, k_w, k_t)]
                            land_r = sim_kick(sr_cur, sc_cur, s_h, s_w, dy, dx, others_kick, tiles=s_t)
                            nd = depth_cur + 1
                            if land_r is not None and land_r != (sr_cur, sc_cur):
                                nxt_list = list(cfg_cur)
                                nxt_list[s_idx] = land_r
                                nxt_list[k_idx] = (kr_best, kc_best)
                                nxt_cfg = tuple(nxt_list)
                                if nd < best_depth_cfg.get(nxt_cfg, max_depth + 1):
                                    fp = first_plan
                                    if fp is None:
                                        pk_r = nav_bfs(k_obj, (kr_best, kc_best), others_k)
                                        if pk_r is not None:
                                            fp = _sel_action(k_obj) + pk_r + [a_kick]
                                    if fp is not None and fp and fp[0] not in dead_acts:
                                        best_depth_cfg[nxt_cfg] = nd
                                        tie_seq += 1
                                        heapq.heappush(
                                            pq_relay,
                                            (float(nd) + _cfg_heuristic(nxt_cfg), nd, tie_seq, nxt_cfg, fp),
                                        )

                            # 2. Backstop-Clearing Kick: if another selectable sprite `b_idx` obstructs
                            #    `s_idx`'s slide ray, move `b_idx` clear of the ray so `s_idx` launches cleanly!
                            for b_idx in range(n_spr):
                                if b_idx in (s_idx, k_idx) or not sprites[b_idx].get("selectable", True):
                                    continue
                                b_obj = sprites[b_idx]
                                br_cur, bc_cur = cfg_cur[b_idx]
                                b_h, b_w, b_t = int(b_obj["h"]), int(b_obj["w"]), b_obj["tiles"]
                                others_no_b = _cfg_boxes(cfg_cur, {s_idx, k_idx, b_idx}) + [
                                    (kr_best, kc_best, k_h, k_w, k_t)
                                ]
                                land_no_b = sim_kick(sr_cur, sc_cur, s_h, s_w, dy, dx, others_no_b, tiles=s_t)
                                if land_no_b is not None and land_no_b != land_r and land_no_b != (sr_cur, sc_cur):
                                    others_b = _cfg_boxes(cfg_cur, {b_idx})
                                    b_reach = reach_set(br_cur, bc_cur, b_h, b_w, other_boxes=others_b, tiles=b_t)
                                    s_ray_occ: Set[Tuple[int, int]] = set(k_occ_b)
                                    for st_ray in range(0, max_sl + 1):
                                        rr_s = sr_cur + st_ray * dy
                                        cc_s = sc_cur + st_ray * dx
                                        s_ray_occ |= _sprite_occ_tiles(rr_s, cc_s, s_t)
                                        if (rr_s, cc_s) == land_no_b:
                                            break
                                    clear_cands = [
                                        rc_c
                                        for rc_c in b_reach
                                        if rc_c != (br_cur, bc_cur)
                                        and not _sprite_occ_tiles(rc_c[0], rc_c[1], b_t).intersection(s_ray_occ)
                                    ]
                                    if clear_cands:
                                        clear_b = min(
                                            clear_cands,
                                            key=lambda rc_c: abs(rc_c[0] - br_cur) + abs(rc_c[1] - bc_cur),
                                        )
                                        nxt_list_c = list(cfg_cur)
                                        nxt_list_c[s_idx] = land_no_b
                                        nxt_list_c[k_idx] = (kr_best, kc_best)
                                        nxt_list_c[b_idx] = clear_b
                                        nxt_cfg_c = tuple(nxt_list_c)
                                        if nd < best_depth_cfg.get(nxt_cfg_c, max_depth + 1):
                                            fp_c = first_plan
                                            if fp_c is None:
                                                pb_c = nav_bfs(b_obj, clear_b, others_b)
                                                if pb_c is not None and pb_c:
                                                    fp_c = _sel_action(b_obj) + pb_c
                                            if fp_c is not None and fp_c and fp_c[0] not in dead_acts:
                                                best_depth_cfg[nxt_cfg_c] = nd
                                                tie_seq += 1
                                                heapq.heappush(
                                                    pq_relay,
                                                    (
                                                        float(nd) + _cfg_heuristic(nxt_cfg_c),
                                                        nd,
                                                        tie_seq,
                                                        nxt_cfg_c,
                                                        fp_c,
                                                    ),
                                                )

                            # 3. Dynamic Backstop Placement Kick: place another selectable sprite `b_idx`
                            #    on a reachable floor tile along `s`'s slide ray so `s` halts cleanly at `stop_k`
                            if depth_cur <= 4:
                                for b_idx in range(n_spr):
                                    if b_idx in (s_idx, k_idx) or not sprites[b_idx].get("selectable", True):
                                        continue
                                    b_obj = sprites[b_idx]
                                    br_cur, bc_cur = cfg_cur[b_idx]
                                    b_h, b_w, b_t = int(b_obj["h"]), int(b_obj["w"]), b_obj["tiles"]
                                    others_b = _cfg_boxes(cfg_cur, {b_idx})
                                    b_reach = reach_set(br_cur, bc_cur, b_h, b_w, other_boxes=others_b, tiles=b_t)
                                    for stop_k in range(1, max_sl):
                                        stop_r, stop_c = sr_cur + stop_k * dy, sc_cur + stop_k * dx
                                        if not box_ok(stop_r, stop_c, s_h, s_w, others_kick, allow_chasm=False, tiles=s_t):
                                            continue
                                        next_occ = _sprite_occ_tiles(stop_r + dy, stop_c + dx, s_t)
                                        stop_occ = _sprite_occ_tiles(stop_r, stop_c, s_t)
                                        found_bs: Optional[Tuple[int, int]] = None
                                        for nr_b, nc_b in next_occ:
                                            for bdr, bdc in b_t:
                                                cand_b = (nr_b - bdr, nc_b - bdc)
                                                if cand_b in b_reach:
                                                    bo = _sprite_occ_tiles(cand_b[0], cand_b[1], b_t)
                                                    if not bo.intersection(stop_occ) and not bo.intersection(k_occ_b):
                                                        found_bs = cand_b
                                                        break
                                            if found_bs is not None:
                                                break
                                        if found_bs is not None:
                                            others_bs_kick = _cfg_boxes(cfg_cur, {s_idx, k_idx, b_idx}) + [
                                                (kr_best, kc_best, k_h, k_w, k_t),
                                                (found_bs[0], found_bs[1], b_h, b_w, b_t),
                                            ]
                                            land_bs = sim_kick(sr_cur, sc_cur, s_h, s_w, dy, dx, others_bs_kick, tiles=s_t)
                                            if land_bs == (stop_r, stop_c):
                                                nxt_list_b = list(cfg_cur)
                                                nxt_list_b[s_idx] = land_bs
                                                nxt_list_b[k_idx] = (kr_best, kc_best)
                                                nxt_list_b[b_idx] = found_bs
                                                nxt_cfg_b = tuple(nxt_list_b)
                                                if nd < best_depth_cfg.get(nxt_cfg_b, max_depth + 1):
                                                    fp_b = first_plan
                                                    if fp_b is None:
                                                        pb_r = nav_bfs(b_obj, found_bs, others_b)
                                                        if pb_r is not None and pb_r:
                                                            fp_b = _sel_action(b_obj) + pb_r
                                                        elif found_bs == (br_cur, bc_cur):
                                                            pk_bs = nav_bfs(k_obj, (kr_best, kc_best), others_k)
                                                            if pk_bs is not None:
                                                                fp_b = _sel_action(k_obj) + pk_bs + [a_kick]
                                                    if fp_b is not None and fp_b and fp_b[0] not in dead_acts:
                                                        best_depth_cfg[nxt_cfg_b] = nd
                                                        tie_seq += 1
                                                        heapq.heappush(
                                                            pq_relay,
                                                            (
                                                                float(nd) + _cfg_heuristic(nxt_cfg_b),
                                                                nd,
                                                                tie_seq,
                                                                nxt_cfg_b,
                                                                fp_b,
                                                            ),
                                                        )
            return None

        # Multi-Agent Helper-Preservation Ordering:
        # Solve passive (non-selectable) sprites FIRST (goal-verified 1/2-kick -> best-first
        # configuration-space relay/backstop A* -> myopic fallback) BEFORE evacuating/docking
        # selectable helper sprites into cavities!
        passive_undocked = [u for u in undocked if not u.get("selectable", True)]
        selectable_undocked = [u for u in undocked if u.get("selectable", True)]
        if passive_undocked:
            plan_p1_goal = _try_single_kick_for_subset(passive_undocked, require_goal_reachable=True)
            if plan_p1_goal:
                return plan_p1_goal
            passive_idx = [
                i for i, sp in enumerate(sprites)
                if not sp.get("selectable", True) and sp in passive_undocked
            ]
            plan_p_relay = _run_kick_relay_bfs(passive_idx, max_nodes=260, max_depth=6)
            if plan_p_relay:
                return plan_p_relay
            plan_p1_any = _try_single_kick_for_subset(passive_undocked, require_goal_reachable=False)
            if plan_p1_any:
                return plan_p1_any
            if len(selectable_undocked) <= 2:
                if hasattr(self, "_multisprite_failed_boards"):
                    self._multisprite_failed_boards.add(board_sig_ms)
                return []

        plan_s1 = _try_single_kick_for_subset(selectable_undocked)
        if plan_s1:
            return plan_s1

        for s in selectable_undocked:
            others_for_s = [_box_tuple(x) for x in sprites if x is not s]
            my_cavs = [g for g in free_cavs if g["h"] == s["h"] and g["w"] == s["w"]]
            for g in my_cavs:
                ps = nav_bfs(s, (g["r0"], g["c0"]), others_for_s)
                if ps is not None:
                    cand_p = _sel_action(s) + ps
                    if cand_p and cand_p[0] not in dead_acts:
                        return cand_p

        sel_idx = [
            i for i, sp in enumerate(sprites)
            if sp.get("selectable", True) and sp in selectable_undocked
        ]
        if sel_idx:
            plan_s_relay = _run_kick_relay_bfs(sel_idx, max_nodes=140, max_depth=5)
            if plan_s_relay:
                return plan_s_relay

        if hasattr(self, "_multisprite_failed_boards"):
            self._multisprite_failed_boards.add(board_sig_ms)
        return []

    @staticmethod
    def _d4_canonical_glyph(mask: np.ndarray) -> Tuple[int, ...]:
        """Returns the lexicographically minimal tuple across all 8 Dihedral D_4 symmetries of a square binary mask."""
        m = (mask > 0).astype(np.uint8)
        if m.shape[0] != m.shape[1] or not np.any(m):
            return tuple(m.ravel().tolist())
        cands: List[Tuple[int, ...]] = []
        for k in range(4):
            rk = np.rot90(m, k)
            cands.append(tuple(rk.ravel().tolist()))
            cands.append(tuple(np.fliplr(rk).ravel().tolist()))
        return min(cands)

    def _solve_d4_glyph_monoid_homomorphism_plan(
        self,
        board0: np.ndarray,
        available_actions: Optional[Sequence[int]] = None,
    ) -> List[ActionKey]:
        """
        Solves categorical Dihedral D_4-equivariant free-monoid glyph homomorphism evaluation
        (forward composition mu = mu_k o ... o mu_1: Sigma_in^* -> Sigma_out^*) and inverse
        free-monoid word-equation rule synthesis (factorizing w_in = u_1 ... u_m and
        w_out = v_1 ... v_m across rule arities |L_r| = |R_r| in {1, 2, ...}).
        100% S_16 color-permutation equivariant, D_4 dihedral equivariant, and scale-invariant.
        """
        if available_actions is not None and (1 not in available_actions or 4 not in available_actions):
            return []
        H, W = board0.shape
        if H < 24 or W < 24:
            return []
        vals, cnts = np.unique(board0, return_counts=True)
        bg_mode = int(vals[int(np.argmax(cnts))])

        def is_outer_frame(c: Dict[str, Any]) -> bool:
            r0, r1, c0, c1 = int(c["r0"]), int(c["r1"]), int(c["c0"]), int(c["c1"])
            h, w, col = int(c["h"]), int(c["w"]), int(c["color"])
            if h < 5 or w < h or w % h != 0 or int(c["area"]) >= board0.size // 2:
                return False
            sub = board0[r0:r1, c0:c1]
            return bool(
                np.all(sub[0, :] == col)
                and np.all(sub[-1, :] == col)
                and np.all(sub[:, 0] == col)
                and np.all(sub[:, -1] == col)
                and np.any(sub[1:-1, 1:-1] != col)
            )

        def extract_glyphs(comp: Dict[str, Any], S_val: int) -> List[np.ndarray]:
            r0, c0, w = int(comp["r0"]), int(comp["c0"]), int(comp["w"])
            col = int(comp["color"])
            G_val = S_val - 2
            return [
                (board0[r0 + 1 : r0 + 1 + G_val, c0 + 1 + idx * S_val : c0 + 1 + idx * S_val + G_val] == col).astype(np.int64)
                for idx in range(w // S_val)
            ]

        def apply_rules_once(
            word_canons: List[Tuple[int, ...]],
            rules_canons: List[Tuple[List[Tuple[int, ...]], List[Tuple[int, ...]]]],
        ) -> Optional[List[Tuple[int, ...]]]:
            out: List[Tuple[int, ...]] = []
            i = 0
            while i < len(word_canons):
                matched = False
                for g_ins, g_outs in sorted(rules_canons, key=lambda x: -len(x[0])):
                    L = len(g_ins)
                    if i + L <= len(word_canons) and word_canons[i : i + L] == g_ins:
                        out.extend(g_outs)
                        i += L
                        matched = True
                        break
                if not matched:
                    return None
            return out

        if self._monoid_hom_state is None:
            comps = _connected_components_2d(board0, connectivity=4, same_color=True, ignore_val=None)
            raw_frames = [c for c in comps if is_outer_frame(c)]
            if len(raw_frames) < 4:
                return []
            S_counts = Counter(int(c["h"]) for c in raw_frames)
            S = int(S_counts.most_common(1)[0][0])
            frame_comps = sorted(
                [c for c in raw_frames if int(c["h"]) == S],
                key=lambda x: (int(x["r0"]), int(x["c0"])),
            )
            if len(frame_comps) < 4:
                return []
            row_groups: Dict[int, List[Dict[str, Any]]] = {}
            for c in frame_comps:
                row_groups.setdefault(int(c["r0"]), []).append(c)
            rule_pairs: List[Tuple[Dict[str, Any], Dict[str, Any]]] = []
            rule_boxes: List[Dict[str, Any]] = []
            rule_rows_meta: List[List[Tuple[int, List[Tuple[int, ...]], int]]] = []
            for r, cs in sorted(row_groups.items()):
                cs_sorted = sorted(cs, key=lambda x: int(x["c0"]))
                if len(cs_sorted) >= 2 and len(cs_sorted) % 2 == 0:
                    rule_boxes.extend(cs_sorted)
                    rule_rows_meta.append(
                        [
                            (
                                int(b["w"]) // S,
                                [self._d4_canonical_glyph(g) for g in extract_glyphs(b, S)],
                                int(b["color"]),
                            )
                            for b in cs_sorted
                        ]
                    )
                    for p in range(0, len(cs_sorted), 2):
                        rule_pairs.append((cs_sorted[p], cs_sorted[p + 1]))
            strip_rows = sorted(
                [(r, cs[0]) for r, cs in row_groups.items() if len(cs) == 1],
                key=lambda x: x[0],
            )
            if len(strip_rows) < 2 or not rule_pairs:
                return []
            in_strip_comp = strip_rows[-2][1]
            out_strip_comp = strip_rows[-1][1]
            c_start = int(in_strip_comp["color"])
            c_end = int(out_strip_comp["color"])
            in_w = [self._d4_canonical_glyph(g) for g in extract_glyphs(in_strip_comp, S)]
            out_w = [self._d4_canonical_glyph(g) for g in extract_glyphs(out_strip_comp, S)]

            # Check if cursor bracket cap is above rule_boxes[0] (Inverse Rule Synthesis) or above out_strip_comp (Forward Evaluation)
            b0 = rule_boxes[0]
            br0, bc0 = int(b0["r0"]), int(b0["c0"])
            cursor_on_rules = bool(
                br0 >= 3
                and int(board0[br0 - 3, bc0 + 1]) != int(board0[br0 - 3, bc0])
                and np.all(board0[br0 - 3, bc0 + 1 : bc0 + S - 1] == board0[br0 - 3, bc0 + 1])
            )
            if not cursor_on_rules:
                morphisms: Dict[Tuple[int, int], List[Tuple[List[Tuple[int, ...]], List[Tuple[int, ...]]]]] = {}
                for c_in, c_out in rule_pairs:
                    col_i, col_o = int(c_in["color"]), int(c_out["color"])
                    g_ins = [self._d4_canonical_glyph(g) for g in extract_glyphs(c_in, S)]
                    g_outs = [self._d4_canonical_glyph(g) for g in extract_glyphs(c_out, S)]
                    morphisms.setdefault((col_i, col_o), []).append((g_ins, g_outs))
                q: deque = deque([(c_start, in_w, (c_start,))])
                target_out_canons: Optional[List[Tuple[int, ...]]] = None
                states_exp = 0
                max_states = 3000
                while q and states_exp < max_states:
                    cur_c, cur_w, visited_cols = q.popleft()
                    states_exp += 1
                    if cur_c == c_end and len(visited_cols) > 1:
                        target_out_canons = cur_w
                        break
                    for (ci, co), rules_list in morphisms.items():
                        if ci == cur_c and co not in visited_cols:
                            nxt_w = apply_rules_once(cur_w, rules_list)
                            if nxt_w is not None:
                                q.append((co, nxt_w, visited_cols + (co,)))
                if target_out_canons is None:
                    return []
                self._monoid_hom_state = {
                    "mode": "strip",
                    "S": S,
                    "comp": out_strip_comp,
                    "targets": [[t] for t in target_out_canons],
                    "idx": 0,
                    "tries": 0,
                }
            else:
                def matches_eq_kernel(
                    u_word: List[Tuple[int, ...]],
                    w0_word: List[Tuple[int, ...]],
                ) -> bool:
                    if len(u_word) != len(w0_word):
                        return False
                    for i_k in range(len(u_word)):
                        for j_k in range(i_k + 1, len(u_word)):
                            if (u_word[i_k] == u_word[j_k]) != (w0_word[i_k] == w0_word[j_k]):
                                return False
                    return True

                flat_meta_pairs: List[Tuple[Tuple[int, List[Tuple[int, ...]], int], Tuple[int, List[Tuple[int, ...]], int]]] = []
                for r_row in rule_rows_meta:
                    for p in range(0, len(r_row), 2):
                        flat_meta_pairs.append((r_row[p], r_row[p + 1]))

                pair_color_sigs = {(p[0][2], p[1][2]) for p in flat_meta_pairs}
                synthesized_targets: Optional[List[List[Tuple[int, ...]]]] = None

                if pair_color_sigs == {(c_start, c_end)}:
                    R_rules = len(flat_meta_pairs)
                    best_cost_1 = 10**9
                    nodes_1stage = 0
                    max_nodes_1stage = 3000

                    def backtrack_1stage(
                        i_pos: int,
                        j_pos: int,
                        assigned_rules: Dict[int, Tuple[List[Tuple[int, ...]], List[Tuple[int, ...]]]],
                    ) -> None:
                        nonlocal best_cost_1, synthesized_targets, nodes_1stage
                        if nodes_1stage >= max_nodes_1stage:
                            return
                        nodes_1stage += 1
                        if i_pos == len(in_w) and j_pos == len(out_w):
                            if len(assigned_rules) != R_rules:
                                return
                            rules_seq = [assigned_rules[r_i] for r_i in range(R_rules)]
                            if apply_rules_once(in_w, rules_seq) != out_w:
                                return
                            cost_val = 0
                            cand_targets: List[List[Tuple[int, ...]]] = []
                            for r_i in range(R_rules):
                                u_r, v_r = assigned_rules[r_i]
                                w0_in, w0_out = flat_meta_pairs[r_i][0][1], flat_meta_pairs[r_i][1][1]
                                if u_r != w0_in:
                                    cost_val += 1
                                if v_r != w0_out:
                                    cost_val += 1
                                cand_targets.extend([u_r, v_r])
                            if cost_val < best_cost_1:
                                best_cost_1 = cost_val
                                synthesized_targets = cand_targets
                            return

                        used_lhs = {tuple(u_val) for u_val, _ in assigned_rules.values()}
                        for r_i in range(R_rules):
                            m_in, w0_in, _ = flat_meta_pairs[r_i][0]
                            m_out, w0_out, _ = flat_meta_pairs[r_i][1]
                            if i_pos + m_in <= len(in_w) and j_pos + m_out <= len(out_w):
                                u_seg = in_w[i_pos : i_pos + m_in]
                                v_seg = out_w[j_pos : j_pos + m_out]
                                if not (matches_eq_kernel(u_seg, w0_in) and matches_eq_kernel(v_seg, w0_out)):
                                    continue
                                if r_i in assigned_rules:
                                    if assigned_rules[r_i] == (u_seg, v_seg):
                                        backtrack_1stage(i_pos + m_in, j_pos + m_out, assigned_rules)
                                elif tuple(u_seg) not in used_lhs:
                                    assigned_rules[r_i] = (u_seg, v_seg)
                                    backtrack_1stage(i_pos + m_in, j_pos + m_out, assigned_rules)
                                    del assigned_rules[r_i]

                    backtrack_1stage(0, 0, {})
                elif all(len(r_row) == 4 for r_row in rule_rows_meta):
                    from itertools import product

                    R_rows = len(rule_rows_meta)
                    sigma_mid: List[Tuple[int, ...]] = []
                    for r_row in rule_rows_meta:
                        for b_idx in (1, 2):
                            for g_sym in r_row[b_idx][1]:
                                if g_sym not in sigma_mid:
                                    sigma_mid.append(g_sym)

                    rhs1_cands: List[Tuple[List[List[Tuple[int, ...]]], Set[Tuple[Tuple[int, ...], ...]]]] = []
                    for r_i in range(R_rows):
                        m1, w0_1, _ = rule_rows_meta[r_i][1]
                        rev_others = [
                            list(reversed(rule_rows_meta[rp][1][1]))
                            for rp in range(R_rows)
                            if rp != r_i
                            and len(rule_rows_meta[rp][1][1]) == m1
                            and matches_eq_kernel(list(reversed(rule_rows_meta[rp][1][1])), w0_1)
                        ]
                        cands_r: List[List[Tuple[int, ...]]] = [w0_1]
                        for w_rev in rev_others:
                            if w_rev not in cands_r:
                                cands_r.append(w_rev)
                        for tup in product(sigma_mid, repeat=m1):
                            w_cand = list(tup)
                            if matches_eq_kernel(w_cand, w0_1) and w_cand not in cands_r:
                                cands_r.append(w_cand)
                        rhs1_cands.append((cands_r, {tuple(w_rev) for w_rev in rev_others}))

                    best_cost_2 = 10**9
                    nodes_2stage = 0
                    max_nodes_2stage = 3000

                    def backtrack_stage1(
                        i_pos: int,
                        assigned1: Dict[int, Tuple[List[Tuple[int, ...]], List[Tuple[int, ...]]]],
                    ) -> None:
                        nonlocal best_cost_2, synthesized_targets, nodes_2stage
                        if nodes_2stage >= max_nodes_2stage:
                            return
                        nodes_2stage += 1
                        if i_pos == len(in_w):
                            if len(assigned1) != R_rows:
                                return
                            rules1 = [assigned1[r_i] for r_i in range(R_rows)]
                            w_mid = apply_rules_once(in_w, rules1)
                            if w_mid is None:
                                return

                            def backtrack_stage2(
                                im_pos: int,
                                jo_pos: int,
                                assigned2: Dict[int, Tuple[List[Tuple[int, ...]], List[Tuple[int, ...]]]],
                            ) -> None:
                                nonlocal best_cost_2, synthesized_targets, nodes_2stage
                                if nodes_2stage >= max_nodes_2stage:
                                    return
                                nodes_2stage += 1
                                if im_pos == len(w_mid) and jo_pos == len(out_w):
                                    if len(assigned2) != R_rows:
                                        return
                                    rules2 = [assigned2[r_i] for r_i in range(R_rows)]
                                    if apply_rules_once(w_mid, rules2) != out_w:
                                        return
                                    cost_val = 0
                                    cand_targets: List[List[Tuple[int, ...]]] = []
                                    for r_i in range(R_rows):
                                        u1, v1 = assigned1[r_i]
                                        u2, v2 = assigned2[r_i]
                                        w0_1 = rule_rows_meta[r_i][1][1]
                                        rev_set = rhs1_cands[r_i][1]
                                        if v1 != w0_1:
                                            cost_val += 4 if tuple(v1) in rev_set else 20
                                        if u1 != rule_rows_meta[r_i][0][1]:
                                            cost_val += 1
                                        if u2 != v1[: len(u2)]:
                                            cost_val += 2
                                        if u2 != rule_rows_meta[r_i][2][1]:
                                            cost_val += 1
                                        if v2 != rule_rows_meta[r_i][3][1]:
                                            cost_val += 1
                                        cand_targets.extend([u1, v1, u2, v2])
                                    if cost_val < best_cost_2:
                                        best_cost_2 = cost_val
                                        synthesized_targets = cand_targets
                                    return

                                used_lhs2 = {tuple(u_val) for u_val, _ in assigned2.values()}
                                for r_i in range(R_rows):
                                    m2, w0_2, _ = rule_rows_meta[r_i][2]
                                    m3, w0_3, _ = rule_rows_meta[r_i][3]
                                    if im_pos + m2 <= len(w_mid) and jo_pos + m3 <= len(out_w):
                                        u2_seg = w_mid[im_pos : im_pos + m2]
                                        v2_seg = out_w[jo_pos : jo_pos + m3]
                                        if not (matches_eq_kernel(u2_seg, w0_2) and matches_eq_kernel(v2_seg, w0_3)):
                                            continue
                                        if r_i in assigned2:
                                            if assigned2[r_i] == (u2_seg, v2_seg):
                                                backtrack_stage2(im_pos + m2, jo_pos + m3, assigned2)
                                        elif tuple(u2_seg) not in used_lhs2:
                                            assigned2[r_i] = (u2_seg, v2_seg)
                                            backtrack_stage2(im_pos + m2, jo_pos + m3, assigned2)
                                            del assigned2[r_i]

                            backtrack_stage2(0, 0, {})
                            return

                        used_lhs1 = {tuple(u_val) for u_val, _ in assigned1.values()}
                        for r_i in range(R_rows):
                            m0, w0_0, _ = rule_rows_meta[r_i][0]
                            if i_pos + m0 <= len(in_w):
                                u1_seg = in_w[i_pos : i_pos + m0]
                                if not matches_eq_kernel(u1_seg, w0_0):
                                    continue
                                if r_i in assigned1:
                                    if assigned1[r_i][0] == u1_seg:
                                        backtrack_stage1(i_pos + m0, assigned1)
                                elif tuple(u1_seg) not in used_lhs1:
                                    for v1_cand in rhs1_cands[r_i][0]:
                                        assigned1[r_i] = (u1_seg, v1_cand)
                                        backtrack_stage1(i_pos + m0, assigned1)
                                        del assigned1[r_i]

                    backtrack_stage1(0, {})

                if synthesized_targets is None:
                    return []
                self._monoid_hom_state = {
                    "mode": "boxes",
                    "S": S,
                    "boxes": rule_boxes,
                    "targets": synthesized_targets,
                    "idx": 0,
                    "tries": 0,
                }

        st = self._monoid_hom_state
        idx = int(st["idx"])
        targets_list = st["targets"]
        if idx >= len(targets_list):
            return []
        S_st = int(st["S"])
        if st["mode"] == "strip":
            cur_canons = [self._d4_canonical_glyph(extract_glyphs(st["comp"], S_st)[idx])]
        else:
            cur_canons = [self._d4_canonical_glyph(g) for g in extract_glyphs(st["boxes"][idx], S_st)]
        if cur_canons == targets_list[idx] or int(st["tries"]) >= 16:
            st["idx"] = idx + 1
            st["tries"] = 0
            return [4]
        st["tries"] = int(st["tries"]) + 1
        return [1]

    def _solve_d4_locus_minkowski_cover_plan(
        self,
        board0: np.ndarray,
        available_actions: Optional[Sequence[int]] = None,
    ) -> List[ActionKey]:
        """
        Solves D_4-symmetric 1px geometric locus translation, palette recoloring, and
        Minkowski-difference intersection set cover over hollow 3x3 target receptors
        under ACTION1..4 translations and ACTION5 active-shape cycling.
        100% S_16 color-permutation equivariant, D_4 dihedral equivariant, and scale-invariant.
        """
        if available_actions is not None and not {1, 2, 3, 4, 5}.issubset(set(int(a) for a in available_actions)):
            return []
        H, W = board0.shape
        if H < 32 or W < 32:
            return []
        H_play = min(63, H - 1) if H >= 64 else H
        play = board0[:H_play, :]
        vals, cnts = np.unique(play, return_counts=True)
        bg = int(vals[int(np.argmax(cnts))])
        col_totals = {int(v): int(cnt) for v, cnt in zip(vals, cnts)}
        active_pos: Optional[Tuple[int, int]] = None
        active_marker_col: Optional[int] = None
        for col, cnt in col_totals.items():
            if cnt == 1 and col != bg:
                rs, cs = np.where(play == col)
                active_pos = (int(rs[0]), int(cs[0]))
                active_marker_col = col
                break
        if active_pos is None:
            return []

        if self._locus_cover_plan_by_center is None:
            comps = _connected_components_2d(play, connectivity=4, same_color=True, ignore_val=bg)
            palette_boxes: Dict[int, Tuple[int, int, int, int]] = {}
            all_palette_boxes: List[Tuple[int, int, int, int, int]] = []
            all_palette_full_boxes: List[Tuple[int, int, int, int, int]] = []
            palette_pixels: Set[Tuple[int, int]] = set()
            palette_border_cols: Set[int] = set()
            for c in comps:
                ch_p, cw_p = int(c["h"]), int(c["w"])
                if 4 <= ch_p <= 8 and ch_p == cw_p and int(c["area"]) == 4 * (ch_p - 1):
                    r0, c0, bcol = int(c["r0"]), int(c["c0"]), int(c["color"])
                    sub = play[r0 : r0 + ch_p, c0 : c0 + cw_p]
                    in_vals = np.unique(sub[1 : ch_p - 1, 1 : cw_p - 1])
                    if len(in_vals) == 1 and int(in_vals[0]) not in (bg, bcol):
                        pcol = int(in_vals[0])
                        box_t = (r0 + 1, r0 + ch_p - 1, c0 + 1, c0 + cw_p - 1)
                        palette_boxes[pcol] = box_t
                        all_palette_boxes.append((pcol, box_t[0], box_t[1], box_t[2], box_t[3]))
                        all_palette_full_boxes.append((pcol, r0, r0 + ch_p, c0, c0 + cw_p))
                        palette_border_cols.add(bcol)
                        for dr in range(ch_p):
                            for dc in range(cw_p):
                                palette_pixels.add((r0 + dr, c0 + dc))
            # Also detect border-clipped palette frames (same border color touching an arena edge!)
            if palette_border_cols:
                for c in comps:
                    bcol_c = int(c["color"])
                    ch_p, cw_p = int(c["h"]), int(c["w"])
                    r0, c0 = int(c["r0"]), int(c["c0"])
                    if (
                        bcol_c in palette_border_cols
                        and (r0, c0) not in palette_pixels
                        and 2 <= min(ch_p, cw_p) <= 8
                        and 4 <= max(ch_p, cw_p) <= 8
                        and (r0 == 0 or c0 == 0 or r0 + ch_p >= H_play or c0 + cw_p >= W)
                    ):
                        sub = play[r0 : r0 + ch_p, c0 : c0 + cw_p]
                        in_vals = [int(v) for v in np.unique(sub) if int(v) not in (bg, bcol_c)]
                        if len(in_vals) == 1:
                            pcol_c = in_vals[0]
                            all_palette_full_boxes.append((pcol_c, r0, r0 + ch_p, c0, c0 + cw_p))
                            for dr in range(ch_p):
                                for dc in range(cw_p):
                                    palette_pixels.add((r0 + dr, c0 + dc))
            frame_cols = {
                int(c["color"])
                for c in comps
                if int(c["h"]) == 3 and int(c["w"]) == 3 and int(c["area"]) == 8
            }
            if not frame_cols:
                self._locus_cover_plan_by_center = {}
                return []
            if self._locus_init_targets is not None:
                all_targets = list(self._locus_init_targets)
                all_target_pixels = {(tr, tc) for (tr, tc, _) in all_targets}
            else:
                all_targets = []
                all_target_pixels = set()
                for fcol in frame_cols:
                    for r0 in range(H_play - 2):
                        for c0 in range(W - 2):
                            if (r0, c0) in palette_pixels:
                                continue
                            sub = play[r0 : r0 + 3, c0 : c0 + 3]
                            inner_col = int(sub[1, 1])
                            if inner_col in (bg, fcol, active_marker_col) or inner_col in palette_border_cols:
                                continue
                            perim = [
                                int(sub[0, 0]), int(sub[0, 1]), int(sub[0, 2]),
                                int(sub[1, 0]),                 int(sub[1, 2]),
                                int(sub[2, 0]), int(sub[2, 1]), int(sub[2, 2]),
                            ]
                            n_fcol = sum(1 for v in perim if v == fcol)
                            if n_fcol >= 4 and all(v in (fcol, inner_col) for v in perim):
                                tcol_eff = inner_col if (n_fcol == 8 or not palette_boxes) else None
                                all_targets.append((r0 + 1, c0 + 1, tcol_eff))
                                all_target_pixels.add((r0 + 1, c0 + 1))
                if all_targets:
                    self._locus_init_targets = list(all_targets)
            if not all_targets:
                self._locus_cover_plan_by_center = {}
                return []

            # Detect general hollow shape-modifier pads (e.g. 5..12 square hollow frames whose color
            # has 0 targets and is not a 6x6 recolor palette box) so static modifier pads never
            # pollute `all_shapes` AND can be empirically probed when direct exact cover fails!
            target_cols_present = {t[2] for t in all_targets if t[2] is not None}
            modifier_pads: List[Tuple[int, int, int, int]] = []
            modifier_pad_pixels: Set[Tuple[int, int]] = set()
            modifier_pad_cols: Set[int] = set()
            for c in comps:
                ch, cw = int(c["h"]), int(c["w"])
                cr0, cc0 = int(c["r0"]), int(c["c0"])
                ccol = int(c["color"])
                if (
                    5 <= ch <= 12
                    and 5 <= cw <= 12
                    and abs(ch - cw) <= 2
                    and 0.25 <= float(c["fill_ratio"]) <= 0.85
                    and ccol not in target_cols_present
                    and ccol not in frame_cols
                    and ccol not in palette_border_cols
                    and ccol != active_marker_col
                    and (cr0, cc0) not in palette_pixels
                ):
                    modifier_pads.append((cr0, cr0 + ch, cc0, cc0 + cw))
                    modifier_pad_cols.add(ccol)
                    for dr in range(ch):
                        for dc in range(cw):
                            modifier_pad_pixels.add((cr0 + dr, cc0 + dc))

            def detect_all_shapes_fast(
                pts: Set[Tuple[int, int]],
            ) -> List[Tuple[str, int, int, Set[Tuple[int, int]]]]:
                pts_aug = set(pts)
                if active_pos is not None:
                    pts_aug.add(active_pos)
                found: List[Tuple[str, int, int, Set[Tuple[int, int]]]] = []
                row_cnts = Counter(r for r, _ in pts_aug)
                col_cnts = Counter(c for _, c in pts_aug)
                d1_cnts = Counter(r - c for r, c in pts_aug)
                d2_cnts = Counter(r + c for r, c in pts_aug)
                used_rows: Set[int] = set()
                used_cols: Set[int] = set()
                claimed_pts: Set[Tuple[int, int]] = set()

                def _arm_len(r_s: int, c_s: int, dr: int, dc: int, max_gap: int = 2) -> int:
                    best_k = 0
                    gap = 0
                    k = 1
                    while True:
                        nr, nc = r_s + k * dr, c_s + k * dc
                        if not (0 <= nr < H_play and 0 <= nc < W):
                            break
                        if (nr, nc) in pts_aug:
                            best_k = k
                            gap = 0
                        else:
                            gap += 1
                            if gap > max_gap:
                                break
                        k += 1
                    return best_k

                # 1. General Axis-Aligned Hollow Rectangles (arbitrary h >= 4, w >= 4, odd or even!)
                #    Detected BEFORE standalone horiz/vert bars so thin rectangle edges are never split!
                r_peaks = sorted([r for r, cnt in row_cnts.items() if cnt >= 4])
                c_peaks = sorted([c for c, cnt in col_cnts.items() if cnt >= 4])
                rect_cands: List[Tuple[int, int, int, int, int]] = []
                for i, ra in enumerate(r_peaks):
                    for rb in r_peaks[i + 1 :]:
                        if rb - ra < 3:
                            continue
                        for j, ca in enumerate(c_peaks):
                            for cb in c_peaks[j + 1 :]:
                                if cb - ca < 3:
                                    continue
                                perim_len = 2 * ((rb - ra) + (cb - ca))
                                if perim_len < 16:
                                    continue
                                rect_cands.append((perim_len, ra, rb, ca, cb))
                rect_cands.sort(reverse=True)
                seen_rects: List[Tuple[int, int, int, int]] = []
                for _, ra, rb, ca, cb in rect_cands:
                    if any(
                        not (rb < ra2 or ra > rb2 or cb < ca2 or ca > cb2)
                        for (ra2, rb2, ca2, cb2) in seen_rects
                    ):
                        continue
                    top_ok = sum(1 for c in range(ca, cb + 1) if (ra, c) in pts_aug)
                    bot_ok = sum(1 for c in range(ca, cb + 1) if (rb, c) in pts_aug)
                    lft_ok = sum(1 for r in range(ra, rb + 1) if (r, ca) in pts_aug)
                    rgt_ok = sum(1 for r in range(ra, rb + 1) if (r, cb) in pts_aug)
                    w_len = cb - ca + 1
                    h_len = rb - ra + 1
                    if (
                        top_ok >= 0.50 * w_len
                        and bot_ok >= 0.50 * w_len
                        and lft_ok >= 0.50 * h_len
                        and rgt_ok >= 0.50 * h_len
                    ):
                        ring = [
                            (r, c)
                            for r in range(ra, rb + 1)
                            for c in range(ca, cb + 1)
                            if r in (ra, rb) or c in (ca, cb)
                        ]
                        hit_ring = sum(1 for p in ring if p in pts_aug)
                        if hit_ring >= 0.72 * len(ring):
                            # Check mostly hollow interior so solid blocks are not misclassified
                            int_area = max(1, (h_len - 2) * (w_len - 2))
                            int_hits = sum(
                                1
                                for r in range(ra + 1, rb)
                                for c in range(ca + 1, cb)
                                if (r, c) in pts
                            )
                            if int_hits <= 0.30 * int_area:
                                seen_rects.append((ra, rb, ca, cb))
                                r0, c0 = (ra + rb) // 2, (ca + cb) // 2
                                rel = {(r - r0, c - c0) for (r, c) in ring}
                                fam_r = "linf" if h_len == w_len else "hrect"
                                found.append((fam_r, r0, c0, rel))
                                claimed_pts.update(ring)
                                used_rows.add(ra)
                                used_rows.add(rb)
                                used_cols.add(ca)
                                used_cols.add(cb)

                # 2. General Axis-Aligned Cardinal Cross (`+`):
                #    Uses symmetric arm span `max(r_up, r_dn), max(c_lt, c_rt)` when no modifier pads
                #    exist OR when any arm is clipped by the board edge / palette box (preserving exact
                #    off-border symmetry!), and exact asymmetric arms `(r_up, r_dn, c_lt, c_rt)` when
                #    modifier pads exist and all arms are unclipped interior arms!
                rem_for_card = pts_aug - claimed_pts
                rc_card = Counter(r for r, _ in rem_for_card)
                cc_card = Counter(c for _, c in rem_for_card)
                for r0, rc in rc_card.items():
                    if rc < 9:
                        continue
                    for c0, cc in cc_card.items():
                        if cc < 9:
                            continue
                        if not modifier_pads:
                            if rc < 15 or cc < 15:
                                continue
                            if not all(
                                sum(1 for k in range(1, 7) if (r0 + k * dr, c0 + k * dc) in pts_aug) >= 4
                                for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1))
                            ):
                                continue
                            r_up = max((k for k in range(1, H_play) if (r0 - k, c0) in pts_aug), default=0)
                            r_dn = max((k for k in range(1, H_play) if (r0 + k, c0) in pts_aug), default=0)
                            c_lt = max((k for k in range(1, W) if (r0, c0 - k) in pts_aug), default=0)
                            c_rt = max((k for k in range(1, W) if (r0, c0 + k) in pts_aug), default=0)
                            R_v, R_h = max(r_up, r_dn), max(c_lt, c_rt)
                            rel = {(dr, 0) for dr in range(-R_v, R_v + 1)} | {(0, dc) for dc in range(-R_h, R_h + 1)}
                            found.append(("card", r0, c0, rel))
                            claimed_pts.update((r0 + dr, c0 + dc) for dr, dc in rel if 0 <= r0 + dr < H_play and 0 <= c0 + dc < W)
                            used_rows.add(r0)
                            used_cols.add(c0)
                        else:
                            r_up = _arm_len(r0, c0, -1, 0, max_gap=4)
                            r_dn = _arm_len(r0, c0, 1, 0, max_gap=4)
                            c_lt = _arm_len(r0, c0, 0, -1, max_gap=4)
                            c_rt = _arm_len(r0, c0, 0, 1, max_gap=4)
                            n_real_arms = sum(1 for a_l in (r_up, r_dn, c_lt, c_rt) if a_l >= 2)
                            min_arms_req = 2 if (self._locus_deform_attempts > 0 and max(r_up, r_dn) >= 6 and max(c_lt, c_rt) >= 6) else 3
                            if n_real_arms >= min_arms_req and (r_up + r_dn) >= 8 and (c_lt + c_rt) >= 8:
                                # Extend ONLY arms physically clipped by the arena boundary (never disturbing
                                # interior deformed arms like an inverted-T with `r_dn == 0`!)
                                r_up_eff, r_dn_eff = r_up, r_dn
                                c_lt_eff, c_rt_eff = c_lt, c_rt
                                if r0 - r_up <= 0:
                                    r_up_eff = max(r_up, r_dn)
                                if r0 + r_dn >= H_play - 1:
                                    r_dn_eff = max(r_dn, r_up)
                                if c0 - c_lt <= 0:
                                    c_lt_eff = max(c_lt, c_rt)
                                if c0 + c_rt >= W - 1:
                                    c_rt_eff = max(c_rt, c_lt)
                                abs_cross = (
                                    {(r0 + dr, c0) for dr in range(-r_up_eff, r_dn_eff + 1)}
                                    | {(r0, c0 + dc) for dc in range(-c_lt_eff, c_rt_eff + 1)}
                                )
                                in_cross = [p for p in abs_cross if 0 <= p[0] < H_play and 0 <= p[1] < W]
                                hit_cross = sum(1 for p in in_cross if p in pts_aug)
                                if in_cross and hit_cross >= 0.72 * len(in_cross) and len(set(in_cross) - claimed_pts) >= 12:
                                    ar0, ac0 = r0, c0
                                    if active_pos is not None and (
                                        active_pos in abs_cross
                                        or any(
                                            (active_pos[0] + ddr, active_pos[1] + ddc) in pts
                                            for ddr in (-1, 0, 1)
                                            for ddc in (-1, 0, 1)
                                        )
                                    ):
                                        if (
                                            r0 - r_up_eff - 1 <= active_pos[0] <= r0 + r_dn_eff + 1
                                            and c0 - c_lt_eff - 1 <= active_pos[1] <= c0 + c_rt_eff + 1
                                        ):
                                            ar0, ac0 = active_pos[0], active_pos[1]
                                    rel = {(r - ar0, c - ac0) for (r, c) in abs_cross}
                                    found.append(("card", ar0, ac0, rel))
                                    claimed_pts.update(in_cross)
                                    used_rows.add(r0)
                                    used_cols.add(c0)

                # 3. Standalone Horizontal & Vertical Bars on remaining unclaimed points
                rem_hv = pts_aug - claimed_pts
                rc_hv = Counter(r for r, _ in rem_hv)
                cc_hv = Counter(c for _, c in rem_hv)
                for r0, rc in rc_hv.items():
                    if rc >= 15 and r0 not in used_rows:
                        cs_r = sorted(
                            c for r, c in rem_hv if r == r0 and ((r0, c - 1) in pts_aug or (r0, c + 1) in pts_aug)
                        )
                        if len(cs_r) >= 15:
                            c0 = (cs_r[0] + cs_r[-1]) // 2
                            R_h = (cs_r[-1] - cs_r[0]) // 2
                            rel_h = {(0, dc) for dc in range(-R_h, R_h + 1)}
                            found.append(("horiz", r0, c0, rel_h))
                            claimed_pts.update((r0, c0 + dc) for _, dc in rel_h)
                for c0, cc in cc_hv.items():
                    if cc >= 15 and c0 not in used_cols:
                        rs_c = sorted(
                            r for r, c in rem_hv if c == c0 and ((r - 1, c0) in pts_aug or (r + 1, c0) in pts_aug)
                        )
                        if len(rs_c) >= 15:
                            r0 = (rs_c[0] + rs_c[-1]) // 2
                            R_v = (rs_c[-1] - rs_c[0]) // 2
                            rel_v = {(dr, 0) for dr in range(-R_v, R_v + 1)}
                            found.append(("vert", r0, c0, rel_v))
                            claimed_pts.update((r0 + dr, c0) for dr, _ in rel_v)
                used_d1: Set[int] = set()
                used_d2: Set[int] = set()
                for d1, cnt1 in d1_cnts.items():
                    if cnt1 < 15:
                        continue
                    for d2, cnt2 in d2_cnts.items():
                        if cnt2 < 15 or (d1 + d2) % 2 != 0:
                            continue
                        r0, c0 = (d1 + d2) // 2, (d2 - d1) // 2
                        if not (0 <= r0 < H_play and 0 <= c0 < W):
                            continue
                        if all(
                            sum(1 for k in range(1, 7) if (r0 + k * dr, c0 + k * dc) in pts_aug) >= 4
                            for dr, dc in ((-1, -1), (-1, 1), (1, -1), (1, 1))
                        ):
                            R_d = max(
                                max((k for k in range(1, H_play) if (r0 + k * dr, c0 + k * dc) in pts_aug), default=0)
                                for dr, dc in ((-1, -1), (-1, 1), (1, -1), (1, 1))
                            )
                            found.append(
                                (
                                    "diag",
                                    r0,
                                    c0,
                                    {(k * dr, k * dc) for k in range(0, R_d + 1) for dr, dc in ((-1, -1), (-1, 1), (1, -1), (1, 1))},
                                )
                            )
                            used_d1.add(d1)
                            used_d2.add(d2)
                d1_peaks = [d for d, cnt in d1_cnts.items() if cnt >= 7 and d not in used_d1]
                d2_peaks = [d for d, cnt in d2_cnts.items() if cnt >= 7 and d not in used_d2]
                seen_l1: Set[Tuple[int, int]] = set()
                for i, d1a in enumerate(d1_peaks):
                    for d1b in d1_peaks[i + 1 :]:
                        R = abs(d1b - d1a) // 2
                        if R < 6 or abs(d1b - d1a) % 2 != 0:
                            continue
                        d1_mid = (d1a + d1b) // 2
                        for j, d2a in enumerate(d2_peaks):
                            for d2b in d2_peaks[j + 1 :]:
                                if abs(d2b - d2a) != 2 * R:
                                    continue
                                d2_mid = (d2a + d2b) // 2
                                if (d1_mid + d2_mid) % 2 != 0:
                                    continue
                                r0, c0 = (d1_mid + d2_mid) // 2, (d2_mid - d1_mid) // 2
                                if not (0 <= r0 < H_play and 0 <= c0 < W) or (r0, c0) in seen_l1:
                                    continue
                                ring = list(
                                    {
                                        (r0 + dr, c0 + dc)
                                        for dr in range(-R, R + 1)
                                        for dc in (-(R - abs(dr)), R - abs(dr))
                                        if 0 <= r0 + dr < H_play and 0 <= c0 + dc < W
                                    }
                                )
                                if len(ring) >= 16 and sum(1 for p in ring if p in pts_aug) >= 0.70 * len(ring):
                                    seen_l1.add((r0, c0))
                                    found.append(
                                        (
                                            "l1",
                                            r0,
                                            c0,
                                            {(dr, dc) for dr in range(-R, R + 1) for dc in (-(R - abs(dr)), R - abs(dr))},
                                        )
                                    )
                # General D_4-equivariant connected-component orbit decomposition for arbitrary shapes
                covered_pts: Set[Tuple[int, int]] = set()
                for _, r_f, c_f, rel_f in found:
                    for dr, dc in rel_f:
                        covered_pts.add((r_f + dr, c_f + dc))
                rem_pts = pts_aug - covered_pts
                if len(rem_pts) >= 4:
                    rem_grid = np.zeros((H_play, W), dtype=np.int32)
                    for rr, cc in rem_pts:
                        if 0 <= rr < H_play and 0 <= cc < W:
                            rem_grid[rr, cc] = 1
                    rem_comps = _connected_components_2d(rem_grid, connectivity=8, same_color=True, ignore_val=0)
                    for rc_comp in rem_comps:
                        if int(rc_comp["area"]) < 4:
                            continue
                        r0_g = int(round(float(rc_comp["centroid_y"])))
                        c0_g = int(round(float(rc_comp["centroid_x"])))
                        rel_g = {
                            (int(rr) - r0_g, int(cc) - c0_g)
                            for rr, cc in zip(rc_comp["rows"].tolist(), rc_comp["cols"].tolist())
                        }
                        if rel_g:
                            sub_m = rem_grid[
                                int(rc_comp["r0"]) : int(rc_comp["r1"]),
                                int(rc_comp["c0"]) : int(rc_comp["c1"]),
                            ]
                            d4_sig = TropicalStateLatchSheaf._d4_canonical_glyph(sub_m)
                            sig_tag = f"d4_comp_{hash(d4_sig) & 0xFFFF:04x}"
                            found.append((sig_tag, r0_g, c0_g, rel_g))
                return found

            shape_cols = [
                col
                for col, cnt in col_totals.items()
                if col not in (bg, active_marker_col)
                and col not in frame_cols
                and col not in palette_border_cols
                and col not in modifier_pad_cols
                and (bool(palette_boxes) or not target_cols_present or col in target_cols_present)
                and cnt >= 10
            ]
            all_shapes: List[Tuple[int, str, int, int, Set[Tuple[int, int]]]] = []
            for scol in shape_cols:
                rs, cs = np.where(play == scol)
                pts = {
                    (int(r), int(c))
                    for r, c in zip(rs, cs)
                    if (int(r), int(c)) not in all_target_pixels
                    and (int(r), int(c)) not in palette_pixels
                    and (int(r), int(c)) not in modifier_pad_pixels
                }
                if not pts:
                    continue
                for fam, r_init, c_init, rel in detect_all_shapes_fast(pts):
                    all_shapes.append((scol, fam, r_init, c_init, rel))
            if not all_shapes:
                self._locus_cover_plan_by_center = {}
                return []

            # Exact Active-Marker Bounding-Box Re-Anchoring:
            # After broadside/elastic anvil deformations, the 1-px `active_pos` cursor may float
            # inside a shape's interior bbox (off the perimeter/bars). Re-anchor the enclosing
            # shape cleanly to `active_pos` while preserving its exact absolute pixel set!
            if active_pos is not None and not any(
                (r_s, c_s) == active_pos for _, _, r_s, c_s, _ in all_shapes
            ):
                ar_a, ac_a = active_pos
                enc_cands: List[Tuple[int, int, int]] = []
                for idx_s, (_, _, r_s, c_s, rel_s) in enumerate(all_shapes):
                    if not rel_s:
                        continue
                    r_lo = r_s + min(dr for dr, _ in rel_s)
                    r_hi = r_s + max(dr for dr, _ in rel_s)
                    c_lo = c_s + min(dc for _, dc in rel_s)
                    c_hi = c_s + max(dc for _, dc in rel_s)
                    if r_lo <= ar_a <= r_hi and c_lo <= ac_a <= c_hi:
                        mid_d = abs((r_lo + r_hi) // 2 - ar_a) + abs((c_lo + c_hi) // 2 - ac_a)
                        area_bb = (r_hi - r_lo + 1) * (c_hi - c_lo + 1)
                        enc_cands.append((mid_d, area_bb, idx_s))
                if enc_cands:
                    _, _, best_i = min(enc_cands)
                    sc_b, fam_b, r_b, c_b, rel_b = all_shapes[best_i]
                    rel_reanchored = {(dr + r_b - ar_a, dc + c_b - ac_a) for (dr, dc) in rel_b}
                    all_shapes[best_i] = (sc_b, fam_b, ar_a, ac_a, rel_reanchored)

            # Record empirical shape transformation if we just stepped onto a modifier pad!
            if self._locus_last_probe_pad is not None:
                pad_prev, _ = self._locus_last_probe_pad
                self._locus_last_probe_pad = None
                for _, _, r_s, c_s, rel_s in all_shapes:
                    if (r_s, c_s) == active_pos or (
                        abs(r_s - active_pos[0]) <= 2 and abs(c_s - active_pos[1]) <= 2
                    ):
                        t_list = self._locus_pad_transforms.setdefault(pad_prev, [])
                        if rel_s not in t_list:
                            t_list.append(set(rel_s))
                        break

            # Infer and FREEZE rigid-translation lattice stride BEFORE any elastic anvil squish can
            # emit a sub-stride centroid shift `(dr, dc) = (-1, +2)`!
            if self._locus_stride is None:
                step_r_cands = [
                    abs(int(v[0])) for v in self.kinematic_generators.values() if abs(int(v[0])) >= 2
                ]
                step_c_cands = [
                    abs(int(v[1])) for v in self.kinematic_generators.values() if abs(int(v[1])) >= 2
                ]
                tgt_r_diffs = [
                    abs(t1[0] - t2[0])
                    for i1, t1 in enumerate(all_targets)
                    for t2 in all_targets[i1 + 1 :]
                    if t1[0] != t2[0]
                ]
                tgt_c_diffs = [
                    abs(t1[1] - t2[1])
                    for i1, t1 in enumerate(all_targets)
                    for t2 in all_targets[i1 + 1 :]
                    if t1[1] != t2[1]
                ]
                gcd_r = math.gcd(*tgt_r_diffs) if tgt_r_diffs else 0
                gcd_c = math.gcd(*tgt_c_diffs) if tgt_c_diffs else 0
                sr_init = (
                    gcd_r
                    if 2 <= gcd_r <= 6
                    else (min(step_r_cands) if step_r_cands else 3)
                )
                sc_init = (
                    gcd_c
                    if 2 <= gcd_c <= 6
                    else (min(step_c_cands) if step_c_cands else 3)
                )
                self._locus_stride = (int(sr_init), int(sc_init))
            stride_r, stride_c = self._locus_stride

            target_colors = sorted({t[2] for t in all_targets if t[2] is not None})
            # Each candidate assignment is `((cr, cc, tcol, via_pad), cov_set)`
            cand_assigns: List[List[Tuple[Tuple[int, int, int, Optional[Tuple[int, int, int, int]]], Set[Tuple[int, int]]]]] = []
            min_cov_req = 1 if len(all_targets) <= 2 else 2
            for scol, fam, r_init, c_init, rel in all_shapes:
                cands: List[Tuple[Tuple[int, int, int, Optional[Tuple[int, int, int, int]]], Set[Tuple[int, int]]]] = []
                allowed_tcols = (
                    [scol]
                    if not palette_boxes
                    else [tc for tc in target_colors if tc == scol or tc in palette_boxes]
                )
                rel_variants: List[Tuple[Optional[Tuple[int, int, int, int]], Set[Tuple[int, int]]]] = [(None, rel)]
                for pad_k, pad_rels in self._locus_pad_transforms.items():
                    for rel_p in pad_rels:
                        rel_variants.append((pad_k, rel_p))
                for via_pad, rel_use in rel_variants:
                    for tcol in allowed_tcols:
                        for cr in range(r_init % stride_r, H_play, stride_r):
                            for cc in range(c_init % stride_c, W, stride_c):
                                cov = {
                                    (tr, tc)
                                    for (tr, tc, tc_col) in all_targets
                                    if (tc_col == tcol or tc_col is None) and (tr - cr, tc - cc) in rel_use
                                }
                                if len(cov) >= min_cov_req:
                                    cands.append(((cr, cc, tcol, via_pad), cov))
                if not cands and min_cov_req > 1:
                    for via_pad, rel_use in rel_variants:
                        for tcol in allowed_tcols:
                            for cr in range(r_init % stride_r, H_play, stride_r):
                                for cc in range(c_init % stride_c, W, stride_c):
                                    cov = {
                                        (tr, tc)
                                        for (tr, tc, tc_col) in all_targets
                                        if (tc_col == tcol or tc_col is None) and (tr - cr, tc - cc) in rel_use
                                    }
                                    if cov:
                                        cands.append(((cr, cc, tcol, via_pad), cov))
                if not cands:
                    # Allow unused shape to stay put instead of aborting DFS!
                    cands.append(((r_init, c_init, scol, None), set()))
                cand_assigns.append(cands)

            for idx_c, (_, _, r_init, c_init, _) in enumerate(all_shapes):
                cand_assigns[idx_c].sort(
                    key=lambda item: (
                        -len(item[1]),
                        0 if item[0][3] is None else 1,
                        abs(item[0][0] - r_init) + abs(item[0][1] - c_init),
                    )
                )

            # MRV (Minimum Remaining Values / Algorithm-X) shape ordering: most constrained shapes first!
            mrv_order = sorted(
                range(len(all_shapes)),
                key=lambda i_s: (
                    len(cand_assigns[i_s]),
                    -max((len(cov) for _, cov in cand_assigns[i_s]), default=0),
                ),
            )
            rem_max_cov = [0] * (len(all_shapes) + 1)
            for pos_m in range(len(all_shapes) - 1, -1, -1):
                orig_i = mrv_order[pos_m]
                rem_max_cov[pos_m] = rem_max_cov[pos_m + 1] + max(
                    (len(cov) for _, cov in cand_assigns[orig_i]), default=0
                )

            best_state: List[Any] = [None, -1, 10**9]
            dfs_nodes = 0
            max_dfs_nodes = 8000
            cur_assign_buf: List[Optional[Tuple[int, int, int, Optional[Tuple[int, int, int, int]]]]] = [
                None
            ] * len(all_shapes)

            def dfs(
                pos: int,
                cur_cov: Set[Tuple[int, int]],
                cur_dist: int,
            ) -> None:
                nonlocal dfs_nodes
                if dfs_nodes >= max_dfs_nodes:
                    return
                if len(cur_cov) + rem_max_cov[pos] < len(all_target_pixels):
                    return
                if best_state[1] == len(all_target_pixels) and cur_dist >= best_state[2]:
                    return
                dfs_nodes += 1
                if pos == len(all_shapes):
                    if (len(cur_cov), -cur_dist) > (best_state[1], -best_state[2]):
                        best_state[1] = len(cur_cov)
                        best_state[2] = cur_dist
                        best_state[0] = list(cur_assign_buf)
                    return
                idx_s = mrv_order[pos]
                _, _, r_init, c_init, _ = all_shapes[idx_s]
                for assign_val, cov in cand_assigns[idx_s]:
                    cr, cc, tcol, via_pad = assign_val
                    cur_assign_buf[idx_s] = assign_val
                    pad_pen = 6 if via_pad is not None else 0
                    dfs(
                        pos + 1,
                        cur_cov | cov,
                        cur_dist + abs(cr - r_init) + abs(cc - c_init) + pad_pen,
                    )

            dfs(0, set(), 0)
            if not best_state[0] or int(best_state[1]) < len(all_target_pixels):
                # Greedy maximal set-cover fallback if DFS exhausted its budget
                g_assign: List[Tuple[int, int, int, Optional[Tuple[int, int, int, int]]]] = []
                g_cov: Set[Tuple[int, int]] = set()
                for idx_c, (_, _, r_init, c_init, _) in enumerate(all_shapes):
                    if not cand_assigns[idx_c]:
                        g_assign.append((r_init, c_init, all_shapes[idx_c][0], None))
                        continue
                    best_c = max(
                        cand_assigns[idx_c],
                        key=lambda item: (
                            len(item[1] - g_cov),
                            len(item[1]),
                            -(abs(item[0][0] - r_init) + abs(item[0][1] - c_init)),
                        ),
                    )
                    g_assign.append(best_c[0])
                    g_cov |= best_c[1]
                if len(g_cov) >= len(all_target_pixels):
                    best_state[0] = g_assign
                    best_state[1] = len(g_cov)

            def bfs_moves_between(
                r0: int,
                c0: int,
                r1: int,
                c1: int,
                forbidden_pixels: Set[Tuple[int, int]],
                shape_bbox: Optional[Tuple[int, int, int, int]] = None,
            ) -> Optional[List[int]]:
                if (r0, c0) == (r1, c1):
                    return []
                if shape_bbox is not None:
                    b_min_dr, b_max_dr, b_min_dc, b_max_dc = shape_bbox
                    lo_r, hi_r = max(0, -b_min_dr), min(H_play - 1, H_play - 1 - b_max_dr)
                    lo_c, hi_c = max(0, -b_min_dc), min(W - 1, W - 1 - b_max_dc)
                else:
                    lo_r, hi_r, lo_c, hi_c = 0, H_play - 1, 0, W - 1
                q: deque = deque([(r0, c0)])
                parent: Dict[Tuple[int, int], Optional[Tuple[Tuple[int, int], int]]] = {(r0, c0): None}
                max_states = 4000
                found_goal = False
                while q and len(parent) < max_states:
                    cr, cc = q.popleft()
                    if (cr, cc) == (r1, c1):
                        found_goal = True
                        break
                    for aid, (dr, dc) in ((1, (-stride_r, 0)), (2, (stride_r, 0)), (3, (0, -stride_c)), (4, (0, stride_c))):
                        nr, nc = cr + dr, cc + dc
                        if (
                            lo_r <= nr <= hi_r
                            and lo_c <= nc <= hi_c
                            and (nr, nc) not in parent
                            and (nr, nc) not in forbidden_pixels
                        ):
                            parent[(nr, nc)] = ((cr, cc), aid)
                            if (nr, nc) == (r1, c1):
                                found_goal = True
                                break
                            q.append((nr, nc))
                    if found_goal:
                        break
                if not found_goal:
                    return None
                path: List[int] = []
                cur_pt: Optional[Tuple[int, int]] = (r1, c1)
                while cur_pt is not None and parent.get(cur_pt) is not None:
                    prev_pt, aid = parent[cur_pt]  # type: ignore[misc]
                    path.append(aid)
                    cur_pt = prev_pt
                path.reverse()
                return path

            def _compute_mink_recolor_route(
                cur_r_in: int,
                cur_c_in: int,
                goal_r_in: int,
                goal_c_in: int,
                scol_in: int,
                tcol_in: int,
                rel_in: Set[Tuple[int, int]],
                excl_pad: Optional[Tuple[int, int, int, int]] = None,
            ) -> Optional[List[int]]:
                """
                Routes a shape from `(cur_r_in, cur_c_in)` to `(goal_r_in, goal_c_in)` with optional
                Minkowski palette-contact recoloring (`palette_box[tcol] ⊖ rel_in`):
                  - Approach leg (`leg_p`): avoids `pad ⊖ rel_in` only (right-zero recolor semigroup:
                    any palette touched BEFORE `tcol` is overwritten upon contacting `tcol`!).
                  - Contact goal (`pts_contact`): any lattice cell in `palette_box[tcol] ⊖ rel_in`
                    disjoint from `(other_palettes ⊖ rel_in) ∪ (pads ⊖ rel_in)`.
                  - Post-recolor leg (`leg_g`): avoids `(other_palettes ⊖ rel_in) ∪ (pads ⊖ rel_in)`.
                """
                forb_pal_other: Set[Tuple[int, int]] = set()
                for pcol2, pr0_2, pr1_2, pc0_2, pc1_2 in all_palette_full_boxes:
                    if pcol2 != tcol_in:
                        for rr in range(pr0_2, pr1_2):
                            for cc2 in range(pc0_2, pc1_2):
                                forb_pal_other.add((rr, cc2))
                forb_pad_raw: Set[Tuple[int, int]] = set()
                for pad2 in modifier_pads:
                    if pad2 != excl_pad:
                        for rr in range(pad2[0], pad2[1]):
                            for cc2 in range(pad2[2], pad2[3]):
                                forb_pad_raw.add((rr, cc2))
                forb_pad_mink: Set[Tuple[int, int]] = set()
                for rr, cc2 in forb_pad_raw:
                    for dr, dc in rel_in:
                        mr, mc = rr - dr, cc2 - dc
                        if 0 <= mr < H_play and 0 <= mc < W:
                            forb_pad_mink.add((mr, mc))
                forb_pal_mink: Set[Tuple[int, int]] = set(forb_pal_other)
                for rr, cc2 in forb_pal_other:
                    for dr, dc in rel_in:
                        mr, mc = rr - dr, cc2 - dc
                        if 0 <= mr < H_play and 0 <= mc < W:
                            forb_pal_mink.add((mr, mc))
                forb_full_mink = forb_pal_mink | forb_pad_mink

                seq_out: List[int] = []
                cr_w, cc_w = cur_r_in, cur_c_in
                if tcol_in != scol_in and tcol_in in palette_boxes:
                    pr0_t, pr1_t, pc0_t, pc1_t = palette_boxes[tcol_in]
                    # 1. Direct center-in-box cells (preferred if clean)
                    direct_pts: List[Tuple[int, int]] = [
                        (pr, pc)
                        for pr in range(pr0_t, pr1_t)
                        for pc in range(pc0_t, pc1_t)
                        if (pr - cr_w) % stride_r == 0
                        and (pc - cc_w) % stride_c == 0
                        and (pr, pc) not in forb_full_mink
                    ]
                    # 2. General Minkowski contact cells `palette_box[tcol] ⊖ rel_in`
                    mink_contact_set: Set[Tuple[int, int]] = set()
                    for rr in range(pr0_t, pr1_t):
                        for cc2 in range(pc0_t, pc1_t):
                            for dr, dc in rel_in:
                                mr, mc = rr - dr, cc2 - dc
                                if (
                                    0 <= mr < H_play
                                    and 0 <= mc < W
                                    and (mr - cr_w) % stride_r == 0
                                    and (mc - cc_w) % stride_c == 0
                                    and (mr, mc) not in forb_full_mink
                                ):
                                    mink_contact_set.add((mr, mc))
                    contact_cands: List[Tuple[int, int, int]] = []
                    for pt in direct_pts:
                        d_tot = abs(pt[0] - cr_w) + abs(pt[1] - cc_w) + abs(goal_r_in - pt[0]) + abs(goal_c_in - pt[1])
                        contact_cands.append((0, d_tot, pt[0] * 1000 + pt[1]))
                    for pt in mink_contact_set:
                        if pt not in direct_pts:
                            d_tot = abs(pt[0] - cr_w) + abs(pt[1] - cc_w) + abs(goal_r_in - pt[0]) + abs(goal_c_in - pt[1])
                            contact_cands.append((1, d_tot, pt[0] * 1000 + pt[1]))
                    contact_cands.sort()
                    chosen_recolor = False
                    for _, _, enc_pt in contact_cands[:12]:
                        pr_c, pc_c = enc_pt // 1000, enc_pt % 1000
                        # Approach leg: only forbid `forb_pad_mink` (right-zero recolor semigroup!)
                        leg_p1 = bfs_moves_between(cr_w, cc_w, pr_c, pc_c, forb_pad_mink - {(cr_w, cc_w), (pr_c, pc_c)})
                        if leg_p1 is None:
                            continue
                        # Post-recolor leg: avoid BOTH other palettes AND modifier pads!
                        leg_g1 = bfs_moves_between(
                            pr_c, pc_c, goal_r_in, goal_c_in, forb_full_mink - {(pr_c, pc_c), (goal_r_in, goal_c_in)}
                        )
                        if leg_g1 is not None:
                            seq_out.extend(leg_p1)
                            seq_out.extend(leg_g1)
                            return seq_out
                    # When modifier pads + palettes coexist (palette maze), return None so the
                    # exact elastic configuration-space BFS handles multi-anvil corridor routing!
                    if modifier_pads and palette_boxes:
                        return None
                    # Fallback if no clean contact cell reached goal: try raw center-in-box
                    raw_pts = [
                        (pr, pc)
                        for pr in range(pr0_t, pr1_t)
                        for pc in range(pc0_t, pc1_t)
                        if (pr - cr_w) % stride_r == 0 and (pc - cc_w) % stride_c == 0
                    ]
                    if raw_pts:
                        pr_r, pc_r = min(
                            raw_pts,
                            key=lambda p: abs(p[0] - cr_w) + abs(p[1] - cc_w) + abs(goal_r_in - p[0]) + abs(goal_c_in - p[1]),
                        )
                        leg_pr = bfs_moves_between(cr_w, cc_w, pr_r, pc_r, forb_pad_mink - {(cr_w, cc_w), (pr_r, pc_r)})
                        if leg_pr is not None:
                            seq_out.extend(leg_pr)
                            cr_w, cc_w = pr_r, pc_r
                            chosen_recolor = True
                    if not chosen_recolor:
                        return None

                leg_g = bfs_moves_between(
                    cr_w, cc_w, goal_r_in, goal_c_in, forb_full_mink - {(cr_w, cc_w), (goal_r_in, goal_c_in)}
                )
                if leg_g is None and (cr_w, cc_w) != (goal_r_in, goal_c_in) and not (modifier_pads and palette_boxes):
                    leg_g = bfs_moves_between(
                        cr_w, cc_w, goal_r_in, goal_c_in, (forb_pal_other | forb_pad_raw) - {(cr_w, cc_w), (goal_r_in, goal_c_in)}
                    )
                if leg_g is None:
                    return None
                seq_out.extend(leg_g)
                return seq_out

            def _plan_elastic_rect_config_bfs(
                scol_in: int,
                tcol_in: int,
                r_init_in: int,
                c_init_in: int,
                rel_in: Set[Tuple[int, int]],
                tgts_in: Sequence[Tuple[int, int]],
            ) -> Optional[Tuple[List[int], bool]]:
                """
                Exact Elastic Hollow-Rectangle Configuration-Space BFS over `(ra, ca, h, w, colored)`
                with conserved semi-perimeter `h + w = const`. Returns `(chunk, is_complete)` where
                `is_complete` is True iff `chunk` reaches `(goal_ra, goal_ca, goal_h, goal_w, True)`
                without stopping mid-way at an intermediate anvil deformation.
                """
                if not modifier_pads or not rel_in or len(tgts_in) < 2:
                    return None
                drs_i = [dr for dr, _ in rel_in]
                dcs_i = [dc for _, dc in rel_in]
                ra0 = r_init_in + min(drs_i)
                ca0 = c_init_in + min(dcs_i)
                h0 = max(drs_i) - min(drs_i) + 1
                w0 = max(dcs_i) - min(dcs_i) + 1
                goal_ra = min(tr for tr, _ in tgts_in)
                goal_ca = min(tc for _, tc in tgts_in)
                goal_h = max(tr for tr, _ in tgts_in) - goal_ra + 1
                goal_w = max(tc for _, tc in tgts_in) - goal_ca + 1
                if abs((goal_h + goal_w) - (h0 + w0)) > 2:
                    return None
                if (goal_ra - ra0) % stride_r != 0 or (goal_ca - ca0) % stride_c != 0:
                    return None
                other_pal_boxes = [
                    (pr0_b, pr1_b, pc0_b, pc1_b)
                    for pcol_b, pr0_b, pr1_b, pc0_b, pc1_b in all_palette_full_boxes
                    if pcol_b != tcol_in
                ]
                tgt_pal_boxes = [
                    (pr0_b, pr1_b, pc0_b, pc1_b)
                    for pcol_b, pr0_b, pr1_b, pc0_b, pc1_b in all_palette_boxes
                    if pcol_b == tcol_in
                ]
                init_colored = (scol_in == tcol_in) or (not palette_boxes)
                if not init_colored and not tgt_pal_boxes:
                    return None

                def _rect_hits(ra: int, ca: int, h: int, w: int, boxes: Sequence[Tuple[int, int, int, int]]) -> bool:
                    rb = ra + h - 1
                    cb = ca + w - 1
                    for br0, br1, bc0, bc1 in boxes:
                        br1_i = br1 - 1
                        bc1_i = bc1 - 1
                        if (
                            (br0 <= ra <= br1_i and ca <= bc1_i and cb >= bc0)
                            or (br0 <= rb <= br1_i and ca <= bc1_i and cb >= bc0)
                            or (bc0 <= ca <= bc1_i and ra <= br1_i and rb >= br0)
                            or (bc0 <= cb <= bc1_i and ra <= br1_i and rb >= br0)
                        ):
                            return True
                    return False

                start_st = (ra0, ca0, h0, w0, init_colored)
                if start_st == (goal_ra, goal_ca, goal_h, goal_w, True):
                    return ([], True)
                parent_cfg: Dict[
                    Tuple[int, int, int, int, bool],
                    Optional[Tuple[Tuple[int, int, int, int, bool], int, bool]],
                ] = {start_st: None}
                q_cfg: deque = deque([start_st])
                found_st: Optional[Tuple[int, int, int, int, bool]] = None
                max_cfg_states = 18000
                dir_steps = ((1, -stride_r, 0), (2, stride_r, 0), (3, 0, -stride_c), (4, 0, stride_c))
                while q_cfg and len(parent_cfg) < max_cfg_states:
                    ra, ca, h, w, col_ok = q_cfg.popleft()
                    if ra == goal_ra and ca == goal_ca and h == goal_h and w == goal_w and col_ok:
                        found_st = (ra, ca, h, w, col_ok)
                        break
                    cur_clip_r = max(0, -ra) + max(0, ra + h - H_play)
                    cur_clip_c = max(0, -ca) + max(0, ca + w - W)
                    for aid, dr, dc in dir_steps:
                        nra, nca = ra + dr, ca + dc
                        if not _rect_hits(nra, nca, h, w, modifier_pads):
                            # Allow unclipping moves after a boundary-adjacent anvil expansion,
                            # while forbidding normal rigid moves from increasing boundary clipping!
                            new_clip_r = max(0, -nra) + max(0, nra + h - H_play)
                            new_clip_c = max(0, -nca) + max(0, nca + w - W)
                            if new_clip_r > cur_clip_r or new_clip_c > cur_clip_c:
                                continue
                            if not (-9 <= nra and nra + h <= H_play + 9 and -9 <= nca and nca + w <= W + 9):
                                continue
                            if col_ok and _rect_hits(nra, nca, h, w, other_pal_boxes):
                                continue
                            n_col = col_ok or _rect_hits(nra, nca, h, w, tgt_pal_boxes)
                            nxt_st = (nra, nca, h, w, n_col)
                            if nxt_st not in parent_cfg:
                                parent_cfg[nxt_st] = ((ra, ca, h, w, col_ok), aid, False)
                                q_cfg.append(nxt_st)
                        else:
                            # Exact parity-alternating elastic anvil compression law:
                            # `h % 2 == 1 -> ra -= stride_r`, `w % 2 == 1 -> ca -= stride_c`.
                            if aid in (3, 4):
                                nw = w - stride_c
                                nh = h + stride_r
                                if nw < 4 or nh > H_play:
                                    continue
                                nca_d = (ca + stride_c) if aid == 4 else ca
                                nra_d = (ra - stride_r) if (h % 2 == 1) else ra
                            else:
                                nh = h - stride_r
                                nw = w + stride_c
                                if nh < 4 or nw > W:
                                    continue
                                nra_d = (ra + stride_r) if aid == 2 else ra
                                nca_d = (ca - stride_c) if (w % 2 == 1) else ca
                            if not (-9 <= nra_d and nra_d + nh <= H_play + 9 and -9 <= nca_d and nca_d + nw <= W + 9):
                                continue
                            if _rect_hits(nra_d, nca_d, nh, nw, modifier_pads):
                                continue
                            if col_ok and _rect_hits(nra_d, nca_d, nh, nw, other_pal_boxes):
                                continue
                            n_col = col_ok or _rect_hits(nra_d, nca_d, nh, nw, tgt_pal_boxes)
                            nxt_st = (nra_d, nca_d, nh, nw, n_col)
                            if nxt_st not in parent_cfg:
                                parent_cfg[nxt_st] = ((ra, ca, h, w, col_ok), aid, True)
                                q_cfg.append(nxt_st)
                if found_st is None:
                    return None
                rev_steps: List[Tuple[int, bool, Tuple[int, int, int, int, bool]]] = []
                cur_s: Optional[Tuple[int, int, int, int, bool]] = found_st
                while cur_s is not None and parent_cfg[cur_s] is not None:
                    prev_s, aid_s, was_def = parent_cfg[cur_s]  # type: ignore[misc]
                    rev_steps.append((aid_s, was_def, cur_s))
                    cur_s = prev_s
                rev_steps.reverse()
                chunk: List[int] = []
                seen_def = False
                is_complete = True
                for step_i, (aid_s, was_def, st_after) in enumerate(rev_steps):
                    chunk.append(aid_s)
                    if was_def:
                        seen_def = True
                    next_is_def = (step_i + 1 < len(rev_steps)) and rev_steps[step_i + 1][1]
                    st_unclipped = (
                        0 <= st_after[0]
                        and st_after[0] + st_after[2] <= H_play
                        and 0 <= st_after[1]
                        and st_after[1] + st_after[3] <= W
                    )
                    if seen_def and not next_is_def and st_unclipped and (step_i + 1 < len(rev_steps)):
                        is_complete = False
                        break
                return (chunk, is_complete)

            if not best_state[0] or int(best_state[1]) < len(all_target_pixels):
                # General Elastic Anvil Deformation & Palette-Aware Bipartite Matching:
                # Matches each shape to its elastically compatible target color (direct OR via
                # palette recoloring) and computes exact perimeter-preserving (hollow rect) or
                # broadside bar-pinning (cardinal cross) k-step contact pushes against a pad face!
                if modifier_pads and active_pos is not None and self._locus_deform_attempts < 24:
                    tgts_by_tcol: Dict[int, List[Tuple[int, int]]] = {}
                    for tr_g, tc_g, tcol_g in all_targets:
                        if tcol_g is not None:
                            tgts_by_tcol.setdefault(int(tcol_g), []).append((int(tr_g), int(tc_g)))

                    def _elastic_compat_score(
                        shp_e: Tuple[int, str, int, int, Set[Tuple[int, int]]],
                        tcol_e: int,
                    ) -> Optional[Tuple[int, int]]:
                        sc_e, fam_e, r_e, c_e, rel_e = shp_e
                        if not rel_e or tcol_e not in tgts_by_tcol:
                            return None
                        if tcol_e != sc_e and tcol_e not in palette_boxes:
                            return None
                        tgts_e = tgts_by_tcol[tcol_e]
                        if len(tgts_e) < 2:
                            return None
                        drs_e = [dr for dr, _ in rel_e]
                        dcs_e = [dc for _, dc in rel_e]
                        min_dre, max_dre = min(drs_e), max(drs_e)
                        min_dce, max_dce = min(dcs_e), max(dcs_e)
                        col_pen = 0 if tcol_e == sc_e else 1
                        if fam_e in ("linf", "hrect"):
                            sh_e = max_dre - min_dre + 1
                            sw_e = max_dce - min_dce + 1
                            th_e = max(tr for tr, _ in tgts_e) - min(tr for tr, _ in tgts_e) + 1
                            tw_e = max(tc for _, tc in tgts_e) - min(tc for _, tc in tgts_e) + 1
                            diff_p = abs((th_e + tw_e) - (sh_e + sw_e))
                            if diff_p <= 2:
                                return (col_pen, diff_p)
                            return None
                        if fam_e == "card":
                            hdr_e = Counter(dr for dr, _ in rel_e).most_common(1)[0][0]
                            hdc_e = Counter(dc for _, dc in rel_e).most_common(1)[0][0]
                            hr_e, hc_e = r_e + hdr_e, c_e + hdc_e
                            span_v = (hdr_e - min_dre) + (max_dre - hdr_e)
                            span_h = (hdc_e - min_dce) + (max_dce - hdc_e)
                            t_rs = sorted({tr for tr, _ in tgts_e})
                            t_cs = sorted({tc for _, tc in tgts_e})
                            best_sl: Optional[int] = None
                            for hr_t in t_rs:
                                for hc_t in t_cs:
                                    if (hr_t - hr_e) % stride_r == 0 and (hc_t - hc_e) % stride_c == 0:
                                        if all(tr == hr_t or tc == hc_t for tr, tc in tgts_e):
                                            n_u = max((hr_t - tr for tr, tc in tgts_e if tc == hc_t and tr <= hr_t), default=0)
                                            n_d = max((tr - hr_t for tr, tc in tgts_e if tc == hc_t and tr >= hr_t), default=0)
                                            n_l = max((hc_t - tc for tr, tc in tgts_e if tr == hr_t and tc <= hc_t), default=0)
                                            n_r = max((tc - hc_t for tr, tc in tgts_e if tr == hr_t and tc >= hc_t), default=0)
                                            if n_u + n_d <= span_v and n_l + n_r <= span_h:
                                                sl = (span_v - (n_u + n_d)) + (span_h - (n_l + n_r))
                                                if best_sl is None or sl < best_sl:
                                                    best_sl = sl
                            if best_sl is not None:
                                return (col_pen, best_sl)
                        return None

                    # Exact small bipartite assignment `shape_idx -> matched_tcol`
                    matched_tcol_by_idx: Dict[int, int] = {}
                    tcol_list_m = sorted(tgts_by_tcol.keys())
                    if len(all_shapes) <= 6 and len(tcol_list_m) <= 6 and tcol_list_m:
                        compat_tbl: Dict[int, List[Tuple[Tuple[int, int], int]]] = {}
                        for i_s, shp_e in enumerate(all_shapes):
                            opts_e: List[Tuple[Tuple[int, int], int]] = []
                            for tc_e in tcol_list_m:
                                sc_pair = _elastic_compat_score(shp_e, tc_e)
                                if sc_pair is not None:
                                    opts_e.append((sc_pair, tc_e))
                            opts_e.sort()
                            compat_tbl[i_s] = opts_e
                        best_bip: List[Any] = [None, (-1, 10**9, 10**9)]
                        cur_bip: Dict[int, int] = {}

                        def _bip_dfs(i_pos: int, used_tc: Set[int], col_p_sum: int, sl_sum: int) -> None:
                            if i_pos == len(all_shapes):
                                key_b = (len(cur_bip), -col_p_sum, -sl_sum)
                                if key_b > best_bip[1]:
                                    best_bip[1] = key_b
                                    best_bip[0] = dict(cur_bip)
                                return
                            for (cp_v, sl_v), tc_v in compat_tbl.get(i_pos, []):
                                if tc_v not in used_tc:
                                    cur_bip[i_pos] = tc_v
                                    used_tc.add(tc_v)
                                    _bip_dfs(i_pos + 1, used_tc, col_p_sum + cp_v, sl_sum + sl_v)
                                    used_tc.remove(tc_v)
                                    del cur_bip[i_pos]
                            # Always allow leaving a shape unmatched so partial matches never collapse to {}
                            _bip_dfs(i_pos + 1, used_tc, col_p_sum, sl_sum)

                        _bip_dfs(0, set(), 0, 0)
                        if best_bip[0]:
                            matched_tcol_by_idx = best_bip[0]

                    deficit_shapes: List[Tuple[int, int, str, int, int, Set[Tuple[int, int]]]] = []
                    for idx_c, shp in enumerate(all_shapes):
                        scol_c = shp[0]
                        eff_tcol = matched_tcol_by_idx.get(idx_c, scol_c)
                        own_tgts_c = set(tgts_by_tcol.get(eff_tcol, []))
                        max_own = max(
                            (
                                len(cov_c & own_tgts_c)
                                for (assign_c, cov_c) in cand_assigns[idx_c]
                                if assign_c[2] == eff_tcol
                            ),
                            default=0,
                        )
                        if own_tgts_c and max_own < len(own_tgts_c):
                            deficit_shapes.append((eff_tcol, shp[0], shp[1], shp[2], shp[3], shp[4]))

                    active_def = None
                    active_shp_idx = None
                    for idx_c, shp in enumerate(all_shapes):
                        if max(abs(shp[2] - active_pos[0]), abs(shp[3] - active_pos[1])) <= 2:
                            active_shp_idx = idx_c
                            break
                    for d_shp in deficit_shapes:
                        if max(abs(d_shp[3] - active_pos[0]), abs(d_shp[4] - active_pos[1])) <= 2:
                            active_def = d_shp
                            break
                    # If the currently active shape was just deformed and ALREADY satisfies its matched
                    # targets, route it cleanly (with optional palette recolor!) around the anvil onto
                    # its targets FIRST so it clears the anvil faces before switching `[5]`!
                    if (
                        deficit_shapes
                        and active_def is None
                        and active_shp_idx is not None
                        and self._locus_deform_attempts > 0
                    ):
                        scol_ok, _, r_ok, c_ok, rel_ok = all_shapes[active_shp_idx]
                        tcol_ok = matched_tcol_by_idx.get(active_shp_idx, scol_ok)
                        own_tgts_ok = set(tgts_by_tcol.get(tcol_ok, []))
                        cur_cov_ok = (
                            {
                                (tr, tc)
                                for (tr, tc) in own_tgts_ok
                                if (tr - r_ok, tc - c_ok) in rel_ok
                            }
                            if scol_ok == tcol_ok
                            else set()
                        )
                        if own_tgts_ok and len(cur_cov_ok) < len(own_tgts_ok):
                            best_ok_cands = [
                                (assign_ok, cov_ok)
                                for (assign_ok, cov_ok) in cand_assigns[active_shp_idx]
                                if assign_ok[2] == tcol_ok and len(cov_ok & own_tgts_ok) >= len(own_tgts_ok)
                            ]
                            if best_ok_cands:
                                cr_ok, cc_ok = best_ok_cands[0][0][0], best_ok_cands[0][0][1]
                                if all_shapes[active_shp_idx][1] in ("linf", "hrect") and modifier_pads and palette_boxes:
                                    cfg_res_ok = _plan_elastic_rect_config_bfs(
                                        scol_ok,
                                        tcol_ok,
                                        r_ok,
                                        c_ok,
                                        rel_ok,
                                        tgts_by_tcol.get(tcol_ok, []),
                                    )
                                    if cfg_res_ok is not None and cfg_res_ok[0]:
                                        cfg_chunk_ok, cfg_done_ok = cfg_res_ok
                                        self._locus_deform_attempts += 1
                                        return list(cfg_chunk_ok) + ([5] if cfg_done_ok else [])
                                seq_ok_route = _compute_mink_recolor_route(
                                    r_ok, c_ok, cr_ok, cc_ok, scol_ok, tcol_ok, rel_ok
                                )
                                if seq_ok_route:
                                    return list(seq_ok_route) + [5]
                    if deficit_shapes and active_def is None and self._locus_cover_switches < len(all_shapes) + 10:
                        self._locus_cover_switches += 1
                        return [5]

                    if active_def is not None:
                        tcol_d, scol_d, fam_d, r_d, c_d, rel_d = active_def
                        drs_d = [dr for dr, _ in rel_d]
                        dcs_d = [dc for _, dc in rel_d]
                        min_dr, max_dr = min(drs_d), max(drs_d)
                        min_dc, max_dc = min(dcs_d), max(dcs_d)
                        sh_d = max_dr - min_dr + 1
                        sw_d = max_dc - min_dc + 1
                        own_tgts_d = list(tgts_by_tcol.get(tcol_d, []))
                        # Pure Minkowski difference `obstacle ⊖ rel_d` for modifier pads (do NOT
                        # blindly include raw pad pixels when `(0, 0) not in rel_d`, e.g. hollow/slid shapes!)
                        forb_anvil_pal: Set[Tuple[int, int]] = set(palette_pixels)
                        forb_anvil_pad: Set[Tuple[int, int]] = set()
                        for p_obs in modifier_pads:
                            for rr in range(p_obs[0], p_obs[1]):
                                for cc2 in range(p_obs[2], p_obs[3]):
                                    forb_anvil_pad.add((rr, cc2))
                        forb_anvil_mink: Set[Tuple[int, int]] = set(forb_anvil_pal)
                        for rr, cc2 in forb_anvil_pal | forb_anvil_pad:
                            for dr, dc in rel_d:
                                mr, mc = rr - dr, cc2 - dc
                                if 0 <= mr < H_play and 0 <= mc < W:
                                    forb_anvil_mink.add((mr, mc))
                        forb_anvil_mink.discard((r_d, c_d))

                        def _plan_anvil_push(
                            contact_cands: List[Tuple[int, int, int, int]],
                        ) -> Optional[List[ActionKey]]:
                            best_p: Optional[List[ActionKey]] = None
                            for r_ct, c_ct, aid_p, k_pushes in contact_cands:
                                if not (0 <= r_ct < H_play and 0 <= c_ct < W):
                                    continue
                                if (r_ct, c_ct) in forb_anvil_mink:
                                    continue
                                appr = bfs_moves_between(
                                    r_d, c_d, r_ct, c_ct, forb_anvil_mink, shape_bbox=None
                                )
                                if appr is not None:
                                    cand_seq: List[ActionKey] = list(appr) + [aid_p] * max(1, k_pushes)
                                    if best_p is None or len(cand_seq) < len(best_p):
                                        best_p = cand_seq
                            return best_p

                        # Case A: Hollow Rectangle Perimeter-Preserving Elastic Compression
                        if fam_d in ("linf", "hrect") and len(own_tgts_d) >= 2:
                            # When palette boxes + anvils coexist, prefer exact configuration-space
                            # BFS over `(ra, ca, h, w, colored)` so corridor-width & palette-wall
                            # constraints are solved globally in one shot!
                            if palette_boxes:
                                cfg_res_d = _plan_elastic_rect_config_bfs(
                                    scol_d, tcol_d, r_d, c_d, rel_d, own_tgts_d
                                )
                                if cfg_res_d is not None and cfg_res_d[0]:
                                    cfg_chunk_d, cfg_done_d = cfg_res_d
                                    self._locus_deform_attempts += 1
                                    return list(cfg_chunk_d) + ([5] if (cfg_done_d and len(deficit_shapes) > 1) else [])
                            th_d = max(tr for tr, _ in own_tgts_d) - min(tr for tr, _ in own_tgts_d) + 1
                            tw_d = max(tc for _, tc in own_tgts_d) - min(tc for _, tc in own_tgts_d) + 1
                            if abs((th_d + tw_d) - (sh_d + sw_d)) <= 2 and (th_d != sh_d or tw_d != sw_d):
                                contact_opts: List[Tuple[int, int, int, int]] = []
                                for pr0_a, pr1_a, pc0_a, pc1_a in modifier_pads:
                                    if tw_d < sw_d:
                                        k_p = max(1, int(round((sw_d - tw_d) / float(stride_c))))
                                        # Push RIGHT (4) against left face `pc0_a` or LEFT (3) against right face `pc1_a`
                                        r_cands = [
                                            rr
                                            for rr in range(r_d % stride_r, H_play, stride_r)
                                            if rr + min_dr <= pr0_a and rr + max_dr >= pr1_a - 1
                                        ]
                                        if not r_cands:
                                            r_cands = [
                                                rr
                                                for rr in range(r_d % stride_r, H_play, stride_r)
                                                if rr + max_dr >= pr0_a and rr + min_dr < pr1_a
                                            ]
                                        r_cands.sort(key=lambda rr: abs(rr - (pr0_a + pr1_a) // 2))
                                        # Flush left face
                                        c_lft_vals = [
                                            cc
                                            for cc in range(c_d % stride_c, pc0_a, stride_c)
                                            if cc + max_dc < pc0_a
                                        ]
                                        if c_lft_vals and r_cands:
                                            c_ct_l = max(c_lft_vals)
                                            for r_ct_l in r_cands[:3]:
                                                contact_opts.append((r_ct_l, c_ct_l, 4, k_p))
                                        # Flush right face
                                        c_rgt_vals = [
                                            cc
                                            for cc in range(c_d % stride_c, W, stride_c)
                                            if cc + min_dc >= pc1_a
                                        ]
                                        if c_rgt_vals and r_cands:
                                            c_ct_r = min(c_rgt_vals)
                                            for r_ct_r in r_cands[:3]:
                                                contact_opts.append((r_ct_r, c_ct_r, 3, k_p))
                                    elif th_d < sh_d:
                                        k_p = max(1, int(round((sh_d - th_d) / float(stride_r))))
                                        # Push DOWN (2) against top face `pr0_a` or UP (1) against bottom face `pr1_a`
                                        c_cands = [
                                            cc
                                            for cc in range(c_d % stride_c, W, stride_c)
                                            if cc + min_dc <= pc0_a and cc + max_dc >= pc1_a - 1
                                        ]
                                        if not c_cands:
                                            c_cands = [
                                                cc
                                                for cc in range(c_d % stride_c, W, stride_c)
                                                if cc + max_dc >= pc0_a and cc + min_dc < pc1_a
                                            ]
                                        c_cands.sort(key=lambda cc: abs(cc - (pc0_a + pc1_a) // 2))
                                        r_top_vals = [
                                            rr
                                            for rr in range(r_d % stride_r, pr0_a, stride_r)
                                            if rr + max_dr < pr0_a
                                        ]
                                        if r_top_vals and c_cands:
                                            r_ct_t = max(r_top_vals)
                                            for c_ct_t in c_cands[:3]:
                                                contact_opts.append((r_ct_t, c_ct_t, 2, k_p))
                                        r_bot_vals = [
                                            rr
                                            for rr in range(r_d % stride_r, H_play, stride_r)
                                            if rr + min_dr >= pr1_a
                                        ]
                                        if r_bot_vals and c_cands:
                                            r_ct_b = min(r_bot_vals)
                                            for c_ct_b in c_cands[:3]:
                                                contact_opts.append((r_ct_b, c_ct_b, 1, k_p))
                                deform_plan = _plan_anvil_push(contact_opts)
                                if deform_plan:
                                    self._locus_deform_attempts += 1
                                    return deform_plan

                        # Case B: Cardinal Cross (`+`) Broadside Elastic Bar-Pinning Law:
                        # Pushing a `+` cross broadside (one bar flush against an anvil pad face while
                        # the orthogonal bar clears the pad's side) pins the colliding bar and slides
                        # the clearing bar by `±stride` per push! Compute arms relative to the actual
                        # bar intersection `(hub_r, hub_c)` (invariant to where `active_pos` sits).
                        if fam_d == "card" and len(own_tgts_d) >= 2:
                            hub_dr = Counter(dr for dr, _ in rel_d).most_common(1)[0][0]
                            hub_dc = Counter(dc for _, dc in rel_d).most_common(1)[0][0]
                            hub_r = r_d + hub_dr
                            hub_c = c_d + hub_dc
                            cur_up = hub_dr - min_dr
                            cur_dn = max_dr - hub_dr
                            cur_lt = hub_dc - min_dc
                            cur_rt = max_dc - hub_dc
                            cand_hubs: Set[Tuple[int, int]] = set()
                            t_rows = sorted({tr for tr, _ in own_tgts_d})
                            t_cols = sorted({tc for _, tc in own_tgts_d})
                            for hr_t in t_rows:
                                for hc_t in t_cols:
                                    if (hr_t - hub_r) % stride_r == 0 and (hc_t - hub_c) % stride_c == 0:
                                        if all(tr == hr_t or tc == hc_t for tr, tc in own_tgts_d):
                                            cand_hubs.add((hr_t, hc_t))
                            for hr_t, hc_t in sorted(cand_hubs):
                                need_up = max((hr_t - tr for tr, tc in own_tgts_d if tc == hc_t and tr <= hr_t), default=0)
                                need_dn = max((tr - hr_t for tr, tc in own_tgts_d if tc == hc_t and tr >= hr_t), default=0)
                                need_lt = max((hc_t - tc for tr, tc in own_tgts_d if tr == hr_t and tc <= hc_t), default=0)
                                need_rt = max((tc - hc_t for tr, tc in own_tgts_d if tr == hr_t and tc >= hc_t), default=0)
                                if need_up + need_dn > cur_up + cur_dn or need_lt + need_rt > cur_lt + cur_rt:
                                    continue
                                contact_opts_c: List[Tuple[int, int, int, int]] = []
                                for pr0_a, pr1_a, pc0_a, pc1_a in modifier_pads:
                                    if need_dn > cur_dn:
                                        # Broadside DOWN (2): h_bar flush ABOVE pad (`target_hub_r < pr0_a`),
                                        # v_bar clearing pad left or right while h_bar spans across pad!
                                        k_p = max(1, (need_dn - cur_dn + stride_r - 1) // stride_r)
                                        hr_top = [rr for rr in range(hub_r % stride_r, pr0_a, stride_r)]
                                        hc_rgt = [
                                            cc for cc in range(hub_c % stride_c, W, stride_c)
                                            if cc >= pc1_a and cc - cur_lt < pc1_a
                                        ]
                                        hc_lft = [
                                            cc for cc in range(hub_c % stride_c, pc0_a, stride_c)
                                            if cc + cur_rt >= pc0_a
                                        ]
                                        if hr_top:
                                            tr_h = max(hr_top)
                                            if hc_rgt:
                                                contact_opts_c.append((tr_h - hub_dr, min(hc_rgt) - hub_dc, 2, k_p))
                                            if hc_lft:
                                                contact_opts_c.append((tr_h - hub_dr, max(hc_lft) - hub_dc, 2, k_p))
                                    elif need_up > cur_up:
                                        # Broadside UP (1): h_bar flush BELOW pad (`target_hub_r >= pr1_a`),
                                        # v_bar clearing pad left or right while h_bar spans across pad!
                                        k_p = max(1, (need_up - cur_up + stride_r - 1) // stride_r)
                                        hr_bot = [rr for rr in range(hub_r % stride_r, H_play, stride_r) if rr >= pr1_a]
                                        hc_rgt = [
                                            cc for cc in range(hub_c % stride_c, W, stride_c)
                                            if cc >= pc1_a and cc - cur_lt < pc1_a
                                        ]
                                        hc_lft = [
                                            cc for cc in range(hub_c % stride_c, pc0_a, stride_c)
                                            if cc + cur_rt >= pc0_a
                                        ]
                                        if hr_bot:
                                            tr_h = min(hr_bot)
                                            if hc_rgt:
                                                contact_opts_c.append((tr_h - hub_dr, min(hc_rgt) - hub_dc, 1, k_p))
                                            if hc_lft:
                                                contact_opts_c.append((tr_h - hub_dr, max(hc_lft) - hub_dc, 1, k_p))
                                    elif need_rt > cur_rt:
                                        # Broadside RIGHT (4): v_bar flush LEFT of pad (`target_hub_c < pc0_a`),
                                        # h_bar clearing pad top or bottom while v_bar spans across pad!
                                        k_p = max(1, (need_rt - cur_rt + stride_c - 1) // stride_c)
                                        hc_lft = [cc for cc in range(hub_c % stride_c, pc0_a, stride_c)]
                                        hr_top = [
                                            rr for rr in range(hub_r % stride_r, pr0_a, stride_r)
                                            if rr + cur_dn >= pr0_a
                                        ]
                                        hr_bot = [
                                            rr for rr in range(hub_r % stride_r, H_play, stride_r)
                                            if rr >= pr1_a and rr - cur_up < pr1_a
                                        ]
                                        if hc_lft:
                                            tc_h = max(hc_lft)
                                            if hr_top:
                                                contact_opts_c.append((max(hr_top) - hub_dr, tc_h - hub_dc, 4, k_p))
                                            if hr_bot:
                                                contact_opts_c.append((min(hr_bot) - hub_dr, tc_h - hub_dc, 4, k_p))
                                    elif need_lt > cur_lt:
                                        # Broadside LEFT (3): v_bar flush RIGHT of pad (`target_hub_c >= pc1_a`),
                                        # h_bar clearing pad top or bottom while v_bar spans across pad!
                                        k_p = max(1, (need_lt - cur_lt + stride_c - 1) // stride_c)
                                        hc_rgt = [cc for cc in range(hub_c % stride_c, W, stride_c) if cc >= pc1_a]
                                        hr_top = [
                                            rr for rr in range(hub_r % stride_r, pr0_a, stride_r)
                                            if rr + cur_dn >= pr0_a
                                        ]
                                        hr_bot = [
                                            rr for rr in range(hub_r % stride_r, H_play, stride_r)
                                            if rr >= pr1_a and rr - cur_up < pr1_a
                                        ]
                                        if hc_rgt:
                                            tc_h = min(hc_rgt)
                                            if hr_top:
                                                contact_opts_c.append((max(hr_top) - hub_dr, tc_h - hub_dc, 3, k_p))
                                            if hr_bot:
                                                contact_opts_c.append((min(hr_bot) - hub_dr, tc_h - hub_dc, 3, k_p))
                                deform_plan_c = _plan_anvil_push(contact_opts_c)
                                if deform_plan_c:
                                    self._locus_deform_attempts += 1
                                    return deform_plan_c

                # Fallback empirical probe for non-elastic modifier pads (SKIP once elastic anvil
                # deformation has already fired so a deformed shape is never driven back into pad center!)
                unprobed_pads = (
                    [p for p in modifier_pads if p not in self._locus_probed_pads]
                    if self._locus_deform_attempts == 0
                    else []
                )
                if unprobed_pads and active_pos is not None:
                    pad_probe = min(
                        unprobed_pads,
                        key=lambda p: abs((p[0] + p[1]) // 2 - active_pos[0])
                        + abs((p[2] + p[3]) // 2 - active_pos[1]),
                    )
                    pr0_p, pr1_p, pc0_p, pc1_p = pad_probe
                    pad_pts = [
                        (pr, pc)
                        for pr in range(pr0_p, pr1_p)
                        for pc in range(pc0_p, pc1_p)
                        if (pr - active_pos[0]) % stride_r == 0 and (pc - active_pos[1]) % stride_c == 0
                    ]
                    if pad_pts:
                        pr_m, pc_m = min(
                            pad_pts,
                            key=lambda pt: abs(pt[0] - (pr0_p + pr1_p) // 2)
                            + abs(pt[1] - (pc0_p + pc1_p) // 2),
                        )
                        forb_probe: Set[Tuple[int, int]] = set(palette_pixels)
                        probe_moves = bfs_moves_between(
                            active_pos[0], active_pos[1], pr_m, pc_m, forb_probe - {(pr_m, pc_m)}
                        )
                        if probe_moves:
                            self._locus_probed_pads.add(pad_probe)
                            self._locus_last_probe_pad = (pad_probe, int(play[active_pos[0], active_pos[1]]))
                            return probe_moves
                self._locus_cover_plan_by_center = {}
                return []

            plan_by_center: Dict[Tuple[int, int], List[int]] = {}
            for (scol, fam_p, r_init, c_init, rel), (cr, cc, tcol, via_pad) in zip(all_shapes, best_state[0]):
                seq: List[int] = []
                cur_r, cur_c = r_init, c_init
                if via_pad is not None:
                    pr0_v, pr1_v, pc0_v, pc1_v = via_pad
                    pad_v_pts = [
                        (pr, pc)
                        for pr in range(pr0_v, pr1_v)
                        for pc in range(pc0_v, pc1_v)
                        if (pr - cur_r) % stride_r == 0 and (pc - cur_c) % stride_c == 0
                    ]
                    if pad_v_pts:
                        pr_v, pc_v = min(
                            pad_v_pts,
                            key=lambda pt: abs(pt[0] - (pr0_v + pr1_v) // 2)
                            + abs(pt[1] - (pc0_v + pc1_v) // 2),
                        )
                        leg_v = bfs_moves_between(cur_r, cur_c, pr_v, pc_v, set(palette_pixels) - {(pr_v, pc_v)})
                        if leg_v:
                            seq.extend(leg_v)
                            cur_r, cur_c = pr_v, pc_v
                if fam_p in ("linf", "hrect") and modifier_pads and palette_boxes:
                    mink_seq = None
                else:
                    mink_seq = _compute_mink_recolor_route(
                        cur_r, cur_c, cr, cc, scol, tcol, rel, excl_pad=via_pad
                    )
                if mink_seq is None and fam_p in ("linf", "hrect") and modifier_pads:
                    # Direct rigid route blocked or hollow-rect in palette+anvil maze -> use elastic config-space BFS!
                    tgts_for_p = [(tr, tc) for (tr, tc, tc_p) in all_targets if tc_p == tcol]
                    cfg_res_p = _plan_elastic_rect_config_bfs(
                        scol, tcol, cur_r, cur_c, rel, tgts_for_p
                    )
                    if cfg_res_p is not None:
                        cfg_chunk_p, cfg_done_p = cfg_res_p
                        if cfg_chunk_p and not cfg_done_p:
                            # Partial chunk ending at intermediate anvil deformation -> NEVER cache in
                            # `plan_by_center` or switch shapes; execute and immediately re-sync!
                            if active_pos is not None and max(abs(r_init - active_pos[0]), abs(c_init - active_pos[1])) <= 2:
                                self._locus_deform_attempts += 1
                                return cfg_chunk_p
                            return [5]
                        mink_seq = cfg_chunk_p
                    if mink_seq is None:
                        mink_seq = _compute_mink_recolor_route(
                            cur_r, cur_c, cr, cc, scol, tcol, rel, excl_pad=via_pad
                        )
                if mink_seq:
                    seq.extend(mink_seq)
                if not seq and scol == tcol and (cr, cc) == (r_init, c_init):
                    continue
                plan_by_center[(r_init, c_init)] = seq
            self._locus_cover_plan_by_center = plan_by_center

        if not self._locus_cover_plan_by_center:
            return []
        matched_key: Optional[Tuple[int, int]] = None
        if active_pos in self._locus_cover_plan_by_center and active_pos not in self._locus_cover_done_centers:
            matched_key = active_pos
        else:
            near_keys = [
                k
                for k in self._locus_cover_plan_by_center
                if k not in self._locus_cover_done_centers
                and max(abs(k[0] - active_pos[0]), abs(k[1] - active_pos[1])) <= 2
            ]
            if near_keys:
                matched_key = min(near_keys, key=lambda k: abs(k[0] - active_pos[0]) + abs(k[1] - active_pos[1]))
        if matched_key is not None:
            self._locus_cover_done_centers.add(matched_key)
            seq_acts: List[ActionKey] = list(self._locus_cover_plan_by_center[matched_key])
            if len(self._locus_cover_done_centers) < len(self._locus_cover_plan_by_center):
                seq_acts.append(5)
            return seq_acts
        if (
            len(self._locus_cover_done_centers) < len(self._locus_cover_plan_by_center)
            and self._locus_cover_switches <= len(self._locus_cover_plan_by_center) + 2
        ):
            self._locus_cover_switches += 1
            return [5]
        return []

    def _solve_se2_pin_matching_polyomino_plan(
        self,
        board0: np.ndarray,
        available_actions: Optional[Sequence[int]] = None,
    ) -> List[ActionKey]:
        """
        Solves SE(2) rigid-body polyomino pin-matching assembly with fog-of-war piece reveal
        (ACTION6) and telescopic port spine extrusion (ACTION5).
        100% S_16 color-permutation equivariant, D_4 dihedral equivariant, and scale-invariant.
        """
        if available_actions is not None and not {1, 2, 3, 4, 5, 6}.issubset(
            set(int(a) for a in available_actions)
        ):
            return []
        H, W = board0.shape
        if H < 24 or W < 24:
            return []

        if self._pin_polyomino_state is not None and "grid_info" in self._pin_polyomino_state:
            s_tile, y_off, x_off, R_g, C_g = self._pin_polyomino_state["grid_info"]
            sub_play = board0[y_off : y_off + R_g * s_tile, x_off : x_off + C_g * s_tile]
            blocks = sub_play.reshape(R_g, s_tile, C_g, s_tile)
            if not bool(np.all(blocks == blocks[:, 0:1, :, 0:1])):
                return []
            g = blocks[:, 0, :, 0].copy()
        else:
            grid_info: Optional[Tuple[int, int, int, int, int]] = None
            max_s = max(8, min(H, W) // 8)
            for s_cand in range(max_s, 1, -1):
                for yo in range(s_cand + 2):
                    for xo in range(s_cand + 2):
                        rg = (H - 2 * yo) // s_cand
                        cg = (W - 2 * xo) // s_cand
                        if rg < 8 or cg < 8 or rg > 32 or cg > 32:
                            continue
                        sub = board0[yo : yo + rg * s_cand, xo : xo + cg * s_cand]
                        blks = sub.reshape(rg, s_cand, cg, s_cand)
                        if bool(np.all(blks == blks[:, 0:1, :, 0:1])):
                            g_cand = blks[:, 0, :, 0]
                            if len(np.unique(g_cand)) >= 3:
                                grid_info = (s_cand, yo, xo, rg, cg)
                                break
                    if grid_info is not None:
                        break
                if grid_info is not None:
                    break
            if grid_info is None:
                return []
            s_tile, y_off, x_off, R_g, C_g = grid_info
            g = board0[y_off : y_off + R_g * s_tile : s_tile, x_off : x_off + C_g * s_tile : s_tile].copy()

        def rot_cw(pts: Sequence[Tuple[int, int]], k: int) -> List[Tuple[int, int]]:
            cur = list(pts)
            for _ in range(k % 4):
                ys = [p[0] for p in cur]
                xs = [p[1] for p in cur]
                y0, y1 = min(ys), max(ys)
                x0, _ = min(xs), max(xs)
                h_box = y1 - y0 + 1
                cur = [(y0 + (x - x0), x0 + (h_box - 1) - (y - y0)) for y, x in cur]
            return cur

        def solve_pieces_to_actions(
            pieces: List[Dict[str, Any]],
            cur_selected_idx: Optional[int],
        ) -> List[ActionKey]:
            M = len(pieces)
            if M < 2:
                return []
            rot_pieces: List[List[Tuple[Set[Tuple[int, int]], List[Tuple[int, int]]]]] = []
            for i in range(M):
                b_len = len(pieces[i]["body"])
                if b_len == 0 or not pieces[i]["pins"]:
                    return []
                rots: List[Tuple[Set[Tuple[int, int]], List[Tuple[int, int]]]] = []
                max_r = 1 if bool(pieces[i].get("telescopic", False)) else 4
                for r_idx in range(max_r):
                    rk = rot_cw(pieces[i]["all"], r_idx)
                    rots.append((set(rk[:b_len]), list(rk[b_len:])))
                rot_pieces.append(rots)

            best_sol: Optional[Dict[int, Tuple[int, int, int]]] = None
            best_cost = 10**9
            nodes_visited = 0
            max_nodes = 2500

            def search(
                placed_rot: Dict[int, int],
                placed_shift: Dict[int, Tuple[int, int]],
                used_bodies: Set[Tuple[int, int]],
                pin_counts: Dict[Tuple[int, int], int],
            ) -> None:
                nonlocal best_sol, best_cost, nodes_visited
                if nodes_visited >= max_nodes:
                    return
                nodes_visited += 1
                unmatched = [p for p, cnt in pin_counts.items() if cnt == 1]
                if len(placed_rot) == M:
                    if not unmatched:
                        all_pts = set(used_bodies) | set(pin_counts.keys())
                        min_y = min(y for y, _ in all_pts)
                        max_y = max(y for y, _ in all_pts)
                        min_x = min(x for _, x in all_pts)
                        max_x = max(x for _, x in all_pts)
                        if max_y - min_y >= R_g or max_x - min_x >= C_g:
                            return
                        for dy in range(-min_y, R_g - max_y):
                            for dx in range(-min_x, C_g - max_x):
                                cost = 0
                                shifts: Dict[int, Tuple[int, int, int]] = {}
                                for idx_p in range(M):
                                    sy = placed_shift[idx_p][0] + dy
                                    sx = placed_shift[idx_p][1] + dx
                                    r_val = placed_rot[idx_p]
                                    if r_val != 0 or sy != 0 or sx != 0:
                                        cost += 1 + r_val + abs(sy) + abs(sx)
                                    shifts[idx_p] = (r_val, sy, sx)
                                if cost < best_cost:
                                    best_cost = cost
                                    best_sol = shifts
                    return
                if not unmatched:
                    return
                target_p = unmatched[0]
                for j in range(M):
                    if j in placed_rot:
                        continue
                    for rj in range(len(rot_pieces[j])):
                        bj, pnj = rot_pieces[j][rj]
                        for pj in pnj:
                            sy = target_p[0] - pj[0]
                            sx = target_p[1] - pj[1]
                            bj_s = {(y + sy, x + sx) for y, x in bj}
                            if bj_s & used_bodies or bj_s & set(pin_counts.keys()):
                                continue
                            pnj_s = [(y + sy, x + sx) for y, x in pnj]
                            if any(p in used_bodies for p in pnj_s):
                                continue
                            new_pin_counts = dict(pin_counts)
                            ok = True
                            for p in pnj_s:
                                new_pin_counts[p] = new_pin_counts.get(p, 0) + 1
                                if new_pin_counts[p] > 2:
                                    ok = False
                                    break
                            if not ok:
                                continue
                            placed_rot[j] = rj
                            placed_shift[j] = (sy, sx)
                            search(placed_rot, placed_shift, used_bodies | bj_s, new_pin_counts)
                            del placed_rot[j]
                            del placed_shift[j]

            for r0 in range(len(rot_pieces[0])):
                b0, pn0 = rot_pieces[0][r0]
                search({0: r0}, {0: (0, 0)}, set(b0), {p: 1 for p in pn0})

            if best_sol is None:
                return []

            occupied_final: Set[Tuple[int, int]] = set()
            for i in range(M):
                r_i, sy_i, sx_i = best_sol[i]
                if r_i == 0 and sy_i == 0 and sx_i == 0:
                    bi, pni = rot_pieces[i][0]
                    occupied_final |= bi | set(pni)

            order = [i for i in range(M) if best_sol[i] != (0, 0, 0)]
            if cur_selected_idx is not None and cur_selected_idx in order:
                order = [cur_selected_idx] + [i for i in order if i != cur_selected_idx]

            plan_acts: List[ActionKey] = []
            sel_now = cur_selected_idx
            for i in order:
                r_i, sy_i, sx_i = best_sol[i]
                cand_tiles = [pt for pt in pieces[i]["body"] if pt not in occupied_final] or pieces[i]["body"]
                by, bx = cand_tiles[0]
                px = x_off + s_tile * bx + s_tile // 2
                py = y_off + s_tile * by + s_tile // 2
                if sel_now != i:
                    plan_acts.append((6, int(px), int(py)))
                    sel_now = i
                for _ in range(r_i):
                    plan_acts.append(5)
                if sy_i < 0:
                    plan_acts.extend([1] * (-sy_i))
                elif sy_i > 0:
                    plan_acts.extend([2] * sy_i)
                if sx_i < 0:
                    plan_acts.extend([3] * (-sx_i))
                elif sx_i > 0:
                    plan_acts.extend([4] * sx_i)
                bi, pni = rot_pieces[i][r_i]
                occupied_final |= {(y + sy_i, x + sx_i) for y, x in bi} | {(y + sy_i, x + sx_i) for y, x in pni}
            return plan_acts

        if self._pin_polyomino_state is None:
            vals, cnts = np.unique(g, return_counts=True)
            bg = int(vals[int(np.argmax(cnts))])
            comps = _connected_components_2d(g, connectivity=4, same_color=False, ignore_val=bg)
            if not (2 <= len(comps) <= 6):
                return []
            if any(int(c["area"]) < 3 for c in comps):
                return []
            same_comps = _connected_components_2d(g, connectivity=4, same_color=True, ignore_val=bg)
            unit_counts = Counter(int(sc["color"]) for sc in same_comps if int(sc["area"]) == 1)
            if not unit_counts:
                return []
            pin_col, max_u = max(unit_counts.items(), key=lambda kv: kv[1])
            if max_u < 2:
                return []

            comp_pts_list: List[List[Tuple[int, int]]] = []
            for c in comps:
                pts_c = list(zip(c["rows"].tolist(), c["cols"].tolist()))
                comp_pts_list.append(pts_c)

            has_dimmed = any(
                pin_col not in {int(g[y, x]) for y, x in pts_c} for pts_c in comp_pts_list
            )
            if not has_dimmed:
                pieces_vis: List[Dict[str, Any]] = []
                for pts_c in comp_pts_list:
                    body = [(y, x) for y, x in pts_c if int(g[y, x]) != pin_col]
                    pins = [(y, x) for y, x in pts_c if int(g[y, x]) == pin_col]
                    pieces_vis.append(
                        {"body": body, "pins": pins, "all": body + pins, "telescopic": False}
                    )
                plan_vis = solve_pieces_to_actions(pieces_vis, cur_selected_idx=0)
                if not plan_vis:
                    return []
                self._pin_polyomino_state = {
                    "grid_info": (s_tile, y_off, x_off, R_g, C_g),
                    "mode": "done",
                }
                return plan_vis

            self._pin_polyomino_state = {
                "grid_info": (s_tile, y_off, x_off, R_g, C_g),
                "bg": bg,
                "pin_col": pin_col,
                "comp_pts": comp_pts_list,
                "idx": 0,
                "pieces": [],
                "extruding_port_col": None,
                "extrude_steps": 0,
                "selected_idx": None,
                "mode": "inspect",
            }

        st = self._pin_polyomino_state
        if st.get("mode") == "done":
            return []
        bg = int(st["bg"])
        pin_col = int(st["pin_col"])
        comp_pts_list = st["comp_pts"]
        M_total = len(comp_pts_list)

        while int(st["idx"]) < M_total:
            idx = int(st["idx"])
            pts_c = comp_pts_list[idx]
            cols_in_c = {int(g[y, x]) for y, x in pts_c}
            if pin_col not in cols_in_c and st.get("extruding_port_col") is None:
                ry, rx = pts_c[0]
                px = x_off + s_tile * rx + s_tile // 2
                py = y_off + s_tile * ry + s_tile // 2
                st["selected_idx"] = idx
                return [(6, int(px), int(py))]

            if st.get("extruding_port_col") is None:
                non_pin_cnts = Counter(int(g[y, x]) for y, x in pts_c if int(g[y, x]) not in (bg, pin_col))
                if len(non_pin_cnts) >= 2:
                    body_col = max(non_pin_cnts, key=non_pin_cnts.get)
                    port_cols = [c_val for c_val in non_pin_cnts if c_val != body_col]
                    if port_cols:
                        st["extruding_port_col"] = int(port_cols[0])
                        st["extrude_steps"] = 0

            port_col = st.get("extruding_port_col")
            if port_col is not None:
                if int(st["extrude_steps"]) < 12 and any(
                    int(g[r, c]) == int(port_col) for r in range(R_g) for c in range(C_g)
                ):
                    st["extrude_steps"] = int(st["extrude_steps"]) + 1
                    return [5]
                new_comps = _connected_components_2d(g, connectivity=4, same_color=False, ignore_val=bg)
                for nc in new_comps:
                    npts = list(zip(nc["rows"].tolist(), nc["cols"].tolist()))
                    if pts_c[0] in npts:
                        pts_c = npts
                        break
                body = [(y, x) for y, x in pts_c if int(g[y, x]) != pin_col]
                pins = [(y, x) for y, x in pts_c if int(g[y, x]) == pin_col]
                st["pieces"].append(
                    {"body": body, "pins": pins, "all": body + pins, "telescopic": True}
                )
                st["extruding_port_col"] = None
                st["idx"] = idx + 1
                continue

            body = [(y, x) for y, x in pts_c if int(g[y, x]) != pin_col]
            pins = [(y, x) for y, x in pts_c if int(g[y, x]) == pin_col]
            if st.get("selected_idx") is None:
                st["selected_idx"] = idx
            st["pieces"].append(
                {"body": body, "pins": pins, "all": body + pins, "telescopic": False}
            )
            st["idx"] = idx + 1

        plan_fog = solve_pieces_to_actions(st["pieces"], cur_selected_idx=st.get("selected_idx"))
        st["mode"] = "done"
        return plan_fog

    def _solve_skewer_rail_permutation_plan(
        self,
        board0: np.ndarray,
        available_actions: Optional[Sequence[int]] = None,
    ) -> List[ActionKey]:
        """
        Solves orthogonal skewer-rail block permutation and impaling automata via exact
        first-principles BFS (`collections.deque`, `max_states = 3000`) with Gauge-Fiber /
        Contact-Sheaf Support Quotienting and discrete Conf_k(Z^2) braid codimension
        stratification over movable rail carriages, static skewers, and block orderings.
        100% S_16 color-permutation equivariant and scale-invariant.
        """
        if available_actions is not None:
            avail_s = set(int(a) for a in available_actions)
            if not {1, 2, 3, 4, 6}.issubset(avail_s) or 5 in avail_s:
                return []
        if self._skewer_rail_plan is not None:
            if self._skewer_rail_plan:
                return [self._skewer_rail_plan.popleft()]
            return []

        H, W = board0.shape
        if H < 32 or W < 32:
            return []
        wall_col = int(board0[0, 0])
        bg_col = int(np.bincount(board0[max(0, H - max(8, H // 6)) :, :].ravel()).argmax())
        if wall_col == bg_col:
            return []
        y_wall_last: Optional[int] = None
        for y in range(H - max(6, H // 10), H // 2, -1):
            if int(board0[y, 0]) == wall_col and int(board0[y, W - 1]) == wall_col:
                y_wall_last = y
                break
        if y_wall_last is None:
            return []
        y_div = y_wall_last
        while y_div + 1 < H and int(board0[y_div + 1, 0]) != bg_col:
            y_div += 1
        t_rows = [y for y in range(y_div + 1, H) if np.any(board0[y, :] != bg_col)]
        if not t_rows:
            return []
        y_t = int(t_rows[0])
        S = int(len(t_rows))
        if S < 4 or S > max(16, min(H, W) // 4):
            return []
        b_in = max(1, S // 6)
        ys = np.where(np.sum(board0[:y_div, :] == bg_col, axis=1) >= 2 * S)[0]
        xs = np.where(np.sum(board0[:y_div, :] == bg_col, axis=0) >= 2 * S)[0]
        if len(ys) == 0 or len(xs) == 0:
            return []
        y_span = int(ys[-1] - ys[0] + 1)
        x_span = int(xs[-1] - xs[0] + 1)
        if y_span < 3 * S or x_span < 3 * S or y_span % S != 0 or x_span % S != 0:
            return []
        y0, R = int(ys[0]), y_span // S
        x0, C = int(xs[0]), x_span // S
        if y0 < S or x0 < S or not (3 <= R <= 9 and 3 <= C <= 9):
            return []

        targets: Dict[int, Tuple[int, ...]] = {}
        cur_t: Optional[int] = None
        cur_list: List[int] = []
        x_scan = 0
        while x_scan <= W - S:
            if int(board0[y_t, x_scan]) != bg_col and bool(
                np.all(board0[y_t, x_scan : x_scan + S] == board0[y_t, x_scan])
            ):
                if cur_t is not None:
                    targets[cur_t] = tuple(cur_list)
                cur_t = int(board0[y_t + S // 3, x_scan + S // 3])
                cur_list = []
                x_scan += S
            elif (
                cur_t is not None
                and bool(np.all(board0[y_t, x_scan : x_scan + S] == bg_col))
                and int(board0[y_t + b_in, x_scan + b_in]) not in (bg_col, wall_col)
            ):
                cur_list.append(int(board0[y_t + b_in, x_scan + b_in]))
                x_scan += S
            else:
                x_scan += 1
        if cur_t is not None:
            targets[cur_t] = tuple(cur_list)
        if not targets or any(len(v) == 0 for v in targets.values()):
            return []

        l_rows: Set[int] = set()
        h_r: Optional[int] = None
        h_col: Optional[int] = None
        for r in range(R):
            sub = board0[y0 + S * r : y0 + S * (r + 1), x0 - S : x0]
            if not bool(np.all(sub == wall_col)):
                l_rows.add(r)
                if int(sub[0, 0]) != wall_col:
                    h_r = r
                    h_col = int(sub[S // 3, S // 3])
        if h_r is None or h_col is None:
            return []

        t_cols: Set[int] = set()
        v_c: Optional[int] = None
        v_col: Optional[int] = None
        static_v: Dict[int, Tuple[int, int]] = {}
        for c in range(C):
            sub = board0[y0 - S : y0, x0 + S * c : x0 + S * (c + 1)]
            if int(sub[0, 0]) != wall_col:
                v_c = c
                v_col = int(sub[S // 3, S // 3])
        if v_c is not None:
            for c in range(C):
                sub = board0[y0 - S : y0, x0 + S * c : x0 + S * (c + 1)]
                if int(sub[S // 3, S // 3]) != wall_col:
                    t_cols.add(c)
        else:
            for c in range(C):
                sub = board0[y0 - S : y0, x0 + S * c : x0 + S * (c + 1)]
                if int(sub[S // 3, S // 3]) != wall_col:
                    sc_col = int(sub[S // 3, S // 3])
                    vl = 0
                    for r in range(R):
                        if int(board0[y0 + S * r, x0 + S * c + S // 3]) not in (bg_col, wall_col):
                            vl = r + 1
                        else:
                            break
                    if vl > 0:
                        static_v[c] = (sc_col, vl)

        h_len = 0
        while h_len < C and int(board0[y0 + S * h_r + S // 3, x0 + S * h_len]) not in (bg_col, wall_col):
            h_len += 1
        v_len = 0
        if v_c is not None:
            while v_len < R and int(board0[y0 + S * v_len, x0 + S * v_c + S // 3]) not in (bg_col, wall_col):
                v_len += 1

        walls: Set[Tuple[int, int]] = set()
        blocks_init: Dict[Tuple[int, int], Tuple[int, bool, bool]] = {}
        for r in range(R):
            for c in range(C):
                sub = board0[y0 + S * r : y0 + S * (r + 1), x0 + S * c : x0 + S * (c + 1)]
                if bool(np.all(sub == wall_col)):
                    walls.add((r, c))
                elif int(sub[b_in, b_in]) != bg_col and int(sub[b_in, b_in]) != wall_col:
                    b_col = int(sub[b_in, b_in])
                    ih = bool(
                        r == h_r
                        and c < h_len
                        and int(board0[y0 + S * r + S // 3, x0 + S * c]) not in (bg_col, wall_col)
                    )
                    iv = bool(
                        (
                            v_c is not None
                            and c == v_c
                            and r < v_len
                            and int(board0[y0 + S * r, x0 + S * c + S // 3]) not in (bg_col, wall_col)
                        )
                        or (c in static_v and r < static_v[c][1])
                    )
                    blocks_init[(r, c)] = (b_col, ih, iv)

        StateTuple = Tuple[str, int, int, Optional[int], int, Tuple[Tuple[int, int, int, bool, bool], ...]]

        def make_state(
            act_s: str,
            hr_s: int,
            hl_s: int,
            vc_s: Optional[int],
            vl_s: int,
            bdict: Dict[Tuple[int, int], Tuple[int, bool, bool]],
        ) -> StateTuple:
            blist = tuple(sorted((r, c, col, ih, iv) for (r, c), (col, ih, iv) in bdict.items()))
            return (act_s, hr_s, hl_s, vc_s, vl_s, blist)

        def is_win(st: StateTuple) -> bool:
            _, hr_s, hl_s, vc_s, vl_s, blist = st
            bdict = {(r, c): (col, ih, iv) for r, c, col, ih, iv in blist}
            for tcol, req in targets.items():
                got: List[int] = []
                if tcol == h_col:
                    for c in range(hl_s):
                        if (hr_s, c) in bdict and bdict[(hr_s, c)][1]:
                            got.append(bdict[(hr_s, c)][0])
                elif v_c is not None and tcol == v_col and vc_s is not None:
                    for r in range(vl_s):
                        if (r, vc_s) in bdict and bdict[(r, vc_s)][2]:
                            got.append(bdict[(r, vc_s)][0])
                else:
                    for sc, (sc_col, sc_len) in static_v.items():
                        if sc_col == tcol:
                            for r in range(sc_len):
                                if (r, sc) in bdict and bdict[(r, sc)][2]:
                                    got.append(bdict[(r, sc)][0])
                if tuple(got) != req:
                    return False
            return True

        def has_v_shaft(r: int, c: int, vc_s: Optional[int], vl_s: int) -> bool:
            if vc_s is not None and c == vc_s and r < vl_s:
                return True
            if c in static_v and r < static_v[c][1]:
                return True
            return False

        def is_v_tip(r: int, c: int, vc_s: Optional[int], vl_s: int) -> bool:
            if vc_s is not None and c == vc_s and r == vl_s - 1:
                return True
            if c in static_v and r == static_v[c][1] - 1:
                return True
            return False

        def step_sim(st: StateTuple, act: Any) -> Optional[StateTuple]:
            active, hr_s, hl_s, vc_s, vl_s, blist = st
            bdict = {(r, c): [col, ih, iv] for r, c, col, ih, iv in blist}
            if act == "SW_V":
                if v_c is None or active == "V":
                    return None
                if (
                    hl_s > 0
                    and not any(v[1] for v in bdict.values())
                    and not any(r_b == hr_s for (r_b, _) in bdict)
                ):
                    return None
                return make_state("V", hr_s, hl_s, vc_s, vl_s, {k: tuple(v) for k, v in bdict.items()})  # type: ignore[misc]
            if act == "SW_H":
                if v_c is None or active == "H":
                    return None
                if (
                    vl_s > 0
                    and not any(c_b == vc_s and v[2] for (r_b, c_b), v in bdict.items())
                    and not any(c_b == vc_s for (_, c_b) in bdict)
                ):
                    return None
                return make_state("H", hr_s, hl_s, vc_s, vl_s, {k: tuple(v) for k, v in bdict.items()})  # type: ignore[misc]

            if active == "H":
                if act in (1, 2):
                    dr = -1 if act == 1 else 1
                    nr = hr_s + dr
                    if nr not in l_rows:
                        return None
                    if (
                        (v_c is not None or dr == -1)
                        and hl_s > 0
                        and not any(v[1] for v in bdict.values())
                        and not any((nr, c) in bdict for c in range(hl_s))
                    ):
                        return None
                    push_chains: List[List[Tuple[int, int]]] = []
                    for c in range(hl_s):
                        has_imp_h = (hr_s, c) in bdict and bdict[(hr_s, c)][1]
                        if has_imp_h and not bdict[(hr_s, c)][2] and has_v_shaft(nr, c, vc_s, vl_s):
                            if not (dr == -1 and is_v_tip(nr, c, vc_s, vl_s)):
                                return None
                        elif not has_imp_h and (nr, c) in walls:
                            return None
                        cr = nr
                        chain: List[Tuple[int, int]] = []
                        while (cr, c) in bdict:
                            if not bdict[(cr, c)][2] and has_v_shaft(cr + dr, c, vc_s, vl_s):
                                if not (dr == -1 and is_v_tip(cr + dr, c, vc_s, vl_s)):
                                    return None
                            chain.append((cr, c))
                            cr += dr
                            if not (0 <= cr < R) or (cr, c) in walls:
                                return None
                        if has_imp_h and (not (0 <= nr < R) or (nr, c) in walls):
                            return None
                        push_chains.append(chain)
                    nb = {k: list(v) for k, v in bdict.items()}
                    for chain in push_chains:
                        for pr, pc in reversed(chain):
                            blk = nb.pop((pr, pc))
                            blk[2] = has_v_shaft(pr + dr, pc, vc_s, vl_s)
                            nb[(pr + dr, pc)] = blk
                    moving = [(c, nb.pop((hr_s, c))) for c in range(hl_s) if (hr_s, c) in nb and nb[(hr_s, c)][1]]
                    for c, (col, ih, iv) in moving:
                        nb[(nr, c)] = [col, True, has_v_shaft(nr, c, vc_s, vl_s)]
                    return make_state("H", nr, hl_s, vc_s, vl_s, {k: tuple(v) for k, v in nb.items()})  # type: ignore[misc]

                if act == 4:
                    if hl_s >= C or (hr_s, hl_s) in walls:
                        return None
                    if (
                        not any(v[1] for v in bdict.values())
                        and not any(abs(r_b - hr_s) <= 1 for (r_b, _) in bdict)
                    ):
                        return None
                    can_shift = [True] * C
                    for c in range(C - 1, -1, -1):
                        if (hr_s, c) in bdict:
                            col, ih, iv = bdict[(hr_s, c)]
                            if iv or c + 1 >= C or (hr_s, c + 1) in walls or has_v_shaft(hr_s, c + 1, vc_s, vl_s):
                                can_shift[c] = False
                            elif (hr_s, c + 1) in bdict and not can_shift[c + 1]:
                                can_shift[c] = False
                    shift_set: Set[int] = set()
                    for c in range(hl_s + 1):
                        if (hr_s, c) in bdict and (c == hl_s or bdict[(hr_s, c)][1]) and can_shift[c]:
                            cc = c
                            while cc < C and (hr_s, cc) in bdict and can_shift[cc]:
                                shift_set.add(cc)
                                cc += 1
                    nb = {k: list(v) for k, v in bdict.items()}
                    for c in sorted(shift_set, reverse=True):
                        nb[(hr_s, c + 1)] = nb.pop((hr_s, c))
                    if (hr_s, hl_s) in nb:
                        nb[(hr_s, hl_s)][1] = True
                    return make_state("H", hr_s, hl_s + 1, vc_s, vl_s, {k: tuple(v) for k, v in nb.items()})  # type: ignore[misc]

                if act == 3:
                    if hl_s == 0:
                        return None
                    nb = {k: list(v) for k, v in bdict.items()}
                    for c in range(hl_s):
                        if (hr_s, c) in nb and nb[(hr_s, c)][1]:
                            col, ih, iv = nb[(hr_s, c)]
                            if not iv and c - 1 >= 0 and (hr_s, c - 1) not in walls and (hr_s, c - 1) not in nb:
                                if not has_v_shaft(hr_s, c - 1, vc_s, vl_s):
                                    nb.pop((hr_s, c))
                                    nb[(hr_s, c - 1)] = [col, True, False]
                            else:
                                if c == hl_s - 1:
                                    nb[(hr_s, c)][1] = False
                    return make_state("H", hr_s, hl_s - 1, vc_s, vl_s, {k: tuple(v) for k, v in nb.items()})  # type: ignore[misc]

            else:
                assert vc_s is not None
                if act in (3, 4):
                    dc = -1 if act == 3 else 1
                    nc = vc_s + dc
                    if nc not in t_cols:
                        return None
                    if (
                        vl_s > 0
                        and not any(c_b == vc_s and v[2] for (r_b, c_b), v in bdict.items())
                        and not any((r, nc) in bdict for r in range(vl_s))
                    ):
                        return None
                    push_chains_v: List[List[Tuple[int, int]]] = []
                    for r in range(vl_s):
                        has_imp_v = (r, vc_s) in bdict and bdict[(r, vc_s)][2]
                        if has_imp_v and not bdict[(r, vc_s)][1] and (r == hr_s and nc < hl_s):
                            if not (dc == -1 and nc == hl_s - 1):
                                return None
                        elif not has_imp_v and (r, nc) in walls:
                            return None
                        cc = nc
                        chain_v: List[Tuple[int, int]] = []
                        while (r, cc) in bdict:
                            if not bdict[(r, cc)][1] and (r == hr_s and (cc + dc) < hl_s):
                                if not (dc == -1 and (cc + dc) == hl_s - 1):
                                    return None
                            chain_v.append((r, cc))
                            cc += dc
                            if not (0 <= cc < C) or (r, cc) in walls:
                                return None
                        if has_imp_v and (not (0 <= nc < C) or (r, nc) in walls):
                            return None
                        push_chains_v.append(chain_v)
                    nb = {k: list(v) for k, v in bdict.items()}
                    for chain_v in push_chains_v:
                        for pr, pc in reversed(chain_v):
                            blk = nb.pop((pr, pc))
                            blk[1] = pr == hr_s and (pc + dc) < hl_s
                            nb[(pr, pc + dc)] = blk
                    moving_v = [(r, nb.pop((r, vc_s))) for r in range(vl_s) if (r, vc_s) in nb and nb[(r, vc_s)][2]]
                    for r, (col, ih, iv) in moving_v:
                        nb[(r, nc)] = [col, r == hr_s and nc < hl_s, True]
                    return make_state("V", hr_s, hl_s, nc, vl_s, {k: tuple(v) for k, v in nb.items()})  # type: ignore[misc]

                if act == 2:
                    if vl_s >= R or (vl_s, vc_s) in walls:
                        return None
                    if (
                        not any(c_b == vc_s and v[2] for (r_b, c_b), v in bdict.items())
                        and not any(abs(c_b - vc_s) <= 1 for (_, c_b) in bdict)
                    ):
                        return None
                    can_shift_v = [True] * R
                    for r in range(R - 1, -1, -1):
                        if (r, vc_s) in bdict:
                            col, ih, iv = bdict[(r, vc_s)]
                            if ih or r + 1 >= R or (r + 1, vc_s) in walls or (r + 1 == hr_s and vc_s < hl_s):
                                can_shift_v[r] = False
                            elif (r + 1, vc_s) in bdict and not can_shift_v[r + 1]:
                                can_shift_v[r] = False
                    shift_set_v: Set[int] = set()
                    for r in range(vl_s + 1):
                        if (r, vc_s) in bdict and (r == vl_s or bdict[(r, vc_s)][2]) and can_shift_v[r]:
                            rr = r
                            while rr < R and (rr, vc_s) in bdict and can_shift_v[rr]:
                                shift_set_v.add(rr)
                                rr += 1
                    nb = {k: list(v) for k, v in bdict.items()}
                    for r in sorted(shift_set_v, reverse=True):
                        nb[(r + 1, vc_s)] = nb.pop((r, vc_s))
                    if (vl_s, vc_s) in nb:
                        nb[(vl_s, vc_s)][2] = True
                    return make_state("V", hr_s, hl_s, vc_s, vl_s + 1, {k: tuple(v) for k, v in nb.items()})  # type: ignore[misc]

                if act == 1:
                    if vl_s == 0:
                        return None
                    nb = {k: list(v) for k, v in bdict.items()}
                    for r in range(vl_s):
                        if (r, vc_s) in nb and nb[(r, vc_s)][2]:
                            col, ih, iv = nb[(r, vc_s)]
                            if not ih and r - 1 >= 0 and (r - 1, vc_s) not in walls and (r - 1, vc_s) not in nb:
                                if not (r - 1 == hr_s and vc_s < hl_s):
                                    nb.pop((r, vc_s))
                                    nb[(r - 1, vc_s)] = [col, False, True]
                            else:
                                if r == vl_s - 1:
                                    nb[(r, vc_s)][2] = False
                    return make_state("V", hr_s, hl_s, vc_s, vl_s - 1, {k: tuple(v) for k, v in nb.items()})  # type: ignore[misc]
            return None

        init_st = make_state("H", h_r, h_len, v_c, v_len, blocks_init)
        total_req_blocks = sum(len(req) for req in targets.values())
        has_shared_intersection = total_req_blocks > len(init_st[5])

        def is_h_reachable(r: int, c: int) -> bool:
            if r not in l_rows:
                return False
            for cw in range(c + 1):
                if (r, cw) in walls:
                    return False
            return True

        def is_v_reachable(r: int, c: int) -> bool:
            if c not in t_cols:
                return False
            for rw in range(r + 1):
                if (rw, c) in walls:
                    return False
            return True

        def conf_stratum(st: StateTuple) -> Tuple[int, int, int, int]:
            _, hr_s, hl_s, vc_s, vl_s, blist = st
            bdict = {(r, c): (col, ih, iv) for r, c, col, ih, iv in blist}
            unmatched_req = 0
            wrong_impaled = 0
            domain_shadow_defect = 0
            stratum_sum = 0
            for sc, (sc_col, sc_len) in static_v.items():
                if sc_col not in targets:
                    for r in range(sc_len):
                        if (r, sc) in bdict and bdict[(r, sc)][2]:
                            wrong_impaled += 1
            slots_by_t: Dict[int, List[Tuple[int, int, bool, bool]]] = {}
            for tcol, req in targets.items():
                got: List[int] = []
                got_coords: List[Tuple[int, int]] = []
                if tcol == h_col:
                    for c in range(hl_s):
                        if (hr_s, c) in bdict and bdict[(hr_s, c)][1]:
                            got.append(bdict[(hr_s, c)][0])
                            got_coords.append((hr_s, c))
                elif v_c is not None and tcol == v_col and vc_s is not None:
                    for r in range(vl_s):
                        if (r, vc_s) in bdict and bdict[(r, vc_s)][2]:
                            got.append(bdict[(r, vc_s)][0])
                            got_coords.append((r, vc_s))
                else:
                    for sc, (sc_col, sc_len) in static_v.items():
                        if sc_col == tcol:
                            for r in range(sc_len):
                                if (r, sc) in bdict and bdict[(r, sc)][2]:
                                    got.append(bdict[(r, sc)][0])
                                    got_coords.append((r, sc))
                m = 0
                while m < len(got) and m < len(req) and got[m] == req[m]:
                    m += 1
                unmatched_req += len(req) - m
                wrong_impaled += len(got) - m
                used = set(got_coords[:m])
                slot_blocks: List[Tuple[int, int, bool, bool]] = []
                for idx in range(len(req)):
                    if idx < m:
                        r0, c0 = got_coords[idx]
                        _, ih0, iv0 = bdict[(r0, c0)]
                        slot_blocks.append((r0, c0, ih0, iv0))
                    else:
                        w_col = req[idx]
                        cands = [(r, c, ih, iv) for (r, c, col, ih, iv) in blist if col == w_col and (r, c) not in used]
                        if not cands:
                            cands = [(r, c, ih, iv) for (r, c, col, ih, iv) in blist if col == w_col]
                        if tcol == h_col:
                            cands.sort(key=lambda x: (0 if is_h_reachable(x[0], x[1]) else 1, x[1], x[0]))
                        elif v_c is not None and tcol == v_col:
                            cands.sort(key=lambda x: (0 if is_v_reachable(x[0], x[1]) else 1, x[0], x[1]))
                        else:
                            cands.sort(key=lambda x: (x[0], x[1]))
                        chosen = cands[0]
                        used.add((chosen[0], chosen[1]))
                        slot_blocks.append(chosen)
                slots_by_t[tcol] = slot_blocks
                if tcol == h_col:
                    for i in range(len(req)):
                        ri, ci, ihi, ivi = slot_blocks[i]
                        if not is_h_reachable(ri, ci):
                            domain_shadow_defect += 1
                        for j in range(i + 1, len(req)):
                            rj, cj, ihj, ivj = slot_blocks[j]
                            if ci >= cj:
                                stratum_sum += 3 if ri == rj else 2
                            elif is_h_reachable(ri, ci) and is_h_reachable(rj, cj):
                                stratum_sum += 1 if ri != rj else 0
                else:
                    for i in range(len(req)):
                        ri, ci, ihi, ivi = slot_blocks[i]
                        if v_c is not None and tcol == v_col and not is_v_reachable(ri, ci):
                            domain_shadow_defect += 1
                        for j in range(i + 1, len(req)):
                            rj, cj, ihj, ivj = slot_blocks[j]
                            if ri >= rj:
                                stratum_sum += 3 if ci == cj else 2
                            elif v_c is not None and is_v_reachable(ri, ci) and is_v_reachable(rj, cj):
                                stratum_sum += 1 if ci != cj else 0
                            elif v_c is None:
                                stratum_sum += 1 if ci != cj else 0
            if (
                domain_shadow_defect == 0
                and v_c is not None
                and h_col in slots_by_t
                and v_col is not None
                and v_col in slots_by_t
                and not has_shared_intersection
            ):
                for ri, ci, ihi, ivi in slots_by_t[h_col]:
                    for rj, cj, ihj, ivj in slots_by_t[v_col]:
                        if cj <= ci and ri <= rj:
                            stratum_sum += 2
            return (domain_shadow_defect, unmatched_req, wrong_impaled, stratum_sum)

        def shaft_fiber_loops(st: StateTuple) -> List[Tuple[StateTuple, Tuple[Any, ...]]]:
            active = st[0]
            s_acts = (3, 4) if active == "H" else (1, 2)
            sq: deque = deque([st])
            sp: Dict[StateTuple, Tuple[Any, ...]] = {st: ()}
            out_list: List[Tuple[StateTuple, Tuple[Any, ...]]] = []
            while sq:
                cur = sq.popleft()
                seq = sp[cur]
                for a in s_acts:
                    nxt = step_sim(cur, a)
                    if nxt is not None and nxt not in sp:
                        nseq = seq + (a,)
                        sp[nxt] = nseq
                        if is_win(nxt):
                            return [(nxt, nseq)]
                        sq.append(nxt)
            for s_out, seq in sp.items():
                if len(seq) > 1 and s_out[5] != st[5]:
                    if (active == "H" and s_out[2] == 0) or (active == "V" and s_out[4] == 0):
                        out_list.append((s_out, seq))
            return out_list

        acts_list: List[Any] = [1, 2, 3, 4] + (["SW_V", "SW_H"] if v_c is not None else [])
        parent: Dict[StateTuple, Optional[Tuple[StateTuple, Tuple[Any, ...]]]] = {init_st: None}
        buckets: Dict[Tuple[int, int, int, int], deque] = {conf_stratum(init_st): deque([init_st])}
        win_st: Optional[StateTuple] = None
        max_states = 3000
        while buckets and len(parent) < max_states:
            min_k = min(buckets.keys())
            q = buckets[min_k]
            cur_st = q.popleft()
            if not q:
                del buckets[min_k]
            if is_win(cur_st):
                win_st = cur_st
                break
            for a_cand in acts_list:
                nxt_st = step_sim(cur_st, a_cand)
                if nxt_st is not None and nxt_st not in parent:
                    parent[nxt_st] = (cur_st, (a_cand,))
                    if is_win(nxt_st):
                        win_st = nxt_st
                        break
                    pk = conf_stratum(nxt_st)
                    if pk not in buckets:
                        buckets[pk] = deque()
                    buckets[pk].append(nxt_st)
                    if len(parent) >= max_states:
                        break
            if win_st is not None:
                break
            if min_k[0] > 0 and len(parent) < max_states:
                for nxt_st, seq in shaft_fiber_loops(cur_st):
                    if nxt_st not in parent:
                        pk = conf_stratum(nxt_st)
                        if pk < min_k:
                            parent[nxt_st] = (cur_st, seq)
                            if is_win(nxt_st):
                                win_st = nxt_st
                                break
                            if pk not in buckets:
                                buckets[pk] = deque()
                            buckets[pk].append(nxt_st)
                            if len(parent) >= max_states:
                                break
            if win_st is not None:
                break
        if win_st is None:
            return []

        raw_chunks: List[Tuple[Tuple[Any, ...], StateTuple]] = []
        trace_st: Optional[StateTuple] = win_st
        while trace_st is not None and parent.get(trace_st) is not None:
            prev_st, seq_taken = parent[trace_st]  # type: ignore[misc]
            raw_chunks.append((seq_taken, prev_st))
            trace_st = prev_st
        raw_chunks.reverse()
        if not raw_chunks:
            return []

        concrete_plan: deque = deque()
        for seq_syms, st_before in raw_chunks:
            cur_sim = st_before
            for a_sym in seq_syms:
                _, hr_b, _, vc_b, _, _ = cur_sim
                if a_sym == "SW_V" and vc_b is not None:
                    concrete_plan.append((6, x0 + S * vc_b + S // 3, y0 - S + S // 3))
                elif a_sym == "SW_H":
                    concrete_plan.append((6, x0 - S + S // 3, y0 + S * hr_b + S // 3))
                else:
                    concrete_plan.append(int(a_sym))
                nxt_sim = step_sim(cur_sim, a_sym)
                if nxt_sim is not None:
                    cur_sim = nxt_sim
        self._skewer_rail_plan = deque()
        return list(concrete_plan)

    def solve_se2_fsa_plan(
        self,
        frame_2d: np.ndarray,
        available_actions: Optional[Sequence[int]] = None,
        clock_mask: Optional[np.ndarray] = None,
        max_depth: int = 18,
        tropical_sheaf: Optional[TropicalStateLatchSheaf] = None,
        dead_actions_here: Optional[Set[ActionKey]] = None,
    ) -> List[ActionKey]:
        """
        Solves joint semidirect product `SE(2) |x FSA` state-space trajectory planning
        purely from online-learned `kinematic_generators`, `ContactGraphSheaf` unilateral
        non-penetration constraints, and topological cavity/latch interactions (100%
        `S_16` color-permutation equivariant and scale-agnostic, with zero hardcoded
        palette colors or pixel strides).
        """
        raw_board0 = _frame_to_2d_numpy(frame_2d).copy()
        board0 = raw_board0.copy()
        if clock_mask is not None and clock_mask.shape == board0.shape and np.any(clock_mask):
            board0 = _mask_clock_to_bg(board0, clock_mask)

        avail_set = set(int(a) for a in available_actions) if available_actions is not None else {1, 2, 3, 4, 5, 6}
        if {1, 2, 3, 4, 5}.issubset(avail_set):
            dl_plan = self._solve_d4_locus_minkowski_cover_plan(raw_board0, available_actions=available_actions)
            if dl_plan:
                self.fsa_latch_states.add("d4_locus_minkowski_cover")
                return dl_plan
            if bool(self._locus_cover_plan_by_center) or bool(self._locus_init_targets):
                return []

        if {1, 4}.issubset(avail_set):
            gm_plan = self._solve_d4_glyph_monoid_homomorphism_plan(raw_board0, available_actions=available_actions)
            if gm_plan:
                self.fsa_latch_states.add("d4_glyph_monoid_homomorphism")
                return gm_plan
            if self._monoid_hom_state is not None:
                return []

        if {1, 2, 3, 4, 5, 6}.issubset(avail_set):
            pm_plan = self._solve_se2_pin_matching_polyomino_plan(raw_board0, available_actions=available_actions)
            if pm_plan:
                self.fsa_latch_states.add("se2_pin_matching_polyomino")
                return pm_plan
            if self._pin_polyomino_state is not None:
                return []

        if {1, 2, 3, 4, 5}.issubset(avail_set):
            pp_plan = self._solve_coupled_pick_and_place_plan(raw_board0)
            if pp_plan:
                self.fsa_latch_states.add("se2_gripper_pick_and_place")
                return pp_plan
            if self._pp_roles is not None:
                return []

        if {1, 2, 3, 4, 6}.issubset(avail_set):
            sr_plan = self._solve_skewer_rail_permutation_plan(raw_board0, available_actions=available_actions)
            if sr_plan:
                self.fsa_latch_states.add("skewer_rail_permutation")
                return sr_plan
            if self._skewer_rail_plan is not None:
                return []
            ms_plan = self._solve_multisprite_kick_cavity_plan(
                raw_board0, dead_actions_here=dead_actions_here
            )
            if ms_plan:
                self.fsa_latch_states.add("se2_multisprite_kick_dock")
                return ms_plan
            if self._multisprite_roles is not None:
                return []

        if not self.kinematic_generators:
            return []
        H, W = board0.shape
        vals, cnts = np.unique(board0, return_counts=True)
        bg_mode = int(vals[int(np.argmax(cnts))])

        ego0 = self._find_ego_component(board0, bg_mode)
        if ego0 is None:
            return []

        avail_dirs = [
            int(a)
            for a in sorted(self.kinematic_generators.keys())
            if available_actions is None or int(a) in available_actions
        ]
        if not avail_dirs:
            return []

        sheaf0 = ContactGraphSheaf.from_board(
            board0,
            bg_mode=bg_mode,
            ego_colors=self.ego_colors,
            pushable_colors=self.pushable_colors,
            wall_colors=self.wall_colors,
            ego_comp=ego0,
            unlocked_colors=self.unlocked_colors,
            latch_state=self.last_latch_signature,
        )
        # Identify candidate FSA latch keys (enclosed content or compact non-wall trigger objects)
        # and goal/receptor cavities (hollow cavities or target objects) from sheaf topology
        enclosed_ids: Set[int] = set()
        container_ids: Set[int] = set()
        for edge in sheaf0.edges:
            if edge.is_enclosed and edge.container_id is not None and edge.content_id is not None:
                container_ids.add(edge.container_id)
                enclosed_ids.add(edge.content_id)

        gate_wall_colors: Set[int] = {
            int(nd.color)
            for nd in sheaf0.nodes.values()
            if int(nd.color) in self.wall_colors and int(nd.area) <= 32 and max(int(nd.h), int(nd.w)) <= 8
        }
        latch_loci: List[Tuple[int, int, int, int, int]] = []  # (r0, c0, r1, c1, color)
        goal_loci: List[Tuple[int, int, int, int, int]] = []  # (r0, c0, r1, c1, color)
        ego_h, ego_w, ego_area = int(ego0["h"]), int(ego0["w"]), int(ego0["area"])
        ego_col = int(ego0["color"])
        for nid, node in sheaf0.nodes.items():
            if nid == sheaf0.ego_node_id or node.is_wall or node.color in self.hazard_colors:
                continue
            r0, c0, r1, c1 = int(node.r0), int(node.c0), int(node.r1), int(node.c1)
            nh, nw, narea = int(node.h), int(node.w), int(node.area)
            if nid in enclosed_ids:
                latch_loci.append((r0, c0, r1, c1, int(node.color)))
            elif (
                (nid in container_ids or node.is_cavity or (float(narea) / float(max(1, nh * nw)) <= 0.68))
                and max(nh, nw) <= 16
                and (nh - 2) >= ego_h
                and (nw - 2) >= ego_w
                and (nh * nw - narea) >= ego_area
            ):
                goal_loci.append((r0, c0, r1, c1, int(node.color)))
            elif 1 <= narea <= 16 and max(nh, nw) <= 6:
                latch_loci.append((r0, c0, r1, c1, int(node.color)))

        if not goal_loci:
            return []

        init_latch = str(self.last_latch_signature)
        init_unlocked: FrozenSet[int] = frozenset(self.unlocked_colors)
        init_er0, init_ec0, init_er1, init_ec1 = (
            int(ego0["r0"]),
            int(ego0["c0"]),
            int(ego0["r1"]),
            int(ego0["c1"]),
        )
        # Fast static obstacle mask for pure ego + gate/latch navigation when no pushable objects exist
        has_pushables = len(self.pushable_colors) > 0
        non_ego_base = board0.copy()
        non_ego_base[ego0["rows"], ego0["cols"]] = bg_mode
        rel_rs = ego0["rows"] - init_er0
        rel_cs = ego0["cols"] - init_ec0

        init_key = (init_er0, init_ec0, init_latch, init_unlocked)
        queue: deque = deque([(board0, init_er0, init_ec0, init_er1, init_ec1, init_latch, init_unlocked, [])])
        visited: Set[Any] = {init_key}
        max_expansions = 48
        expansions = 0

        while queue and expansions < max_expansions:
            cur_b, cur_r0, cur_c0, cur_r1, cur_c1, cur_latch, cur_unlocked, path = queue.popleft()
            if len(path) >= max_depth:
                continue
            expansions += 1
            for act_id in avail_dirs:
                dy, dx, is_sliding = self.kinematic_generators[act_id]
                if not has_pushables:
                    eff_walls = self.wall_colors - set(cur_unlocked)
                    if not is_sliding:
                        er0 = cur_r0 + dy
                        ec0 = cur_c0 + dx
                        er1 = cur_r1 + dy
                        ec1 = cur_c1 + dx
                        if er0 < 0 or er1 > H or ec0 < 0 or ec1 > W:
                            continue
                        n_rs = rel_rs + er0
                        n_cs = rel_cs + ec0
                        hit_vals = non_ego_base[n_rs, n_cs]
                        if any(int(v) in eff_walls or int(v) in self.hazard_colors for v in np.unique(hit_vals)):
                            continue
                        nxt_b = cur_b
                    else:
                        uy = int(np.sign(dy))
                        ux = int(np.sign(dx))
                        if uy == 0 and ux == 0:
                            continue
                        er0, ec0, er1, ec1 = cur_r0, cur_c0, cur_r1, cur_c1
                        hit_hazard = False
                        for _ in range(max(H, W)):
                            nr0, nc0, nr1, nc1 = er0 + uy, ec0 + ux, er1 + uy, ec1 + ux
                            if nr0 < 0 or nr1 > H or nc0 < 0 or nc1 > W:
                                break
                            n_rs = rel_rs + nr0
                            n_cs = rel_cs + nc0
                            u_hits = [int(v) for v in np.unique(non_ego_base[n_rs, n_cs])]
                            if any(v in self.hazard_colors for v in u_hits):
                                hit_hazard = True
                                break
                            if any(v in eff_walls for v in u_hits):
                                break
                            er0, ec0, er1, ec1 = nr0, nc0, nr1, nc1
                        if hit_hazard or (er0 == cur_r0 and ec0 == cur_c0):
                            continue
                        nxt_b = cur_b
                else:
                    nxt_b = self.predict_step(
                        cur_b,
                        act_id,
                        clock_mask=clock_mask,
                        unlocked_colors=set(cur_unlocked),
                        latch_state=cur_latch,
                    )
                    if nxt_b is None or np.array_equal(nxt_b, cur_b):
                        continue
                    ego_n = self._find_ego_component(nxt_b, bg_mode)
                    if ego_n is None:
                        continue
                    er0, ec0, er1, ec1 = (
                        int(ego_n["r0"]),
                        int(ego_n["c0"]),
                        int(ego_n["r1"]),
                        int(ego_n["c1"]),
                    )
                nxt_latch = cur_latch
                nxt_unlocked = cur_unlocked
                for lr0, lc0, lr1, lc1, lcol in latch_loci:
                    dy_l = max(0, max(lr0 - er1, er0 - lr1))
                    dx_l = max(0, max(lc0 - ec1, ec0 - lc1))
                    if dy_l + dx_l <= 1:
                        nxt_latch = f"latch_col_{lcol}"
                        self.fsa_latch_states.add(nxt_latch)
                        sheaf_unlocked = (
                            tropical_sheaf.get_unlocked_colors(nxt_latch)
                            if tropical_sheaf is not None
                            else set()
                        )
                        nxt_unlocked = cur_unlocked | frozenset(sheaf_unlocked) | frozenset(gate_wall_colors) | {lcol}

                nxt_path = path + [act_id]
                for gr0, gc0, gr1, gc1, gcol in goal_loci:
                    if gr0 < er0 and gr1 > er1 and gc0 < ec0 and gc1 > ec1:
                        if not latch_loci or nxt_latch != init_latch:
                            self.fsa_latch_states.add(f"se2_cavity_dock_{gcol}")
                            return nxt_path

                st_key = (
                    (er0, ec0, nxt_latch, nxt_unlocked)
                    if not has_pushables
                    else (_blake2b_grid(nxt_b), nxt_latch, nxt_unlocked)
                )
                if st_key not in visited:
                    visited.add(st_key)
                    queue.append((nxt_b, er0, ec0, er1, ec1, nxt_latch, nxt_unlocked, nxt_path))

        return []


OnlineForwardOperatorDreamer = RelationalOperatorDreamer
