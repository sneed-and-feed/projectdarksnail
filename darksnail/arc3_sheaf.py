"""
darksnail.arc3_sheaf: Contact-Graph Sheaf, FSA Hopcroft Minimization, and Tropical State-Latch Sheaf.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
import math
from typing import Any, Dict, List, Mapping, Optional, Sequence, Set, Tuple

import numpy as np

from .arc3_primitives import (
    ActionKey,
    _blake2b_grid,
    _connected_components_2d,
    _frame_to_2d_numpy,
    _mask_clock_to_bg,
    compile_chrobak_normal_form,
    compute_incremental_h1_obstruction,
    compute_petri_net_incidence_invariants,
    tropical_kleene_closure,
)


@dataclass
class ContactNode:
    node_id: int
    color: int
    rows: np.ndarray
    cols: np.ndarray
    area: int
    h: int
    w: int
    r0: int
    r1: int
    c0: int
    c1: int
    centroid_y: float
    centroid_x: float
    is_ego: bool = False
    is_wall: bool = False
    is_pushable: bool = False
    is_cavity: bool = False
    is_nested: bool = False
    parent_container_id: Optional[int] = None
    stalk_se2: Tuple[float, float, float] = (0.0, 0.0, 0.0)  # (v_y, v_x, omega) in se(2)
    force_stalk: Tuple[float, float, float] = (0.0, 0.0, 0.0)  # (f_y, f_x, tau) in se*(2)


@dataclass
class ContactEdge:
    u: int
    v: int
    normal: Tuple[float, float]  # Outward unit normal pointing from u to v: (n_y, n_x)
    contact_points_u: List[Tuple[int, int]]
    contact_points_v: List[Tuple[int, int]]
    is_enclosed: bool = False  # Container nesting
    container_id: Optional[int] = None
    content_id: Optional[int] = None
    conductance: float = 0.0  # Dynamic tropical conductance G_e(s_fsa) in [0, 1]
    required_latch: Optional[str] = None

    def restriction_map_u(
        self,
        v_u: Tuple[float, float, float],
        x_u: Tuple[float, float],
    ) -> float:
        """
        rho_{u -> e}(v_u) = n^T v_u + (p - x_u) x n * omega_u
        """
        vy, vx, omega = v_u
        ny, nx = self.normal
        trans_comp = ny * vy + nx * vx
        if self.contact_points_u:
            cp_y = sum(p[0] for p in self.contact_points_u) / float(len(self.contact_points_u))
            cp_x = sum(p[1] for p in self.contact_points_u) / float(len(self.contact_points_u))
            arm_y = cp_y - x_u[0]
            arm_x = cp_x - x_u[1]
            rot_comp = (arm_y * nx - arm_x * ny) * omega
        else:
            rot_comp = 0.0
        return float(trans_comp + rot_comp)

    def restriction_map_v(
        self,
        v_v: Tuple[float, float, float],
        x_v: Tuple[float, float],
    ) -> float:
        """
        rho_{v -> e}(v_v) = n^T v_v + (p - x_v) x n * omega_v
        """
        vy, vx, omega = v_v
        ny, nx = self.normal
        trans_comp = ny * vy + nx * vx
        if self.contact_points_v:
            cp_y = sum(p[0] for p in self.contact_points_v) / float(len(self.contact_points_v))
            cp_x = sum(p[1] for p in self.contact_points_v) / float(len(self.contact_points_v))
            arm_y = cp_y - x_v[0]
            arm_x = cp_x - x_v[1]
            rot_comp = (arm_y * nx - arm_x * ny) * omega
        else:
            rot_comp = 0.0
        return float(trans_comp + rot_comp)

    def compute_coboundary(
        self,
        v_u: Tuple[float, float, float],
        x_u: Tuple[float, float],
        v_v: Tuple[float, float, float],
        x_v: Tuple[float, float],
    ) -> float:
        """
        Sheaf coboundary operator:
        (delta v)(e) = rho_{v -> e}(v_v) - rho_{u -> e}(v_u)
        Unilateral non-penetration condition: (delta v)(e) >= 0.
        """
        return self.restriction_map_v(v_v, x_v) - self.restriction_map_u(v_u, x_u)


class _ContactNodeMap(dict):
    """Dict mapping `node_id -> ContactNode` whose direct iterator yields `ContactNode` objects."""

    def __iter__(self):
        return iter(self.values())


class ContactGraphSheaf:
    """
    Kinematic Contact-Chain Sheaf G_contact(F_t) modeling:
      - Rigid components as vertex stalks in se(2)
      - Contact edges with outward normals n_ij and state-dependent conductance G_e(s_fsa)
      - Sheaf restriction maps enforcing unilateral non-penetration:
        (delta v)(e) = rho_{v_j -> e}(v_j) - rho_{v_i -> e}(v_i) >= 0
      - Topological force & displacement propagation for:
        * Linear and branching multi-body push chains (Ego -> Tool -> Obstacle -> Goal)
        * Tool mediation & wide surface clearing (plow / broom)
        * Container nesting: interior objects locked to container frame
        * Peg-in-hole docking into matching receptor cavities
        * Wall locks & boundary collisions collapsing displacements in H^0(G; F)
    """

    def __init__(
        self,
        nodes: Dict[int, ContactNode],
        edges: List[ContactEdge],
        board_shape: Tuple[int, int],
        bg_mode: int,
        ego_node_id: Optional[int] = None,
        comp_grid: Optional[np.ndarray] = None,
        unlocked_colors: Optional[Set[int]] = None,
    ) -> None:
        self.nodes: Dict[int, ContactNode] = _ContactNodeMap(nodes)
        self.edges = edges
        self.board_shape = board_shape
        self.bg_mode = bg_mode
        self.ego_node_id = ego_node_id
        self.comp_grid = comp_grid
        self.unlocked_colors: Set[int] = set(unlocked_colors) if unlocked_colors is not None else set()
        self.adj: Dict[int, List[ContactEdge]] = {nid: [] for nid in self.nodes.keys()}
        for edge in edges:
            self.adj[edge.u].append(edge)
            self.adj[edge.v].append(edge)

    def update_conductance(
        self,
        u: int,
        v: int,
        conductance: float,
        required_latch: Optional[str] = None,
    ) -> None:
        """Updates the state-dependent conductance `G_e(s_fsa)` on contact edge `(u, v)`."""
        for edge in self.edges:
            if (edge.u == u and edge.v == v) or (edge.u == v and edge.v == u):
                edge.conductance = float(conductance)
                if required_latch is not None:
                    edge.required_latch = str(required_latch)
                if conductance >= 1.0:
                    if u in self.nodes and not self.nodes[u].is_ego:
                        self.nodes[u].is_wall = False
                        self.unlocked_colors.add(int(self.nodes[u].color))
                    if v in self.nodes and not self.nodes[v].is_ego:
                        self.nodes[v].is_wall = False
                        self.unlocked_colors.add(int(self.nodes[v].color))

    @classmethod
    def from_board(
        cls,
        board: np.ndarray,
        bg_mode: int = 0,
        ego_colors: Optional[Set[int]] = None,
        pushable_colors: Optional[Set[int]] = None,
        wall_colors: Optional[Set[int]] = None,
        ego_comp: Optional[Dict[str, Any]] = None,
        bg_color: Optional[int] = None,
        unlocked_colors: Optional[Set[int]] = None,
        latch_state: Optional[str] = None,
    ) -> ContactGraphSheaf:
        if bg_color is not None:
            bg_mode = int(bg_color)
        H, W = board.shape
        ego_colors = ego_colors or set()
        pushable_colors = pushable_colors or set()
        wall_colors = wall_colors or set()
        unlocked_colors = unlocked_colors or set()

        comps = _connected_components_2d(board, connectivity=4, same_color=True, ignore_val=bg_mode)
        nodes: Dict[int, ContactNode] = {}
        comp_grid = np.full((H, W), -1, dtype=np.int32)
        ego_id: Optional[int] = None

        ego_target_pt: Optional[Tuple[int, int]] = None
        if ego_comp is not None and len(ego_comp["rows"]) > 0:
            ego_target_pt = (int(ego_comp["rows"][0]), int(ego_comp["cols"][0]))

        for idx, cp in enumerate(comps):
            rs = cp["rows"]
            cs = cp["cols"]
            col = int(cp["color"])
            area = int(cp["area"])
            h, w = int(cp["h"]), int(cp["w"])
            r0, r1, c0, c1 = int(cp["r0"]), int(cp["r1"]), int(cp["c0"]), int(cp["c1"])
            cy, cx = float(cp["centroid_y"]), float(cp["centroid_x"])

            # Check if ego
            is_ego = False
            if ego_target_pt is not None:
                er_t, ec_t = ego_target_pt
                if (
                    r0 <= er_t < r1
                    and c0 <= ec_t < c1
                    and col == int(board[er_t, ec_t])
                    and bool(np.any((rs == er_t) & (cs == ec_t)))
                ):
                    is_ego = True
            elif col in ego_colors and (area <= 256 and max(h, w) <= 28):
                is_ego = True

            # Dual-background / Playfield Cavity Floor Guard:
            # When a bordered canvas has outer HUD/frame background `bg_mode` and an interior
            # solid playfield floor substrate of color `col != bg_mode` (`area > 256`, `min(h, w) >= 16`,
            # `fill_ratio >= 0.85`, with zero `bg_mode` holes inside its interior and enclosing
            # interior sprites), treat the floor as background (`-1`) rather than a solid wall node.
            if (
                not is_ego
                and col not in wall_colors
                and area > 256
                and min(h, w) >= 16
                and float(cp["fill_ratio"]) >= 0.85
            ):
                sub_in = board[r0 + 1 : r1 - 1, c0 + 1 : c1 - 1]
                if not np.any(sub_in == bg_mode) and np.any(sub_in != col):
                    continue

            comp_grid[rs, cs] = idx
            if is_ego and ego_id is None:
                ego_id = idx

            is_compact_gate = area <= 32 and max(h, w) <= 8
            is_wall = (col in wall_colors and not (is_compact_gate and col in unlocked_colors)) or (
                area > 256 and max(h, w) > 32
            )
            is_pushable = (col in pushable_colors) and not is_wall

            # Check hollow frame / cavity
            is_cavity = False
            if h >= 3 and w >= 3 and (area < h * w):
                sub = board[r0:r1, c0:c1]
                if np.any(sub[1:-1, 1:-1] == bg_mode):
                    is_cavity = True

            node = ContactNode(
                node_id=idx,
                color=col,
                rows=rs,
                cols=cs,
                area=area,
                h=h,
                w=w,
                r0=r0,
                r1=r1,
                c0=c0,
                c1=c1,
                centroid_y=cy,
                centroid_x=cx,
                is_ego=is_ego,
                is_wall=is_wall,
                is_pushable=is_pushable,
                is_cavity=is_cavity,
            )
            nodes[idx] = node

        # Detect container nesting (inner objects inside hollow frame)
        edges: List[ContactEdge] = []
        for u_id, u_node in nodes.items():
            if not u_node.is_cavity:
                continue
            for v_id, v_node in nodes.items():
                if u_id == v_id:
                    continue
                if (
                    u_node.r0 <= v_node.r0
                    and v_node.r1 <= u_node.r1
                    and u_node.c0 <= v_node.c0
                    and v_node.c1 <= u_node.c1
                ):
                    v_node.is_nested = True
                    v_node.parent_container_id = u_id
                    edge_nest = ContactEdge(
                        u=u_id,
                        v=v_id,
                        normal=(0.0, 0.0),
                        contact_points_u=[],
                        contact_points_v=[],
                        is_enclosed=True,
                        container_id=u_id,
                        content_id=v_id,
                    )
                    edges.append(edge_nest)

        # Fast vectorized boundary contact detection using NumPy array slicing
        contact_map: Dict[Tuple[int, int], Tuple[List[Tuple[int, int]], List[Tuple[int, int]], float, float]] = {}

        # Horizontal contacts: (r, c) and (r, c + 1)
        left = comp_grid[:, :-1]
        right = comp_grid[:, 1:]
        mask_h = (left != right) & (left != -1) & (right != -1)
        if np.any(mask_h):
            r_idx, c_idx = np.where(mask_h)
            for r, c in zip(r_idx, c_idx):
                u_id, v_id = int(left[r, c]), int(right[r, c])
                pair_key = (u_id, v_id) if u_id < v_id else (v_id, u_id)
                if pair_key not in contact_map:
                    contact_map[pair_key] = ([], [], 0.0, 0.0)
                pts_u, pts_v, sy, sx = contact_map[pair_key]
                if u_id < v_id:
                    pts_u.append((int(r), int(c)))
                    pts_v.append((int(r), int(c + 1)))
                    contact_map[pair_key] = (pts_u, pts_v, sy, sx + 1.0)
                else:
                    pts_u.append((int(r), int(c + 1)))
                    pts_v.append((int(r), int(c)))
                    contact_map[pair_key] = (pts_u, pts_v, sy, sx - 1.0)

        # Vertical contacts: (r, c) and (r + 1, c)
        top = comp_grid[:-1, :]
        bot = comp_grid[1:, :]
        mask_v = (top != bot) & (top != -1) & (bot != -1)
        if np.any(mask_v):
            r_idx, c_idx = np.where(mask_v)
            for r, c in zip(r_idx, c_idx):
                u_id, v_id = int(top[r, c]), int(bot[r, c])
                pair_key = (u_id, v_id) if u_id < v_id else (v_id, u_id)
                if pair_key not in contact_map:
                    contact_map[pair_key] = ([], [], 0.0, 0.0)
                pts_u, pts_v, sy, sx = contact_map[pair_key]
                if u_id < v_id:
                    pts_u.append((int(r), int(c)))
                    pts_v.append((int(r + 1), int(c)))
                    contact_map[pair_key] = (pts_u, pts_v, sy + 1.0, sx)
                else:
                    pts_u.append((int(r + 1), int(c)))
                    pts_v.append((int(r), int(c)))
                    contact_map[pair_key] = (pts_u, pts_v, sy - 1.0, sx)

        for (u_id, v_id), (pts_u, pts_v, sy, sx) in contact_map.items():
            norm_len = math.sqrt(sy * sy + sx * sx)
            if norm_len > 1e-6:
                ny = sy / norm_len
                nx = sx / norm_len
            else:
                dy_c = nodes[v_id].centroid_y - nodes[u_id].centroid_y
                dx_c = nodes[v_id].centroid_x - nodes[u_id].centroid_x
                d_len = math.sqrt(dy_c * dy_c + dx_c * dx_c)
                if d_len > 1e-6:
                    ny = dy_c / d_len
                    nx = dx_c / d_len
                else:
                    ny, nx = 0.0, 1.0
            u_unlocked_gate = (
                nodes[u_id].color in unlocked_colors
                and nodes[u_id].area <= 32
                and max(nodes[u_id].h, nodes[u_id].w) <= 8
            )
            v_unlocked_gate = (
                nodes[v_id].color in unlocked_colors
                and nodes[v_id].area <= 32
                and max(nodes[v_id].h, nodes[v_id].w) <= 8
            )
            cond_val = 1.0 if (u_unlocked_gate or v_unlocked_gate) else 0.0
            edge = ContactEdge(
                u=u_id,
                v=v_id,
                normal=(ny, nx),
                contact_points_u=pts_u,
                contact_points_v=pts_v,
                is_enclosed=False,
                conductance=cond_val,
                required_latch=latch_state if cond_val >= 1.0 else None,
            )
            edges.append(edge)

        return cls(
            nodes=nodes,
            edges=edges,
            board_shape=(H, W),
            bg_mode=bg_mode,
            ego_node_id=ego_id,
            comp_grid=comp_grid,
            unlocked_colors=unlocked_colors,
        )

    def compute_non_penetration_coboundary(
        self,
        node_displacements: Dict[int, Tuple[int, int]],
    ) -> Dict[Tuple[int, int], float]:
        """
        Evaluates the sheaf restriction coboundary (delta v)(e) across all contact edges.
        If a single actuator/ego node displacement is supplied, first propagates the kinematic
        contact chain to obtain the induced stalk velocities across all coupled bodies.
        """
        disp_map = dict(node_displacements)
        if len(disp_map) == 1:
            root_id, act_dir = next(iter(disp_map.items()))
            ok, prop_map, _ = self.propagate_displacement(action_dir=act_dir, ego_node_id=root_id)
            if ok and prop_map:
                disp_map = prop_map

        coboundary: Dict[Tuple[int, int], float] = {}
        for edge in self.edges:
            if edge.is_enclosed:
                continue
            u_node = self.nodes[edge.u]
            v_node = self.nodes[edge.v]
            dy_u, dx_u = disp_map.get(edge.u, (0, 0))
            dy_v, dx_v = disp_map.get(edge.v, (0, 0))
            delta_v = edge.compute_coboundary(
                v_u=(float(dy_u), float(dx_u), 0.0),
                x_u=(u_node.centroid_y, u_node.centroid_x),
                v_v=(float(dy_v), float(dx_v), 0.0),
                x_v=(v_node.centroid_y, v_node.centroid_x),
            )
            coboundary[(edge.u, edge.v)] = float(delta_v)
        return coboundary

    def propagate_displacement(
        self,
        action_dir: Any = (0, 0),
        ego_node_id: Optional[int] = None,
        allow_candidate_push: bool = True,
        dy: Optional[int] = None,
        dx: Optional[int] = None,
        bg_color: Optional[int] = None,
    ) -> Any:
        """
        Solves topological force and displacement propagation through the contact sheaf.
        Supports both:
          - `(success, moving_nodes, reason) = sheaf.propagate_displacement((dy, dx), ego_node_id=...)`
          - `displaced_board = sheaf.propagate_displacement(board, ego_node_id=..., dy=..., dx=..., bg_color=...)`
        """
        board_override: Optional[np.ndarray] = None
        if isinstance(action_dir, np.ndarray):
            board_override = action_dir
            action_dir = (int(dy or 0), int(dx or 0))
        elif dy is not None or dx is not None:
            action_dir = (int(dy or 0), int(dx or 0))

        def _finish(ok: bool, mov: Dict[int, Tuple[int, int]], reason: str) -> Any:
            if board_override is not None:
                bg = int(bg_color) if bg_color is not None else self.bg_mode
                return self.apply_displacement_to_board(board_override, bg, mov) if ok else board_override.copy()
            return ok, mov, reason

        dy_val, dx_val = int(action_dir[0]), int(action_dir[1])
        if dy_val == 0 and dx_val == 0:
            return _finish(True, {}, "no_op")

        root_id = ego_node_id if ego_node_id is not None else self.ego_node_id
        if root_id is None or root_id not in self.nodes:
            return _finish(False, {}, "no_ego_root")

        H, W = self.board_shape
        moving_nodes: Dict[int, Tuple[int, int]] = {root_id: (dy_val, dx_val)}
        queue: List[int] = [root_id]
        visited: Set[int] = {root_id}
        permeable_nodes: Set[int] = {
            nid for nid, nd in self.nodes.items() if not nd.is_ego and nd.color in self.unlocked_colors
        }

        while queue:
            curr_id = queue.pop(0)
            curr_disp = moving_nodes[curr_id]
            curr_node = self.nodes[curr_id]

            # 1. Container nesting propagation
            # A. If curr_node is a container, all nested children move with it
            for edge in self.adj.get(curr_id, []):
                if edge.is_enclosed and edge.container_id == curr_id:
                    child_id = edge.content_id
                    if child_id is not None and child_id not in moving_nodes:
                        moving_nodes[child_id] = curr_disp
                        visited.add(child_id)
                        queue.append(child_id)

            # B. If curr_node is nested inside a container, pushing into wall pushes container
            if curr_node.is_nested and curr_node.parent_container_id is not None:
                cont_id = curr_node.parent_container_id
                if cont_id not in moving_nodes:
                    cont_node = self.nodes[cont_id]
                    n_r = curr_node.rows + curr_disp[0]
                    n_c = curr_node.cols + curr_disp[1]
                    cont_pts = set(zip(cont_node.rows.tolist(), cont_node.cols.tolist()))
                    if any((nr, nc) in cont_pts for nr, nc in zip(n_r, n_c)):
                        moving_nodes[cont_id] = curr_disp
                        visited.add(cont_id)
                        queue.append(cont_id)

            # 2. Contact graph edge normal propagation
            for edge in self.adj.get(curr_id, []):
                if edge.is_enclosed:
                    continue
                other_id = edge.v if edge.u == curr_id else edge.u
                ny, nx = edge.normal if edge.u == curr_id else (-edge.normal[0], -edge.normal[1])
                dot_prod = ny * float(curr_disp[0]) + nx * float(curr_disp[1])
                if dot_prod > 0.05:  # Pushing into other_id
                    if edge.conductance >= 1.0:
                        permeable_nodes.add(other_id)
                        continue
                    other_node = self.nodes[other_id]
                    if other_node.is_wall:
                        return _finish(False, {}, "wall_lock")
                    if other_id not in moving_nodes:
                        if other_node.is_pushable or (allow_candidate_push and not other_node.is_wall):
                            moving_nodes[other_id] = curr_disp
                            visited.add(other_id)
                            queue.append(other_id)
                        else:
                            return _finish(False, {}, "unpushable_obstacle")

            # 3. Swept boundary and direct canvas collision check
            n_r = curr_node.rows + curr_disp[0]
            n_c = curr_node.cols + curr_disp[1]
            if np.any((n_r < 0) | (n_r >= H) | (n_c < 0) | (n_c >= W)):
                return _finish(False, {}, "boundary_collision")

            if self.comp_grid is not None:
                for nr, nc in zip(n_r, n_c):
                    other_id = int(self.comp_grid[nr, nc])
                    if other_id != -1 and other_id != curr_id and other_id not in permeable_nodes:
                        other_node = self.nodes[other_id]
                        if other_node.is_wall:
                            return _finish(False, {}, "wall_collision")
                        if other_id not in moving_nodes:
                            if other_node.is_pushable or (allow_candidate_push and not other_node.is_wall):
                                moving_nodes[other_id] = curr_disp
                                visited.add(other_id)
                                queue.append(other_id)
                            else:
                                return _finish(False, {}, "unpushable_obstacle")

        # Global Non-Penetration Verification Pass
        old_moving_coords: Set[Tuple[int, int]] = set()
        for nid in moving_nodes:
            node = self.nodes[nid]
            old_moving_coords.update(zip(node.rows.tolist(), node.cols.tolist()))

        new_coords_by_node: Dict[int, Set[Tuple[int, int]]] = {}
        for nid, (dy_i, dx_i) in moving_nodes.items():
            node = self.nodes[nid]
            nr = node.rows + dy_i
            nc = node.cols + dx_i
            if np.any((nr < 0) | (nr >= H) | (nc < 0) | (nc >= W)):
                return _finish(False, {}, "boundary_collision")
            new_set = set(zip(nr.tolist(), nc.tolist()))
            new_coords_by_node[nid] = new_set

        # Check inter-body non-penetration between moving bodies: (delta v)(e) >= 0
        all_new_coords: Set[Tuple[int, int]] = set()
        for nid, new_set in new_coords_by_node.items():
            if all_new_coords.intersection(new_set):
                return _finish(False, {}, "inter_body_penetration")
            all_new_coords.update(new_set)

        # Check collision with any stationary components
        if self.comp_grid is not None:
            for nr, nc in all_new_coords:
                if (nr, nc) not in old_moving_coords:
                    other_id = int(self.comp_grid[nr, nc])
                    if other_id != -1 and other_id not in moving_nodes and other_id not in permeable_nodes:
                        return _finish(False, {}, "collision_with_stationary")

        return _finish(True, moving_nodes, "success")

    def apply_displacement_to_board(
        self,
        board: np.ndarray,
        bg_mode: int,
        moving_nodes: Dict[int, Tuple[int, int]],
    ) -> np.ndarray:
        new_board = board.copy()
        for nid in moving_nodes:
            node = self.nodes[nid]
            new_board[node.rows, node.cols] = bg_mode
        for nid, (dy, dx) in moving_nodes.items():
            node = self.nodes[nid]
            new_board[node.rows + dy, node.cols + dx] = board[node.rows, node.cols]
        return new_board

    def detect_peg_docking(
        self,
        peg_node_id: int,
        receptor_cavity_id: int,
        disp: Tuple[int, int],
    ) -> bool:
        if peg_node_id not in self.nodes or receptor_cavity_id not in self.nodes:
            return False
        peg = self.nodes[peg_node_id]
        receptor = self.nodes[receptor_cavity_id]
        new_r = peg.rows + disp[0]
        new_c = peg.cols + disp[1]
        if (
            np.all(new_r > receptor.r0)
            and np.all(new_r < receptor.r1 - 1)
            and np.all(new_c > receptor.c0)
            and np.all(new_c < receptor.c1 - 1)
        ):
            rec_coords = set(zip(receptor.rows.tolist(), receptor.cols.tolist()))
            return not any((nr, nc) in rec_coords for nr, nc in zip(new_r, new_c))
        return False

    def compute_h1_obstruction(
        self,
        stalk_dim: int = 3,
        compute_harmonic: bool = True,
    ) -> Tuple[int, float]:
        """
        Incremental Cellular-Sheaf H^1 Coboundary Obstruction (Volk, arXiv:2606.04227):
        Evaluates `dim H^1(G; F)` and optional harmonic frustration over active non-enclosed
        contact edges with full SE(2) stalk dimension `d = 3` (`(vx, vy, omega)`).
        """
        node_ids = sorted(self.nodes.keys())
        if not node_ids:
            return 0, 0.0
        id_map = {nid: idx for idx, nid in enumerate(node_ids)}
        weighted_edges: List[Tuple[int, int, float]] = []
        for edge in self.edges:
            if edge.is_enclosed:
                continue
            if edge.u in id_map and edge.v in id_map:
                w = 1.0 if edge.conductance >= 0.5 else -1.0
                weighted_edges.append((id_map[edge.u], id_map[edge.v], w))
        return compute_incremental_h1_obstruction(
            weighted_edges,
            n_nodes=len(node_ids),
            stalk_dim=stalk_dim,
            compute_harmonic=compute_harmonic,
        )

    @staticmethod
    def build_blocker_dependency_dag(
        target_cells: Sequence[Tuple[int, int]],
        source_cell: Tuple[int, int],
        blocked_cells: Set[Tuple[int, int]],
        step_deltas: Sequence[Tuple[int, int]],
        bounds: Tuple[int, int, int, int],
    ) -> List[Tuple[int, int]]:
        """
        General Blocker-Hierarchy Dependency DAG (SCOUT, arXiv:2611.01600):
        Given candidate target cells `target_cells`, a `source_cell` (e.g. ego position),
        and static `blocked_cells`, adds a directed dependency `t_j -> t_i` whenever
        occupying `t_i` disconnects `source_cell` from `t_j` (or strictly traps `t_j`).
        Returns `target_cells` ordered in topological dependency order (deepest/most-dependent
        inner corridor cells FIRST, outer entrance/bottleneck cells LAST).
        """
        targets = list(dict.fromkeys(target_cells))
        if len(targets) <= 1:
            return targets
        r_min, r_max, c_min, c_max = bounds

        def _reachable_without(extra_block: Optional[Tuple[int, int]]) -> Dict[Tuple[int, int], int]:
            obs = blocked_cells | ({extra_block} if extra_block is not None else set())
            if source_cell in obs:
                return {}
            dist_map: Dict[Tuple[int, int], int] = {source_cell: 0}
            q: deque = deque([source_cell])
            while q and len(dist_map) < 4096:
                cr, cc = q.popleft()
                cd = dist_map[(cr, cc)]
                for dr, dc in step_deltas:
                    nr, nc = cr + dr, cc + dc
                    if (
                        r_min <= nr <= r_max
                        and c_min <= nc <= c_max
                        and (nr, nc) not in obs
                        and (nr, nc) not in dist_map
                    ):
                        dist_map[(nr, nc)] = cd + 1
                        q.append((nr, nc))
            return dist_map

        base_dist = _reachable_without(None)
        adj: Dict[Tuple[int, int], Set[Tuple[int, int]]] = {t: set() for t in targets}
        indeg: Dict[Tuple[int, int], int] = {t: 0 for t in targets}

        for t_block in targets:
            if t_block == source_cell:
                continue
            d_after = _reachable_without(t_block)
            for t_other in targets:
                if t_other == t_block:
                    continue
                was_reach = t_other in base_dist
                now_reach = t_other in d_after
                # If occupying `t_block` disconnects `t_other`, fill `t_other` BEFORE `t_block`
                if was_reach and not now_reach:
                    if t_block not in adj[t_other]:
                        adj[t_other].add(t_block)
                        indeg[t_block] += 1

        # Kahn's topological sort breaking ties by descending base distance from source (deepest first)
        ready = sorted(
            [t for t in targets if indeg[t] == 0],
            key=lambda t: (-base_dist.get(t, -1), t),
        )
        ordered: List[Tuple[int, int]] = []
        while ready:
            cur = ready.pop(0)
            ordered.append(cur)
            for nxt in adj[cur]:
                indeg[nxt] -= 1
                if indeg[nxt] == 0:
                    ready.append(nxt)
            ready.sort(key=lambda t: (-base_dist.get(t, -1), t))
        for t in targets:
            if t not in ordered:
                ordered.append(t)
        return ordered


_FSA_DEAD_STATE = object()
_FSA_DEAD_OUTPUT = object()


def _fsa_sort_key(item: Any) -> Tuple[str, str]:
    """Deterministic cross-type sort key for canonical equivalence-class naming."""
    return (type(item).__name__, repr(item))


def verify_fsa_equivalence_bfs(
    transitions_a: Mapping[Any, Mapping[Any, Any]],
    transitions_b: Mapping[Any, Mapping[Any, Any]],
    alphabet: Sequence[Any],
    *,
    initial_a: Any = None,
    initial_b: Any = None,
    state_pairs: Optional[Sequence[Tuple[Any, Any]]] = None,
    accepting_a: Optional[Iterable[Any]] = None,
    accepting_b: Optional[Iterable[Any]] = None,
    state_outputs_a: Optional[Mapping[Any, Any]] = None,
    state_outputs_b: Optional[Mapping[Any, Any]] = None,
) -> Dict[str, Any]:
    """
    Clean-room product-automaton BFS equivalence checker (Hopcroft & Ullman).

    Verifies behavioral equivalence between two deterministic finite automata / Moore machines
    starting from `(initial_a, initial_b)` or a set of seeded `state_pairs`. Handles partial
    transition functions via a dedicated dead-sink sentinel so differing transition definedness
    is detected as a shortest counterexample word.

    Returns a structured certificate dictionary:
      - `equivalent` (`bool`): True iff no distinguishing input word exists.
      - `visited_pairs` (`int`): Number of distinct product-automaton pairs explored.
      - `max_bfs_depth` (`int`): Maximum BFS word length reached.
      - `counterexample` (`Optional[List[Any]]`): Shortest distinguishing word if inequivalent.
      - `mismatch_states` (`Optional[Tuple[Any, Any]]`): First distinguishing state pair if any.
    """
    acc_a = set(accepting_a or ())
    acc_b = set(accepting_b or ())

    def _out_a(q: Any) -> Any:
        if q is _FSA_DEAD_STATE:
            return _FSA_DEAD_OUTPUT
        if state_outputs_a is not None:
            return state_outputs_a.get(q)
        return q in acc_a

    def _out_b(q: Any) -> Any:
        if q is _FSA_DEAD_STATE:
            return _FSA_DEAD_OUTPUT
        if state_outputs_b is not None:
            return state_outputs_b.get(q)
        return q in acc_b

    if state_pairs is not None:
        seeds = list(state_pairs)
    elif initial_a is not None and initial_b is not None:
        seeds = [(initial_a, initial_b)]
    else:
        raise ValueError("verify_fsa_equivalence_bfs requires either (initial_a, initial_b) or state_pairs.")

    visited: Set[Tuple[Any, Any]] = set()
    queue: deque[Tuple[Any, Any, Tuple[Any, ...]]] = deque()
    for pair in seeds:
        if pair not in visited:
            visited.add(pair)
            queue.append((pair[0], pair[1], ()))

    alpha_tuple = tuple(alphabet)
    max_depth = 0
    while queue:
        ua, ub, word = queue.popleft()
        if len(word) > max_depth:
            max_depth = len(word)
        if _out_a(ua) != _out_b(ub):
            return {
                "equivalent": False,
                "visited_pairs": len(visited),
                "max_bfs_depth": max_depth,
                "counterexample": list(word),
                "mismatch_states": (
                    None if ua is _FSA_DEAD_STATE else ua,
                    None if ub is _FSA_DEAD_STATE else ub,
                ),
            }
        row_a = None if ua is _FSA_DEAD_STATE else transitions_a.get(ua, {})
        row_b = None if ub is _FSA_DEAD_STATE else transitions_b.get(ub, {})
        for sym in alpha_tuple:
            na = _FSA_DEAD_STATE if row_a is None else row_a.get(sym, _FSA_DEAD_STATE)
            nb = _FSA_DEAD_STATE if row_b is None else row_b.get(sym, _FSA_DEAD_STATE)
            if (na, nb) not in visited:
                visited.add((na, nb))
                queue.append((na, nb, word + (sym,)))

    return {
        "equivalent": True,
        "visited_pairs": len(visited),
        "max_bfs_depth": max_depth,
        "counterexample": None,
        "mismatch_states": None,
    }


def minimize_fsa_hopcroft(
    states: Iterable[Any],
    alphabet: Iterable[Any],
    transitions: Mapping[Any, Mapping[Any, Any]],
    *,
    initial_state: Any = None,
    accepting_states: Optional[Iterable[Any]] = None,
    state_outputs: Optional[Mapping[Any, Any]] = None,
    prune_unreachable: bool = True,
    verify_equivalence: bool = True,
) -> Dict[str, Any]:
    """
    Clean-room textbook Hopcroft / Moore DFA partition-refinement minimization in
    `O(|Sigma| * |Q| log |Q|)` with an exact product-automaton BFS equivalence certificate.

    Supports both classical accepting/rejecting DFAs (`accepting_states`) and general
    Moore machines with arbitrary hashable state outputs (`state_outputs`), as well as
    partial transition functions (completed internally with a disjoint dead sentinel).

    Returns a dictionary containing:
      - `states`: Canonical list of minimized states.
      - `alphabet`: Deterministically ordered alphabet symbols.
      - `initial_state`: Mapped canonical initial state (or `None`).
      - `accepting_states`: Set of canonical accepting states.
      - `state_outputs`: Mapping from canonical state to Moore output.
      - `transitions`: Minimized deterministic transition table `{q_min: {sym: q_next_min}}`.
      - `state_map`: Projection `{q_orig: q_min}` for all retained states.
      - `equivalence_classes`: Sorted list of original-state equivalence classes.
      - `unreachable_states`: List of states pruned when `initial_state` and `prune_unreachable`.
      - `original_state_count`, `minimized_state_count`, `state_reduction_ratio`.
      - `certificate`: BFS equivalence certificate dict (verified `equivalent == True`).
    """
    # Collect full deterministic state and alphabet sets
    orig_states_set: Set[Any] = set(states)
    if initial_state is not None:
        orig_states_set.add(initial_state)
    acc_set: Set[Any] = set(accepting_states or ())
    orig_states_set.update(acc_set)
    if state_outputs is not None:
        orig_states_set.update(state_outputs.keys())

    alpha_set: Set[Any] = set(alphabet)
    for src, row in transitions.items():
        orig_states_set.add(src)
        for sym, dst in row.items():
            alpha_set.add(sym)
            orig_states_set.add(dst)

    orig_states = sorted(orig_states_set, key=_fsa_sort_key)
    alpha_list = sorted(alpha_set, key=_fsa_sort_key)

    if not orig_states:
        return {
            "states": [],
            "alphabet": alpha_list,
            "initial_state": None,
            "accepting_states": set(),
            "state_outputs": {},
            "transitions": {},
            "state_map": {},
            "equivalence_classes": [],
            "unreachable_states": [],
            "original_state_count": 0,
            "minimized_state_count": 0,
            "state_reduction_ratio": 0.0,
            "certificate": {
                "equivalent": True,
                "visited_pairs": 0,
                "max_bfs_depth": 0,
                "counterexample": None,
                "mismatch_states": None,
            },
        }

    # Step 1: Prune unreachable states via BFS when an initial state is specified
    if initial_state is not None and prune_unreachable:
        reachable: Set[Any] = {initial_state}
        rq: deque[Any] = deque([initial_state])
        while rq:
            u = rq.popleft()
            row = transitions.get(u, {})
            for sym in alpha_list:
                if sym in row:
                    v = row[sym]
                    if v not in reachable:
                        reachable.add(v)
                        rq.append(v)
        active_states = [q for q in orig_states if q in reachable]
        unreachable_states = [q for q in orig_states if q not in reachable]
    else:
        active_states = list(orig_states)
        unreachable_states = []

    # Step 2: Detect whether transitions are partial; complete with a distinct dead sink if so
    has_missing = False
    for q in active_states:
        row = transitions.get(q, {})
        if len(row) < len(alpha_list) or any(sym not in row for sym in alpha_list):
            has_missing = True
            break

    work_states: List[Any] = list(active_states)
    if has_missing:
        work_states.append(_FSA_DEAD_STATE)

    # Step 3: Build initial output partition P (Moore output or DFA acceptance bit)
    def _state_out(q: Any) -> Any:
        if q is _FSA_DEAD_STATE:
            return _FSA_DEAD_OUTPUT
        if state_outputs is not None:
            return state_outputs.get(q)
        return q in acc_set

    init_groups: Dict[Any, Set[Any]] = {}
    for q in work_states:
        init_groups.setdefault(_state_out(q), set()).add(q)

    blocks: List[Set[Any]] = list(init_groups.values())
    state_to_block: Dict[Any, int] = {}
    for bid, blk in enumerate(blocks):
        for q in blk:
            state_to_block[q] = bid

    # Build inverse transition table inv_delta[(target, sym)] -> list of source states
    inv_delta: Dict[Tuple[Any, Any], List[Any]] = {}
    for q in work_states:
        if q is _FSA_DEAD_STATE:
            for sym in alpha_list:
                inv_delta.setdefault((_FSA_DEAD_STATE, sym), []).append(_FSA_DEAD_STATE)
        else:
            row = transitions.get(q, {})
            for sym in alpha_list:
                dst = row.get(sym, _FSA_DEAD_STATE)
                if dst not in state_to_block:
                    dst = _FSA_DEAD_STATE
                inv_delta.setdefault((dst, sym), []).append(q)

    # Step 4: Hopcroft worklist refinement (omit the single largest initial block)
    work_set: Set[int] = set()
    work_queue: deque[int] = deque()
    if len(blocks) > 1:
        largest_bid = max(range(len(blocks)), key=lambda i: len(blocks[i]))
        for bid in range(len(blocks)):
            if bid != largest_bid:
                work_set.add(bid)
                work_queue.append(bid)

    while work_queue:
        splitter_id = work_queue.popleft()
        if splitter_id not in work_set:
            continue
        work_set.remove(splitter_id)
        splitter_snapshot = list(blocks[splitter_id])

        for sym in alpha_list:
            pre_by_block: Dict[int, List[Any]] = {}
            for target_q in splitter_snapshot:
                for src_q in inv_delta.get((target_q, sym), ()):
                    bid = state_to_block[src_q]
                    pre_by_block.setdefault(bid, []).append(src_q)

            for bid, x_list in pre_by_block.items():
                y_block = blocks[bid]
                if len(x_list) >= len(y_block):
                    continue
                x_in_y = set(x_list)
                if not x_in_y or len(x_in_y) == len(y_block):
                    continue
                y_minus_x = y_block - x_in_y
                # Keep the larger half at `bid` and allocate `new_bid` for the smaller half
                if len(x_in_y) <= len(y_minus_x):
                    smaller, larger = x_in_y, y_minus_x
                else:
                    smaller, larger = y_minus_x, x_in_y

                new_bid = len(blocks)
                blocks[bid] = larger
                blocks.append(smaller)
                for q_moved in smaller:
                    state_to_block[q_moved] = new_bid

                # Standard Hopcroft rule:
                # - If `bid` is already in `work_set`, keep `bid` and also enqueue `new_bid` (both halves).
                # - Otherwise enqueue ONLY the smaller half `new_bid` (`O(|Q| log |Q|)` bound).
                work_set.add(new_bid)
                work_queue.append(new_bid)

    # Step 5: Construct canonical minimized automaton (excluding dead sentinel block)
    eq_classes: List[List[Any]] = []
    state_map: Dict[Any, Any] = {}
    min_states: List[Any] = []
    min_outputs: Dict[Any, Any] = {}
    min_accepting: Set[Any] = set()

    for blk in blocks:
        if _FSA_DEAD_STATE in blk:
            continue
        members = sorted(blk, key=_fsa_sort_key)
        rep = initial_state if (initial_state is not None and initial_state in blk) else members[0]
        eq_classes.append(members)
        min_states.append(rep)
        for q in members:
            state_map[q] = rep
        min_outputs[rep] = _state_out(rep)
        if rep in acc_set:
            min_accepting.add(rep)

    min_states.sort(key=_fsa_sort_key)
    eq_classes.sort(key=lambda cls: _fsa_sort_key(cls[0]))

    min_transitions: Dict[Any, Dict[Any, Any]] = {}
    for rep in min_states:
        orig_row = transitions.get(rep, {})
        mapped_row: Dict[Any, Any] = {}
        for sym in alpha_list:
            if sym in orig_row and orig_row[sym] in state_map:
                mapped_row[sym] = state_map[orig_row[sym]]
        min_transitions[rep] = mapped_row

    min_initial = state_map[initial_state] if (initial_state is not None and initial_state in state_map) else None

    # Step 6: Product-automaton BFS equivalence certificate
    certificate: Optional[Dict[str, Any]] = None
    if verify_equivalence:
        if initial_state is not None and min_initial is not None:
            certificate = verify_fsa_equivalence_bfs(
                transitions,
                min_transitions,
                alpha_list,
                initial_a=initial_state,
                initial_b=min_initial,
                accepting_a=acc_set,
                accepting_b=min_accepting,
                state_outputs_a=state_outputs,
                state_outputs_b=min_outputs if state_outputs is not None else None,
            )
        else:
            certificate = verify_fsa_equivalence_bfs(
                transitions,
                min_transitions,
                alpha_list,
                state_pairs=[(q, state_map[q]) for q in active_states],
                accepting_a=acc_set,
                accepting_b=min_accepting,
                state_outputs_a=state_outputs,
                state_outputs_b=min_outputs if state_outputs is not None else None,
            )
        assert certificate["equivalent"] is True, (
            f"Hopcroft minimization equivalence check failed: {certificate}"
        )

    n_orig = len(orig_states)
    n_min = len(min_states)
    red_ratio = float(n_orig - n_min) / float(n_orig) if n_orig > 0 else 0.0

    return {
        "states": min_states,
        "alphabet": alpha_list,
        "initial_state": min_initial,
        "accepting_states": min_accepting,
        "state_outputs": min_outputs,
        "transitions": min_transitions,
        "state_map": state_map,
        "equivalence_classes": eq_classes,
        "unreachable_states": unreachable_states,
        "original_state_count": n_orig,
        "minimized_state_count": n_min,
        "state_reduction_ratio": red_ratio,
        "certificate": certificate,
    }


@dataclass
class TropicalTransitionRule:
    """Induced tropical min-plus transition rule over `(state_hash, latch_state)`."""

    source_node: Tuple[str, str]
    target_node: Tuple[str, str]
    action_key: ActionKey
    cost: float = 1.0
    observations: int = 1
    eta_nonlocal: float = 0.0
    trigger_colors: Tuple[int, ...] = ()
    toggled_colors: Tuple[int, ...] = ()
    d4_sprite_tuple: Optional[Tuple[Tuple[int, ...], int, int, int]] = None


class TropicalStateLatchSheaf:
    """
    Tropical Min-Plus State-Latch Sheaf over the joint state space `V = H_nope x S_FSA`.

    Maintains:
      1. A directed tropical cost matrix `W in T^{|V| x |V|}` over the tropical semiring
         `T = (R u {+inf}, oplus = min, otimes = +)` and exact multi-hop geodesic
         shortest paths `D^* = bigoplus_{k=0}^{|V|-1} W^{otimes k}` via `tropical_kleene_closure`.
      2. Order-2 Tropical Conjunctions (`pairwise_latch_tensor` `T_{a, b -> e}`):
         Tracks empirical single-latch conductance variance `Var(c(e) | s_a)` and promotes
         any coboundary edge `e` with conflicting single-latch observations (`{0.0, 1.0}`)
         to pairwise minimal witnesses `(s_a, s_b) in FSA^2` in `O(|FSA|^2)` integer ops.
      3. Cross-Level Latch-Homomorphism Seeding (`d4_latch_homomorphism_table`):
         Indexes proven causal latches (`eta_nonlocal >= 0.50` or discrete latch transitions)
         by canonical `D_4`-invariant sprite/color tuple `(glyph_D4, c_outer, c_inner, area_bucket)`
         rather than raw `(y, x)` coordinates, enabling `L1..Lk` Frame-0 transfer when switch
         coordinates shift across level layouts.
    """

    def __init__(self, inf_val: float = 1e12) -> None:
        self.inf_val = float(inf_val)
        self.reset(clear_all=True)

    def reset(self, clear_all: bool = False) -> None:
        self.node_to_idx: Dict[Tuple[str, str], int] = {}
        self.idx_to_node: List[Tuple[str, str]] = []
        self.rules: Dict[Tuple[Tuple[str, str], Tuple[str, str]], TropicalTransitionRule] = {}
        self.out_rules_by_node: Dict[Tuple[str, str], Dict[Tuple[str, str], TropicalTransitionRule]] = {}
        self.action_edges: Dict[Tuple[Tuple[str, str], ActionKey], Tuple[str, str]] = {}
        if clear_all or not hasattr(self, "latch_states"):
            self.latch_states: Set[str] = set()
            self.trigger_colors: Set[int] = set()
            self.unlocked_colors_by_latch: Dict[str, Set[int]] = {}
            self.edge_conductance_table: Dict[Tuple[str, int], float] = {}
            self.single_latch_observations: Dict[Tuple[str, int], Set[float]] = {}
            self.pairwise_latch_tensor: Dict[Tuple[str, str, int], float] = {}
            self.d4_latch_homomorphism_table: Dict[
                Tuple[Tuple[int, ...], int, int, int], Dict[str, Any]
            ] = {}
        self._dirty: bool = True
        self._closure_dist: Optional[np.ndarray] = None
        self._closure_routing: Optional[np.ndarray] = None
        # Tropical Chrobak Normal Form timer-phase trace (arXiv:2606.26038)
        self.timer_phase_trace: List[int] = []
        self.chrobak_form: Dict[str, int] = {"stem_len": 0, "cycle_len": 0, "max_safe_horizon": 48}
        # Petri-Net empirical resource-transition incidence columns (arXiv:2610.29725)
        self.resource_deltas: List[np.ndarray] = []
        self._petri_cache_dirty: bool = True
        self._petri_invariants: Optional[Dict[str, Any]] = None
        self.initial_resource_vec: Optional[np.ndarray] = None
        # Hopcroft FSA minimization canonical projection & last audit report
        self.latch_canonical_map: Dict[str, str] = {}
        self._last_fsa_minimization_stats: Optional[Dict[str, Any]] = None

    @staticmethod
    def _d4_canonical_glyph(mask: np.ndarray) -> Tuple[int, ...]:
        """Returns the lexicographically minimal tuple across all 8 Dihedral D_4 symmetries of a binary mask."""
        m = (mask > 0).astype(np.uint8)
        if not np.any(m):
            return tuple(m.ravel().tolist())
        if m.shape[0] != m.shape[1]:
            s = max(int(m.shape[0]), int(m.shape[1]))
            pad = np.zeros((s, s), dtype=np.uint8)
            pad[: m.shape[0], : m.shape[1]] = m
            m = pad
        cands: List[Tuple[int, ...]] = []
        for k in range(4):
            rk = np.rot90(m, k)
            cands.append(tuple(rk.ravel().tolist()))
            cands.append(tuple(np.fliplr(rk).ravel().tolist()))
        return min(cands)

    @classmethod
    def canonical_d4_sprite_tuple(
        cls,
        board: np.ndarray,
        r0: int,
        r1: int,
        c0: int,
        c1: int,
        bg_val: Optional[int] = None,
    ) -> Tuple[Tuple[int, ...], int, int, int]:
        """
        Computes the translation-free canonical `D_4`-invariant sprite/color tuple
        `(glyph_D4, c_outer, c_inner, area_bucket)` for the bounding box `[r0:r1, c0:c1]`.
        """
        H, W = board.shape
        rr0, rr1 = max(0, int(r0)), min(H, int(r1))
        cc0, cc1 = max(0, int(c0)), min(W, int(c1))
        if rr1 <= rr0 or cc1 <= cc0:
            return ((), 0, 0, 0)
        if bg_val is None:
            vals_b, cnts_b = np.unique(board, return_counts=True)
            bg_val = int(vals_b[int(np.argmax(cnts_b))])
        sub = board[rr0:rr1, cc0:cc1]
        fg_mask = sub != int(bg_val)
        glyph_d4 = cls._d4_canonical_glyph(fg_mask)
        fg_vals = sub[fg_mask]
        if fg_vals.size == 0:
            return (glyph_d4, int(bg_val), int(bg_val), 0)
        u_vals, u_cnts = np.unique(fg_vals, return_counts=True)
        order = np.argsort(-u_cnts)
        c_outer = int(u_vals[int(order[0])])
        c_inner = int(u_vals[int(order[1])]) if len(order) > 1 else c_outer
        if sub.shape[0] >= 3 and sub.shape[1] >= 3:
            center_val = int(sub[sub.shape[0] // 2, sub.shape[1] // 2])
            if center_val != int(bg_val):
                c_inner = center_val
        area_bucket = int(np.sum(fg_mask))
        return (glyph_d4, c_outer, c_inner, area_bucket)

    @staticmethod
    def _atomic_latch_tokens(latch_state: Any) -> Tuple[str, ...]:
        """Decomposes a latch state signature into sorted atomic FSA latch tokens."""
        if latch_state is None:
            return ()
        if isinstance(latch_state, (tuple, list, set, frozenset)):
            toks = [str(x).strip() for x in latch_state if str(x).strip()]
            return tuple(sorted(set(toks)))
        s = str(latch_state).strip()
        if not s:
            return ()
        if "&" in s:
            return tuple(sorted({p.strip() for p in s.split("&") if p.strip()}))
        if "|" in s:
            return tuple(sorted({p.strip() for p in s.split("|") if p.strip()}))
        return (s,)

    def single_latch_variance(self, latch_a: str, edge_color: int) -> float:
        """
        Returns the empirical single-latch conductance variance `Var(c(e) | s_a)` for
        latch token `latch_a` and barrier color `edge_color`. Non-zero (`0.25`) iff both
        blocked (`0.0`) and open (`1.0`) transitions have been observed under `latch_a`.
        """
        obs = self.single_latch_observations.get((str(latch_a), int(edge_color)))
        if not obs or len(obs) <= 1:
            return 0.0
        vals = np.array(sorted(obs), dtype=np.float64)
        return float(np.var(vals))

    def observe_single_latch_conductance(
        self,
        latch_a: str,
        edge_color: int,
        conductance: float,
    ) -> float:
        """
        Records a single-latch conductance observation `c(e) in {0.0, 1.0}` for `(latch_a, edge_color)`
        and returns the updated empirical variance `Var(c(e) | s_a)`. If variance becomes
        non-zero, removes the ambiguous single-latch entry from `unlocked_colors_by_latch`
        so order-2 conjunction witnesses `T_{a, b -> e}` resolve the gate.
        """
        key = (str(latch_a), int(edge_color))
        c_bin = 1.0 if float(conductance) > 0.5 else 0.0
        obs = self.single_latch_observations.setdefault(key, set())
        obs.add(c_bin)
        var = self.single_latch_variance(latch_a, edge_color)
        if var > 0.0:
            # Ambiguous single-latch rule: demote single-latch unlock and require order-2 witness
            if str(latch_a) in self.unlocked_colors_by_latch:
                self.unlocked_colors_by_latch[str(latch_a)].discard(int(edge_color))
            self.edge_conductance_table.pop(key, None)
        elif c_bin > 0.5:
            self.unlocked_colors_by_latch.setdefault(str(latch_a), set()).add(int(edge_color))
            self.edge_conductance_table[key] = 1.0
        return var

    def observe_order2_conjunction(
        self,
        latch_a: str,
        latch_b: str,
        edge_color: int,
        conductance: float = 1.0,
    ) -> None:
        """
        Records an order-2 pairwise latch witness `(s_a, s_b) -> Delta c(e)` in the
        symmetric pairwise latch tensor `T_{a, b -> e}` (`pairwise_latch_tensor`).
        """
        sa, sb = str(latch_a), str(latch_b)
        self.latch_states.add(sa)
        self.latch_states.add(sb)
        ec = int(edge_color)
        c_val = float(conductance)
        self.pairwise_latch_tensor[(sa, sb, ec)] = c_val
        self.pairwise_latch_tensor[(sb, sa, ec)] = c_val
        conj_key = f"{min(sa, sb)}&{max(sa, sb)}"
        self.latch_states.add(conj_key)
        if c_val > 0.5:
            self.unlocked_colors_by_latch.setdefault(conj_key, set()).add(ec)
            self.edge_conductance_table[(conj_key, ec)] = c_val

    def query_order2_conductance(
        self,
        active_latches: Iterable[str],
        edge_color: int,
    ) -> float:
        """
        Evaluates order-2 tropical/Boolean conjunction conductance over `active_latches` in
        `O(|FSA|^2)` integer operations:
          - If any pair `(s_a, s_b)` in `active_latches^2` has a positive witness in
            `pairwise_latch_tensor`, returns `T_{a, b -> e}`.
          - Otherwise falls back to unambiguous (`Var(c(e) | s_a) == 0`) single-latch conductance.
        """
        toks = sorted({t for raw in active_latches for t in self._atomic_latch_tokens(raw)})
        ec = int(edge_color)
        for i, sa in enumerate(toks):
            for sb in toks[i:]:
                if (sa, sb, ec) in self.pairwise_latch_tensor:
                    val = float(self.pairwise_latch_tensor[(sa, sb, ec)])
                    if val > 0.5:
                        return val
        for sa in toks:
            if self.single_latch_variance(sa, ec) == 0.0:
                if ec in self.unlocked_colors_by_latch.get(sa, set()):
                    return float(self.edge_conductance_table.get((sa, ec), 1.0))
        return 0.0

    @property
    def num_rules_induced(self) -> int:
        return len(self.rules)

    @property
    def num_latch_states(self) -> int:
        return len(self.latch_states)

    def _register_node(self, node: Tuple[str, str]) -> int:
        idx = self.node_to_idx.get(node)
        if idx is None:
            idx = len(self.idx_to_node)
            self.node_to_idx[node] = idx
            self.idx_to_node.append(node)
            self._dirty = True
        return idx

    def canonical_latch(self, latch_state: Any) -> str:
        """Maps a latch identifier through the active Hopcroft quotient projection (identity if unminimized)."""
        raw = str(latch_state)
        return self.latch_canonical_map.get(raw, raw)

    def get_unlocked_colors(self, latch_state: Optional[Any] = None) -> Set[int]:
        """
        Returns the set of barrier/door colors unlocked in `latch_state`, combining
        unambiguous (`Var(c(e) | s_a) == 0`) single-latch triggers and order-2 pairwise
        conjunction witnesses `(s_a, s_b) in FSA^2` from `pairwise_latch_tensor`.
        """
        if latch_state is None:
            out: Set[int] = set()
            for l_key, cols in self.unlocked_colors_by_latch.items():
                for c in cols:
                    if self.single_latch_variance(l_key, c) == 0.0:
                        out.add(int(c))
            for (_sa, _sb, ec), val in self.pairwise_latch_tensor.items():
                if val > 0.5:
                    out.add(int(ec))
            return out

        toks = self._atomic_latch_tokens(latch_state)
        out_set: Set[int] = set()
        raw_str = self.canonical_latch(latch_state)
        for c in self.unlocked_colors_by_latch.get(raw_str, set()):
            if self.single_latch_variance(raw_str, c) == 0.0:
                out_set.add(int(c))
        canon_toks = tuple(self.canonical_latch(t) for t in toks)
        for t in canon_toks:
            for c in self.unlocked_colors_by_latch.get(t, set()):
                if self.single_latch_variance(t, c) == 0.0:
                    out_set.add(int(c))
        if len(canon_toks) >= 2:
            for i, sa in enumerate(canon_toks):
                for sb in canon_toks[i + 1 :]:
                    for (pa, pb, ec), val in self.pairwise_latch_tensor.items():
                        if pa == sa and pb == sb and val > 0.5:
                            out_set.add(int(ec))
        return out_set

    def apply_to_contact_sheaf(
        self,
        sheaf: ContactGraphSheaf,
        latch_state: Optional[Any] = None,
    ) -> None:
        """Applies learned order-1 and order-2 tropical edge-conductance toggles for `latch_state` to `sheaf`."""
        unlocked = self.get_unlocked_colors(latch_state)
        if not unlocked:
            return
        req_str = str(latch_state) if latch_state is not None else None
        for edge in sheaf.edges:
            if edge.is_enclosed:
                continue
            u_node = sheaf.nodes.get(edge.u)
            v_node = sheaf.nodes.get(edge.v)
            if (u_node is not None and u_node.color in unlocked) or (
                v_node is not None and v_node.color in unlocked
            ):
                sheaf.update_conductance(edge.u, edge.v, 1.0, required_latch=req_str)

    def seed_level_from_d4_homomorphism(
        self,
        frame_2d: np.ndarray,
        clock_mask: Optional[np.ndarray] = None,
    ) -> List[Dict[str, Any]]:
        """
        Cross-Level Latch-Homomorphism Seeding (`L1..Lk` Zero-Cost Frame-0 Transfer):
        Scans connected foreground sprites on Frame 0 of a new level, computes their
        canonical `D_4`-invariant sprite/color tuple `(glyph_D4, c_outer, c_inner, area_bucket)`,
        and matches them against proven causal latch rules in `d4_latch_homomorphism_table`.
        Returns the list of matched actuator bindings with their shifted `(x, y)` coordinates
        and inherited FSA transition/conductance metadata.
        """
        if not self.d4_latch_homomorphism_table:
            return []
        board = _frame_to_2d_numpy(frame_2d).copy()
        if clock_mask is not None and clock_mask.shape == board.shape and np.any(clock_mask):
            board = _mask_clock_to_bg(board, clock_mask)
        vals_b, cnts_b = np.unique(board, return_counts=True)
        bg_val = int(vals_b[int(np.argmax(cnts_b))])
        comps = _connected_components_2d(board, connectivity=4, same_color=False, ignore_val=bg_val)
        same_comps = _connected_components_2d(board, connectivity=4, same_color=True, ignore_val=bg_val)

        seeded_bindings: List[Dict[str, Any]] = []
        seen_xy: Set[Tuple[int, int]] = set()
        for c in comps + same_comps:
            r0, r1, c0, c1 = int(c["r0"]), int(c["r1"]), int(c["c0"]), int(c["c1"])
            d4_sig = self.canonical_d4_sprite_tuple(board, r0, r1, c0, c1, bg_val=bg_val)
            hom_entry = self.d4_latch_homomorphism_table.get(d4_sig)
            if hom_entry is None:
                continue
            cx = int(round(float(c["centroid_x"])))
            cy = int(round(float(c["centroid_y"])))
            if (cx, cy) in seen_xy:
                continue
            seen_xy.add((cx, cy))
            toggled_cols = tuple(hom_entry.get("toggled_colors", ()))
            target_latch = str(hom_entry.get("target_latch", f"d4_latch_{d4_sig[1]}_{d4_sig[2]}"))
            self.latch_states.add(target_latch)
            for tc in toggled_cols:
                if self.single_latch_variance(target_latch, int(tc)) == 0.0:
                    self.unlocked_colors_by_latch.setdefault(target_latch, set()).add(int(tc))
                    self.edge_conductance_table[(target_latch, int(tc))] = 1.0
            seeded_bindings.append(
                {
                    "x": cx,
                    "y": cy,
                    "r0": r0,
                    "r1": r1,
                    "c0": c0,
                    "c1": c1,
                    "d4_sprite_tuple": d4_sig,
                    "eta_nonlocal": float(hom_entry.get("eta_nonlocal", 0.55)),
                    "target_latch": target_latch,
                    "toggled_colors": toggled_cols,
                    "trigger_colors": tuple(hom_entry.get("trigger_colors", ())),
                }
            )
        return seeded_bindings

    def observe_transition(
        self,
        prev_hash: Any,
        next_hash: Any,
        action_key: ActionKey,
        sh_prev: Optional[str] = None,
        sh_next: Optional[str] = None,
        prev_latch: Any = "latch_default",
        next_latch: Any = "latch_default",
        latch_prev: Any = None,
        latch_next: Any = None,
        cost: float = 1.0,
        is_game_over: bool = False,
        is_self_loop: bool = False,
        blocked_colors: Optional[Iterable[int]] = None,
    ) -> Optional[TropicalTransitionRule]:
        arr_prev = prev_hash if isinstance(prev_hash, np.ndarray) else None
        arr_next = next_hash if isinstance(next_hash, np.ndarray) else None

        if sh_prev is not None:
            u_hash = str(sh_prev)
        elif arr_prev is not None:
            u_hash = _blake2b_grid(arr_prev)
        else:
            u_hash = str(prev_hash)

        if sh_next is not None:
            v_hash = str(sh_next)
        elif arr_next is not None:
            v_hash = _blake2b_grid(arr_next)
        else:
            v_hash = str(next_hash)

        raw_l_prev = latch_prev if latch_prev is not None else prev_latch
        raw_l_next = latch_next if latch_next is not None else next_latch
        toks_prev = self._atomic_latch_tokens(raw_l_prev)
        toks_next = self._atomic_latch_tokens(raw_l_next)
        eff_l_prev = "&".join(toks_prev) if len(toks_prev) > 1 else str(raw_l_prev)
        eff_l_next = "&".join(toks_next) if len(toks_next) > 1 else str(raw_l_next)
        self.latch_states.add(eff_l_prev)
        self.latch_states.add(eff_l_next)
        for t in toks_prev + toks_next:
            self.latch_states.add(t)

        if blocked_colors is not None:
            for bc in blocked_colors:
                for t in toks_prev or (eff_l_prev,):
                    self.observe_single_latch_conductance(t, int(bc), 0.0)

        u = (u_hash, eff_l_prev)
        v = (v_hash, eff_l_next)
        self._register_node(u)
        self._register_node(v)
        if is_game_over or is_self_loop or u == v:
            return None

        eta_nl = 0.0
        trig_cols: Tuple[int, ...] = ()
        toggled_cols: Tuple[int, ...] = ()
        d4_sig_induced: Optional[Tuple[Tuple[int, ...], int, int, int]] = None
        if arr_prev is not None and arr_next is not None and arr_prev.shape == arr_next.shape:
            diff_mask = arr_prev != arr_next
            diff_rs, diff_cs = np.nonzero(diff_mask)
            if diff_rs.size > 0:
                vals_bg, cnts_bg = np.unique(arr_prev, return_counts=True)
                bg_m = int(vals_bg[int(np.argmax(cnts_bg))])
                if isinstance(action_key, tuple) and len(action_key) == 3 and action_key[0] == 6:
                    cx, cy = int(action_key[1]), int(action_key[2])
                    far_m = np.maximum(np.abs(diff_cs - cx), np.abs(diff_rs - cy)) > 4
                    eta_nl = float(np.sum(far_m)) / float(diff_rs.size)
                    if np.any(far_m):
                        rem_cols = set(int(c) for c in np.unique(arr_prev[diff_rs[far_m], diff_cs[far_m]])) | set(
                            int(c) for c in np.unique(arr_next[diff_rs[far_m], diff_cs[far_m]])
                        )
                        rem_cols.discard(bg_m)
                        toggled_cols = tuple(sorted(rem_cols))
                    near_m = ~far_m
                    if np.any(near_m):
                        nr0, nr1 = int(diff_rs[near_m].min()), int(diff_rs[near_m].max()) + 1
                        nc0, nc1 = int(diff_cs[near_m].min()), int(diff_cs[near_m].max()) + 1
                        d4_sig_induced = self.canonical_d4_sprite_tuple(
                            arr_prev, nr0, nr1, nc0, nc1, bg_val=bg_m
                        )
                    elif 0 <= cy < arr_prev.shape[0] and 0 <= cx < arr_prev.shape[1]:
                        comps_p = _connected_components_2d(
                            arr_prev, connectivity=4, same_color=True, ignore_val=bg_m
                        )
                        for cp in comps_p:
                            if int(cp["r0"]) <= cy < int(cp["r1"]) and int(cp["c0"]) <= cx < int(cp["c1"]):
                                d4_sig_induced = self.canonical_d4_sprite_tuple(
                                    arr_prev,
                                    int(cp["r0"]),
                                    int(cp["r1"]),
                                    int(cp["c0"]),
                                    int(cp["c1"]),
                                    bg_val=bg_m,
                                )
                                break
                else:
                    if eff_l_prev != eff_l_next:
                        clusters = _connected_components_2d(
                            diff_mask.astype(np.int32), connectivity=8, same_color=True, ignore_val=0
                        )
                        if len(clusters) >= 2:
                            clusters.sort(key=lambda c: int(c["area"]), reverse=True)
                            c_main = clusters[0]
                            c_rem_area = sum(int(c["area"]) for c in clusters[1:])
                            dist_rem = max(
                                abs(float(clusters[1]["centroid_y"]) - float(c_main["centroid_y"])),
                                abs(float(clusters[1]["centroid_x"]) - float(c_main["centroid_x"])),
                            )
                            if dist_rem > 4.0:
                                eta_nl = max(float(c_rem_area) / float(diff_rs.size), 0.55)
                                rem_c_set: Set[int] = set()
                                for c_r in clusters[1:]:
                                    rem_c_set.update(int(x) for x in np.unique(arr_prev[c_r["rows"], c_r["cols"]]))
                                    rem_c_set.update(int(x) for x in np.unique(arr_next[c_r["rows"], c_r["cols"]]))
                                rem_c_set.discard(bg_m)
                                toggled_cols = tuple(sorted(rem_c_set))
                                d4_sig_induced = self.canonical_d4_sprite_tuple(
                                    arr_prev,
                                    int(c_main["r0"]),
                                    int(c_main["r1"]),
                                    int(c_main["c0"]),
                                    int(c_main["c1"]),
                                    bg_val=bg_m,
                                )
                        else:
                            eta_nl = 0.50
                    all_ch_cols = set(int(x) for x in np.unique(arr_prev[diff_mask]))
                    all_ch_cols.discard(bg_m)
                    trig_cols = tuple(sorted(all_ch_cols))

                if eff_l_prev != eff_l_next and toggled_cols:
                    self.trigger_colors.update(trig_cols)
                    for tc in toggled_cols:
                        self.observe_single_latch_conductance(eff_l_next, int(tc), 1.0)
                        for t in toks_next:
                            self.observe_single_latch_conductance(t, int(tc), 1.0)
                        if len(toks_next) >= 2:
                            for i, sa in enumerate(toks_next):
                                for sb in toks_next[i + 1 :]:
                                    self.observe_order2_conjunction(sa, sb, int(tc), 1.0)
                        elif eff_l_prev not in ("latch_default", eff_l_next):
                            if self.single_latch_variance(eff_l_prev, int(tc)) > 0.0 or self.single_latch_variance(
                                eff_l_next, int(tc)
                            ) > 0.0:
                                self.observe_order2_conjunction(eff_l_prev, eff_l_next, int(tc), 1.0)
                if (eff_l_prev != eff_l_next or eta_nl >= 0.50) and toggled_cols:
                    if d4_sig_induced is not None and d4_sig_induced[0]:
                        hom_latch = (
                            eff_l_next
                            if eff_l_prev != eff_l_next
                            else f"d4_latch_{d4_sig_induced[1]}_{d4_sig_induced[2]}"
                        )
                        self.d4_latch_homomorphism_table[d4_sig_induced] = {
                            "target_latch": hom_latch,
                            "eta_nonlocal": max(float(eta_nl), 0.50),
                            "trigger_colors": trig_cols,
                            "toggled_colors": toggled_cols,
                        }

        eff_cost = max(0.01, float(cost))
        self.action_edges[(u, action_key)] = v
        existing = self.rules.get((u, v))
        if existing is None or eff_cost < existing.cost:
            new_rule = TropicalTransitionRule(
                source_node=u,
                target_node=v,
                action_key=action_key,
                cost=eff_cost,
                observations=1 if existing is None else existing.observations + 1,
                eta_nonlocal=eta_nl,
                trigger_colors=trig_cols,
                toggled_colors=toggled_cols,
                d4_sprite_tuple=d4_sig_induced,
            )
            self.rules[(u, v)] = new_rule
            self.out_rules_by_node.setdefault(u, {})[v] = new_rule
            self._dirty = True
        else:
            existing.observations += 1
        return self.rules.get((u, v))

    def compute_all_pairs_shortest_paths(self) -> Tuple[np.ndarray, np.ndarray]:
        """Computes exact tropical Kleene closure `(D_star, routing)` over `V`."""
        n = len(self.idx_to_node)
        if n == 0:
            empty_d = np.zeros((0, 0), dtype=np.float64)
            empty_r = np.zeros((0, 0), dtype=np.int64)
            return empty_d, empty_r
        if not self._dirty and self._closure_dist is not None and self._closure_routing is not None:
            return self._closure_dist, self._closure_routing
        W = np.full((n, n), self.inf_val, dtype=np.float64)
        np.fill_diagonal(W, 0.0)
        for (u, v), rule in self.rules.items():
            iu = self.node_to_idx[u]
            iv = self.node_to_idx[v]
            if rule.cost < W[iu, iv]:
                W[iu, iv] = rule.cost
        D_star, routing = tropical_kleene_closure(
            W, max_steps=max(1, n - 1), return_routing=True, inf_threshold=self.inf_val
        )
        self._closure_dist = np.asarray(D_star, dtype=np.float64)
        self._closure_routing = np.asarray(routing, dtype=np.int64)
        self._dirty = False
        return self._closure_dist, self._closure_routing


    def shortest_action_sequence(
        self,
        source_node: Tuple[str, str],
        target_node: Tuple[str, str],
    ) -> Optional[List[ActionKey]]:
        """Reconstructs the optimal min-plus action sequence from `source_node` to `target_node`."""
        src = (str(source_node[0]), self.canonical_latch(source_node[1]))
        dst = (str(target_node[0]), self.canonical_latch(target_node[1]))
        if src not in self.node_to_idx or dst not in self.node_to_idx:
            return None
        if src == dst:
            return []
        D_star, routing = self.compute_all_pairs_shortest_paths()
        iu = self.node_to_idx[src]
        iv = self.node_to_idx[dst]
        if D_star[iu, iv] >= self.inf_val * 0.5:
            return None
        actions: List[ActionKey] = []
        cur = iu
        visited: Set[int] = {cur}
        for _ in range(len(self.idx_to_node)):
            if cur == iv:
                return actions
            nxt = int(routing[cur, iv])
            if nxt < 0 or nxt in visited:
                return None
            u_node = self.idx_to_node[cur]
            v_node = self.idx_to_node[nxt]
            rule = self.rules.get((u_node, v_node))
            if rule is None:
                return None
            actions.append(rule.action_key)
            visited.add(nxt)
            cur = nxt
        return actions if cur == iv else None

    def record_timer_phase(self, remaining_or_phase: int) -> Dict[str, int]:
        """Records an observed unary timer/phase value and updates the Tropical Chrobak Normal Form."""
        val = int(remaining_or_phase)
        self.timer_phase_trace.append(val)
        if len(self.timer_phase_trace) > 256:
            self.timer_phase_trace = self.timer_phase_trace[-256:]
        self.chrobak_form = compile_chrobak_normal_form(self.timer_phase_trace)
        return self.chrobak_form

    def is_timer_phase_feasible(
        self,
        path_len: int,
        remaining_ticks: Optional[int] = None,
        safety_margin: int = 2,
    ) -> bool:
        """
        Tropical Chrobak timer-phase feasibility check (arXiv:2606.26038):
        Prunes any frontier path whose length exceeds `remaining_ticks - safety_margin`
        (when an active timer horizon is known).
        """
        if path_len <= 0:
            return True
        if remaining_ticks is not None and remaining_ticks > 0:
            return int(path_len) <= max(1, int(remaining_ticks) - int(safety_margin))
        return True

    def record_resource_delta(
        self,
        prev_counts: np.ndarray,
        next_counts: np.ndarray,
    ) -> None:
        """
        Records a discrete color/resource count transition `Delta m = m_{t+1} - m_t`
        as a column of the empirical Petri-Net incidence matrix `B = E^+ - E^-` (arXiv:2610.29725).
        """
        p_vec = np.asarray(prev_counts, dtype=np.float64).reshape(-1)
        n_vec = np.asarray(next_counts, dtype=np.float64).reshape(-1)
        if p_vec.shape != n_vec.shape or p_vec.size == 0:
            return
        if self.initial_resource_vec is None or self.initial_resource_vec.shape != p_vec.shape:
            self.initial_resource_vec = p_vec.copy()
        delta = n_vec - p_vec
        if float(np.linalg.norm(delta)) > 1e-9:
            self.resource_deltas.append(delta)
            if len(self.resource_deltas) > 128:
                self.resource_deltas = self.resource_deltas[-128:]
            self._petri_cache_dirty = True

    def get_petri_net_invariants(self) -> Dict[str, Any]:
        """
        Computes conserved P-invariant projector `Pi_{ker B^T}` and cyclic zero-net T-invariant
        projector `Pi_{ker B}` over recorded transitions (`arXiv:2610.29725`).
        """
        if not self._petri_cache_dirty and self._petri_invariants is not None:
            return self._petri_invariants
        if not self.resource_deltas:
            B = np.zeros((16, 0), dtype=np.float64)
        else:
            B = np.stack(self.resource_deltas, axis=1)  # (P, T)
        self._petri_invariants = compute_petri_net_incidence_invariants(B)
        self._petri_invariants["incidence_matrix"] = B
        self._petri_cache_dirty = False
        return self._petri_invariants

    def shortest_tropical_path(
        self,
        start_hash: str,
        frontier_scores: Mapping[str, float],
        max_steps: Optional[int] = None,
        remaining_ticks: Optional[int] = None,
        start_latch: Optional[str] = None,
    ) -> Optional[Tuple[str, List[ActionKey]]]:
        """
        Finds the highest-utility reachable frontier state `s^*` from `start_hash` over
        the tropical min-plus transition graph using single-source Dijkstra (`O((V+E) log V)`,
        mathematically identical to Kleene closure `D^*` for single-source queries without
        `O(|V|^3)` dense matrix rebuilds), pruning paths exceeding `max_steps` or Tropical
        Chrobak timer phases.
        """
        if not frontier_scores or not self.idx_to_node:
            return None
        sh_str = str(start_hash)
        if start_latch is not None:
            canon_start_latch = self.canonical_latch(start_latch)
            start_nodes = [
                node
                for node in self.idx_to_node
                if node[0] == sh_str and node[1] == canon_start_latch
            ]
        else:
            start_nodes = [node for node in self.idx_to_node if node[0] == sh_str]
        if not start_nodes:
            return None

        import heapq

        step_cap = 48 if max_steps is None else max(1, int(max_steps))
        if remaining_ticks is not None and remaining_ticks > 0:
            step_cap = min(step_cap, max(1, int(remaining_ticks) - 2))

        best_val = -1e18
        best_res: Optional[Tuple[str, List[ActionKey]]] = None
        for u_start in start_nodes:
            dist: Dict[Tuple[str, str], float] = {u_start: 0.0}
            hops: Dict[Tuple[str, str], int] = {u_start: 0}
            parent: Dict[Tuple[str, str], Tuple[Tuple[str, str], ActionKey]] = {}
            pq: List[Tuple[float, int, Tuple[str, str]]] = [(0.0, 0, u_start)]

            while pq:
                d_u, h_u, cur_node = heapq.heappop(pq)
                if d_u > dist.get(cur_node, 1e18) + 1e-12:
                    continue
                if cur_node[0] != sh_str and cur_node[0] in frontier_scores:
                    if h_u > 0 and self.is_timer_phase_feasible(h_u, remaining_ticks=remaining_ticks):
                        latch_bonus = 0.25 if u_start[1] != cur_node[1] else 0.0
                        val = float(frontier_scores[cur_node[0]]) - 0.18 * float(h_u) + latch_bonus
                        if val > best_val:
                            # Reconstruct optimal min-plus action sequence
                            seq: List[ActionKey] = []
                            walk = cur_node
                            while walk in parent:
                                prev_n, act_k = parent[walk]
                                seq.append(act_k)
                                walk = prev_n
                            seq.reverse()
                            if seq:
                                best_val = val
                                best_res = (cur_node[0], seq)
                if h_u >= step_cap:
                    continue
                for nxt_node, rule in self.out_rules_by_node.get(cur_node, {}).items():
                    nd = d_u + float(rule.cost)
                    nh = h_u + 1
                    if nd + 1e-12 < dist.get(nxt_node, 1e18):
                        dist[nxt_node] = nd
                        hops[nxt_node] = nh
                        parent[nxt_node] = (cur_node, rule.action_key)
                        heapq.heappush(pq, (nd, nh, nxt_node))
        return best_res

    def minimize_latch_fsa(
        self,
        *,
        in_place: bool = False,
        include_cost_in_alphabet: bool = True,
        initial_latch: Optional[str] = None,
        prune_unreachable: bool = False,
    ) -> Dict[str, Any]:
        """
        Minimizes the induced latch FSA `S_FSA` via Hopcroft / Moore partition refinement
        (`minimize_fsa_hopcroft`) with a product-automaton BFS equivalence certificate.

        Two latch states `l_a, l_b` are merged iff they:
          1. Have identical barrier-unlocking and conductance signatures (including
             single-latch variance and order-2 pairwise conjunction entries), and
          2. Exhibit bisimilar deterministic transitions on every observed
             `(state_hash_u, action_key, state_hash_v, cost)` event.

        This preserves exact tropical shortest-path distances `D^*` and unlocked barrier sets.
        When `in_place=True`, quotients `idx_to_node`, `rules`, `action_edges`, `latch_states`,
        and conductance tables directly and updates `self.latch_canonical_map`.
        """
        latch_set: Set[str] = set(self.latch_states)
        for _sh, latch_id in self.idx_to_node:
            latch_set.add(latch_id)
        all_latches = sorted(latch_set)

        orig_node_count = len(self.idx_to_node)
        orig_rule_count = len(self.rules)

        # Build Moore output signature per latch state
        state_outputs: Dict[str, Any] = {}
        for l_id in all_latches:
            unlocked = frozenset(self.get_unlocked_colors(l_id))
            cond_sig = tuple(
                sorted(
                    (int(c), round(float(val), 6))
                    for (lk, c), val in self.edge_conductance_table.items()
                    if lk == l_id
                )
            )
            obs_sig = tuple(
                sorted(
                    (int(c), frozenset(obs))
                    for (lk, c), obs in self.single_latch_observations.items()
                    if lk == l_id
                )
            )
            pair_sig = tuple(
                sorted(
                    ((sb if sa == l_id else sa), int(ec), round(float(val), 6))
                    for (sa, sb, ec), val in self.pairwise_latch_tensor.items()
                    if sa == l_id or sb == l_id
                )
            )
            state_outputs[l_id] = (unlocked, cond_sig, obs_sig, pair_sig)

        # Build deterministic transitions over (u_hash, action_key, v_hash, cost_sig)
        transitions: Dict[str, Dict[Any, str]] = {l_id: {} for l_id in all_latches}
        alphabet_set: Set[Any] = set()

        for ((u_hash, l_u), act_key), (v_hash, l_v) in self.action_edges.items():
            rule = self.rules.get(((u_hash, l_u), (v_hash, l_v)))
            cost_sig = (
                round(float(rule.cost), 6)
                if (include_cost_in_alphabet and rule is not None)
                else None
            )
            sym = (u_hash, act_key, v_hash, cost_sig)
            alphabet_set.add(sym)
            transitions.setdefault(l_u, {})[sym] = l_v

        for ((u_hash, l_u), (v_hash, l_v)), rule in self.rules.items():
            cost_sig = round(float(rule.cost), 6) if include_cost_in_alphabet else None
            sym = (u_hash, rule.action_key, v_hash, cost_sig)
            if sym not in transitions.setdefault(l_u, {}):
                alphabet_set.add(sym)
                transitions[l_u][sym] = l_v

        min_res = minimize_fsa_hopcroft(
            states=all_latches,
            alphabet=alphabet_set,
            transitions=transitions,
            initial_state=initial_latch,
            state_outputs=state_outputs,
            prune_unreachable=prune_unreachable,
            verify_equivalence=True,
        )
        state_map: Dict[str, str] = {str(k): str(v) for k, v in min_res["state_map"].items()}

        # Project nodes and rules through state_map to measure exact reduction
        proj_nodes_order: List[Tuple[str, str]] = []
        proj_node_to_idx: Dict[Tuple[str, str], int] = {}
        for sh, l_id in self.idx_to_node:
            if l_id not in state_map:
                continue
            p_node = (sh, state_map[l_id])
            if p_node not in proj_node_to_idx:
                proj_node_to_idx[p_node] = len(proj_nodes_order)
                proj_nodes_order.append(p_node)

        proj_rules: Dict[Tuple[Tuple[str, str], Tuple[str, str]], TropicalTransitionRule] = {}
        proj_out_rules: Dict[Tuple[str, str], Dict[Tuple[str, str], TropicalTransitionRule]] = {}
        for (u, v), rule in self.rules.items():
            if u[1] not in state_map or v[1] not in state_map:
                continue
            pu = (u[0], state_map[u[1]])
            pv = (v[0], state_map[v[1]])
            if pu == pv:
                continue
            existing = proj_rules.get((pu, pv))
            if existing is None or rule.cost < existing.cost:
                merged = TropicalTransitionRule(
                    source_node=pu,
                    target_node=pv,
                    action_key=rule.action_key,
                    cost=rule.cost,
                    observations=rule.observations if existing is None else existing.observations + rule.observations,
                    eta_nonlocal=max(rule.eta_nonlocal, existing.eta_nonlocal if existing is not None else 0.0),
                    trigger_colors=rule.trigger_colors,
                    toggled_colors=rule.toggled_colors,
                    d4_sprite_tuple=rule.d4_sprite_tuple,
                )
                proj_rules[(pu, pv)] = merged
                proj_out_rules.setdefault(pu, {})[pv] = merged
            else:
                existing.observations += rule.observations

        proj_action_edges: Dict[Tuple[Tuple[str, str], ActionKey], Tuple[str, str]] = {}
        for (u, act_key), v in self.action_edges.items():
            if u[1] not in state_map or v[1] not in state_map:
                continue
            pu = (u[0], state_map[u[1]])
            pv = (v[0], state_map[v[1]])
            proj_action_edges[(pu, act_key)] = pv

        min_node_count = len(proj_nodes_order)
        min_rule_count = len(proj_rules)
        report: Dict[str, Any] = {
            "original_latch_count": min_res["original_state_count"],
            "minimized_latch_count": min_res["minimized_state_count"],
            "latch_reduction_ratio": min_res["state_reduction_ratio"],
            "original_node_count": orig_node_count,
            "minimized_node_count": min_node_count,
            "node_reduction_ratio": (
                float(orig_node_count - min_node_count) / float(orig_node_count)
                if orig_node_count > 0
                else 0.0
            ),
            "original_rule_count": orig_rule_count,
            "minimized_rule_count": min_rule_count,
            "rule_reduction_ratio": (
                float(orig_rule_count - min_rule_count) / float(orig_rule_count)
                if orig_rule_count > 0
                else 0.0
            ),
            "state_map": state_map,
            "equivalence_classes": min_res["equivalence_classes"],
            "certificate": min_res["certificate"],
            "applied_in_place": bool(in_place),
        }

        if in_place:
            self.idx_to_node = proj_nodes_order
            self.node_to_idx = proj_node_to_idx
            self.rules = proj_rules
            self.out_rules_by_node = proj_out_rules
            self.action_edges = proj_action_edges
            self.latch_states = set(min_res["states"])

            new_unlocked: Dict[str, Set[int]] = {}
            for l_id, cols in self.unlocked_colors_by_latch.items():
                if l_id in state_map:
                    new_unlocked.setdefault(state_map[l_id], set()).update(cols)
            self.unlocked_colors_by_latch = new_unlocked

            new_cond: Dict[Tuple[str, int], float] = {}
            for (l_id, c), val in self.edge_conductance_table.items():
                if l_id in state_map:
                    new_cond[(state_map[l_id], c)] = val
            self.edge_conductance_table = new_cond

            new_obs: Dict[Tuple[str, int], Set[float]] = {}
            for (l_id, c), obs in self.single_latch_observations.items():
                if l_id in state_map:
                    new_obs.setdefault((state_map[l_id], c), set()).update(obs)
            self.single_latch_observations = new_obs

            new_pair: Dict[Tuple[str, str, int], float] = {}
            for (sa, sb, ec), val in self.pairwise_latch_tensor.items():
                if sa in state_map and sb in state_map:
                    new_pair[(state_map[sa], state_map[sb], ec)] = val
            self.pairwise_latch_tensor = new_pair

            for entry in self.d4_latch_homomorphism_table.values():
                tl = entry.get("target_latch")
                if isinstance(tl, str) and tl in state_map:
                    entry["target_latch"] = state_map[tl]

            # Compose canonical map transitively if minimized multiple times
            updated_map = {k: state_map.get(v, v) for k, v in self.latch_canonical_map.items()}
            updated_map.update(state_map)
            self.latch_canonical_map = updated_map
            self._dirty = True
            self._closure_dist = None
            self._closure_routing = None

        self._last_fsa_minimization_stats = report
        return report
