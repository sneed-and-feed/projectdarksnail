"""
darksnail/arc3_external_baselines.py: Strictly Zero-Leakage, Domain-Agnostic
External Baseline Agents for ARC-AGI-3.

Implements six canonical external baselines for objective CPU benchmarking
against `DarkSnailArc3Agent`, with ZERO DarkSnail solver imports, ZERO game-ID
branching, ZERO `metadata.json` inspection, and ZERO `env._game` cloning:

  1. `SDKRandomAgent` (`sdk_random`):
     Exact replica of `arcprize/ARC-AGI-3-Agents` (`agents/templates/random_agent.py`).
  2. `BlindCyclicProbeAgent` (`blind_cyclic_probe`):
     Zero-observation deterministic action cycling + stride-8 spatial lattice sweep,
     motivated by Liew Keong Han (arXiv:2605.25931).
  3. `FrontierBFSRawAgent` (`frontier_bfs_raw`):
     Domain-agnostic state-graph frontier BFS with raw blake2b frame hashing and
     `scipy.ndimage.label` 4-connected foreground component centroids for `ACTION6`.
  4. `RudakovGraphExploreAgent` (`rudakov_graph_explore`):
     Faithful CPU adaptation of Rudakov, Shock & Cowley (arXiv:2512.24156 /
     `dolphin-in-a-coma/arc-agi-3-just-explore`): domain-agnostic HUD/monotonic-pixel
     masking + visual salience action grouping + shortest-path frontier routing.
  5. `TabularUCBExplorationAgent` (`tabular_ucb_exploration`):
     Online count-based intrinsic RL (Strehl & Littman 2008 / Bellemare et al. 2016)
     with `r_int(s') = 1 / sqrt(N(s'))` and UCB action selection over component centroids.
  6. `EmpiricalDynaUCTAgent` (`empirical_dyna_uct`):
     Zero-leakage learned-model UCT/MCTS (Kocsis & Szepesvari 2006 / Dyna) running
     rollouts strictly inside the empirically observed transition graph (never clones
     the simulator).
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections import deque
import hashlib
import math
import time
from typing import Any, Deque, Dict, List, Optional, Sequence, Set, Tuple

import numpy as np
from scipy.ndimage import find_objects as ndimage_find_objects
from scipy.ndimage import label as ndimage_label

try:
    from arcengine import GameAction, GameState
except ImportError:  # pragma: no cover - runtime checked by runner
    GameAction = None  # type: ignore[assignment]
    GameState = None  # type: ignore[assignment]


ActionSpec = Tuple[int, Optional[Tuple[int, int]]]
_FOUR_CONN = np.array([[0, 1, 0], [1, 1, 1], [0, 1, 0]], dtype=np.int8)


def frame_to_2d_uint8(obs: Any) -> np.ndarray:
    """Extracts the latest 2D (H, W) uint8 frame from an `arcengine` observation."""
    frames = getattr(obs, "frame", None)
    if frames is None or len(frames) == 0:
        return np.zeros((64, 64), dtype=np.uint8)
    arr = np.asarray(frames[-1])
    if arr.ndim == 3:
        arr = arr[-1]
    if arr.ndim != 2:
        arr = np.atleast_2d(arr)
    return np.ascontiguousarray(arr, dtype=np.uint8)


def blake2b_frame(grid: np.ndarray) -> str:
    """Fast 128-bit BLAKE2b digest of a 2D uint8 grid."""
    buf = np.ascontiguousarray(grid, dtype=np.uint8).tobytes()
    return hashlib.blake2b(buf, digest_size=16).hexdigest()


def is_win_state(obs: Any) -> bool:
    state = getattr(obs, "state", None)
    if GameState is not None and state == GameState.WIN:
        return True
    return str(state) in ("GameState.WIN", "WIN")


def needs_reset_state(obs: Any) -> bool:
    state = getattr(obs, "state", None)
    if GameState is not None and state in (GameState.NOT_PLAYED, GameState.GAME_OVER):
        return True
    return str(state) in (
        "GameState.NOT_PLAYED",
        "NOT_PLAYED",
        "GameState.GAME_OVER",
        "GAME_OVER",
    )


def legal_nonreset_actions(obs: Any, include_undo: bool = True) -> List[int]:
    """Returns sorted legal action IDs from `obs.available_actions` (excluding RESET=0)."""
    raw = getattr(obs, "available_actions", None)
    if not raw:
        raw = [1, 2, 3, 4, 5, 6]
    excluded = {0} if include_undo else {0, 7}
    legal = sorted({int(a) for a in raw if int(a) not in excluded})
    if not legal:
        legal = [1, 2, 3, 4, 5, 6]
    return legal


def extract_cc_click_candidates(
    grid: np.ndarray,
    ignore_mask: Optional[np.ndarray] = None,
    max_candidates: int = 32,
    salience_order: bool = False,
) -> List[Tuple[int, int]]:
    """
    Domain-agnostic visual click proposal set using `scipy.ndimage.label`
    (4-connected foreground components per non-background color).

    Each component yields an interior pixel `(x, y)` nearest to its centroid
    (guaranteeing clicks land on the component even for non-convex shapes).
    When `salience_order=True`, prioritizes rarer colors and more compact
    components (matching Rudakov et al., arXiv:2512.24156).
    """
    h, w = grid.shape
    if ignore_mask is not None and ignore_mask.shape == grid.shape:
        valid = ~ignore_mask
    else:
        valid = np.ones((h, w), dtype=bool)

    valid_vals = grid[valid]
    if valid_vals.size == 0:
        return [(w // 2, h // 2)]

    counts = np.bincount(valid_vals.ravel(), minlength=16)
    bg_color = int(np.argmax(counts))

    # Candidate records: (x, y, area, color_count, color_id)
    records: List[Tuple[int, int, int, int, int]] = []
    present_colors = np.nonzero(counts > 0)[0]

    for c_idx in present_colors:
        c = int(c_idx)
        if c == bg_color:
            continue
        color_mask = (grid == c) & valid
        labeled, n_comp = ndimage_label(color_mask, structure=_FOUR_CONN)
        color_total = int(counts[c])
        slices = ndimage_find_objects(labeled)
        for comp_id, sl in enumerate(slices, start=1):
            if sl is None:
                continue
            sl_y, sl_x = sl
            sub = labeled[sl_y, sl_x]
            ly, lx = np.nonzero(sub == comp_id)
            area = int(ly.size)
            if area == 0:
                continue
            ys = ly + int(sl_y.start)
            xs = lx + int(sl_x.start)
            cy = float(ys.mean())
            cx = float(xs.mean())
            # Pick the interior component pixel nearest to centroid
            d2 = (ys.astype(np.float64) - cy) ** 2 + (xs.astype(np.float64) - cx) ** 2
            best_i = int(np.argmin(d2))
            px, py = int(xs[best_i]), int(ys[best_i])
            records.append((px, py, area, color_total, c))

    if not records:
        return [(w // 2, h // 2)]

    if salience_order:
        # Stratified round-robin across foreground colors (Rudakov et al. priority action
        # grouping): ensures no single color with many tiny specks can crowd out larger
        # interactive tiles of other colors, while still visiting rare/salient objects early.
        by_color: Dict[Tuple[int, int], List[Tuple[int, int, int, int, int]]] = {}
        for rec in records:
            key = (rec[3], rec[4])
            by_color.setdefault(key, []).append(rec)
        # Within each color bucket, prefer interactive tile sizes (>= 4 px) by area desc, then spatial order
        for key in by_color:
            by_color[key].sort(key=lambda r: (r[2] < 4, -min(r[2], 256), r[1], r[0]))
        ordered_buckets = [by_color[k] for k in sorted(by_color.keys())]
        interleaved: List[Tuple[int, int, int, int, int]] = []
        idx = 0
        while len(interleaved) < max_candidates:
            added = False
            for bucket in ordered_buckets:
                if idx < len(bucket):
                    interleaved.append(bucket[idx])
                    added = True
                    if len(interleaved) >= max_candidates:
                        break
            if not added:
                break
            idx += 1
        records = interleaved
    else:
        # Canonical deterministic spatial order, capping noisy excess by preferring larger components first
        if len(records) > max_candidates:
            records.sort(key=lambda r: (-r[2], r[1], r[0]))
            records = records[:max_candidates]
            records.sort(key=lambda r: (r[1], r[0]))
        else:
            records.sort(key=lambda r: (r[1], r[0]))

    coords: List[Tuple[int, int]] = []
    seen: Set[Tuple[int, int]] = set()
    for px, py, _, _, _ in records:
        pt = (px, py)
        if pt not in seen:
            seen.add(pt)
            coords.append(pt)
            if len(coords) >= max_candidates:
                break
    return coords


def enumerate_state_actions(
    obs: Any,
    grid: np.ndarray,
    include_undo: bool = True,
    ignore_mask: Optional[np.ndarray] = None,
    max_click_candidates: int = 32,
    salience_order: bool = False,
) -> List[ActionSpec]:
    """Enumerates legal discrete ActionSpecs for the current observation."""
    legal = legal_nonreset_actions(obs, include_undo=include_undo)
    specs: List[ActionSpec] = []
    undo_specs: List[ActionSpec] = []
    for a in legal:
        if a == 6:
            clicks = extract_cc_click_candidates(
                grid,
                ignore_mask=ignore_mask,
                max_candidates=max_click_candidates,
                salience_order=salience_order,
            )
            for xy in clicks:
                specs.append((6, xy))
        elif a == 7:
            undo_specs.append((7, None))
        else:
            specs.append((a, None))
    # Keep ACTION7 (Undo) after forward actions so forward exploration happens first
    specs.extend(undo_specs)
    return specs


class BaseArc3ExternalAgent(ABC):
    """Abstract base interface for strictly zero-leakage ARC-AGI-3 external baselines."""

    name: str = "base"
    citation: str = ""
    category: str = ""
    uses_visual_centroids: bool = False

    def __init__(self, include_undo: bool = True) -> None:
        self.include_undo = bool(include_undo)
        self.rng = np.random.Generator(np.random.PCG64(0))
        self.unique_states_seen: Set[str] = set()

    def reset_episode(self, seed: int = 0) -> None:
        """Resets all per-game internal memory with a dedicated local RNG."""
        self.rng = np.random.Generator(np.random.PCG64(int(seed)))
        self.unique_states_seen = set()

    @abstractmethod
    def choose_action(self, obs: Any) -> ActionSpec:
        """Selects the next `(action_id, optional_(x, y))` strictly from `obs`."""

    def on_transition(
        self,
        prev_obs: Any,
        action: ActionSpec,
        next_obs: Any,
        level_advanced: bool,
        died: bool,
    ) -> None:
        """Optional hook called after `env.step(...)`."""
        return None

    def diagnostics(self) -> Dict[str, Any]:
        return {
            "unique_states_visited": len(self.unique_states_seen),
        }


# ---------------------------------------------------------------------------
# Baseline 1: Official ARC-AGI-3-Agents Random Template Replica
# ---------------------------------------------------------------------------


class SDKRandomAgent(BaseArc3ExternalAgent):
    """
    Exact replica of `arcprize/ARC-AGI-3-Agents` (`agents/templates/random_agent.py`):
    uniformly selects over legal non-reset actions, sampling uniform `(x, y)` in
    `[0, W-1] x [0, H-1]` for `ACTION6`.
    """

    name = "sdk_random"
    citation = "ARC Prize Foundation, arcprize/ARC-AGI-3-Agents (agents/templates/random_agent.py, 2026)"
    category = "random_baseline"
    uses_visual_centroids = False

    def choose_action(self, obs: Any) -> ActionSpec:
        grid = frame_to_2d_uint8(obs)
        self.unique_states_seen.add(blake2b_frame(grid))
        legal = legal_nonreset_actions(obs, include_undo=self.include_undo)
        act_id = int(legal[int(self.rng.integers(0, len(legal)))])
        if act_id == 6:
            h, w = grid.shape
            rx = int(self.rng.integers(0, w))
            ry = int(self.rng.integers(0, h))
            return (6, (rx, ry))
        return (act_id, None)


# ---------------------------------------------------------------------------
# Baseline 2: Blind Cyclic Probe (Liew Keong Han, arXiv:2605.25931)
# ---------------------------------------------------------------------------


class BlindCyclicProbeAgent(BaseArc3ExternalAgent):
    """
    Zero-observation probing baseline motivated by Liew Keong Han (arXiv:2605.25931):
    never inspects pixel values of `obs.frame`. Deterministically cycles simple
    actions (single + 2-step repeats) interleaved with a center-out stride-8
    spatial lattice over the 64x64 grid when `ACTION6` is legal.
    """

    name = "blind_cyclic_probe"
    citation = "Liew Keong Han, arXiv:2605.25931 (May 2026) — blind probing reachability floor"
    category = "blind_probing"
    uses_visual_centroids = False

    def __init__(self, include_undo: bool = True, stride: int = 8) -> None:
        super().__init__(include_undo=include_undo)
        self.stride = max(4, int(stride))
        self._lattice: List[Tuple[int, int]] = self._build_center_out_lattice(64, 64, self.stride)
        self._step_idx: int = 0
        self._click_idx: int = 0
        self._simple_idx: int = 0

    @staticmethod
    def _build_center_out_lattice(h: int, w: int, stride: int) -> List[Tuple[int, int]]:
        pts: List[Tuple[int, int]] = []
        offset = stride // 2
        for y in range(offset, h, stride):
            for x in range(offset, w, stride):
                pts.append((x, y))
        cx, cy = (w - 1) / 2.0, (h - 1) / 2.0
        pts.sort(key=lambda p: ((p[0] - cx) ** 2 + (p[1] - cy) ** 2, p[1], p[0]))
        return pts

    def reset_episode(self, seed: int = 0) -> None:
        super().reset_episode(seed)
        self._step_idx = 0
        self._click_idx = 0
        self._simple_idx = 0

    def choose_action(self, obs: Any) -> ActionSpec:
        # Strictly zero-observation: only reads legal action IDs, never obs.frame pixels
        legal = legal_nonreset_actions(obs, include_undo=self.include_undo)
        simple = [a for a in legal if a not in (6, 7)]
        has_click = 6 in legal

        self._step_idx += 1
        if has_click and (not simple or (self._step_idx % 2 == 0)):
            pt = self._lattice[self._click_idx % len(self._lattice)]
            self._click_idx += 1
            return (6, pt)

        if simple:
            # Deterministic schedule: 1-step cycle, then 2-step directional sweeps
            phase = self._simple_idx // len(simple)
            idx = self._simple_idx % len(simple)
            if phase % 3 == 0:
                act_id = simple[idx]
            else:
                act_id = simple[(self._simple_idx // 2) % len(simple)]
            self._simple_idx += 1
            return (int(act_id), None)

        return (int(legal[0]), None)

    def on_transition(
        self,
        prev_obs: Any,
        action: ActionSpec,
        next_obs: Any,
        level_advanced: bool,
        died: bool,
    ) -> None:
        if level_advanced:
            self._step_idx = 0
            self._click_idx = 0
            self._simple_idx = 0


# ---------------------------------------------------------------------------
# Baseline 3: Vanilla Frontier BFS over Raw Frames + CC Centroids
# ---------------------------------------------------------------------------


class FrontierBFSRawAgent(BaseArc3ExternalAgent):
    """
    Domain-agnostic directed state-graph Frontier BFS over raw `blake2b` frame
    hashes with `scipy.ndimage.label` 4-connected foreground centroids for `ACTION6`.
    """

    name = "frontier_bfs_raw"
    citation = "Standard deterministic state-space frontier BFS + scipy.ndimage.label centroids"
    category = "graph_search_raw"
    uses_visual_centroids = True

    def __init__(
        self,
        include_undo: bool = True,
        max_click_candidates: int = 32,
        max_bfs_nodes: int = 2000,
    ) -> None:
        super().__init__(include_undo=include_undo)
        self.max_click_candidates = int(max_click_candidates)
        self.max_bfs_nodes = int(max_bfs_nodes)
        self._reset_level_graph()

    def _reset_level_graph(self) -> None:
        self._untried: Dict[str, Deque[ActionSpec]] = {}
        self._adj: Dict[str, Dict[ActionSpec, str]] = {}
        self._lethal: Dict[str, Set[ActionSpec]] = {}
        self._edge_visits: Dict[Tuple[str, ActionSpec], int] = {}
        self._plan: Deque[Tuple[ActionSpec, Optional[str]]] = deque()
        self._expected_next: Optional[str] = None
        self._steps_since_reset: int = 0
        self._steps_without_new_state: int = 0

    def reset_episode(self, seed: int = 0) -> None:
        super().reset_episode(seed)
        self._reset_level_graph()

    def _state_hash(self, grid: np.ndarray) -> str:
        return blake2b_frame(grid)

    def _ensure_state(self, s: str, obs: Any, grid: np.ndarray) -> None:
        self.unique_states_seen.add(s)
        if s not in self._untried:
            specs = enumerate_state_actions(
                obs,
                grid,
                include_undo=self.include_undo,
                max_click_candidates=self.max_click_candidates,
                salience_order=False,
            )
            self._untried[s] = deque(specs)
            self._adj.setdefault(s, {})
            self._steps_without_new_state = 0
        else:
            self._steps_without_new_state += 1

    def _bfs_to_frontier(self, start: str) -> Optional[List[Tuple[ActionSpec, Optional[str]]]]:
        visited: Set[str] = {start}
        parent: Dict[str, Tuple[str, ActionSpec]] = {}
        q: Deque[str] = deque([start])
        expanded = 0

        while q and expanded < self.max_bfs_nodes:
            u = q.popleft()
            expanded += 1
            if u != start and self._untried.get(u):
                path: List[Tuple[ActionSpec, Optional[str]]] = []
                cur = u
                while cur != start:
                    prev_u, act = parent[cur]
                    path.append((act, cur))
                    cur = prev_u
                path.reverse()
                return path
            lethal_u = self._lethal.get(u, set())
            for act, v in self._adj.get(u, {}).items():
                if act in lethal_u or v == u or v in visited:
                    continue
                visited.add(v)
                parent[v] = (u, act)
                q.append(v)
        return None

    def choose_action(self, obs: Any) -> ActionSpec:
        grid = frame_to_2d_uint8(obs)
        s = self._state_hash(grid)
        self._ensure_state(s, obs, grid)
        self._steps_since_reset += 1

        # Follow active shortest-path plan if still on expected node
        if self._plan:
            act, expected_next = self._plan[0]
            if act not in self._lethal.get(s, set()):
                self._plan.popleft()
                self._expected_next = expected_next
                self._edge_visits[(s, act)] = self._edge_visits.get((s, act), 0) + 1
                return act
            self._plan.clear()
        self._expected_next = None

        # Pop untried action at current state
        untried_s = self._untried[s]
        lethal_s = self._lethal.get(s, set())
        while untried_s:
            act = untried_s.popleft()
            if act not in lethal_s:
                self._edge_visits[(s, act)] = self._edge_visits.get((s, act), 0) + 1
                return act

        # BFS to nearest reachable frontier state
        path = self._bfs_to_frontier(s)
        if path:
            self._plan = deque(path)
            act, expected_next = self._plan.popleft()
            self._expected_next = expected_next
            self._edge_visits[(s, act)] = self._edge_visits.get((s, act), 0) + 1
            return act

        # Fallback: least-visited non-lethal non-self-loop edge, else least-visited legal action
        # (Manual RESET while NOT_FINISHED is forbidden so agents cannot trigger arcengine full_reset)
        non_noop_edges = [
            act
            for act, v in self._adj.get(s, {}).items()
            if v != s and act not in lethal_s
        ]
        if non_noop_edges:
            non_noop_edges.sort(key=lambda a: (self._edge_visits.get((s, a), 0), a[0]))
            act = non_noop_edges[0]
            self._edge_visits[(s, act)] = self._edge_visits.get((s, act), 0) + 1
            return act

        specs = enumerate_state_actions(
            obs,
            grid,
            include_undo=self.include_undo,
            max_click_candidates=self.max_click_candidates,
        )
        act = specs[int(self.rng.integers(0, len(specs)))]
        self._edge_visits[(s, act)] = self._edge_visits.get((s, act), 0) + 1
        return act

    def on_transition(
        self,
        prev_obs: Any,
        action: ActionSpec,
        next_obs: Any,
        level_advanced: bool,
        died: bool,
    ) -> None:
        if level_advanced:
            self._reset_level_graph()
            return
        if action[0] == 0:
            self._plan.clear()
            self._expected_next = None
            return
        prev_s = self._state_hash(frame_to_2d_uint8(prev_obs))
        if died:
            self._lethal.setdefault(prev_s, set()).add(action)
            self._plan.clear()
            self._expected_next = None
            return
        next_s = self._state_hash(frame_to_2d_uint8(next_obs))
        self._adj.setdefault(prev_s, {})[action] = next_s
        if self._expected_next is not None and next_s != self._expected_next:
            self._plan.clear()
        self._expected_next = None


# ---------------------------------------------------------------------------
# Baseline 4: Rudakov et al. Graph-Based Exploration (arXiv:2512.24156)
# ---------------------------------------------------------------------------


class RudakovGraphExploreAgent(BaseArc3ExternalAgent):
    """
    Faithful CPU adaptation of Rudakov, Shock & Cowley (arXiv:2512.24156 /
    `github.com/dolphin-in-a-coma/arc-agi-3-just-explore`):
      1. Domain-agnostic status-bar / monotonic-tick pixel masking (prevents
         countdown bars/clocks from aliasing wall bumps into infinite graphs).
      2. Vision-based component segmentation (`scipy.ndimage.label`) + priority-based
         action grouping by visual salience (rare-color compact objects & productive
         actions first).
      3. Directed state-transition graph with shortest-path routing to the highest-
         priority untried `(state, action)` frontier pair.
    """

    name = "rudakov_graph_explore"
    citation = "Rudakov, Shock & Cowley, arXiv:2512.24156 (Dec 2025) / arc-agi-3-just-explore"
    category = "graph_exploration_salience"
    uses_visual_centroids = True

    def __init__(
        self,
        include_undo: bool = True,
        max_click_candidates: int = 48,
        max_bfs_nodes: int = 2500,
    ) -> None:
        super().__init__(include_undo=include_undo)
        self.max_click_candidates = int(max_click_candidates)
        self.max_bfs_nodes = int(max_bfs_nodes)
        self._reset_level_state(clear_action_priors=True)

    def _reset_level_state(self, clear_action_priors: bool = False) -> None:
        self._status_mask: Optional[np.ndarray] = None
        self._pixel_change_counts: Optional[np.ndarray] = None
        self._border_change_counts: Optional[np.ndarray] = None
        self._level_steps: int = 0
        self._untried: Dict[str, List[Tuple[float, ActionSpec]]] = {}
        self._adj: Dict[str, Dict[ActionSpec, str]] = {}
        self._lethal: Dict[str, Set[ActionSpec]] = {}
        self._edge_visits: Dict[Tuple[str, ActionSpec], int] = {}
        self._plan: Deque[Tuple[ActionSpec, str]] = deque()
        self._expected_next: Optional[str] = None
        self._steps_since_reset: int = 0
        if clear_action_priors:
            self._action_delta_sum: Dict[int, float] = {}
            self._action_trials: Dict[int, int] = {}
        self._click_delta_sum: Dict[Tuple[int, int], float] = {}
        self._click_trials: Dict[Tuple[int, int], int] = {}

    def reset_episode(self, seed: int = 0) -> None:
        super().reset_episode(seed)
        self._reset_level_state(clear_action_priors=True)

    def _masked_grid(self, grid: np.ndarray) -> np.ndarray:
        if self._status_mask is None or not self._status_mask.any():
            return grid
        masked = grid.copy()
        valid_vals = grid[~self._status_mask]
        bg = int(np.bincount(valid_vals.ravel(), minlength=16).argmax()) if valid_vals.size else 0
        masked[self._status_mask] = bg
        return masked

    def _state_hash(self, grid: np.ndarray) -> str:
        return blake2b_frame(self._masked_grid(grid))

    def _action_priority(self, spec: ActionSpec, rank_idx: int) -> float:
        act_id, xy = spec
        if act_id == 7:
            return 100.0 + float(rank_idx)
        if act_id == 6 and xy is not None:
            c_trials = self._click_trials.get(xy, 0)
            c_mean = self._click_delta_sum.get(xy, 0.0) / float(max(1, c_trials))
            if c_trials >= 1 and c_mean > 0.5:
                # Proven interactive region -> prioritize ahead of untested/inert regions
                return -2.0 + float(rank_idx) * 0.05
            if c_trials >= 2 and c_mean < 0.05:
                # Proven inert decorative region -> demote behind untested regions
                return 20.0 + float(rank_idx) * 0.25
            return float(rank_idx) * 0.25
        trials = self._action_trials.get(act_id, 0)
        mean_delta = self._action_delta_sum.get(act_id, 0.0) / float(max(1, trials))
        effectiveness_bonus = (
            -1.5
            if (trials >= 2 and mean_delta > 0.5)
            else (2.5 if trials >= 4 and mean_delta < 0.05 else 0.0)
        )
        return float(rank_idx) * 0.25 + effectiveness_bonus

    def _ensure_state(self, s: str, obs: Any, grid: np.ndarray) -> None:
        self.unique_states_seen.add(s)
        if s not in self._untried:
            specs = enumerate_state_actions(
                obs,
                grid,
                include_undo=self.include_undo,
                ignore_mask=self._status_mask,
                max_click_candidates=self.max_click_candidates,
                salience_order=True,
            )
            scored = [(self._action_priority(sp, i), sp) for i, sp in enumerate(specs)]
            scored.sort(key=lambda x: x[0])
            self._untried[s] = scored
            self._adj.setdefault(s, {})

    def _update_status_mask(self, prev_grid: np.ndarray, next_grid: np.ndarray) -> bool:
        h, w = prev_grid.shape
        if self._status_mask is None or self._status_mask.shape != (h, w):
            self._status_mask = np.zeros((h, w), dtype=bool)
            self._pixel_change_counts = np.zeros((h, w), dtype=np.int32)
            self._border_change_counts = np.zeros((h, w), dtype=np.int32)

        assert self._pixel_change_counts is not None
        assert self._border_change_counts is not None
        diff = prev_grid != next_grid
        self._level_steps += 1
        if not diff.any():
            return False

        self._pixel_change_counts += diff.astype(np.int32)

        # Border strip heuristic (outer 4-pixel HUD margin, standard in Rudakov et al.)
        border = np.zeros((h, w), dtype=bool)
        border[:4, :] = True
        border[-4:, :] = True
        border[:, :4] = True
        border[:, -4:] = True
        self._border_change_counts += (diff & border).astype(np.int32)

        changed_now = False
        if self._level_steps >= 6:
            # Pixels mutating on >= 75% of all steps regardless of action are exogenous clocks/bars
            high_freq = (self._pixel_change_counts >= int(math.ceil(0.75 * self._level_steps))) & (
                ~self._status_mask
            )
            # Only mask compact exogenous regions (<= 256 px total) so full-screen scrolls aren't masked
            if high_freq.any() and int((self._status_mask | high_freq).sum()) <= 256:
                self._status_mask |= high_freq
                changed_now = True

        # Border HUD bar pixels changing repeatedly (>= 4 times in border strip with small area)
        if self._level_steps >= 5:
            border_hud = (self._border_change_counts >= 4) & (~self._status_mask)
            if border_hud.any() and int((self._status_mask | border_hud).sum()) <= 256:
                self._status_mask |= border_hud
                changed_now = True

        return changed_now

    def _find_best_frontier_path(self, start: str) -> Optional[List[Tuple[ActionSpec, str]]]:
        visited: Set[str] = {start}
        parent: Dict[str, Tuple[str, ActionSpec]] = {}
        dist: Dict[str, int] = {start: 0}
        q: Deque[str] = deque([start])

        best_node: Optional[str] = None
        best_cost = float("inf")
        expanded = 0

        while q and expanded < self.max_bfs_nodes:
            u = q.popleft()
            expanded += 1
            du = dist[u]
            if du >= best_cost:
                continue
            untried_u = self._untried.get(u)
            if u != start and untried_u:
                # Combined shortest-path + salience priority cost
                cand_cost = float(du) + 0.15 * float(untried_u[0][0])
                if cand_cost < best_cost:
                    best_cost = cand_cost
                    best_node = u
            lethal_u = self._lethal.get(u, set())
            for act, v in self._adj.get(u, {}).items():
                if act in lethal_u or v == u or v in visited:
                    continue
                visited.add(v)
                dist[v] = du + 1
                parent[v] = (u, act)
                q.append(v)

        if best_node is None:
            return None
        path: List[Tuple[ActionSpec, str]] = []
        cur = best_node
        while cur != start:
            prev_u, act = parent[cur]
            path.append((act, cur))
            cur = prev_u
        path.reverse()
        return path

    def choose_action(self, obs: Any) -> ActionSpec:
        grid = frame_to_2d_uint8(obs)
        s = self._state_hash(grid)
        self._ensure_state(s, obs, grid)
        self._steps_since_reset += 1

        if self._plan:
            act, expected_next = self._plan[0]
            if act not in self._lethal.get(s, set()):
                self._plan.popleft()
                self._expected_next = expected_next
                self._edge_visits[(s, act)] = self._edge_visits.get((s, act), 0) + 1
                return act
            self._plan.clear()
        self._expected_next = None

        untried_s = self._untried[s]
        lethal_s = self._lethal.get(s, set())
        while untried_s:
            _, act = untried_s.pop(0)
            if act not in lethal_s:
                self._edge_visits[(s, act)] = self._edge_visits.get((s, act), 0) + 1
                return act

        path = self._find_best_frontier_path(s)
        if path:
            self._plan = deque(path)
            act, expected_next = self._plan.popleft()
            self._expected_next = expected_next
            self._edge_visits[(s, act)] = self._edge_visits.get((s, act), 0) + 1
            return act

        non_noop = [
            act for act, v in self._adj.get(s, {}).items() if v != s and act not in lethal_s
        ]
        if non_noop:
            non_noop.sort(key=lambda a: (self._edge_visits.get((s, a), 0), a[0]))
            act = non_noop[0]
            self._edge_visits[(s, act)] = self._edge_visits.get((s, act), 0) + 1
            return act

        specs = enumerate_state_actions(
            obs,
            grid,
            include_undo=self.include_undo,
            ignore_mask=self._status_mask,
            max_click_candidates=self.max_click_candidates,
            salience_order=True,
        )
        act = specs[int(self.rng.integers(0, len(specs)))]
        self._edge_visits[(s, act)] = self._edge_visits.get((s, act), 0) + 1
        return act

    def on_transition(
        self,
        prev_obs: Any,
        action: ActionSpec,
        next_obs: Any,
        level_advanced: bool,
        died: bool,
    ) -> None:
        if level_advanced:
            self._reset_level_state(clear_action_priors=False)
            return
        if action[0] == 0:
            self._plan.clear()
            self._expected_next = None
            return

        prev_grid = frame_to_2d_uint8(prev_obs)
        next_grid = frame_to_2d_uint8(next_obs)
        mask_updated = self._update_status_mask(prev_grid, next_grid)

        prev_masked = self._masked_grid(prev_grid)
        next_masked = self._masked_grid(next_grid)
        delta_px = float(np.sum(prev_masked != next_masked))
        act_id, xy = action
        self._action_trials[act_id] = self._action_trials.get(act_id, 0) + 1
        self._action_delta_sum[act_id] = self._action_delta_sum.get(act_id, 0.0) + delta_px
        if act_id == 6 and xy is not None:
            self._click_trials[xy] = self._click_trials.get(xy, 0) + 1
            self._click_delta_sum[xy] = self._click_delta_sum.get(xy, 0.0) + delta_px

        prev_s = blake2b_frame(prev_masked)
        if died:
            self._lethal.setdefault(prev_s, set()).add(action)
            self._plan.clear()
            self._expected_next = None
            return

        next_s = blake2b_frame(next_masked)
        if mask_updated:
            # Invalidate stale unmasked plan so routing uses newly masked equivalence classes
            self._plan.clear()
        self._adj.setdefault(prev_s, {})[action] = next_s
        if self._expected_next is not None and next_s != self._expected_next:
            self._plan.clear()
        self._expected_next = None

    def diagnostics(self) -> Dict[str, Any]:
        return {
            "unique_states_visited": len(self.unique_states_seen),
            "status_mask_pixels": int(self._status_mask.sum()) if self._status_mask is not None else 0,
        }


# ---------------------------------------------------------------------------
# Baseline 5: Count-Based Intrinsic RL / Tabular UCB (Strehl & Littman / Bellemare)
# ---------------------------------------------------------------------------


class TabularUCBExplorationAgent(BaseArc3ExternalAgent):
    """
    Canonical count-based intrinsic RL baseline (MBIE-EB / UCB-B: Strehl & Littman
    2008; Bellemare et al. 2016) over raw-frame states and `scipy.ndimage.label`
    foreground component centroids:
      - Intrinsic novelty reward: `r_int(s') = beta / sqrt(N(s'))`
      - Extrinsic reward: `+10.0` level advance, `-2.0` GAME_OVER, `-0.25` no-op
      - Online tabular Q-learning + 1-step predecessor backup sweep
      - UCB action selection: `argmax_a [ Q(s, a) + c * sqrt(ln(N(s)+1) / (N(s,a)+1)) ]`
    """

    name = "tabular_ucb_exploration"
    citation = "Strehl & Littman (JCSS 2008, MBIE-EB) / Bellemare et al. (NeurIPS 2016, count-based exploration)"
    category = "count_based_rl"
    uses_visual_centroids = True

    def __init__(
        self,
        include_undo: bool = True,
        max_click_candidates: int = 32,
        ucb_c: float = 1.4,
        alpha: float = 0.5,
        gamma: float = 0.9,
        beta_int: float = 1.0,
    ) -> None:
        super().__init__(include_undo=include_undo)
        self.max_click_candidates = int(max_click_candidates)
        self.ucb_c = float(ucb_c)
        self.alpha = float(alpha)
        self.gamma = float(gamma)
        self.beta_int = float(beta_int)
        self._reset_level_tables()

    def _reset_level_tables(self) -> None:
        self._n_state: Dict[str, int] = {}
        self._n_sa: Dict[Tuple[str, ActionSpec], int] = {}
        self._q_sa: Dict[Tuple[str, ActionSpec], float] = {}
        self._actions_cache: Dict[str, List[ActionSpec]] = {}
        self._preds: Dict[str, List[Tuple[str, ActionSpec, float]]] = {}

    def reset_episode(self, seed: int = 0) -> None:
        super().reset_episode(seed)
        self._reset_level_tables()

    def _get_actions(self, s: str, obs: Any, grid: np.ndarray) -> List[ActionSpec]:
        if s not in self._actions_cache:
            self._actions_cache[s] = enumerate_state_actions(
                obs,
                grid,
                include_undo=self.include_undo,
                max_click_candidates=self.max_click_candidates,
                salience_order=False,
            )
        return self._actions_cache[s]

    def _max_q(self, s: str) -> float:
        acts = self._actions_cache.get(s)
        if not acts:
            return 0.0
        return max(self._q_sa.get((s, a), 0.5) for a in acts)

    def choose_action(self, obs: Any) -> ActionSpec:
        grid = frame_to_2d_uint8(obs)
        s = blake2b_frame(grid)
        self.unique_states_seen.add(s)
        self._n_state[s] = self._n_state.get(s, 0) + 1
        ns = self._n_state[s]
        log_ns = math.log(float(ns) + 1.0)

        acts = self._get_actions(s, obs, grid)
        best_score = -float("inf")
        best_actions: List[ActionSpec] = []
        for a in acts:
            nsa = self._n_sa.get((s, a), 0)
            q_val = self._q_sa.get((s, a), 0.5)
            bonus = self.ucb_c * math.sqrt(log_ns / float(nsa + 1))
            # Untried actions receive explicit exploration priority above visited self-loops
            score = q_val + bonus + (1.0 if nsa == 0 else 0.0)
            if score > best_score + 1e-12:
                best_score = score
                best_actions = [a]
            elif abs(score - best_score) <= 1e-12:
                best_actions.append(a)

        chosen = best_actions[int(self.rng.integers(0, len(best_actions)))]
        self._n_sa[(s, chosen)] = self._n_sa.get((s, chosen), 0) + 1
        return chosen

    def on_transition(
        self,
        prev_obs: Any,
        action: ActionSpec,
        next_obs: Any,
        level_advanced: bool,
        died: bool,
    ) -> None:
        if level_advanced:
            self._reset_level_tables()
            return

        prev_s = blake2b_frame(frame_to_2d_uint8(prev_obs))
        if died:
            target = -2.0
            old_q = self._q_sa.get((prev_s, action), 0.0)
            self._q_sa[(prev_s, action)] = (1.0 - self.alpha) * old_q + self.alpha * target
            return

        next_grid = frame_to_2d_uint8(next_obs)
        next_s = blake2b_frame(next_grid)
        self._get_actions(next_s, next_obs, next_grid)
        n_next = self._n_state.get(next_s, 0) + 1

        if next_s == prev_s:
            reward = -0.25
        else:
            reward = self.beta_int / math.sqrt(float(n_next))

        target = reward + self.gamma * self._max_q(next_s)
        old_q = self._q_sa.get((prev_s, action), 0.5)
        self._q_sa[(prev_s, action)] = (1.0 - self.alpha) * old_q + self.alpha * target

        # Bounded 1-step predecessor backup sweep so novelty gradients propagate backward
        pred_list = self._preds.setdefault(next_s, [])
        if prev_s != next_s and len(pred_list) < 16:
            pred_list.append((prev_s, action, reward))
        for p_s, p_a, p_r in self._preds.get(prev_s, ()):
            p_target = p_r + self.gamma * self._max_q(prev_s)
            p_old = self._q_sa.get((p_s, p_a), 0.5)
            self._q_sa[(p_s, p_a)] = (1.0 - self.alpha) * p_old + self.alpha * p_target


# ---------------------------------------------------------------------------
# Baseline 6: Zero-Leakage Learned-Model Dyna-UCT / MCTS (Kocsis & Szepesvari 2006)
# ---------------------------------------------------------------------------


class EmpiricalDynaUCTAgent(BaseArc3ExternalAgent):
    """
    Zero-leakage learned-model UCT / MCTS baseline (Kocsis & Szepesvari, ECML 2006;
    Sutton 1991 Dyna): performs UCT tree rollouts STRICTLY inside the agent's
    empirically observed transition graph (NEVER clones `env._game`), using an
    optimistic frontier novelty value at unobserved `(state, action)` leaves.
    """

    name = "empirical_dyna_uct"
    citation = "Kocsis & Szepesvari (ECML 2006, UCT) + Sutton (1991, Dyna empirical model)"
    category = "learned_model_mcts"
    uses_visual_centroids = True

    def __init__(
        self,
        include_undo: bool = True,
        max_click_candidates: int = 32,
        n_rollouts: int = 48,
        max_depth: int = 10,
        uct_c: float = math.sqrt(2.0),
        gamma: float = 0.92,
    ) -> None:
        super().__init__(include_undo=include_undo)
        self.max_click_candidates = int(max_click_candidates)
        self.n_rollouts = int(n_rollouts)
        self.max_depth = int(max_depth)
        self.uct_c = float(uct_c)
        self.gamma = float(gamma)
        self._reset_model()

    def _reset_model(self) -> None:
        # Empirical model: model[s][a] = (next_s, died)
        self._model: Dict[str, Dict[ActionSpec, Tuple[str, bool]]] = {}
        self._actions_cache: Dict[str, List[ActionSpec]] = {}
        self._real_state_visits: Dict[str, int] = {}

    def reset_episode(self, seed: int = 0) -> None:
        super().reset_episode(seed)
        self._reset_model()

    def _get_actions(self, s: str, obs: Any, grid: np.ndarray) -> List[ActionSpec]:
        if s not in self._actions_cache:
            self._actions_cache[s] = enumerate_state_actions(
                obs,
                grid,
                include_undo=self.include_undo,
                max_click_candidates=self.max_click_candidates,
                salience_order=False,
            )
        return self._actions_cache[s]

    def choose_action(self, obs: Any) -> ActionSpec:
        grid = frame_to_2d_uint8(obs)
        root = blake2b_frame(grid)
        self.unique_states_seen.add(root)
        self._real_state_visits[root] = self._real_state_visits.get(root, 0) + 1
        root_acts = self._get_actions(root, obs, grid)

        # Run UCT rollouts purely over the learned empirical transition graph
        sim_n_state: Dict[str, int] = {}
        sim_n_sa: Dict[Tuple[str, ActionSpec], int] = {}
        sim_w_sa: Dict[Tuple[str, ActionSpec], float] = {}

        for _ in range(self.n_rollouts):
            cur = root
            path: List[Tuple[str, ActionSpec]] = []
            visited_in_rollout: Set[str] = {cur}
            leaf_val = 0.0

            for _depth in range(self.max_depth):
                acts = self._actions_cache.get(cur)
                if not acts:
                    leaf_val = 0.5 / math.sqrt(float(self._real_state_visits.get(cur, 0) + 1))
                    break

                ns = sim_n_state.get(cur, 0)
                log_ns = math.log(float(ns) + 1.0)
                known_cur = self._model.get(cur, {})

                best_uct = -float("inf")
                best_act = acts[0]
                for a in acts:
                    nsa = sim_n_sa.get((cur, a), 0)
                    if nsa == 0:
                        # Prioritize real-untried frontier edges slightly over already-known self-loops
                        is_known = a in known_cur
                        uct = 1e6 if not is_known else 1e5
                    else:
                        q_est = sim_w_sa[(cur, a)] / float(nsa)
                        uct = q_est + self.uct_c * math.sqrt(log_ns / float(nsa))
                    if uct > best_uct:
                        best_uct = uct
                        best_act = a

                path.append((cur, best_act))
                if best_act not in known_cur:
                    # Unexplored real frontier edge -> optimistic epistemic leaf value
                    leaf_val = 0.6 + 0.4 / math.sqrt(float(self._real_state_visits.get(cur, 0) + 1))
                    break

                nxt, died = known_cur[best_act]
                if died:
                    leaf_val = -1.0
                    break
                if nxt == cur:
                    leaf_val = -0.25
                    break
                if nxt in visited_in_rollout:
                    leaf_val = -0.15
                    break
                visited_in_rollout.add(nxt)
                cur = nxt
            else:
                leaf_val = 0.5 / math.sqrt(float(self._real_state_visits.get(cur, 0) + 1))

            # Backpropagate discounted return along simulated trajectory
            ret = leaf_val
            for st, act in reversed(path):
                sim_n_state[st] = sim_n_state.get(st, 0) + 1
                key = (st, act)
                sim_n_sa[key] = sim_n_sa.get(key, 0) + 1
                sim_w_sa[key] = sim_w_sa.get(key, 0.0) + ret
                ret *= self.gamma

        # Select root action with highest mean simulated return (tie-break by visit count, then RNG)
        best_key = (-float("inf"), -1)
        best_cands: List[ActionSpec] = []
        for a in root_acts:
            nsa = sim_n_sa.get((root, a), 0)
            q_mean = (sim_w_sa[(root, a)] / float(nsa)) if nsa > 0 else -float("inf")
            cand_key = (round(q_mean, 9), nsa)
            if cand_key > best_key:
                best_key = cand_key
                best_cands = [a]
            elif cand_key == best_key:
                best_cands.append(a)

        return best_cands[int(self.rng.integers(0, len(best_cands)))]

    def on_transition(
        self,
        prev_obs: Any,
        action: ActionSpec,
        next_obs: Any,
        level_advanced: bool,
        died: bool,
    ) -> None:
        if level_advanced:
            self._reset_model()
            return
        prev_s = blake2b_frame(frame_to_2d_uint8(prev_obs))
        if died:
            self._model.setdefault(prev_s, {})[action] = (prev_s, True)
            return
        next_grid = frame_to_2d_uint8(next_obs)
        next_s = blake2b_frame(next_grid)
        self._get_actions(next_s, next_obs, next_grid)
        self._model.setdefault(prev_s, {})[action] = (next_s, False)


# ---------------------------------------------------------------------------
# Registry & Unified Budget-Parity Episode Runner
# ---------------------------------------------------------------------------


EXTERNAL_BASELINE_REGISTRY: Dict[str, type[BaseArc3ExternalAgent]] = {
    "sdk_random": SDKRandomAgent,
    "blind_cyclic_probe": BlindCyclicProbeAgent,
    "frontier_bfs_raw": FrontierBFSRawAgent,
    "rudakov_graph_explore": RudakovGraphExploreAgent,
    "tabular_ucb_exploration": TabularUCBExplorationAgent,
    "empirical_dyna_uct": EmpiricalDynaUCTAgent,
}


def make_external_baseline(name: str, include_undo: bool = True) -> BaseArc3ExternalAgent:
    """Factory returning a fresh instance of a named external ARC-AGI-3 baseline."""
    if name not in EXTERNAL_BASELINE_REGISTRY:
        raise ValueError(
            f"Unknown external baseline {name!r}; expected one of {sorted(EXTERNAL_BASELINE_REGISTRY)}"
        )
    return EXTERNAL_BASELINE_REGISTRY[name](include_undo=include_undo)


def run_external_agent_episode(
    env: Any,
    agent: BaseArc3ExternalAgent,
    max_actions: int = 1000,
    seed: int = 0,
    include_undo: bool = True,
) -> Dict[str, Any]:
    """
    Executes a single strictly budget-matched ARC-AGI-3 episode for an external
    baseline agent on an `arc_agi` environment wrapper (`env = arc.make(...)`).

    Budget parity guarantees:
      - Never calls `env.reset()` if `env.observation_space` already has a frame
        (prevents accidental `full_reset=True` multi-run score farming).
      - Every `env.step(...)` call — including `GameAction.RESET` on `GAME_OVER` —
        increments `actions_taken` by 1, matching `arc_agi.scorecard.Card`.
      - Enforces legal action membership strictly against `obs.available_actions`.
      - Isolates per-game RNG via `agent.reset_episode(seed)` without touching
        global `np.random` state.
    """
    if GameAction is None or GameState is None:
        raise ImportError("arcengine is required to run ARC-AGI-3 evaluation episodes.")

    t0 = time.perf_counter_ns()
    obs = getattr(env, "observation_space", None)
    if obs is None or len(getattr(obs, "frame", [])) == 0:
        obs = env.reset()

    game_id = getattr(
        obs,
        "game_id",
        getattr(getattr(env, "environment_info", None), "game_id", "unknown"),
    )

    agent.include_undo = bool(include_undo)
    agent.reset_episode(seed=seed)

    actions_taken = 0
    resets_taken = 0
    level_completion_steps: List[Tuple[int, int]] = []
    last_levels_completed = int(getattr(obs, "levels_completed", 0))

    while actions_taken < max_actions:
        if is_win_state(obs):
            break

        prev_obs = obs
        if needs_reset_state(obs):
            resets_taken += 1
            obs = env.step(GameAction.RESET)
            actions_taken += 1
            if obs is None:
                break
            cur_lvl = int(getattr(obs, "levels_completed", 0))
            if cur_lvl > last_levels_completed:
                level_completion_steps.append((cur_lvl, actions_taken))
                last_levels_completed = cur_lvl
            continue

        spec = agent.choose_action(obs)
        act_id, xy = spec
        legal = legal_nonreset_actions(obs, include_undo=include_undo)
        if act_id == 0 or act_id not in legal:
            raise RuntimeError(
                f"Agent {agent.name!r} emitted illegal action_id={act_id} "
                f"(legal={legal}; manual RESET while NOT_FINISHED is forbidden) on {game_id}."
            )

        act = GameAction.from_id(int(act_id))
        if act.is_complex():
            if xy is None:
                rx, ry = 0, 0
            else:
                rx = max(0, min(63, int(xy[0])))
                ry = max(0, min(63, int(xy[1])))
            act.set_data({"x": rx, "y": ry})
            obs = env.step(act, data={"x": rx, "y": ry})
        else:
            obs = env.step(act)

        actions_taken += 1
        if obs is None:
            break

        cur_lvl = int(getattr(obs, "levels_completed", 0))
        level_advanced = cur_lvl > last_levels_completed
        if level_advanced:
            level_completion_steps.append((cur_lvl, actions_taken))
            last_levels_completed = cur_lvl

        died = needs_reset_state(obs)
        agent.on_transition(
            prev_obs=prev_obs,
            action=spec,
            next_obs=obs,
            level_advanced=level_advanced,
            died=died,
        )

    elapsed_ns = time.perf_counter_ns() - t0
    final_state = (
        getattr(obs, "state", GameState.NOT_FINISHED)
        if obs is not None
        else GameState.NOT_FINISHED
    )
    res: Dict[str, Any] = {
        "game_id": str(game_id),
        "state": final_state.name if hasattr(final_state, "name") else str(final_state),
        "won": bool(is_win_state(obs)) if obs is not None else False,
        "levels_completed": int(getattr(obs, "levels_completed", 0))
        if obs is not None
        else last_levels_completed,
        "win_levels": int(getattr(obs, "win_levels", 0)) if obs is not None else 0,
        "actions_taken": int(actions_taken),
        "resets_taken": int(resets_taken),
        "level_completion_steps": level_completion_steps,
        "wall_time_sec": round(elapsed_ns / 1e9, 4),
        "ms_per_action": round((elapsed_ns / 1e6) / max(1, actions_taken), 4),
    }
    res.update(agent.diagnostics())
    return res


__all__ = [
    "ActionSpec",
    "BaseArc3ExternalAgent",
    "SDKRandomAgent",
    "BlindCyclicProbeAgent",
    "FrontierBFSRawAgent",
    "RudakovGraphExploreAgent",
    "TabularUCBExplorationAgent",
    "EmpiricalDynaUCTAgent",
    "EXTERNAL_BASELINE_REGISTRY",
    "frame_to_2d_uint8",
    "blake2b_frame",
    "legal_nonreset_actions",
    "extract_cc_click_candidates",
    "enumerate_state_actions",
    "make_external_baseline",
    "run_external_agent_episode",
]
