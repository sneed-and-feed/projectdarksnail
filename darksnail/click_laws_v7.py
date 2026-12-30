"""
darksnail.click_laws_v7: Component-Relational Click Operator Induction (DarkSnail v0.7.0 / v0.8.0, Pillar 2).

Pure-NumPy, deterministic, zero wall-clock timers, 100% ARC3_INTEGRITY_MANIFEST compliant.
Induces verified translation-equivariant click laws (`component_recolor`, `stencil_toggle`,
`selector_paint`) under a strict 100% exact pixel retrodiction invariant, with optional v0.8.0
retroactive clock-mask synchronization (`sync_clock_mask`), border-clipped pixel stencils, and
playfield-scoped sub-domain retrodiction behind `enable_v08_playfield_laws=True`.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
import math
from typing import Any, Deque, Dict, List, Optional, Sequence, Set, Tuple

import numpy as np

_LAW_PRIORITY: Dict[str, int] = {"selector_paint": 0, "component_recolor": 1, "stencil_toggle": 2}


@dataclass
class ComponentClickLaw:
    kind: str  # "component_recolor" | "stencil_toggle" | "selector_paint"
    cycle_map: Dict[int, int] = field(default_factory=dict)
    stencil_offsets: Tuple[Tuple[int, int], ...] = ()
    tile_stride: Tuple[int, int] = (1, 1)
    swatch_regions: Tuple[Tuple[int, int, int, int], ...] = ()
    min_area: int = 1
    max_area: int = 4096
    verified_transitions: int = 0
    grid_origin: Tuple[int, int] = (0, 0)
    tile_shape: Tuple[int, int] = (1, 1)
    playfield_bbox: Optional[Tuple[int, int, int, int]] = None


class _ClickObs:
    __slots__ = (
        "bef", "x", "y", "aft", "noop", "bg", "cb", "ca", "cc_bbox", "cc_area",
        "exact_cc_recolor", "diff_count", "pix_entries", "rect_tile", "sep_hw",
        "sep_entries", "run_gcd_0", "run_gcd_1",
        "raw_bef", "raw_aft", "masked_count",
    )

    def __init__(self, *a: Any) -> None:
        (
            self.bef, self.x, self.y, self.aft, self.noop, self.bg, self.cb, self.ca,
            self.cc_bbox, self.cc_area, self.exact_cc_recolor, self.diff_count,
            self.pix_entries, self.rect_tile, self.sep_hw, self.sep_entries,
            self.raw_bef, self.raw_aft, self.masked_count,
        ) = a
        self.run_gcd_0: Optional[int] = None
        self.run_gcd_1: Optional[int] = None


def _norm_grid(grid: np.ndarray) -> np.ndarray:
    arr = np.asarray(grid, dtype=np.int32)
    return np.clip(arr[-1] if arr.ndim == 3 else arr, 0, 15)


def _bg_color(grid: np.ndarray) -> int:
    return int(np.argmax(np.bincount(grid.ravel(), minlength=16)))


def _mask_clock_to_bg(
    grid: np.ndarray,
    clock_mask: Optional[np.ndarray],
    *,
    cm_flat: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Projects out exogenous clock pixels by replacing them with modal non-clock bg color."""
    if cm_flat is None:
        if clock_mask is None or clock_mask.shape != grid.shape or not bool(np.any(clock_mask)):
            return grid
        cm_flat = np.flatnonzero(clock_mask.ravel())
    if cm_flat.size == 0:
        return grid
    flat = grid.ravel()
    total_counts = np.bincount(flat, minlength=16)
    if cm_flat.size < flat.size:
        clk_counts = np.bincount(flat[cm_flat], minlength=16)
        bg_mode = int(np.argmax(total_counts - clk_counts))
    else:
        bg_mode = int(np.argmax(total_counts))
    out = grid.copy()
    out.ravel()[cm_flat] = bg_mode
    return out.astype(np.int32, copy=False)


def _in_bbox(y: int, x: int, bbox: Tuple[int, int, int, int]) -> bool:
    return bbox[0] <= y <= bbox[2] and bbox[1] <= x <= bbox[3]


def _in_bboxes(y: int, x: int, bboxes: Sequence[Tuple[int, int, int, int]]) -> bool:
    return any(y0 <= y <= y1 and x0 <= x <= x1 for y0, x0, y1, x1 in bboxes)


def _is_local_inlier(o: _ClickObs) -> bool:
    return bool(
        o.exact_cc_recolor
        or o.pix_entries is not None
        or o.rect_tile is not None
        or o.sep_entries is not None
    )


def _obs_local_extent(obs_seq: Sequence[_ClickObs], include_diffs: bool = True) -> Tuple[int, int, int, int]:
    """Tight bounding box enclosing clicks (and optionally local changed extents)."""
    py0 = px0 = 10**9
    py1 = px1 = -1
    for o in obs_seq:
        py0, py1 = min(py0, o.y), max(py1, o.y)
        px0, px1 = min(px0, o.x), max(px1, o.x)
        if o.rect_tile is not None:
            ry0, rx0, rth, rtw, _, _ = o.rect_tile
            py0, py1 = min(py0, ry0), max(py1, ry0 + rth - 1)
            px0, px1 = min(px0, rx0), max(px1, rx0 + rtw - 1)
        if include_diffs:
            if o.exact_cc_recolor and o.cc_bbox is not None:
                cy0, cx0, cy1, cx1 = o.cc_bbox
                py0, py1 = min(py0, cy0), max(py1, cy1)
                px0, px1 = min(px0, cx0), max(px1, cx1)
            if o.pix_entries is not None:
                for dy, dx, _, _ in o.pix_entries:
                    py0, py1 = min(py0, o.y + dy), max(py1, o.y + dy)
                    px0, px1 = min(px0, o.x + dx), max(px1, o.x + dx)
            if o.sep_entries is not None and o.cc_bbox is not None and o.sep_hw is not None:
                cy0, cx0 = o.cc_bbox[0], o.cc_bbox[1]
                th, tw = o.sep_hw
                for dy, dx, _, _ in o.sep_entries:
                    py0, py1 = min(py0, cy0 + dy), max(py1, cy0 + dy + th - 1)
                    px0, px1 = min(px0, cx0 + dx), max(px1, cx0 + dx + tw - 1)
    return (py0, px0, py1, px1)


def _find_enclosing_frame(
    bef0: np.ndarray,
    bg: int,
    inner_bbox: Tuple[int, int, int, int],
    *,
    check_cc_frame: bool = False,
) -> Optional[Tuple[int, int, int, int]]:
    """Finds the tightest hollow static frame strictly enclosing `inner_bbox`."""
    py0, px0, py1, px1 = inner_bbox
    best_frame: Optional[Tuple[int, Tuple[int, int, int, int]]] = None
    for c in range(16):
        if c == bg:
            continue
        ys, xs = np.nonzero(bef0 == c)
        if ys.size < 8:
            continue
        fy0, fy1, fx0, fx1 = int(ys.min()), int(ys.max()), int(xs.min()), int(xs.max())
        if fy0 < py0 and py1 < fy1 and fx0 < px0 and px1 < fx1:
            area = (fy1 - fy0 + 1) * (fx1 - fx0 + 1)
            if float(ys.size) / float(max(1, area)) <= 0.75:
                cand = (fy0 + 1, fx0 + 1, fy1 - 1, fx1 - 1)
                if best_frame is None or area < best_frame[0]:
                    best_frame = (area, cand)
    if check_cc_frame:
        # Also scan outward from inner_bbox edges for a single 4-CC hollow border (handles same-color HUD icons)
        h, w = int(bef0.shape[0]), int(bef0.shape[1])
        mid_x = (px0 + px1) // 2
        seen_starts: Set[Tuple[int, int]] = set()
        for ry in range(py0 - 1, -1, -1):
            c = int(bef0[ry, mid_x])
            if c != bg:
                seen_starts.add((ry, mid_x))
                break
        mid_y = (py0 + py1) // 2
        for rx in range(px0 - 1, -1, -1):
            c = int(bef0[mid_y, rx])
            if c != bg:
                seen_starts.add((mid_y, rx))
                break
        for sy, sx in seen_starts:
            _, (fy0, fx0, fy1, fx1), carea = _cc_mask(bef0, sy, sx, max_area=h * w)
            if carea >= 8 and fy0 < py0 and py1 < fy1 and fx0 < px0 and px1 < fx1:
                area = (fy1 - fy0 + 1) * (fx1 - fx0 + 1)
                if float(carea) / float(max(1, area)) <= 0.75:
                    cand = (fy0 + 1, fx0 + 1, fy1 - 1, fx1 - 1)
                    if best_frame is None or area < best_frame[0]:
                        best_frame = (area, cand)
    return best_frame[1] if best_frame is not None else None


def _clip_box_away_from_outliers(
    init_box: Tuple[int, int, int, int],
    inner_bbox: Tuple[int, int, int, int],
    outliers: Sequence[_ClickObs],
) -> Optional[Tuple[int, int, int, int]]:
    """Clips `init_box` so every outlier lies strictly outside while preserving `inner_bbox`."""
    by0, bx0, by1, bx1 = init_box
    iy0, ix0, iy1, ix1 = inner_bbox
    for o in outliers:
        if _in_bbox(o.y, o.x, inner_bbox):
            return None
        if not _in_bbox(o.y, o.x, (by0, bx0, by1, bx1)):
            continue
        oy_lo, ox_lo, oy_hi, ox_hi = o.y, o.x, o.y, o.x
        if o.cc_bbox is not None and o.cb != o.bg:
            cy0, cx0, cy1, cx1 = o.cc_bbox
            if not (cy0 <= iy1 and iy0 <= cy1 and cx0 <= ix1 and ix0 <= cx1):
                oy_lo, ox_lo, oy_hi, ox_hi = cy0, cx0, cy1, cx1
        bh = float(max(1, by1 - by0 + 1))
        bw = float(max(1, bx1 - bx0 + 1))
        options: List[Tuple[float, Tuple[int, int, int, int]]] = []
        if o.y < iy0:
            ny0 = max(by0, (oy_hi + 1) if oy_hi < iy0 else (o.y + 1))
            if ny0 <= iy0:
                options.append((float(ny0 - by0) / bh, (ny0, bx0, by1, bx1)))
        if o.y > iy1:
            ny1 = min(by1, (oy_lo - 1) if oy_lo > iy1 else (o.y - 1))
            if ny1 >= iy1:
                options.append((float(by1 - ny1) / bh, (by0, bx0, ny1, bx1)))
        if o.x < ix0:
            nx0 = max(bx0, (ox_hi + 1) if ox_hi < ix0 else (o.x + 1))
            if nx0 <= ix0:
                options.append((float(nx0 - bx0) / bw, (by0, nx0, by1, bx1)))
        if o.x > ix1:
            nx1 = min(bx1, (ox_lo - 1) if ox_lo > ix1 else (o.x - 1))
            if nx1 >= ix1:
                options.append((float(bx1 - nx1) / bw, (by0, bx0, by1, nx1)))
        if not options:
            return None
        options.sort(key=lambda item: item[0])
        by0, bx0, by1, bx1 = options[0][1]
    if any(_in_bbox(o.y, o.x, (by0, bx0, by1, bx1)) for o in outliers):
        return None
    if not (by0 <= iy0 and iy1 <= by1 and bx0 <= ix0 and ix1 <= bx1):
        return None
    return (by0, bx0, by1, bx1)


def _infer_scoped_playfield_bboxes(
    inliers: Sequence[_ClickObs],
    outliers: Sequence[_ClickObs],
    stride: Tuple[int, int] = (1, 1),
) -> List[Tuple[int, int, int, int]]:
    """Infers ordered candidate playfield bboxes enclosing `inliers` and strictly excluding `outliers`."""
    bef0 = inliers[0].bef
    h, w = int(bef0.shape[0]), int(bef0.shape[1])
    bg = inliers[0].bg
    inner = _obs_local_extent(inliers, include_diffs=True)
    iy0, ix0, iy1, ix1 = inner
    if any(_in_bbox(o.y, o.x, inner) for o in outliers):
        return []
    cands: List[Tuple[int, int, int, int]] = []
    frame = _find_enclosing_frame(bef0, bg, inner, check_cc_frame=True)
    if frame is not None and not any(_in_bbox(o.y, o.x, frame) for o in outliers):
        cands.append(frame)
    clipped = _clip_box_away_from_outliers((0, 0, h - 1, w - 1), inner, outliers)
    if clipped is not None:
        cy0, cx0, cy1, cx1 = clipped
        sub = bef0[cy0 : cy1 + 1, cx0 : cx1 + 1]
        ys_fg, xs_fg = np.nonzero(sub != bg)
        sy, sx = max(1, int(stride[0])), max(1, int(stride[1]))
        pad_y, pad_x = max(2 * sy, 4), max(2 * sx, 4)
        padded = (
            max(cy0, iy0 - pad_y),
            max(cx0, ix0 - pad_x),
            min(cy1, iy1 + pad_y),
            min(cx1, ix1 + pad_x),
        )
        has_bg_inlier = any(o.cb == o.bg or o.ca == o.bg for o in inliers)
        if ys_fg.size > 0:
            fg_box = (
                min(iy0, cy0 + int(ys_fg.min())),
                min(ix0, cx0 + int(xs_fg.min())),
                max(iy1, cy0 + int(ys_fg.max())),
                max(ix1, cx0 + int(xs_fg.max())),
            )
            if has_bg_inlier:
                fg_box = (
                    min(fg_box[0], padded[0]),
                    min(fg_box[1], padded[1]),
                    max(fg_box[2], padded[2]),
                    max(fg_box[3], padded[3]),
                )
            if not any(_in_bbox(o.y, o.x, fg_box) for o in outliers) and fg_box not in cands:
                cands.append(fg_box)
        if not any(_in_bbox(o.y, o.x, padded) for o in outliers) and padded not in cands:
            cands.append(padded)
    if inner not in cands:
        cands.append(inner)
    return cands


def _flood_4cc(match: np.ndarray, sy: int, sx: int, visited: Optional[np.ndarray] = None, max_area: int = 4096) -> Tuple[np.ndarray, Tuple[int, int, int, int], int]:
    """4-connected flood fill over boolean `match` starting at `(sy, sx)`."""
    h, w = int(match.shape[0]), int(match.shape[1])
    mask = np.zeros((h, w), dtype=bool)
    vis = visited if visited is not None else mask
    mask[sy, sx] = vis[sy, sx] = True
    stack, y0, y1, x0, x1, area = [(sy, sx)], sy, sy, sx, sx, 0
    hm1, wm1 = h - 1, w - 1
    while stack:
        cy, cx = stack.pop()
        area += 1
        if cy < y0:
            y0 = cy
        if cy > y1:
            y1 = cy
        if cx < x0:
            x0 = cx
        if cx > x1:
            x1 = cx
        if area > max_area:
            return mask, (y0, x0, y1, x1), area
        if cy > 0 and not vis[cy - 1, cx] and match[cy - 1, cx]:
            mask[cy - 1, cx] = vis[cy - 1, cx] = True
            stack.append((cy - 1, cx))
        if cy < hm1 and not vis[cy + 1, cx] and match[cy + 1, cx]:
            mask[cy + 1, cx] = vis[cy + 1, cx] = True
            stack.append((cy + 1, cx))
        if cx > 0 and not vis[cy, cx - 1] and match[cy, cx - 1]:
            mask[cy, cx - 1] = vis[cy, cx - 1] = True
            stack.append((cy, cx - 1))
        if cx < wm1 and not vis[cy, cx + 1] and match[cy, cx + 1]:
            mask[cy, cx + 1] = vis[cy, cx + 1] = True
            stack.append((cy, cx + 1))
    return mask, (y0, x0, y1, x1), area


def _cc_mask(grid: np.ndarray, y: int, x: int, max_area: int = 4096) -> Tuple[np.ndarray, Tuple[int, int, int, int], int]:
    return _flood_4cc(grid == int(grid[y, x]), y, x, max_area=max_area)


def _diff_components(diff: np.ndarray, bef: np.ndarray, aft: np.ndarray) -> List[Tuple[Tuple[int, int, int, int], int, int, int]]:
    vis, out = np.zeros(diff.shape, dtype=bool), []
    for sy, sx in zip(*[a.tolist() for a in np.nonzero(diff)]):
        if not vis[sy, sx]:
            cb, ca = int(bef[sy, sx]), int(aft[sy, sx])
            _, bbox, area = _flood_4cc(diff & (bef == cb) & (aft == ca), sy, sx, visited=vis)
            out.append((bbox, area, cb, ca))
    return out


def _run_gcd(mask: np.ndarray, axis: int) -> int:
    g = 0
    for row in (mask if axis == 1 else mask.T):
        if np.any(row):
            pad = np.concatenate(([False], row, [False]))
            edges = np.flatnonzero(pad[1:] != pad[:-1])
            for k in range(0, edges.size, 2):
                g = math.gcd(g, int(edges[k + 1] - edges[k]))
                if g == 1:
                    return 1
    return g


def _infer_playfield_bbox(
    non_noop: Sequence[_ClickObs],
    stride: Tuple[int, int],
    *,
    include_diffs: bool = False,
) -> Tuple[int, int, int, int]:
    """Infers playfield tile bbox enclosing observed clicks (preferring a static enclosing frame)."""
    bef0 = non_noop[0].bef
    h, w = int(bef0.shape[0]), int(bef0.shape[1])
    bg = non_noop[0].bg
    if include_diffs:
        py0, px0, py1, px1 = _obs_local_extent(non_noop, include_diffs=True)
    else:
        py0 = min(o.rect_tile[0] if o.rect_tile else o.y for o in non_noop)
        px0 = min(o.rect_tile[1] if o.rect_tile else o.x for o in non_noop)
        py1 = max((o.rect_tile[0] + o.rect_tile[2] - 1) if o.rect_tile else o.y for o in non_noop)
        px1 = max((o.rect_tile[1] + o.rect_tile[3] - 1) if o.rect_tile else o.x for o in non_noop)
    frame = _find_enclosing_frame(bef0, bg, (py0, px0, py1, px1), check_cc_frame=include_diffs)
    if frame is not None:
        return frame
    sy, sx = max(1, int(stride[0])), max(1, int(stride[1]))
    pad_y, pad_x = max(2 * sy, 4), max(2 * sx, 4)
    ys_fg, xs_fg = np.nonzero(bef0 != bg)
    if ys_fg.size > 0:
        return (
            max(0, min(py0 - pad_y, int(ys_fg.min()))),
            max(0, min(px0 - pad_x, int(xs_fg.min()))),
            min(h - 1, max(py1 + pad_y, int(ys_fg.max()))),
            min(w - 1, max(px1 + pad_x, int(xs_fg.max()))),
        )
    return (max(0, py0 - pad_y), max(0, px0 - pad_x), min(h - 1, py1 + pad_y), min(w - 1, px1 + pad_x))


def _build_obs(
    bef: np.ndarray,
    x: int,
    y: int,
    aft: np.ndarray,
    *,
    raw_bef: Optional[np.ndarray] = None,
    raw_aft: Optional[np.ndarray] = None,
    masked_count: int = 0,
    copy_grids: bool = True,
) -> _ClickObs:
    """Precomputes per-click summary ONCE so induction runs in O(N) without re-flooding."""
    bg, cb, ca, diff = _bg_color(bef), int(bef[y, x]), int(aft[y, x]), bef != aft
    ys, xs = np.nonzero(diff)
    d_cnt, gsize, noop = int(ys.size), int(bef.size), int(ys.size) == 0
    cc_mask = cc_bbox = None; cc_area = 0
    lim = max(1, gsize // 2) if cb != bg else (256 if (not noop and d_cnt >= 4) else 0)
    if lim > 0:
        cm, cbbox, ca_area = _cc_mask(bef, y, x, max_area=lim)
        if ca_area <= lim:
            cc_mask, cc_bbox, cc_area = cm, cbbox, ca_area
    exact_rec = bool(not noop and cb != bg and cb != ca and cc_mask is not None and d_cnt == cc_area and np.array_equal(diff, cc_mask) and np.all(aft[cc_mask] == ca))
    pix_entries = rect_tile = sep_hw = sep_entries = None
    if 0 < d_cnt <= 25:
        dy_a, dx_a = ys - y, xs - x
        if int(np.max(np.abs(dy_a))) <= 4 and int(np.max(np.abs(dx_a))) <= 4:
            pix_entries = tuple(zip(dy_a.tolist(), dx_a.tolist(), bef[ys, xs].tolist(), aft[ys, xs].tolist()))
    if not noop and d_cnt <= 256:
        dy0, dy1, dx0, dx1 = int(ys.min()), int(ys.max()), int(xs.min()), int(xs.max())
        rth, rtw = dy1 - dy0 + 1, dx1 - dx0 + 1
        if d_cnt == rth * rtw and dy0 <= y <= dy1 and dx0 <= x <= dx1 and rth <= 16 and rtw <= 16:
            pb, pa = bef[dy0 : dy1 + 1, dx0 : dx1 + 1], aft[dy0 : dy1 + 1, dx0 : dx1 + 1]
            c0, c1 = int(pb[0, 0]), int(pa[0, 0])
            if c0 != c1 and bool(np.all(pb == c0)) and bool(np.all(pa == c1)):
                rect_tile = (dy0, dx0, rth, rtw, c0, c1)
    if not noop and cc_bbox is not None:
        cy0, cx0, cy1, cx1 = cc_bbox
        th, tw = cy1 - cy0 + 1, cx1 - cx0 + 1
        if cc_area == th * tw and 2 <= max(th, tw) <= 16 and d_cnt >= 2 * cc_area and d_cnt % cc_area == 0:
            dcomps = _diff_components(diff, bef, aft)
            if len(dcomps) >= 2 and all((b[2] - b[0] + 1, b[3] - b[1] + 1, a) == (th, tw, cc_area) for b, a, _, _ in dcomps):
                sep_hw, sep_entries = (th, tw), tuple((b[0] - cy0, b[1] - cx0, c0, c1) for b, _, c0, c1 in dcomps)
    if copy_grids:
        bef_s, aft_s = bef.copy(), aft.copy()
        rb_s = raw_bef.copy() if raw_bef is not None else None
        ra_s = raw_aft.copy() if raw_aft is not None else None
    else:
        bef_s, aft_s, rb_s, ra_s = bef, aft, raw_bef, raw_aft
    return _ClickObs(
        bef_s, x, y, aft_s, noop, bg, cb, ca, cc_bbox, cc_area,
        exact_rec, d_cnt, pix_entries, rect_tile, sep_hw, sep_entries,
        rb_s, ra_s, int(masked_count),
    )


class ComponentClickDreamer:
    """Online translation-equivariant click-law inducer and simulator for `ACTION6(x, y)`."""

    def __init__(self, max_history: int = 256, enable_v08_playfield_laws: bool = False) -> None:
        self.max_history: int = max(8, int(max_history))
        self.enable_v08_playfield_laws: bool = bool(enable_v08_playfield_laws)
        self._history: Deque[_ClickObs] = deque(maxlen=self.max_history)
        self._warm_laws: List[ComponentClickLaw] = []
        self.active_laws: List[ComponentClickLaw] = []
        self.active_paint_color: Optional[int] = None
        self._predictions_used = self._observed_click_transitions = 0
        self._last_clock_mask_count: int = 0
        self.clock_mask_resyncs: int = 0
        self.playfield_scoped_laws_induced: int = 0
        self._scoped_law_kinds_seen: Set[str] = set()

    def reset_game(self) -> None:
        self._history.clear(); self._warm_laws.clear(); self.active_laws.clear()
        self.active_paint_color = None; self._predictions_used = self._observed_click_transitions = 0
        self._last_clock_mask_count = 0
        self.clock_mask_resyncs = 0
        self.playfield_scoped_laws_induced = 0
        self._scoped_law_kinds_seen.clear()

    def reset_level(self) -> None:
        """Retains game-level cycle/stencil laws as warm candidates re-validated on L2+ clicks."""
        retained, seen = [], set()
        for lw in list(self.active_laws) + list(self._warm_laws):
            if lw.kind in ("component_recolor", "stencil_toggle") and lw.kind not in seen:
                retained.append(ComponentClickLaw(lw.kind, dict(lw.cycle_map), tuple(lw.stencil_offsets), tuple(lw.tile_stride), (), int(lw.min_area), int(lw.max_area), int(lw.verified_transitions), tuple(lw.grid_origin), tuple(lw.tile_shape), lw.playfield_bbox))
                seen.add(lw.kind)
        self._history.clear(); self.active_paint_color = None; self._warm_laws = retained
        self._last_clock_mask_count = 0
        self.active_laws = sorted(retained, key=lambda lw: _LAW_PRIORITY.get(lw.kind, 99))

    def is_verified_for_game(self) -> bool:
        return bool(self.active_laws)

    def get_diagnostics(self) -> Dict[str, Any]:
        return {
            "click_laws_induced": len(self.active_laws),
            "click_law_kinds": [lw.kind for lw in self.active_laws],
            "click_law_predictions_used": int(self._predictions_used),
            "observed_click_transitions": int(self._observed_click_transitions),
            "clock_mask_resyncs": int(self.clock_mask_resyncs),
            "playfield_scoped_laws_induced": int(self.playfield_scoped_laws_induced),
        }

    def _simulate_law(self, law: ComponentClickLaw, grid: np.ndarray, x: int, y: int, *, paint_color: Optional[int] = None) -> Optional[np.ndarray]:
        h, w = int(grid.shape[0]), int(grid.shape[1])
        if not (0 <= y < h and 0 <= x < w):
            return None
        if self.enable_v08_playfield_laws and law.playfield_bbox is not None:
            py0, px0, py1, px1 = law.playfield_bbox
            if not (py0 <= y <= py1 and px0 <= x <= px1):
                return None
        if law.kind in ("component_recolor", "selector_paint"):
            bg, c_bef = _bg_color(grid), int(grid[y, x])
            pcol = self.active_paint_color if paint_color is None else paint_color
            c_aft = law.cycle_map.get(c_bef) if law.kind == "component_recolor" else (None if pcol is None or _in_bboxes(y, x, law.swatch_regions) else int(pcol))
            if c_bef == bg or c_aft is None or int(c_aft) == c_bef:
                return None
            mask, cbbox, area = _cc_mask(grid, y, x, max_area=law.max_area)
            if not (law.min_area <= area <= law.max_area):
                return None
            if self.enable_v08_playfield_laws and law.playfield_bbox is not None:
                py0, px0, py1, px1 = law.playfield_bbox
                if cbbox[0] < py0 or cbbox[2] > py1 or cbbox[1] < px0 or cbbox[3] > px1:
                    return None
            out = grid.copy(); out[mask] = int(c_aft)
            return out
        if law.kind != "stencil_toggle":
            return None
        if law.playfield_bbox is not None:
            py0, px0, py1, px1 = law.playfield_bbox
            if not (py0 <= y <= py1 and px0 <= x <= px1):
                return None
        sy, sx = int(law.tile_stride[0]), int(law.tile_stride[1])
        if sy == 1 and sx == 1:
            ay, ax, th, tw = y, x, 1, 1
        elif law.tile_shape != (1, 1):
            oy, ox = int(law.grid_origin[0]), int(law.grid_origin[1])
            th, tw = int(law.tile_shape[0]), int(law.tile_shape[1])
            ay = oy + ((y - oy) // sy) * sy
            ax = ox + ((x - ox) // sx) * sx
            if not (ay <= y < ay + th and ax <= x < ax + tw and 0 <= ay and ay + th <= h and 0 <= ax and ax + tw <= w):
                return None
        else:
            _, (cy0, cx0, cy1, cx1), carea = _cc_mask(grid, y, x, max_area=max(law.max_area, 256))
            ch, cw = cy1 - cy0 + 1, cx1 - cx0 + 1
            if carea == ch * cw and law.min_area <= carea <= law.max_area and ch <= sy and cw <= sx:
                ay, ax, th, tw = cy0, cx0, ch, cw
            elif sy * sx == law.min_area == law.max_area:
                ay, ax, th, tw = (y // sy) * sy, (x // sx) * sx, sy, sx
            else:
                return None
        if (0, 0) in law.stencil_offsets:
            anc = grid[ay : ay + th, ax : ax + tw]
            if int(anc[0, 0]) not in law.cycle_map or not bool(np.all(anc == anc[0, 0])):
                return None
        out, changed = grid.copy(), False
        pf_clip = law.playfield_bbox if self.enable_v08_playfield_laws else None
        for tdy, tdx in law.stencil_offsets:
            by, bx = ay + tdy * sy, ax + tdx * sx
            if pf_clip is not None:
                if not (pf_clip[0] <= by and by + th - 1 <= pf_clip[2] and pf_clip[1] <= bx and bx + tw - 1 <= pf_clip[3]):
                    continue
            if 0 <= by and by + th <= h and 0 <= bx and bx + tw <= w:
                patch = grid[by : by + th, bx : bx + tw]
                c0 = int(patch[0, 0])
                if c0 in law.cycle_map and int(law.cycle_map[c0]) != c0 and bool(np.all(patch == c0)):
                    out[by : by + th, bx : bx + tw], changed = int(law.cycle_map[c0]), True
        return out if changed else None

    def _retrodict(self, law: ComponentClickLaw, non_noop: Sequence[_ClickObs], check_noops: bool = False) -> bool:
        if not all((pred := self._simulate_law(law, o.bef, o.x, o.y)) is not None and np.array_equal(pred, o.aft) for o in non_noop):
            return False
        if check_noops:
            for o in self._history:
                if o.noop and self._simulate_law(law, o.bef, o.x, o.y) is not None:
                    return False
        return True

    def _retrodict_playfield(self, law: ComponentClickLaw, pf: Tuple[int, int, int, int]) -> bool:
        """Enforces 100.0% exact pixel retrodiction + no-op soundness for EVERY click inside `pf`."""
        y0, x0, y1, x1 = pf
        sim_paint: Optional[int] = None
        non_noop_checked = 0
        for o in self._history:
            if law.kind == "selector_paint" and _in_bboxes(o.y, o.x, law.swatch_regions):
                if not o.noop:
                    return False
                sim_paint = o.cb
                continue
            if not _in_bbox(o.y, o.x, pf):
                continue
            if o.noop:
                pred = self._simulate_law(law, o.bef, o.x, o.y, paint_color=sim_paint)
                if pred is not None and not np.array_equal(
                    pred[y0 : y1 + 1, x0 : x1 + 1], o.bef[y0 : y1 + 1, x0 : x1 + 1]
                ):
                    return False
            else:
                if np.array_equal(o.bef[y0 : y1 + 1, x0 : x1 + 1], o.aft[y0 : y1 + 1, x0 : x1 + 1]):
                    return False
                pred = self._simulate_law(law, o.bef, o.x, o.y, paint_color=sim_paint)
                if pred is None or not np.array_equal(
                    pred[y0 : y1 + 1, x0 : x1 + 1], o.aft[y0 : y1 + 1, x0 : x1 + 1]
                ):
                    return False
                non_noop_checked += 1
        return non_noop_checked >= 3

    def _tighten_stencil_pf(
        self,
        law: ComponentClickLaw,
        non_noop: Sequence[_ClickObs],
        pf: Tuple[int, int, int, int],
    ) -> Optional[Tuple[int, int, int, int]]:
        """Shrinks `pf` past observed non-toggled border pixels without ever shrinking inside observed diffs."""
        iy0, ix0, iy1, ix1 = _obs_local_extent(non_noop, include_diffs=True)
        py0, px0, py1, px1 = pf
        if not (py0 <= iy0 and iy1 <= py1 and px0 <= ix0 and ix1 <= px1):
            return None
        sy, sx = int(law.tile_stride[0]), int(law.tile_stride[1])
        oy, ox = int(law.grid_origin[0]), int(law.grid_origin[1])
        th, tw = int(law.tile_shape[0]), int(law.tile_shape[1])
        for o in non_noop:
            h, w = int(o.bef.shape[0]), int(o.bef.shape[1])
            if sy == 1 and sx == 1:
                ay, ax, cth, ctw = o.y, o.x, 1, 1
            elif law.tile_shape != (1, 1):
                ay = oy + ((o.y - oy) // sy) * sy
                ax = ox + ((o.x - ox) // sx) * sx
                cth, ctw = th, tw
            else:
                if o.cc_bbox is None:
                    continue
                cy0, cx0, cy1, cx1 = o.cc_bbox
                ay, ax, cth, ctw = cy0, cx0, cy1 - cy0 + 1, cx1 - cx0 + 1
            for tdy, tdx in law.stencil_offsets:
                by, bx = ay + tdy * sy, ax + tdx * sx
                if not (0 <= by and by + cth <= h and 0 <= bx and bx + ctw <= w):
                    continue
                if not (py0 <= by and by + cth - 1 <= py1 and px0 <= bx and bx + ctw - 1 <= px1):
                    continue
                pb = o.bef[by : by + cth, bx : bx + ctw]
                pa = o.aft[by : by + cth, bx : bx + ctw]
                c0 = int(pb[0, 0])
                if c0 in law.cycle_map and int(law.cycle_map[c0]) != c0 and bool(np.all(pb == c0)) and np.array_equal(pb, pa):
                    if by + cth - 1 < iy0:
                        py0 = max(py0, by + cth)
                    elif by > iy1:
                        py1 = min(py1, by - 1)
                    elif bx + ctw - 1 < ix0:
                        px0 = max(px0, bx + ctw)
                    elif bx > ix1:
                        px1 = min(px1, bx - 1)
                    else:
                        return None
        if not (py0 <= iy0 and iy1 <= py1 and px0 <= ix0 and ix1 <= px1):
            return None
        return (py0, px0, py1, px1)

    def _induce_component_recolor(self, non_noop: Sequence[_ClickObs]) -> Optional[ComponentClickLaw]:
        if len(non_noop) < 2:
            return None
        cmap, min_a, max_a, gsize = {}, 10**9, 0, int(non_noop[0].bef.size)
        for o in non_noop:
            if not o.exact_cc_recolor or cmap.setdefault(o.cb, o.ca) != o.ca:
                return None
            min_a, max_a = min(min_a, o.cc_area), max(max_a, o.cc_area)
        return ComponentClickLaw("component_recolor", cmap, (), (1, 1), (), max(1, min_a // 4), min(max(1, gsize // 2), max(max_a * 4, max_a + 32)), len(non_noop))

    def _induce_stencil_toggle(
        self,
        non_noop: Sequence[_ClickObs],
        *,
        scoped_pf: Optional[Tuple[int, int, int, int]] = None,
    ) -> Optional[ComponentClickLaw]:
        if len(non_noop) < 2:
            return None

        def _try(cmap: Dict[int, int], offs: Set[Tuple[int, int]], stride: Tuple[int, int], area: int, origin: Tuple[int, int] = (0, 0), tshape: Tuple[int, int] = (1, 1), need_pf: bool = False) -> Optional[ComponentClickLaw]:
            if not cmap or not offs or not all(abs(dy) <= 4 and abs(dx) <= 4 for dy, dx in offs):
                return None
            has_bg = any(o.bg in cmap for o in non_noop)
            if scoped_pf is not None:
                pf: Optional[Tuple[int, int, int, int]] = scoped_pf
                lw = ComponentClickLaw("stencil_toggle", cmap, tuple(sorted(offs)), stride, (), area, area, len(non_noop), origin, tshape, pf)
                if self._retrodict_playfield(lw, pf):
                    return lw
                tight_pf = self._tighten_stencil_pf(lw, non_noop, pf)
                if tight_pf is not None and tight_pf != pf:
                    lw2 = ComponentClickLaw("stencil_toggle", cmap, tuple(sorted(offs)), stride, (), area, area, len(non_noop), origin, tshape, tight_pf)
                    if self._retrodict_playfield(lw2, tight_pf):
                        return lw2
                return None
            pf = (
                _infer_playfield_bbox(non_noop, stride, include_diffs=self.enable_v08_playfield_laws)
                if (need_pf or has_bg)
                else None
            )
            lw = ComponentClickLaw("stencil_toggle", cmap, tuple(sorted(offs)), stride, (), area, area, len(non_noop), origin, tshape, pf)
            if self._retrodict(lw, non_noop, check_noops=has_bg):
                return lw
            if self.enable_v08_playfield_laws and pf is not None:
                tight_pf = self._tighten_stencil_pf(lw, non_noop, pf)
                if tight_pf is not None and tight_pf != pf:
                    lw2 = ComponentClickLaw("stencil_toggle", cmap, tuple(sorted(offs)), stride, (), area, area, len(non_noop), origin, tshape, tight_pf)
                    if self._retrodict(lw2, non_noop, check_noops=has_bg):
                        return lw2
            return None

        def _pix() -> Optional[ComponentClickLaw]:
            pmap, poffs = {}, set()
            for o in non_noop:
                if o.pix_entries is None:
                    return None
                for dy, dx, cb, ca in o.pix_entries:
                    if pmap.setdefault(cb, ca) != ca:
                        return None
                    poffs.add((dy, dx))
            return _try(pmap, poffs, (1, 1), 1, need_pf=self.enable_v08_playfield_laws)

        def _single_tile() -> Optional[ComponentClickLaw]:
            cmap, thw, coords = {}, None, []
            for o in non_noop:
                if o.rect_tile is None:
                    return None
                dy0, dx0, th, tw, cb, ca = o.rect_tile
                if not (2 <= th <= 16 and 2 <= tw <= 16) or (thw and thw != (th, tw)) or cmap.setdefault(cb, ca) != ca:
                    return None
                thw = (th, tw)
                coords.append((dy0, dx0))
            if not thw:
                return None
            th, tw = thw
            y0, x0 = coords[0]
            dys = [abs(cy - y0) for cy, _ in coords if cy != y0]
            dxs = [abs(cx - x0) for _, cx in coords if cx != x0]
            sy = math.gcd(*dys) if dys else th
            sx = math.gcd(*dxs) if dxs else tw
            if sy < th or sx < tw or not all((cy - y0) % sy == 0 and (cx - x0) % sx == 0 for cy, cx in coords):
                return None
            return _try(cmap, {(0, 0)}, (sy, sx), th * tw, (y0 % sy, x0 % sx), (th, tw), need_pf=True)

        def _sep() -> Optional[ComponentClickLaw]:
            smap, sdisps, thw = {}, set(), None
            for o in non_noop:
                if o.sep_hw is None or o.sep_entries is None or (thw and thw != o.sep_hw):
                    return None
                thw = o.sep_hw
                for dy, dx, cb, ca in o.sep_entries:
                    if smap.setdefault(cb, ca) != ca:
                        return None
                    sdisps.add((dy, dx))
            if not thw or not sdisps:
                return None
            th, tw = thw
            sy = math.gcd(*[abs(d) for d, _ in sdisps if d]) if any(d for d, _ in sdisps) else th
            sx = math.gcd(*[abs(d) for _, d in sdisps if d]) if any(d for _, d in sdisps) else tw
            if sy < th or sx < tw or not all(dy % sy == 0 and dx % sx == 0 for dy, dx in sdisps):
                return None
            return _try(smap, {(dy // sy, dx // sx) for dy, dx in sdisps}, (sy, sx), th * tw)

        def _touch() -> Optional[ComponentClickLaw]:
            gth = gtw = 0
            for o in non_noop:
                if o.diff_count < 4:
                    return None
                if o.run_gcd_0 is None:
                    diff = o.bef != o.aft
                    o.run_gcd_0 = _run_gcd(diff, 0)
                    o.run_gcd_1 = 1 if o.run_gcd_0 == 1 else _run_gcd(diff, 1)
                gth, gtw = math.gcd(gth, o.run_gcd_0), math.gcd(gtw, int(o.run_gcd_1))
                if gth == 1 or gtw == 1:
                    return None
            if not (2 <= gth <= 16 and 2 <= gtw <= 16):
                return None
            ys0, xs0 = np.nonzero(non_noop[0].bef != non_noop[0].aft)
            oy, ox = int(ys0.min()) % gth, int(xs0.min()) % gtw
            tmap, toffs = {}, set()
            for o in non_noop:
                blocks = {((yy - oy) // gth, (xx - ox) // gtw) for yy, xx in zip(*[a.tolist() for a in np.nonzero(o.bef != o.aft)])}
                if len(blocks) < 1:
                    return None
                ai, aj = (o.y - oy) // gth, (o.x - ox) // gtw
                for bi, bj in blocks:
                    by, bx = oy + bi * gth, ox + bj * gtw
                    if by < 0 or bx < 0:
                        return None
                    pb, pa = o.bef[by : by + gth, bx : bx + gtw], o.aft[by : by + gth, bx : bx + gtw]
                    if pb.shape != (gth, gtw) or not (bool(np.all(pb == pb[0, 0])) and bool(np.all(pa == pa[0, 0]))) or tmap.setdefault(int(pb[0, 0]), int(pa[0, 0])) != int(pa[0, 0]):
                        return None
                    toffs.add((bi - ai, bj - aj))
            return _try(tmap, toffs, (gth, gtw), gth * gtw, (oy, ox), (gth, gtw))

        return _pix() or _single_tile() or _sep() or _touch()

    def _induce_selector_paint(
        self,
        non_noop: Sequence[_ClickObs],
        *,
        scoped_pf: Optional[Tuple[int, int, int, int]] = None,
    ) -> Tuple[Optional[ComponentClickLaw], Optional[int]]:
        n_nn = len(non_noop)
        min_nn = 3 if scoped_pf is not None else 2
        if n_nn < min_nn or not all(o.exact_cc_recolor for o in non_noop):
            return None, None
        swatches, last_sw, min_a, max_a, gsize = set(), None, 10**9, 0, int(non_noop[0].bef.size)
        for o in self._history:
            if o.noop and o.cb != o.bg and o.cc_bbox is not None and 1 <= o.cc_area <= max(1, gsize // 4):
                last_sw = (o.cc_bbox, o.cb)
            elif not o.noop:
                if scoped_pf is not None and not _in_bbox(o.y, o.x, scoped_pf):
                    continue
                if last_sw and o.ca == last_sw[1] and o.cc_bbox != last_sw[0]:
                    swatches.add(last_sw[0]); min_a, max_a = min(min_a, o.cc_area), max(max_a, o.cc_area)
        if not swatches or max_a == 0:
            return None, None
        lo_a, hi_a = max(1, min_a // 4), min(max(1, gsize // 2), max(max_a * 4, max_a + 32))
        law = ComponentClickLaw("selector_paint", {}, (), (1, 1), tuple(sorted(swatches)), lo_a, hi_a, n_nn, playfield_bbox=scoped_pf)
        sim_col, matched = None, 0
        for o in self._history:
            if _in_bboxes(o.y, o.x, law.swatch_regions):
                if not o.noop:
                    return None, None
                sim_col = o.cb
            elif not o.noop:
                if scoped_pf is not None and not _in_bbox(o.y, o.x, scoped_pf):
                    continue
                if sim_col is None or o.ca != sim_col or not (lo_a <= o.cc_area <= hi_a):
                    return None, None
                matched += 1
        if matched != n_nn or matched < min_nn:
            return None, None
        if scoped_pf is not None and not self._retrodict_playfield(law, scoped_pf):
            return None, None
        return law, sim_col

    def _induce_playfield_scoped(
        self,
        non_noop: Sequence[_ClickObs],
    ) -> Tuple[Dict[str, ComponentClickLaw], Optional[int]]:
        """Upgrade 2B: Playfield-scoped sub-domain induction under 4 strict zero-false-positive invariants."""
        n_total = len(non_noop)
        if n_total < 4:
            return {}, None
        min_req = max(3, int(math.ceil(0.75 * float(n_total))))
        local_all = [o for o in non_noop if _is_local_inlier(o)]
        if len(local_all) < min_req:
            return {}, None

        candidate_subsets: List[List[_ClickObs]] = [local_all]
        seen_sigs: Set[Tuple[int, ...]] = {tuple(id(o) for o in local_all)}
        for pred_fn in (
            lambda o: o.exact_cc_recolor,
            lambda o: o.pix_entries is not None,
            lambda o: o.rect_tile is not None,
            lambda o: o.sep_entries is not None,
        ):
            sub = [o for o in local_all if pred_fn(o)]
            if len(sub) >= min_req:
                sig = tuple(id(o) for o in sub)
                if sig not in seen_sigs:
                    seen_sigs.add(sig)
                    candidate_subsets.append(sub)

        for cands in candidate_subsets:
            cand_ids = {id(o) for o in cands}
            outliers = [o for o in non_noop if id(o) not in cand_ids]
            pf_cands = _infer_scoped_playfield_bboxes(cands, outliers)
            for pf in pf_cands:
                # Invariant 2: EVERY excluded non_noop click MUST lie strictly outside B_pf
                if any(_in_bbox(o.y, o.x, pf) for o in outliers):
                    continue
                in_pf = [o for o in non_noop if _in_bbox(o.y, o.x, pf)]
                # Invariant 1: Support & Majority Dominance (>= 3 and >= ceil(0.75 * len(non_noop)))
                if len(in_pf) < min_req or len(in_pf) != len(cands):
                    continue

                scoped_induced: Dict[str, ComponentClickLaw] = {}
                sel_col_out: Optional[int] = None

                sel_law, sel_col = self._induce_selector_paint(in_pf, scoped_pf=pf)
                if sel_law is not None:
                    scoped_induced["selector_paint"] = sel_law
                    sel_col_out = sel_col

                rec_law = self._induce_component_recolor(in_pf)
                if rec_law is not None:
                    rec_law.playfield_bbox = pf
                    if self._retrodict_playfield(rec_law, pf):
                        scoped_induced["component_recolor"] = rec_law
                if "component_recolor" not in scoped_induced:
                    sten_law = self._induce_stencil_toggle(in_pf, scoped_pf=pf)
                    if sten_law is not None and sten_law.playfield_bbox is not None:
                        # Re-verify strict spatial separation & support against final (possibly tightened) B_pf
                        final_pf = sten_law.playfield_bbox
                        if not any(_in_bbox(o.y, o.x, final_pf) for o in outliers):
                            final_in_pf = [o for o in non_noop if _in_bbox(o.y, o.x, final_pf)]
                            if len(final_in_pf) >= min_req and len(final_in_pf) == len(cands):
                                scoped_induced["stencil_toggle"] = sten_law

                if scoped_induced:
                    for k in scoped_induced:
                        if k not in self._scoped_law_kinds_seen:
                            self._scoped_law_kinds_seen.add(k)
                            self.playfield_scoped_laws_induced += 1
                    return scoped_induced, sel_col_out
        return {}, None

    def _reinduce_from_history(self) -> None:
        non_noop = [o for o in self._history if not o.noop]
        induced: Dict[str, ComponentClickLaw] = {}
        sel_law, sel_col = self._induce_selector_paint(non_noop)
        self.active_paint_color = sel_col if sel_law is not None else None
        if sel_law is not None:
            induced["selector_paint"] = sel_law
        if (rec_law := self._induce_component_recolor(non_noop)) is not None:
            induced["component_recolor"] = rec_law
        elif (sten_law := self._induce_stencil_toggle(non_noop)) is not None:
            induced["stencil_toggle"] = sten_law
        if self.enable_v08_playfield_laws and not induced and len(non_noop) >= 4:
            scoped_induced, scoped_sel_col = self._induce_playfield_scoped(non_noop)
            if scoped_induced:
                induced.update(scoped_induced)
                if "selector_paint" in scoped_induced:
                    self.active_paint_color = scoped_sel_col
        for wlaw in self._warm_laws:
            induced.setdefault(wlaw.kind, wlaw)
        self.active_laws = sorted(induced.values(), key=lambda lw: _LAW_PRIORITY.get(lw.kind, 99))

    def sync_clock_mask(self, clock_mask: Optional[np.ndarray]) -> bool:
        """Upgrade 2A: Retroactively re-masks buffered `(raw_bef, raw_aft)` pairs when `clock_mask` grows."""
        if not self.enable_v08_playfield_laws or clock_mask is None:
            return False
        cm = np.asarray(clock_mask, dtype=bool)
        pop = int(np.count_nonzero(cm))
        if pop <= self._last_clock_mask_count:
            return False
        self._last_clock_mask_count = pop
        if not self._history:
            return False
        cm_flat = np.flatnonzero(cm.ravel())
        rebuilt: Deque[_ClickObs] = deque(maxlen=self.max_history)
        any_changed = False
        for o in self._history:
            rb = o.raw_bef if o.raw_bef is not None else o.bef
            ra = o.raw_aft if o.raw_aft is not None else o.aft
            if cm.shape == rb.shape and cm.shape == ra.shape and o.masked_count < pop:
                mb = _mask_clock_to_bg(rb, cm, cm_flat=cm_flat)
                ma = _mask_clock_to_bg(ra, cm, cm_flat=cm_flat)
                rebuilt.append(_build_obs(mb, o.x, o.y, ma, raw_bef=rb, raw_aft=ra, masked_count=pop, copy_grids=False))
                any_changed = True
            else:
                rebuilt.append(o)
        if not any_changed:
            return False
        self._history = rebuilt
        self.clock_mask_resyncs += 1
        self._reinduce_from_history()
        return True

    def observe_click(
        self,
        f_before: np.ndarray,
        x: int,
        y: int,
        f_after: np.ndarray,
        *,
        raw_before: Optional[np.ndarray] = None,
        raw_after: Optional[np.ndarray] = None,
        clock_mask: Optional[np.ndarray] = None,
    ) -> None:
        bef, aft, ix, iy = _norm_grid(f_before), _norm_grid(f_after), int(x), int(y)
        if bef.shape != aft.shape or not (0 <= iy < bef.shape[0] and 0 <= ix < bef.shape[1]):
            return
        if self.enable_v08_playfield_laws:
            raw_bef = _norm_grid(raw_before) if raw_before is not None else bef
            raw_aft = _norm_grid(raw_after) if raw_after is not None else aft
            if raw_bef.shape != bef.shape:
                raw_bef = bef
            if raw_aft.shape != aft.shape:
                raw_aft = aft
            mc = 0
            if clock_mask is not None:
                cm = np.asarray(clock_mask, dtype=bool)
                if cm.shape == bef.shape:
                    mc = int(np.count_nonzero(cm))
                    if mc > self._last_clock_mask_count:
                        self.sync_clock_mask(cm)
                    if mc > 0:
                        bef = _mask_clock_to_bg(raw_bef, cm)
                        aft = _mask_clock_to_bg(raw_aft, cm)
            obs = _build_obs(bef, ix, iy, aft, raw_bef=raw_bef, raw_aft=raw_aft, masked_count=mc)
        else:
            obs = _build_obs(bef, ix, iy, aft)
        self._history.append(obs)
        if not obs.noop:
            self._observed_click_transitions += 1
            if self._warm_laws:
                kept_warm: List[ComponentClickLaw] = []
                for lw in self._warm_laws:
                    if self.enable_v08_playfield_laws and lw.playfield_bbox is not None:
                        pf = lw.playfield_bbox
                        if not _in_bbox(obs.y, obs.x, pf):
                            kept_warm.append(lw)
                            continue
                        pred = self._simulate_law(lw, obs.bef, obs.x, obs.y)
                        if pred is not None and np.array_equal(
                            pred[pf[0] : pf[2] + 1, pf[1] : pf[3] + 1],
                            obs.aft[pf[0] : pf[2] + 1, pf[1] : pf[3] + 1],
                        ):
                            kept_warm.append(lw)
                    else:
                        pred = self._simulate_law(lw, obs.bef, obs.x, obs.y)
                        if pred is not None and np.array_equal(pred, obs.aft):
                            kept_warm.append(lw)
                self._warm_laws = kept_warm
        self._reinduce_from_history()

    def predict_click(self, frame_nope: np.ndarray, x: int, y: int) -> Optional[np.ndarray]:
        if not self.active_laws:
            return None
        arr, ix, iy = _norm_grid(frame_nope), int(x), int(y)
        if not (0 <= iy < arr.shape[0] and 0 <= ix < arr.shape[1]):
            return None
        for law in self.active_laws:
            if self.enable_v08_playfield_laws and law.playfield_bbox is not None:
                if not _in_bbox(iy, ix, law.playfield_bbox):
                    continue
            pred = self._simulate_law(law, arr, ix, iy)
            if pred is not None and not np.array_equal(pred, arr):
                self._predictions_used += 1
                return pred.astype(np.int32, copy=False)
        return None


__all__ = ["ComponentClickLaw", "ComponentClickDreamer"]
