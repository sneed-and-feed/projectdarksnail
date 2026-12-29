"""
darksnail.click_laws_v7: Component-Relational Click Operator Induction (DarkSnail v0.7.0, Pillar 2).

Pure-NumPy, deterministic, zero wall-clock timers, 100% ARC3_INTEGRITY_MANIFEST compliant.
Induces verified translation-equivariant click laws (`component_recolor`, `stencil_toggle`,
`selector_paint`) under a strict 100% exact pixel retrodiction invariant.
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
    )

    def __init__(self, *a: Any) -> None:
        (
            self.bef, self.x, self.y, self.aft, self.noop, self.bg, self.cb, self.ca,
            self.cc_bbox, self.cc_area, self.exact_cc_recolor, self.diff_count,
            self.pix_entries, self.rect_tile, self.sep_hw, self.sep_entries,
        ) = a
        self.run_gcd_0: Optional[int] = None
        self.run_gcd_1: Optional[int] = None


def _norm_grid(grid: np.ndarray) -> np.ndarray:
    arr = np.asarray(grid, dtype=np.int32)
    return np.clip(arr[-1] if arr.ndim == 3 else arr, 0, 15)


def _bg_color(grid: np.ndarray) -> int:
    return int(np.argmax(np.bincount(grid.ravel(), minlength=16)))


def _in_bboxes(y: int, x: int, bboxes: Sequence[Tuple[int, int, int, int]]) -> bool:
    return any(y0 <= y <= y1 and x0 <= x <= x1 for y0, x0, y1, x1 in bboxes)


def _flood_4cc(match: np.ndarray, sy: int, sx: int, visited: Optional[np.ndarray] = None, max_area: int = 4096) -> Tuple[np.ndarray, Tuple[int, int, int, int], int]:
    """4-connected flood fill over boolean `match` starting at `(sy, sx)`."""
    h, w = int(match.shape[0]), int(match.shape[1])
    mask = np.zeros((h, w), dtype=bool)
    vis = visited if visited is not None else mask
    mask[sy, sx] = vis[sy, sx] = True
    stack, y0, y1, x0, x1, area = [(sy, sx)], sy, sy, sx, sx, 0
    while stack:
        cy, cx = stack.pop()
        area += 1
        y0, y1, x0, x1 = min(y0, cy), max(y1, cy), min(x0, cx), max(x1, cx)
        if area > max_area:
            return mask, (y0, x0, y1, x1), area
        for ny, nx in ((cy - 1, cx), (cy + 1, cx), (cy, cx - 1), (cy, cx + 1)):
            if 0 <= ny < h and 0 <= nx < w and not vis[ny, nx] and match[ny, nx]:
                mask[ny, nx] = vis[ny, nx] = True
                stack.append((ny, nx))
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


def _infer_playfield_bbox(non_noop: Sequence[_ClickObs], stride: Tuple[int, int]) -> Tuple[int, int, int, int]:
    """Infers playfield tile bbox enclosing observed clicks (preferring a static enclosing frame)."""
    bef0 = non_noop[0].bef
    h, w = int(bef0.shape[0]), int(bef0.shape[1])
    bg = non_noop[0].bg
    py0 = min(o.rect_tile[0] if o.rect_tile else o.y for o in non_noop)
    px0 = min(o.rect_tile[1] if o.rect_tile else o.x for o in non_noop)
    py1 = max((o.rect_tile[0] + o.rect_tile[2] - 1) if o.rect_tile else o.y for o in non_noop)
    px1 = max((o.rect_tile[1] + o.rect_tile[3] - 1) if o.rect_tile else o.x for o in non_noop)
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
    if best_frame is not None:
        return best_frame[1]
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


def _build_obs(bef: np.ndarray, x: int, y: int, aft: np.ndarray) -> _ClickObs:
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
            pix_entries = tuple((int(dy), int(dx), int(bef[yy, xx]), int(aft[yy, xx])) for yy, xx, dy, dx in zip(ys.tolist(), xs.tolist(), dy_a.tolist(), dx_a.tolist()))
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
    return _ClickObs(bef.copy(), x, y, aft.copy(), noop, bg, cb, ca, cc_bbox, cc_area, exact_rec, d_cnt, pix_entries, rect_tile, sep_hw, sep_entries)


class ComponentClickDreamer:
    """Online translation-equivariant click-law inducer and simulator for `ACTION6(x, y)`."""

    def __init__(self, max_history: int = 256) -> None:
        self.max_history: int = max(8, int(max_history))
        self._history: Deque[_ClickObs] = deque(maxlen=self.max_history)
        self._warm_laws: List[ComponentClickLaw] = []
        self.active_laws: List[ComponentClickLaw] = []
        self.active_paint_color: Optional[int] = None
        self._predictions_used = self._observed_click_transitions = 0

    def reset_game(self) -> None:
        self._history.clear(); self._warm_laws.clear(); self.active_laws.clear()
        self.active_paint_color = None; self._predictions_used = self._observed_click_transitions = 0

    def reset_level(self) -> None:
        """Retains game-level cycle/stencil laws as warm candidates re-validated on L2+ clicks."""
        retained, seen = [], set()
        for lw in list(self.active_laws) + list(self._warm_laws):
            if lw.kind in ("component_recolor", "stencil_toggle") and lw.kind not in seen:
                retained.append(ComponentClickLaw(lw.kind, dict(lw.cycle_map), tuple(lw.stencil_offsets), tuple(lw.tile_stride), (), int(lw.min_area), int(lw.max_area), int(lw.verified_transitions), tuple(lw.grid_origin), tuple(lw.tile_shape), lw.playfield_bbox))
                seen.add(lw.kind)
        self._history.clear(); self.active_paint_color = None; self._warm_laws = retained
        self.active_laws = sorted(retained, key=lambda lw: _LAW_PRIORITY.get(lw.kind, 99))

    def is_verified_for_game(self) -> bool:
        return bool(self.active_laws)

    def get_diagnostics(self) -> Dict[str, Any]:
        return {"click_laws_induced": len(self.active_laws), "click_law_kinds": [lw.kind for lw in self.active_laws], "click_law_predictions_used": int(self._predictions_used), "observed_click_transitions": int(self._observed_click_transitions)}

    def _simulate_law(self, law: ComponentClickLaw, grid: np.ndarray, x: int, y: int, *, paint_color: Optional[int] = None) -> Optional[np.ndarray]:
        h, w = int(grid.shape[0]), int(grid.shape[1])
        if not (0 <= y < h and 0 <= x < w):
            return None
        if law.kind in ("component_recolor", "selector_paint"):
            bg, c_bef = _bg_color(grid), int(grid[y, x])
            pcol = self.active_paint_color if paint_color is None else paint_color
            c_aft = law.cycle_map.get(c_bef) if law.kind == "component_recolor" else (None if pcol is None or _in_bboxes(y, x, law.swatch_regions) else int(pcol))
            if c_bef == bg or c_aft is None or int(c_aft) == c_bef:
                return None
            mask, _, area = _cc_mask(grid, y, x, max_area=law.max_area)
            if not (law.min_area <= area <= law.max_area):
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
        for tdy, tdx in law.stencil_offsets:
            by, bx = ay + tdy * sy, ax + tdx * sx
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

    def _induce_component_recolor(self, non_noop: Sequence[_ClickObs]) -> Optional[ComponentClickLaw]:
        if len(non_noop) < 2:
            return None
        cmap, min_a, max_a, gsize = {}, 10**9, 0, int(non_noop[0].bef.size)
        for o in non_noop:
            if not o.exact_cc_recolor or cmap.setdefault(o.cb, o.ca) != o.ca:
                return None
            min_a, max_a = min(min_a, o.cc_area), max(max_a, o.cc_area)
        return ComponentClickLaw("component_recolor", cmap, (), (1, 1), (), max(1, min_a // 4), min(max(1, gsize // 2), max(max_a * 4, max_a + 32)), len(non_noop))

    def _induce_stencil_toggle(self, non_noop: Sequence[_ClickObs]) -> Optional[ComponentClickLaw]:
        if len(non_noop) < 2:
            return None

        def _try(cmap: Dict[int, int], offs: Set[Tuple[int, int]], stride: Tuple[int, int], area: int, origin: Tuple[int, int] = (0, 0), tshape: Tuple[int, int] = (1, 1), need_pf: bool = False) -> Optional[ComponentClickLaw]:
            if not cmap or not offs or not all(abs(dy) <= 4 and abs(dx) <= 4 for dy, dx in offs):
                return None
            has_bg = any(o.bg in cmap for o in non_noop)
            pf = _infer_playfield_bbox(non_noop, stride) if (need_pf or has_bg) else None
            lw = ComponentClickLaw("stencil_toggle", cmap, tuple(sorted(offs)), stride, (), area, area, len(non_noop), origin, tshape, pf)
            return lw if self._retrodict(lw, non_noop, check_noops=has_bg) else None

        def _pix() -> Optional[ComponentClickLaw]:
            pmap, poffs = {}, set()
            for o in non_noop:
                if o.pix_entries is None:
                    return None
                for dy, dx, cb, ca in o.pix_entries:
                    if pmap.setdefault(cb, ca) != ca:
                        return None
                    poffs.add((dy, dx))
            return _try(pmap, poffs, (1, 1), 1)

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

    def _induce_selector_paint(self, non_noop: Sequence[_ClickObs]) -> Tuple[Optional[ComponentClickLaw], Optional[int]]:
        n_nn = len(non_noop)
        if n_nn < 2 or not all(o.exact_cc_recolor for o in non_noop):
            return None, None
        swatches, last_sw, min_a, max_a, gsize = set(), None, 10**9, 0, int(non_noop[0].bef.size)
        for o in self._history:
            if o.noop and o.cb != o.bg and o.cc_bbox is not None and 1 <= o.cc_area <= max(1, gsize // 4):
                last_sw = (o.cc_bbox, o.cb)
            elif not o.noop and last_sw and o.ca == last_sw[1] and o.cc_bbox != last_sw[0]:
                swatches.add(last_sw[0]); min_a, max_a = min(min_a, o.cc_area), max(max_a, o.cc_area)
        if not swatches or max_a == 0:
            return None, None
        lo_a, hi_a = max(1, min_a // 4), min(max(1, gsize // 2), max(max_a * 4, max_a + 32))
        law = ComponentClickLaw("selector_paint", {}, (), (1, 1), tuple(sorted(swatches)), lo_a, hi_a, n_nn)
        sim_col, matched = None, 0
        for o in self._history:
            if _in_bboxes(o.y, o.x, law.swatch_regions):
                if not o.noop:
                    return None, None
                sim_col = o.cb
            elif not o.noop:
                if sim_col is None or o.ca != sim_col or not (lo_a <= o.cc_area <= hi_a):
                    return None, None
                matched += 1
        return (law, sim_col) if matched == n_nn >= 2 else (None, None)

    def observe_click(self, f_before: np.ndarray, x: int, y: int, f_after: np.ndarray) -> None:
        bef, aft, ix, iy = _norm_grid(f_before), _norm_grid(f_after), int(x), int(y)
        if bef.shape != aft.shape or not (0 <= iy < bef.shape[0] and 0 <= ix < bef.shape[1]):
            return
        obs = _build_obs(bef, ix, iy, aft)
        self._history.append(obs)
        if not obs.noop:
            self._observed_click_transitions += 1
            if self._warm_laws:
                self._warm_laws = [lw for lw in self._warm_laws if (pred := self._simulate_law(lw, obs.bef, obs.x, obs.y)) is not None and np.array_equal(pred, obs.aft)]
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
        for wlaw in self._warm_laws:
            induced.setdefault(wlaw.kind, wlaw)
        self.active_laws = sorted(induced.values(), key=lambda lw: _LAW_PRIORITY.get(lw.kind, 99))

    def predict_click(self, frame_nope: np.ndarray, x: int, y: int) -> Optional[np.ndarray]:
        if not self.active_laws:
            return None
        arr, ix, iy = _norm_grid(frame_nope), int(x), int(y)
        if not (0 <= iy < arr.shape[0] and 0 <= ix < arr.shape[1]):
            return None
        for law in self.active_laws:
            pred = self._simulate_law(law, arr, ix, iy)
            if pred is not None and not np.array_equal(pred, arr):
                self._predictions_used += 1
                return pred.astype(np.int32, copy=False)
        return None


__all__ = ["ComponentClickLaw", "ComponentClickDreamer"]
