"""
scripts/audit_arc1_external_anchors.py: CPU-Only ARC-AGI-1 External Baseline &
Standalone-vs-S2 Coupling Audit Suite.

Evaluates on the 400-task `fchollet/ARC-AGI` v1 public evaluation split (`pass@2`):
  1. Audits `results/submission_darksnail_v2.json` against internal baselines
     (`results/baselines/submission_s1_zero_shot.json`, `submission_s2_adapted.json`)
     to explicitly separate **standalone DarkSnail TTA** solves (where DarkSnail's
     demo-CE gate accepted and produced `attempt_1`, using input-copy fallback when
     rejected) from **coupled DarkSnail V2 + brain-ai S2** solves (which inherit
     `brain-ai` S2 predictions when the gate rejects or as `attempt_2`).
  2. Executes four strictly zero-leakage, pure-CPU external baselines on the exact
     same 400-task public evaluation split when local ARC-1 JSONs are available:
       - `input_copy_identity`: Unchanged input copy (sanity floor).
       - `d4_dihedral_color_map`: Exact-demo search over 8 D4 symmetries x learned
         bijective/functional color remapping.
       - `bbox_crop_and_cc_d4`: Foreground bounding-box / connected-component crop
         (`scipy.ndimage.label`) + D4 symmetry + learned color remapping.
       - `hodel_style_cpu_dsl`: Lightweight pure-Python CPU enumerative DSL over
         canonical Hodel `arc-dsl`-inspired primitives (D4, crop, integer scale,
         2x2/3x3 tile, mirror concat, separator split + logical OR/AND/XOR, color
         remapping), gated by 100% exact training-demo verification (`pass@2`).
  3. Embeds version-pinned 2020–2026 published ARC-AGI-1 literature anchors
     (Icecuber, Hodel `arc-dsl`, ARGA, CompressARC, HRM, TRM, Akyurek TTT, BARC)
     and writes `results/arc1_external_baselines_summary.json` using the unified
     DarkSnail pinned-receipt schema with ZERO local filesystem path leaks.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import importlib.metadata as md
import json
import math
import os
from pathlib import Path
import platform
import subprocess
import sys
import time
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np
from scipy.ndimage import label as ndimage_label
from scipy.stats import binomtest

ROOT_DIR = Path(__file__).resolve().parent.parent
WORKSPACE_DIR = ROOT_DIR.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

SCHEMA_VERSION = "darksnail.external_baseline_receipt.v1"
_FOUR_CONN = np.array([[0, 1, 0], [1, 1, 1], [0, 1, 0]], dtype=np.int8)

PUBLISHED_ARC1_LITERATURE_ANCHORS: List[Dict[str, Any]] = [
    {
        "method": "Icecuber (Johan Sokrates Wind, 1st Kaggle 2020)",
        "citation": "github.com/top-quarks/ARC-solution (2020)",
        "url": "https://github.com/top-quarks/ARC-solution",
        "category": "cpu_dsl_search",
        "pretraining": "none (hand-crafted C++ DSL)",
        "hardware": "CPU (C++)",
        "public_eval_400_pct": 40.0,
        "public_eval_notes": "129/419 test pairs (30.8%) at default repo depth; up to 160/400 (40.0%) in literature re-evals; 20.6% on Kaggle 2020 private-100 (pass@3 era).",
    },
    {
        "method": "Michael Hodel arc-dsl & RE-ARC",
        "citation": "github.com/michaelhodel/arc-dsl (2022–2024)",
        "url": "https://github.com/michaelhodel/arc-dsl",
        "category": "cpu_dsl_library",
        "pretraining": "none (~160 pure-Python grid primitives)",
        "hardware": "CPU (Python)",
        "public_eval_400_pct": None,
        "public_eval_notes": "Includes ground-truth solvers.py for the 400 training tasks only (no eval solvers); canonical pure-Python primitive set for CPU enumerative search.",
    },
    {
        "method": "ARGA (Abstract Reasoning with Graph Abstractions)",
        "citation": "Xu, Khalil & Sanner, AAAI 2023 (arXiv:2210.09880)",
        "url": "https://github.com/khalil-research/ARGA-AAAI23",
        "category": "cpu_object_graph_search",
        "pretraining": "none (object-graph DSL + constraint Tabu search)",
        "hardware": "CPU (Python)",
        "public_eval_400_pct": None,
        "public_eval_notes": "Evaluated in AAAI-23 on a curated 160-task object-centric subset rather than full 400 public eval.",
    },
    {
        "method": "CompressARC (ARC-AGI Without Pretraining)",
        "citation": "Liao & Gu, arXiv:2512.06104 (Dec 2025)",
        "url": "https://github.com/iliao2345/CompressARC",
        "category": "zero_pretraining_test_time_mdl",
        "pretraining": "none (76K-param MDL optimization per puzzle)",
        "hardware": "GPU (~20 min/task on RTX 4070)",
        "public_eval_400_pct": 20.0,
        "public_eval_notes": "20.0%–21.3% pass@2 on 400 public eval (34.75% train); closest zero-pretraining test-time optimization peer to standalone DarkSnail TTA.",
    },
    {
        "method": "HRM (Hierarchical Reasoning Model)",
        "citation": "Wang et al., arXiv:2506.21734 (Jun 2025)",
        "url": "https://arxiv.org/abs/2506.21734",
        "category": "compact_recursive_neural",
        "pretraining": "ARC-trained (27M params)",
        "hardware": "GPU",
        "public_eval_400_pct": 40.3,
        "public_eval_notes": "Reported ~40.3%–41.0% on ARC-AGI-1 public evaluation split (pass@2).",
    },
    {
        "method": "TRM (Tiny Recursive Model)",
        "citation": "Jolicoeur-Martineau, arXiv:2510.04871 (Oct 2025)",
        "url": "https://arxiv.org/abs/2510.04871",
        "category": "compact_recursive_neural",
        "pretraining": "ARC-trained (7M params, 2-layer recursive + 1000-aug voting)",
        "hardware": "GPU (<$500 training budget)",
        "public_eval_400_pct": 45.0,
        "public_eval_notes": "45.0% paper test accuracy (ARC Prize verification checkpoint ~40.0% with 1000-sample voting).",
    },
    {
        "method": "Akyurek et al. Test-Time Training (TTT)",
        "citation": "Akyurek et al., arXiv:2411.07279 (Nov 2024)",
        "url": "https://arxiv.org/abs/2411.07279",
        "category": "llm_ttt",
        "pretraining": "8B LLM + synthetic data + per-task LoRA TTT",
        "hardware": "Multi-GPU",
        "public_eval_400_pct": 53.0,
        "public_eval_notes": "~53.0% on 400 public evaluation tasks (pass@2).",
    },
    {
        "method": "BARC (Combining Induction and Transduction)",
        "citation": "Li et al., ICLR 2025 (arXiv:2411.02272)",
        "url": "https://github.com/xu3kev/BARC",
        "category": "synthetic_induction_transduction_ensemble",
        "pretraining": "400K synthetic ARC-Potpourri tasks (Llama-3.1-8B)",
        "hardware": "Multi-GPU",
        "public_eval_400_pct": 56.75,
        "public_eval_notes": "Induction ~39%, Transduction ~38%, Ensemble 56.75% (54.4% w/ TTT) on 400 public eval (pass@2); average human baseline ~60.2%.",
    },
]


def _git_commit() -> str:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=str(ROOT_DIR), text=True, stderr=subprocess.DEVNULL
        ).strip()
    except Exception:
        return "unknown"


def _pkg_version(name: str) -> Optional[str]:
    try:
        return md.version(name)
    except Exception:
        return None


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def wilson_ci(k: float, n: int, z: float = 1.959963984540054) -> Tuple[float, float]:
    if n <= 0:
        return 0.0, 0.0
    p = k / float(n)
    denom = 1.0 + z * z / float(n)
    center = (p + z * z / (2.0 * float(n))) / denom
    half = (z * math.sqrt((p * (1.0 - p) + z * z / (4.0 * float(n))) / float(n))) / denom
    return max(0.0, center - half), min(1.0, center + half)


def exact_mcnemar_scipy(b: int, c: int) -> float:
    n = int(b) + int(c)
    if n == 0:
        return 1.0
    return float(binomtest(min(int(b), int(c)), n, 0.5, alternative="two-sided").pvalue)


def score_task_pass2(
    preds: Sequence[Mapping[str, Any]],
    test_pairs: Sequence[Mapping[str, Any]],
) -> Tuple[float, bool]:
    n_pairs = len(test_pairs)
    if n_pairs == 0 or len(preds) < n_pairs:
        return 0.0, False
    solved = 0
    for idx, pair in enumerate(test_pairs):
        gt = np.asarray(pair["output"], dtype=np.int32)
        a1 = np.asarray(preds[idx]["attempt_1"], dtype=np.int32)
        a2 = np.asarray(preds[idx]["attempt_2"], dtype=np.int32)
        ok1 = a1.shape == gt.shape and bool(np.array_equal(a1, gt))
        ok2 = a2.shape == gt.shape and bool(np.array_equal(a2, gt))
        if ok1 or ok2:
            solved += 1
    return solved / float(n_pairs), (solved == n_pairs)


# ---------------------------------------------------------------------------
# Pure-CPU, Zero-Pretraining External ARC-AGI-1 Baselines
# ---------------------------------------------------------------------------


def _d4_transforms() -> List[Tuple[str, Callable[[np.ndarray], np.ndarray]]]:
    return [
        ("id", lambda g: g),
        ("rot90", lambda g: np.rot90(g, 1)),
        ("rot180", lambda g: np.rot90(g, 2)),
        ("rot270", lambda g: np.rot90(g, 3)),
        ("flipud", lambda g: np.flipud(g)),
        ("fliplr", lambda g: np.fliplr(g)),
        ("transpose", lambda g: g.T),
        ("antitranspose", lambda g: np.rot90(g.T, 2)),
    ]


def _fit_color_map(
    transformed_inputs: Sequence[np.ndarray],
    outputs: Sequence[np.ndarray],
) -> Optional[Dict[int, int]]:
    """Checks if a single consistent per-color map `c_in -> c_out` matches all demos exactly."""
    cmap: Dict[int, int] = {}
    for inp, out in zip(transformed_inputs, outputs):
        if inp.shape != out.shape:
            return None
        flat_in = inp.ravel()
        flat_out = out.ravel()
        for ci in np.unique(flat_in):
            ci_int = int(ci)
            mapped_vals = np.unique(flat_out[flat_in == ci])
            if mapped_vals.size != 1:
                return None
            co_int = int(mapped_vals[0])
            if ci_int in cmap and cmap[ci_int] != co_int:
                return None
            cmap[ci_int] = co_int
    return cmap


def _apply_color_map(grid: np.ndarray, cmap: Mapping[int, int]) -> np.ndarray:
    out = grid.copy()
    for ci, co in cmap.items():
        if ci != co:
            out[grid == ci] = co
    return out


def _crop_foreground(grid: np.ndarray, bg_mode: str = "zero") -> np.ndarray:
    if bg_mode == "zero":
        bg = 0
    else:
        counts = np.bincount(grid.ravel(), minlength=10)
        bg = int(np.argmax(counts))
    ys, xs = np.nonzero(grid != bg)
    if ys.size == 0:
        return grid
    return grid[int(ys.min()) : int(ys.max()) + 1, int(xs.min()) : int(xs.max()) + 1]


def _extract_cc_crop(grid: np.ndarray, selector: str = "largest", bg_mode: str = "zero") -> np.ndarray:
    bg = 0 if bg_mode == "zero" else int(np.argmax(np.bincount(grid.ravel(), minlength=10)))
    mask = grid != bg
    labeled, n_comp = ndimage_label(mask, structure=_FOUR_CONN)
    if n_comp <= 0:
        return grid
    comps: List[Tuple[int, np.ndarray]] = []
    for cid in range(1, int(n_comp) + 1):
        ys, xs = np.nonzero(labeled == cid)
        if ys.size == 0:
            continue
        sub = grid[int(ys.min()) : int(ys.max()) + 1, int(xs.min()) : int(xs.max()) + 1]
        comps.append((int(ys.size), sub))
    if not comps:
        return grid
    if selector == "largest":
        comps.sort(key=lambda t: -t[0])
    else:
        comps.sort(key=lambda t: t[0])
    return comps[0][1]


def _split_by_separator(grid: np.ndarray) -> List[Tuple[str, np.ndarray, np.ndarray]]:
    """Checks for a uniform horizontal or vertical divider row/column splitting into 2 equal halves."""
    h, w = grid.shape
    results: List[Tuple[str, np.ndarray, np.ndarray]] = []
    if h >= 3 and h % 2 == 1:
        mid = h // 2
        if np.all(grid[mid, :] == grid[mid, 0]):
            results.append(("hsplit_sep", grid[:mid, :], grid[mid + 1 :, :]))
    if h >= 2 and h % 2 == 0:
        mid = h // 2
        results.append(("hsplit_even", grid[:mid, :], grid[mid:, :]))
    if w >= 3 and w % 2 == 1:
        mid = w // 2
        if np.all(grid[:, mid] == grid[0, mid]):
            results.append(("vsplit_sep", grid[:, :mid], grid[:, mid + 1 :]))
    if w >= 2 and w % 2 == 0:
        mid = w // 2
        results.append(("vsplit_even", grid[:, :mid], grid[:, mid:]))
    return results


def _binary_split_op(
    grid: np.ndarray,
    split_kind: str,
    op_kind: str,
    fg_color: int,
) -> Optional[np.ndarray]:
    for kind, a, b in _split_by_separator(grid):
        if kind != split_kind or a.shape != b.shape:
            continue
        ma = a != 0
        mb = b != 0
        if op_kind == "or":
            m = ma | mb
        elif op_kind == "and":
            m = ma & mb
        elif op_kind == "xor":
            m = ma ^ mb
        elif op_kind == "nor":
            m = ~(ma | mb)
        elif op_kind == "nand":
            m = ~(ma & mb)
        else:
            continue
        out = np.zeros_like(a)
        out[m] = fg_color
        return out
    return None


def solve_input_copy(task: Mapping[str, Any]) -> List[Dict[str, List[List[int]]]]:
    preds = []
    for pair in task["test"]:
        g = pair["input"]
        preds.append({"attempt_1": g, "attempt_2": g})
    return preds


def solve_d4_color_map(task: Mapping[str, Any]) -> List[Dict[str, List[List[int]]]]:
    demos = task["train"]
    demo_ins = [np.asarray(d["input"], dtype=np.int32) for d in demos]
    demo_outs = [np.asarray(d["output"], dtype=np.int32) for d in demos]

    matches: List[Callable[[np.ndarray], np.ndarray]] = []
    for _tname, fn in _d4_transforms():
        t_ins = [fn(x) for x in demo_ins]
        cmap = _fit_color_map(t_ins, demo_outs)
        if cmap is not None:
            matches.append(lambda x, f=fn, cm=cmap: _apply_color_map(f(x), cm))
            if len(matches) >= 2:
                break

    preds = []
    for pair in task["test"]:
        tin = np.asarray(pair["input"], dtype=np.int32)
        a1 = matches[0](tin).tolist() if len(matches) >= 1 else pair["input"]
        a2 = matches[1](tin).tolist() if len(matches) >= 2 else pair["input"]
        preds.append({"attempt_1": a1, "attempt_2": a2})
    return preds


def solve_bbox_crop_and_cc_d4(task: Mapping[str, Any]) -> List[Dict[str, List[List[int]]]]:
    demos = task["train"]
    demo_ins = [np.asarray(d["input"], dtype=np.int32) for d in demos]
    demo_outs = [np.asarray(d["output"], dtype=np.int32) for d in demos]

    pre_ops: List[Callable[[np.ndarray], np.ndarray]] = [
        lambda g: g,
        lambda g: _crop_foreground(g, "zero"),
        lambda g: _crop_foreground(g, "mode"),
        lambda g: _extract_cc_crop(g, "largest", "zero"),
        lambda g: _extract_cc_crop(g, "largest", "mode"),
        lambda g: _extract_cc_crop(g, "smallest", "zero"),
        lambda g: _extract_cc_crop(g, "smallest", "mode"),
    ]

    matches: List[Callable[[np.ndarray], np.ndarray]] = []
    for pre in pre_ops:
        p_ins = [pre(x) for x in demo_ins]
        for _tname, d4 in _d4_transforms():
            t_ins = [d4(x) for x in p_ins]
            cmap = _fit_color_map(t_ins, demo_outs)
            if cmap is not None:
                matches.append(lambda x, pr=pre, f=d4, cm=cmap: _apply_color_map(f(pr(x)), cm))
                if len(matches) >= 2:
                    break
        if len(matches) >= 2:
            break

    preds = []
    for pair in task["test"]:
        tin = np.asarray(pair["input"], dtype=np.int32)
        a1 = matches[0](tin).tolist() if len(matches) >= 1 else pair["input"]
        a2 = matches[1](tin).tolist() if len(matches) >= 2 else pair["input"]
        preds.append({"attempt_1": a1, "attempt_2": a2})
    return preds


def solve_hodel_style_cpu_dsl(task: Mapping[str, Any]) -> List[Dict[str, List[List[int]]]]:
    """
    Lightweight pure-Python CPU enumerative DSL over canonical Hodel `arc-dsl`-style
    primitives (D4, foreground/CC crop, integer Kronecker upscaling, 2x2/3x3 tiling,
    horizontal/vertical mirror concatenation, separator-split boolean OR/AND/XOR/NOR/NAND,
    and exact color remapping), gated by 100% exact demonstration verification.
    """
    demos = task["train"]
    demo_ins = [np.asarray(d["input"], dtype=np.int32) for d in demos]
    demo_outs = [np.asarray(d["output"], dtype=np.int32) for d in demos]

    # Build pure geometric/structural unary transforms (domain-agnostic)
    unary_ops: List[Callable[[np.ndarray], np.ndarray]] = [
        lambda g: g,
        lambda g: _crop_foreground(g, "zero"),
        lambda g: _crop_foreground(g, "mode"),
        lambda g: _extract_cc_crop(g, "largest", "zero"),
        lambda g: _extract_cc_crop(g, "largest", "mode"),
        lambda g: _extract_cc_crop(g, "smallest", "zero"),
        lambda g: _extract_cc_crop(g, "smallest", "mode"),
        lambda g: np.kron(g, np.ones((2, 2), dtype=np.int32)),
        lambda g: np.kron(g, np.ones((3, 3), dtype=np.int32)),
        lambda g: np.tile(g, (2, 2)),
        lambda g: np.tile(g, (3, 3)),
        lambda g: np.tile(g, (1, 2)),
        lambda g: np.tile(g, (2, 1)),
        lambda g: np.hstack([g, np.fliplr(g)]),
        lambda g: np.hstack([np.fliplr(g), g]),
        lambda g: np.vstack([g, np.flipud(g)]),
        lambda g: np.vstack([np.flipud(g), g]),
        lambda g: np.vstack([np.hstack([g, np.fliplr(g)]), np.hstack([np.flipud(g), np.rot90(g, 2)])]),
        lambda g: np.kron((g != 0).astype(np.int32), g) if g.shape[0] * g.shape[0] <= 30 and g.shape[1] * g.shape[1] <= 30 else g,
        lambda g: g[::2, ::2] if g.shape[0] >= 2 and g.shape[1] >= 2 else g,
        lambda g: g[::3, ::3] if g.shape[0] >= 3 and g.shape[1] >= 3 else g,
    ]

    matches: List[Callable[[np.ndarray], np.ndarray]] = []
    # Stage 1: unary_op + D4 + exact color map
    for uop in unary_ops:
        try:
            u_ins = [uop(x) for x in demo_ins]
        except Exception:
            continue
        if any(x.shape[0] > 30 or x.shape[1] > 30 or x.size == 0 for x in u_ins):
            continue
        for _tname, d4 in _d4_transforms():
            t_ins = [d4(x) for x in u_ins]
            cmap = _fit_color_map(t_ins, demo_outs)
            if cmap is not None:
                matches.append(lambda x, u=uop, f=d4, cm=cmap: _apply_color_map(f(u(x)), cm))
                if len(matches) >= 2:
                    break
        if len(matches) >= 2:
            break

    # Stage 2: separator-split binary boolean ops (OR / AND / XOR / NOR / NAND)
    if len(matches) < 2:
        out_fg_colors = sorted(
            {int(c) for out in demo_outs for c in np.unique(out) if int(c) != 0}
        )
        fg_cands = out_fg_colors[:3] if out_fg_colors else [1]
        for split_kind in ("hsplit_sep", "vsplit_sep", "hsplit_even", "vsplit_even"):
            for op_kind in ("or", "and", "xor", "nor", "nand"):
                for fg_c in fg_cands:
                    outs_cand = [_binary_split_op(x, split_kind, op_kind, fg_c) for x in demo_ins]
                    if all(
                        c is not None and c.shape == gt.shape and bool(np.array_equal(c, gt))
                        for c, gt in zip(outs_cand, demo_outs)
                    ):
                        def _make_fn(sk: str, ok: str, fc: int) -> Callable[[np.ndarray], np.ndarray]:
                            def _fn(x: np.ndarray) -> np.ndarray:
                                res = _binary_split_op(x, sk, ok, fc)
                                return res if res is not None else x
                            return _fn

                        matches.append(_make_fn(split_kind, op_kind, fg_c))
                        if len(matches) >= 2:
                            break
                if len(matches) >= 2:
                    break
            if len(matches) >= 2:
                break

    preds = []
    for pair in task["test"]:
        tin = np.asarray(pair["input"], dtype=np.int32)
        a1 = matches[0](tin).tolist() if len(matches) >= 1 else pair["input"]
        a2 = matches[1](tin).tolist() if len(matches) >= 2 else pair["input"]
        preds.append({"attempt_1": a1, "attempt_2": a2})
    return preds


CPU_ARC1_BASELINES: Dict[str, Tuple[str, Callable[[Mapping[str, Any]], List[Dict[str, List[List[int]]]]]]] = {
    "input_copy_identity": ("Trivial unchanged-input floor (zero pretraining)", solve_input_copy),
    "d4_dihedral_color_map": ("8-way D4 dihedral symmetry + exact demo color-map search (CPU)", solve_d4_color_map),
    "bbox_crop_and_cc_d4": ("Foreground/CC crop (`scipy.ndimage.label`) + D4 + color map (CPU)", solve_bbox_crop_and_cc_d4),
    "hodel_style_cpu_dsl": ("Pure-Python CPU enumerative DSL (D4, crop, scale, tile, mirror, split-bool; exact demo gate)", solve_hodel_style_cpu_dsl),
}


def resolve_arc1_eval_dir(cli_dir: Optional[str] = None) -> Optional[Path]:
    cands: List[Path] = []
    if cli_dir:
        cands.append(Path(cli_dir))
    cands.extend(
        [
            ROOT_DIR / "data" / "ARC-AGI" / "data" / "evaluation",
            WORKSPACE_DIR / "brain-ai" / "data" / "arc_extracted" / "ARC-AGI-master" / "data" / "evaluation",
            WORKSPACE_DIR / "brain-ai" / "data" / "arc" / "evaluation",
        ]
    )
    for c in cands:
        if c.exists() and c.is_dir() and any(c.glob("*.json")):
            return c
    return None


def compute_dataset_manifest_sha256(eval_dir: Path, task_ids: Sequence[str]) -> str:
    h = hashlib.sha256()
    for tid in sorted(task_ids):
        fpath = eval_dir / f"{tid}.json"
        h.update(f"{tid}:{_sha256_file(fpath)}\n".encode("utf-8"))
    return h.hexdigest()


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Audit ARC-AGI-1 DarkSnail standalone-vs-S2 coupling and CPU external baselines."
    )
    parser.add_argument(
        "--arc1-eval-dir",
        type=str,
        default=None,
        help="Optional path to fchollet/ARC-AGI data/evaluation directory.",
    )
    parser.add_argument(
        "--output",
        type=str,
        default=str(ROOT_DIR / "results" / "arc1_external_baselines_summary.json"),
        help="Output JSON receipt path.",
    )
    parser.add_argument(
        "--smoke",
        action="store_true",
        help="Fast smoke mode (evaluates first 25 ARC-1 tasks if local dataset is available).",
    )
    parser.add_argument(
        "--no-write",
        action="store_true",
        help="Run audit and print summary without writing output JSON.",
    )
    return parser


def main(argv: Optional[Sequence[str]] = None) -> Dict[str, Any]:
    args = build_arg_parser().parse_args(argv)
    t_total0 = time.perf_counter_ns()

    sub_ds_path = ROOT_DIR / "results" / "submission_darksnail_v2.json"
    sub_s1_path = ROOT_DIR / "results" / "baselines" / "submission_s1_zero_shot.json"
    sub_s2_path = ROOT_DIR / "results" / "baselines" / "submission_s2_adapted.json"
    summary_path = ROOT_DIR / "results" / "darksnail_arc_evaluation_summary.json"

    sub_ds = json.loads(sub_ds_path.read_text(encoding="utf-8"))
    sub_s1 = json.loads(sub_s1_path.read_text(encoding="utf-8"))
    sub_s2 = json.loads(sub_s2_path.read_text(encoding="utf-8"))
    ds_eval_summary = json.loads(summary_path.read_text(encoding="utf-8"))

    all_tids = sorted(sub_ds.keys())
    if args.smoke:
        eval_tids = all_tids[:25]
    else:
        eval_tids = all_tids

    # 1. Submission-diff standalone vs brain-ai S2 coupling audit (works with or without ground-truth JSONs)
    modified_tids: List[str] = []
    inherited_s2_tids: List[str] = []
    for tid in eval_tids:
        if sub_ds[tid] != sub_s2[tid]:
            modified_tids.append(tid)
        else:
            inherited_s2_tids.append(tid)

    eval_dir = resolve_arc1_eval_dir(args.arc1_eval_dir)
    ground_truth_available = eval_dir is not None

    results_block: Dict[str, Any] = {}
    paired_stats: Dict[str, Any] = {}
    dataset_manifest_sha256: Optional[str] = None
    coupling_audit: Dict[str, Any] = {
        "n_tasks_audited": len(eval_tids),
        "tasks_modified_by_darksnail_gate": len(modified_tids),
        "tasks_falling_back_to_brain_ai_s2": len(inherited_s2_tids),
        "ground_truth_verified_locally": ground_truth_available,
    }

    if ground_truth_available and eval_dir is not None:
        tasks: Dict[str, Dict[str, Any]] = {}
        for tid in eval_tids:
            tasks[tid] = json.loads((eval_dir / f"{tid}.json").read_text(encoding="utf-8"))
        dataset_manifest_sha256 = compute_dataset_manifest_sha256(eval_dir, eval_tids)

        # Build strict standalone DarkSnail submission (when gate rejected, fallback to input copy, NOT brain-ai S2;
        # and when gate accepted, attempt_2 is also input copy, NOT brain-ai S2).
        sub_ds_standalone: Dict[str, List[Dict[str, List[List[int]]]]] = {}
        for tid in eval_tids:
            test_pairs = tasks[tid]["test"]
            if sub_ds[tid] != sub_s2[tid]:
                sub_ds_standalone[tid] = [
                    {
                        "attempt_1": sub_ds[tid][i]["attempt_1"],
                        "attempt_2": test_pairs[i]["input"],
                    }
                    for i in range(len(test_pairs))
                ]
            else:
                sub_ds_standalone[tid] = [
                    {
                        "attempt_1": test_pairs[i]["input"],
                        "attempt_2": test_pairs[i]["input"],
                    }
                    for i in range(len(test_pairs))
                ]

        # Score internal + standalone submissions
        submissions_to_score: List[Tuple[str, str, Dict[str, List[Dict[str, Any]]]]] = [
            ("system1_zero_shot", "Internal baseline (frozen S1 zero-shot)", sub_s1),
            ("brain_ai_s2_baseline", "Internal baseline (brain-ai S2 adapted)", sub_s2),
            (
                "darksnail_v2_standalone_no_s2",
                "DarkSnail V2 standalone TTA (input-copy fallback; ZERO brain-ai S2 coupling)",
                sub_ds_standalone,
            ),
            (
                "darksnail_v2_coupled_plus_s2",
                "DarkSnail V2 coupled with brain-ai S2 fallback (reproduces darksnail_arc_evaluation_summary.json)",
                sub_ds,
            ),
        ]

        strict_flags: Dict[str, Dict[str, bool]] = {}
        for key, desc, sub in submissions_to_score:
            frac_sum = 0.0
            strict_cnt = 0
            flags: Dict[str, bool] = {}
            for tid in eval_tids:
                fr, st = score_task_pass2(sub[tid], tasks[tid]["test"])
                frac_sum += fr
                strict_cnt += int(st)
                flags[tid] = st
            strict_flags[key] = flags
            ci_lo, ci_hi = wilson_ci(frac_sum, len(eval_tids))
            results_block[key] = {
                "description": desc,
                "source": "pinned_submission",
                "n_tasks": len(eval_tids),
                "fractional_score": round(frac_sum, 4),
                "fractional_pct": round(100.0 * frac_sum / max(1, len(eval_tids)), 3),
                "strict_tasks_solved": strict_cnt,
                "strict_pct": round(100.0 * strict_cnt / max(1, len(eval_tids)), 3),
                "wilson_95_ci_pct": [round(100.0 * ci_lo, 2), round(100.0 * ci_hi, 2)],
                "wall_time_sec": 0.0,
            }

        # Run live pure-CPU external baselines on exact same tasks
        for bname, (bdesc, solver_fn) in CPU_ARC1_BASELINES.items():
            bt0 = time.perf_counter_ns()
            frac_sum = 0.0
            strict_cnt = 0
            flags = {}
            solved_ids: List[str] = []
            for tid in eval_tids:
                preds = solver_fn(tasks[tid])
                fr, st = score_task_pass2(preds, tasks[tid]["test"])
                frac_sum += fr
                strict_cnt += int(st)
                flags[tid] = st
                if st:
                    solved_ids.append(tid)
            wall_s = (time.perf_counter_ns() - bt0) / 1e9
            strict_flags[bname] = flags
            ci_lo, ci_hi = wilson_ci(frac_sum, len(eval_tids))
            results_block[bname] = {
                "description": bdesc,
                "source": "live_cpu_external_baseline",
                "n_tasks": len(eval_tids),
                "fractional_score": round(frac_sum, 4),
                "fractional_pct": round(100.0 * frac_sum / max(1, len(eval_tids)), 3),
                "strict_tasks_solved": strict_cnt,
                "strict_pct": round(100.0 * strict_cnt / max(1, len(eval_tids)), 3),
                "wilson_95_ci_pct": [round(100.0 * ci_lo, 2), round(100.0 * ci_hi, 2)],
                "wall_time_sec": round(wall_s, 4),
                "strict_solved_tasks": solved_ids,
            }

        # Coupling breakdown counts
        s2_only_strict = sorted(
            tid
            for tid in eval_tids
            if strict_flags["brain_ai_s2_baseline"][tid]
            and not strict_flags["darksnail_v2_standalone_no_s2"][tid]
        )
        ds_standalone_strict = sorted(
            tid for tid in eval_tids if strict_flags["darksnail_v2_standalone_no_s2"][tid]
        )
        overlap_strict = sorted(
            tid
            for tid in eval_tids
            if strict_flags["brain_ai_s2_baseline"][tid]
            and strict_flags["darksnail_v2_standalone_no_s2"][tid]
        )
        coupling_audit.update(
            {
                "darksnail_standalone_strict_solved": len(ds_standalone_strict),
                "brain_ai_s2_only_inherited_strict_solved": len(s2_only_strict),
                "overlap_both_solved_strict": len(overlap_strict),
                "coupled_total_strict_solved": results_block["darksnail_v2_coupled_plus_s2"][
                    "strict_tasks_solved"
                ],
                "darksnail_standalone_strict_task_ids": ds_standalone_strict,
                "brain_ai_s2_only_inherited_task_ids": s2_only_strict,
            }
        )

        # Paired exact McNemar tests (via scipy.stats.binomtest)
        for target_key in ("darksnail_v2_standalone_no_s2", "darksnail_v2_coupled_plus_s2"):
            for ref_key in (
                "input_copy_identity",
                "d4_dihedral_color_map",
                "bbox_crop_and_cc_d4",
                "hodel_style_cpu_dsl",
                "brain_ai_s2_baseline",
            ):
                b_cnt = sum(
                    1
                    for tid in eval_tids
                    if strict_flags[target_key][tid] and not strict_flags[ref_key][tid]
                )
                c_cnt = sum(
                    1
                    for tid in eval_tids
                    if strict_flags[ref_key][tid] and not strict_flags[target_key][tid]
                )
                paired_stats[f"{target_key}_vs_{ref_key}"] = {
                    "gained_strict": b_cnt,
                    "lost_strict": c_cnt,
                    "net_strict_diff": b_cnt - c_cnt,
                    "exact_two_sided_mcnemar_p": exact_mcnemar_scipy(b_cnt, c_cnt),
                }
    else:
        # CI-safe fallback when local ARC-1 JSONs are absent: still verify pinned summary & diff counts
        results_block["pinned_summary_reference"] = ds_eval_summary.get("metrics", {})
        paired_stats["pinned_summary_mcnemar"] = ds_eval_summary.get("paired_mcnemar_tests", {})

    total_wall_s = (time.perf_counter_ns() - t_total0) / 1e9
    receipt: Dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "benchmark_suite": "arc_agi_1_external_baselines_and_coupling_audit",
        "git_commit": _git_commit(),
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "execution_tier": "cpu_local_deterministic",
        "environment": {
            "python_version": platform.python_version(),
            "platform": platform.platform(),
            "cpu_count": os.cpu_count(),
            "numpy_version": _pkg_version("numpy"),
            "scipy_version": _pkg_version("scipy"),
            "torch_version": _pkg_version("torch"),
            "submission_sha256": {
                "submission_darksnail_v2.json": _sha256_file(sub_ds_path),
                "submission_s1_zero_shot.json": _sha256_file(sub_s1_path),
                "submission_s2_adapted.json": _sha256_file(sub_s2_path),
            },
        },
        "protocol": {
            "dataset": "fchollet/ARC-AGI (v1, data/evaluation)",
            "evaluation_metric": "ARC Prize pass@2 (exact grid match, 2 attempts per test pair, fractional task averaging + strict all-pairs solve)",
            "smoke_mode": bool(args.smoke),
            "n_tasks": len(eval_tids),
            "dataset_manifest_sha256": dataset_manifest_sha256,
            "zero_leakage": True,
        },
        "results": {
            "coupling_audit": coupling_audit,
            "evaluated_methods": results_block,
            "published_literature_anchors": PUBLISHED_ARC1_LITERATURE_ANCHORS,
        },
        "paired_statistics": paired_stats,
        "summary": {
            "n_tasks_evaluated": len(eval_tids),
            "ground_truth_verified_locally": ground_truth_available,
            "darksnail_standalone_strict": coupling_audit.get("darksnail_standalone_strict_solved"),
            "darksnail_coupled_strict": coupling_audit.get("coupled_total_strict_solved"),
            "best_cpu_external_baseline": (
                max(
                    (
                        (k, v["strict_tasks_solved"])
                        for k, v in results_block.items()
                        if isinstance(v, dict) and v.get("source") == "live_cpu_external_baseline"
                    ),
                    key=lambda kv: kv[1],
                    default=(None, None),
                )[0]
                if ground_truth_available
                else None
            ),
            "best_cpu_external_strict": (
                max(
                    (
                        v["strict_tasks_solved"]
                        for v in results_block.values()
                        if isinstance(v, dict) and v.get("source") == "live_cpu_external_baseline"
                    ),
                    default=None,
                )
                if ground_truth_available
                else None
            ),
            "total_wall_time_sec": round(total_wall_s, 4),
        },
    }

    if not args.no_write:
        out_path = Path(args.output)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(receipt, indent=2), encoding="utf-8")

    print(
        f"ARC-AGI-1 External Audit ({len(eval_tids)} tasks, ground_truth={ground_truth_available}, "
        f"wall={total_wall_s:.2f}s):"
    )
    if ground_truth_available:
        print(
            f"  Coupling decomposition: standalone={coupling_audit['darksnail_standalone_strict_solved']}, "
            f"s2_only_inherited={coupling_audit['brain_ai_s2_only_inherited_strict_solved']}, "
            f"overlap={coupling_audit['overlap_both_solved_strict']}, "
            f"coupled={coupling_audit['coupled_total_strict_solved']}"
        )
        for k, v in results_block.items():
            print(
                f"  {k:32s}: frac={v['fractional_score']:6.2f}/{v['n_tasks']} "
                f"({v['fractional_pct']:5.2f}%) strict={v['strict_tasks_solved']:3d} "
                f"wall={v['wall_time_sec']:.3f}s"
            )
    else:
        print(
            f"  Ground-truth JSONs not present locally; verified submission diff "
            f"(modified={coupling_audit['tasks_modified_by_darksnail_gate']}, "
            f"inherited_s2={coupling_audit['tasks_falling_back_to_brain_ai_s2']})."
        )

    return receipt


if __name__ == "__main__":
    main()
