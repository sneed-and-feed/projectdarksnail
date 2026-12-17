"""
darksnail.window_expand: Contiguous-Window Expansion (`EXPAND=W` / Rank-Tiered `W1:W2:W3`)
and Disjoint 3-Point Morse-MAD Isolated-Peak Shielding for Long-Context KV Routing.

Key Properties:
1. Uniform (`"12"` or `12`) and Rank-Tiered (`"16:8:4"`) Contiguous-Window Expansion:
   - Expands top-scoring block peaks into contiguous windows, recovering full multi-block
     spans around semantic signposts while coalescing Cold-KV memory reads into long
     contiguous runs.
   - Rank-tiered specs (`"W1:W2:W3"`) allocate wider windows to top-ranked peaks and
     tighter windows to lower-rank peaks, preventing attribution bleed from weak hits.
2. Disjoint 3-Point Discrete Morse + Strided Robust MAD Peak Shielding (`morse_shield > 0`):
   - Rescues isolated high-prominence needles buried below broad semantic score plateaus
     without raising `k` (zero OOD softmax dilution).
   - Strictly invariant to positive affine score rescaling (`a * s + b, a > 0`) and
     vanishes identically on flat plateaus and monotone ramps.
3. Exact Cardinality & Zero-Duplicate Pigeonhole Guarantee:
   - Always emits strictly `min(k, N)` pairwise-distinct valid block indices in `[0, N)`,
     preserving all valid `pinned_blocks` even on degenerate inputs (`N < k`, flat arrays,
     monotone ramps, `NaN`, `-inf`).
"""

from __future__ import annotations

from typing import Any, Dict, List, Sequence, Tuple, Union

import numpy as np
import torch


_VALID_SCORE_FLOOR: float = -1e30


def parse_expand_spec(expand_spec: Union[int, str, Sequence[int]]) -> Tuple[int, ...]:
    """
    Parses a uniform or rank-tiered expansion specification into a tuple of positive widths.

    Examples:
        - `12` or `"12"` -> `(12,)`
        - `"16:8:4"` or `(16, 8, 4)` -> `(16, 8, 4)`
    """
    if isinstance(expand_spec, bool):
        raise ValueError("expand_spec must be a positive int, colon string, or int sequence, not bool")
    if isinstance(expand_spec, int):
        if expand_spec < 1:
            raise ValueError(f"expand_spec width must be >= 1, got {expand_spec}")
        return (int(expand_spec),)
    if isinstance(expand_spec, str):
        stripped = expand_spec.strip()
        if not stripped:
            raise ValueError("expand_spec string must be non-empty")
        parts = [p.strip() for p in stripped.split(":")]
        widths: List[int] = []
        for p in parts:
            if not p:
                raise ValueError(f"Invalid empty tier in expand_spec: {expand_spec!r}")
            w = int(p)
            if w < 1:
                raise ValueError(f"All widths in expand_spec must be >= 1, got {w} in {expand_spec!r}")
            widths.append(w)
        return tuple(widths)
    if isinstance(expand_spec, Sequence):
        if len(expand_spec) == 0:
            raise ValueError("expand_spec sequence must be non-empty")
        widths_seq: List[int] = []
        for x in expand_spec:
            if isinstance(x, bool):
                raise ValueError("expand_spec elements must be integers, not bool")
            w = int(x)
            if w < 1:
                raise ValueError(f"All widths in expand_spec must be >= 1, got {w}")
            widths_seq.append(w)
        return tuple(widths_seq)
    raise TypeError(f"Unsupported expand_spec type: {type(expand_spec).__name__}")


def detect_morse_mad_peaks(
    scores_row: np.ndarray,
    morse_width: int = 4,
) -> Tuple[np.ndarray, np.ndarray, float, float]:
    """
    Vectorized 256-sample strided robust Median/MAD + bilateral local-detrended
    3-point discrete Morse strict peak detector.

    Returns:
        `(peak_indices_desc, z_scores_desc, median, robust_scale)`
    """
    s = np.asarray(scores_row, dtype=np.float64).reshape(-1)
    N = int(s.shape[0])
    empty_i = np.empty((0,), dtype=np.int64)
    empty_f = np.empty((0,), dtype=np.float64)
    if N < 3:
        return empty_i, empty_f, 0.0, 1e-6

    valid = np.isfinite(s) & (s > _VALID_SCORE_FLOOR)

    # 1. 256-sample strided robust median & MAD
    num_strided = min(256, N)
    sample_idx = (np.arange(num_strided, dtype=np.int64) * N) // num_strided
    sample_valid = valid[sample_idx]
    u = s[sample_idx[sample_valid]]
    n_s = int(u.shape[0])
    if n_s < 3:
        return empty_i, empty_f, 0.0, 1e-6

    u_sorted = np.sort(u)
    med = float(u_sorted[n_s // 2])
    devs = np.abs(u_sorted - med)
    devs_sorted = np.sort(devs)
    mad = float(devs_sorted[n_s // 2])
    if mad > 1e-6:
        scale = 1.4826 * mad
    else:
        scale = max(float(np.mean(devs)), 1e-6)

    # 2. Strict 3-point discrete Morse interior maxima: s[i] > s[i-1], s[i] > s[i+1], s[i] > med
    mid_valid = valid[1:-1] & valid[:-2] & valid[2:]
    s_l1 = s[:-2]
    s_c = s[1:-1]
    s_r1 = s[2:]
    is_peak = mid_valid & (s_c > s_l1) & (s_c > s_r1) & (s_c > med)
    cand_idx = np.nonzero(is_peak)[0] + 1
    if cand_idx.size == 0:
        return empty_i, empty_f, med, scale

    # 3. Bilateral shoulder baseline at detrend radius r = min(max(1, N // 4), max(4, W))
    W_m = max(1, int(morse_width))
    radius = min(max(1, N // 4), max(4, W_m))

    left_pos = cand_idx - radius
    right_pos = cand_idx + radius

    left_in = left_pos >= 0
    left_safe = np.where(left_in, left_pos, cand_idx - 1)
    use_left_r = left_in & valid[left_safe]
    s_left = np.where(use_left_r, s[left_safe], s[cand_idx - 1])

    right_in = right_pos < N
    right_safe = np.where(right_in, right_pos, cand_idx + 1)
    use_right_r = right_in & valid[right_safe]
    s_right = np.where(use_right_r, s[right_safe], s[cand_idx + 1])

    prom = s[cand_idx] - np.maximum(s_left, s_right)
    keep = prom > 0.0
    if not np.any(keep):
        return empty_i, empty_f, med, scale

    peaks = cand_idx[keep]
    z_morse = prom[keep] / scale

    # Sort descending by z_morse, tie-break by raw score descending, then index ascending
    order = np.lexsort((peaks, -s[peaks], -z_morse))
    return peaks[order].astype(np.int64), z_morse[order].astype(np.float64), med, scale


def _select_contiguous_subslice(
    unselected_window: List[int],
    center_peak: int,
    need: int,
) -> List[int]:
    """Selects `need` elements from `unselected_window` keeping `center_peak` centered & contiguous."""
    m = len(unselected_window)
    if need >= m:
        return unselected_window
    if need <= 0:
        return []
    # Find index of center_peak (or nearest element) inside unselected_window
    try:
        c_pos = unselected_window.index(center_peak)
    except ValueError:
        c_pos = min(range(m), key=lambda i: abs(unselected_window[i] - center_peak))
    start = max(0, min(c_pos - (need - 1) // 2, m - need))
    return unselected_window[start : start + need]


def _expand_single_row(
    scores_row: np.ndarray,
    k: int,
    widths: Tuple[int, ...],
    morse_shield: int,
    morse_width: int,
    pinned_blocks: Sequence[int],
    sort_output: bool = True,
) -> Tuple[np.ndarray, Dict[str, int]]:
    """Core single-row contiguous window expansion + disjoint Morse-MAD shield."""
    s = np.asarray(scores_row, dtype=np.float64).reshape(-1)
    N = int(s.shape[0])
    k_eff = min(max(0, int(k)), N)
    if k_eff == 0:
        return np.empty((0,), dtype=np.int64), {
            "k_eff": 0,
            "pinned_count": 0,
            "global_count": 0,
            "morse_slots": 0,
            "morse_peaks_admitted": 0,
            "fallback_count": 0,
        }

    # Edge case N <= k: return every unique index in [0, N) directly (0 duplicates)
    if k_eff == N:
        all_idx = np.arange(N, dtype=np.int64)
        return all_idx, {
            "k_eff": N,
            "pinned_count": sum(1 for b in set(int(x) for x in pinned_blocks) if 0 <= b < N),
            "global_count": N,
            "morse_slots": 0,
            "morse_peaks_admitted": 0,
            "fallback_count": 0,
        }

    valid = np.isfinite(s) & (s > _VALID_SCORE_FLOOR)
    rank_scores = np.where(valid, s, -np.inf)
    # Stable descending sort; NaN/-inf pushed to tail, equal scores break ties by ascending index
    order = np.argsort(-rank_scores, kind="mergesort")

    selected = np.zeros((N,), dtype=np.bool_)
    out: List[int] = []

    # 1. Pin requested blocks first (e.g., sink block 0)
    for raw_b in pinned_blocks:
        b = int(raw_b)
        if 0 <= b < N and not selected[b] and len(out) < k_eff:
            selected[b] = True
            out.append(b)
    pinned_count = len(out)
    rem_budget = k_eff - pinned_count

    # 2. Reserve disjoint Morse-MAD shield budget M_eff = floor(M / W_m) * W_m
    W_m = max(1, int(morse_width))
    if int(morse_shield) > 0 and rem_budget > 0 and N >= W_m:
        m_cap = min(int(morse_shield), rem_budget)
        n_morse_peaks = m_cap // W_m
        m_eff = n_morse_peaks * W_m
    else:
        n_morse_peaks = 0
        m_eff = 0

    k_global = rem_budget - m_eff
    target_global = pinned_count + k_global

    # 3. Global contiguous-window expansion (uniform W or rank-tiered W1:W2:...:WT)
    num_tiers = len(widths)
    tier_cum: List[int] = []
    acc = pinned_count
    base_tier = k_global // num_tiers
    rem_tier = k_global % num_tiers
    for t in range(num_tiers):
        acc += base_tier + (1 if t < rem_tier else 0)
        tier_cum.append(acc)

    if k_global > 0:
        if num_tiers == 1 and widths[0] == 1:
            for idx_val in order:
                if len(out) >= target_global:
                    break
                p = int(idx_val)
                if not selected[p]:
                    selected[p] = True
                    out.append(p)
        else:
            tier_ptr = 0
            for idx_val in order:
                cur_len = len(out)
                if cur_len >= target_global:
                    break
                p = int(idx_val)
                if selected[p]:
                    continue
                while tier_ptr + 1 < num_tiers and cur_len >= tier_cum[tier_ptr]:
                    tier_ptr += 1
                w_cur = min(widths[tier_ptr], N)
                lead = (w_cur - 1) // 2
                w_s = max(0, min(p - lead, N - w_cur))
                w_e = w_s + w_cur

                cand = [j for j in range(w_s, w_e) if not selected[j]]
                if not cand:
                    continue
                need = target_global - cur_len
                if len(cand) > need:
                    cand = _select_contiguous_subslice(cand, p, need)
                for j in cand:
                    selected[j] = True
                    out.append(j)
    global_count = len(out) - pinned_count

    # 4. Disjoint 3-point Morse-MAD isolated-peak shield (strictly disjoint from P U G)
    morse_slots = 0
    morse_peaks_admitted = 0
    if m_eff > 0 and n_morse_peaks > 0:
        peaks_desc, _, _, _ = detect_morse_mad_peaks(s, morse_width=W_m)
        lead_m = (W_m - 1) // 2
        for p_val in peaks_desc:
            if morse_slots + W_m > m_eff:
                break
            p = int(p_val)
            w_s = max(0, min(p - lead_m, N - W_m))
            w_e = w_s + W_m
            if not selected[w_s:w_e].any():
                selected[w_s:w_e] = True
                out.extend(range(w_s, w_e))
                morse_slots += W_m
                morse_peaks_admitted += 1

    # 5. Pigeonhole fallback backfill so output cardinality == k_eff strictly with 0 duplicates
    fallback_count = 0
    if len(out) < k_eff:
        need = k_eff - len(out)
        for idx_val in order:
            p = int(idx_val)
            if not selected[p]:
                selected[p] = True
                out.append(p)
                fallback_count += 1
                need -= 1
                if need == 0:
                    break

    res = np.asarray(out, dtype=np.int64)
    if sort_output:
        res.sort()
    return res, {
        "k_eff": k_eff,
        "pinned_count": pinned_count,
        "global_count": global_count,
        "morse_slots": morse_slots,
        "morse_peaks_admitted": morse_peaks_admitted,
        "fallback_count": fallback_count,
    }


def expand_top_k_blocks_contiguous(
    scores: torch.Tensor,
    k: int,
    expand_spec: Union[int, str, Sequence[int]] = "12",
    morse_shield: int = 0,
    morse_width: int = 4,
    pinned_blocks: Sequence[int] = (0,),
    *,
    sort_output: bool = True,
    return_stats: bool = False,
) -> Union[torch.Tensor, Tuple[torch.Tensor, Dict[str, Any]]]:
    """
    Contiguous-Window Block Expansion (`EXPAND=W` uniform or rank-tiered `W1:W2:W3`)
    with optional Disjoint 3-Point Morse-MAD Isolated-Peak Shielding.

    Args:
        scores: PyTorch tensor of block scores with shape `(N,)`, `(H, N)`, or `(B, H, N)`
            on CPU or CUDA.
        k: Target block selection budget (output cardinality is strictly `min(k, N)` with
            `0` duplicates and `0` OOD softmax dilution).
        expand_spec: Uniform width (`"12"` or `12`) or rank-tiered colon spec (`"16:8:4"`
            or `(16, 8, 4)` — wider windows for top-ranked peaks, tighter for lower-rank peaks).
        morse_shield: Total slot budget reserved for disjoint Morse-MAD isolated-peak windows
            (`0` disables shielding; `M_eff = (morse_shield // morse_width) * morse_width`).
        morse_width: Contiguous window width `W_m >= 1` around each rescued Morse peak.
        pinned_blocks: Block indices always preserved if in `[0, N)` (default `(0,)` for sink).
        sort_output: If True (default), returns block IDs sorted ascending per row.
        return_stats: If True, returns `(selected_ids, stats_dict)`.

    Returns:
        `selected_ids`: `torch.long` tensor on `scores.device` of shape `(k_eff,)`,
            `(H, k_eff)`, or `(B, H, k_eff)` where `k_eff = min(k, N)`.
    """
    if not isinstance(scores, torch.Tensor):
        scores_t = torch.as_tensor(scores)
    else:
        scores_t = scores

    if scores_t.dim() not in (1, 2, 3):
        raise ValueError(
            f"Expected scores tensor of shape (N,), (H, N), or (B, H, N), got {tuple(scores_t.shape)}"
        )
    if int(k) < 0:
        raise ValueError(f"k must be >= 0, got {k}")

    widths = parse_expand_spec(expand_spec)
    orig_device = scores_t.device
    orig_shape = scores_t.shape
    N = int(orig_shape[-1])
    k_eff = min(int(k), N)

    flat = scores_t.detach().to(device="cpu", dtype=torch.float64).reshape(-1, N).numpy()
    num_rows = int(flat.shape[0])

    out_np = np.empty((num_rows, k_eff), dtype=np.int64)
    total_morse_slots = 0
    total_morse_peaks = 0
    total_fallback = 0

    for r in range(num_rows):
        row_ids, row_info = _expand_single_row(
            flat[r],
            k=k_eff,
            widths=widths,
            morse_shield=int(morse_shield),
            morse_width=int(morse_width),
            pinned_blocks=pinned_blocks,
            sort_output=sort_output,
        )
        out_np[r] = row_ids
        total_morse_slots += row_info["morse_slots"]
        total_morse_peaks += row_info["morse_peaks_admitted"]
        total_fallback += row_info["fallback_count"]

    out_shape = (*orig_shape[:-1], k_eff)
    out_tensor = torch.from_numpy(out_np).reshape(out_shape).to(device=orig_device, dtype=torch.long)

    if not return_stats:
        return out_tensor

    burst = measure_contiguous_burst_stats(out_tensor)
    stats: Dict[str, Any] = {
        "k_requested": int(k),
        "k_effective": k_eff,
        "widths": widths,
        "num_rows": num_rows,
        "morse_slots_mean": float(total_morse_slots) / max(1, num_rows),
        "morse_peaks_admitted_mean": float(total_morse_peaks) / max(1, num_rows),
        "fallback_slots_mean": float(total_fallback) / max(1, num_rows),
        "burst_stats": burst,
    }
    return out_tensor, stats


def _runs_from_1d(ids_1d: Sequence[int]) -> Tuple[int, List[Tuple[int, int]]]:
    if len(ids_1d) == 0:
        return 0, []
    uniq = sorted({int(x) for x in ids_1d})
    runs: List[Tuple[int, int]] = []
    start = uniq[0]
    length = 1
    for b in uniq[1:]:
        if b == start + length:
            length += 1
        else:
            runs.append((start, length))
            start = b
            length = 1
    runs.append((start, length))
    return len(uniq), runs


def measure_contiguous_burst_stats(
    block_ids: Union[Sequence[int], np.ndarray, torch.Tensor],
) -> Dict[str, Any]:
    """
    Measures contiguous run structure and Cold-KV coalescing efficiency for selected block IDs.

    Accepts 1D `(K,)` sequences/arrays/tensors or batched `(H, K)` / `(B, H, K)` tensors.

    Returns a dict containing:
      - `num_blocks`: mean unique block count per row (int for 1D)
      - `run_count`: mean contiguous run count per row (int for 1D)
      - `mean_run_length`: mean blocks per contiguous run (`num_blocks / run_count`)
      - `max_run_length`: mean longest contiguous run length per row (int for 1D)
      - `coalesce_ratio`: transfer reduction factor `num_blocks / run_count` (`>= 1.0`)
      - `coalescing_efficiency`: `1.0 - run_count / num_blocks` in `[0.0, 1.0)`
      - `num_rows`: number of rows evaluated
      - `runs`: list of `(start, length)` tuples (for 1D input only)
    """
    if isinstance(block_ids, torch.Tensor):
        arr = block_ids.detach().to(device="cpu").numpy()
    elif isinstance(block_ids, np.ndarray):
        arr = block_ids
    else:
        arr = np.asarray(list(block_ids), dtype=np.int64)

    if arr.ndim == 0:
        arr = arr.reshape(1)

    if arr.ndim == 1:
        n_uniq, runs = _runs_from_1d(arr.tolist())
        run_cnt = len(runs)
        mean_len = float(n_uniq) / float(run_cnt) if run_cnt > 0 else 0.0
        max_len = max((rl for _, rl in runs), default=0)
        ratio = float(n_uniq) / float(run_cnt) if run_cnt > 0 else 1.0
        eff = max(0.0, 1.0 - (float(run_cnt) / float(n_uniq))) if n_uniq > 0 else 0.0
        return {
            "num_blocks": n_uniq,
            "run_count": run_cnt,
            "mean_run_length": mean_len,
            "max_run_length": max_len,
            "coalesce_ratio": ratio,
            "coalescing_efficiency": eff,
            "num_rows": 1,
            "runs": runs,
        }

    flat = arr.reshape(-1, arr.shape[-1])
    num_rows = int(flat.shape[0])
    if num_rows == 0:
        return {
            "num_blocks": 0.0,
            "run_count": 0.0,
            "mean_run_length": 0.0,
            "max_run_length": 0.0,
            "coalesce_ratio": 1.0,
            "coalescing_efficiency": 0.0,
            "num_rows": 0,
        }

    sum_blocks = 0.0
    sum_runs = 0.0
    sum_mean_len = 0.0
    sum_max_len = 0.0
    sum_ratio = 0.0
    sum_eff = 0.0

    for r in range(num_rows):
        n_uniq, runs = _runs_from_1d(flat[r].tolist())
        run_cnt = len(runs)
        mean_len = float(n_uniq) / float(run_cnt) if run_cnt > 0 else 0.0
        max_len = float(max((rl for _, rl in runs), default=0))
        ratio = float(n_uniq) / float(run_cnt) if run_cnt > 0 else 1.0
        eff = max(0.0, 1.0 - (float(run_cnt) / float(n_uniq))) if n_uniq > 0 else 0.0
        sum_blocks += float(n_uniq)
        sum_runs += float(run_cnt)
        sum_mean_len += mean_len
        sum_max_len += max_len
        sum_ratio += ratio
        sum_eff += eff

    inv = 1.0 / float(num_rows)
    return {
        "num_blocks": sum_blocks * inv,
        "run_count": sum_runs * inv,
        "mean_run_length": sum_mean_len * inv,
        "max_run_length": sum_max_len * inv,
        "coalesce_ratio": sum_ratio * inv,
        "coalescing_efficiency": sum_eff * inv,
        "num_rows": num_rows,
    }


__all__ = [
    "parse_expand_spec",
    "detect_morse_mad_peaks",
    "expand_top_k_blocks_contiguous",
    "measure_contiguous_burst_stats",
]
