#!/usr/bin/env python3
"""
External Sparse-Attention & KV-Cache Compression Benchmark Suite for Project DarkSnail.
Part of Project DarkSnail (CC0-1.0 Public Domain).

Evaluates DarkSnail (`v0.3.0`, using the real committed `gemma4_31b_router_v5_dec2026.safetensors`
sidecar + Beltrami Block Bridge + Span-Shielded Decode) against canonical 2023-2026 external
baselines under strict iso-budget parity on Gemma-4-31B global-layer geometry traces (or live
Frozen-KV-Trace `.safetensors` bundles captured via `scripts/capture_gemma4_kv_trace.py`).

Prefill Baselines (exact row-matched / <= causal pair parity):
  - `darksnail_v5`, `window`, `streaming_llm_block`, `quest_block128`, `quest_page16`,
    `moba`, `minference_block`, `xattention_topk`, `exact_mass_oracle`
Decode Baselines (exact total active KV <= DarkSnail parity — zero free sinks/windows):
  - `darksnail_v5`, `streaming_llm_decode`, `h2o_decode`, `tova_decode`,
    `snapkv_maxpool_decode`, `snapkv_avgpool_decode`, `knorm_post_norm_decode`,
    `knorm_pre_norm_decode`, `expected_attention_decode`, `quest_decode_p128`,
    `quest_decode_p16`, `exact_oracle_decode`
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import importlib.metadata
import json
import math
import os
from pathlib import Path
import platform
import subprocess
import sys
import time
from types import SimpleNamespace
from typing import Any, Dict, List, Literal, Optional, Sequence, Tuple

import numpy as np
from scipy import stats as scipy_stats
import torch
import torch.nn.functional as F

_PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from darksnail.external_sparse_baselines import (
    BASELINE_REGISTRY,
    FROZEN_KV_TRACE_SCHEMA_VERSION,
    build_exact_mass_oracle_block_lists,
    build_minference_block_lists,
    build_moba_prefill_mask,
    build_quest_block_lists,
    build_quest_page16_prefill_mask,
    build_streaming_llm_block_lists,
    build_window_block_lists,
    build_xattention_block_lists,
    check_kvpress_available,
    decode_exact_oracle,
    decode_expected_attention,
    decode_h2o,
    decode_knorm,
    decode_quest,
    decode_snapkv,
    decode_streaming_llm,
    decode_tova,
    dense_sdpa_oracle,
    estimate_aux_metadata_bytes,
    evaluate_attention_metrics,
    exact_causal_pairs_from_mask,
    generate_synthetic_gemma4_trace,
    load_frozen_kv_trace,
    token_mask_from_block_lists,
    verify_decode_budget_parity,
    verify_prefill_budget_parity,
)
from darksnail.gemma4 import (
    GEMMA4_31B_SPEC,
    GLOBAL_LAYER_INDICES,
    SurgicalGemma4Attention,
)
from ultrametric.block_list import HAS_TRITON, build_block_lists
from ultrametric.block_sparse_kernel import (
    ROUTE_BLOCK,
    _repeat_kv,
    block_sparse_gemma4_prefill,
    compute_causal_budget,
    span_shielded_gemma4_decode,
)

RECEIPT_SCHEMA_VERSION = "darksnail.external_baselines.v1"
V5_SIDECAR_REL = Path("checkpoints") / "router_sidecars" / "gemma4_31b_router_v5_dec2026.safetensors"
SHA256SUMS_REL = Path("checkpoints") / "router_sidecars" / "SHA256SUMS.txt"


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _get_git_commit() -> str:
    try:
        out = subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=str(_PROJECT_ROOT),
            stderr=subprocess.DEVNULL,
            text=True,
        ).strip()
        return out or "unknown"
    except Exception:
        return "unknown"


def _load_v5_sidecar_tensors() -> Tuple[Dict[str, torch.Tensor], Dict[str, Any]]:
    """Loads committed `gemma4_31b_router_v5_dec2026.safetensors` and verifies SHA256SUMS.txt."""
    from safetensors.torch import load_file

    sidecar_path = _PROJECT_ROOT / V5_SIDECAR_REL
    if not sidecar_path.is_file():
        raise FileNotFoundError(f"Committed v5 router sidecar not found: {V5_SIDECAR_REL.as_posix()}")

    actual_sha = _sha256_file(sidecar_path)
    expected_sha: Optional[str] = None
    sums_path = _PROJECT_ROOT / SHA256SUMS_REL
    if sums_path.is_file():
        for line in sums_path.read_text(encoding="utf-8").splitlines():
            parts = line.strip().split()
            if len(parts) >= 2 and parts[1] == sidecar_path.name:
                expected_sha = parts[0]
                break

    verified = expected_sha is not None and actual_sha == expected_sha
    allow_unverified = os.environ.get("DARKSNAIL_ALLOW_UNVERIFIED_SIDECAR", "0") == "1"
    if expected_sha is not None and not verified and not allow_unverified:
        raise ValueError(
            f"SHA-256 mismatch on {sidecar_path.name}: expected {expected_sha}, got {actual_sha}"
        )

    tensors = load_file(str(sidecar_path), device="cpu")
    info = {
        "file": sidecar_path.name,
        "relative_path": V5_SIDECAR_REL.as_posix(),
        "size_bytes": int(sidecar_path.stat().st_size),
        "sha256": actual_sha,
        "sha256_expected": expected_sha,
        "sha256_verified": bool(verified),
    }
    return tensors, info


def _build_surgical_attention_with_v5(
    sidecar_tensors: Dict[str, torch.Tensor],
    *,
    layer_idx: int,
    route_block: int = ROUTE_BLOCK,
    local_window: int = 16,
    bridge_blocks: int = 4,
) -> SurgicalGemma4Attention:
    """Instantiates `SurgicalGemma4Attention` with `skip_proj_init=True` and strict-loads v5 router."""
    cfg = SimpleNamespace(
        hidden_size=GEMMA4_31B_SPEC.d_model,
        num_attention_heads=GEMMA4_31B_SPEC.num_attention_heads,
        num_key_value_heads=GEMMA4_31B_SPEC.num_key_value_heads_global,
        num_global_key_value_heads=GEMMA4_31B_SPEC.num_key_value_heads_global,
        head_dim=GEMMA4_31B_SPEC.head_dim_global,
        global_head_dim=GEMMA4_31B_SPEC.head_dim_global,
        attention_k_eq_v=True,
        partial_rotary_factor=GEMMA4_31B_SPEC.partial_rotary_factor,
        max_position_embeddings=GEMMA4_31B_SPEC.max_position_embeddings,
        surgical_p=2,
        surgical_tree_depth=5,
        surgical_kv_grouped_routing=True,
        surgical_route_block=int(route_block),
        surgical_attention_backend="block_sparse",
        surgical_darksnail_mode=True,
        surgical_local_window=int(local_window),
        surgical_darksnail_bridge_blocks=int(bridge_blocks),
        surgical_dlsa_min_blocks_per_leaf=0,
        surgical_swin_shift=False,
    )
    attn = SurgicalGemma4Attention(cfg, layer_idx=int(layer_idx), skip_proj_init=True)
    if layer_idx in GLOBAL_LAYER_INDICES:
        attn.patched_layer_idx = GLOBAL_LAYER_INDICES.index(layer_idx)
    prefix = f"layers.{int(layer_idx)}.self_attn.router."
    sd = {k[len(prefix) :]: v for k, v in sidecar_tensors.items() if k.startswith(prefix)}
    if not sd:
        # Snap to nearest global layer present in sidecar
        snapped = GEMMA4_31B_SPEC.snap_to_nearest_global_layer(layer_idx)
        prefix = f"layers.{snapped}.self_attn.router."
        sd = {k[len(prefix) :]: v for k, v in sidecar_tensors.items() if k.startswith(prefix)}
    attn.router.load_state_dict(sd, strict=True)
    attn.eval()
    return attn


def _eval_prefill_from_logits(
    logits_causal: torch.Tensor,
    dense_weights: torch.Tensor,
    v_exp: torch.Tensor,
    tok_mask: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Exact masked attention evaluation via dense-weight renormalization (`w_masked / sum(w_masked)`),
    returning `(out, row_mass)` so callers reuse exact captured probability mass without a second
    O(S^2) pass over `dense_weights`.
    """
    w_num = dense_weights.masked_fill(~tok_mask, 0.0)
    denom = w_num.sum(dim=-1, keepdim=True)
    if bool((denom < 1e-20).any().item()):
        masked = logits_causal.masked_fill(~tok_mask, float("-inf"))
        w = F.softmax(masked, dim=-1).nan_to_num(0.0)
    else:
        w = w_num / denom
    return torch.matmul(w, v_exp), denom.squeeze(-1)


def _decode_branch_ids_from_assignments(
    block_assignments: torch.Tensor, r: int, arity: int = 2
) -> torch.Tensor:
    """Encodes first `r` tree levels into integer branch IDs `(B, H, NB)` matching `SurgicalGemma4Attention`."""
    idx = block_assignments.argmax(dim=-1)[..., :r].to(torch.int64)  # (B, H, NB, r)
    powers = (int(arity) ** torch.arange(r - 1, -1, -1, device=idx.device, dtype=torch.int64)).view(1, 1, 1, r)
    return (idx * powers).sum(dim=-1)


def _reconstruct_darksnail_decode_mask(
    block_branch_id: torch.Tensor,
    shield_tokens: Optional[torch.Tensor],
    *,
    L_kv: int,
    H_q: int,
    route_block: int,
    local_window: int,
    sink_block: bool = True,
) -> torch.Tensor:
    """Reconstructs the EXACT `(B, H_q, L_kv)` boolean token mask attended by `span_shielded_gemma4_decode`."""
    B = block_branch_id.shape[0]
    dev = block_branch_id.device
    NB = (L_kv + route_block - 1) // route_block
    bb = block_branch_id[:, :, :NB]
    blk_mask = bb == bb[:, :, NB - 1 : NB]  # (B, H_blk, NB)
    if sink_block and NB > 0:
        blk_mask = blk_mask.clone()
        blk_mask[:, :, 0] = True
    if blk_mask.shape[1] != H_q:
        blk_mask = blk_mask.repeat_interleave(H_q // blk_mask.shape[1], dim=1)
    tok_mask = blk_mask.repeat_interleave(route_block, dim=-1)[..., :L_kv].clone()
    if local_window > 0:
        tok_mask[:, :, max(0, L_kv - local_window) :] = True
    if shield_tokens is not None and shield_tokens.numel() > 0:
        st = shield_tokens.to(device=dev, dtype=torch.long).clamp(0, L_kv - 1)
        if st.shape[1] != H_q:
            st = st.repeat_interleave(H_q // st.shape[1], dim=1)
        tok_mask.scatter_(-1, st, True)
    return tok_mask


def _run_decode_with_exact_per_head_budget(
    fn: Any,
    q_dec: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    target_counts: torch.Tensor,
    *,
    dispatch_gqa_mode: Literal["kv_grouped", "per_q_head"],
    **kwargs: Any,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Runs a decode baseline in a single vectorized call with strict per-head budget parity:
    - Under `kv_grouped`, uses each KV group's minimum DarkSnail active count across its G heads
      so EVERY head strictly satisfies `K_baseline[b, h] <= K_DarkSnail[b, h]` while keeping
      identical KV eviction decisions across the KV group.
    - Under `per_q_head`, passes each query head's exact `K_DarkSnail[b, h]` budget tensor.
    """
    B, H_q, _, _ = q_dec.shape
    H_kv = k.shape[1]
    g = H_q // H_kv
    if dispatch_gqa_mode == "kv_grouped" and H_q != H_kv:
        grp_min = target_counts.view(B, H_kv, g).amin(dim=-1, keepdim=True)
        b_vec = grp_min.expand(B, H_kv, g).reshape(B, H_q)
    else:
        b_vec = target_counts
    return fn(q_dec, k, v, budget=b_vec, **kwargs)


def _paired_wilcoxon_and_bootstrap(
    ds_vals: Sequence[float],
    base_vals: Sequence[float],
    *,
    seed: int = 20261209,
    n_boot: int = 2000,
) -> Dict[str, Any]:
    """Computes paired delta (DarkSnail - Baseline), Wilcoxon signed-rank p-value, and bootstrap 95% CI."""
    a = np.asarray(ds_vals, dtype=np.float64)
    b = np.asarray(base_vals, dtype=np.float64)
    valid = np.isfinite(a) & np.isfinite(b)
    a = a[valid]
    b = b[valid]
    n = int(a.size)
    if n == 0:
        return {"n": 0, "mean_delta": None, "median_delta": None, "ci95": [None, None], "wilcoxon_p_two_sided": None}

    diffs = a - b
    mean_d = float(np.mean(diffs))
    median_d = float(np.median(diffs))
    wins = int(np.sum(diffs > 1e-12))
    losses = int(np.sum(diffs < -1e-12))
    ties = int(n - wins - losses)

    rng = np.random.default_rng(int(seed))
    idx = rng.integers(0, n, size=(int(n_boot), n))
    boot_means = diffs[idx].mean(axis=1)
    ci_lo, ci_hi = float(np.percentile(boot_means, 2.5)), float(np.percentile(boot_means, 97.5))

    nz = diffs[np.abs(diffs) > 1e-12]
    if nz.size == 0:
        p_val = 1.0
    else:
        try:
            res = scipy_stats.wilcoxon(diffs, zero_method="wilcox", alternative="two-sided")
            p_val = float(res.pvalue)
        except Exception:
            p_val = 1.0

    return {
        "n": n,
        "darksnail_mean": float(np.mean(a)),
        "baseline_mean": float(np.mean(b)),
        "mean_delta": mean_d,
        "median_delta": median_d,
        "ci95": [ci_lo, ci_hi],
        "wins": wins,
        "losses": losses,
        "ties": ties,
        "wilcoxon_p_two_sided": p_val,
    }


def _discover_traces_from_dir(trace_dir: Path) -> List[Tuple[Dict[str, torch.Tensor], Dict[str, Any]]]:
    """Loads one or more SHA-256-verified Frozen-KV-Trace bundles from `trace_dir`."""
    traces: List[Tuple[Dict[str, torch.Tensor], Dict[str, Any]]] = []
    if (trace_dir / "manifest.json").is_file():
        tensors, manifest = load_frozen_kv_trace(trace_dir, verify_sha256=True)
        traces.append((tensors, manifest["metadata"]))
        return traces
    index_path = trace_dir / "trace_index.json"
    if index_path.is_file():
        idx = json.loads(index_path.read_text(encoding="utf-8"))
        for entry in idx.get("traces", []):
            sub = trace_dir / Path(str(entry["subdir"])).name
            tensors, manifest = load_frozen_kv_trace(sub, verify_sha256=True)
            traces.append((tensors, manifest["metadata"]))
        return traces
    for sub in sorted(trace_dir.iterdir()):
        if sub.is_dir() and (sub / "manifest.json").is_file():
            tensors, manifest = load_frozen_kv_trace(sub, verify_sha256=True)
            traces.append((tensors, manifest["metadata"]))
    if not traces:
        raise FileNotFoundError(f"No Frozen-KV-Trace manifest.json bundles found in {trace_dir.name}")
    return traces


def run_benchmark(
    *,
    smoke: bool = False,
    trace_dir: Optional[Path] = None,
    depths: Sequence[int] = (2, 3, 4, 5),
    gqa_modes: Sequence[Literal["kv_grouped", "per_q_head"]] = ("kv_grouped", "per_q_head"),
    seed: int = 20261209,
) -> Dict[str, Any]:
    """Executes the full external sparse-attention & KV-cache baseline suite on CPU."""
    t_start = time.perf_counter()
    sidecar_tensors, sidecar_info = _load_v5_sidecar_tensors()

    if trace_dir is not None:
        workloads = _discover_traces_from_dir(trace_dir)
        source_mode = str(workloads[0][1].get("source_mode", "frozen_kv_trace"))
    else:
        source_mode = "synthetic_gemma4"
        if smoke:
            specs = [
                {"seq_len": 1024, "layer_idx": 29, "num_needles": 1, "seed": seed},
            ]
        else:
            specs = [
                {"seq_len": 1024, "layer_idx": 5, "num_needles": 1, "seed": seed + 1},
                {"seq_len": 1024, "layer_idx": 29, "num_needles": 3, "seed": seed + 2},
                {"seq_len": 1024, "layer_idx": 41, "num_needles": 1, "seed": seed + 3},
                {"seq_len": 2048, "layer_idx": 59, "num_needles": 2, "seed": seed + 4},
            ]
        workloads = [
            generate_synthetic_gemma4_trace(
                seq_len=s["seq_len"],
                layer_idx=s["layer_idx"],
                num_needles=s["num_needles"],
                seed=s["seed"],
                compute_dense_reference=False,
            )
            for s in specs
        ]

    prefill_rows: List[Dict[str, Any]] = []
    decode_rows: List[Dict[str, Any]] = []
    sdpa_parity_checks: List[Dict[str, Any]] = []

    for w_idx, (tensors, meta) in enumerate(workloads):
        q = tensors["q"].float()
        k = tensors["k"].float()
        v = tensors["v"].float()
        q_dec = tensors.get("q_dec", q[:, :, -1:, :]).float()
        k_raw_log_norm = tensors.get("k_raw_log_norm", None)
        w_o_value_norms = tensors.get("w_o_value_norms", None)

        B, H_q, S, D = q.shape
        H_kv = k.shape[1]
        g = H_q // H_kv
        RB_cfg = int(meta.get("route_block", ROUTE_BLOCK))
        # Match SurgicalGemma4Attention._compute_qk_routing effective block size (`min(cfg_rb, S // 8)`)
        RB = max(1, min(RB_cfg, max(1, S // 8)) if S >= 8 else 1)
        sm_scale = float(meta.get("sm_scale", 1.0))
        layer_idx = int(meta.get("layer_idx", 29))
        needle_spans = meta.get("needle_spans", [])
        prope_ratio = float(meta.get("partial_rotary_factor", 0.25))
        rope_theta = float(meta.get("rope_theta", 1_000_000.0))
        prope_layout = str(meta.get("prope_layout", "hf_split_half"))
        task_name = str(meta.get("task", f"layer{layer_idx}_S{S}"))

        # Stock PyTorch SDPA dense oracle + precomputed causal logits & dense weights
        k_exp = _repeat_kv(k, g) if H_kv != H_q else k
        v_exp = _repeat_kv(v, g) if H_kv != H_q else v
        idx_s = torch.arange(S)
        causal_mask = idx_s.view(1, 1, S, 1) >= idx_s.view(1, 1, 1, S)
        logits_causal = (torch.matmul(q, k_exp.transpose(-2, -1)) * sm_scale).masked_fill(~causal_mask, float("-inf"))
        dense_weights = F.softmax(logits_causal, dim=-1).nan_to_num(0.0)
        dense_out_sdpa = dense_sdpa_oracle(q, k, v, sm_scale=sm_scale, is_causal=True)

        dec_logits = torch.matmul(q_dec, k_exp.transpose(-2, -1)) * sm_scale
        dense_dec_weights = F.softmax(dec_logits, dim=-1).nan_to_num(0.0)
        dense_dec_out_sdpa = dense_sdpa_oracle(q_dec, k, v, sm_scale=sm_scale, is_causal=False)

        # Verify saved dense reference parity if present
        if "dense_out_fp32" in tensors:
            ref_diff = float((tensors["dense_out_fp32"].float() - dense_out_sdpa).abs().max().item())
            assert ref_diff <= 1e-4, f"Dense SDPA oracle parity drift {ref_diff} > 1e-4"

        # Real committed v5 router + Beltrami shield on this global layer
        attn = _build_surgical_attention_with_v5(
            sidecar_tensors, layer_idx=layer_idx, route_block=RB, local_window=16, bridge_blocks=4
        )
        local_blocks = max(1, -(-16 // RB))
        with torch.no_grad():
            _, block_assignments, _ = attn._compute_qk_routing(
                q, k, tau=1.0, past_key_value=None, need_token_assignments=False
            )
            attn._update_darksnail_shield(q, k, k_kv=k, k_raw_log_norm=k_raw_log_norm)
            router_indices = block_assignments.argmax(dim=-1)  # (B, H_q, NB, levels)

        for r in depths:
            r_int = int(r)
            with torch.no_grad():
                bl_raw = build_block_lists(
                    router_indices,
                    req_depth=r_int,
                    is_causal=True,
                    sink_block=True,
                    local_blocks=local_blocks,
                    arity=2,
                )
                bl_ds = attn._apply_darksnail_block_bridge(bl_raw, RB, S, local_blocks)

            ds_pairs, ds_budget_frac = compute_causal_budget(bl_ds.counts, S, RB)
            ds_tok_mask = token_mask_from_block_lists(bl_ds, S, RB, is_causal=True)
            ds_pairs_check, _ = exact_causal_pairs_from_mask(ds_tok_mask)
            assert torch.allclose(ds_pairs, ds_pairs_check, atol=0.0), (
                f"BlockLists causal budget formula mismatch vs token mask at layer={layer_idx}, r={r_int}"
            )

            # Real DarkSnail block-sparse prefill kernel + parity check vs stock masked SDPA
            t0 = time.perf_counter_ns()
            ds_prefill_out = block_sparse_gemma4_prefill(
                q, k, v, bl_ds, route_block=RB, is_causal=True, sm_scale=sm_scale
            )
            ds_prefill_ms = (time.perf_counter_ns() - t0) / 1e6

            if w_idx == 0 and r_int == depths[0]:
                sdpa_masked_ds = dense_sdpa_oracle(
                    q, k, v, sm_scale=sm_scale, is_causal=False, attn_mask=ds_tok_mask
                )
                kernel_sdpa_diff = float((ds_prefill_out.float() - sdpa_masked_ds).abs().max().item())
                assert kernel_sdpa_diff <= 1e-4, f"DarkSnail prefill kernel vs SDPA diff={kernel_sdpa_diff}"
                sdpa_parity_checks.append(
                    {
                        "check": "darksnail_prefill_vs_stock_sdpa",
                        "layer_idx": layer_idx,
                        "seq_len": S,
                        "r": r_int,
                        "max_abs_diff": kernel_sdpa_diff,
                        "passed": True,
                    }
                )

            ds_prefill_metrics = evaluate_attention_metrics(
                ds_prefill_out,
                dense_out_sdpa,
                dense_weights,
                ds_tok_mask,
                needle_spans=needle_spans,
                tail_rows=min(32, S),
            )
            ds_budget_pct = float(ds_budget_frac.mean().item() * 100.0)

            # Precompute GQA-mode-invariant static prefill baselines once per (workload, depth)
            static_prefill_cache: Dict[str, Dict[str, Any]] = {}
            for s_name, s_bl in (
                ("window", build_window_block_lists(bl_ds.counts)),
                ("streaming_llm_block", build_streaming_llm_block_lists(bl_ds.counts)),
            ):
                t_s = time.perf_counter_ns()
                s_pairs, s_frac = compute_causal_budget(s_bl.counts, S, RB)
                verify_prefill_budget_parity(s_pairs, ds_pairs, name=s_name, atol=0.0)
                s_mask = token_mask_from_block_lists(s_bl, S, RB, is_causal=True)
                s_out, s_row_mass = _eval_prefill_from_logits(logits_causal, dense_weights, v_exp, s_mask)
                s_ms = (time.perf_counter_ns() - t_s) / 1e6
                s_metrics = evaluate_attention_metrics(
                    s_out,
                    dense_out_sdpa,
                    dense_weights,
                    s_mask,
                    needle_spans=needle_spans,
                    tail_rows=min(32, S),
                    precomputed_row_mass=s_row_mass,
                )
                static_prefill_cache[s_name] = {
                    "causal_budget_pct": float(s_frac.mean().item() * 100.0),
                    "budget_delta_pairs_max": float((s_pairs - ds_pairs).max().item()),
                    "budget_parity_verified": True,
                    "wall_ms": round(s_ms, 3),
                    "aux_metadata_bytes": estimate_aux_metadata_bytes(s_name, seq_len=S, h_kv=H_kv, h_q=H_q, head_dim=D, route_block=RB),
                    **s_metrics,
                }

            for gqa_mode in gqa_modes:
                # Record DarkSnail prefill row (DarkSnail v5 is always KV-grouped routed + Beltrami shield)
                prefill_rows.append(
                    {
                        "workload": task_name,
                        "layer_idx": layer_idx,
                        "seq_len": S,
                        "r": r_int,
                        "gqa_mode": gqa_mode,
                        "method": "darksnail_v5",
                        "causal_budget_pct": ds_budget_pct,
                        "budget_delta_pairs_max": 0.0,
                        "budget_parity_verified": True,
                        "wall_ms": round(ds_prefill_ms, 3),
                        "aux_metadata_bytes": estimate_aux_metadata_bytes("darksnail_v5", seq_len=S, h_kv=H_kv, h_q=H_q, head_dim=D, route_block=RB),
                        **ds_prefill_metrics,
                    }
                )
                for s_name, s_payload in static_prefill_cache.items():
                    prefill_rows.append(
                        {
                            "workload": task_name,
                            "layer_idx": layer_idx,
                            "seq_len": S,
                            "r": r_int,
                            "gqa_mode": gqa_mode,
                            "method": s_name,
                            **s_payload,
                        }
                    )

                # Build GQA-dependent iso-budget prefill external baselines
                bl_quest128 = build_quest_block_lists(q, k, bl_ds.counts, route_block=RB, gqa_mode=gqa_mode)
                bl_minf = build_minference_block_lists(q, k, bl_ds.counts, route_block=RB, gqa_mode=gqa_mode)
                bl_xattn = build_xattention_block_lists(
                    q, k, bl_ds.counts, route_block=RB, stride=8, sm_scale=sm_scale, gqa_mode=gqa_mode
                )
                bl_oracle = build_exact_mass_oracle_block_lists(
                    dense_weights, bl_ds.counts, h_kv=H_kv, route_block=RB, gqa_mode=gqa_mode
                )

                block_baselines: List[Tuple[str, Any]] = [
                    ("quest_block128", bl_quest128),
                    ("minference_block", bl_minf),
                    ("xattention_topk", bl_xattn),
                    ("exact_mass_oracle", bl_oracle),
                ]
                for b_name, bl_b in block_baselines:
                    t_b = time.perf_counter_ns()
                    b_pairs, b_frac = compute_causal_budget(bl_b.counts, S, RB)
                    verify_prefill_budget_parity(b_pairs, ds_pairs, name=b_name, atol=0.0)
                    b_mask = token_mask_from_block_lists(bl_b, S, RB, is_causal=True)
                    b_out, b_row_mass = _eval_prefill_from_logits(logits_causal, dense_weights, v_exp, b_mask)
                    b_ms = (time.perf_counter_ns() - t_b) / 1e6
                    metrics = evaluate_attention_metrics(
                        b_out,
                        dense_out_sdpa,
                        dense_weights,
                        b_mask,
                        needle_spans=needle_spans,
                        tail_rows=min(32, S),
                        precomputed_row_mass=b_row_mass,
                    )
                    prefill_rows.append(
                        {
                            "workload": task_name,
                            "layer_idx": layer_idx,
                            "seq_len": S,
                            "r": r_int,
                            "gqa_mode": gqa_mode,
                            "method": b_name,
                            "causal_budget_pct": float(b_frac.mean().item() * 100.0),
                            "budget_delta_pairs_max": float((b_pairs - ds_pairs).max().item()),
                            "budget_parity_verified": True,
                            "wall_ms": round(b_ms, 3),
                            "aux_metadata_bytes": estimate_aux_metadata_bytes(b_name, seq_len=S, h_kv=H_kv, h_q=H_q, head_dim=D, route_block=RB),
                            **metrics,
                        }
                    )

                # Token-level block-routed prefill baselines: MoBA & Quest Page-16
                for b_name, builder in (
                    (
                        "moba",
                        lambda: build_moba_prefill_mask(q, k, bl_ds.counts, route_block=RB, gqa_mode=gqa_mode),
                    ),
                    (
                        "quest_page16",
                        lambda: build_quest_page16_prefill_mask(
                            q, k, bl_ds.counts, route_block=RB, page_size=16, gqa_mode=gqa_mode
                        ),
                    ),
                ):
                    t_b = time.perf_counter_ns()
                    b_mask, b_pairs = builder()
                    verify_prefill_budget_parity(b_pairs, ds_pairs, name=b_name, atol=0.0)
                    b_out, b_row_mass = _eval_prefill_from_logits(logits_causal, dense_weights, v_exp, b_mask)
                    b_ms = (time.perf_counter_ns() - t_b) / 1e6
                    b_frac = b_pairs / float(S * (S + 1) / 2.0)
                    metrics = evaluate_attention_metrics(
                        b_out,
                        dense_out_sdpa,
                        dense_weights,
                        b_mask,
                        needle_spans=needle_spans,
                        tail_rows=min(32, S),
                        precomputed_row_mass=b_row_mass,
                    )
                    prefill_rows.append(
                        {
                            "workload": task_name,
                            "layer_idx": layer_idx,
                            "seq_len": S,
                            "r": r_int,
                            "gqa_mode": gqa_mode,
                            "method": b_name,
                            "causal_budget_pct": float(b_frac.mean().item() * 100.0),
                            "budget_delta_pairs_max": float((b_pairs - ds_pairs).max().item()),
                            "budget_parity_verified": True,
                            "wall_ms": round(b_ms, 3),
                            "aux_metadata_bytes": estimate_aux_metadata_bytes(b_name, seq_len=S, h_kv=H_kv, h_q=H_q, head_dim=D, route_block=RB),
                            **metrics,
                        }
                    )

            # ---- DECODE PHASE (strict K_active <= K_DarkSnail per head) ----
            block_branch_id = _decode_branch_ids_from_assignments(block_assignments, r=r_int, arity=2)
            shield_tokens = attn._darksnail_shield_tokens
            t_d = time.perf_counter_ns()
            ds_dec_out, ds_dec_stats = span_shielded_gemma4_decode(
                q_dec,
                k,
                v,
                block_branch_id=block_branch_id,
                shield_tokens=shield_tokens,
                r=r_int,
                local_window=16,
                sink_block=True,
                route_block=RB,
                sm_scale=sm_scale,
                return_stats=True,
            )
            ds_dec_ms = (time.perf_counter_ns() - t_d) / 1e6

            ds_dec_mask = _reconstruct_darksnail_decode_mask(
                block_branch_id,
                shield_tokens,
                L_kv=S,
                H_q=H_q,
                route_block=RB,
                local_window=16,
                sink_block=True,
            )
            ds_dec_counts = ds_dec_mask.sum(dim=-1)  # (B, H_q)
            if w_idx == 0 and r_int == depths[0]:
                sdpa_dec_ds = dense_sdpa_oracle(
                    q_dec, k, v, sm_scale=sm_scale, is_causal=False, attn_mask=ds_dec_mask.unsqueeze(2)
                )
                dec_parity_diff = float((ds_dec_out.float() - sdpa_dec_ds).abs().max().item())
                assert dec_parity_diff <= 1e-4, f"DarkSnail decode vs SDPA diff={dec_parity_diff}"
                sdpa_parity_checks.append(
                    {
                        "check": "darksnail_decode_vs_stock_sdpa",
                        "layer_idx": layer_idx,
                        "seq_len": S,
                        "r": r_int,
                        "max_abs_diff": dec_parity_diff,
                        "active_tokens_mean_kernel": float(ds_dec_stats["active_tokens_mean"]),
                        "active_tokens_mean_mask": float(ds_dec_counts.float().mean().item()),
                        "passed": True,
                    }
                )

            ds_dec_metrics = evaluate_attention_metrics(
                ds_dec_out,
                dense_dec_out_sdpa,
                dense_dec_weights,
                ds_dec_mask,
                needle_spans=needle_spans,
            )
            ds_active_mean = float(ds_dec_counts.float().mean().item())

            for gqa_mode in gqa_modes:
                decode_rows.append(
                    {
                        "workload": task_name,
                        "layer_idx": layer_idx,
                        "seq_len": S,
                        "r": r_int,
                        "gqa_mode": gqa_mode,
                        "method": "darksnail_v5",
                        "active_kv_mean": ds_active_mean,
                        "active_kv_pct": float(100.0 * ds_active_mean / S),
                        "budget_delta_tokens_max": 0,
                        "budget_parity_verified": True,
                        "wall_ms": round(ds_dec_ms, 3),
                        "aux_metadata_bytes": estimate_aux_metadata_bytes("darksnail_v5", seq_len=S, h_kv=H_kv, h_q=H_q, head_dim=D, route_block=RB),
                        **ds_dec_metrics,
                    }
                )

                decode_specs: List[Tuple[str, Any, Dict[str, Any]]] = [
                    ("streaming_llm_decode", decode_streaming_llm, {"n_sink": 4, "sm_scale": sm_scale}),
                    (
                        "h2o_decode",
                        decode_h2o,
                        {"prefill_weights": dense_weights, "recent_ratio": 0.5, "sm_scale": sm_scale, "gqa_mode": gqa_mode},
                    ),
                    (
                        "tova_decode",
                        decode_tova,
                        {"prefill_weights": dense_weights, "sm_scale": sm_scale, "gqa_mode": gqa_mode},
                    ),
                    (
                        "snapkv_maxpool_decode",
                        decode_snapkv,
                        {
                            "q_prefill": q,
                            "window_size": 32,
                            "kernel_size": 7,
                            "pooling": "max",
                            "sm_scale": sm_scale,
                            "gqa_mode": gqa_mode,
                        },
                    ),
                    (
                        "snapkv_avgpool_decode",
                        decode_snapkv,
                        {
                            "q_prefill": q,
                            "window_size": 32,
                            "kernel_size": 7,
                            "pooling": "avg",
                            "sm_scale": sm_scale,
                            "gqa_mode": gqa_mode,
                        },
                    ),
                    ("knorm_post_norm_decode", decode_knorm, {"use_pre_norm": False, "sm_scale": sm_scale}),
                    (
                        "knorm_pre_norm_decode",
                        decode_knorm,
                        {"k_raw_log_norm": k_raw_log_norm, "use_pre_norm": True, "sm_scale": sm_scale},
                    ),
                    (
                        "expected_attention_decode",
                        decode_expected_attention,
                        {
                            "q_prefill": q,
                            "n_sink": 4,
                            "future_horizon": 512,
                            "sm_scale": sm_scale,
                            "partial_rotary_factor": prope_ratio,
                            "rope_theta": rope_theta,
                            "prope_layout": prope_layout,
                            "w_o_value_norms": w_o_value_norms,
                            "gqa_mode": gqa_mode,
                        },
                    ),
                    ("quest_decode_p128", decode_quest, {"page_size": RB, "sm_scale": sm_scale, "gqa_mode": gqa_mode}),
                    ("quest_decode_p16", decode_quest, {"page_size": 16, "sm_scale": sm_scale, "gqa_mode": gqa_mode}),
                    ("exact_oracle_decode", decode_exact_oracle, {"sm_scale": sm_scale, "gqa_mode": gqa_mode}),
                ]

                for d_name, d_fn, d_kw in decode_specs:
                    if d_name == "knorm_pre_norm_decode" and k_raw_log_norm is None:
                        continue
                    t_b = time.perf_counter_ns()
                    d_out, d_mask = _run_decode_with_exact_per_head_budget(
                        d_fn, q_dec, k, v, ds_dec_counts, dispatch_gqa_mode=gqa_mode, **d_kw
                    )
                    d_ms = (time.perf_counter_ns() - t_b) / 1e6
                    verify_decode_budget_parity(d_mask, ds_dec_counts, name=d_name)
                    d_counts = d_mask.sum(dim=-1)
                    d_metrics = evaluate_attention_metrics(
                        d_out, dense_dec_out_sdpa, dense_dec_weights, d_mask, needle_spans=needle_spans
                    )
                    d_act_mean = float(d_counts.float().mean().item())
                    decode_rows.append(
                        {
                            "workload": task_name,
                            "layer_idx": layer_idx,
                            "seq_len": S,
                            "r": r_int,
                            "gqa_mode": gqa_mode,
                            "method": d_name,
                            "active_kv_mean": d_act_mean,
                            "active_kv_pct": float(100.0 * d_act_mean / S),
                            "budget_delta_tokens_max": int((d_counts - ds_dec_counts).max().item()),
                            "budget_parity_verified": True,
                            "wall_ms": round(d_ms, 3),
                            "aux_metadata_bytes": estimate_aux_metadata_bytes(d_name, seq_len=S, h_kv=H_kv, h_q=H_q, head_dim=D, route_block=RB),
                            **d_metrics,
                        }
                    )

    # ---- Paired Statistics (DarkSnail vs every external baseline under kv_grouped & per_q_head) ----
    def _build_paired_stats(rows: List[Dict[str, Any]], metrics: Sequence[str]) -> Dict[str, Any]:
        stats_out: Dict[str, Any] = {}
        for gm in gqa_modes:
            ds_map = {
                (r["workload"], r["layer_idx"], r["r"]): r
                for r in rows
                if r["gqa_mode"] == gm and r["method"] == "darksnail_v5"
            }
            methods = sorted({r["method"] for r in rows if r["gqa_mode"] == gm and r["method"] != "darksnail_v5"})
            gm_dict: Dict[str, Any] = {}
            for m_name in methods:
                m_map = {
                    (r["workload"], r["layer_idx"], r["r"]): r
                    for r in rows
                    if r["gqa_mode"] == gm and r["method"] == m_name
                }
                keys = sorted(set(ds_map) & set(m_map))
                gm_dict[m_name] = {
                    met: _paired_wilcoxon_and_bootstrap(
                        [ds_map[k][met] for k in keys],
                        [m_map[k][met] for k in keys],
                        seed=seed,
                    )
                    for met in metrics
                }
            stats_out[gm] = gm_dict
        return stats_out

    paired_prefill = _build_paired_stats(
        prefill_rows, ("tail_output_cosine", "tail_attn_mass_recall", "needle_mass_capture", "output_cosine")
    )
    paired_decode = _build_paired_stats(
        decode_rows, ("output_cosine", "attn_mass_recall", "needle_mass_capture")
    )

    # ---- Aggregate Summary Table per Method (kv_grouped primary) ----
    def _aggregate_summary(rows: List[Dict[str, Any]], phase: str) -> Dict[str, Any]:
        agg: Dict[str, Any] = {}
        for gm in gqa_modes:
            methods = sorted({r["method"] for r in rows if r["gqa_mode"] == gm})
            gm_agg: Dict[str, Any] = {}
            for m_name in methods:
                sub = [r for r in rows if r["gqa_mode"] == gm and r["method"] == m_name]
                entry: Dict[str, Any] = {
                    "n_runs": len(sub),
                    "training_regime": BASELINE_REGISTRY[m_name].training_regime if m_name in BASELINE_REGISTRY else "unknown",
                    "granularity": BASELINE_REGISTRY[m_name].granularity if m_name in BASELINE_REGISTRY else "unknown",
                    "output_cosine_mean": float(np.mean([r["output_cosine"] for r in sub])),
                    "attn_mass_recall_mean": float(np.mean([r["attn_mass_recall"] for r in sub])),
                    "needle_mass_capture_mean": float(
                        np.nanmean([r["needle_mass_capture"] for r in sub])
                    )
                    if any(math.isfinite(r["needle_mass_capture"]) for r in sub)
                    else None,
                    "budget_parity_all_passed": all(r["budget_parity_verified"] for r in sub),
                }
                if phase == "prefill":
                    entry["causal_budget_pct_mean"] = float(np.mean([r["causal_budget_pct"] for r in sub]))
                    entry["tail_output_cosine_mean"] = float(np.mean([r["tail_output_cosine"] for r in sub]))
                    entry["tail_attn_mass_recall_mean"] = float(np.mean([r["tail_attn_mass_recall"] for r in sub]))
                else:
                    entry["active_kv_pct_mean"] = float(np.mean([r["active_kv_pct"] for r in sub]))
                    entry["active_kv_mean"] = float(np.mean([r["active_kv_mean"] for r in sub]))
                gm_agg[m_name] = entry
            agg[gm] = gm_agg
        return agg

    total_wall_s = time.perf_counter() - t_start

    def _pkg_ver(name: str) -> str:
        try:
            return importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            return "not_installed"

    replay_device = workloads[0][0]["q"].device if workloads else torch.device("cpu")
    receipt: Dict[str, Any] = {
        "schema_version": RECEIPT_SCHEMA_VERSION,
        "benchmark_suite": "sparse_attention_external_baselines",
        "git_commit": _get_git_commit(),
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "execution_tier": "gpu_triton" if (replay_device.type == "cuda" and HAS_TRITON) else "cpu_pytorch_fallback",
        "environment": {
            "os": f"{platform.system()} {platform.release()}",
            "machine": platform.machine(),
            "python": platform.python_version(),
            "torch": torch.__version__,
            "scipy": _pkg_ver("scipy"),
            "numpy": _pkg_ver("numpy"),
            "safetensors": _pkg_ver("safetensors"),
            "cpu_threads": int(torch.get_num_threads()),
            "cuda_available": bool(torch.cuda.is_available()),
            "has_triton": bool(HAS_TRITON),
            "router_sidecar": sidecar_info,
            "optional_kvpress": check_kvpress_available(),
        },
        "protocol": {
            "smoke": bool(smoke),
            "trace_schema_version": FROZEN_KV_TRACE_SCHEMA_VERSION,
            "source_mode": source_mode,
            "gemma4_geometry": {
                "model_id": GEMMA4_31B_SPEC.model_id,
                "arxiv_ref": GEMMA4_31B_SPEC.arxiv_ref,
                "num_heads": GEMMA4_31B_SPEC.num_attention_heads,
                "num_kv_heads": GEMMA4_31B_SPEC.num_key_value_heads_global,
                "head_dim": GEMMA4_31B_SPEC.head_dim_global,
                "d_rope": GEMMA4_31B_SPEC.d_rope_global,
                "d_nope": GEMMA4_31B_SPEC.d_nope_global,
                "sm_scale": GEMMA4_31B_SPEC.attention_scale,
                "attention_k_eq_v": GEMMA4_31B_SPEC.attention_k_eq_v,
                "route_block": ROUTE_BLOCK,
            },
            "workloads": [
                {
                    "task": m.get("task"),
                    "layer_idx": m.get("layer_idx"),
                    "seq_len": m.get("seq_len"),
                    "needle_spans": m.get("needle_spans", []),
                    "source_mode": m.get("source_mode"),
                }
                for _, m in workloads
            ],
            "depths": [int(d) for d in depths],
            "gqa_modes": list(gqa_modes),
            "budget_matching_rules": {
                "prefill": "Row-matched exact causal pair parity (<= DarkSnail compute_causal_budget per head, atol=0).",
                "decode": "Exact total active KV parity (<= DarkSnail active tokens per head; sinks and observation windows strictly counted inside budget).",
            },
            "baseline_registry": {k: v.to_dict() for k, v in BASELINE_REGISTRY.items()},
        },
        "results": {
            "sdpa_parity_checks": sdpa_parity_checks,
            "prefill": prefill_rows,
            "decode": decode_rows,
        },
        "paired_statistics": {
            "prefill_vs_darksnail": paired_prefill,
            "decode_vs_darksnail": paired_decode,
        },
        "summary": {
            "total_wall_seconds": round(total_wall_s, 3),
            "all_budget_parity_verified": all(r["budget_parity_verified"] for r in prefill_rows)
            and all(r["budget_parity_verified"] for r in decode_rows),
            "all_sdpa_parity_passed": all(c["passed"] for c in sdpa_parity_checks),
            "prefill_by_method": _aggregate_summary(prefill_rows, "prefill"),
            "decode_by_method": _aggregate_summary(decode_rows, "decode"),
        },
    }
    return receipt


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Benchmark DarkSnail vs external sparse-attention & KV-cache baselines.")
    parser.add_argument("--smoke", action="store_true", help="Fast CI smoke run (1 trace x 2 depths).")
    parser.add_argument("--no-write", action="store_true", help="Run without writing JSON output.")
    parser.add_argument(
        "--output",
        type=str,
        default="results/sparse_attention_external_baselines.json",
        help="Output JSON receipt path (relative to repo root or absolute).",
    )
    parser.add_argument(
        "--trace-dir",
        type=str,
        default=None,
        help="Optional directory of Frozen-KV-Trace `.safetensors` bundle(s) to replay.",
    )
    parser.add_argument("--depths", type=str, default=None, help="Comma-separated tree depths (default: 2,3,4,5 or 3,5 for --smoke).")
    parser.add_argument(
        "--gqa-modes",
        type=str,
        default=None,
        help="Comma-separated GQA modes (default: kv_grouped,per_q_head or kv_grouped for --smoke).",
    )
    parser.add_argument("--seed", type=int, default=20261209, help="Deterministic RNG seed.")
    args = parser.parse_args(argv)

    if args.depths is not None:
        depths = [int(x.strip()) for x in args.depths.split(",") if x.strip()]
    else:
        depths = [5] if args.smoke else [2, 3, 4, 5]

    if args.gqa_modes is not None:
        gqa_modes = [x.strip() for x in args.gqa_modes.split(",") if x.strip()]
    else:
        gqa_modes = ["kv_grouped"] if args.smoke else ["kv_grouped", "per_q_head"]
    for gm in gqa_modes:
        if gm not in ("kv_grouped", "per_q_head"):
            raise ValueError(f"Unsupported GQA mode: {gm}")

    trace_path = Path(args.trace_dir) if args.trace_dir else None
    receipt = run_benchmark(
        smoke=bool(args.smoke),
        trace_dir=trace_path,
        depths=depths,
        gqa_modes=gqa_modes,  # type: ignore[arg-type]
        seed=int(args.seed),
    )

    if not args.no_write:
        out_path = Path(args.output)
        if not out_path.is_absolute():
            out_path = _PROJECT_ROOT / out_path
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(receipt, indent=2, sort_keys=False) + "\n", encoding="utf-8")

    # Concise stdout summary (zero local path leaks)
    print(
        json.dumps(
            {
                "schema_version": receipt["schema_version"],
                "execution_tier": receipt["execution_tier"],
                "total_wall_seconds": receipt["summary"]["total_wall_seconds"],
                "all_budget_parity_verified": receipt["summary"]["all_budget_parity_verified"],
                "all_sdpa_parity_passed": receipt["summary"]["all_sdpa_parity_passed"],
                "prefill_kv_grouped": receipt["summary"]["prefill_by_method"].get("kv_grouped", {}),
                "decode_kv_grouped": receipt["summary"]["decode_by_method"].get("kv_grouped", {}),
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
