#!/usr/bin/env python3
"""
DarkSnail V2 Comprehensive External Oracle Parity & Microbenchmark Suite.
Part of Project DarkSnail V2 (CC0-1.0 Public Domain).

Pins DarkSnail's mathematical, topological, spectral, statistical, native Rust SIMD,
and block-sparse attention kernels against objective external reference libraries:
  1. PyTorch stock F.scaled_dot_product_attention(..., enable_gqa=True) &
     torch.nn.attention.flex_attention (BlockMask.from_kv_blocks with explicit causal
     mask_mod) across S in {256, 640, 1024, 2048} and r in {2, 3, 4, 5}, exercising
     apply_darksnail_block_bridge (NB >= 5), prefill (HiLS off/on), and decode
     (base, JSSA, CVSA, CertKV, KVFetch).
  2. scipy.fft.dct / dctn (type=2) vs DarkSnail DCT-II bases (readout.py, gemma4.py, shell.py).
  3. scipy.linalg.solve & expm vs Rank-2 SO(16) Cayley rotor (arc3.py),
     cayley_stiefel_step (gemma4.py), SkewSymmetricTriadOperator & SlowFastTriadCascade (readout.py).
  4. scipy.stats (median_abs_deviation, mannwhitneyu, binomtest, wilcoxon, permutation_test,
     wasserstein_distance) vs DarkSnail Morse-MAD, AUROC, McNemar, permutation, and W1 functions.
  5. scipy.sparse / networkx / scipy.optimize / scipy.ndimage / scipy.linalg (null_space, orth,
     pinv, svd, eigh) vs TopoCompress PPR, simplex-box projection, COBS, JSSA, Hungarian NumPy
     fallback, Tarjan SCC, Betti-1 cavities, 2D connected components BFS fallback, Petri invariants,
     TiK tangent projector, and incremental H1 sheaf obstruction.
  6. Native darksnail_sparse_rs C-ABI parity, RNG isolation, external fp64/SciPy parity, and
     genuine time.perf_counter_ns() microbenchmarks (warmup >= 5, trials >= 30; median_us, iqr_us,
     p95_us, real speedup -- never synthetic).

Emits results/external_oracle_parity_receipts.json using the unified pinned-receipt schema
with zero local filesystem path leaks.
"""

from __future__ import annotations

import argparse
import ctypes
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import platform
import random
import subprocess
import sys
import time
import warnings
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import networkx as nx
import numpy as np
import scipy
import scipy.fft as sfft
import scipy.linalg as sla
import scipy.ndimage as ndi
import scipy.optimize as sopt
import scipy.sparse as sp
import scipy.sparse.csgraph as csgraph
import scipy.special as sspec
import scipy.stats as sstats
import torch
import torch.nn.functional as F
from torch.nn.attention.flex_attention import BlockMask, flex_attention

_PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

import darksnail._sparse_native as sn
import darksnail.arc3 as a3
import darksnail.gemma4 as g4
import darksnail.longbench as lb
import darksnail.readout as ro
import darksnail.shell as sh
from ultrametric.block_list import (
    HAS_TRITON,
    block_list_attention,
    block_mask_reference,
    build_block_lists,
    build_transposed_block_lists,
    masked_reference_attention,
    token_mask_from_blocks,
)
from ultrametric.block_sparse_kernel import (
    BlockLists,
    ROUTE_BLOCK,
    apply_darksnail_block_bridge,
    block_sparse_gemma4_prefill,
    build_jssa_block_sketches,
    compute_causal_budget,
    compute_hils_causal_landmarks,
    compute_jssa_projection,
    span_shielded_gemma4_decode,
)


# ============================================================================
# Shared Utilities: Environment, Git Commit, Hashing, Genuine Timing
# ============================================================================

def _git_commit() -> str:
    try:
        res = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=str(_PROJECT_ROOT),
            capture_output=True,
            text=True,
            check=False,
        )
        if res.returncode == 0 and res.stdout.strip():
            return res.stdout.strip()
    except Exception:
        pass
    return "unknown"


def _sidecar_sha256_manifest() -> Dict[str, str]:
    sidecar_dir = _PROJECT_ROOT / "checkpoints" / "router_sidecars"
    digests: Dict[str, str] = {}
    if not sidecar_dir.is_dir():
        return digests
    for fp in sorted(sidecar_dir.glob("*.safetensors")):
        h = hashlib.sha256()
        with open(fp, "rb") as f:
            for chunk in iter(lambda: f.read(1 << 20), b""):
                h.update(chunk)
        digests[fp.name] = h.hexdigest()
    return digests


def _collect_environment(device: torch.device) -> Dict[str, Any]:
    lib = sn.find_or_build_sparse_cdylib()
    native_loaded = lib is not None
    live_arena_bytes = int(lib.sparse_route_arena_size()) if lib is not None else int(ctypes.sizeof(sn.CSparseRouteArena))
    live_arena_align = int(lib.sparse_route_arena_align()) if lib is not None else 64

    versions: Dict[str, str] = {
        "python": platform.python_version(),
        "torch": str(torch.__version__),
        "scipy": str(scipy.__version__),
        "numpy": str(np.__version__),
        "networkx": str(nx.__version__),
    }
    try:
        import safetensors

        versions["safetensors"] = str(safetensors.__version__)
    except Exception:
        versions["safetensors"] = "not_installed"

    return {
        "os": platform.system(),
        "machine": platform.machine(),
        "device": str(device),
        "cuda_available": bool(torch.cuda.is_available()),
        "has_triton": bool(HAS_TRITON),
        "torch_num_threads": int(torch.get_num_threads()),
        "native_cdylib_loaded": bool(native_loaded),
        "live_sparse_route_arena_bytes": live_arena_bytes,
        "live_sparse_route_arena_align": live_arena_align,
        "ctypes_sparse_route_arena_bytes": int(ctypes.sizeof(sn.CSparseRouteArena)),
        "library_versions": versions,
        "router_sidecar_sha256": _sidecar_sha256_manifest(),
    }


def _execution_tier(device: torch.device) -> str:
    if device.type == "cuda" and HAS_TRITON:
        return "gpu_triton"
    if device.type == "cuda":
        return "gpu_pytorch_fallback"
    return "cpu_pytorch_fallback"


def _bench_us(
    fn: Callable[[], Any],
    *,
    warmup: int,
    trials: int,
    device: Optional[torch.device] = None,
) -> Dict[str, float]:
    """Wall-clock timing via time.perf_counter_ns(); returns median, IQR, p95 in microseconds."""
    is_cuda = device is not None and device.type == "cuda"
    for _ in range(max(1, int(warmup))):
        fn()
    if is_cuda:
        torch.cuda.synchronize(device)

    samples_us: List[float] = []
    for _ in range(max(1, int(trials))):
        if is_cuda:
            torch.cuda.synchronize(device)
        t0 = time.perf_counter_ns()
        fn()
        if is_cuda:
            torch.cuda.synchronize(device)
        t1 = time.perf_counter_ns()
        samples_us.append((t1 - t0) / 1000.0)

    arr = np.asarray(samples_us, dtype=np.float64)
    q25, med, q75, p95 = np.percentile(arr, [25.0, 50.0, 75.0, 95.0])
    return {
        "median_us": round(float(med), 3),
        "iqr_us": round(float(q75 - q25), 3),
        "p95_us": round(float(p95), 3),
        "min_us": round(float(arr.min()), 3),
        "ops_per_sec": round(float(1e6 / max(med, 1e-9)), 1),
        "warmup": int(warmup),
        "trials": int(trials),
    }


def _block_lists_to_bool_mask(bl: BlockLists, nb: int) -> torch.Tensor:
    B, H, _ = bl.counts.shape
    bm = torch.zeros((B, H, nb, nb), dtype=torch.bool, device=bl.lists.device)
    for b_i in range(B):
        for h_i in range(H):
            for q_i in range(nb):
                cnt = int(bl.counts[b_i, h_i, q_i].item())
                if cnt > 0:
                    bm[b_i, h_i, q_i, bl.lists[b_i, h_i, q_i, :cnt].long()] = True
    return bm


def _eager_flex_attention_from_csr(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    bl_rep: BlockLists,
    *,
    route_block: int,
    seq_len: int,
    scale: float,
    causal: bool = True,
) -> Tuple[torch.Tensor, BlockMask]:
    """
    Pins DarkSnail CSR BlockLists (counts, lists) against PyTorch FlexAttention:
    1. Builds BlockMask directly via BlockMask.from_kv_blocks(..., BLOCK_SIZE=route_block, seq_lengths=(S, S)).
    2. Extracts bmask.to_dense().bool() (which converts CSR -> (B, H, NB, NB) block occupancy).
    3. Passes explicit mask_mod enforcing BOTH token-level causality (qi >= ki, avoiding the
       diagonal-block dense-leak pitfall) AND block membership (required by eager unfused
       CPU flex_attention, which evaluates mask_mod over the materialized score grid).
    """
    raw_bmask = BlockMask.from_kv_blocks(
        kv_num_blocks=bl_rep.counts.to(torch.int32),
        kv_indices=bl_rep.lists.to(torch.int32),
        BLOCK_SIZE=route_block,
        mask_mod=(lambda b, h, qi, ki: qi >= ki) if causal else None,
        seq_lengths=(seq_len, seq_len),
    )
    bmask_dense = raw_bmask.to_dense().bool()

    def _mask_mod(b, h, qi, ki):
        blk_ok = bmask_dense[b, h, qi // route_block, ki // route_block]
        return (qi >= ki) & blk_ok if causal else blk_ok

    bmask = BlockMask.from_kv_blocks(
        kv_num_blocks=bl_rep.counts.to(torch.int32),
        kv_indices=bl_rep.lists.to(torch.int32),
        BLOCK_SIZE=route_block,
        mask_mod=_mask_mod,
        seq_lengths=(seq_len, seq_len),
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        out = flex_attention(q, k, v, block_mask=bmask, scale=scale, enable_gqa=True)
    return out, raw_bmask


# ============================================================================
# Suite 1: Attention Kernels vs Stock F.sdpa & FlexAttention
# ============================================================================

def run_suite_01_attention_oracles(
    device: torch.device,
    *,
    smoke: bool = False,
) -> Dict[str, Any]:
    seq_lens = (256, 640) if smoke else (256, 640, 1024, 2048)
    depths = (2, 5) if smoke else (2, 3, 4, 5)
    RB = ROUTE_BLOCK
    B, H_q, H_kv, D = 1, 8, 4, 64
    G = H_q // H_kv
    local_blocks = 1
    sm_scale = 1.0 / math.sqrt(D)

    prefill_cases: List[Dict[str, Any]] = []
    max_prefill_sdpa_f32 = 0.0
    max_prefill_flex_f32 = 0.0
    max_prefill_sdpa_bf16 = 0.0
    bridge_exercised_count = 0
    all_bridge_budget_ok = True
    all_csr_bmask_exact = True

    # 1A. Prefill (HiLS OFF) across S x r vs F.sdpa AND FlexAttention
    for S in seq_lens:
        NB = (S + RB - 1) // RB
        for r in depths:
            gen = torch.Generator(device="cpu")
            gen.manual_seed(1000 + S * 13 + r)
            q = torch.randn((B, H_q, S, D), generator=gen, dtype=torch.float32).to(device)
            k = torch.randn((B, H_kv, S, D), generator=gen, dtype=torch.float32).to(device)
            v = torch.randn((B, H_kv, S, D), generator=gen, dtype=torch.float32).to(device)
            br = torch.randint(0, 2, (B, H_kv, NB, r), generator=gen, dtype=torch.int32).to(device)

            bl_pre = build_block_lists(br, r, is_causal=True, sink_block=True, local_blocks=local_blocks, arity=2)
            sal = torch.randn((B, H_kv, S), generator=gen, dtype=torch.float32).to(device)
            bl_kv = apply_darksnail_block_bridge(
                bl_pre, route_block=RB, seq_len=S, local_blocks=local_blocks, token_salience=sal, bridge_blocks=4
            )

            bridge_active = NB >= local_blocks + 4
            if bridge_active:
                bridge_exercised_count += 1
            pairs_pre, _ = compute_causal_budget(bl_pre.counts, S, route_block=RB)
            pairs_post, _ = compute_causal_budget(bl_kv.counts, S, route_block=RB)
            delta_budget = float((pairs_post - pairs_pre).max().item())
            blocks_conserved = int(bl_pre.counts.sum().item()) == int(bl_kv.counts.sum().item())
            if delta_budget > 0.0 or not blocks_conserved:
                all_bridge_budget_ok = False

            bl_rep = BlockLists(
                bl_kv.lists.repeat_interleave(G, dim=1),
                bl_kv.counts.repeat_interleave(G, dim=1),
                bl_kv.max_count,
            )
            bm = _block_lists_to_bool_mask(bl_rep, NB)
            tok_mask = token_mask_from_blocks(bm, route_block=RB, seq_len=S, is_causal=True)

            out_ds = block_sparse_gemma4_prefill(
                q, k, v, bl_rep, route_block=RB, is_causal=True, sm_scale=sm_scale, enable_hils_landmark=False
            )
            out_sdpa = F.scaled_dot_product_attention(
                q, k, v, attn_mask=tok_mask, scale=sm_scale, enable_gqa=True
            )
            err_sdpa = float((out_ds - out_sdpa).abs().max().item())
            max_prefill_sdpa_f32 = max(max_prefill_sdpa_f32, err_sdpa)

            # FlexAttention oracle (run on S <= 1024 for all r, and S=2048 for r in {2, 5} to keep CPU runtime lean)
            run_flex = (S <= 1024) or (r in (2, 5))
            err_flex: Optional[float] = None
            csr_match: Optional[bool] = None
            if run_flex:
                out_flex, raw_bmask = _eager_flex_attention_from_csr(
                    q, k, v, bl_rep, route_block=RB, seq_len=S, scale=sm_scale, causal=True
                )
                err_flex = float((out_ds - out_flex).abs().max().item())
                csr_match = bool(torch.equal(raw_bmask.to_dense().bool(), bm))
                max_prefill_flex_f32 = max(max_prefill_flex_f32, err_flex)
                all_csr_bmask_exact = bool(all_csr_bmask_exact and csr_match)

            # bfloat16 check at S in {256, 640}
            err_bf16: Optional[float] = None
            if S <= 640:
                q_bf = q.to(torch.bfloat16)
                k_bf = k.to(torch.bfloat16)
                v_bf = v.to(torch.bfloat16)
                out_ds_bf = block_sparse_gemma4_prefill(
                    q_bf, k_bf, v_bf, bl_rep, route_block=RB, is_causal=True, sm_scale=sm_scale
                )
                out_sdpa_bf = F.scaled_dot_product_attention(
                    q_bf.float(), k_bf.float(), v_bf.float(), attn_mask=tok_mask, scale=sm_scale, enable_gqa=True
                ).to(torch.bfloat16)
                err_bf16 = float((out_ds_bf.float() - out_sdpa_bf.float()).abs().max().item())
                max_prefill_sdpa_bf16 = max(max_prefill_sdpa_bf16, err_bf16)

            prefill_cases.append(
                {
                    "S": S,
                    "NB": NB,
                    "r": r,
                    "bridge_exercised": bridge_active,
                    "delta_budget_causal": delta_budget,
                    "blocks_conserved": blocks_conserved,
                    "max_abs_err_vs_sdpa_fp32": err_sdpa,
                    "max_abs_err_vs_flex_fp32": err_flex,
                    "flex_csr_blockmask_exact": csr_match,
                    "max_abs_err_vs_sdpa_bf16": err_bf16,
                    "passed": bool(
                        err_sdpa <= 1.0e-5
                        and (err_flex is None or err_flex <= 1.0e-5)
                        and (csr_match is None or csr_match)
                        and (err_bf16 is None or err_bf16 <= 1.0e-2)
                        and delta_budget <= 0.0
                        and blocks_conserved
                    ),
                }
            )

    # Explicit FlexAttention diagonal-block causal pitfall verification (#7)
    gen_pit = torch.Generator(device="cpu").manual_seed(777)
    q_p = torch.randn((1, 4, 256, 32), generator=gen_pit)
    k_p = torch.randn((1, 2, 256, 32), generator=gen_pit)
    v_p = torch.randn((1, 2, 256, 32), generator=gen_pit)
    br_p = torch.zeros((1, 2, 2, 2), dtype=torch.int32)
    bl_p = build_block_lists(br_p, 2, is_causal=True, sink_block=True, local_blocks=1, arity=2)
    bl_p_rep = BlockLists(bl_p.lists.repeat_interleave(2, 1), bl_p.counts.repeat_interleave(2, 1), bl_p.max_count)
    out_ds_p = block_sparse_gemma4_prefill(q_p, k_p, v_p, bl_p_rep, route_block=128, is_causal=True, sm_scale=1.0 / math.sqrt(32))
    out_flex_causal, _ = _eager_flex_attention_from_csr(q_p, k_p, v_p, bl_p_rep, route_block=128, seq_len=256, scale=1.0 / math.sqrt(32), causal=True)
    out_flex_nocausal, _ = _eager_flex_attention_from_csr(q_p, k_p, v_p, bl_p_rep, route_block=128, seq_len=256, scale=1.0 / math.sqrt(32), causal=False)
    pitfall_with_causal_err = float((out_ds_p - out_flex_causal).abs().max().item())
    pitfall_without_causal_err = float((out_ds_p - out_flex_nocausal).abs().max().item())

    # 1B. Prefill with HiLS Causal Landmarks ON vs augmented F.sdpa oracle
    hils_seq_lens = (256, 640) if smoke else (256, 640, 1024)
    hils_cases: List[Dict[str, Any]] = []
    max_hils_err = 0.0
    for S in hils_seq_lens:
        NB = (S + RB - 1) // RB
        for hils_w in (1.0, 0.75):
            gen = torch.Generator(device="cpu").manual_seed(2000 + S + int(hils_w * 100))
            q = torch.randn((B, H_q, S, D), generator=gen, dtype=torch.float32).to(device)
            k = torch.randn((B, H_kv, S, D), generator=gen, dtype=torch.float32).to(device)
            v = torch.randn((B, H_kv, S, D), generator=gen, dtype=torch.float32).to(device)
            br = torch.randint(0, 2, (B, H_kv, NB, 4), generator=gen, dtype=torch.int32).to(device)
            bl_kv = build_block_lists(br, 4, is_causal=True, sink_block=True, local_blocks=1, arity=2)
            sal = torch.randn((B, H_kv, S), generator=gen, dtype=torch.float32).to(device)
            bl_kv = apply_darksnail_block_bridge(bl_kv, route_block=RB, seq_len=S, local_blocks=1, token_salience=sal, bridge_blocks=4)
            bl_rep = BlockLists(bl_kv.lists.repeat_interleave(G, 1), bl_kv.counts.repeat_interleave(G, 1), bl_kv.max_count)

            out_hils = block_sparse_gemma4_prefill(
                q, k, v, bl_rep, route_block=RB, is_causal=True, sm_scale=sm_scale,
                enable_hils_landmark=True, hils_landmark_weight=hils_w,
            )

            # Independent augmented F.sdpa oracle (tokens + unrouted antecedent block mean landmarks)
            k_lm, v_lm = compute_hils_causal_landmarks(k, v, route_block=RB)
            k_aug = torch.cat([k, k_lm], dim=-2)
            v_aug = torch.cat([v, v_lm], dim=-2)
            bm = _block_lists_to_bool_mask(bl_rep, NB)
            tok_mask = token_mask_from_blocks(bm, route_block=RB, seq_len=S, is_causal=True)

            qb_of_tok = torch.arange(S, device=device) // RB
            kb_idx = torch.arange(NB, device=device).view(1, 1, 1, NB)
            lm_allowed = (kb_idx < qb_of_tok.view(1, 1, S, 1)) & (~bm[:, :, qb_of_tok, :])

            add_mask = torch.full((B, H_q, S, S + NB), float("-inf"), dtype=torch.float32, device=device)
            add_mask[:, :, :, :S] = torch.where(tok_mask, torch.zeros(1, device=device), torch.full((1,), float("-inf"), device=device))
            lm_bias = math.log(max(float(hils_w), 1e-12))
            add_mask[:, :, :, S:] = torch.where(lm_allowed, torch.full((1,), lm_bias, device=device), torch.full((1,), float("-inf"), device=device))

            out_sdpa_hils = F.scaled_dot_product_attention(
                q, k_aug, v_aug, attn_mask=add_mask, scale=sm_scale, enable_gqa=True
            )
            err = float((out_hils - out_sdpa_hils).abs().max().item())
            max_hils_err = max(max_hils_err, err)
            hils_cases.append({"S": S, "hils_landmark_weight": hils_w, "max_abs_err_vs_sdpa": err, "passed": bool(err <= 1.0e-5)})

    # 1C. Decode (Base, JSSA, CVSA, CertKV, KVFetch) vs Stock F.sdpa
    decode_seq_lens = (256, 640) if smoke else (256, 640, 1024, 2048)
    decode_modes: Dict[str, Any] = {}
    max_decode_err = 0.0
    for S in decode_seq_lens:
        NB = (S + RB - 1) // RB
        gen = torch.Generator(device="cpu").manual_seed(3000 + S)
        q_d = torch.randn((B, H_q, 1, D), generator=gen, dtype=torch.float32).to(device)
        k_c = torch.randn((B, H_kv, S, D), generator=gen, dtype=torch.float32).to(device)
        v_c = torch.randn((B, H_kv, S, D), generator=gen, dtype=torch.float32).to(device)
        bb = torch.randint(0, 4, (B, H_kv, NB), generator=gen, dtype=torch.int32).to(device)
        shield = torch.randint(0, S, (B, H_q, 16), generator=gen, dtype=torch.long).to(device)

        # Mode 1: Base block-direct decode (sink + local + block_branch_id + shield_tokens)
        out_base = span_shielded_gemma4_decode(
            q_d, k_c, v_c, block_branch_id=bb, shield_tokens=shield,
            local_window=16, sink_block=True, route_block=RB, sm_scale=sm_scale,
        )
        # Reconstruct exact ground-truth boolean token mask for F.sdpa
        mask_base = torch.zeros((B, H_q, S), dtype=torch.bool, device=device)
        mask_base[:, :, :min(RB, S)] = True
        mask_base[:, :, max(0, S - 16):] = True
        bb_q = bb.repeat_interleave(G, dim=1)
        blk_match = bb_q == bb_q[:, :, NB - 1 : NB]
        for b_i in range(B):
            for h_i in range(H_q):
                for nb_i in range(NB):
                    if bool(blk_match[b_i, h_i, nb_i].item()):
                        mask_base[b_i, h_i, nb_i * RB : min(S, (nb_i + 1) * RB)] = True
        mask_base.scatter_(-1, shield, True)
        out_sdpa_base = F.scaled_dot_product_attention(
            q_d, k_c, v_c, attn_mask=mask_base.unsqueeze(2), scale=sm_scale, enable_gqa=True
        )
        err_base = float((out_base - out_sdpa_base).abs().max().item())

        # Mode 2: JSSA decode
        jssa_proj = compute_jssa_projection(q_d, k_c, rank=16)
        k_sk, _ = build_jssa_block_sketches(k_c, proj=jssa_proj, route_block=RB, rank=16)
        out_jssa = span_shielded_gemma4_decode(
            q_d, k_c, v_c, local_window=16, sink_block=True, route_block=RB, sm_scale=sm_scale,
            enable_jssa=True, jssa_rank=16, jssa_top_k=3, jssa_proj=jssa_proj, jssa_k_sketch=k_sk,
        )
        q_g = q_d.squeeze(2).reshape(B, H_kv, G, D)
        q_sk = torch.matmul(q_g, jssa_proj.unsqueeze(0))
        kv_sc = torch.matmul(q_sk, k_sk.transpose(-2, -1)).max(dim=2).values * sm_scale
        _, top_jssa = kv_sc.topk(min(3, NB), dim=-1)
        mask_jssa = torch.zeros((B, H_q, S), dtype=torch.bool, device=device)
        mask_jssa[:, :, :min(RB, S)] = True
        mask_jssa[:, :, max(0, S - 16):] = True
        top_jssa_q = top_jssa.repeat_interleave(G, dim=1)
        for h_i in range(H_q):
            for nb_i in top_jssa_q[0, h_i].tolist():
                mask_jssa[0, h_i, nb_i * RB : min(S, (nb_i + 1) * RB)] = True
        out_sdpa_jssa = F.scaled_dot_product_attention(
            q_d, k_c, v_c, attn_mask=mask_jssa.unsqueeze(2), scale=sm_scale, enable_gqa=True
        )
        err_jssa = float((out_jssa - out_sdpa_jssa).abs().max().item())

        # Mode 3: CVSA closed-loop coverage + scipy.special.logsumexp check
        out_cvsa, stats_cvsa = span_shielded_gemma4_decode(
            q_d, k_c, v_c, local_window=16, sink_block=True, route_block=RB, sm_scale=sm_scale,
            enable_cvsa=True, cvsa_threshold=0.95, cvsa_expand_blocks=1, cvsa_max_rounds=2, return_stats=True,
        )
        cov_monotone = bool((stats_cvsa["coverage_final"] >= stats_cvsa["coverage_initial"] - 1e-6).all().item())
        # Verify exact initial coverage on active_mask against scipy.special.logsumexp
        cov_mask = torch.zeros((B, H_q, S), dtype=torch.bool, device=device)
        cov_mask[:, :, :min(RB, S)] = True
        cov_mask[:, :, max(0, S - 16):] = True
        _, stats_cov0 = span_shielded_gemma4_decode(
            q_d, k_c, v_c, active_mask=cov_mask, route_block=RB, sm_scale=sm_scale,
            enable_cvsa=True, cvsa_threshold=0.0, cvsa_expand_blocks=0, cvsa_max_rounds=0, return_stats=True,
        )
        # Compute exact scipy.special.logsumexp coverage for head 0
        k_exp = k_c.repeat_interleave(G, dim=1)
        sc_h0 = (q_d[0, 0, 0].numpy().astype(np.float64) @ k_exp[0, 0].numpy().astype(np.float64).T) * sm_scale
        m_h0 = cov_mask[0, 0].numpy()
        lse_sp_h0 = float(sspec.logsumexp(sc_h0[m_h0]))
        unrot_terms = []
        for b_i in range(NB):
            st, en = b_i * RB, min(S, (b_i + 1) * RB)
            u_b = int(np.sum(~m_h0[st:en]))
            if u_b > 0:
                k_mean_b = k_exp[0, 0, st:en].numpy().astype(np.float64).mean(axis=0)
                s_hat_b = float(q_d[0, 0, 0].numpy().astype(np.float64) @ k_mean_b) * sm_scale
                unrot_terms.append(math.log(float(u_b)) + s_hat_b)
        if unrot_terms:
            lse_unrot_h0 = float(sspec.logsumexp(np.asarray(unrot_terms, dtype=np.float64)))
            lse_est_h0 = float(np.logaddexp(lse_sp_h0, lse_unrot_h0))
            cov_ref_h0 = float(math.exp(min(0.0, lse_sp_h0 - lse_est_h0)))
        else:
            cov_ref_h0 = 1.0
        err_cvsa_lse = abs(float(stats_cov0["coverage_initial"][0, 0].item()) - cov_ref_h0)

        # Mode 4: CertKV tail-mean compensation vs independent F.sdpa + exact excluded V mean
        out_cert, stats_cert = span_shielded_gemma4_decode(
            q_d, k_c, v_c, active_mask=cov_mask, route_block=RB, sm_scale=sm_scale,
            enable_certkv=True, return_stats=True,
        )
        out_sdpa_cov = F.scaled_dot_product_attention(
            q_d, k_c, v_c, attn_mask=cov_mask.unsqueeze(2), scale=sm_scale, enable_gqa=True
        )
        v_exp = v_c.repeat_interleave(G, dim=1)
        mu_tail_ref = torch.zeros_like(out_sdpa_cov)
        for h_i in range(H_q):
            un_m = ~cov_mask[0, h_i]
            if bool(un_m.any().item()):
                mu_tail_ref[0, h_i, 0] = v_exp[0, h_i, un_m].mean(dim=0)
        c_eff = stats_cert["coverage_final"].view(B, H_q, 1, 1)
        out_cert_ref = c_eff * out_sdpa_cov + (1.0 - c_eff) * mu_tail_ref
        err_certkv = float((out_cert - out_cert_ref).abs().max().item())

        # Mode 5: KVFetch +1 sequential prefetch hook + F.sdpa parity
        cb_holder: List[torch.Tensor] = []
        out_kvf, stats_kvf = span_shielded_gemma4_decode(
            q_d, k_c, v_c, active_mask=cov_mask, route_block=RB, sm_scale=sm_scale,
            enable_kvfetch=True, kvfetch_callback=lambda t: cb_holder.append(t.clone()), return_stats=True,
        )
        # Independent peak block + 1
        k_blk_means = torch.stack([k_c[:, :, b_i * RB : min(S, (b_i + 1) * RB)].mean(dim=-2) for b_i in range(NB)], dim=-2)
        kv_sc_m = (torch.matmul(q_g, k_blk_means.transpose(-2, -1)) * sm_scale).max(dim=2).values
        exp_prefetch = (kv_sc_m[:, :, :-1].argmax(dim=-1, keepdim=True) + 1).clamp(max=NB - 1).to(torch.int32)
        kvf_idx_exact = bool(len(cb_holder) == 1 and torch.equal(cb_holder[0], exp_prefetch))
        mask_kvf = cov_mask.clone()
        pf_q = exp_prefetch.repeat_interleave(G, dim=1)
        for h_i in range(H_q):
            b_pf = int(pf_q[0, h_i, 0].item())
            mask_kvf[0, h_i, b_pf * RB : min(S, (b_pf + 1) * RB)] = True
        out_sdpa_kvf = F.scaled_dot_product_attention(
            q_d, k_c, v_c, attn_mask=mask_kvf.unsqueeze(2), scale=sm_scale, enable_gqa=True
        )
        err_kvf = float((out_kvf - out_sdpa_kvf).abs().max().item())

        max_decode_err = max(max_decode_err, err_base, err_jssa, err_cvsa_lse, err_certkv, err_kvf)
        decode_modes[str(S)] = {
            "base_vs_sdpa_max_abs_err": err_base,
            "jssa_vs_sdpa_max_abs_err": err_jssa,
            "cvsa_lse_vs_scipy_max_abs_err": err_cvsa_lse,
            "cvsa_coverage_monotone": cov_monotone,
            "certkv_vs_sdpa_max_abs_err": err_certkv,
            "kvfetch_vs_sdpa_max_abs_err": err_kvf,
            "kvfetch_prefetch_index_exact": kvf_idx_exact,
            "passed": bool(
                err_base <= 1.0e-5
                and err_jssa <= 1.0e-5
                and err_cvsa_lse <= 1.0e-5
                and cov_monotone
                and err_certkv <= 1.0e-5
                and err_kvf <= 1.0e-5
                and kvf_idx_exact
            ),
        }

    # 1D. ultrametric.block_list utilities (build_block_lists, transpose, masked_reference_attention, CPU Triton guard)
    gen_bl = torch.Generator(device="cpu").manual_seed(4040)
    br_t = torch.randint(0, 2, (1, 4, 6, 3), generator=gen_bl, dtype=torch.int32)
    bl_t = build_block_lists(br_t, 3, is_causal=True, sink_block=True, local_blocks=1)
    bm_ref = block_mask_reference(br_t, 3, is_causal=True, sink_block=True, local_blocks=1)
    bm_from_bl = _block_lists_to_bool_mask(bl_t, 6)
    bl_t_inv = build_transposed_block_lists(bl_t, num_key_blocks=6)
    bl_t_dbl = build_transposed_block_lists(bl_t_inv, num_key_blocks=6)
    bm_dbl = _block_lists_to_bool_mask(bl_t_dbl, 6)
    q_bl = torch.randn((1, 4, 384, 32), generator=gen_bl)
    k_bl = torch.randn((1, 4, 384, 32), generator=gen_bl)
    v_bl = torch.randn((1, 4, 384, 32), generator=gen_bl)
    tok_m_bl = token_mask_from_blocks(bm_ref[:, :, :3, :3], route_block=128, seq_len=384, is_causal=True)
    mra_out = masked_reference_attention(q_bl, k_bl, v_bl, tok_m_bl, sm_scale=1.0 / math.sqrt(32))
    sdpa_mra = F.scaled_dot_product_attention(q_bl, k_bl, v_bl, attn_mask=tok_m_bl, scale=1.0 / math.sqrt(32))
    mra_err = float((mra_out - sdpa_mra).abs().max().item())
    triton_guard_ok = True
    if not HAS_TRITON:
        triton_guard_ok = False
        try:
            block_list_attention(q_bl, k_bl, v_bl, build_block_lists(br_t[:, :, :3, :], 3, is_causal=True), route_block=128)
        except RuntimeError:
            triton_guard_ok = True

    block_list_check = {
        "build_block_lists_matches_reference": bool(torch.equal(bm_from_bl, bm_ref)),
        "transpose_involution_exact": bool(torch.equal(bm_dbl, bm_ref)),
        "masked_reference_vs_sdpa_max_abs_err": mra_err,
        "has_triton": bool(HAS_TRITON),
        "cpu_triton_guard_clean": triton_guard_ok,
        "passed": bool(torch.equal(bm_from_bl, bm_ref) and torch.equal(bm_dbl, bm_ref) and mra_err <= 1.0e-5 and triton_guard_ok),
    }

    suite_passed = bool(
        all(c["passed"] for c in prefill_cases)
        and all(c["passed"] for c in hils_cases)
        and all(v["passed"] for v in decode_modes.values())
        and block_list_check["passed"]
        and bridge_exercised_count > 0
        and all_bridge_budget_ok
        and all_csr_bmask_exact
        and pitfall_with_causal_err <= 1.0e-5
        and pitfall_without_causal_err > 0.05
    )
    return {
        "suite": "01_attention_sdpa_and_flex_attention",
        "prefill_hils_off": {
            "cases": prefill_cases,
            "bridge_exercised_cases": bridge_exercised_count,
            "max_abs_err_vs_sdpa_fp32": max_prefill_sdpa_f32,
            "max_abs_err_vs_flex_fp32": max_prefill_flex_f32,
            "max_abs_err_vs_sdpa_bf16": max_prefill_sdpa_bf16,
            "all_bridge_budgets_conserved": all_bridge_budget_ok,
            "all_flex_csr_blockmasks_exact": all_csr_bmask_exact,
        },
        "flex_attention_causal_pitfall_verification": {
            "with_explicit_causal_mask_mod_err": pitfall_with_causal_err,
            "without_causal_mask_mod_err": pitfall_without_causal_err,
            "pitfall_confirmed": bool(pitfall_without_causal_err > 0.05 and pitfall_with_causal_err <= 1.0e-5),
        },
        "prefill_hils_on": {
            "cases": hils_cases,
            "max_abs_err_vs_sdpa_fp32": max_hils_err,
        },
        "decode_modes_vs_sdpa": {
            "by_seq_len": decode_modes,
            "max_abs_err_fp32": max_decode_err,
        },
        "block_list_utilities": block_list_check,
        "passed": suite_passed,
    }


# ============================================================================
# Suite 2: DCT-II Spectral Bases vs scipy.fft.dct / dctn
# ============================================================================

def run_suite_02_dct_ii_oracles() -> Dict[str, Any]:
    rng = np.random.default_rng(20260202)

    # 2a. readout.py:1642 1D DCT-II basis factors & 2D separable dctn projection
    H, W = 16, 12
    idx_r = torch.arange(H, dtype=torch.float32)
    idx_c = torch.arange(W, dtype=torch.float32)
    km = torch.arange(8, dtype=torch.float32).unsqueeze(0)
    dct_y = torch.cos(math.pi * (2.0 * idx_r.unsqueeze(1) + 1.0) * km / (2.0 * H))
    dct_x = torch.cos(math.pi * (2.0 * idx_c.unsqueeze(1) + 1.0) * km / (2.0 * W))
    ref_y = 0.5 * sfft.dct(np.eye(H, dtype=np.float64), type=2, axis=0).T[:, :8]
    ref_x = 0.5 * sfft.dct(np.eye(W, dtype=np.float64), type=2, axis=0).T[:, :8]
    err_y = float(np.max(np.abs(dct_y.numpy().astype(np.float64) - ref_y)))
    err_x = float(np.max(np.abs(dct_x.numpy().astype(np.float64) - ref_x)))

    field = rng.standard_normal((H, W))
    dct_2d_sep = torch.einsum("ry,cx->rcyx", dct_y, dct_x).numpy().astype(np.float64)
    proj_ds = np.tensordot(field, dct_2d_sep, axes=([0, 1], [0, 1]))
    proj_scipy = 0.25 * sfft.dctn(field, type=2)[:8, :8]
    err_2d = float(np.max(np.abs(proj_ds - proj_scipy)))

    # 2b. gemma4.py:945 _init_router_haar_dct_spectral_hash
    class _DummyRouter:
        def __init__(self, in_dim: int, total_out: int) -> None:
            self.in_dim = in_dim
            self.d_shell = 8
            self.backbone = torch.nn.Linear(in_dim, in_dim)
            self.route_heads = torch.nn.Linear(in_dim, total_out)
            self.triad_readout = None

    dr = _DummyRouter(in_dim=384, total_out=32)
    g4._init_router_haar_dct_spectral_hash(dr, seed=0)
    w_rh = dr.route_heads.weight.detach().numpy().astype(np.float64)
    dct_basis_rh = 0.5 * sfft.dct(np.eye(384, dtype=np.float64), type=2, axis=0)[1:33, :]
    haar = np.where((np.arange(384) % 2) == 0, 1.0, -1.0)[None, :]
    raw_rh = dct_basis_rh * haar
    w_rh_ref = (raw_rh / np.linalg.norm(raw_rh, axis=-1, keepdims=True)) * 1.5
    err_router_dct = float(np.max(np.abs(w_rh - w_rh_ref)))

    # 2c. gemma4.py:1596 _get_cobs_dct_sketch
    Q_cobs = g4._get_cobs_dct_sketch(384, 12, torch.device("cpu")).numpy().astype(np.float64)
    raw_cobs_ref = 0.5 * sfft.dct(np.eye(384, dtype=np.float64), type=2, axis=0).T[:, 1:13]
    Q_cobs_ref, _ = sla.qr(raw_cobs_ref, mode="economic")
    err_cobs_proj = float(np.max(np.abs(Q_cobs @ Q_cobs.T - Q_cobs_ref @ Q_cobs_ref.T)))
    err_cobs_orth = float(np.max(np.abs(Q_cobs.T @ Q_cobs - np.eye(12))))

    # 2d. shell.py:133 BeltramiCallosalShell._build_deterministic_shell_projections
    p_c, p_f = sh.BeltramiCallosalShell._build_deterministic_shell_projections(128, 8)
    p_c_np = p_c.numpy().astype(np.float64)
    p_f_np = p_f.numpy().astype(np.float64)
    raw_shell_ref = 0.5 * sfft.dct(np.eye(128, dtype=np.float64), type=2, axis=0).T[:, 1:9]
    Q_shell_ref, _ = sla.qr(raw_shell_ref, mode="economic")
    err_shell_proj = float(np.max(np.abs(p_c_np.T @ p_c_np - Q_shell_ref @ Q_shell_ref.T)))
    P_stack = np.vstack([p_c_np, p_f_np])
    err_shell_orth = float(np.max(np.abs(P_stack @ P_stack.T - np.eye(16))))

    passed = bool(
        max(err_y, err_x) <= 2.0e-6
        and err_2d <= 2.0e-5
        and err_router_dct <= 5.0e-6
        and err_cobs_proj <= 1.0e-6
        and err_cobs_orth <= 1.0e-6
        and err_shell_proj <= 1.0e-6
        and err_shell_orth <= 1.0e-6
    )
    return {
        "suite": "02_dct_ii_spectral_bases",
        "readout_dct_ii": {
            "source": "darksnail/readout.py:1642",
            "oracle": "scipy.fft.dct / scipy.fft.dctn (type=2)",
            "dct_y_max_abs_err": err_y,
            "dct_x_max_abs_err": err_x,
            "separable_2d_dctn_max_abs_err": err_2d,
            "passed": bool(max(err_y, err_x) <= 2.0e-6 and err_2d <= 2.0e-5),
        },
        "gemma4_router_haar_dct": {
            "source": "darksnail/gemma4.py:945",
            "oracle": "scipy.fft.dct (type=2)",
            "max_abs_err": err_router_dct,
            "passed": bool(err_router_dct <= 5.0e-6),
        },
        "gemma4_cobs_dct_sketch": {
            "source": "darksnail/gemma4.py:1596",
            "oracle": "scipy.fft.dct (type=2) + scipy.linalg.qr",
            "subspace_projector_max_abs_err": err_cobs_proj,
            "orthonormality_err": err_cobs_orth,
            "passed": bool(err_cobs_proj <= 1.0e-6 and err_cobs_orth <= 1.0e-6),
        },
        "shell_dct_coarse_fine": {
            "source": "darksnail/shell.py:133",
            "oracle": "scipy.fft.dct (type=2) + scipy.linalg.qr",
            "coarse_subspace_projector_max_abs_err": err_shell_proj,
            "joint_coarse_fine_orthonormality_err": err_shell_orth,
            "passed": bool(err_shell_proj <= 1.0e-6 and err_shell_orth <= 1.0e-6),
        },
        "passed": passed,
    }


# ============================================================================
# Suite 3: Lie-Group, Stiefel Retraction, and Skew-Symmetric Triad Operators
# ============================================================================

def run_suite_03_lie_stiefel_triad() -> Dict[str, Any]:
    rng = np.random.default_rng(20260303)

    # 3a. Rank-2 SO(16) Cayley Rotor vs scipy.linalg.solve & scipy.linalg.expm
    max_so16_solve_err = 0.0
    max_so16_expm_err = 0.0
    max_so16_orth_err = 0.0
    max_so16_det_err = 0.0
    max_so16_norm_drift = 0.0
    for step_scale in (0.25, 0.75, 1.5, -1.1):
        s_prev = rng.standard_normal(16)
        s_next = rng.standard_normal(16)
        vec = rng.standard_normal(16)
        rot_v, R_ds = a3.step_rank2_so16_cayley_rotor(vec, s_prev, s_next, step_scale=step_scale)

        u = s_next / np.linalg.norm(s_next)
        v = s_prev / np.linalg.norm(s_prev)
        Omega = step_scale * (np.outer(u, v) - np.outer(v, u))
        I16 = np.eye(16)
        R_solve = sla.solve(I16 - 0.5 * Omega, I16 + 0.5 * Omega)

        perp = u - float(np.dot(u, v)) * v
        sin_th = float(np.linalg.norm(perp))
        e1, e2 = v, perp / sin_th
        theta_exact = 2.0 * math.atan(0.5 * step_scale * sin_th)
        R_expm = sla.expm(theta_exact * (np.outer(e2, e1) - np.outer(e1, e2)))

        max_so16_solve_err = max(max_so16_solve_err, float(np.max(np.abs(R_ds - R_solve))))
        max_so16_expm_err = max(max_so16_expm_err, float(np.max(np.abs(R_ds - R_expm))))
        max_so16_orth_err = max(max_so16_orth_err, float(np.max(np.abs(R_ds.T @ R_ds - I16))))
        max_so16_det_err = max(max_so16_det_err, abs(float(sla.det(R_ds)) - 1.0))
        max_so16_norm_drift = max(max_so16_norm_drift, abs(float(np.linalg.norm(rot_v)) - float(np.linalg.norm(vec))))

    # 3b. cayley_stiefel_step vs scipy.linalg.solve & O(tau^3) convergence vs scipy.linalg.expm
    X_col, _ = sla.qr(rng.standard_normal((32, 8)), mode="economic")
    G_col = rng.standard_normal((32, 8))
    Z_col = G_col - X_col @ (0.5 * (X_col.T @ G_col + G_col.T @ X_col))
    W_sk = Z_col @ X_col.T - X_col @ Z_col.T

    taus = (0.04, 0.02, 0.01, 0.005)
    stiefel_expm_errs: List[float] = []
    max_stiefel_solve_err = 0.0
    max_stiefel_orth_err = 0.0
    for tau in taus:
        Y_ds = g4.cayley_stiefel_step(
            torch.from_numpy(X_col.astype(np.float32)),
            torch.from_numpy(G_col.astype(np.float32)),
            lr=tau,
            eps=0.0,
        ).numpy().astype(np.float64)
        Y_solve = sla.solve(np.eye(32) + 0.5 * tau * W_sk, (np.eye(32) - 0.5 * tau * W_sk) @ X_col)
        Y_expm = sla.expm(-tau * W_sk) @ X_col
        max_stiefel_solve_err = max(max_stiefel_solve_err, float(np.max(np.abs(Y_ds - Y_solve))))
        max_stiefel_orth_err = max(max_stiefel_orth_err, float(np.max(np.abs(Y_ds.T @ Y_ds - np.eye(8)))))
        stiefel_expm_errs.append(float(np.max(np.abs(Y_ds - Y_expm))))

    # Also test row-orthonormal (p, n) layout (used by shell_inject / callosal_down)
    Y_row_ds = g4.cayley_stiefel_step(
        torch.from_numpy(X_col.T.astype(np.float32)),
        torch.from_numpy(G_col.T.astype(np.float32)),
        lr=0.02,
        eps=0.0,
    ).numpy().astype(np.float64)
    Y_row_ref = sla.solve(np.eye(32) + 0.01 * W_sk, (np.eye(32) - 0.01 * W_sk) @ X_col).T
    stiefel_row_err = float(np.max(np.abs(Y_row_ds - Y_row_ref)))
    stiefel_o3_ratios = [
        round(stiefel_expm_errs[i] / max(stiefel_expm_errs[i + 1], 1e-15), 3)
        for i in range(len(stiefel_expm_errs) - 1)
    ]

    # 3c. SkewSymmetricTriadOperator vs fp64 explicit NumPy einsum + pointwise orthogonality
    # Use realistic unit-sphere state v and init-scale weight W (std = 0.5 / sqrt(M))
    u_np = (rng.standard_normal((4, 16, 8)) / math.sqrt(8.0)).astype(np.float32)
    v_np = rng.standard_normal((4, 16, 8)).astype(np.float32)
    v_np = v_np / np.linalg.norm(v_np, axis=-1, keepdims=True)
    W_np = (rng.standard_normal((8, 8, 8)) * (0.5 / math.sqrt(8.0))).astype(np.float32)
    op = ro.SkewSymmetricTriadOperator()
    out_triad = op(torch.from_numpy(u_np), torch.from_numpy(v_np), torch.from_numpy(W_np)).numpy().astype(np.float64)
    S_fp64 = W_np.astype(np.float64) - np.swapaxes(W_np.astype(np.float64), -1, -2)
    out_triad_ref = np.einsum("bni,bnj,ijk->bnk", u_np.astype(np.float64), v_np.astype(np.float64), S_fp64)
    triad_einsum_err = float(np.max(np.abs(out_triad - out_triad_ref)))
    triad_orth_err = float(
        ro.SkewSymmetricTriadOperator.verify_pointwise_orthogonality(
            torch.from_numpy(u_np), torch.from_numpy(v_np), torch.from_numpy(W_np)
        ).abs().max().item()
    )

    # 3d. SlowFastTriadCascade multi-step unroll (K=1, 4, 16): norm conservation, orthogonality, zero-delta identity
    cascade = ro.SlowFastTriadCascade(d_reasoner=64, d_shell=8, unroll_steps=4, preserve_exact_sphere_norm=True)
    z_H = torch.from_numpy(rng.standard_normal((2, 12, 64)).astype(np.float32))
    z_L = torch.from_numpy(rng.standard_normal((2, 12, 64)).astype(np.float32))
    delta_z = torch.from_numpy((rng.standard_normal((2, 8192)) * 0.05).astype(np.float32))
    z_zero_out, _ = cascade(z_H, z_L, torch.zeros_like(delta_z), return_diagnostics=True)
    zero_delta_err = float((z_zero_out - z_L).abs().max().item())

    max_cas_orth = 0.0
    max_cas_norm_drift = 0.0
    for K in (1, 4, 16):
        z_out, diag = cascade(z_H, z_L, delta_z, unroll_steps=K, return_diagnostics=True)
        max_cas_orth = max(max_cas_orth, float(diag["max_orthogonality_error"]))
        v0_norm = torch.norm(torch.matmul(z_L.float(), cascade.P), p=2, dim=-1)
        v1_norm = torch.norm(cascade.project_to_shell(z_out), p=2, dim=-1)
        max_cas_norm_drift = max(max_cas_norm_drift, float((v1_norm - v0_norm).abs().max().item()))

    passed = bool(
        max_so16_solve_err <= 1.0e-13
        and max_so16_expm_err <= 1.0e-13
        and max_so16_orth_err <= 1.0e-13
        and max_so16_det_err <= 1.0e-13
        and max_so16_norm_drift <= 1.0e-13
        and max_stiefel_solve_err <= 1.0e-5
        and stiefel_row_err <= 1.0e-5
        and max_stiefel_orth_err <= 1.0e-5
        and all(7.0 <= ratio <= 9.0 for ratio in stiefel_o3_ratios)
        and triad_einsum_err <= 1.0e-4
        and triad_orth_err <= 1.0e-8
        and zero_delta_err == 0.0
        and max_cas_orth <= 1.0e-8
        and max_cas_norm_drift <= 1.0e-6
    )
    return {
        "suite": "03_lie_group_stiefel_triad",
        "rank2_so16_cayley_rotor": {
            "source": "darksnail/arc3.py:step_rank2_so16_cayley_rotor",
            "oracle": "scipy.linalg.solve & scipy.linalg.expm(2*atan(alpha/2)*J)",
            "max_err_vs_solve": max_so16_solve_err,
            "max_err_vs_expm": max_so16_expm_err,
            "max_orthogonality_err": max_so16_orth_err,
            "max_det_minus_1": max_so16_det_err,
            "max_radial_norm_drift": max_so16_norm_drift,
            "passed": bool(max_so16_solve_err <= 1e-13 and max_so16_expm_err <= 1e-13),
        },
        "cayley_stiefel_step": {
            "source": "darksnail/gemma4.py:cayley_stiefel_step",
            "oracle": "scipy.linalg.solve & scipy.linalg.expm(-tau*W)",
            "max_err_vs_solve_col_fp32": max_stiefel_solve_err,
            "max_err_vs_solve_row_fp32": stiefel_row_err,
            "max_orthogonality_err_fp32": max_stiefel_orth_err,
            "expm_errors_by_tau": {str(t): e for t, e in zip(taus, stiefel_expm_errs)},
            "o_tau3_halving_ratios": stiefel_o3_ratios,
            "passed": bool(max_stiefel_solve_err <= 1e-5 and stiefel_row_err <= 1e-5 and all(7.0 <= r <= 9.0 for r in stiefel_o3_ratios)),
        },
        "skew_symmetric_triad_operator": {
            "source": "darksnail/readout.py:SkewSymmetricTriadOperator",
            "oracle": "fp64 explicit numpy.einsum",
            "max_err_vs_fp64_einsum": triad_einsum_err,
            "max_abs_pointwise_orthogonality": triad_orth_err,
            "ulp_polish_note": (
                "Includes _exact_orthogonality_ulp_polish (up to ~1e-5 relative nudge in float32) "
                "to guarantee pointwise |<v, B_W(u, v)>| <= 1e-8 strictly below float32 machine epsilon."
            ),
            "passed": bool(triad_einsum_err <= 1e-4 and triad_orth_err <= 1e-8),
        },
        "slow_fast_triad_cascade": {
            "source": "darksnail/readout.py:SlowFastTriadCascade",
            "zero_delta_identity_err": zero_delta_err,
            "max_step_orthogonality_err": max_cas_orth,
            "max_shell_sphere_norm_drift": max_cas_norm_drift,
            "passed": bool(zero_delta_err == 0.0 and max_cas_orth <= 1e-8 and max_cas_norm_drift <= 1e-6),
        },
        "passed": passed,
    }


# ============================================================================
# Suite 4: Robust Statistics & Evaluation Metrics vs scipy.stats
# ============================================================================

def run_suite_04_robust_stats_and_metrics() -> Dict[str, Any]:
    rng = np.random.default_rng(20260404)

    # 4a. morse_mad_zscore vs scipy.stats.median_abs_deviation
    x_sig = rng.standard_normal(513).astype(np.float32)  # odd length avoids even-median tie ambiguity
    z_ds = g4.morse_mad_zscore(torch.from_numpy(x_sig), apply_morse=False).numpy().astype(np.float64)
    med = float(np.median(x_sig.astype(np.float64)))
    mad_raw = float(sstats.median_abs_deviation(x_sig.astype(np.float64), scale=1.0))
    mad_norm = float(sstats.median_abs_deviation(x_sig.astype(np.float64), scale="normal"))
    z_scipy_14826 = (x_sig.astype(np.float64) - med) / (1.4826 * mad_raw)
    z_scipy_norm = (x_sig.astype(np.float64) - med) / mad_norm
    err_mad_14826 = float(np.max(np.abs(z_ds - z_scipy_14826)))
    err_mad_norm = float(np.max(np.abs(z_ds - z_scipy_norm)))

    # Monotone ramp & flat plateau suppression under Discrete Morse gate
    ramp = torch.linspace(0.0, 100.0, 256, dtype=torch.float32)
    ramp_out = g4.morse_mad_zscore(ramp, apply_morse=True)
    ramp_max = float(ramp_out.abs().max().item())

    # 4b. compute_binary_auroc vs scipy.stats.mannwhitneyu (continuous + ties)
    auroc_max_err = 0.0
    for tied in (False, True):
        sc = rng.integers(0, 6, size=80).astype(np.float64).tolist() if tied else rng.standard_normal(80).tolist()
        lb_y = [1 if i < 32 else 0 for i in range(80)]
        a_ds = lb.compute_binary_auroc(sc, lb_y)
        pos = [s for s, y in zip(sc, lb_y) if y == 1]
        neg = [s for s, y in zip(sc, lb_y) if y == 0]
        a_sp = float(sstats.mannwhitneyu(pos, neg, alternative="two-sided").statistic) / (len(pos) * len(neg))
        auroc_max_err = max(auroc_max_err, abs(a_ds - a_sp))

    # 4c. exact_mcnemar_pvalue vs scipy.stats.binomtest
    mcnemar_max_err = 0.0
    for b_w, c_l in ((0, 0), (1, 0), (5, 5), (17, 4), (31, 9), (2, 14)):
        p_ds = lb.exact_mcnemar_pvalue(b_w, c_l)
        n = b_w + c_l
        p_sp = 1.0 if n == 0 else float(sstats.binomtest(min(b_w, c_l), n, p=0.5, alternative="two-sided").pvalue)
        mcnemar_max_err = max(mcnemar_max_err, abs(p_ds - p_sp))

    # 4d. paired_permutation_pvalue vs scipy.stats.permutation_test & scipy.stats.wilcoxon
    diffs_sig = [0.12, 0.08, 0.15, 0.04, 0.19, -0.02, 0.11, 0.07, 0.14, 0.09, 0.06, 0.13]
    p_perm_ds = lb.paired_permutation_pvalue(diffs_sig, n_perm=10000, seed=0)
    a_arr = np.asarray(diffs_sig, dtype=np.float64)
    z_arr = np.zeros_like(a_arr)
    res_perm_sp = sstats.permutation_test(
        (a_arr, z_arr),
        statistic=lambda x, y: float(np.mean(x - y)),
        permutation_type="samples",
        alternative="two-sided",
        n_resamples=9999,
        random_state=np.random.default_rng(0),
    )
    res_wilc = sstats.wilcoxon(a_arr, zero_method="wilcox", alternative="two-sided")
    perm_consistent = bool(p_perm_ds < 0.01 and float(res_perm_sp.pvalue) < 0.01 and float(res_wilc.pvalue) < 0.01)

    diffs_null = [0.05, -0.05, 0.03, -0.03, 0.01, -0.01, 0.04, -0.04, 0.02, -0.02]
    p_perm_null_ds = lb.paired_permutation_pvalue(diffs_null, n_perm=5000, seed=0)
    res_wilc_null = sstats.wilcoxon(np.asarray(diffs_null), zero_method="wilcox", alternative="two-sided")
    perm_null_consistent = bool(p_perm_null_ds > 0.5 and float(res_wilc_null.pvalue) > 0.5)

    # 4e. compute_marginal_wasserstein1_distance vs scipy.stats.wasserstein_distance
    frame = np.zeros((32, 32), dtype=np.int32)
    frame[4:8, 6:8] = 3     # movable float (area 8)
    frame[18:20, 9:10] = 3  # stationary wall marker (area 2)
    w1_ds = float(a3.compute_marginal_wasserstein1_distance(frame)["wasserstein1_distance"])
    r_float = np.repeat(np.arange(4, 8), 2)
    r_mark = np.arange(18, 20)
    w1_sp = float(sstats.wasserstein_distance(r_float, r_mark)) / 32.0
    w1_err = abs(w1_ds - w1_sp)

    passed = bool(
        err_mad_14826 <= 1.0e-6
        and err_mad_norm <= 1.0e-5
        and ramp_max == 0.0
        and auroc_max_err <= 1.0e-12
        and mcnemar_max_err <= 1.0e-12
        and perm_consistent
        and perm_null_consistent
        and w1_err <= 1.0e-12
    )
    return {
        "suite": "04_robust_stats_and_metrics",
        "morse_mad_zscore": {
            "source": "darksnail/gemma4.py:morse_mad_zscore",
            "oracle": "scipy.stats.median_abs_deviation",
            "max_err_vs_1_4826_mad": err_mad_14826,
            "max_err_vs_scipy_scale_normal": err_mad_norm,
            "scale_note": "DarkSnail uses 1.4826 vs SciPy 1/Phi^-1(0.75) = 1.482602218505602 (~1.5e-6 relative factor)",
            "monotone_ramp_morse_residual": ramp_max,
            "passed": bool(err_mad_14826 <= 1e-6 and err_mad_norm <= 1e-5 and ramp_max == 0.0),
        },
        "binary_auroc": {
            "source": "darksnail/longbench.py:compute_binary_auroc",
            "oracle": "scipy.stats.mannwhitneyu",
            "max_abs_err": auroc_max_err,
            "passed": bool(auroc_max_err <= 1e-12),
        },
        "exact_mcnemar_pvalue": {
            "source": "darksnail/longbench.py:exact_mcnemar_pvalue",
            "oracle": "scipy.stats.binomtest(p=0.5, alternative='two-sided')",
            "max_abs_err": mcnemar_max_err,
            "passed": bool(mcnemar_max_err <= 1e-12),
        },
        "paired_permutation_and_wilcoxon": {
            "source": "darksnail/longbench.py:paired_permutation_pvalue",
            "oracle": "scipy.stats.permutation_test & scipy.stats.wilcoxon",
            "significant_case_ds_p": p_perm_ds,
            "significant_case_scipy_perm_p": float(res_perm_sp.pvalue),
            "significant_case_scipy_wilcoxon_p": float(res_wilc.pvalue),
            "null_case_ds_p": p_perm_null_ds,
            "null_case_scipy_wilcoxon_p": float(res_wilc_null.pvalue),
            "passed": bool(perm_consistent and perm_null_consistent),
        },
        "marginal_wasserstein1": {
            "source": "darksnail/arc3.py:compute_marginal_wasserstein1_distance",
            "oracle": "scipy.stats.wasserstein_distance / L",
            "darksnail_w1": w1_ds,
            "scipy_w1_normalized": w1_sp,
            "abs_err": w1_err,
            "passed": bool(w1_err <= 1e-12),
        },
        "passed": passed,
    }


# ============================================================================
# Suite 5: Graph, Spectral, Optimization, and Topological Oracles
# ============================================================================

def run_suite_05_graph_spectral_opt_topology() -> Dict[str, Any]:
    rng = np.random.default_rng(20260505)

    # 5a. TopoCompress PPR vs scipy.sparse.csr_matrix & networkx.pagerank (incl. GQA H_kv -> H_q)
    k_blk = torch.from_numpy(rng.standard_normal((1, 2, 16, 32)).astype(np.float32))
    s0_raw = np.abs(rng.standard_normal((1, 4, 16))).astype(np.float32) + 0.05
    s0_raw /= s0_raw.sum(axis=-1, keepdims=True)
    s0 = torch.from_numpy(s0_raw)
    ppr_2 = g4.compute_topocompress_ppr_block_salience(k_blk, s0, beta=0.35, eta=0.30, steps=2).numpy().astype(np.float64)
    ppr_200 = g4.compute_topocompress_ppr_block_salience(k_blk, s0, beta=0.35, eta=0.30, steps=200).numpy().astype(np.float64)

    max_ppr_csr_err = 0.0
    max_ppr_nx_err = 0.0
    for h_q_i in range(4):
        h_kv_i = h_q_i // 2
        ku = k_blk[0, h_kv_i].numpy().astype(np.float64)
        ku = ku / np.maximum(np.linalg.norm(ku, axis=-1, keepdims=True), 1e-6)
        w_sem = np.maximum(ku @ ku.T, 0.0)
        np.fill_diagonal(w_sem, 0.0)
        idx = np.arange(16)
        w_seq = (np.abs(idx[:, None] - idx[None, :]) == 1).astype(np.float64)
        W_mat = 0.35 * w_seq + 0.65 * w_sem
        P_csr = sp.csr_matrix(W_mat / np.maximum(W_mat.sum(axis=-1, keepdims=True), 1e-6))

        s0_vec = s0[0, h_q_i].numpy().astype(np.float64)
        v_ref = s0_vec.copy()
        for _ in range(2):
            v_ref = 0.70 * s0_vec + 0.30 * (P_csr.T @ v_ref)
        max_ppr_csr_err = max(max_ppr_csr_err, float(np.max(np.abs(ppr_2[0, h_q_i] - v_ref))))

        G_nx = nx.from_numpy_array(W_mat, create_using=nx.DiGraph)
        pr_nx = nx.pagerank(
            G_nx,
            alpha=0.30,
            personalization={i: float(s0_vec[i]) for i in range(16)},
            tol=1e-12,
            max_iter=500,
            weight="weight",
        )
        pr_vec = np.array([pr_nx[i] for i in range(16)], dtype=np.float64)
        max_ppr_nx_err = max(max_ppr_nx_err, float(np.max(np.abs(ppr_200[0, h_q_i] - pr_vec))))

    # 5b. project_simplex_box vs scipy.optimize.brentq KKT & scipy.optimize.minimize(SLSQP)
    v_in = rng.standard_normal(24)
    lo, hi, target_sum = 0.05, 0.75, 8.5
    z_ds64 = g4.project_simplex_box(torch.from_numpy(v_in), lower=lo, upper=hi, target_sum=target_sum).numpy()
    lam_sp = float(
        sopt.brentq(
            lambda lam: float(np.sum(np.clip(v_in - lam, lo, hi)) - target_sum),
            float(v_in.min() - hi - 1.0),
            float(v_in.max() - lo + 1.0),
            xtol=1e-15,
        )
    )
    z_brentq = np.clip(v_in - lam_sp, lo, hi)
    slsqp_res = sopt.minimize(
        lambda z: 0.5 * float(np.sum((z - v_in) ** 2)),
        x0=np.full_like(v_in, target_sum / len(v_in)),
        jac=lambda z: z - v_in,
        bounds=[(lo, hi)] * len(v_in),
        constraints=[{"type": "eq", "fun": lambda z: float(np.sum(z) - target_sum), "jac": lambda z: np.ones_like(z)}],
        method="SLSQP",
        options={"ftol": 1e-13, "maxiter": 500},
    )
    simplex_brentq_err = float(np.max(np.abs(z_ds64 - z_brentq)))
    simplex_slsqp_err = float(np.max(np.abs(z_ds64 - slsqp_res.x)))
    simplex_sum_err = abs(float(np.sum(z_ds64)) - target_sum)

    # 5c. COBS & JSSA vs scipy.linalg.svd & scipy.linalg.eigh
    k_spiked = rng.standard_normal((1, 2, 256, 64)) * 0.1
    for blk_i in range(2):
        for r_i in range(4):
            u_dir = rng.standard_normal(64)
            u_dir /= np.linalg.norm(u_dir)
            k_spiked[0, :, blk_i * 128 + r_i * 5 : blk_i * 128 + r_i * 5 + 4, :] += (3.0 - 0.5 * r_i) * u_dir
    k_sp_t = torch.from_numpy(k_spiked.astype(np.float32))
    _, xi_hmt = g4.compute_cobs_block_stats(k_sp_t, route_block=128, rank=4, power_iters=2)
    X0 = k_sp_t[0, 0, :128].numpy().astype(np.float64)
    X0_c = X0 - X0.mean(axis=0, keepdims=True)
    _, sv0, vh0 = sla.svd(X0_c, full_matrices=False)
    xi0_ref = vh0[:4] * (sv0[:4] / math.sqrt(128.0))[:, None]
    cobs_hmt_err = float(np.max(np.abs(xi_hmt[0, 0, 0].numpy().astype(np.float64).T @ xi_hmt[0, 0, 0].numpy().astype(np.float64) - xi0_ref.T @ xi0_ref)))

    _, xi_svd = g4.compute_cobs_block_stats(k_sp_t[:, :, :32, :], route_block=16, rank=4)
    X0s = k_sp_t[0, 0, :16].numpy().astype(np.float64)
    X0s_c = X0s - X0s.mean(axis=0, keepdims=True)
    _, svs, vhs = sla.svd(X0s_c, full_matrices=False)
    xis_ref = vhs[:4] * (svs[:4] / math.sqrt(16.0))[:, None]
    cobs_svd_err = float(np.max(np.abs(xi_svd[0, 0, 0].numpy().astype(np.float64).T @ xi_svd[0, 0, 0].numpy().astype(np.float64) - xis_ref.T @ xis_ref)))

    q_j = torch.from_numpy(rng.standard_normal((1, 8, 32, 64)).astype(np.float32))
    k_j = torch.from_numpy(rng.standard_normal((1, 4, 64, 64)).astype(np.float32))
    proj_j = compute_jssa_projection(q_j, k_j, rank=16).numpy().astype(np.float64)
    q_bar = q_j.numpy().astype(np.float64).reshape(1, 4, 2, 32, 64).mean(axis=2)[0, 0]
    k_0 = k_j.numpy().astype(np.float64)[0, 0]
    gq = q_bar.T @ q_bar
    gq /= np.trace(gq)
    gk = k_0.T @ k_0
    gk /= np.trace(gk)
    _, evecs_j = sla.eigh(0.5 * (gq + gk))
    proj_j_ref = evecs_j[:, -16:][:, ::-1]
    jssa_proj_err = float(np.max(np.abs(proj_j[0] @ proj_j[0].T - proj_j_ref @ proj_j_ref.T)))

    # 5d. hungarian_linear_assignment FORCED pure-NumPy fallback vs scipy.optimize.linear_sum_assignment
    orig_lsa = a3._SCIPY_LINEAR_SUM_ASSIGNMENT
    hungarian_max_cost_diff = 0.0
    try:
        a3._SCIPY_LINEAR_SUM_ASSIGNMENT = None
        for shape in ((8, 8), (5, 11), (11, 5), (12, 12), (9, 6)):
            C = rng.uniform(-15.0, 25.0, size=shape)
            r_ds, c_ds = a3.hungarian_linear_assignment(C)
            r_sp, c_sp = sopt.linear_sum_assignment(C)
            hungarian_max_cost_diff = max(
                hungarian_max_cost_diff,
                abs(float(C[r_ds, c_ds].sum()) - float(C[r_sp, c_sp].sum())),
            )
    finally:
        a3._SCIPY_LINEAR_SUM_ASSIGNMENT = orig_lsa

    # 5e. compute_tarjan_scc vs scipy.sparse.csgraph & networkx.strongly_connected_components
    N_v = 28
    nodes = [f"s{i}" for i in range(N_v)]
    out_edges: Dict[str, Dict[int, str]] = {n: {} for n in nodes}
    G_scc = nx.DiGraph()
    G_scc.add_nodes_from(nodes)
    rows_e, cols_e = [], []
    # Guarantee multi-node cycles plus DAG links
    for cyc in ((0, 1, 2, 3), (4, 5, 6), (10, 11, 12, 13, 14)):
        for k_i in range(len(cyc)):
            u_i, v_i = cyc[k_i], cyc[(k_i + 1) % len(cyc)]
            out_edges[nodes[u_i]][len(out_edges[nodes[u_i]])] = nodes[v_i]
            G_scc.add_edge(nodes[u_i], nodes[v_i])
            rows_e.append(u_i)
            cols_e.append(v_i)
    for i in range(N_v):
        for _ in range(int(rng.integers(0, 3))):
            j = int(rng.integers(0, N_v))
            out_edges[nodes[i]][len(out_edges[nodes[i]])] = nodes[j]
            G_scc.add_edge(nodes[i], nodes[j])
            rows_e.append(i)
            cols_e.append(j)
    sccs_ds, n2s_ds = a3.compute_tarjan_scc(nodes, out_edges)
    set_ds = {frozenset(c) for c in sccs_ds}
    set_nx = {frozenset(c) for c in nx.strongly_connected_components(G_scc)}
    adj = sp.csr_matrix((np.ones(len(rows_e)), (rows_e, cols_e)), shape=(N_v, N_v))
    _, cs_lbls = csgraph.connected_components(adj, directed=True, connection="strong")
    cs_groups: Dict[int, set] = {}
    for i, lbl in enumerate(cs_lbls):
        cs_groups.setdefault(int(lbl), set()).add(nodes[i])
    set_cs = {frozenset(c) for c in cs_groups.values()}
    # Verify reverse topological order: for any edge u -> v across distinct SCCs, scc_id(u) > scc_id(v)
    rev_topo_ok = all(
        n2s_ds[u] >= n2s_ds[v]
        for u, em in out_edges.items()
        for v in em.values()
    )

    # 5f. compute_first_betti_cavities & _connected_components_2d (both default & pure-Python BFS) vs scipy.ndimage.label
    fg = np.zeros((22, 22), dtype=bool)
    fg[2:9, 2:9] = True
    fg[4:7, 4:7] = False
    fg[11:19, 3:19] = True
    fg[13:17, 5:9] = False
    fg[13:17, 12:16] = False
    b1_ds, mask_ds = a3.compute_first_betti_cavities(fg)
    bg_pad = np.pad(~fg, 1, mode="constant", constant_values=True)
    lbl_sp, nc_sp = ndi.label(bg_pad)
    ext_lbl = int(lbl_sp[0, 0])
    enc_sp = (lbl_sp[1:-1, 1:-1] > 0) & (lbl_sp[1:-1, 1:-1] != ext_lbl)
    betti1_exact = bool(b1_ds == (nc_sp - 1) and np.array_equal(mask_ds, enc_sp))

    grid = np.zeros((18, 18), dtype=np.int32)
    grid[1:4, 1:5] = 2
    grid[6:10, 6:9] = 2
    grid[12:15, 2:10] = 5
    grid[3:6, 11:14] = 7
    grid[10, 10] = 7
    orig_ndi = a3._ndi
    cc2d_exact = True
    try:
        for conn in (4, 8):
            for sc_flag in (True, False):
                a3._ndi = orig_ndi
                a3._CC2D_CACHE.clear()
                c_ndi = a3._connected_components_2d(grid, connectivity=conn, same_color=sc_flag, ignore_val=0)
                a3._ndi = None
                a3._CC2D_CACHE.clear()
                c_bfs = a3._connected_components_2d(grid, connectivity=conn, same_color=sc_flag, ignore_val=0)
                s_ndi = {(c["color"], frozenset(zip(c["rows"].tolist(), c["cols"].tolist()))) for c in c_ndi}
                s_bfs = {(c["color"], frozenset(zip(c["rows"].tolist(), c["cols"].tolist()))) for c in c_bfs}
                if s_ndi != s_bfs:
                    cc2d_exact = False
    finally:
        a3._ndi = orig_ndi
        a3._CC2D_CACHE.clear()

    # 5g. Petri-Net invariants, TiK tangent projector, Incremental H1 obstruction vs scipy.linalg.null_space / orth / pinv
    B_inc = rng.integers(-2, 3, size=(8, 12)).astype(np.float64)
    B_inc[7] = B_inc[0] + B_inc[1]
    petri = a3.compute_petri_net_incidence_invariants(B_inc)
    ns_bt = sla.null_space(B_inc.T)
    ns_b = sla.null_space(B_inc)
    petri_p_err = float(np.max(np.abs(petri["pi_p_inv"] - ns_bt @ ns_bt.T)))
    petri_t_err = float(np.max(np.abs(petri["pi_t_inv"] - ns_b @ ns_b.T)))

    J = rng.standard_normal((12, 5))
    J[:, 4] = J[:, 0] - 2.0 * J[:, 1]
    J_pinv, P_perp = a3.compute_tik_tangent_projector(J)
    Q_col = sla.orth(J)
    tik_perp_err = float(np.max(np.abs(P_perp - (np.eye(12) - Q_col @ Q_col.T))))
    tik_pinv_err = float(np.max(np.abs(J_pinv - sla.pinv(J))))

    edges_h1 = [(0, 1, 1.0), (1, 2, 2.0), (2, 0, -0.5), (2, 3, 1.5), (3, 4, 0.7), (4, 2, -1.2), (5, 6, 3.0)]
    dim_h1, harm_e = a3.compute_incremental_h1_obstruction(edges_h1, n_nodes=7, stalk_dim=2, compute_harmonic=True)
    d0 = np.zeros((len(edges_h1), 7), dtype=np.float64)
    w_v = np.zeros(len(edges_h1), dtype=np.float64)
    for idx_e, (u_e, v_e, w_e) in enumerate(edges_h1):
        d0[idx_e, u_e] = -1.0
        d0[idx_e, v_e] = 1.0
        w_v[idx_e] = w_e
    coker = sla.null_space(d0.T)
    harm_ref = float(np.linalg.norm(coker @ (coker.T @ w_v)) / np.linalg.norm(w_v))
    h1_dim_exact = bool(dim_h1 == 2 * coker.shape[1])
    h1_harm_err = abs(harm_e - harm_ref)

    passed = bool(
        max_ppr_csr_err <= 1.0e-6
        and max_ppr_nx_err <= 1.0e-6
        and simplex_brentq_err <= 1.0e-9
        and simplex_slsqp_err <= 1.0e-6
        and simplex_sum_err <= 1.0e-11
        and cobs_svd_err <= 1.0e-5
        and cobs_hmt_err <= 1.0e-3
        and jssa_proj_err <= 1.0e-5
        and hungarian_max_cost_diff <= 1.0e-12
        and set_ds == set_nx
        and set_ds == set_cs
        and rev_topo_ok
        and betti1_exact
        and cc2d_exact
        and petri_p_err <= 1.0e-12
        and petri_t_err <= 1.0e-12
        and tik_perp_err <= 1.0e-12
        and tik_pinv_err <= 1.0e-12
        and h1_dim_exact
        and h1_harm_err <= 1.0e-12
    )
    return {
        "suite": "05_graph_spectral_opt_topology",
        "topocompress_ppr": {
            "oracle": "scipy.sparse.csr_matrix & networkx.pagerank",
            "two_step_max_err_vs_csr": max_ppr_csr_err,
            "stationary_max_err_vs_nx_pagerank": max_ppr_nx_err,
            "passed": bool(max_ppr_csr_err <= 1e-6 and max_ppr_nx_err <= 1e-6),
        },
        "project_simplex_box": {
            "oracle": "scipy.optimize.brentq & scipy.optimize.minimize(SLSQP)",
            "max_err_vs_brentq": simplex_brentq_err,
            "max_err_vs_slsqp": simplex_slsqp_err,
            "sum_constraint_err": simplex_sum_err,
            "passed": bool(simplex_brentq_err <= 1e-9 and simplex_slsqp_err <= 1e-6),
        },
        "cobs_and_jssa_spectral": {
            "oracle": "scipy.linalg.svd & scipy.linalg.eigh",
            "cobs_exact_svd_cov_err": cobs_svd_err,
            "cobs_hmt_spiked_cov_err": cobs_hmt_err,
            "jssa_subspace_projector_err": jssa_proj_err,
            "passed": bool(cobs_svd_err <= 1e-5 and cobs_hmt_err <= 1e-3 and jssa_proj_err <= 1e-5),
        },
        "hungarian_numpy_fallback": {
            "oracle": "scipy.optimize.linear_sum_assignment",
            "max_optimal_cost_diff": hungarian_max_cost_diff,
            "passed": bool(hungarian_max_cost_diff <= 1e-12),
        },
        "tarjan_scc": {
            "oracle": "scipy.sparse.csgraph.connected_components(strong) & networkx.strongly_connected_components",
            "matches_networkx": bool(set_ds == set_nx),
            "matches_csgraph": bool(set_ds == set_cs),
            "reverse_topological_order_valid": rev_topo_ok,
            "num_sccs": len(set_ds),
            "passed": bool(set_ds == set_nx and set_ds == set_cs and rev_topo_ok),
        },
        "betti1_and_cc2d": {
            "oracle": "scipy.ndimage.label",
            "betti1_count_and_mask_exact": betti1_exact,
            "cc2d_bfs_fallback_exact_vs_ndimage": cc2d_exact,
            "beta_1_detected": int(b1_ds),
            "passed": bool(betti1_exact and cc2d_exact),
        },
        "petri_tik_h1_linear_algebra": {
            "oracle": "scipy.linalg.null_space / orth / pinv",
            "petri_pi_p_err": petri_p_err,
            "petri_pi_t_err": petri_t_err,
            "tik_p_perp_err": tik_perp_err,
            "tik_pinv_err": tik_pinv_err,
            "h1_dim_exact": h1_dim_exact,
            "h1_harmonic_energy_err": h1_harm_err,
            "passed": bool(
                petri_p_err <= 1e-12 and petri_t_err <= 1e-12
                and tik_perp_err <= 1e-12 and tik_pinv_err <= 1e-12
                and h1_dim_exact and h1_harm_err <= 1e-12
            ),
        },
        "passed": passed,
    }


# ============================================================================
# Suite 6: Native darksnail_sparse_rs Parity, RNG Isolation & Microbenchmarks
# ============================================================================

def run_suite_06_native_rust_and_microbenchmarks(
    device: torch.device,
    *,
    warmup: int = 5,
    trials: int = 30,
    smoke: bool = False,
) -> Dict[str, Any]:
    lib = sn.find_or_build_sparse_cdylib()
    native_loaded = lib is not None
    require_native = os.environ.get("DARKSNAIL_REQUIRE_NATIVE", "0") == "1"
    if require_native and not native_loaded:
        raise RuntimeError("DARKSNAIL_REQUIRE_NATIVE=1 set, but darksnail_sparse_rs cdylib failed to load!")

    # 6a. C-ABI struct layout parity & RNG non-mutation check
    arena_size = int(lib.sparse_route_arena_size()) if lib is not None else int(ctypes.sizeof(sn.CSparseRouteArena))
    arena_align = int(lib.sparse_route_arena_align()) if lib is not None else 64
    ctypes_size = int(ctypes.sizeof(sn.CSparseRouteArena))

    np.random.seed(123456)
    torch.manual_seed(654321)
    random.seed(777888)
    np_st0 = np.random.get_state()
    th_st0 = torch.get_rng_state().clone()
    py_st0 = random.getstate()

    native_self_check = sn.verify_sparse_native_parity()

    np_st1 = np.random.get_state()
    th_st1 = torch.get_rng_state()
    py_st1 = random.getstate()
    rng_preserved = bool(
        np_st0[0] == np_st1[0]
        and np.array_equal(np_st0[1], np_st1[1])
        and np_st0[2:] == np_st1[2:]
        and torch.equal(th_st0, th_st1)
        and py_st0 == py_st1
    )

    # 6b. Beltrami salience parity vs Python ref & independent fp64 NumPy exact wedge + SciPy MAD
    rng = np.random.default_rng(20260606)
    S_bench = 2048 if smoke else 6000
    w_q = 48
    k_nope = (rng.standard_normal((S_bench, sn.KNOPE_DIM)).astype(np.float32) / math.sqrt(sn.KNOPE_DIM)) * 0.5
    q_tail = (rng.standard_normal((w_q, sn.KNOPE_DIM)).astype(np.float32) / math.sqrt(sn.KNOPE_DIM)) * 0.5
    lambda_qt = 0.35

    sal_rs, mad_rs = sn.compute_knope_beltrami_salience_native(k_nope, q_tail=q_tail, lambda_qt=lambda_qt)
    sal_py, mad_py = sn.compute_knope_beltrami_salience_py(k_nope, q_tail=q_tail, lambda_qt=lambda_qt)

    # Independent fp64 NumPy exact Beltrami wedge oracle
    k64 = k_nope.astype(np.float64)
    q64 = q_tail.astype(np.float64)
    nsq64 = np.sum(k64 * k64, axis=-1)
    dots64 = np.sum(k64[1:] * k64[:-1], axis=-1)
    sal_fp64 = np.zeros(S_bench, dtype=np.float64)
    sal_fp64[1:] = np.sqrt(np.maximum(0.0, nsq64[1:] * nsq64[:-1] - dots64 * dots64))
    sal_fp64 += lambda_qt * np.max(q64 @ k64.T, axis=0)

    # Documented 256-strided sampling & upper-median [128] indexing vs scipy.stats.median_abs_deviation
    stride = S_bench // sn.MAD_SAMPLES if S_bench >= sn.MAD_SAMPLES else 1
    strided_256 = np.array([sal_fp64[i * stride if S_bench >= sn.MAD_SAMPLES else i % S_bench] for i in range(sn.MAD_SAMPLES)], dtype=np.float64)
    mad_scipy_strided = float(sstats.median_abs_deviation(strided_256, scale=1.0))
    mad_upper128 = float(np.sort(np.abs(strided_256 - np.sort(strided_256)[128]))[128])
    sal_err_vs_py = float(np.max(np.abs(sal_rs - sal_py)))
    sal_err_vs_fp64 = float(np.max(np.abs(sal_rs.astype(np.float64) - sal_fp64)))
    mad_err_vs_py = abs(mad_rs - mad_py)
    mad_err_vs_upper128 = abs(mad_rs - mad_upper128)
    mad_delta_vs_scipy_even_avg = abs(mad_rs - mad_scipy_strided)

    # 6c. apply_morse_mad_gate_native parity vs Python & monotone-ramp invariance
    g_rs, m_rs, med_rs, mad_g_rs = sn.apply_morse_mad_gate_native(sal_rs, mad_floor=1e-6, z_threshold=0.0)
    g_py, m_py, med_py, mad_g_py = sn.apply_morse_mad_gate_py(sal_rs, mad_floor=1e-6, z_threshold=0.0)
    morse_err_vs_py = float(np.max(np.abs(g_rs - g_py)))
    morse_mask_exact = bool(np.array_equal(m_rs, m_py))
    ramp_np = np.linspace(0.0, 50.0, S_bench, dtype=np.float32)
    g_ramp_rs, m_ramp_rs, _, _ = sn.apply_morse_mad_gate_native(ramp_np, mad_floor=1e-6, z_threshold=0.0)
    morse_ramp_zero = bool(float(np.max(np.abs(g_ramp_rs))) == 0.0 and int(np.sum(m_ramp_rs)) == 0)

    # 6d. apply_darksnail_block_bridge_native parity vs Python & Theorem 3.1/3.2 invariants
    RB = 128
    NB = (S_bench + RB - 1) // RB
    H_br = 4
    max_c = 32
    lists_init = torch.zeros((1, H_br, NB, max_c), dtype=torch.int32)
    counts_init = torch.zeros((1, H_br, NB), dtype=torch.int32)
    for h_i in range(H_br):
        for q_i in range(NB):
            lists_init[0, h_i, q_i, 0] = 0
            cnt = 1
            int_end = max(0, q_i - 1)
            if 3 < q_i < NB - 2:
                lists_init[0, h_i, q_i, cnt] = 2
                cnt += 1
            for loc in range(int_end, q_i + 1):
                if loc != 0:
                    lists_init[0, h_i, q_i, cnt] = loc
                    cnt += 1
            counts_init[0, h_i, q_i] = cnt
    tok_sal_t = torch.from_numpy(np.stack([sal_rs * (1.0 + 0.1 * h_i) for h_i in range(H_br)]).reshape(1, H_br, S_bench))

    bl_rs = sn.apply_darksnail_block_bridge_native(
        lists_init, counts_init, max_count=max_c, RB=RB, S=S_bench, local_blocks=1, token_salience=tok_sal_t, bridge_k=4
    )
    bl_py = sn.apply_darksnail_block_bridge_py(
        lists_init, counts_init, max_count=max_c, RB=RB, S=S_bench, local_blocks=1, token_salience=tok_sal_t, bridge_k=4
    )
    bridge_exact = bool(torch.equal(bl_rs.lists, bl_py.lists) and torch.equal(bl_rs.counts, bl_py.counts))
    pairs_before, _ = compute_causal_budget(counts_init, S_bench, route_block=RB)
    pairs_after, _ = compute_causal_budget(bl_rs.counts, S_bench, route_block=RB)
    bridge_delta_budget = float((pairs_after - pairs_before).max().item())

    # 6e. Genuine time.perf_counter_ns() Operator Microbenchmarks (warmup >= 5, trials >= 30 in full mode)
    eff_warmup = min(warmup, 2) if smoke else max(5, int(warmup))
    eff_trials = min(trials, 5) if smoke else max(30, int(trials))

    t_sal_rs = _bench_us(
        lambda: sn.compute_knope_beltrami_salience_native(k_nope, q_tail=None, lambda_qt=0.0),
        warmup=eff_warmup,
        trials=eff_trials,
    )
    t_sal_py = _bench_us(
        lambda: sn.compute_knope_beltrami_salience_py(k_nope, q_tail=None, lambda_qt=0.0),
        warmup=eff_warmup,
        trials=eff_trials,
    )
    sp_sal = round(t_sal_py["median_us"] / max(t_sal_rs["median_us"], 1e-9), 3)

    t_morse_rs = _bench_us(
        lambda: sn.apply_morse_mad_gate_native(sal_rs, mad_floor=1e-6, z_threshold=0.0),
        warmup=eff_warmup,
        trials=eff_trials,
    )
    t_morse_py = _bench_us(
        lambda: sn.apply_morse_mad_gate_py(sal_rs, mad_floor=1e-6, z_threshold=0.0),
        warmup=eff_warmup,
        trials=eff_trials,
    )
    sp_morse = round(t_morse_py["median_us"] / max(t_morse_rs["median_us"], 1e-9), 3)

    t_bridge_rs = _bench_us(
        lambda: sn.apply_darksnail_block_bridge_native(
            lists_init, counts_init, max_count=max_c, RB=RB, S=S_bench, local_blocks=1, token_salience=tok_sal_t, bridge_k=4
        ),
        warmup=eff_warmup,
        trials=eff_trials,
    )
    t_bridge_py = _bench_us(
        lambda: sn.apply_darksnail_block_bridge_py(
            lists_init, counts_init, max_count=max_c, RB=RB, S=S_bench, local_blocks=1, token_salience=tok_sal_t, bridge_k=4
        ),
        warmup=eff_warmup,
        trials=eff_trials,
    )
    sp_bridge = round(t_bridge_py["median_us"] / max(t_bridge_rs["median_us"], 1e-9), 3)

    # Decode vs stock F.sdpa microbenchmark at Gemma-4 GQA 32Q:4KV, D=256, S=2048 (or 1024 in smoke)
    S_dec_b = 1024 if smoke else 2048
    NB_dec_b = (S_dec_b + RB - 1) // RB
    gen_mb = torch.Generator(device="cpu").manual_seed(9090)
    q_mb = torch.randn((1, 32, 1, 256), generator=gen_mb).to(device)
    k_mb = torch.randn((1, 4, S_dec_b, 256), generator=gen_mb).to(device)
    v_mb = torch.randn((1, 4, S_dec_b, 256), generator=gen_mb).to(device)
    bb_mb = torch.randint(0, 32, (1, 4, NB_dec_b), generator=gen_mb, dtype=torch.int32).to(device)
    sc_mb = 1.0 / math.sqrt(256)
    t_dec_ds = _bench_us(
        lambda: span_shielded_gemma4_decode(
            q_mb, k_mb, v_mb, block_branch_id=bb_mb, local_window=16, sink_block=True, route_block=RB, sm_scale=sc_mb
        ),
        warmup=eff_warmup,
        trials=eff_trials,
        device=device,
    )
    t_dec_sdpa = _bench_us(
        lambda: F.scaled_dot_product_attention(q_mb, k_mb, v_mb, scale=sc_mb, enable_gqa=True),
        warmup=eff_warmup,
        trials=eff_trials,
        device=device,
    )
    sp_dec = round(t_dec_sdpa["median_us"] / max(t_dec_ds["median_us"], 1e-9), 3)

    native_speedups = [sp_sal, sp_morse, sp_bridge]
    geomean_native_speedup = round(
        float(math.exp(sum(math.log(max(x, 1e-9)) for x in native_speedups) / len(native_speedups))), 3
    )

    passed = bool(
        arena_size == ctypes_size == 796096
        and arena_align == 64
        and arena_size < 1_048_576
        and rng_preserved
        and native_self_check["passed"]
        and float(native_self_check["mad_residual"]) == 0.0
        and sal_err_vs_py <= 1.0e-7
        and sal_err_vs_fp64 <= 1.0e-4
        and mad_err_vs_py <= 1.0e-7
        and mad_err_vs_upper128 <= 1.0e-6
        and morse_err_vs_py <= 1.0e-6
        and morse_mask_exact
        and morse_ramp_zero
        and bridge_exact
        and bridge_delta_budget <= 0.0
    )
    return {
        "suite": "06_native_rust_simd_and_microbenchmarks",
        "native_cdylib_loaded": native_loaded,
        "c_abi_arena_parity": {
            "live_arena_size_bytes": arena_size,
            "ctypes_arena_size_bytes": ctypes_size,
            "alignment_bytes": arena_align,
            "exact_match": bool(arena_size == ctypes_size == 796096 and arena_align == 64),
        },
        "rng_state_isolation_preserved": rng_preserved,
        "parity": {
            "seq_len": S_bench,
            "beltrami_salience_vs_py_max_abs_err": sal_err_vs_py,
            "beltrami_salience_vs_fp64_max_abs_err": sal_err_vs_fp64,
            "beltrami_mad_vs_py_residual": mad_err_vs_py,
            "beltrami_mad_vs_fp64_upper128_residual": mad_err_vs_upper128,
            "beltrami_mad_delta_vs_scipy_even_avg": mad_delta_vs_scipy_even_avg,
            "mad_indexing_note": (
                "darksnail_sparse_rs uses 256-strided subsampling with upper-median index [128] "
                "on sorted 256-element stack arrays, matching the Python reference to 0.000e+00 "
                "while differing from SciPy's even-length midpoint average (0.5*(a[127]+a[128])) "
                "by a single order-statistic spacing."
            ),
            "morse_mad_gate_vs_py_max_abs_err": morse_err_vs_py,
            "morse_mad_gate_mask_exact": morse_mask_exact,
            "morse_mad_gate_monotone_ramp_zero": morse_ramp_zero,
            "block_bridge_exact_integer_match": bridge_exact,
            "block_bridge_delta_budget_causal": bridge_delta_budget,
        },
        "operator_microbenchmarks": {
            "timing_clock": "time.perf_counter_ns",
            "warmup_iterations": eff_warmup,
            "timed_trials": eff_trials,
            "execution_tier": _execution_tier(device),
            "geometric_mean_native_speedup": geomean_native_speedup,
            "operators": {
                "01_knope_beltrami_salience": {
                    "workload": f"S={S_bench}, D_nope=384, w_q=0 (Beltrami wedge + 256-sample MAD)",
                    "native_rust_simd": t_sal_rs,
                    "python_reference": t_sal_py,
                    "measured_speedup": sp_sal,
                },
                "02_morse_mad_gate": {
                    "workload": f"S={S_bench} float32",
                    "native_rust_simd": t_morse_rs,
                    "python_reference": t_morse_py,
                    "measured_speedup": sp_morse,
                },
                "03_darksnail_block_bridge": {
                    "workload": f"S={S_bench}, H=4, NB={NB}, bridge_k=4",
                    "native_rust_simd": t_bridge_rs,
                    "python_reference": t_bridge_py,
                    "measured_speedup": sp_bridge,
                },
                "04_span_shielded_decode_vs_sdpa": {
                    "workload": f"S={S_dec_b}, H_q=32, H_kv=4, D=256 (r=5)",
                    "darksnail_decode": t_dec_ds,
                    "pytorch_stock_sdpa": t_dec_sdpa,
                    "measured_speedup_vs_sdpa": sp_dec,
                },
            },
        },
        "passed": passed,
    }


# ============================================================================
# Top-Level Driver & Unified Receipt Emitter
# ============================================================================

def run_all_external_oracles(
    *,
    smoke: bool = False,
    no_write: bool = False,
    output_path: str = "results/external_oracle_parity_receipts.json",
    warmup: int = 5,
    trials: int = 30,
    device_str: Optional[str] = None,
) -> Dict[str, Any]:
    device = (
        torch.device(device_str)
        if device_str is not None
        else (torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu"))
    )
    tier = _execution_tier(device)
    t_wall0 = time.perf_counter()

    s1 = run_suite_01_attention_oracles(device, smoke=smoke)
    s2 = run_suite_02_dct_ii_oracles()
    s3 = run_suite_03_lie_stiefel_triad()
    s4 = run_suite_04_robust_stats_and_metrics()
    s5 = run_suite_05_graph_spectral_opt_topology()
    s6 = run_suite_06_native_rust_and_microbenchmarks(device, warmup=warmup, trials=trials, smoke=smoke)

    suites = {
        "01_attention_sdpa_and_flex_attention": s1,
        "02_dct_ii_spectral_bases": s2,
        "03_lie_group_stiefel_triad": s3,
        "04_robust_stats_and_metrics": s4,
        "05_graph_spectral_opt_topology": s5,
        "06_native_rust_simd_and_microbenchmarks": s6,
    }
    passed_suites = sum(1 for v in suites.values() if v["passed"])
    total_suites = len(suites)
    all_passed = passed_suites == total_suites
    total_wall_s = round(time.perf_counter() - t_wall0, 3)

    ops = s6["operator_microbenchmarks"]["operators"]
    receipt: Dict[str, Any] = {
        "schema_version": "2.0.0",
        "benchmark_suite": "darksnail_external_oracle_parity",
        "git_commit": _git_commit(),
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "execution_tier": tier,
        "environment": _collect_environment(device),
        "protocol": {
            "timing_clock": "time.perf_counter_ns",
            "warmup_iterations": min(warmup, 2) if smoke else max(5, int(warmup)),
            "timed_trials": min(trials, 5) if smoke else max(30, int(trials)),
            "smoke_mode": bool(smoke),
            "attention_seq_lens": [256, 640] if smoke else [256, 640, 1024, 2048],
            "attention_depths": [2, 5] if smoke else [2, 3, 4, 5],
            "external_oracles": [
                "torch.nn.functional.scaled_dot_product_attention(enable_gqa=True)",
                "torch.nn.attention.flex_attention(BlockMask.from_kv_blocks + causal mask_mod)",
                "scipy.fft.dct / dctn (type=2)",
                "scipy.linalg.solve / expm / svd / eigh / qr / null_space / orth / pinv",
                "scipy.stats.median_abs_deviation / mannwhitneyu / binomtest / permutation_test / wilcoxon / wasserstein_distance",
                "scipy.optimize.brentq / minimize(SLSQP) / linear_sum_assignment",
                "scipy.sparse.csr_matrix / csgraph.connected_components(strong)",
                "scipy.ndimage.label",
                "networkx.pagerank / strongly_connected_components",
            ],
        },
        "results": suites,
        "paired_statistics": {
            "geometric_mean_native_speedup": s6["operator_microbenchmarks"]["geometric_mean_native_speedup"],
            "morse_mad_native_speedup": ops["02_morse_mad_gate"]["measured_speedup"],
            "block_bridge_native_speedup": ops["03_darksnail_block_bridge"]["measured_speedup"],
            "beltrami_salience_native_speedup": ops["01_knope_beltrami_salience"]["measured_speedup"],
            "decode_speedup_vs_stock_sdpa": ops["04_span_shielded_decode_vs_sdpa"]["measured_speedup_vs_sdpa"],
        },
        "summary": {
            "total_suites": total_suites,
            "passed_suites": passed_suites,
            "failed_suites": total_suites - passed_suites,
            "all_passed": all_passed,
            "overall_status": "PASS" if all_passed else "FAIL",
            "total_wall_time_sec": total_wall_s,
            "max_prefill_err_vs_sdpa_fp32": s1["prefill_hils_off"]["max_abs_err_vs_sdpa_fp32"],
            "max_prefill_err_vs_flex_fp32": s1["prefill_hils_off"]["max_abs_err_vs_flex_fp32"],
            "max_hils_prefill_err_vs_sdpa_fp32": s1["prefill_hils_on"]["max_abs_err_vs_sdpa_fp32"],
            "max_decode_err_vs_sdpa_fp32": s1["decode_modes_vs_sdpa"]["max_abs_err_fp32"],
            "live_arena_size_bytes": s6["c_abi_arena_parity"]["live_arena_size_bytes"],
            "rng_state_isolation_preserved": s6["rng_state_isolation_preserved"],
            "geometric_mean_native_speedup": s6["operator_microbenchmarks"]["geometric_mean_native_speedup"],
            "decode_speedup_vs_stock_sdpa": ops["04_span_shielded_decode_vs_sdpa"]["measured_speedup_vs_sdpa"],
        },
    }

    if not no_write:
        out_file = Path(output_path)
        if not out_file.is_absolute():
            out_file = _PROJECT_ROOT / out_file
        out_file.parent.mkdir(parents=True, exist_ok=True)
        with open(out_file, "w", encoding="utf-8") as f:
            json.dump(receipt, f, indent=2)

    print("=" * 80)
    print(f"DarkSnail External Oracle Parity Suite ({tier}, smoke={smoke})")
    for name, res in suites.items():
        print(f"  [{'PASS' if res['passed'] else 'FAIL'}] {name}")
    print(
        f"Summary: {passed_suites}/{total_suites} suites passed in {total_wall_s:.2f}s | "
        f"Prefill SDPA={s1['prefill_hils_off']['max_abs_err_vs_sdpa_fp32']:.2e} | "
        f"Flex={s1['prefill_hils_off']['max_abs_err_vs_flex_fp32']:.2e} | "
        f"Decode={s1['decode_modes_vs_sdpa']['max_abs_err_fp32']:.2e} | "
        f"Native GeoMean={s6['operator_microbenchmarks']['geometric_mean_native_speedup']:.2f}x | "
        f"Decode vs SDPA={ops['04_span_shielded_decode_vs_sdpa']['measured_speedup_vs_sdpa']:.2f}x"
    )
    print("=" * 80)

    if not all_passed:
        sys.exit(1)
    return receipt


def main() -> None:
    parser = argparse.ArgumentParser(description="DarkSnail External Oracle Parity & Microbenchmark Suite")
    parser.add_argument("--smoke", action="store_true", help="Fast CI smoke subset (< 5s)")
    parser.add_argument("--no-write", action="store_true", help="Run without writing output receipt JSON")
    parser.add_argument(
        "--output",
        type=str,
        default="results/external_oracle_parity_receipts.json",
        help="Path to output JSON receipt",
    )
    parser.add_argument("--warmup", type=int, default=5, help="Microbenchmark warmup iterations (>= 5)")
    parser.add_argument("--trials", type=int, default=30, help="Microbenchmark timed trials (>= 30)")
    parser.add_argument("--device", type=str, default=None, help="Execution device (cpu, cuda)")
    args = parser.parse_args()

    run_all_external_oracles(
        smoke=args.smoke,
        no_write=args.no_write,
        output_path=args.output,
        warmup=args.warmup,
        trials=args.trials,
        device_str=args.device,
    )


if __name__ == "__main__":
    main()
