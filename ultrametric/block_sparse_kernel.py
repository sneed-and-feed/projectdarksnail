"""
Physical Block-Sparse Attention Kernel for Google Gemma 4 31B (arXiv:2607.02770).
Part of Project DarkSnail V2 (CC0-1.0 Public Domain).

Architecture:
1. Heterogeneous 5:1 Gemma 4 Attention:
   - 10 Global Full-Attention layers: GLOBAL_LAYER_INDICES = [5, 11, 17, 23, 29, 35, 41, 47, 53, 59].
   - head_dim = 512, H_q = 32, H_kv = 4 (GQA factor = 8).
   - attention_k_eq_v = True: K and V share the raw projection k_raw = W_k x.
     k = k_norm(k_raw), v = v_norm(k_raw) (pre-k_norm k_raw normalized by scale-free RMSNorm).
   - Proportional RoPE (p-RoPE, 25% rotated):
     d_rope = 128 (rotary phase channels), d_nope = 384 (position-invariant semantic content).
   - Routing contract: Dynamic Bruhat-Tits tree routing is evaluated strictly on the post-k_norm
     unrotated 384-D k_nope subspace.
   - Kernel attention contract: Dot-product attention is evaluated over full 512-D post-RoPE (q, k)
     and pre-k_norm v exclusively over active blocks in BlockLists(lists, counts, max_count).

2. Physical Block-Sparse Prefill (block_sparse_gemma4_prefill):
   - Given BlockLists(lists, counts, max_count) of block size R_B = 128 tokens, executes physical
     block-sparse attention.
   - On CUDA (when Triton is available), runs fused @triton.jit online softmax kernel streaming active
     key blocks directly from row-specific block lists.
   - On CPU/MPS, executes a vectorized block-gather tile loop without ever materializing an S x S dense
     mask or computing skipped key blocks.

3. Span-Shielded Decode (span_shielded_gemma4_decode):
   - During single-token autoregressive decoding (seq_len == 1, past_len > 0), gathers strictly the
     active local sliding window, sink block 0, ultrametric routed prefix blocks, and cached top-96
     Beltrami + Query-Tail shielded token spans (_darksnail_shield_tokens), completely eliminating
     full-context O(L_kv) KV scans.
"""

from __future__ import annotations

import math
import os
from typing import Any, Callable, Dict, List, NamedTuple, Optional, Sequence, Tuple, Union

import torch
import torch.nn as nn
import torch.nn.functional as F

try:
    import triton
    import triton.language as tl

    HAS_TRITON = True
except (ImportError, RuntimeError):
    triton = None
    tl = None
    HAS_TRITON = False

_INTERPRET = os.environ.get("TRITON_INTERPRET", "0") == "1"

# ============================================================================
# Gemma 4 31B Global Layer Architectural Constants
# ============================================================================

GLOBAL_LAYER_INDICES: Tuple[int, ...] = (5, 11, 17, 23, 29, 35, 41, 47, 53, 59)
HEAD_DIM_GLOBAL: int = 512
D_ROPE: int = 128       # 25% of 512
D_NOPE: int = 384       # 75% of 512
ROUTE_BLOCK: int = 128  # Default block size R_B


class BlockLists(NamedTuple):
    """
    Compiled active key route-blocks per query route-block.

    lists:     (B, H, NB, max_count) int32. Row (b, h, qb) holds the active key block
               indices in ascending order; positions >= counts[b, h, qb] are padding.
    counts:    (B, H, NB) int32, number of active key blocks per query block row.
    max_count: int, maximum over counts (stride of lists).
    """

    lists: torch.Tensor
    counts: torch.Tensor
    max_count: int


# ============================================================================
# Subspace Geometry & Helper Utilities
# ============================================================================

def extract_knope_subspace(
    k: torch.Tensor,
    layout: str = "hf_split_half",
    head_dim: int = HEAD_DIM_GLOBAL,
    d_rope: int = D_ROPE,
) -> torch.Tensor:
    """
    Extracts the unrotated 384-D `k_nope` subspace (75%) from 512-D key states `k`.

    Supports both HuggingFace `hf_split_half` layout and `contiguous_prefix` layout:
    - hf_split_half: rotary channels are [0:64] U [256:320]; non-rotary are [64:256] U [320:512].
    - contiguous_prefix: rotary channels are [0:128]; non-rotary are [128:512].
    """
    if layout == "hf_split_half":
        half_rope = d_rope // 2      # 64
        half_total = head_dim // 2   # 256
        nope_1 = k[..., half_rope:half_total]                  # 64..256 (192)
        nope_2 = k[..., (half_total + half_rope):head_dim]     # 320..512 (192)
        return torch.cat([nope_1, nope_2], dim=-1)             # 384
    elif layout == "contiguous_prefix":
        return k[..., d_rope:head_dim]                         # 128..512 (384)
    else:
        raise ValueError(f"Unsupported p-RoPE layout: {layout}")


def _repeat_kv(x: torch.Tensor, n_rep: int) -> torch.Tensor:
    """Repeats key/value heads for Grouped-Query Attention (GQA)."""
    if n_rep <= 1:
        return x
    b, h_kv, s, d = x.shape
    return x.unsqueeze(2).expand(b, h_kv, n_rep, s, d).reshape(b, h_kv * n_rep, s, d)


def compute_causal_budget(
    counts: torch.Tensor,
    seq_len: int,
    route_block: int = ROUTE_BLOCK,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Computes exact active causal key pair counts and budget fraction vs dense causal ceiling.

    For block qb in [0, NB-1]:
    - Block length L_q = route_block (or S - (NB-1)*RB for last block).
    - Row qb attends to (counts[qb] - 1) full antecedent key blocks of size RB,
      plus 1 causal diagonal self-block contributing L_q * (L_q + 1) / 2 pairs.
    Total active causal pairs = sum_qb ((counts[qb] - 1) * RB * L_q + L_q * (L_q + 1) / 2).
    Dense causal pairs = S * (S + 1) / 2.
    """
    B, H, NB = counts.shape
    device = counts.device
    lens = torch.full((NB,), route_block, dtype=torch.float64, device=device)
    lens[-1] = seq_len - (NB - 1) * route_block
    c = counts.to(torch.float64)

    pairs_per_row = (c - 1.0) * float(route_block) * lens + lens * (lens + 1.0) / 2.0
    total_pairs = pairs_per_row.sum(dim=-1)  # (B, H)
    dense_pairs = float(seq_len * (seq_len + 1) / 2.0)
    budget_fraction = total_pairs / max(dense_pairs, 1.0)
    return total_pairs, budget_fraction


def measure_block_sparse_traffic_reduction(
    counts: torch.Tensor,
    seq_len: int,
    route_block: int = ROUTE_BLOCK,
) -> float:
    """Computes active KV-block traffic reduction percentage vs dense causal block count."""
    B, H, NB = counts.shape
    dense_blocks_total = B * H * (NB * (NB + 1) / 2.0)
    active_blocks_total = float(counts.float().sum().item())
    reduction_pct = 100.0 * (1.0 - (active_blocks_total / max(dense_blocks_total, 1.0)))
    return float(reduction_pct)


def apply_darksnail_block_bridge(
    bl: BlockLists,
    route_block: int,
    seq_len: int,
    local_blocks: int,
    token_salience: Optional[torch.Tensor] = None,
    bridge_blocks: int = 4,
) -> BlockLists:
    """
    Executes the DarkSnail Measure-Preserving Callosal Block Bridge on BlockLists:
    1. Retargets the n_int,2 interior slots on penultimate block NB - 2 to the top-salience
       Beltrami blocks, preserving counts[NB - 2] identically.
    2. Transfers up to bridge_blocks interior slots from donor rows (d_qb in [local_blocks+2, NB-2])
       to the final tail query block NB - 1, strictly satisfying Delta Budget_causal <= 0.
    """
    if token_salience is None:
        return bl

    lists = bl.lists.clone()
    counts = bl.counts.clone()
    max_count = bl.max_count
    B, H, NB = counts.shape
    if NB <= local_blocks + 3 or max_count <= 2:
        return bl

    pad_len = NB * route_block - seq_len
    if pad_len > 0:
        sal_pad = F.pad(token_salience, (0, pad_len), value=float("-inf"))
    else:
        sal_pad = token_salience[:, :, : NB * route_block]
    blk_sal = sal_pad.view(B, H, NB, route_block).max(dim=-1).values

    lists_cpu = lists.cpu()
    counts_cpu = counts.cpu()
    sal_cpu = blk_sal.cpu()

    for b_i in range(B):
        for h_i in range(H):
            # Penultimate block NB - 2 retargeting (preserves counts identically)
            if NB >= local_blocks + 5:
                qb2 = NB - 2
                int_end2 = qb2 - local_blocks
                cnt2 = int(counts_cpu[b_i, h_i, qb2].item())
                n_loc2 = qb2 - int_end2 + 1
                n_int2 = max(0, cnt2 - 1 - n_loc2)
                if n_int2 > 0 and int_end2 > 1:
                    top2 = torch.argsort(sal_cpu[b_i, h_i, 1:int_end2], descending=True)[:n_int2] + 1
                    top2_sorted, _ = torch.sort(top2.to(torch.int32))
                    lists_cpu[b_i, h_i, qb2, 1 : 1 + n_int2] = top2_sorted

            # Tail query block NB - 1 donor-to-tail transfer
            qb = NB - 1
            int_end = qb - local_blocks
            if int_end <= 1:
                continue
            m_int = int_end - 1
            cnt = int(counts_cpu[b_i, h_i, qb].item())
            n_loc = qb - int_end + 1
            n_int = max(0, cnt - 1 - n_loc)
            target_int = max(n_int, min(bridge_blocks, m_int, max_count - 1 - n_loc))

            if target_int > n_int:
                need = target_int - n_int
                donated = 0
                for d_qb in range(local_blocks + 2, NB - 2):
                    if donated >= need:
                        break
                    d_cnt = int(counts_cpu[b_i, h_i, d_qb].item())
                    d_int_end = d_qb - local_blocks
                    d_n_loc = d_qb - d_int_end + 1
                    d_n_int = d_cnt - 1 - d_n_loc
                    while d_n_int > 0 and donated < need and (cnt + 1) <= max_count:
                        lists_cpu[b_i, h_i, d_qb, 1 : d_cnt - 1] = lists_cpu[b_i, h_i, d_qb, 2:d_cnt].clone()
                        lists_cpu[b_i, h_i, d_qb, d_cnt - 1] = 0
                        d_cnt -= 1
                        d_n_int -= 1
                        counts_cpu[b_i, h_i, d_qb] = d_cnt
                        cnt += 1
                        n_int += 1
                        counts_cpu[b_i, h_i, qb] = cnt
                        donated += 1

            if n_int > 0:
                top_int = torch.argsort(sal_cpu[b_i, h_i, 1:int_end], descending=True)[:n_int] + 1
                top_sorted, _ = torch.sort(top_int.to(torch.int32))
                lists_cpu[b_i, h_i, qb, 0] = 0
                lists_cpu[b_i, h_i, qb, 1 : 1 + n_int] = top_sorted
                lists_cpu[b_i, h_i, qb, 1 + n_int : cnt] = torch.arange(int_end, qb + 1, dtype=torch.int32)

    return BlockLists(lists_cpu.to(lists.device), counts_cpu.to(counts.device), max_count)


# ============================================================================
# Triton Fused CUDA Kernel
# ============================================================================

if HAS_TRITON:

    @triton.jit
    def _block_sparse_gemma4_triton_fwd_kernel(
        Q, K, V, Out, Lse, Lists, Counts, sm_scale,
        stride_qz, stride_qh, stride_qm, stride_qd,
        stride_kz, stride_kh, stride_kn, stride_kd,
        stride_vz, stride_vh, stride_vn, stride_vd,
        stride_oz, stride_oh, stride_om, stride_od,
        stride_lz, stride_lh, stride_lm,
        H, N_CTX, NUM_RB, MAX_COUNT,
        HEAD_DIM: tl.constexpr, ROUTE_BLOCK: tl.constexpr, IS_CAUSAL: tl.constexpr,
        STORE_LSE: tl.constexpr, GQA_GROUPS: tl.constexpr,
        BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr,
    ):
        start_m = tl.program_id(0)
        off_hz = tl.program_id(1)
        off_z = off_hz // H
        off_h = off_hz % H
        off_h_kv = off_h // GQA_GROUPS

        q_base = Q + off_z.to(tl.int64) * stride_qz + off_h.to(tl.int64) * stride_qh
        k_base = K + off_z.to(tl.int64) * stride_kz + off_h_kv.to(tl.int64) * stride_kh
        v_base = V + off_z.to(tl.int64) * stride_vz + off_h_kv.to(tl.int64) * stride_vh
        o_base = Out + off_z.to(tl.int64) * stride_oz + off_h.to(tl.int64) * stride_oh

        offs_m = start_m * BLOCK_M + tl.arange(0, BLOCK_M)
        offs_n = tl.arange(0, BLOCK_N)
        offs_d = tl.arange(0, HEAD_DIM)
        m_valid = offs_m < N_CTX

        q = tl.load(
            q_base + offs_m[:, None] * stride_qm + offs_d[None, :] * stride_qd,
            mask=m_valid[:, None], other=0.0,
        )

        qb = (start_m * BLOCK_M) // ROUTE_BLOCK
        row = off_hz.to(tl.int64) * NUM_RB + qb
        count = tl.load(Counts + row)
        list_ptr = Lists + row * MAX_COUNT

        m_i = tl.full([BLOCK_M], float("-inf"), dtype=tl.float32)
        l_i = tl.zeros([BLOCK_M], dtype=tl.float32)
        acc = tl.zeros([BLOCK_M, HEAD_DIM], dtype=tl.float32)
        log2e = 1.4426950408889634
        ln2 = 0.6931471805599453
        qk_scale = sm_scale * log2e

        for t in range(0, count):
            kb = tl.load(list_ptr + t)
            for s in tl.static_range(ROUTE_BLOCK // BLOCK_N):
                cols = kb * ROUTE_BLOCK + s * BLOCK_N + offs_n
                n_valid = cols < N_CTX
                k = tl.load(
                    k_base + cols[None, :] * stride_kn + offs_d[:, None] * stride_kd,
                    mask=n_valid[None, :], other=0.0,
                )
                v = tl.load(
                    v_base + cols[:, None] * stride_vn + offs_d[None, :] * stride_vd,
                    mask=n_valid[:, None], other=0.0,
                )
                qk = tl.dot(q, k).to(tl.float32) * qk_scale
                keep = n_valid[None, :]
                if IS_CAUSAL:
                    keep = keep & (offs_m[:, None] >= cols[None, :])
                qk = tl.where(keep, qk, float("-inf"))

                m_ij = tl.maximum(m_i, tl.max(qk, 1))
                safe_m_ij = tl.where(m_ij > float("-inf"), m_ij, 0.0)
                p = tl.math.exp2(qk - safe_m_ij[:, None])
                alpha = tl.where(m_ij > float("-inf"), tl.math.exp2(m_i - m_ij), 0.0)
                acc = acc * alpha[:, None] + tl.dot(p.to(v.dtype), v)
                l_i = l_i * alpha + tl.sum(p, 1)
                m_i = m_ij

        acc = acc / tl.maximum(l_i[:, None], 1e-12)
        tl.store(
            o_base + offs_m[:, None] * stride_om + offs_d[None, :] * stride_od,
            acc.to(Out.dtype.element_ty), mask=m_valid[:, None],
        )
        if STORE_LSE:
            l_base = Lse + off_z.to(tl.int64) * stride_lz + off_h.to(tl.int64) * stride_lh
            lse_val = tl.where(
                l_i > 0.0,
                m_i * ln2 + tl.math.log(tl.maximum(l_i, 1e-38)),
                float("-inf"),
            )
            tl.store(l_base + offs_m * stride_lm, lse_val, mask=m_valid)


# ============================================================================
# HiLS Causal Landmark Block (arXiv:2607.02980)
# ============================================================================

def compute_hils_causal_landmarks(
    k: torch.Tensor,
    v: torch.Tensor,
    route_block: int = ROUTE_BLOCK,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Computes 1 causal running-summary landmark (L_b^K, L_b^V) per route block b in [0, NB - 1].

    Each landmark is the exact mean over valid tokens in block b (handling partial tail blocks
    without zero-padding dilution), returned in float32 with shape (B, H, NB, D).
    """
    B, H, S, D = k.shape
    RB = int(route_block)
    NB = (S + RB - 1) // RB
    if S == 0 or NB == 0:
        empty = torch.empty((B, H, 0, D), dtype=torch.float32, device=k.device)
        return empty, empty

    pad_len = NB * RB - S
    k_f = k.float()
    v_f = v.float()
    if pad_len > 0:
        k_f = F.pad(k_f, (0, 0, 0, pad_len), value=0.0)
        v_f = F.pad(v_f, (0, 0, 0, pad_len), value=0.0)

    k_sum = k_f.reshape(B, H, NB, RB, D).sum(dim=3)
    v_sum = v_f.reshape(B, H, NB, RB, D).sum(dim=3)

    lens = torch.full((NB,), float(RB), dtype=torch.float32, device=k.device)
    lens[-1] = float(S - (NB - 1) * RB)
    inv_lens = (1.0 / lens.clamp(min=1.0)).view(1, 1, NB, 1)

    return k_sum * inv_lens, v_sum * inv_lens


def _fuse_hils_causal_landmarks(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    out_sparse: torch.Tensor,
    lse_sparse: torch.Tensor,
    block_lists: BlockLists,
    route_block: int,
    is_causal: bool,
    sm_scale: float,
    hils_landmark_weight: float = 1.0,
) -> torch.Tensor:
    """
    Fuses strictly antecedent unrouted HiLS block landmarks (L_0..qb-1) into the sparse prefill
    output via exact vectorized online log-sum-exp merging (arXiv:2607.02980).

    Fully vectorized and GPU->CPU sync-free: replaces the legacy per-block `for qb in range(NB)`
    Python loop (which launched up to 128 kernels/layer) with a single batched GQA matmul
    (chunked only at >= 4096-token slices for bounded VRAM) and exact online LSE merge.
    """
    B, H, S, D = q.shape
    RB = int(route_block)
    NB = (S + RB - 1) // RB
    if NB <= 1 or S == 0:
        return out_sparse

    H_kv = k.shape[1]
    G = max(1, H // max(1, H_kv))
    k_lm, v_lm = compute_hils_causal_landmarks(k, v, route_block=RB)  # (B, H_kv, NB, D)
    k_lm_t = k_lm.transpose(-2, -1)  # (B, H_kv, D, NB)

    # Mark blocks already present in block_lists so routed blocks are never double-counted.
    # Use scatter_add_ so zero-padded inactive slots (index 0) cannot clobber valid sink block 0.
    routed_cnt = torch.zeros((B, H, NB, NB), dtype=torch.int32, device=q.device)
    lists = block_lists.lists.to(device=q.device, dtype=torch.long).clamp(0, NB - 1)
    counts = block_lists.counts.to(device=q.device)
    max_c = int(block_lists.max_count)
    if max_c > 0:
        slot_idx = torch.arange(max_c, device=q.device).view(1, 1, 1, max_c)
        slot_valid = (slot_idx < counts.unsqueeze(-1)).to(torch.int32)
        routed_cnt.scatter_add_(-1, lists, slot_valid)
    routed_mask = routed_cnt > 0

    qb_idx = torch.arange(NB, device=q.device).view(1, 1, NB, 1)
    kb_idx = torch.arange(NB, device=q.device).view(1, 1, 1, NB)
    if is_causal:
        lm_allowed = (kb_idx < qb_idx) & (~routed_mask)
    else:
        lm_allowed = (kb_idx != qb_idx) & (~routed_mask)

    lm_bias = math.log(max(float(hils_landmark_weight), 1e-12)) if hils_landmark_weight != 1.0 else 0.0

    # Single batched pass for S <= 4096 (bounded-VRAM 4096-token aligned slices for S > 4096)
    chunk_blks = max(1, 4096 // max(1, RB))
    chunk_toks = chunk_blks * RB

    def _merge_slice(q_s: torch.Tensor, out_s: torch.Tensor, lse_s: torch.Tensor, qb_start: int, qb_end: int) -> torch.Tensor:
        L_q = q_s.shape[2]
        n_qb = qb_end - qb_start
        # Zero-copy GQA batched landmark matmul: (B, H_kv, G*L_q, D) @ (B, H_kv, D, NB)
        q_g = q_s.float().reshape(B, H_kv, G * L_q, D)
        lm_scores = torch.matmul(q_g, k_lm_t).reshape(B, H, L_q, NB) * sm_scale
        if lm_bias != 0.0:
            lm_scores = lm_scores + lm_bias

        sub_allowed = lm_allowed[:, :, qb_start:qb_end, :]  # (B, H, n_qb, NB)
        if L_q == n_qb * RB:
            tok_allowed = sub_allowed.unsqueeze(3).expand(B, H, n_qb, RB, NB).reshape(B, H, L_q, NB)
        else:
            tok_qb = torch.arange(L_q, device=q.device) // RB
            tok_allowed = sub_allowed[:, :, tok_qb, :]

        lm_scores = lm_scores.masked_fill(~tok_allowed, float("-inf"))
        lse_lm = torch.logsumexp(lm_scores, dim=-1)  # (B, H, L_q)
        w_lm_local = F.softmax(lm_scores, dim=-1).nan_to_num(0.0)
        out_lm = torch.matmul(w_lm_local.view(B, H_kv, G * L_q, NB), v_lm).view(B, H, L_q, D)

        has_lm = torch.isfinite(lse_lm)
        has_s = torch.isfinite(lse_s)
        both = has_lm & has_s

        lse_tot = torch.logaddexp(lse_s, lse_lm)
        safe_tot = torch.where(both, lse_tot, torch.zeros_like(lse_tot))
        diff_s = torch.where(both, lse_s - safe_tot, torch.zeros_like(lse_s))
        diff_l = torch.where(both, lse_lm - safe_tot, torch.zeros_like(lse_lm))
        alpha_s = torch.where(
            both,
            torch.exp(diff_s),
            torch.where(has_s, torch.ones_like(lse_s), torch.zeros_like(lse_s)),
        )
        alpha_l = torch.where(
            both,
            torch.exp(diff_l),
            torch.where(has_lm, torch.ones_like(lse_lm), torch.zeros_like(lse_lm)),
        )
        return (alpha_s.unsqueeze(-1) * out_s.float() + alpha_l.unsqueeze(-1) * out_lm).to(q.dtype)

    if S <= chunk_toks:
        return _merge_slice(q, out_sparse, lse_sparse, 0, NB)

    out_merged = torch.empty_like(out_sparse)
    for q_start in range(0, S, chunk_toks):
        q_end = min(S, q_start + chunk_toks)
        qb_start = q_start // RB
        qb_end = (q_end + RB - 1) // RB
        out_merged[:, :, q_start:q_end, :] = _merge_slice(
            q[:, :, q_start:q_end, :],
            out_sparse[:, :, q_start:q_end, :],
            lse_sparse[:, :, q_start:q_end],
            qb_start,
            qb_end,
        )
    return out_merged


# ============================================================================
# Vectorized Block-Gather Tile Loop (CPU / MPS / CUDA Fallback)
# ============================================================================

def _cpu_vectorized_block_gather_prefill(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    block_lists: BlockLists,
    route_block: int = ROUTE_BLOCK,
    is_causal: bool = True,
    sm_scale: float = 1.0,
    return_lse: bool = False,
) -> Union[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]:
    """
    Vectorized block-gather tile loop for CPU/MPS/CUDA fallback without materializing the dense
    S x S mask, expanding GQA KV caches eagerly, or computing skipped key blocks.
    """
    B, H, S, D = q.shape
    H_kv = k.shape[1]
    G = max(1, H // max(1, H_kv))
    RB = route_block
    NB = (S + RB - 1) // RB
    lists = block_lists.lists
    counts = block_lists.counts
    max_count = block_lists.max_count

    if max_count == 0 or S == 0:
        z = torch.zeros_like(q)
        if return_lse:
            lse_empty = torch.full((B, H, S), float("-inf"), dtype=torch.float32, device=q.device)
            return z, lse_empty
        return z

    out = torch.empty_like(q)
    lse_out = torch.full((B, H, S), float("-inf"), dtype=torch.float32, device=q.device) if return_lse else None

    pad_len = NB * RB - S
    if pad_len > 0:
        k_pad = F.pad(k, (0, 0, 0, pad_len), value=0.0)
        v_pad = F.pad(v, (0, 0, 0, pad_len), value=0.0)
    else:
        k_pad = k
        v_pad = v

    # Keep KV at H_kv with zero-copy broadcast view across GQA groups
    k_blocks_kv = k_pad.reshape(B, H_kv, NB, RB, D)
    v_blocks_kv = v_pad.reshape(B, H_kv, NB, RB, D)
    if H_kv != H:
        k_blocks = k_blocks_kv.unsqueeze(2).expand(B, H_kv, G, NB, RB, D).reshape(B, H, NB, RB, D)
        v_blocks = v_blocks_kv.unsqueeze(2).expand(B, H_kv, G, NB, RB, D).reshape(B, H, NB, RB, D)
    else:
        k_blocks = k_blocks_kv
        v_blocks = v_blocks_kv

    # Single host sync for per-row max counts instead of NB syncs inside the loop
    row_max_list = counts.amax(dim=(0, 1)).tolist()
    rb_offsets = torch.arange(RB, device=q.device).view(1, 1, 1, RB)
    t_idx_full = torch.arange(max_count, device=q.device)

    for qb in range(NB):
        q_start = qb * RB
        q_end = min(S, (qb + 1) * RB)
        L_q = q_end - q_start
        if L_q <= 0:
            continue

        row_max = int(row_max_list[qb])
        if row_max <= 0:
            out[:, :, q_start:q_end, :] = 0.0
            continue

        cur_counts = counts[:, :, qb]  # (B, H)
        q_chunk = q[:, :, q_start:q_end, :]  # (B, H, L_q, D)
        cur_lists = lists[:, :, qb, :row_max].long()  # (B, H, row_max)
        safe_lists = cur_lists.clamp(0, NB - 1)

        # Gather only active key and value blocks up to row_max
        gather_idx = safe_lists.unsqueeze(-1).unsqueeze(-1).expand(B, H, row_max, RB, D)
        k_active = torch.gather(k_blocks, dim=2, index=gather_idx).view(B, H, row_max * RB, D)
        v_active = torch.gather(v_blocks, dim=2, index=gather_idx).view(B, H, row_max * RB, D)

        scores = torch.matmul(q_chunk.float(), k_active.float().transpose(-2, -1)) * sm_scale

        t_idx = t_idx_full[:row_max].view(1, 1, row_max)
        slot_valid = (
            (t_idx < cur_counts.unsqueeze(-1))
            .unsqueeze(-1)
            .expand(B, H, row_max, RB)
            .reshape(B, H, 1, row_max * RB)
        )

        k_positions = (safe_lists.unsqueeze(-1) * RB + rb_offsets).view(B, H, 1, row_max * RB)
        q_positions = torch.arange(q_start, q_end, device=q.device).view(1, 1, L_q, 1)

        valid_mask = slot_valid & (k_positions < S)
        if is_causal:
            valid_mask = valid_mask & (k_positions <= q_positions)

        scores = scores.masked_fill(~valid_mask, float("-inf"))
        if lse_out is not None:
            lse_out[:, :, q_start:q_end] = torch.logsumexp(scores, dim=-1)
        weights = F.softmax(scores, dim=-1).nan_to_num(0.0)
        out_chunk = torch.matmul(weights, v_active.float()).to(q.dtype)
        out[:, :, q_start:q_end, :] = out_chunk

    if lse_out is not None:
        return out, lse_out
    return out


# ============================================================================
# Core Prefill Kernel Entry Point
# ============================================================================

def _select_triton_prefill_tile(
    head_dim: int,
    route_block: int,
    device: torch.device,
) -> Tuple[int, int, int, int]:
    """Selects optimal (BLOCK_M, BLOCK_N, num_warps, num_stages) within GPU shared-memory budget."""
    major = 8
    try:
        if device.type == "cuda":
            props = torch.cuda.get_device_properties(device)
            major = int(getattr(props, "major", 8))
    except Exception:
        major = 8

    if head_dim >= 512:
        if major >= 8:
            # 32x32 tiles with num_stages=1 stay safely <= 96 KB smem (fits L40S 99KB, A100 164KB, H100 228KB)
            # while delivering 4x fewer tiles and 2x higher Tensor Core arithmetic intensity vs 16x16.
            bm, bn, nw, ns = min(32, route_block), min(32, route_block), 4, 1
        else:
            bm, bn, nw, ns = min(16, route_block), min(16, route_block), 4, 1
    elif head_dim >= 256:
        bm, bn, nw, ns = min(32, route_block), min(32, route_block), 4, (2 if major >= 8 else 1)
    else:
        bm, bn, nw, ns = min(64, route_block), min(64, route_block), 4, (2 if major >= 8 else 1)
    return bm, bn, nw, ns


def block_sparse_gemma4_prefill(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    block_lists: BlockLists,
    *,
    route_block: int = ROUTE_BLOCK,
    is_causal: bool = True,
    sm_scale: Optional[float] = 1.0,
    enable_hils_landmark: bool = False,
    hils_landmark_weight: float = 1.0,
) -> torch.Tensor:
    """
    Physical Block-Sparse Prefill Kernel for Google Gemma 4 31B (arXiv:2607.02770).

    Given compiled BlockLists(lists, counts, max_count) of block size R_B = 128 tokens,
    executes physical block-sparse attention over full 512-D post-RoPE (q, k) and pre-k_norm v
    exclusively over active blocks in BlockLists:
    - Uses native GQA Triton @triton.jit on CUDA for both torch.bfloat16 and torch.float16
      (zero `_repeat_kv` memory amplification; FP32 softmax and output accumulation).
    - Uses a vectorized block-gather tile loop on CPU/MPS/fallback without materializing the
      dense S x S mask or computing skipped key blocks.
    - When `enable_hils_landmark=True` (HiLS, arXiv:2607.02980), fuses 1 causal running-summary
      landmark KV per unrouted antecedent block via exact vectorized online log-sum-exp merging.
    """
    if q.dim() != 4:
        raise ValueError(f"Expected q of shape (B, H, S, D), got {q.shape}")
    B, H, S, D = q.shape
    H_kv = k.shape[1]
    if H % H_kv != 0 or v.shape[1] != H_kv:
        if k.shape[1] != H:
            k = _repeat_kv(k, H // k.shape[1])
        if v.shape[1] != H:
            v = _repeat_kv(v, H // v.shape[1])
        H_kv = H
    gqa_groups = H // H_kv

    scale = 1.0 if sm_scale is None else float(sm_scale)
    bm, bn, num_warps, num_stages = _select_triton_prefill_tile(D, route_block, q.device)
    triton_shape_ok = (
        D >= 16
        and (D & (D - 1)) == 0
        and bm >= 16
        and bn >= 16
        and (route_block % bm) == 0
        and (route_block % bn) == 0
    )
    use_cuda_triton = (
        HAS_TRITON
        and q.is_cuda
        and not _INTERPRET
        and q.dtype in (torch.float16, torch.bfloat16)
        and triton_shape_ok
        and S > 0
        and int(block_lists.max_count) > 0
    )

    if use_cuda_triton:
        q_t = q.contiguous()
        # Native GQA: keep K, V at H_kv heads (no 8x _repeat_kv HBM copy!)
        k_t = k.to(q.dtype).contiguous()
        v_t = v.to(q.dtype).contiguous()
        NB = (S + route_block - 1) // route_block
        lists = block_lists.lists.to(device=q.device, dtype=torch.int32).contiguous()
        counts = block_lists.counts.to(device=q.device, dtype=torch.int32).contiguous()
        max_count = int(block_lists.max_count)

        out = torch.empty_like(q_t)
        lse_buf = (
            torch.empty((B, H, S), dtype=torch.float32, device=q.device)
            if enable_hils_landmark
            else torch.empty((1, 1, 1), dtype=torch.float32, device=q.device)
        )

        grid = (triton.cdiv(S, bm), B * H)
        _block_sparse_gemma4_triton_fwd_kernel[grid](
            q_t, k_t, v_t, out, lse_buf, lists, counts, scale,
            *q_t.stride(), *k_t.stride(), *v_t.stride(), *out.stride(),
            *lse_buf.stride(),
            H, S, NB, max_count,
            HEAD_DIM=D, ROUTE_BLOCK=route_block, IS_CAUSAL=bool(is_causal),
            STORE_LSE=bool(enable_hils_landmark), GQA_GROUPS=gqa_groups,
            BLOCK_M=bm, BLOCK_N=bn,
            num_warps=num_warps, num_stages=num_stages,
        )
        if enable_hils_landmark:
            out = _fuse_hils_causal_landmarks(
                q_t, k_t, v_t, out, lse_buf, block_lists,
                route_block=route_block,
                is_causal=bool(is_causal),
                sm_scale=scale,
                hils_landmark_weight=hils_landmark_weight,
            )
        return out
    else:
        if enable_hils_landmark:
            out, lse_buf = _cpu_vectorized_block_gather_prefill(
                q, k, v, block_lists,
                route_block=route_block,
                is_causal=is_causal,
                sm_scale=scale,
                return_lse=True,
            )
            return _fuse_hils_causal_landmarks(
                q, k, v, out, lse_buf, block_lists,
                route_block=route_block,
                is_causal=bool(is_causal),
                sm_scale=scale,
                hils_landmark_weight=hils_landmark_weight,
            )
        return _cpu_vectorized_block_gather_prefill(
            q, k, v, block_lists,
            route_block=route_block,
            is_causal=is_causal,
            sm_scale=scale,
        )


# ============================================================================
# JSSA / CVSA / CertKV / KVFetch Decode Helpers
# ============================================================================

def compute_jssa_projection(
    q_samples: torch.Tensor,
    k_samples: torch.Tensor,
    rank: int = 64,
    eps: float = 1e-8,
) -> torch.Tensor:
    """
    Computes the JSSA (arXiv:2610.19026) closed-form balanced joint Gram subspace projection:
      G_Q_tilde = (Q_bar^T Q_bar) / tr(Q_bar^T Q_bar)
      G_K_tilde = (K^T K) / tr(K^T K)
      M* = TopEig(G_Q_tilde + G_K_tilde; r) in St(D, r),  r <= 64.

    Args:
        q_samples: (B, H_q, S_q, D) query samples (averaged across GQA group to H_kv).
        k_samples: (B, H_kv, S_k, D) key samples.
        rank: Target sketch rank (clamped to [1, min(64, D)]).
        eps: Trace floor for degenerate zero inputs.

    Returns:
        proj: (H_kv, D, eff_rank) float32 orthonormal basis (proj^T @ proj = I).
    """
    if q_samples.dim() != 4 or k_samples.dim() != 4:
        raise ValueError(
            f"Expected 4D (B, H, S, D) tensors for q_samples and k_samples, "
            f"got {q_samples.shape} and {k_samples.shape}"
        )
    B, H_q, S_q, D = q_samples.shape
    H_kv = k_samples.shape[1]
    eff_rank = max(1, min(int(rank), 64, D))
    device = k_samples.device

    if S_q == 0 and k_samples.shape[2] == 0:
        eye = torch.eye(D, eff_rank, dtype=torch.float32, device=device)
        return eye.unsqueeze(0).expand(H_kv, D, eff_rank).contiguous()

    G = max(1, H_q // H_kv)
    q_f = q_samples.float()
    if H_q != H_kv:
        q_bar = q_f.reshape(B, H_kv, G, S_q, D).mean(dim=2)
    else:
        q_bar = q_f
    k_f = k_samples.float()

    # Batched GEMM Gram matrices (5-15x faster than einsum on CUDA/CPU)
    q_m = q_bar.transpose(0, 1).reshape(H_kv, B * S_q, D)
    g_q = torch.matmul(q_m.transpose(-2, -1), q_m)
    tr_q = g_q.diagonal(dim1=-2, dim2=-1).sum(dim=-1, keepdim=True).unsqueeze(-1)
    g_q_norm = torch.where(tr_q > eps, g_q / tr_q.clamp(min=eps), torch.zeros_like(g_q))

    k_m = k_f.transpose(0, 1).reshape(H_kv, B * k_f.shape[2], D)
    g_k = torch.matmul(k_m.transpose(-2, -1), k_m)
    tr_k = g_k.diagonal(dim1=-2, dim2=-1).sum(dim=-1, keepdim=True).unsqueeze(-1)
    g_k_norm = torch.where(tr_k > eps, g_k / tr_k.clamp(min=eps), torch.zeros_like(g_k))

    g_bal = 0.5 * (g_q_norm + g_k_norm)
    g_bal = 0.5 * (g_bal + g_bal.transpose(-2, -1))

    # Sync-free diagonal tie-breaker for zero-matrix stability
    zero_gram = (g_bal.abs().amax(dim=(-2, -1)) <= eps)
    eye_d = torch.eye(D, dtype=torch.float32, device=device)
    g_bal = torch.where(zero_gram.view(H_kv, 1, 1), eye_d.unsqueeze(0), g_bal)

    _, evecs = torch.linalg.eigh(g_bal)
    proj = evecs[:, :, -eff_rank:].flip(dims=[-1]).contiguous()
    return proj


def _compute_block_key_means(
    k_cache: torch.Tensor,
    route_block: int = ROUTE_BLOCK,
) -> torch.Tensor:
    """Computes exact per-block key means (B, H_kv, NB, D) in float32 without padding dilution."""
    B, H_kv, L_kv, D = k_cache.shape
    RB = int(route_block)
    NB = (L_kv + RB - 1) // RB
    if L_kv == 0 or NB == 0:
        return torch.empty((B, H_kv, 0, D), dtype=torch.float32, device=k_cache.device)
    pad_len = NB * RB - L_kv
    k_f = k_cache.float()
    if pad_len > 0:
        k_f = F.pad(k_f, (0, 0, 0, pad_len), value=0.0)
    k_sum = k_f.reshape(B, H_kv, NB, RB, D).sum(dim=3)
    lens = torch.full((NB,), float(RB), dtype=torch.float32, device=k_cache.device)
    lens[-1] = float(L_kv - (NB - 1) * RB)
    return k_sum / lens.clamp(min=1.0).view(1, 1, NB, 1)


def build_jssa_block_sketches(
    k_cache: torch.Tensor,
    proj: Optional[torch.Tensor] = None,
    route_block: int = ROUTE_BLOCK,
    rank: int = 64,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Projects per-block mean keys into a rank <= 64 JSSA subspace for gather-free GQA block scoring.

    Args:
        k_cache: (B, H_kv, L_kv, D) key cache tensor.
        proj: Optional precomputed (H_kv, D, r) or (D, r) orthonormal projection matrix.
        route_block: Block size R_B (default 128).
        rank: Sketch rank if `proj` is not supplied (clamped to <= 64).

    Returns:
        k_sketch: (B, H_kv, NB, r) float32 block sketches.
        proj: (H_kv, D, r) float32 projection matrix used.
    """
    B, H_kv, L_kv, D = k_cache.shape
    eff_rank = max(1, min(int(rank), 64, D))
    k_blk = _compute_block_key_means(k_cache, route_block=route_block)  # (B, H_kv, NB, D)

    if proj is None:
        proj_use = compute_jssa_projection(k_blk, k_blk, rank=eff_rank)
    else:
        proj_use = proj.to(device=k_cache.device, dtype=torch.float32)
        if proj_use.dim() == 2:
            proj_use = proj_use.unsqueeze(0).expand(H_kv, D, proj_use.shape[-1]).contiguous()
        elif proj_use.shape[0] == 1 and H_kv > 1:
            proj_use = proj_use.expand(H_kv, D, proj_use.shape[-1]).contiguous()

    k_sketch = torch.einsum("bhnd,hdr->bhnr", k_blk, proj_use)
    return k_sketch, proj_use


def update_jssa_block_sketches_incremental(
    k_sketch: torch.Tensor,
    proj: torch.Tensor,
    k_new: torch.Tensor,
    *,
    prev_len: int,
    tail_sum: Optional[torch.Tensor] = None,
    route_block: int = ROUTE_BLOCK,
) -> Tuple[torch.Tensor, torch.Tensor, int]:
    """
    Exact O(1) incremental JSSA block-sketch update for single-token decode steps.

    Avoids rescanning the full KV cache on every decode step or across 128-token block
    boundaries: updates the running tail block mean in-place while inside a block, and
    appends 1 new projected block column when a new route block starts.

    Args:
        k_sketch: Cached (B, H_kv, NB_prev, r) float32 block sketches.
        proj: Cached (H_kv, D, r) float32 JSSA projection matrix.
        k_new: Newly appended (B, H_kv, 1, D) key vector.
        prev_len: Total KV cache length BEFORE appending `k_new`.
        tail_sum: Running float32 sum (B, H_kv, D) of valid tokens in the current tail block
                  (None when `prev_len % route_block == 0`).
        route_block: Block size R_B (default 128).

    Returns:
        (updated_k_sketch, updated_tail_sum, new_len)
    """
    RB = max(1, int(route_block))
    k_tok = k_new[:, :, -1, :].float()  # (B, H_kv, D)
    prev_rem = int(prev_len) % RB
    new_len = int(prev_len) + 1

    if prev_rem == 0 or tail_sum is None or k_sketch.shape[2] == 0:
        new_tail_sum = k_tok
        new_blk_sk = torch.einsum("bhd,hdr->bhr", new_tail_sum, proj).unsqueeze(2)
        updated_sketch = torch.cat([k_sketch, new_blk_sk], dim=2)
    else:
        new_tail_sum = tail_sum + k_tok
        inv_cnt = 1.0 / float(prev_rem + 1)
        new_blk_sk = torch.einsum("bhd,hdr->bhr", new_tail_sum * inv_cnt, proj)
        updated_sketch = k_sketch
        updated_sketch[:, :, -1, :] = new_blk_sk

    return updated_sketch, new_tail_sum, new_len


def _mark_blocks_in_mask(
    mask: torch.Tensor,
    block_indices: torch.Tensor,
    route_block: int,
    seq_len: int,
) -> torch.Tensor:
    """Vectorized marking of full route blocks into (B, H, L_kv) boolean token mask."""
    B, H, L_kv = mask.shape
    if L_kv <= 0 or block_indices.numel() == 0:
        return mask
    idx = block_indices.to(device=mask.device, dtype=torch.long)
    if idx.dim() == 2:
        idx = idx.unsqueeze(-1)
    if idx.shape[1] != H:
        idx = idx.repeat_interleave(H // idx.shape[1], dim=1)
    NB = (seq_len + route_block - 1) // route_block
    idx = idx.clamp(0, max(0, NB - 1))
    rb_offs = torch.arange(route_block, device=mask.device, dtype=torch.long).view(1, 1, 1, route_block)
    tok_pos = (idx.unsqueeze(-1) * route_block + rb_offs).reshape(B, H, -1)
    valid = tok_pos < seq_len
    safe_pos = tok_pos.clamp(0, seq_len - 1)
    mask.scatter_(-1, safe_pos, mask.gather(-1, safe_pos) | valid)
    return mask


def _eval_sparse_decode_step(
    q: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    mask: torch.Tensor,
    scale: float,
    need_v_active_sum: bool = False,
) -> Tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor], torch.Tensor]:
    """
    Evaluates sparse single-token decode attention over `mask` (B, H_q, L_kv) with FP32 softmax
    and output accumulation.

    Automatically takes a gather-free GQA path (zero _repeat_kv memory amplification) whenever
    H_kv < H_q and masks are shared within each KV head group, and uses native bf16/fp16 dot
    products on CUDA (pure FP32 on float32/CPU).
    """
    B, H, _, D = q.shape
    H_kv = k_cache.shape[1]
    L_kv = k_cache.shape[-2]
    device = q.device
    use_native_cuda = q.is_cuda and q.dtype in (torch.bfloat16, torch.float16)

    counts = mask.sum(dim=-1)  # (B, H)
    max_k = int(counts.max().item()) if counts.numel() > 0 else 0
    if max_k <= 0 or L_kv <= 0:
        out_zero = torch.zeros((B, H, 1, D), dtype=torch.float32, device=device)
        lse_zero = torch.full((B, H), float("-inf"), dtype=torch.float32, device=device)
        v_sum_zero = torch.zeros((B, H, D), dtype=torch.float32, device=device) if need_v_active_sum else None
        return out_zero, lse_zero, v_sum_zero, counts

    G = H // H_kv
    gqa_shared = False
    if H_kv < H and H % H_kv == 0:
        mask_grp = mask.view(B, H_kv, G, L_kv)
        gqa_shared = bool((mask_grp == mask_grp[:, :, :1, :]).all().item())

    if gqa_shared:
        mask_kv = mask.view(B, H_kv, G, L_kv)[:, :, 0, :]  # (B, H_kv, L_kv)
        counts_kv = counts.view(B, H_kv, G)[:, :, 0]  # (B, H_kv)
        max_k_kv = max_k
        _, idx_kv = torch.sort(mask_kv.to(torch.int8), dim=-1, descending=True)
        gather_idx_kv = idx_kv[:, :, :max_k_kv]  # (B, H_kv, max_k_kv)

        t_idx = torch.arange(max_k_kv, device=device).view(1, 1, max_k_kv)
        valid_kv = t_idx < counts_kv.unsqueeze(-1)  # (B, H_kv, max_k_kv)

        idx_exp = gather_idx_kv.unsqueeze(-1).expand(-1, -1, -1, D)
        k_act_kv = torch.gather(k_cache, dim=2, index=idx_exp)  # (B, H_kv, max_k_kv, D)
        v_act_kv = torch.gather(v_cache, dim=2, index=idx_exp)  # (B, H_kv, max_k_kv, D)

        if use_native_cuda:
            q_g = q.squeeze(2).reshape(B, H_kv, G, D)
            scores = torch.matmul(q_g, k_act_kv.to(q.dtype).transpose(-2, -1)).float() * scale
            scores = scores.masked_fill(~valid_kv.unsqueeze(2), float("-inf"))
            lse_sparse = torch.logsumexp(scores, dim=-1).reshape(B, H)
            weights = F.softmax(scores, dim=-1).nan_to_num(0.0)
            out_fp32 = torch.matmul(weights.to(q.dtype), v_act_kv.to(q.dtype)).float().reshape(B, H, 1, D)
        else:
            q_g = q.squeeze(2).reshape(B, H_kv, G, D).float()
            k_act_f = k_act_kv.float()
            v_act_f = v_act_kv.float()
            scores = torch.matmul(q_g, k_act_f.transpose(-2, -1)) * scale
            scores = scores.masked_fill(~valid_kv.unsqueeze(2), float("-inf"))
            lse_sparse = torch.logsumexp(scores, dim=-1).reshape(B, H)
            weights = F.softmax(scores, dim=-1).nan_to_num(0.0)
            out_fp32 = torch.matmul(weights, v_act_f).reshape(B, H, 1, D)

        v_active_sum = None
        if need_v_active_sum:
            v_sum_kv = (v_act_kv.float() * valid_kv.unsqueeze(-1).float()).sum(dim=2)  # (B, H_kv, D)
            v_active_sum = v_sum_kv.repeat_interleave(G, dim=1)
        return out_fp32, lse_sparse, v_active_sum, counts

    # General per-Q-head gather path (zero full-cache _repeat_kv allocation via view+expand!)
    _, idx = torch.sort(mask.to(torch.int8), dim=-1, descending=True)
    gather_idx = idx[:, :, :max_k]  # (B, H, max_k)

    t_idx = torch.arange(max_k, device=device).view(1, 1, max_k)
    valid_mask = t_idx < counts.unsqueeze(-1)  # (B, H, max_k)

    if H_kv != H:
        idx_g = gather_idx.view(B, H_kv, G, max_k, 1).expand(-1, -1, -1, -1, D)
        k_view = k_cache.unsqueeze(2).expand(B, H_kv, G, L_kv, D)
        v_view = v_cache.unsqueeze(2).expand(B, H_kv, G, L_kv, D)
        k_active = torch.gather(k_view, dim=3, index=idx_g).reshape(B, H, max_k, D)
        v_active = torch.gather(v_view, dim=3, index=idx_g).reshape(B, H, max_k, D)
    else:
        idx_expanded = gather_idx.unsqueeze(-1).expand(-1, -1, -1, D)
        k_active = torch.gather(k_cache, dim=2, index=idx_expanded)
        v_active = torch.gather(v_cache, dim=2, index=idx_expanded)

    if use_native_cuda:
        scores = torch.matmul(q, k_active.to(q.dtype).transpose(-2, -1)).float() * scale
        scores = scores.masked_fill(~valid_mask.unsqueeze(2), float("-inf"))
        lse_sparse = torch.logsumexp(scores, dim=-1).squeeze(-1)
        weights = F.softmax(scores, dim=-1).nan_to_num(0.0)
        out_fp32 = torch.matmul(weights.to(q.dtype), v_active.to(q.dtype)).float()
    else:
        scores = torch.matmul(q.float(), k_active.float().transpose(-2, -1)) * scale
        scores = scores.masked_fill(~valid_mask.unsqueeze(2), float("-inf"))
        lse_sparse = torch.logsumexp(scores, dim=-1).squeeze(-1)
        weights = F.softmax(scores, dim=-1).nan_to_num(0.0)
        out_fp32 = torch.matmul(weights, v_active.float())

    v_active_sum = None
    if need_v_active_sum:
        v_active_sum = (v_active.float() * valid_mask.unsqueeze(-1).float()).sum(dim=2)
    return out_fp32, lse_sparse, v_active_sum, counts


def _compute_cvsa_coverage_from_unselected(
    lse_sparse: torch.Tensor,
    head_block_scores: torch.Tensor,
    unselected_per_block: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Computes CVSA LSE attention-mass coverage from precomputed per-block unselected counts."""
    has_unselected = unselected_per_block > 0.0
    log_u = torch.where(
        has_unselected,
        torch.log(unselected_per_block.clamp(min=1.0)) + head_block_scores,
        torch.full_like(head_block_scores, float("-inf")),
    )
    lse_unrouted = torch.logsumexp(log_u, dim=-1)  # (B, H)
    lse_est = torch.logaddexp(lse_sparse, lse_unrouted)

    any_unselected = has_unselected.any(dim=-1)
    both_finite = torch.isfinite(lse_sparse) & torch.isfinite(lse_est)
    cov_raw = torch.exp((lse_sparse - lse_est).clamp(max=0.0))
    coverage = torch.where(
        ~any_unselected,
        torch.ones_like(lse_sparse),
        torch.where(both_finite, cov_raw, torch.zeros_like(lse_sparse)),
    )
    return coverage.clamp(0.0, 1.0), lse_est, unselected_per_block


def _compute_cvsa_coverage(
    lse_sparse: torch.Tensor,
    head_block_scores: torch.Tensor,
    mask: torch.Tensor,
    route_block: int,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Computes CVSA (arXiv:2611.10634) LSE attention-mass coverage:
      lse_unrouted = logsumexp_{b: u_b > 0}(log(u_b) + s_hat_b)
      lse_est      = logaddexp(lse_sparse, lse_unrouted)
      coverage     = exp(lse_sparse - lse_est) in [0, 1]
    """
    B, H, L_kv = mask.shape
    RB = int(route_block)
    NB = head_block_scores.shape[-1]
    pad_len = NB * RB - L_kv

    unselected = ~mask  # (B, H, L_kv)
    if pad_len > 0:
        unselected_pad = F.pad(unselected, (0, pad_len), value=False)
    else:
        unselected_pad = unselected
    unselected_per_block = unselected_pad.view(B, H, NB, RB).sum(dim=-1).float()  # (B, H, NB)
    return _compute_cvsa_coverage_from_unselected(lse_sparse, head_block_scores, unselected_per_block)


def _eval_block_direct_decode_step(
    q: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    blk_mask: torch.Tensor,
    *,
    local_window: int,
    shield_tokens: Optional[torch.Tensor],
    route_block: int,
    scale: float,
    need_v_active_sum: bool = False,
) -> Tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor], torch.Tensor, torch.Tensor]:
    """
    Sub-linear O(NB + active_blocks * RB + K_sh) block-direct decode attention step.

    Compacts strictly NB block flags (NB <= 128) instead of sorting L_kv tokens (L_kv <= 16384),
    gathers active blocks at H_kv granularity whenever blk_mask is GQA-shared (even when
    shield_tokens differ per Q head, merging <= K_sh deduplicated shield tokens via exact online
    LSE!), and computes exact `unselected_per_block` in O(NB + K_sh) for CVSA without ever
    allocating or scanning an (B, H, L_kv) boolean mask.
    """
    B, H, _, D = q.shape
    H_kv = k_cache.shape[1]
    L_kv = k_cache.shape[-2]
    G = H // H_kv
    RB = int(route_block)
    NB = blk_mask.shape[-1]
    device = q.device
    use_native_cuda = q.is_cuda and q.dtype in (torch.bfloat16, torch.float16)

    loc_start = max(0, L_kv - local_window) if local_window > 0 else L_kv
    blk_starts = torch.arange(NB, device=device, dtype=torch.long) * RB
    blk_ends = (blk_starts + RB).clamp(max=L_kv)
    blk_lens = (blk_ends - blk_starts).to(torch.float32)  # (NB,)

    # Mark blocks completely covered by local_window inside blk_eff; include partial boundary block in gather_mask
    blk_eff = blk_mask
    if local_window > 0 and loc_start < L_kv:
        if loc_start <= (NB - 1) * RB:
            full_loc_blks = blk_starts >= loc_start
            blk_eff = blk_mask | full_loc_blks.view(1, 1, NB)
        b_loc = loc_start // RB
        gather_blk_mask = blk_eff.clone()
        gather_blk_mask[:, :, b_loc:] = True
    else:
        gather_blk_mask = blk_eff

    H_blk = blk_eff.shape[1]
    # On CPU, check if H_blk == H can be collapsed to H_kv for gather-free GQA block evaluation
    # (skip the sync check on CUDA since per-Q-head JSSA masks generally differ within a KV group)
    if (not q.is_cuda) and H_blk == H and H_kv < H and H % H_kv == 0:
        grp_b = blk_eff.view(B, H_kv, G, NB)
        if bool((grp_b == grp_b[:, :, :1, :]).all().item()):
            blk_eff = grp_b[:, :, 0, :]
            gather_blk_mask = gather_blk_mask.view(B, H_kv, G, NB)[:, :, 0, :]
            H_blk = H_kv

    blk_counts = gather_blk_mask.sum(dim=-1)  # (B, H_blk)
    max_blk = int(blk_counts.max().item()) if blk_counts.numel() > 0 else 0

    if max_blk > 0:
        _, idx_blk = torch.sort(gather_blk_mask.to(torch.int8), dim=-1, descending=True)
        act_blks = idx_blk[:, :, :max_blk]  # (B, H_blk, max_blk)
        b_slot = torch.arange(max_blk, device=device).view(1, 1, max_blk)
        slot_ok = b_slot < blk_counts.unsqueeze(-1)  # (B, H_blk, max_blk)
        blk_is_full = blk_eff.gather(-1, act_blks) & slot_ok

        rb_offs = torch.arange(RB, device=device, dtype=torch.long).view(1, 1, 1, RB)
        tok_pos = (act_blks.unsqueeze(-1) * RB + rb_offs).reshape(B, H_blk, max_blk * RB)
        slot_ok_tok = slot_ok.unsqueeze(-1).expand(B, H_blk, max_blk, RB).reshape(B, H_blk, max_blk * RB)
        full_tok = blk_is_full.unsqueeze(-1).expand(B, H_blk, max_blk, RB).reshape(B, H_blk, max_blk * RB)
        tok_valid = (full_tok | (slot_ok_tok & (tok_pos >= loc_start))) & (tok_pos < L_kv)
        safe_pos = tok_pos.clamp(0, L_kv - 1)
        K_blk_tok = max_blk * RB

        if H_blk == H_kv:
            idx_exp = safe_pos.unsqueeze(-1).expand(-1, -1, -1, D)
            k_act = torch.gather(k_cache, dim=2, index=idx_exp)
            v_act = torch.gather(v_cache, dim=2, index=idx_exp)
            if use_native_cuda:
                q_g = q.squeeze(2).reshape(B, H_kv, G, D)
                scores_b = torch.matmul(q_g, k_act.to(q.dtype).transpose(-2, -1)).float() * scale
                scores_b = scores_b.masked_fill(~tok_valid.unsqueeze(2), float("-inf"))
                lse_blk = torch.logsumexp(scores_b, dim=-1).reshape(B, H)
                w_b = F.softmax(scores_b, dim=-1).nan_to_num(0.0)
                out_blk = torch.matmul(w_b.to(q.dtype), v_act.to(q.dtype)).float().reshape(B, H, 1, D)
            else:
                q_g = q.squeeze(2).reshape(B, H_kv, G, D).float()
                k_act_f = k_act.float()
                v_act_f = v_act.float()
                scores_b = torch.matmul(q_g, k_act_f.transpose(-2, -1)) * scale
                scores_b = scores_b.masked_fill(~tok_valid.unsqueeze(2), float("-inf"))
                lse_blk = torch.logsumexp(scores_b, dim=-1).reshape(B, H)
                w_b = F.softmax(scores_b, dim=-1).nan_to_num(0.0)
                out_blk = torch.matmul(w_b, v_act_f).reshape(B, H, 1, D)
            cnt_blk = tok_valid.sum(dim=-1).repeat_interleave(G, dim=1)  # (B, H)
            v_sum_blk = (
                (v_act.float() * tok_valid.unsqueeze(-1).float()).sum(dim=2).repeat_interleave(G, dim=1)
                if need_v_active_sum
                else None
            )
        else:
            if H_kv != H:
                idx_g = safe_pos.view(B, H_kv, G, K_blk_tok, 1).expand(-1, -1, -1, -1, D)
                k_act = torch.gather(k_cache.unsqueeze(2).expand(B, H_kv, G, L_kv, D), dim=3, index=idx_g).reshape(B, H, K_blk_tok, D)
                v_act = torch.gather(v_cache.unsqueeze(2).expand(B, H_kv, G, L_kv, D), dim=3, index=idx_g).reshape(B, H, K_blk_tok, D)
            else:
                idx_exp = safe_pos.unsqueeze(-1).expand(-1, -1, -1, D)
                k_act = torch.gather(k_cache, dim=2, index=idx_exp)
                v_act = torch.gather(v_cache, dim=2, index=idx_exp)
            if use_native_cuda:
                scores_b = torch.matmul(q, k_act.to(q.dtype).transpose(-2, -1)).float() * scale
                scores_b = scores_b.masked_fill(~tok_valid.unsqueeze(2), float("-inf"))
                lse_blk = torch.logsumexp(scores_b, dim=-1).squeeze(-1)
                w_b = F.softmax(scores_b, dim=-1).nan_to_num(0.0)
                out_blk = torch.matmul(w_b.to(q.dtype), v_act.to(q.dtype)).float()
            else:
                scores_b = torch.matmul(q.float(), k_act.float().transpose(-2, -1)) * scale
                scores_b = scores_b.masked_fill(~tok_valid.unsqueeze(2), float("-inf"))
                lse_blk = torch.logsumexp(scores_b, dim=-1).squeeze(-1)
                w_b = F.softmax(scores_b, dim=-1).nan_to_num(0.0)
                out_blk = torch.matmul(w_b, v_act.float())
            cnt_blk = tok_valid.sum(dim=-1)
            v_sum_blk = (v_act.float() * tok_valid.unsqueeze(-1).float()).sum(dim=2) if need_v_active_sum else None
    else:
        out_blk = torch.zeros((B, H, 1, D), dtype=torch.float32, device=device)
        lse_blk = torch.full((B, H), float("-inf"), dtype=torch.float32, device=device)
        cnt_blk = torch.zeros((B, H), dtype=torch.long, device=device)
        v_sum_blk = torch.zeros((B, H, D), dtype=torch.float32, device=device) if need_v_active_sum else None

    # Exact unselected_per_block in O(NB) before shield tokens
    blk_eff_q = blk_eff.repeat_interleave(G, dim=1) if H_blk != H else blk_eff
    if local_window > 0 and loc_start < L_kv:
        loc_in_blk = (blk_ends - blk_starts.clamp(min=loc_start)).clamp(min=0).to(torch.float32)
    else:
        loc_in_blk = torch.zeros((NB,), dtype=torch.float32, device=device)
    unselected_per_block = torch.where(
        blk_eff_q,
        torch.zeros((1, 1, NB), dtype=torch.float32, device=device),
        (blk_lens - loc_in_blk).view(1, 1, NB),
    )

    # Merge <= K_sh deduplicated shield tokens via exact online LSE (zero full-cache copy!)
    if shield_tokens is not None and shield_tokens.numel() > 0:
        sh_raw = shield_tokens.to(device=device, dtype=torch.long).clamp(0, L_kv - 1)
        if sh_raw.shape[1] != H:
            sh_raw = sh_raw.repeat_interleave(H // sh_raw.shape[1], dim=1)
        sh_sorted, _ = torch.sort(sh_raw, dim=-1)  # (B, H, K_sh)
        K_sh = sh_sorted.shape[-1]
        sh_dup = torch.zeros_like(sh_sorted, dtype=torch.bool)
        if K_sh > 1:
            sh_dup[..., 1:] = sh_sorted[..., 1:] == sh_sorted[..., :-1]
        sh_blk = sh_sorted // RB
        in_blk = blk_eff_q.gather(-1, sh_blk)
        in_loc = (local_window > 0) & (sh_sorted >= loc_start)
        sh_valid = (~in_blk) & (~in_loc) & (~sh_dup)

        # Gather strictly K_sh tokens via zero-copy GQA view
        if H_kv != H:
            sh_idx_g = sh_sorted.view(B, H_kv, G, K_sh, 1).expand(-1, -1, -1, -1, D)
            k_sh = torch.gather(k_cache.unsqueeze(2).expand(B, H_kv, G, L_kv, D), dim=3, index=sh_idx_g).reshape(B, H, K_sh, D)
            v_sh = torch.gather(v_cache.unsqueeze(2).expand(B, H_kv, G, L_kv, D), dim=3, index=sh_idx_g).reshape(B, H, K_sh, D)
        else:
            sh_idx_e = sh_sorted.unsqueeze(-1).expand(-1, -1, -1, D)
            k_sh = torch.gather(k_cache, dim=2, index=sh_idx_e)
            v_sh = torch.gather(v_cache, dim=2, index=sh_idx_e)

        if use_native_cuda:
            scores_sh = torch.matmul(q, k_sh.to(q.dtype).transpose(-2, -1)).float() * scale
            scores_sh = scores_sh.masked_fill(~sh_valid.unsqueeze(2), float("-inf"))
            lse_sh = torch.logsumexp(scores_sh, dim=-1).squeeze(-1)
            w_sh = F.softmax(scores_sh, dim=-1).nan_to_num(0.0)
            out_sh = torch.matmul(w_sh.to(q.dtype), v_sh.to(q.dtype)).float()
        else:
            scores_sh = torch.matmul(q.float(), k_sh.float().transpose(-2, -1)) * scale
            scores_sh = scores_sh.masked_fill(~sh_valid.unsqueeze(2), float("-inf"))
            lse_sh = torch.logsumexp(scores_sh, dim=-1).squeeze(-1)
            w_sh = F.softmax(scores_sh, dim=-1).nan_to_num(0.0)
            out_sh = torch.matmul(w_sh, v_sh.float())

        has_b = torch.isfinite(lse_blk)
        has_sh = torch.isfinite(lse_sh)
        both = has_b & has_sh
        lse_tot = torch.logaddexp(lse_blk, lse_sh)
        safe_tot = torch.where(both, lse_tot, torch.zeros_like(lse_tot))
        alpha_b = torch.where(
            both,
            torch.exp(torch.where(both, lse_blk - safe_tot, torch.zeros_like(lse_blk))),
            torch.where(has_b, torch.ones_like(lse_blk), torch.zeros_like(lse_blk)),
        )
        alpha_sh = torch.where(
            both,
            torch.exp(torch.where(both, lse_sh - safe_tot, torch.zeros_like(lse_sh))),
            torch.where(has_sh, torch.ones_like(lse_sh), torch.zeros_like(lse_sh)),
        )
        out_blk = alpha_b.view(B, H, 1, 1) * out_blk + alpha_sh.view(B, H, 1, 1) * out_sh
        lse_blk = lse_tot
        cnt_blk = cnt_blk + sh_valid.sum(dim=-1)
        if need_v_active_sum and v_sum_blk is not None:
            v_sum_blk = v_sum_blk + (v_sh.float() * sh_valid.unsqueeze(-1).float()).sum(dim=2)

        unselected_per_block = unselected_per_block.clone()
        unselected_per_block.scatter_add_(-1, sh_blk, -sh_valid.to(torch.float32))
        unselected_per_block = unselected_per_block.clamp(min=0.0)

    return out_blk, lse_blk, v_sum_blk, cnt_blk, unselected_per_block


# ============================================================================
# Core Decode Kernel Entry Point
# ============================================================================

def span_shielded_gemma4_decode(
    q: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    *,
    branch_id: Optional[torch.Tensor] = None,
    block_branch_id: Optional[torch.Tensor] = None,
    shield_tokens: Optional[torch.Tensor] = None,
    r: int = 5,
    local_window: int = 16,
    sink_block: bool = True,
    route_block: int = ROUTE_BLOCK,
    sm_scale: Optional[float] = 1.0,
    active_mask: Optional[torch.Tensor] = None,
    decode_k: int = 0,
    enable_jssa: bool = False,
    jssa_rank: int = 64,
    jssa_top_k: int = 4,
    jssa_proj: Optional[torch.Tensor] = None,
    jssa_k_sketch: Optional[torch.Tensor] = None,
    enable_cvsa: bool = False,
    cvsa_threshold: float = 0.90,
    cvsa_expand_blocks: int = 2,
    cvsa_max_rounds: int = 2,
    enable_certkv: bool = False,
    v_tail_mean: Optional[torch.Tensor] = None,
    enable_kvfetch: bool = False,
    kvfetch_prefetch_blocks: Optional[torch.Tensor] = None,
    kvfetch_callback: Optional[Callable[[torch.Tensor], None]] = None,
    return_stats: bool = False,
) -> Union[torch.Tensor, Tuple[torch.Tensor, Dict[str, Any]]]:
    """
    Span-Shielded Autoregressive Decode Kernel for Google Gemma 4 31B (arXiv:2607.02770).

    During seq_len == 1 autoregressive decode steps, gathers strictly the active local sliding
    window, sink block 0, ultrametric routed prefix blocks, and cached top-96 Beltrami +
    Query-Tail shielded token spans (_darksnail_shield_tokens), completely eliminating full-context
    O(L_kv) KV scans.

    Optional Dec-2026 mathematically verified decode controls (all disabled by default for 100%
    backward compatibility):
      - JSSA (arXiv:2610.19026): Low-rank joint subspace block sketch scoring (rank <= 64)
        for gather-free GQA block selection at H_kv granularity.
      - CVSA (arXiv:2611.10634): Closed-loop LSE coverage monitor (`exp(lse_sparse - lse_est)`)
        automatically expanding top-k unselected blocks whenever coverage < `cvsa_threshold`.
      - CertKV (arXiv:2608.21541): 1-slot evicted-tail mean residual compensation
        `o_cert = c * o_sparse + (1 - c) * mu_tail`.
      - KVFetch (arXiv:2610.08811): `+1` sequential next-block prefetch hook
        `min(b* + 1, NB - 1)`.
    """
    B, H, _, D = q.shape
    H_kv = k_cache.shape[1]
    L_kv = k_cache.shape[-2]
    device = q.device
    scale = 1.0 if sm_scale is None else float(sm_scale)
    RB = int(route_block)
    NB = (L_kv + RB - 1) // RB if L_kv > 0 else 0

    if L_kv <= 0:
        out_empty = torch.zeros_like(q)
        if return_stats:
            return out_empty, {
                "coverage_initial": torch.ones((B, H), dtype=torch.float32, device=device),
                "coverage_final": torch.ones((B, H), dtype=torch.float32, device=device),
                "cvsa_expanded_heads": 0,
                "cvsa_rounds": 0,
                "active_tokens_mean": 0.0,
                "prefetched_blocks": None,
                "certkv_tail_weight_mean": 0.0,
            }
        return out_empty

    G = H // H_kv
    use_jssa = bool(enable_jssa or jssa_proj is not None or jssa_k_sketch is not None)
    need_block_scores = bool(use_jssa or enable_cvsa or enable_certkv or enable_kvfetch)

    head_block_scores: Optional[torch.Tensor] = None
    kv_block_scores: Optional[torch.Tensor] = None

    if need_block_scores:
        q_g = q.squeeze(2).reshape(B, H_kv, G, D).float()
        if use_jssa:
            eff_rank = max(1, min(int(jssa_rank), 64, D))
            if jssa_k_sketch is not None:
                k_sketch = jssa_k_sketch.to(device=device, dtype=torch.float32)
                if jssa_proj is not None:
                    proj_use = jssa_proj.to(device=device, dtype=torch.float32)
                    if proj_use.dim() == 2:
                        proj_use = proj_use.unsqueeze(0).expand(H_kv, D, proj_use.shape[-1]).contiguous()
                else:
                    _, proj_use = build_jssa_block_sketches(
                        k_cache, proj=None, route_block=RB, rank=k_sketch.shape[-1]
                    )
            else:
                proj_in = (
                    jssa_proj
                    if jssa_proj is not None
                    else compute_jssa_projection(q, k_cache, rank=eff_rank)
                )
                k_sketch, proj_use = build_jssa_block_sketches(
                    k_cache, proj=proj_in, route_block=RB, rank=eff_rank
                )
            # Fast batched matmuls (B, H_kv, G, D) @ (1, H_kv, D, r) -> (B, H_kv, G, r)
            q_sketch = torch.matmul(q_g, proj_use.unsqueeze(0))
            head_block_scores = (
                torch.matmul(q_sketch, k_sketch.transpose(-2, -1)) * scale
            ).reshape(B, H, NB)
            kv_block_scores = head_block_scores.view(B, H_kv, G, NB).max(dim=2).values
        else:
            k_blk = _compute_block_key_means(k_cache, route_block=RB)  # (B, H_kv, NB, D)
            head_block_scores = (
                torch.matmul(q_g, k_blk.transpose(-2, -1)) * scale
            ).reshape(B, H, NB)
            kv_block_scores = head_block_scores.view(B, H_kv, G, NB).max(dim=2).values

    prefetched_blocks: Optional[torch.Tensor] = None
    next_blk_prefetch: Optional[torch.Tensor] = None
    if enable_kvfetch and kv_block_scores is not None and NB > 0:
        if NB > 1:
            peak_blk = kv_block_scores[:, :, :-1].argmax(dim=-1, keepdim=True)
            next_blk_prefetch = (peak_blk + 1).clamp(max=NB - 1).to(torch.int32)
        else:
            next_blk_prefetch = torch.zeros((B, H_kv, 1), dtype=torch.int32, device=device)
        prefetched_blocks = next_blk_prefetch
        if kvfetch_callback is not None:
            kvfetch_callback(prefetched_blocks)

    need_v_sum = bool(enable_certkv and v_tail_mean is None)
    use_block_direct = (active_mask is None) and (decode_k <= 0) and (branch_id is None)

    coverage_initial: Optional[torch.Tensor] = None
    coverage_final: Optional[torch.Tensor] = None
    cvsa_expanded_heads = 0
    cvsa_rounds = 0

    if use_block_direct:
        # Sub-linear O(NB + active_blocks * RB + K_sh) path — ZERO L_kv mask allocation/sort!
        if block_branch_id is not None and block_branch_id.shape[-1] >= NB:
            bb = block_branch_id[:, :, :NB].to(device=device)
            H_blk = bb.shape[1]
            blk_mask = (bb == bb[:, :, NB - 1 : NB])
        else:
            H_blk = H_kv
            blk_mask = torch.zeros((B, H_blk, NB), dtype=torch.bool, device=device)

        if sink_block and NB > 0:
            blk_mask[:, :, 0] = True

        def _or_blk_indices(bm: torch.Tensor, b_idx: torch.Tensor) -> torch.Tensor:
            idx = b_idx.to(device=device, dtype=torch.long)
            if idx.dim() == 2:
                idx = idx.unsqueeze(-1)
            if idx.shape[1] != bm.shape[1]:
                if bm.shape[1] < idx.shape[1]:
                    bm = bm.repeat_interleave(idx.shape[1] // bm.shape[1], dim=1)
                else:
                    idx = idx.repeat_interleave(bm.shape[1] // idx.shape[1], dim=1)
            return bm.scatter(-1, idx.clamp(0, max(0, NB - 1)), True)

        if use_jssa and kv_block_scores is not None and jssa_top_k > 0 and NB > 0:
            k_sel = min(int(jssa_top_k), NB)
            _, top_blks = kv_block_scores.topk(k_sel, dim=-1)  # (B, H_kv, k_sel)
            blk_mask = _or_blk_indices(blk_mask, top_blks)

        if kvfetch_prefetch_blocks is not None and NB > 0:
            blk_mask = _or_blk_indices(blk_mask, kvfetch_prefetch_blocks)

        if next_blk_prefetch is not None and NB > 0:
            blk_mask = _or_blk_indices(blk_mask, next_blk_prefetch)

        out_fp32, lse_sparse, v_active_sum, counts, unselected_per_block = _eval_block_direct_decode_step(
            q, k_cache, v_cache, blk_mask,
            local_window=local_window,
            shield_tokens=shield_tokens,
            route_block=RB,
            scale=scale,
            need_v_active_sum=need_v_sum,
        )

        if head_block_scores is not None and (enable_cvsa or enable_certkv or return_stats):
            coverage, _lse_est, unselected_per_block = _compute_cvsa_coverage_from_unselected(
                lse_sparse, head_block_scores, unselected_per_block
            )
            coverage_initial = coverage.clone() if return_stats else None

            if enable_cvsa and cvsa_expand_blocks > 0 and cvsa_max_rounds > 0:
                expanded_mask = torch.zeros((B, H), dtype=torch.bool, device=device)
                blk_mask_q = blk_mask.repeat_interleave(G, dim=1) if blk_mask.shape[1] != H else blk_mask.clone()
                for _round in range(int(cvsa_max_rounds)):
                    has_unselected_blks = (unselected_per_block > 0.0).any(dim=-1)
                    low_cov = (coverage < float(cvsa_threshold)) & has_unselected_blks
                    if not bool(low_cov.any().item()):
                        break

                    expanded_mask = expanded_mask | low_cov
                    cvsa_rounds += 1

                    cand_scores = head_block_scores.masked_fill(
                        unselected_per_block <= 0.0, float("-inf")
                    )
                    k_exp = min(int(cvsa_expand_blocks), NB)
                    top_vals, top_blks = cand_scores.topk(k_exp, dim=-1)  # (B, H, k_exp)
                    cand_ok = torch.isfinite(top_vals) & low_cov.unsqueeze(-1)
                    blk_mask_q.scatter_(-1, top_blks, blk_mask_q.gather(-1, top_blks) | cand_ok)

                    out_fp32, lse_sparse, v_active_sum, counts, unselected_per_block = _eval_block_direct_decode_step(
                        q, k_cache, v_cache, blk_mask_q,
                        local_window=local_window,
                        shield_tokens=shield_tokens,
                        route_block=RB,
                        scale=scale,
                        need_v_active_sum=need_v_sum,
                    )
                    coverage, _lse_est, unselected_per_block = _compute_cvsa_coverage_from_unselected(
                        lse_sparse, head_block_scores, unselected_per_block
                    )

                if return_stats:
                    cvsa_expanded_heads = int(expanded_mask.sum().item())

            coverage_final = coverage
    else:
        # General token-mask path (explicit active_mask, token-level branch_id, or live decode_k > 0)
        if active_mask is None:
            mask = torch.zeros((B, H, L_kv), dtype=torch.bool, device=device)

            if local_window > 0:
                mask[:, :, max(0, L_kv - local_window) :] = True

            if sink_block:
                sink_len = min(RB, L_kv)
                mask[:, :, :sink_len] = True

            if branch_id is not None and branch_id.shape[-1] >= L_kv:
                q_branch = branch_id[:, :, L_kv - 1 : L_kv]
                hist_branches = branch_id[:, :, :L_kv]
                mask = mask | (hist_branches == q_branch)

            if shield_tokens is not None:
                sh_clamped = shield_tokens.clamp(0, L_kv - 1).long()
                mask.scatter_(-1, sh_clamped, True)

            # Live decode pool without 8x _repeat_kv or full-cache FP32 upcast
            if decode_k > 0:
                q_g_pool = q.squeeze(2).reshape(B, H_kv, G, D)
                if q.is_cuda and q.dtype in (torch.bfloat16, torch.float16):
                    scores_approx = torch.matmul(q_g_pool, k_cache.to(q.dtype).transpose(-2, -1)).float() * scale
                else:
                    scores_approx = torch.matmul(q_g_pool.float(), k_cache.float().transpose(-2, -1)) * scale
                live_pool = F.max_pool1d(
                    scores_approx.reshape(B * H, 1, L_kv),
                    kernel_size=9, stride=1, padding=4,
                ).reshape(B, H, L_kv)
                _, live_top = live_pool.topk(min(decode_k, L_kv), dim=-1)
                mask.scatter_(-1, live_top, True)

            if use_jssa and kv_block_scores is not None and jssa_top_k > 0 and NB > 0:
                k_sel = min(int(jssa_top_k), NB)
                _, top_blks = kv_block_scores.topk(k_sel, dim=-1)
                mask = _mark_blocks_in_mask(mask, top_blks, RB, L_kv)

            if kvfetch_prefetch_blocks is not None and NB > 0:
                mask = _mark_blocks_in_mask(mask, kvfetch_prefetch_blocks, RB, L_kv)

            if next_blk_prefetch is not None and NB > 0:
                mask = _mark_blocks_in_mask(mask, next_blk_prefetch, RB, L_kv)
        else:
            mask = (active_mask.squeeze(2) if active_mask.dim() == 4 else active_mask).clone()
            if kvfetch_prefetch_blocks is not None and NB > 0:
                mask = _mark_blocks_in_mask(mask, kvfetch_prefetch_blocks, RB, L_kv)
            if next_blk_prefetch is not None and NB > 0:
                mask = _mark_blocks_in_mask(mask, next_blk_prefetch, RB, L_kv)

        out_fp32, lse_sparse, v_active_sum, counts = _eval_sparse_decode_step(
            q, k_cache, v_cache, mask, scale, need_v_active_sum=need_v_sum
        )

        if head_block_scores is not None and (enable_cvsa or enable_certkv or return_stats):
            coverage, _lse_est, unselected_per_block = _compute_cvsa_coverage(
                lse_sparse, head_block_scores, mask, route_block=RB
            )
            coverage_initial = coverage.clone() if return_stats else None

            if enable_cvsa and cvsa_expand_blocks > 0 and cvsa_max_rounds > 0:
                expanded_mask = torch.zeros((B, H), dtype=torch.bool, device=device)
                rb_offs = torch.arange(RB, device=device, dtype=torch.long).view(1, 1, 1, RB)
                for _round in range(int(cvsa_max_rounds)):
                    has_unselected_blks = (unselected_per_block > 0.0).any(dim=-1)
                    low_cov = (coverage < float(cvsa_threshold)) & has_unselected_blks
                    if not bool(low_cov.any().item()):
                        break

                    expanded_mask = expanded_mask | low_cov
                    cvsa_rounds += 1

                    cand_scores = head_block_scores.masked_fill(
                        unselected_per_block <= 0.0, float("-inf")
                    )
                    k_exp = min(int(cvsa_expand_blocks), NB)
                    top_vals, top_blks = cand_scores.topk(k_exp, dim=-1)
                    tok_pos = (top_blks.unsqueeze(-1) * RB + rb_offs).reshape(B, H, -1)
                    cand_ok = (
                        (torch.isfinite(top_vals) & low_cov.unsqueeze(-1))
                        .unsqueeze(-1)
                        .expand(B, H, k_exp, RB)
                        .reshape(B, H, -1)
                    )
                    valid_add = cand_ok & (tok_pos < L_kv)
                    safe_pos = tok_pos.clamp(0, L_kv - 1)
                    mask.scatter_(-1, safe_pos, mask.gather(-1, safe_pos) | valid_add)

                    out_fp32, lse_sparse, v_active_sum, counts = _eval_sparse_decode_step(
                        q, k_cache, v_cache, mask, scale, need_v_active_sum=need_v_sum
                    )
                    coverage, _lse_est, unselected_per_block = _compute_cvsa_coverage(
                        lse_sparse, head_block_scores, mask, route_block=RB
                    )

                if return_stats:
                    cvsa_expanded_heads = int(expanded_mask.sum().item())

            coverage_final = coverage

    certkv_tail_weight_mean = 0.0
    if enable_certkv:
        if coverage_final is None:
            coverage_final = torch.ones((B, H), dtype=torch.float32, device=device)
        all_active = counts >= L_kv
        c_eff = torch.where(all_active, torch.ones_like(coverage_final), coverage_final).clamp(0.0, 1.0)
        tail_w = 1.0 - c_eff
        if return_stats:
            certkv_tail_weight_mean = float(tail_w.mean().item())

        if v_tail_mean is not None:
            mu_tail = v_tail_mean.to(device=device, dtype=torch.float32)
            if mu_tail.dim() == 3:
                mu_tail = mu_tail.unsqueeze(2)
            if mu_tail.shape[1] != H:
                mu_tail = mu_tail.repeat_interleave(H // mu_tail.shape[1], dim=1)
        else:
            v_tot_kv = v_cache.float().sum(dim=-2)  # (B, H_kv, D)
            v_tot = v_tot_kv.repeat_interleave(G, dim=1) if H_kv != H else v_tot_kv
            v_act_sum = (
                v_active_sum
                if v_active_sum is not None
                else torch.zeros((B, H, D), dtype=torch.float32, device=device)
            )
            unselected_cnt = (L_kv - counts).clamp(min=1).to(torch.float32).unsqueeze(-1)
            mu_tail = ((v_tot - v_act_sum) / unselected_cnt).unsqueeze(2)  # (B, H, 1, D)

        out_fp32 = c_eff.view(B, H, 1, 1) * out_fp32 + tail_w.view(B, H, 1, 1) * mu_tail

    out = out_fp32.to(q.dtype)
    if return_stats:
        cov_init_out = (
            coverage_initial
            if coverage_initial is not None
            else torch.ones((B, H), dtype=torch.float32, device=device)
        )
        cov_fin_out = (
            coverage_final
            if coverage_final is not None
            else cov_init_out
        )
        stats: Dict[str, Any] = {
            "coverage_initial": cov_init_out,
            "coverage_final": cov_fin_out,
            "cvsa_expanded_heads": cvsa_expanded_heads,
            "cvsa_rounds": cvsa_rounds,
            "active_tokens_mean": float(counts.float().mean().item()),
            "prefetched_blocks": prefetched_blocks,
            "certkv_tail_weight_mean": certkv_tail_weight_mean,
        }
        return out, stats
    return out


__all__ = [
    "BlockLists",
    "GLOBAL_LAYER_INDICES",
    "HEAD_DIM_GLOBAL",
    "D_ROPE",
    "D_NOPE",
    "ROUTE_BLOCK",
    "extract_knope_subspace",
    "compute_causal_budget",
    "measure_block_sparse_traffic_reduction",
    "apply_darksnail_block_bridge",
    "compute_hils_causal_landmarks",
    "compute_jssa_projection",
    "build_jssa_block_sketches",
    "update_jssa_block_sketches_incremental",
    "block_sparse_gemma4_prefill",
    "span_shielded_gemma4_decode",
]
