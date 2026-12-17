"""
darksnail.external_sparse_baselines: Objective, Version-Pinned External Sparse-Attention
& KV-Cache Compression Baselines + Frozen-KV-Trace Replay Protocol for Project DarkSnail.

Zero-extra-dependency pure PyTorch + NumPy + Safetensors implementations of canonical
2023-2026 sparse-attention and KV-cache eviction methods, strictly budget-matched to
DarkSnail's exact causal pair count (prefill) and total active KV token count (decode),
plus an optional `kvpress==0.5.5` cross-check adapter when installed.

Design Principles (Zero Strawmen):
1. Every baseline carries explicit metadata: training regime, phase, granularity,
   GQA sharing mode, citation/arXiv URL, and auxiliary metadata byte budget.
2. Prefill baselines match DarkSnail's exact causal pair budget
   (`ultrametric.block_sparse_kernel.compute_causal_budget`) per (layer, head)
   with hard assertions.
3. Decode baselines strictly count ALL attended KV entries (sink + local + observation
   window + heavy hitters / routed / shielded) toward `K_active <= K_DarkSnail`.
4. Gemma 4 31B architectural specifics (`arXiv:2607.02770`) are honored faithfully:
   `sm_scale = 1.0`, `attention_k_eq_v = True`, `k_norm` (learned RMSNorm),
   `v_norm` (scale-free RMSNorm, constant `||v||_2 = sqrt(D)`), and 25% `p-RoPE`.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from datetime import datetime, timezone
import hashlib
import importlib.metadata
import json
import math
from pathlib import Path
from typing import Any, Dict, List, Literal, Optional, Sequence, Tuple, Union

import torch
import torch.nn.functional as F

from darksnail.gemma4 import (
    GEMMA4_31B_SPEC,
    Gemma4RMSNorm,
    Gemma4RMSNormNoScale,
    apply_gemma4_prope,
    build_gemma4_prope_cache,
)
from ultrametric.block_sparse_kernel import (
    BlockLists,
    D_NOPE,
    D_ROPE,
    HEAD_DIM_GLOBAL,
    ROUTE_BLOCK,
    _repeat_kv,
    block_sparse_gemma4_prefill,
    compute_causal_budget,
)

FROZEN_KV_TRACE_SCHEMA_VERSION: str = "darksnail.frozen_kv_trace.v1"
KVPRESS_PINNED_VERSION: str = "0.5.5"
TRANSFORMERS_MIN_GEMMA4_VERSION: str = "5.5.0"


# ============================================================================
# 1. Baseline Metadata Registry
# ============================================================================


@dataclass(frozen=True)
class BaselineMetadata:
    """Explicit methodological metadata preventing apples-to-oranges comparisons."""

    name: str
    citation: str
    arxiv_url: str
    training_regime: Literal["training_free", "self_distilled", "oracle"]
    phase: Literal["prefill", "decode", "both"]
    granularity: str
    gqa_sharing: Literal["kv_grouped", "per_q_head", "both"]
    aux_metadata_bytes_desc: str
    notes: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


BASELINE_REGISTRY: Dict[str, BaselineMetadata] = {
    "dense_sdpa": BaselineMetadata(
        name="dense_sdpa",
        citation="PyTorch stock F.scaled_dot_product_attention",
        arxiv_url="https://pytorch.org/docs/stable/generated/torch.nn.functional.scaled_dot_product_attention.html",
        training_regime="oracle",
        phase="both",
        granularity="dense",
        gqa_sharing="both",
        aux_metadata_bytes_desc="0 B",
        notes="Exact dense causal reference oracle.",
    ),
    "darksnail_v5": BaselineMetadata(
        name="darksnail_v5",
        citation="Project DarkSnail v0.3.0 (v5 KV-grouped binary D-LSA + Beltrami Bridge + Span-Shielded Decode)",
        arxiv_url="https://doi.org/10.5281/zenodo.23497692",
        training_regime="self_distilled",
        phase="both",
        granularity="block_128",
        gqa_sharing="kv_grouped",
        aux_metadata_bytes_desc="~3.05 MB/global-layer learned sidecar (30.53 MB total across 10 layers)",
        notes="Uses committed checkpoints/router_sidecars/gemma4_31b_router_v5_dec2026.safetensors.",
    ),
    "window": BaselineMetadata(
        name="window",
        citation="Local Sliding-Window Causal Attention (iso-budget)",
        arxiv_url="https://arxiv.org/abs/2004.05150",
        training_regime="training_free",
        phase="both",
        granularity="block_128",
        gqa_sharing="both",
        aux_metadata_bytes_desc="0 B",
        notes="Retains exact row-matched count of most-recent causal blocks.",
    ),
    "streaming_llm_block": BaselineMetadata(
        name="streaming_llm_block",
        citation="Xiao et al., StreamingLLM (ICLR 2024, arXiv:2309.17453)",
        arxiv_url="https://arxiv.org/abs/2309.17453",
        training_regime="training_free",
        phase="prefill",
        granularity="block_128",
        gqa_sharing="both",
        aux_metadata_bytes_desc="0 B",
        notes="Block-aligned StreamingLLM: sink block 0 + most-recent causal blocks matching exact row count.",
    ),
    "quest_block128": BaselineMetadata(
        name="quest_block128",
        citation="Tang et al., Quest (ICML 2024, arXiv:2406.10774)",
        arxiv_url="https://arxiv.org/abs/2406.10774",
        training_regime="training_free",
        phase="prefill",
        granularity="block_128",
        gqa_sharing="both",
        aux_metadata_bytes_desc="2 * NB * H_kv * D * dtype_bytes (per-block channel min/max)",
        notes="Iso-grid R_B=128 exact channel-wise min/max bounding-box upper bound.",
    ),
    "quest_page16": BaselineMetadata(
        name="quest_page16",
        citation="Tang et al., Quest canonical page_size=16 (ICML 2024, arXiv:2406.10774)",
        arxiv_url="https://arxiv.org/abs/2406.10774",
        training_regime="training_free",
        phase="prefill",
        granularity="page_16",
        gqa_sharing="both",
        aux_metadata_bytes_desc="2 * (S/16) * H_kv * D * dtype_bytes (per-16-tok-page channel min/max)",
        notes="Canonical Quest page granularity (P=16) strictly capped to <= DarkSnail causal pairs.",
    ),
    "moba": BaselineMetadata(
        name="moba",
        citation="Lu et al. / Moonshot, MoBA: Mixture of Block Attention (Feb 2025, arXiv:2502.13189)",
        arxiv_url="https://arxiv.org/abs/2502.13189",
        training_regime="training_free",
        phase="prefill",
        granularity="block_128",
        gqa_sharing="both",
        aux_metadata_bytes_desc="NB * H_kv * D * dtype_bytes (per-block key centroids)",
        notes="Per-token query dot mean-key block gate with hard self-block g_self=1; tests 1/R_B needle dilution.",
    ),
    "minference_block": BaselineMetadata(
        name="minference_block",
        citation="Jiang et al., MInference 1.0 Block-Sparse (NeurIPS 2024, arXiv:2407.02490)",
        arxiv_url="https://arxiv.org/abs/2407.02490",
        training_regime="training_free",
        phase="prefill",
        granularity="block_128",
        gqa_sharing="both",
        aux_metadata_bytes_desc="NB * (H_q + H_kv) * D * dtype_bytes (block mean Q and K)",
        notes="MeanPool(Q) @ MeanPool(K)^T causal block-sparse selector.",
    ),
    "xattention_topk": BaselineMetadata(
        name="xattention_topk",
        citation="Xu et al. / MIT Han Lab, XAttention (ICML 2025, arXiv:2503.16428)",
        arxiv_url="https://arxiv.org/abs/2503.16428",
        training_regime="training_free",
        phase="prefill",
        granularity="block_128",
        gqa_sharing="both",
        aux_metadata_bytes_desc="0 B persistent (ephemeral O(S^2/S_str) antidiagonal score buffer)",
        notes="Strided antidiagonal proxy (S_str=8) with softmax block-sum top-k iso-budget selection.",
    ),
    "exact_mass_oracle": BaselineMetadata(
        name="exact_mass_oracle",
        citation="Exact Dense Attention-Mass Block Oracle (same per-row block budget)",
        arxiv_url="https://arxiv.org/abs/2611.21917",
        training_regime="oracle",
        phase="prefill",
        granularity="block_128",
        gqa_sharing="both",
        aux_metadata_bytes_desc="N/A (requires dense O(S^2) attention matrix)",
        notes="Theoretical upper bound at identical per-row block counts (matches darksnail/gemma4.py L1521).",
    ),
    "streaming_llm_decode": BaselineMetadata(
        name="streaming_llm_decode",
        citation="Xiao et al., StreamingLLM (ICLR 2024, arXiv:2309.17453)",
        arxiv_url="https://arxiv.org/abs/2309.17453",
        training_regime="training_free",
        phase="decode",
        granularity="token",
        gqa_sharing="both",
        aux_metadata_bytes_desc="0 B",
        notes="Canonical s=4 sink tokens + (budget - s) most recent tokens; sinks counted in budget.",
    ),
    "h2o_decode": BaselineMetadata(
        name="h2o_decode",
        citation="Zhang et al., H2O: Heavy-Hitter Oracle (NeurIPS 2023, arXiv:2306.14048)",
        arxiv_url="https://arxiv.org/abs/2306.14048",
        training_regime="training_free",
        phase="decode",
        granularity="token",
        gqa_sharing="both",
        aux_metadata_bytes_desc="L_kv * H_eval * 4 B (cumulative attention score buffer)",
        notes="Cumulative causal prefill attention mass C_j = sum_{tau>=j} alpha_{tau,j}; 50% recent + 50% HH.",
    ),
    "tova_decode": BaselineMetadata(
        name="tova_decode",
        citation="Oren et al., TOVA: Transformers are Multi-State RNNs (EMNLP 2024, arXiv:2401.06104)",
        arxiv_url="https://arxiv.org/abs/2401.06104",
        training_regime="training_free",
        phase="decode",
        granularity="token",
        gqa_sharing="both",
        aux_metadata_bytes_desc="0 B persistent (memoryless last-query attention vector)",
        notes="Strictly memoryless last-prompt-query attention alpha_{L-1, j} (no cumulative history).",
    ),
    "snapkv_maxpool_decode": BaselineMetadata(
        name="snapkv_maxpool_decode",
        citation="Li et al., SnapKV max_pool1d (NeurIPS 2024, arXiv:2404.14469)",
        arxiv_url="https://arxiv.org/abs/2404.14469",
        training_regime="training_free",
        phase="decode",
        granularity="token",
        gqa_sharing="both",
        aux_metadata_bytes_desc="0 B persistent (w=32 observation window attention)",
        notes="Observation window w=32 (counted inside budget!) + max_pool1d(k=7) + top-(B-w).",
    ),
    "snapkv_avgpool_decode": BaselineMetadata(
        name="snapkv_avgpool_decode",
        citation="Li et al., SnapKV avg_pool1d (NeurIPS 2024, arXiv:2404.14469)",
        arxiv_url="https://arxiv.org/abs/2404.14469",
        training_regime="training_free",
        phase="decode",
        granularity="token",
        gqa_sharing="both",
        aux_metadata_bytes_desc="0 B persistent (w=32 observation window attention)",
        notes="Observation window w=32 (counted inside budget!) + avg_pool1d(k=7) + top-(B-w).",
    ),
    "knorm_post_norm_decode": BaselineMetadata(
        name="knorm_post_norm_decode",
        citation="Devoto et al., Knorm post-k_norm (EMNLP 2024, arXiv:2406.11430)",
        arxiv_url="https://arxiv.org/abs/2406.11430",
        training_regime="training_free",
        phase="decode",
        granularity="token",
        gqa_sharing="kv_grouped",
        aux_metadata_bytes_desc="0 B",
        notes="Canonical s_j = -||k_j||_2 on cached post-k_norm keys; exposes Gemma-4 QK-Norm flattening.",
    ),
    "knorm_pre_norm_decode": BaselineMetadata(
        name="knorm_pre_norm_decode",
        citation="Devoto et al., Knorm pre-k_norm via k_raw_log_norm (arXiv:2406.11430 / VestigeKV arXiv:2609.03949)",
        arxiv_url="https://arxiv.org/abs/2406.11430",
        training_regime="training_free",
        phase="decode",
        granularity="token",
        gqa_sharing="kv_grouped",
        aux_metadata_bytes_desc="L_kv * H_kv * 4 B (cached pre-RMSNorm key log-norm)",
        notes="Canonical s_j = -log(1+||k_raw,j||_2) before RMSNorm flattens key sphere.",
    ),
    "expected_attention_decode": BaselineMetadata(
        name="expected_attention_decode",
        citation="Devoto, Jeblick, Jegou / NVIDIA, ExpectedAttention (Oct 2025, arXiv:2510.00636)",
        arxiv_url="https://arxiv.org/abs/2510.00636",
        training_regime="training_free",
        phase="decode",
        granularity="token",
        gqa_sharing="both",
        aux_metadata_bytes_desc="H_eval * (D + D^2) * 4 B ephemeral query Gaussian (mu_q, Sigma_q)",
        notes="Closed-form Gaussian MGF with Gemma-4 sm_scale=1.0, 25% p-RoPE rotation only on 128 rotary dims, optional ||W_o v_j||_2.",
    ),
    "quest_decode_p128": BaselineMetadata(
        name="quest_decode_p128",
        citation="Tang et al., Quest Decode P=128 (ICML 2024, arXiv:2406.10774)",
        arxiv_url="https://arxiv.org/abs/2406.10774",
        training_regime="training_free",
        phase="decode",
        granularity="block_128",
        gqa_sharing="both",
        aux_metadata_bytes_desc="2 * NB * H_kv * D * dtype_bytes",
        notes="Query-aware Quest Algorithm 1 on R_B=128 pages; strictly <= K_active tokens.",
    ),
    "quest_decode_p16": BaselineMetadata(
        name="quest_decode_p16",
        citation="Tang et al., Quest Decode P=16 (ICML 2024, arXiv:2406.10774)",
        arxiv_url="https://arxiv.org/abs/2406.10774",
        training_regime="training_free",
        phase="decode",
        granularity="page_16",
        gqa_sharing="both",
        aux_metadata_bytes_desc="2 * (L_kv/16) * H_kv * D * dtype_bytes",
        notes="Canonical Quest Algorithm 1 on P=16 pages; strictly <= K_active tokens.",
    ),
    "exact_oracle_decode": BaselineMetadata(
        name="exact_oracle_decode",
        citation="Exact Decode Top-K Attention Oracle",
        arxiv_url="https://arxiv.org/abs/2611.21917",
        training_regime="oracle",
        phase="decode",
        granularity="token",
        gqa_sharing="both",
        aux_metadata_bytes_desc="N/A (oracle over full decode query logits)",
        notes="Upper bound retaining exact top-K_active keys for q_dec.",
    ),
}


def estimate_aux_metadata_bytes(
    name: str,
    *,
    seq_len: int,
    h_kv: int = 4,
    h_q: int = 32,
    head_dim: int = HEAD_DIM_GLOBAL,
    route_block: int = ROUTE_BLOCK,
    dtype_bytes: int = 4,
) -> int:
    """Computes concrete persistent per-layer auxiliary routing metadata size in bytes."""
    nb = (seq_len + route_block - 1) // route_block
    nb16 = (seq_len + 15) // 16
    if name in ("dense_sdpa", "window", "streaming_llm_block", "streaming_llm_decode", "tova_decode", "knorm_post_norm_decode"):
        return 0
    if name == "darksnail_v5":
        # 30,528,000 bytes across 10 global layers ~= 3,052,800 bytes/layer
        return 3_052_800
    if name in ("quest_block128", "quest_decode_p128"):
        return 2 * nb * h_kv * head_dim * dtype_bytes
    if name in ("quest_page16", "quest_decode_p16"):
        return 2 * nb16 * h_kv * head_dim * dtype_bytes
    if name == "moba":
        return nb * h_kv * head_dim * dtype_bytes
    if name == "minference_block":
        return nb * (h_q + h_kv) * head_dim * dtype_bytes
    if name == "xattention_topk":
        return 0
    if name == "h2o_decode":
        return seq_len * h_kv * 4
    if name in ("snapkv_maxpool_decode", "snapkv_avgpool_decode"):
        return 0
    if name == "knorm_pre_norm_decode":
        return seq_len * h_kv * 4
    if name == "expected_attention_decode":
        return h_kv * (head_dim + head_dim * head_dim) * 4
    return 0


# ============================================================================
# 2. Exact Oracles, Mask Utilities & Hard Budget-Parity Assertions
# ============================================================================


def dense_sdpa_oracle(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    *,
    sm_scale: float = 1.0,
    is_causal: bool = True,
    attn_mask: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Reference attention evaluated via PyTorch stock F.scaled_dot_product_attention."""
    q_f = q.float()
    k_f = k.float()
    v_f = v.float()
    use_gqa = q_f.shape[1] != k_f.shape[1]
    if attn_mask is not None:
        return F.scaled_dot_product_attention(
            q_f,
            k_f,
            v_f,
            attn_mask=attn_mask,
            is_causal=False,
            scale=float(sm_scale),
            enable_gqa=use_gqa,
        )
    return F.scaled_dot_product_attention(
        q_f,
        k_f,
        v_f,
        is_causal=bool(is_causal),
        scale=float(sm_scale),
        enable_gqa=use_gqa,
    )


def dense_attention_weights_and_lse(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    *,
    sm_scale: float = 1.0,
    is_causal: bool = True,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Computes exact FP32 dense attention output, weights (B,H,Q,S), and LSE (B,H,Q)."""
    B, H_q, Q, _ = q.shape
    H_kv = k.shape[1]
    S = k.shape[2]
    g = max(1, H_q // H_kv)
    k_exp = _repeat_kv(k.float(), g) if H_kv != H_q else k.float()
    v_exp = _repeat_kv(v.float(), g) if H_kv != H_q else v.float()
    logits = torch.matmul(q.float(), k_exp.transpose(-2, -1)) * float(sm_scale)
    if is_causal and Q > 1:
        idx_q = torch.arange(S - Q, S, device=q.device)
        idx_k = torch.arange(S, device=q.device)
        causal = (idx_k.unsqueeze(0) <= idx_q.unsqueeze(1)).unsqueeze(0).unsqueeze(0)
        logits = logits.masked_fill(~causal, float("-inf"))
    lse = torch.logsumexp(logits, dim=-1)
    weights = F.softmax(logits, dim=-1).nan_to_num(0.0)
    out = torch.matmul(weights, v_exp)
    return out, weights, lse


def block_mask_to_block_lists(block_mask: torch.Tensor) -> BlockLists:
    """Converts a boolean block mask (B, H, NB, NB) into BlockLists(lists, counts, max_count)."""
    if block_mask.dim() != 4:
        raise ValueError(f"Expected 4D block_mask (B, H, NB, NB), got {tuple(block_mask.shape)}")
    B, H, NB, _ = block_mask.shape
    mask_b = block_mask.bool()
    counts = mask_b.sum(dim=-1, dtype=torch.int32)
    max_count = max(1, int(counts.max().item()))
    idx = torch.arange(NB, device=block_mask.device, dtype=torch.int32).view(1, 1, 1, NB)
    # Sort active indices to front in ascending order
    sort_key = torch.where(mask_b, idx, torch.full_like(idx, NB + 1))
    sorted_idx, _ = torch.sort(sort_key, dim=-1)
    lists = sorted_idx[..., :max_count].contiguous()
    slot = torch.arange(max_count, device=block_mask.device, dtype=torch.int32).view(1, 1, 1, max_count)
    lists = torch.where(slot < counts.unsqueeze(-1), lists, torch.zeros_like(lists))
    return BlockLists(lists=lists, counts=counts.contiguous(), max_count=max_count)


def token_mask_from_block_lists(
    bl: BlockLists,
    seq_len: int,
    route_block: int = ROUTE_BLOCK,
    *,
    is_causal: bool = True,
) -> torch.Tensor:
    """Expands BlockLists (B, H, NB, max_count) into an exact token-level boolean mask (B, H, S, S)."""
    B, H, NB = bl.counts.shape
    dev = bl.lists.device
    blk_mask_pad = torch.zeros((B, H, NB, NB + 1), dtype=torch.bool, device=dev)
    slot = torch.arange(bl.max_count, device=dev, dtype=torch.int32).view(1, 1, 1, bl.max_count)
    valid = slot < bl.counts.unsqueeze(-1)
    safe_idx = torch.where(
        valid,
        bl.lists.clamp(0, NB - 1).to(torch.long),
        torch.full_like(bl.lists, NB, dtype=torch.long),
    )
    blk_mask_pad.scatter_(-1, safe_idx, valid)
    blk_mask = blk_mask_pad[..., :NB]
    tok_mask = blk_mask.repeat_interleave(route_block, dim=-2).repeat_interleave(route_block, dim=-1)
    tok_mask = tok_mask[:, :, :seq_len, :seq_len]
    if is_causal:
        i = torch.arange(seq_len, device=dev)
        tok_mask = tok_mask & (i.view(1, 1, seq_len, 1) >= i.view(1, 1, 1, seq_len))
    return tok_mask


def exact_causal_pairs_from_mask(mask: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """Computes exact active causal (q, k) pair count and dense fraction from (B, H, S, S) bool mask."""
    S = mask.shape[-1]
    dev = mask.device
    i = torch.arange(S, device=dev)
    causal = (i.view(1, 1, S, 1) >= i.view(1, 1, 1, S))
    active = (mask.bool() & causal).sum(dim=(-2, -1), dtype=torch.int64).to(torch.float64)
    dense_pairs = float(S * (S + 1) / 2.0)
    return active, active / max(dense_pairs, 1.0)


def verify_prefill_budget_parity(
    baseline_pairs: torch.Tensor,
    target_pairs: torch.Tensor,
    *,
    name: str,
    atol: float = 0.0,
) -> None:
    """Hard assertion that baseline active causal pairs <= target active causal pairs per head."""
    diff = (baseline_pairs.double() - target_pairs.double()).max().item()
    if diff > float(atol):
        raise AssertionError(
            f"Prefill budget parity violated for '{name}': max(baseline - target) = {diff:.3f} pairs > atol={atol}"
        )


def verify_decode_budget_parity(
    active_mask: torch.Tensor,
    target_budget: Union[int, torch.Tensor],
    *,
    name: str,
) -> None:
    """Hard assertion that EVERY head's total attended KV entries <= target_budget (no free sinks/windows)."""
    actual = active_mask.bool().sum(dim=-1)
    if isinstance(target_budget, int):
        max_over = int((actual - int(target_budget)).max().item())
    else:
        tb = target_budget.to(device=actual.device, dtype=actual.dtype)
        max_over = int((actual - tb).max().item())
    if max_over > 0:
        raise AssertionError(
            f"Decode KV budget parity violated for '{name}': max(actual - budget) = +{max_over} tokens"
        )


def _select_row_matched_causal_blocks(
    scores: torch.Tensor,
    target_counts: torch.Tensor,
    *,
    force_sink: bool = False,
) -> BlockLists:
    """
    Selects exactly `target_counts[b, h, qb]` causal key blocks per query block `qb`,
    always including the causal diagonal block `qb` (and block `0` if `force_sink=True`
    and `cnt >= 2`). Zero NaN rows, exact `counts == target_counts`.
    """
    B, H, NB, _ = scores.shape
    dev = scores.device
    qb_idx = torch.arange(NB, device=dev).view(1, 1, NB, 1)
    kb_idx = torch.arange(NB, device=dev).view(1, 1, 1, NB)
    causal = kb_idx <= qb_idx
    self_blk = kb_idx == qb_idx

    # Priority: self block (+inf), optional sink block (large finite +1e9), then score
    s_work = scores.float().masked_fill(~causal, float("-inf"))
    # Handle any -inf/NaN within causal region by mapping to very negative finite value
    s_work = torch.where(causal & ~torch.isfinite(s_work), torch.full_like(s_work, -1e8), s_work)
    if force_sink:
        sink_mask = (kb_idx == 0) & (~self_blk)
        s_work = torch.where(sink_mask, torch.full_like(s_work, 1e9), s_work)
    s_work = torch.where(self_blk, torch.full_like(s_work, 1e12), s_work)

    # Sort descending to pick exact top-cnt per row
    cnt = target_counts.to(device=dev, dtype=torch.int64).clamp(min=1)
    max_causal = (torch.arange(NB, device=dev) + 1).view(1, 1, NB)
    cnt = torch.minimum(cnt, max_causal)
    max_k = max(1, int(cnt.max().item()))

    _, top_idx = torch.topk(s_work, k=max_k, dim=-1, largest=True, sorted=True)
    rank = torch.arange(max_k, device=dev).view(1, 1, 1, max_k)
    valid = rank < cnt.unsqueeze(-1)
    block_mask = torch.zeros((B, H, NB, NB), dtype=torch.bool, device=dev)
    block_mask.scatter_(-1, top_idx, valid)
    return block_mask_to_block_lists(block_mask)


def _aggregate_gqa_scores(
    scores: torch.Tensor,
    h_kv: int,
    gqa_mode: Literal["kv_grouped", "per_q_head"],
    reduce: Literal["mean", "max"] = "mean",
) -> torch.Tensor:
    """Aggregates (B, H_q, ...) scores across each GQA query group when `gqa_mode == 'kv_grouped'`."""
    B, H_q = scores.shape[0], scores.shape[1]
    if gqa_mode == "per_q_head" or H_q == h_kv:
        return scores
    g = H_q // h_kv
    rest = scores.shape[2:]
    grouped = scores.view(B, h_kv, g, *rest)
    agg = grouped.max(dim=2).values if reduce == "max" else grouped.mean(dim=2)
    return agg.repeat_interleave(g, dim=1)


# ============================================================================
# 3. Prefill Block-Sparse External Baselines (Row-Matched & Iso-Budget)
# ============================================================================


def build_window_block_lists(
    target_counts: torch.Tensor,
) -> BlockLists:
    """Iso-budget causal sliding-window blocks: keeps `[qb - cnt + 1 .. qb]` per row."""
    B, H, NB = target_counts.shape
    dev = target_counts.device
    qb = torch.arange(NB, device=dev).view(1, 1, NB, 1)
    kb = torch.arange(NB, device=dev).view(1, 1, 1, NB)
    cnt = target_counts.to(torch.int64).unsqueeze(-1)
    mask = (kb <= qb) & (kb >= (qb - cnt + 1).clamp(min=0))
    return block_mask_to_block_lists(mask)


def build_streaming_llm_block_lists(
    target_counts: torch.Tensor,
) -> BlockLists:
    """StreamingLLM (arXiv:2309.17453) block-aligned: sink block 0 + `(cnt - 1)` recent causal blocks."""
    B, H, NB = target_counts.shape
    dev = target_counts.device
    qb = torch.arange(NB, device=dev).view(1, 1, NB, 1)
    kb = torch.arange(NB, device=dev).view(1, 1, 1, NB)
    cnt = target_counts.to(torch.int64).unsqueeze(-1)
    # If cnt == 1, just self-block qb; else block 0 + (cnt - 1) recent blocks ending at qb
    recent_needed = torch.where(cnt >= 2, cnt - 1, cnt)
    recent_start = (qb - recent_needed + 1).clamp(min=0)
    mask = ((kb <= qb) & (kb >= recent_start)) | ((kb == 0) & (cnt >= 2) & (qb >= 1))
    # Edge case: if recent_start == 0 and cnt >= 2, block 0 is already included; check count doesn't drop by 1
    # Whenever qb + 1 <= cnt, all causal blocks 0..qb are active.
    all_causal = (kb <= qb) & (cnt >= (qb + 1))
    mask = mask | all_causal
    return block_mask_to_block_lists(mask)


def build_quest_block_lists(
    q: torch.Tensor,
    k: torch.Tensor,
    target_counts: torch.Tensor,
    *,
    route_block: int = ROUTE_BLOCK,
    gqa_mode: Literal["kv_grouped", "per_q_head"] = "kv_grouped",
) -> BlockLists:
    """
    Quest (Tang et al., ICML 2024, arXiv:2406.10774) at block granularity `route_block`.
    Uses exact bounding-box upper bound on max_{i in Q_qb, j in P_kb} <q_i, k_j>:
      U(qb, kb) = sum_c max(q_min[qb,c]*k_min[kb,c], q_min*k_max, q_max*k_min, q_max*k_max).
    """
    B, H_q, S, D = q.shape
    H_kv = k.shape[1]
    RB = int(route_block)
    NB = (S + RB - 1) // RB
    pad = NB * RB - S

    q_f = q.float()
    k_f = k.float()
    if pad > 0:
        q_pad_max = F.pad(q_f, (0, 0, 0, pad), value=float("-inf")).view(B, H_q, NB, RB, D)
        q_pad_min = F.pad(q_f, (0, 0, 0, pad), value=float("inf")).view(B, H_q, NB, RB, D)
        k_pad_max = F.pad(k_f, (0, 0, 0, pad), value=float("-inf")).view(B, H_kv, NB, RB, D)
        k_pad_min = F.pad(k_f, (0, 0, 0, pad), value=float("inf")).view(B, H_kv, NB, RB, D)
    else:
        q_pad_max = q_pad_min = q_f.view(B, H_q, NB, RB, D)
        k_pad_max = k_pad_min = k_f.view(B, H_kv, NB, RB, D)

    q_max = q_pad_max.amax(dim=3)  # (B, H_q, NB, D)
    q_min = q_pad_min.amin(dim=3)
    k_max = k_pad_max.amax(dim=3)  # (B, H_kv, NB, D)
    k_min = k_pad_min.amin(dim=3)

    g = H_q // H_kv
    if gqa_mode == "kv_grouped" and H_q != H_kv:
        # Group-level query bounding box over G query heads in the KV group
        q_max_g = q_max.view(B, H_kv, g, NB, D).amax(dim=2)
        q_min_g = q_min.view(B, H_kv, g, NB, D).amin(dim=2)
        # (B, H_kv, NB, 1, D) vs (B, H_kv, 1, NB, D) -> compute per-chunk to keep memory tiny
        scores_kv = torch.empty((B, H_kv, NB, NB), dtype=torch.float32, device=q.device)
        for qb_i in range(NB):
            qm = q_min_g[:, :, qb_i : qb_i + 1, :]  # (B, H_kv, 1, D)
            qM = q_max_g[:, :, qb_i : qb_i + 1, :]
            p1 = qm * k_min
            p2 = qm * k_max
            p3 = qM * k_min
            p4 = qM * k_max
            scores_kv[:, :, qb_i, :] = torch.maximum(torch.maximum(p1, p2), torch.maximum(p3, p4)).sum(dim=-1)
        scores = scores_kv.repeat_interleave(g, dim=1)
    else:
        k_max_e = _repeat_kv(k_max, g) if H_kv != H_q else k_max
        k_min_e = _repeat_kv(k_min, g) if H_kv != H_q else k_min
        scores = torch.empty((B, H_q, NB, NB), dtype=torch.float32, device=q.device)
        for qb_i in range(NB):
            qm = q_min[:, :, qb_i : qb_i + 1, :]
            qM = q_max[:, :, qb_i : qb_i + 1, :]
            p1 = qm * k_min_e
            p2 = qm * k_max_e
            p3 = qM * k_min_e
            p4 = qM * k_max_e
            scores[:, :, qb_i, :] = torch.maximum(torch.maximum(p1, p2), torch.maximum(p3, p4)).sum(dim=-1)

    return _select_row_matched_causal_blocks(scores, target_counts, force_sink=False)


def build_quest_page16_prefill_mask(
    q: torch.Tensor,
    k: torch.Tensor,
    target_counts_128: torch.Tensor,
    *,
    route_block: int = ROUTE_BLOCK,
    page_size: int = 16,
    gqa_mode: Literal["kv_grouped", "per_q_head"] = "kv_grouped",
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Canonical Quest (arXiv:2406.10774) prefill at fine `page_size=16` granularity.
    For every query token `i` in macro-block `qb`, selects `k_pages` causal 16-token pages
    via exact Algorithm 1 score `sum_c max(q_c * m_{p,c}, q_c * M_{p,c})`, where `k_pages`
    is chosen so exact total causal pairs <= DarkSnail's exact causal pairs per head.
    Returns `(token_mask (B,H,S,S), causal_pairs (B,H))`.
    """
    B, H_q, S, D = q.shape
    H_kv = k.shape[1]
    P = int(page_size)
    RB = int(route_block)

    NP = (S + P - 1) // P
    pad = NP * P - S
    k_f = k.float()
    if pad > 0:
        k_pad_max = F.pad(k_f, (0, 0, 0, pad), value=float("-inf")).view(B, H_kv, NP, P, D)
        k_pad_min = F.pad(k_f, (0, 0, 0, pad), value=float("inf")).view(B, H_kv, NP, P, D)
    else:
        k_pad_max = k_pad_min = k_f.view(B, H_kv, NP, P, D)
    k_max = k_pad_max.amax(dim=3)  # (B, H_kv, NP, D)
    k_min = k_pad_min.amin(dim=3)

    # Compute exact per-token Quest score against all NP pages via chunked broadcast (CPU-friendly)
    q_f = q.float()
    g = H_q // H_kv
    q_pos = F.relu(q_f)
    q_neg = -F.relu(-q_f)  # <= 0
    # Exact identity: max(q*m, q*M) = q_pos * M + q_neg * m !!
    # Because if q >= 0, max(q*m, q*M) = q*M; if q < 0, max(q*m, q*M) = q*m!
    # That turns Quest Algorithm 1 into TWO BLAS GEMMs — exact to FP32 rounding and 100x faster!
    if gqa_mode == "kv_grouped" and H_q != H_kv:
        # Exact group-averaged Quest score across G query heads
        q_pos_g = q_pos.view(B, H_kv, g, S, D).reshape(B, H_kv, g * S, D)
        q_neg_g = q_neg.view(B, H_kv, g, S, D).reshape(B, H_kv, g * S, D)
        s_kv = (
            torch.matmul(q_pos_g, k_max.transpose(-2, -1))
            + torch.matmul(q_neg_g, k_min.transpose(-2, -1))
        ).view(B, H_kv, g, S, NP).mean(dim=2)  # (B, H_kv, S, NP)
        page_scores = s_kv.repeat_interleave(g, dim=1)  # (B, H_q, S, NP)
    else:
        k_max_e = _repeat_kv(k_max, g) if H_kv != H_q else k_max
        k_min_e = _repeat_kv(k_min, g) if H_kv != H_q else k_min
        page_scores = torch.matmul(q_pos, k_max_e.transpose(-2, -1)) + torch.matmul(
            q_neg, k_min_e.transpose(-2, -1)
        )

    dev = q.device
    tok_i = torch.arange(S, device=dev)
    q_page = (tok_i // P).view(1, 1, S, 1)
    p_idx = torch.arange(NP, device=dev).view(1, 1, 1, NP)
    causal_p = p_idx <= q_page
    self_p = p_idx == q_page

    # Per-token page budget derived strictly from DarkSnail's macro-block count:
    # For token i in macro-block qb = i // RB, DarkSnail grants (cnt_128[qb] - 1) full past
    # 128-token blocks + intra-block causal tokens (i % RB + 1).
    # In 16-token pages, token i's self-page has (i % P + 1) causal tokens, and each full past
    # 16-token page has P tokens; thus the maximum number of full past pages without exceeding
    # token i's exact DarkSnail causal key count is:
    #   avail_past_keys = (cnt_128[qb] - 1) * RB + (i % RB + 1) - (i % P + 1)
    #   k_past_pages = avail_past_keys // P  => total pages = 1 + k_past_pages <= (q_page + 1).
    qb_of_tok = (tok_i // RB).clamp(max=target_counts_128.shape[-1] - 1)
    cnt_tok = target_counts_128[:, :, qb_of_tok].to(torch.int64)  # (B, H_q, S)
    ds_keys_tok = (cnt_tok - 1) * RB + (tok_i % RB + 1).view(1, 1, S)
    self_keys_tok = (tok_i % P + 1).view(1, 1, S)
    k_pages_tok = 1 + ((ds_keys_tok - self_keys_tok).clamp(min=0) // P)
    k_pages_tok = torch.minimum(k_pages_tok, (tok_i // P + 1).view(1, 1, S))

    s_work = page_scores.masked_fill(~causal_p, float("-inf"))
    s_work = torch.where(self_p, torch.full_like(s_work, 1e12), s_work)
    max_kp = max(1, int(k_pages_tok.max().item()))
    _, top_p = torch.topk(s_work, k=max_kp, dim=-1, largest=True, sorted=True)
    rank = torch.arange(max_kp, device=dev).view(1, 1, 1, max_kp)
    valid = rank < k_pages_tok.unsqueeze(-1)
    page_mask = torch.zeros((B, H_q, S, NP), dtype=torch.bool, device=dev)
    page_mask.scatter_(-1, top_p, valid)

    tok_mask = page_mask.repeat_interleave(P, dim=-1)[..., :S]
    causal_tok = tok_i.view(1, 1, S, 1) >= tok_i.view(1, 1, 1, S)
    tok_mask = tok_mask & causal_tok
    pairs, _ = exact_causal_pairs_from_mask(tok_mask)
    return tok_mask, pairs


def build_moba_prefill_mask(
    q: torch.Tensor,
    k: torch.Tensor,
    target_counts: torch.Tensor,
    *,
    route_block: int = ROUTE_BLOCK,
    gqa_mode: Literal["kv_grouped", "per_q_head"] = "kv_grouped",
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    MoBA: Mixture of Block Attention (Lu et al., arXiv:2502.13189).
    Per-token query routes to key blocks via mean-key gate `score(q_i, b) = <q_i, mean(K_b)>`,
    with hard current-block constraint `g_self = 1` (causal inside self-block) and exact
    row-matched `(cnt[qb] - 1)` past blocks. Exact causal pair parity with DarkSnail!
    """
    B, H_q, S, D = q.shape
    H_kv = k.shape[1]
    RB = int(route_block)
    NB = (S + RB - 1) // RB
    dev = q.device

    # Exact valid-token mean key per block (no zero-pad dilution on tail block)
    pad = NB * RB - S
    k_f = k.float()
    k_pad = F.pad(k_f, (0, 0, 0, pad), value=0.0) if pad > 0 else k_f
    valid_len = torch.full((NB,), float(RB), device=dev, dtype=torch.float32)
    valid_len[-1] = float(S - (NB - 1) * RB)
    k_mean = k_pad.view(B, H_kv, NB, RB, D).sum(dim=3) / valid_len.view(1, 1, NB, 1)  # (B, H_kv, NB, D)

    q_f = q.float()
    g = H_q // H_kv
    if gqa_mode == "kv_grouped" and H_q != H_kv:
        q_g = q_f.view(B, H_kv, g, S, D).mean(dim=2)  # (B, H_kv, S, D)
        scores_kv = torch.matmul(q_g, k_mean.transpose(-2, -1))  # (B, H_kv, S, NB)
        tok_blk_scores = scores_kv.repeat_interleave(g, dim=1)
    else:
        k_mean_e = _repeat_kv(k_mean, g) if H_kv != H_q else k_mean
        tok_blk_scores = torch.matmul(q_f, k_mean_e.transpose(-2, -1))

    tok_i = torch.arange(S, device=dev)
    qb_of_tok = tok_i // RB
    kb_idx = torch.arange(NB, device=dev).view(1, 1, 1, NB)
    causal_b = kb_idx <= qb_of_tok.view(1, 1, S, 1)
    self_b = kb_idx == qb_of_tok.view(1, 1, S, 1)

    cnt_tok = target_counts[:, :, qb_of_tok].to(torch.int64).clamp(min=1)
    cnt_tok = torch.minimum(cnt_tok, (qb_of_tok + 1).view(1, 1, S))
    s_work = tok_blk_scores.masked_fill(~causal_b, float("-inf"))
    s_work = torch.where(self_b, torch.full_like(s_work, 1e12), s_work)

    max_k = max(1, int(cnt_tok.max().item()))
    _, top_b = torch.topk(s_work, k=max_k, dim=-1, largest=True, sorted=True)
    rank = torch.arange(max_k, device=dev).view(1, 1, 1, max_k)
    valid = rank < cnt_tok.unsqueeze(-1)
    blk_sel = torch.zeros((B, H_q, S, NB), dtype=torch.bool, device=dev)
    blk_sel.scatter_(-1, top_b, valid)

    tok_mask = blk_sel.repeat_interleave(RB, dim=-1)[..., :S]
    tok_mask = tok_mask & (tok_i.view(1, 1, S, 1) >= tok_i.view(1, 1, 1, S))
    pairs, _ = exact_causal_pairs_from_mask(tok_mask)
    return tok_mask, pairs


def build_minference_block_lists(
    q: torch.Tensor,
    k: torch.Tensor,
    target_counts: torch.Tensor,
    *,
    route_block: int = ROUTE_BLOCK,
    gqa_mode: Literal["kv_grouped", "per_q_head"] = "kv_grouped",
) -> BlockLists:
    """
    MInference 1.0 Block-Sparse (Jiang et al., NeurIPS 2024, arXiv:2407.02490):
    `MeanPool(Q) @ MeanPool(K)^T` causal block scoring with exact row-matched counts.
    """
    B, H_q, S, D = q.shape
    H_kv = k.shape[1]
    RB = int(route_block)
    NB = (S + RB - 1) // RB
    dev = q.device
    pad = NB * RB - S
    valid_len = torch.full((NB,), float(RB), device=dev, dtype=torch.float32)
    valid_len[-1] = float(S - (NB - 1) * RB)

    q_pad = F.pad(q.float(), (0, 0, 0, pad), value=0.0) if pad > 0 else q.float()
    k_pad = F.pad(k.float(), (0, 0, 0, pad), value=0.0) if pad > 0 else k.float()
    q_mean = q_pad.view(B, H_q, NB, RB, D).sum(dim=3) / valid_len.view(1, 1, NB, 1)
    k_mean = k_pad.view(B, H_kv, NB, RB, D).sum(dim=3) / valid_len.view(1, 1, NB, 1)

    g = H_q // H_kv
    k_mean_e = _repeat_kv(k_mean, g) if H_kv != H_q else k_mean
    scores = torch.matmul(q_mean, k_mean_e.transpose(-2, -1))
    scores = _aggregate_gqa_scores(scores, H_kv, gqa_mode, reduce="mean")
    return _select_row_matched_causal_blocks(scores, target_counts, force_sink=False)


def build_xattention_block_lists(
    q: torch.Tensor,
    k: torch.Tensor,
    target_counts: torch.Tensor,
    *,
    route_block: int = ROUTE_BLOCK,
    stride: int = 8,
    sm_scale: float = 1.0,
    gqa_mode: Literal["kv_grouped", "per_q_head"] = "kv_grouped",
) -> BlockLists:
    """
    XAttention (Xu et al. / MIT Han Lab, ICML 2025, arXiv:2503.16428):
    Strided antidiagonal block-importance scoring with exact stride-S reshaping:
      Q_anti[t] = concat_{i=S-1..0} Q[t*S + i],  K_anti[t] = concat_{i=0..S-1} K[t*S + i]
      A_approx = softmax((sm_scale / S) * Q_anti @ K_anti^T)  (causal)
      BlockScore[qb, kb] = sum_{(r,c) in block(qb,kb)} A_approx[r, c]
    Row-matched top-k selection guarantees exact causal pair parity with DarkSnail.
    """
    B, H_q, S, D = q.shape
    H_kv = k.shape[1]
    RB = int(route_block)
    St = max(1, min(int(stride), RB))
    NB = (S + RB - 1) // RB
    S_pad = NB * RB
    pad = S_pad - S
    dev = q.device

    q_pad = F.pad(q.float(), (0, 0, 0, pad), value=0.0) if pad > 0 else q.float()
    k_pad = F.pad(k.float(), (0, 0, 0, pad), value=0.0) if pad > 0 else k.float()
    g = H_q // H_kv
    k_exp = _repeat_kv(k_pad, g) if H_kv != H_q else k_pad

    if RB % St == 0:
        RB_eff = RB
        q_blk_flat = q_pad
        k_blk_flat = k_exp
    else:
        RB_eff = ((RB + St - 1) // St) * St
        pad_blk = RB_eff - RB
        q_blk_flat = F.pad(q_pad.view(B, H_q, NB, RB, D), (0, 0, 0, pad_blk), value=0.0).reshape(B, H_q, NB * RB_eff, D)
        k_blk_flat = F.pad(k_exp.view(B, H_q, NB, RB, D), (0, 0, 0, pad_blk), value=0.0).reshape(B, H_q, NB * RB_eff, D)

    sub = RB_eff // St
    T = NB * sub
    # Reshape into (B, H_q, T, St, D); reverse St axis on Q so dot product sums antidiagonals!
    q_anti = torch.flip(q_blk_flat.view(B, H_q, T, St, D), dims=[3]).reshape(B, H_q, T, St * D)
    k_anti = k_blk_flat.view(B, H_q, T, St, D).reshape(B, H_q, T, St * D)

    logits_approx = torch.matmul(q_anti, k_anti.transpose(-2, -1)) * (float(sm_scale) / float(St))
    t_idx = torch.arange(T, device=dev)
    causal_t = (t_idx.view(1, 1, T, 1) >= t_idx.view(1, 1, 1, T))
    # Mask out padded tail tiles past true sequence length (bit-identical to t_idx*St < S when RB % St == 0)
    tile_real_start = (t_idx // sub) * RB + (t_idx % sub) * St
    valid_k_tiles = (tile_real_start < S) & ((t_idx % sub) * St < RB)
    logits_approx = logits_approx.masked_fill(~(causal_t & valid_k_tiles.view(1, 1, 1, T)), float("-inf"))
    a_approx = F.softmax(logits_approx, dim=-1).nan_to_num(0.0)

    blk_scores = a_approx.view(B, H_q, NB, sub, NB, sub).sum(dim=(3, 5))  # (B, H_q, NB, NB)
    blk_scores = _aggregate_gqa_scores(blk_scores, H_kv, gqa_mode, reduce="mean")
    return _select_row_matched_causal_blocks(blk_scores, target_counts, force_sink=False)


def build_exact_mass_oracle_block_lists(
    dense_weights: torch.Tensor,
    target_counts: torch.Tensor,
    *,
    h_kv: int = 4,
    route_block: int = ROUTE_BLOCK,
    gqa_mode: Literal["kv_grouped", "per_q_head"] = "kv_grouped",
) -> BlockLists:
    """
    Exact-Mass Block Oracle (matches darksnail/gemma4.py L1521):
    Sums exact dense causal attention weights inside each (qb, kb) block and picks
    exact `target_counts[b, h, qb]` blocks (always including causal self-block `qb`).
    """
    B, H_q, S, _ = dense_weights.shape
    RB = int(route_block)
    NB = (S + RB - 1) // RB
    pad = NB * RB - S
    w_pad = F.pad(dense_weights.float(), (0, pad, 0, pad), value=0.0) if pad > 0 else dense_weights.float()
    blk_mass = w_pad.view(B, H_q, NB, RB, NB, RB).sum(dim=(3, 5))  # (B, H_q, NB, NB)
    blk_mass = _aggregate_gqa_scores(blk_mass, h_kv, gqa_mode, reduce="mean")
    return _select_row_matched_causal_blocks(blk_mass, target_counts, force_sink=False)


# ============================================================================
# 4. Decode KV-Compression External Baselines (Strict Total Active KV Parity)
# ============================================================================


def _eval_masked_decode_sdpa(
    q_dec: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    active_mask: torch.Tensor,
    *,
    sm_scale: float = 1.0,
) -> torch.Tensor:
    """Evaluates single-token decode `(B,H_q,1,D)` under boolean `active_mask: (B,H_q,L_kv)` via stock SDPA."""
    mask_4d = active_mask.bool().unsqueeze(2)  # (B, H_q, 1, L_kv)
    return dense_sdpa_oracle(q_dec, k_cache, v_cache, sm_scale=sm_scale, is_causal=False, attn_mask=mask_4d)


def _normalize_budget_tensor(
    budget: Union[int, torch.Tensor],
    batch_size: int,
    num_heads: int,
    max_len: int,
    device: torch.device,
) -> torch.Tensor:
    """Normalizes scalar or per-head decode budget into `(B, H)` int64 clamped to `[1, L]`."""
    if isinstance(budget, int):
        return torch.full((batch_size, num_heads), max(1, min(int(budget), max_len)), dtype=torch.int64, device=device)
    t = budget.to(device=device, dtype=torch.int64)
    if t.dim() == 0:
        t = t.view(1, 1).expand(batch_size, num_heads)
    elif t.dim() == 1:
        t = t.view(1, -1).expand(batch_size, num_heads)
    return t.clamp(min=1, max=max_len)


def _topk_mask_from_scores(
    scores: torch.Tensor,
    budget: Union[int, torch.Tensor],
    *,
    mandatory_mask: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Selects exact `min(budget[b, h], L)` tokens per `(b, h)` including all `mandatory_mask` tokens."""
    B, H, L = scores.shape
    dev = scores.device
    k_vec = _normalize_budget_tensor(budget, B, H, L, dev)
    s_work = scores.float().clone()
    s_work = torch.where(torch.isfinite(s_work), s_work, torch.full_like(s_work, -1e9))
    if mandatory_mask is not None:
        m = mandatory_mask.bool()
        if bool((m.sum(dim=-1) > k_vec).any().item()):
            raise ValueError(
                f"mandatory_mask count ({int(m.sum(dim=-1).max().item())}) exceeds decode budget"
            )
        s_work = torch.where(m, torch.full_like(s_work, 1e12), s_work)
    max_k = int(k_vec.max().item())
    _, top_idx = torch.topk(s_work, k=max_k, dim=-1, largest=True, sorted=True)
    rank = torch.arange(max_k, device=dev).view(1, 1, max_k)
    valid = rank < k_vec.unsqueeze(-1)
    out_mask = torch.zeros((B, H, L), dtype=torch.bool, device=dev)
    out_mask.scatter_(-1, top_idx, valid)
    return out_mask


def decode_streaming_llm(
    q_dec: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    *,
    budget: Union[int, torch.Tensor],
    n_sink: int = 4,
    sm_scale: float = 1.0,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """StreamingLLM decode (arXiv:2309.17453): `s` sink tokens + `budget - s` recent tokens."""
    B, H_q, _, _ = q_dec.shape
    L = k_cache.shape[2]
    dev = q_dec.device
    k_vec = _normalize_budget_tensor(budget, B, H_q, L, dev)
    s_vec = k_vec.clamp(max=int(n_sink))
    w_vec = k_vec - s_vec
    pos = torch.arange(L, device=dev).view(1, 1, L)
    mask = (pos < s_vec.unsqueeze(-1)) | (pos >= (L - w_vec).unsqueeze(-1))
    verify_decode_budget_parity(mask, k_vec, name="streaming_llm_decode")
    out = _eval_masked_decode_sdpa(q_dec, k_cache, v_cache, mask, sm_scale=sm_scale)
    return out, mask


def decode_h2o(
    q_dec: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    prefill_weights: torch.Tensor,
    *,
    budget: Union[int, torch.Tensor],
    recent_ratio: float = 0.5,
    sm_scale: float = 1.0,
    gqa_mode: Literal["kv_grouped", "per_q_head"] = "kv_grouped",
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    H2O: Heavy-Hitter Oracle (Zhang et al., NeurIPS 2023, arXiv:2306.14048).
    Cumulative causal attention `C_j = sum_{tau >= j} alpha_{tau, j}`.
    Splits exact `budget` into `w_rec = round(recent_ratio * budget)` recent tokens +
    `budget - w_rec` heavy hitters from prefix `[0, L - w_rec)`.
    """
    B, H_q, _, _ = q_dec.shape
    H_kv = k_cache.shape[1]
    L = k_cache.shape[2]
    dev = q_dec.device
    k_vec = _normalize_budget_tensor(budget, B, H_q, L, dev)
    cum_scores = prefill_weights.float().sum(dim=-2)  # (B, H_q, L)
    cum_scores = _aggregate_gqa_scores(cum_scores, H_kv, gqa_mode, reduce="mean")

    w_rec = torch.clamp((k_vec.float() * float(recent_ratio)).round().to(torch.int64), min=1)
    w_rec = torch.minimum(w_rec, k_vec)
    pos = torch.arange(L, device=dev).view(1, 1, L)
    mandatory = pos >= (L - w_rec).unsqueeze(-1)
    mask = _topk_mask_from_scores(cum_scores, k_vec, mandatory_mask=mandatory)
    verify_decode_budget_parity(mask, k_vec, name="h2o_decode")
    out = _eval_masked_decode_sdpa(q_dec, k_cache, v_cache, mask, sm_scale=sm_scale)
    return out, mask


def decode_tova(
    q_dec: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    prefill_weights: torch.Tensor,
    *,
    budget: Union[int, torch.Tensor],
    sm_scale: float = 1.0,
    gqa_mode: Literal["kv_grouped", "per_q_head"] = "kv_grouped",
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    TOVA: Token Omission Via Attention (Oren et al., EMNLP 2024, arXiv:2401.06104).
    Strictly memoryless: uses ONLY the last prompt query's attention vector `alpha_{L-1, j}`
    (ZERO historical accumulation!), retaining token `L-1` + top `(budget - 1)` tokens.
    """
    B, H_q, _, _ = q_dec.shape
    H_kv = k_cache.shape[1]
    L = k_cache.shape[2]
    dev = q_dec.device
    k_vec = _normalize_budget_tensor(budget, B, H_q, L, dev)

    last_q_scores = prefill_weights[:, :, -1, :].float()  # (B, H_q, L)
    last_q_scores = _aggregate_gqa_scores(last_q_scores, H_kv, gqa_mode, reduce="mean")
    mandatory = torch.zeros((B, H_q, L), dtype=torch.bool, device=dev)
    mandatory[:, :, L - 1] = True
    mask = _topk_mask_from_scores(last_q_scores, k_vec, mandatory_mask=mandatory)
    verify_decode_budget_parity(mask, k_vec, name="tova_decode")
    out = _eval_masked_decode_sdpa(q_dec, k_cache, v_cache, mask, sm_scale=sm_scale)
    return out, mask


def decode_snapkv(
    q_dec: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    q_prefill: torch.Tensor,
    *,
    budget: Union[int, torch.Tensor],
    window_size: int = 32,
    kernel_size: int = 7,
    pooling: Literal["max", "avg"] = "max",
    sm_scale: float = 1.0,
    gqa_mode: Literal["kv_grouped", "per_q_head"] = "kv_grouped",
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    SnapKV (Li et al., NeurIPS 2024, arXiv:2404.14469).
    Uses the last `w_obs` prompt tokens as an observation window (strictly COUNTED inside `budget`!),
    computes causal softmax attention from `Q[-w_obs:]` to `K[:-w_obs]`, sums over observation
    queries, applies 1D pooling (`max_pool1d` or `avg_pool1d`, `kernel_size=7`), and keeps
    top `(budget - w_obs)` prefix keys + all `w_obs` observation tokens.
    """
    B, H_q, _, _ = q_dec.shape
    H_kv = k_cache.shape[1]
    L = k_cache.shape[2]
    dev = q_dec.device
    k_vec = _normalize_budget_tensor(budget, B, H_q, L, dev)
    k_min_val = int(k_vec.min().item())
    w_obs = min(int(window_size), max(1, k_min_val // 2), L)

    if L <= k_min_val:
        mask = torch.ones((B, H_q, L), dtype=torch.bool, device=dev)
        out = _eval_masked_decode_sdpa(q_dec, k_cache, v_cache, mask, sm_scale=sm_scale)
        return out, mask

    prefix_len = L - w_obs
    g = H_q // H_kv
    k_exp = _repeat_kv(k_cache.float(), g) if H_kv != H_q else k_cache.float()
    q_obs = q_prefill[:, :, -w_obs:, :].float()
    logits_obs = torch.matmul(q_obs, k_exp.transpose(-2, -1)) * float(sm_scale)  # (B, H_q, w_obs, L)
    idx_q = torch.arange(prefix_len, L, device=dev)
    idx_k = torch.arange(L, device=dev)
    causal_obs = (idx_k.unsqueeze(0) <= idx_q.unsqueeze(1)).unsqueeze(0).unsqueeze(0)
    w_obs_attn = F.softmax(logits_obs.masked_fill(~causal_obs, float("-inf")), dim=-1).nan_to_num(0.0)
    vote = w_obs_attn[:, :, :, :prefix_len].sum(dim=-2)  # (B, H_q, prefix_len)

    ks = min(int(kernel_size), prefix_len if prefix_len % 2 == 1 else max(1, prefix_len - 1))
    if ks > 1:
        v_in = vote.reshape(B * H_q, 1, prefix_len)
        if pooling == "max":
            pooled = F.max_pool1d(v_in, kernel_size=ks, stride=1, padding=ks // 2)
        elif pooling == "avg":
            pooled = F.avg_pool1d(v_in, kernel_size=ks, stride=1, padding=ks // 2)
        else:
            raise ValueError(f"Unsupported SnapKV pooling: {pooling}")
        pooled = pooled.reshape(B, H_q, prefix_len)
    else:
        pooled = vote

    pooled = _aggregate_gqa_scores(pooled, H_kv, gqa_mode, reduce="mean")
    full_scores = torch.full((B, H_q, L), float("-inf"), dtype=torch.float32, device=dev)
    full_scores[:, :, :prefix_len] = pooled
    mandatory = torch.zeros((B, H_q, L), dtype=torch.bool, device=dev)
    mandatory[:, :, prefix_len:] = True

    mask = _topk_mask_from_scores(full_scores, k_vec, mandatory_mask=mandatory)
    verify_decode_budget_parity(mask, k_vec, name=f"snapkv_{pooling}pool_decode")
    out = _eval_masked_decode_sdpa(q_dec, k_cache, v_cache, mask, sm_scale=sm_scale)
    return out, mask


def decode_knorm(
    q_dec: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    *,
    budget: Union[int, torch.Tensor],
    k_raw_log_norm: Optional[torch.Tensor] = None,
    use_pre_norm: bool = False,
    sm_scale: float = 1.0,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Knorm (Devoto et al., EMNLP 2024, arXiv:2406.11430).
    Query-free retention of keys with LOWEST L2 norm: `s_j = -||k_j||_2`.
    - `use_pre_norm=False`: operates on cached post-`k_norm` keys (exposes Gemma-4 QK-Norm flattening).
    - `use_pre_norm=True`: operates on pre-RMSNorm `k_raw_log_norm` (captured before `k_norm`).
    """
    B, H_q, _, _ = q_dec.shape
    H_kv = k_cache.shape[1]
    L = k_cache.shape[2]
    dev = q_dec.device
    k_vec = _normalize_budget_tensor(budget, B, H_q, L, dev)
    g = H_q // H_kv

    if use_pre_norm:
        if k_raw_log_norm is None:
            raise ValueError("k_raw_log_norm is required when use_pre_norm=True")
        scores_kv = -k_raw_log_norm.to(device=dev, dtype=torch.float32)  # (B, H_kv, L)
    else:
        scores_kv = -torch.linalg.vector_norm(k_cache.float(), ord=2, dim=-1)  # (B, H_kv, L)

    scores = scores_kv.repeat_interleave(g, dim=1) if scores_kv.shape[1] != H_q else scores_kv
    mask = _topk_mask_from_scores(scores, k_vec)
    verify_decode_budget_parity(mask, k_vec, name="knorm_pre_norm_decode" if use_pre_norm else "knorm_post_norm_decode")
    out = _eval_masked_decode_sdpa(q_dec, k_cache, v_cache, mask, sm_scale=sm_scale)
    return out, mask


def decode_expected_attention(
    q_dec: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    q_prefill: torch.Tensor,
    *,
    budget: Union[int, torch.Tensor],
    n_sink: int = 4,
    future_horizon: int = 512,
    sm_scale: float = 1.0,
    partial_rotary_factor: float = 0.25,
    rope_theta: float = 1_000_000.0,
    prope_layout: Literal["hf_split_half", "contiguous_prefix"] = "hf_split_half",
    w_o_value_norms: Optional[torch.Tensor] = None,
    eps: float = 1e-6,
    gqa_mode: Literal["kv_grouped", "per_q_head"] = "kv_grouped",
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    ExpectedAttention (Devoto, Jeblick, Jegou / NVIDIA, Oct 2025, arXiv:2510.00636).

    Fits Gaussian `(mu_q, Sigma_q)` from unrotated prompt queries (skipping `n_sink` sink
    tokens), rotates into the expected future window `[L, L + future_horizon)` using exact
    `p-RoPE` mean rotation (acting ONLY on rotary channels; identity on `k_nope` channels),
    and evaluates the closed-form Gaussian MGF score in log-space (zero overflow at `sm_scale=1.0`):
      log_z_j = beta * (mu_fut^T k_j) + 0.5 * beta^2 * (k_j^T Sigma_fut k_j)
      a_hat_j = softmax(log_z)_j
      score_j = (a_hat_j + eps) * v_weight_j
    where `v_weight_j = ||W_o v_j||_2` if `w_o_value_norms` is provided, else `1.0`
    (since Gemma 4 scale-free `v_norm` makes raw `||v_j||_2 == sqrt(D)` constant).
    """
    B, H_q, _, D = q_dec.shape
    H_kv = k_cache.shape[1]
    L = k_cache.shape[2]
    dev = q_dec.device
    k_vec = _normalize_budget_tensor(budget, B, H_q, L, dev)
    beta = float(sm_scale)

    cos_all, sin_all = build_gemma4_prope_cache(
        L + int(future_horizon),
        head_dim=D,
        theta=float(rope_theta),
        partial_rotary_factor=float(partial_rotary_factor),
        device=dev,
        layout=prope_layout,
    )
    cos_p = cos_all[:L]
    sin_p = sin_all[:L]
    q_pre = apply_gemma4_prope(q_prefill.float(), cos_p, -sin_p, layout=prope_layout)

    cos_fut = cos_all[L : L + int(future_horizon)].mean(dim=0)  # (D,)
    sin_fut = sin_all[L : L + int(future_horizon)].mean(dim=0)  # (D,)
    q_fut_samples = apply_gemma4_prope(
        q_pre,
        cos_fut.view(1, 1, 1, D),
        sin_fut.view(1, 1, 1, D),
        layout=prope_layout,
    )

    s_skip = min(int(n_sink), max(0, L - 2))
    q_stat = q_fut_samples[:, :, s_skip:, :]  # (B, H_q, N_s, D)
    n_stat = max(1, q_stat.shape[2])

    g = H_q // H_kv
    k_f = k_cache.float()

    if gqa_mode == "kv_grouped" and H_q != H_kv:
        q_grp = q_stat.reshape(B, H_kv, g * n_stat, D)
        mu = q_grp.mean(dim=2)  # (B, H_kv, D)
        centered = q_grp - mu.unsqueeze(2)
        if g * n_stat > D:
            sigma = torch.matmul(centered.transpose(-2, -1), centered) / float(max(1, g * n_stat - 1))
            quad = (torch.matmul(k_f, sigma) * k_f).sum(dim=-1)
        else:
            proj = torch.matmul(centered, k_f.transpose(-2, -1))
            quad = (proj * proj).sum(dim=-2) / float(max(1, g * n_stat - 1))
        lin = torch.einsum("bhd,bhld->bhl", mu, k_f)
        log_z = beta * lin + 0.5 * (beta ** 2) * quad
        a_hat = F.softmax(log_z - log_z.amax(dim=-1, keepdim=True), dim=-1)
        scores_kv = a_hat + float(eps)
        if w_o_value_norms is not None:
            vn = w_o_value_norms.to(device=dev, dtype=torch.float32)
            if vn.shape[1] == H_q:
                vn = vn.view(B, H_kv, g, L).mean(dim=2)
            scores_kv = scores_kv * vn
        scores = scores_kv.repeat_interleave(g, dim=1)
    else:
        k_exp = _repeat_kv(k_f, g) if H_kv != H_q else k_f
        mu = q_stat.mean(dim=2)
        centered = q_stat - mu.unsqueeze(2)
        if n_stat > D:
            sigma = torch.matmul(centered.transpose(-2, -1), centered) / float(max(1, n_stat - 1))
            quad = (torch.matmul(k_exp, sigma) * k_exp).sum(dim=-1)
        else:
            proj = torch.matmul(centered, k_exp.transpose(-2, -1))
            quad = (proj * proj).sum(dim=-2) / float(max(1, n_stat - 1))
        lin = torch.einsum("bhd,bhld->bhl", mu, k_exp)
        log_z = beta * lin + 0.5 * (beta ** 2) * quad
        a_hat = F.softmax(log_z - log_z.amax(dim=-1, keepdim=True), dim=-1)
        scores = a_hat + float(eps)
        if w_o_value_norms is not None:
            vn = w_o_value_norms.to(device=dev, dtype=torch.float32)
            if vn.shape[1] == H_kv and H_kv != H_q:
                vn = vn.repeat_interleave(g, dim=1)
            scores = scores * vn

    s_keep = k_vec.clamp(max=int(n_sink))
    pos = torch.arange(L, device=dev).view(1, 1, L)
    mandatory = pos < s_keep.unsqueeze(-1)
    mask = _topk_mask_from_scores(scores, k_vec, mandatory_mask=mandatory)
    verify_decode_budget_parity(mask, k_vec, name="expected_attention_decode")
    out = _eval_masked_decode_sdpa(q_dec, k_cache, v_cache, mask, sm_scale=sm_scale)
    return out, mask


def decode_quest(
    q_dec: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    *,
    budget: Union[int, torch.Tensor],
    page_size: int = 16,
    sm_scale: float = 1.0,
    gqa_mode: Literal["kv_grouped", "per_q_head"] = "kv_grouped",
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Quest Decode Algorithm 1 (Tang et al., ICML 2024, arXiv:2406.10774).
    Scores each page `b` via exact channel-wise upper bound:
      Score(q, b) = sum_c max(q_c * m_{b,c}, q_c * M_{b,c})
    Retains tail page + top pages strictly capped at total tokens <= `budget`.
    """
    B, H_q, _, D = q_dec.shape
    H_kv = k_cache.shape[1]
    L = k_cache.shape[2]
    P = int(page_size)
    dev = q_dec.device
    k_vec = _normalize_budget_tensor(budget, B, H_q, L, dev)
    NP = (L + P - 1) // P
    pad = NP * P - L

    k_f = k_cache.float()
    if pad > 0:
        k_pad_max = F.pad(k_f, (0, 0, 0, pad), value=float("-inf")).view(B, H_kv, NP, P, D)
        k_pad_min = F.pad(k_f, (0, 0, 0, pad), value=float("inf")).view(B, H_kv, NP, P, D)
    else:
        k_pad_max = k_pad_min = k_f.view(B, H_kv, NP, P, D)
    k_max = k_pad_max.amax(dim=3)
    k_min = k_pad_min.amin(dim=3)

    q_vec = q_dec.float().squeeze(2)
    g = H_q // H_kv
    k_max_e = _repeat_kv(k_max, g) if H_kv != H_q else k_max
    k_min_e = _repeat_kv(k_min, g) if H_kv != H_q else k_min
    page_scores = torch.maximum(
        q_vec.unsqueeze(2) * k_min_e,
        q_vec.unsqueeze(2) * k_max_e,
    ).sum(dim=-1)
    page_scores = _aggregate_gqa_scores(page_scores, H_kv, gqa_mode, reduce="mean")

    tail_len = L - (NP - 1) * P
    n_pages_vec = (1 + ((k_vec - tail_len).clamp(min=0) // P)).clamp(max=NP)
    mandatory_p = torch.zeros((B, H_q, NP), dtype=torch.bool, device=dev)
    mandatory_p[:, :, NP - 1] = True
    p_mask = _topk_mask_from_scores(page_scores, n_pages_vec, mandatory_mask=mandatory_p)
    mask = p_mask.repeat_interleave(P, dim=-1)[..., :L]

    # For any head whose budget < tail_len, keep most recent k_vec tokens
    tiny = k_vec < tail_len
    if bool(tiny.any().item()):
        pos = torch.arange(L, device=dev).view(1, 1, L)
        rec_mask = pos >= (L - k_vec).unsqueeze(-1)
        mask = torch.where(tiny.unsqueeze(-1), rec_mask, mask)

    verify_decode_budget_parity(mask, k_vec, name=f"quest_decode_p{P}")
    out = _eval_masked_decode_sdpa(q_dec, k_cache, v_cache, mask, sm_scale=sm_scale)
    return out, mask


def decode_exact_oracle(
    q_dec: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    *,
    budget: Union[int, torch.Tensor],
    sm_scale: float = 1.0,
    gqa_mode: Literal["kv_grouped", "per_q_head"] = "kv_grouped",
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Exact Decode Oracle: selects top-`budget` keys by actual decode attention mass."""
    B, H_q, _, _ = q_dec.shape
    H_kv = k_cache.shape[1]
    L = k_cache.shape[2]
    dev = q_dec.device
    k_vec = _normalize_budget_tensor(budget, B, H_q, L, dev)
    _, w_dec, _ = dense_attention_weights_and_lse(q_dec, k_cache, v_cache, sm_scale=sm_scale, is_causal=False)
    scores = w_dec.squeeze(2)  # (B, H_q, L)
    scores = _aggregate_gqa_scores(scores, H_kv, gqa_mode, reduce="mean")
    mask = _topk_mask_from_scores(scores, k_vec)
    verify_decode_budget_parity(mask, k_vec, name="exact_oracle_decode")
    out = _eval_masked_decode_sdpa(q_dec, k_cache, v_cache, mask, sm_scale=sm_scale)
    return out, mask


# ============================================================================
# 5. Optional NVIDIA `kvpress==0.5.5` Cross-Check Adapter
# ============================================================================


def check_kvpress_available() -> Dict[str, Any]:
    """Reports local availability and pinned version compatibility of NVIDIA `kvpress`."""
    info: Dict[str, Any] = {
        "installed": False,
        "installed_version": None,
        "pinned_target": f"kvpress=={KVPRESS_PINNED_VERSION}",
        "transformers_installed": False,
        "transformers_version": None,
        "transformers_min_gemma4": TRANSFORMERS_MIN_GEMMA4_VERSION,
        "gemma4_k_eq_v_caveat": (
            "Verify kvpress forward hooks against Gemma 4 attention_k_eq_v=True and "
            "HybridCache/shared_layers before trusting unmodified kvpress on google/gemma-4-31B-it."
        ),
    }
    try:
        info["installed_version"] = importlib.metadata.version("kvpress")
        info["installed"] = True
    except importlib.metadata.PackageNotFoundError:
        pass
    try:
        info["transformers_version"] = importlib.metadata.version("transformers")
        info["transformers_installed"] = True
    except importlib.metadata.PackageNotFoundError:
        pass
    return info


def build_kvpress_instance(
    press_name: str,
    *,
    compression_ratio: float,
    **kwargs: Any,
) -> Any:
    """
    Constructs a pinned NVIDIA `kvpress` press instance when `kvpress` is installed.
    Raises `ImportError` with clear pinning instructions if `kvpress` is absent.
    """
    status = check_kvpress_available()
    if not status["installed"]:
        raise ImportError(
            f"Optional package `kvpress` is not installed (pinned target: {status['pinned_target']}). "
            f"Install on GPU/Colab via: pip install {status['pinned_target']} "
            f"'transformers>={TRANSFORMERS_MIN_GEMMA4_VERSION}'"
        )
    import kvpress  # type: ignore[import-not-found]

    mapping = {
        "expected_attention": "ExpectedAttentionPress",
        "snapkv": "SnapKVPress",
        "tova": "TOVAPress",
        "knorm": "KnormPress",
        "streaming_llm": "StreamingLLMPress",
        "observed_attention": "ObservedAttentionPress",
        "critical_kv": "CriticalKVPress",
    }
    key = press_name.lower().strip()
    if key not in mapping:
        raise ValueError(f"Unsupported kvpress alias '{press_name}'. Choose from: {sorted(mapping)}")
    cls = getattr(kvpress, mapping[key])
    return cls(compression_ratio=float(compression_ratio), **kwargs)


# ============================================================================
# 6. Versioned Frozen-KV-Trace `.safetensors` + JSON Manifest Schema
# ============================================================================


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def save_frozen_kv_trace(
    trace_dir: Union[str, Path],
    tensors: Dict[str, torch.Tensor],
    metadata: Dict[str, Any],
) -> Dict[str, Any]:
    """
    Saves a versioned Frozen-KV-Trace bundle (`tensors.safetensors` + `manifest.json`)
    with cryptographic SHA-256 verification and ZERO absolute filesystem paths in JSON.
    """
    from safetensors.torch import save_file

    out_dir = Path(trace_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    tensors_basename = "tensors.safetensors"
    tensors_path = out_dir / tensors_basename
    cpu_tensors = {str(k): v.detach().cpu().contiguous() for k, v in tensors.items()}
    save_file(cpu_tensors, str(tensors_path))
    digest = _sha256_file(tensors_path)

    tensor_specs = {
        k: {"shape": list(v.shape), "dtype": str(v.dtype).replace("torch.", "")}
        for k, v in cpu_tensors.items()
    }
    manifest: Dict[str, Any] = {
        "schema_version": FROZEN_KV_TRACE_SCHEMA_VERSION,
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "tensors_file": tensors_basename,
        "tensors_sha256": digest,
        "tensor_specs": tensor_specs,
        "metadata": dict(metadata),
    }
    manifest_path = out_dir / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return manifest


def load_frozen_kv_trace(
    trace_dir: Union[str, Path],
    *,
    verify_sha256: bool = True,
    device: Union[str, torch.device] = "cpu",
) -> Tuple[Dict[str, torch.Tensor], Dict[str, Any]]:
    """
    Loads a versioned Frozen-KV-Trace bundle, verifying schema version and SHA-256
    digest before returning `(tensors_dict, manifest)`.
    """
    from safetensors.torch import load_file

    base = Path(trace_dir)
    manifest_path = base / "manifest.json"
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Frozen-KV-Trace manifest not found: {manifest_path}")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest.get("schema_version") != FROZEN_KV_TRACE_SCHEMA_VERSION:
        raise ValueError(
            f"Unsupported Frozen-KV-Trace schema_version: {manifest.get('schema_version')!r} "
            f"(expected {FROZEN_KV_TRACE_SCHEMA_VERSION!r})"
        )
    tensors_basename = Path(str(manifest["tensors_file"])).name
    tensors_path = base / tensors_basename
    if not tensors_path.is_file():
        raise FileNotFoundError(f"Frozen-KV-Trace tensors file not found: {tensors_path}")
    if verify_sha256:
        actual = _sha256_file(tensors_path)
        expected = str(manifest.get("tensors_sha256", ""))
        if actual != expected:
            raise ValueError(
                f"Frozen-KV-Trace SHA-256 mismatch for {tensors_basename}: "
                f"expected {expected}, got {actual}"
            )
    tensors = load_file(str(tensors_path), device=str(device))
    return tensors, manifest


# ============================================================================
# 7. Deterministic Gemma-4-Geometry Synthetic Trace Generator (Isolated RNG)
# ============================================================================


def generate_synthetic_gemma4_trace(
    *,
    seq_len: int = 1024,
    layer_idx: int = 29,
    seed: int = 20261209,
    num_needles: int = 1,
    needle_len: int = 4,
    needle_positions_frac: Optional[Sequence[float]] = None,
    num_heads: int = GEMMA4_31B_SPEC.num_attention_heads,
    num_kv_heads: int = GEMMA4_31B_SPEC.num_key_value_heads_global,
    head_dim: int = GEMMA4_31B_SPEC.head_dim_global,
    partial_rotary_factor: float = GEMMA4_31B_SPEC.partial_rotary_factor,
    rope_theta: float = GEMMA4_31B_SPEC.rope_theta_global,
    prope_layout: Literal["hf_split_half", "contiguous_prefix"] = "hf_split_half",
    route_block: int = ROUTE_BLOCK,
    sm_scale: float = GEMMA4_31B_SPEC.attention_scale,
    compute_dense_reference: bool = True,
) -> Tuple[Dict[str, torch.Tensor], Dict[str, Any]]:
    """
    Generates an objective, deterministic Gemma-4-31B global-layer geometry trace
    (`H_q=32, H_kv=4, D=512, 25% p-RoPE, k_eq_v=True, k_norm, scale-free v_norm, sm_scale=1.0`)
    using a strictly local `torch.Generator` (zero global RNG mutation).

    Structure (designed to be realistic and non-rigged across all baselines):
    - Smoothly drifting topical background keys + attention sinks in positions `[0..3]`.
    - Heavy-tailed pre-RMSNorm key scale (`k_raw_log_norm`), flattened by learned `Gemma4RMSNorm`
      (`k_norm`) while `v = v_norm(k_raw)` enforces `attention_k_eq_v=True` and constant `||v||_2 = sqrt(D)`.
    - `num_needles` narrow semantic needle spans (`needle_len` tokens each) planted in interior
      blocks outside the local sliding window, with corresponding query resonance in the tail
      observation window (`[S-32:S]`) and the autoregressive decode query `q_dec`.
    """
    gen = torch.Generator(device="cpu")
    gen.manual_seed(int(seed))

    B = 1
    S = int(seq_len)
    H_q = int(num_heads)
    H_kv = int(num_kv_heads)
    D = int(head_dim)
    g = H_q // H_kv
    d_rope = int(round(D * float(partial_rotary_factor)))
    d_nope = D - d_rope

    # Smooth AR(1) topical background per KV head so local window has natural coherence
    noise_k = torch.randn((B, H_kv, S, D), generator=gen, dtype=torch.float32)
    k_raw = torch.empty_like(noise_k)
    k_raw[:, :, 0, :] = noise_k[:, :, 0, :]
    rho = 0.85
    scale_step = math.sqrt(1.0 - rho * rho)
    for t in range(1, S):
        k_raw[:, :, t, :] = rho * k_raw[:, :, t - 1, :] + scale_step * noise_k[:, :, t, :]

    # Attention sink anchor direction in tokens 0..3 (canonical StreamingLLM / LLM sink geometry)
    sink_dir = F.normalize(torch.randn((B, H_kv, 1, D), generator=gen, dtype=torch.float32), dim=-1)
    k_raw[:, :, :4, :] = 0.35 * sink_dir + 0.10 * torch.randn((B, H_kv, 4, D), generator=gen)

    # Realistic heavy-tailed raw key amplitude variation (sinks smaller raw norm, content varied)
    raw_amp = torch.exp(0.35 * torch.randn((B, H_kv, S, 1), generator=gen))
    raw_amp[:, :, :4, :] = 0.25  # Low-L2-norm sinks (Devoto et al. Knorm effect before QK-Norm)
    k_raw = k_raw * raw_amp

    # Build query sequence aligned loosely with local background + sink
    q_raw = torch.randn((B, H_q, S, D), generator=gen, dtype=torch.float32) * 0.65
    k_bg_rep = _repeat_kv(F.normalize(k_raw, dim=-1), g)
    q_raw = q_raw + 0.45 * k_bg_rep + 0.30 * _repeat_kv(sink_dir, g)

    # Plant `num_needles` narrow interior semantic needles (strictly outside block 0 and last 2 blocks)
    if needle_positions_frac is None:
        if num_needles == 1:
            fracs = [0.37]
        else:
            fracs = [0.18 + 0.56 * (i / max(1, num_needles - 1)) for i in range(num_needles)]
    else:
        fracs = [float(x) for x in needle_positions_frac]

    min_pos = max(route_block + 8, 136)
    max_pos = max(min_pos + needle_len + 1, S - 2 * route_block - needle_len)
    needle_spans: List[List[int]] = []
    needle_dirs: List[torch.Tensor] = []

    for f_pos in fracs:
        pos = int(round(min_pos + float(f_pos) * max(1, max_pos - min_pos)))
        pos = max(min_pos, min(pos, max_pos))
        # Orthogonal high-salience semantic needle direction in full D (strong k_nope component)
        nd = F.normalize(torch.randn((B, H_kv, 1, D), generator=gen, dtype=torch.float32), dim=-1)
        needle_dirs.append(nd)
        needle_spans.append([pos, pos + int(needle_len)])
        # Plant sharp needle span (distinct from local smooth background, elevated raw amplitude)
        k_raw[:, :, pos : pos + needle_len, :] = (
            3.2 * nd + 0.20 * torch.randn((B, H_kv, needle_len, D), generator=gen)
        )

    # Tail observation queries (last 32 prompt tokens) and decode query `q_dec` retrieve planted needles
    q_dec_raw = torch.randn((B, H_q, 1, D), generator=gen, dtype=torch.float32) * 0.45
    q_dec_raw = q_dec_raw + 0.25 * _repeat_kv(sink_dir, g)
    obs_start = max(0, S - 32)
    for n_i, nd in enumerate(needle_dirs):
        nd_q = _repeat_kv(nd, g)
        # Distribute needle retrieval across observation window and decode query
        w_n = 2.6 / math.sqrt(float(len(needle_dirs)))
        q_dec_raw = q_dec_raw + w_n * nd_q
        # Observation window queries attend to all needles (last query focuses primarily on last needle,
        # naturally differentiating SnapKV observation window vs TOVA last-query!)
        if len(needle_dirs) == 1:
            q_raw[:, :, obs_start:, :] = q_raw[:, :, obs_start:, :] + 2.2 * nd_q
        else:
            seg = max(1, (S - obs_start) // len(needle_dirs))
            s0 = obs_start + n_i * seg
            s1 = S if n_i == len(needle_dirs) - 1 else min(S, s0 + seg)
            q_raw[:, :, s0:s1, :] = q_raw[:, :, s0:s1, :] + 2.4 * nd_q

    # Capture VestigeKV / pre-RMSNorm intrinsic amplitude BEFORE k_norm flattens the sphere
    k_raw_log_norm = torch.log1p(torch.linalg.vector_norm(k_raw, ord=2, dim=-1))  # (B, H_kv, S)

    # Apply Gemma 4 QK-Norm (learned RMSNorm with realistic slight weight variation) & scale-free V-Norm
    q_norm = Gemma4RMSNorm(D, eps=GEMMA4_31B_SPEC.rms_norm_eps)
    k_norm = Gemma4RMSNorm(D, eps=GEMMA4_31B_SPEC.rms_norm_eps)
    v_norm = Gemma4RMSNormNoScale(D, eps=GEMMA4_31B_SPEC.rms_norm_eps)
    with torch.no_grad():
        q_norm.weight.copy_(1.0 + 0.08 * torch.randn((D,), generator=gen))
        k_norm.weight.copy_(1.0 + 0.08 * torch.randn((D,), generator=gen))

    # Scale q_norm / k_norm gently so sm_scale=1.0 produces realistic Gemma-4 logit spread (std ~ 3-8)
    # Note: RMSNorm outputs have ||x|| ~ sqrt(D) = 22.6; dot product of random unit-RMS vectors has
    # std = sqrt(D) = 22.6; scaling pre-norm weight by D^(-1/4) gives realistic Gemma-4 global logit std!
    norm_scale = float(D) ** -0.25
    with torch.no_grad():
        q_norm.weight.mul_(norm_scale)
        k_norm.weight.mul_(norm_scale)

    q_normed = q_norm(q_raw)
    q_dec_normed = q_norm(q_dec_raw)
    k_normed = k_norm(k_raw)
    v_normed = v_norm(k_raw)  # Gemma 4 attention_k_eq_v=True: V = v_norm(k_raw)

    # Apply exact Gemma 4 25% p-RoPE
    cos_t, sin_t = build_gemma4_prope_cache(
        S + 1,
        head_dim=D,
        theta=float(rope_theta),
        partial_rotary_factor=float(partial_rotary_factor),
        device=torch.device("cpu"),
        layout=prope_layout,
    )
    q = apply_gemma4_prope(q_normed, cos_t[:S], sin_t[:S], layout=prope_layout)
    k = apply_gemma4_prope(k_normed, cos_t[:S], sin_t[:S], layout=prope_layout)
    q_dec = apply_gemma4_prope(q_dec_normed, cos_t[S : S + 1], sin_t[S : S + 1], layout=prope_layout)
    v = v_normed
    position_ids = torch.arange(S, dtype=torch.int64).unsqueeze(0)

    # Synthetic output projection norm weighting ||W_o v_j||_2 (for faithful ExpectedAttention)
    w_o_scale = (1.0 + 0.20 * torch.randn((B, H_kv, 1, D), generator=gen)).abs()
    w_o_value_norms = torch.linalg.vector_norm(v * w_o_scale, ord=2, dim=-1)  # (B, H_kv, S)

    tensors: Dict[str, torch.Tensor] = {
        "q": q.contiguous(),
        "k": k.contiguous(),
        "v": v.contiguous(),
        "q_dec": q_dec.contiguous(),
        "k_raw_log_norm": k_raw_log_norm.contiguous(),
        "position_ids": position_ids.contiguous(),
        "w_o_value_norms": w_o_value_norms.contiguous(),
    }

    if compute_dense_reference:
        dense_out, _, dense_lse = dense_attention_weights_and_lse(q, k, v, sm_scale=sm_scale, is_causal=True)
        dense_dec_out, _, dense_dec_lse = dense_attention_weights_and_lse(
            q_dec, k, v, sm_scale=sm_scale, is_causal=False
        )
        tensors["dense_out_fp32"] = dense_out.contiguous()
        tensors["dense_lse_fp32"] = dense_lse.contiguous()
        tensors["dense_dec_out_fp32"] = dense_dec_out.contiguous()
        tensors["dense_dec_lse_fp32"] = dense_dec_lse.contiguous()

    metadata: Dict[str, Any] = {
        "source_mode": "synthetic_gemma4",
        "model_id": "google/gemma-4-31B-it (synthetic_geometry)",
        "layer_idx": int(layer_idx),
        "seed": int(seed),
        "seq_len": S,
        "num_heads": H_q,
        "num_kv_heads": H_kv,
        "head_dim": D,
        "d_rope": d_rope,
        "d_nope": d_nope,
        "partial_rotary_factor": float(partial_rotary_factor),
        "rope_theta": float(rope_theta),
        "prope_layout": prope_layout,
        "attention_k_eq_v": True,
        "sm_scale": float(sm_scale),
        "route_block": int(route_block),
        "task": f"synthetic_gemma4_{num_needles}needle_S{S}",
        "needle_spans": needle_spans,
    }
    return tensors, metadata


# ============================================================================
# 8. Attention Quality & Needle-Capture Metrics
# ============================================================================


def evaluate_attention_metrics(
    out_sparse: torch.Tensor,
    out_dense: torch.Tensor,
    dense_weights: torch.Tensor,
    active_mask: torch.Tensor,
    *,
    needle_spans: Optional[Sequence[Sequence[int]]] = None,
    tail_rows: Optional[int] = None,
    precomputed_row_mass: Optional[torch.Tensor] = None,
) -> Dict[str, float]:
    """
    Computes exact attention-replay fidelity metrics against the FP32 dense oracle:
    - `output_mse`, `output_max_abs`, `output_cosine`
    - `attn_mass_recall`: mean probability mass of dense attention captured by `active_mask`
    - `tail_output_cosine`, `tail_attn_mass_recall` (focused on tail/retrieval rows when prefill)
    - `needle_mass_capture`: fraction of dense needle-token attention mass captured by `active_mask`
    - `needle_token_recall`: fraction of planted needle tokens present in `active_mask` (on tail/decode rows)
    """
    os_f = out_sparse.float()
    od_f = out_dense.float()
    diff = os_f - od_f
    mse = float((diff * diff).mean().item())
    max_abs = float(diff.abs().max().item())
    cos = float(F.cosine_similarity(os_f, od_f, dim=-1).mean().item())

    # Active mask may be (B, H, S, S) for prefill or (B, H, L) for decode
    if active_mask.dim() == 3:
        m = active_mask.bool().unsqueeze(2)  # (B, H, 1, L)
        w = dense_weights.float()
    else:
        m = active_mask.bool()
        w = dense_weights.float()

    if precomputed_row_mass is not None:
        mass_recall = float(precomputed_row_mass.mean().item())
    else:
        mass_recall = float(w.masked_fill(~m, 0.0).sum(dim=-1).mean().item())

    if tail_rows is not None and m.shape[2] > tail_rows:
        t0 = m.shape[2] - int(tail_rows)
        tail_cos = float(F.cosine_similarity(os_f[:, :, t0:, :], od_f[:, :, t0:, :], dim=-1).mean().item())
        w_eval = w[:, :, t0:, :]
        m_eval = m[:, :, t0:, :]
        if precomputed_row_mass is not None and precomputed_row_mass.shape[-1] == m.shape[2]:
            tail_mass = float(precomputed_row_mass[..., t0:].mean().item())
        else:
            tail_mass = float(w_eval.masked_fill(~m_eval, 0.0).sum(dim=-1).mean().item())
    else:
        tail_cos = cos
        tail_mass = mass_recall
        w_eval = w
        m_eval = m

    needle_mass_capture = float("nan")
    needle_token_recall = float("nan")
    if needle_spans:
        L = w_eval.shape[-1]
        n_mask = torch.zeros((L,), dtype=torch.bool, device=w_eval.device)
        for span in needle_spans:
            s0, s1 = int(span[0]), min(L, int(span[1]))
            if s0 < s1:
                n_mask[s0:s1] = True
        if bool(n_mask.any().item()):
            n_mask_4d = n_mask.view(1, 1, 1, L)
            total_needle_w = (w_eval * n_mask_4d.float()).sum(dim=-1)  # (B, H, Q_eval)
            captured_needle_w = (w_eval * (n_mask_4d & m_eval).float()).sum(dim=-1)
            denom = total_needle_w.sum().clamp(min=1e-12)
            needle_mass_capture = float((captured_needle_w.sum() / denom).item())
            needle_token_recall = float((m_eval & n_mask_4d).float().sum().item() / max(1.0, float(n_mask.sum().item() * m_eval.shape[0] * m_eval.shape[1] * m_eval.shape[2])))

    return {
        "output_mse": mse,
        "output_max_abs": max_abs,
        "output_cosine": cos,
        "attn_mass_recall": mass_recall,
        "tail_output_cosine": tail_cos,
        "tail_attn_mass_recall": tail_mass,
        "needle_mass_capture": needle_mass_capture,
        "needle_token_recall": needle_token_recall,
    }


__all__ = [
    "FROZEN_KV_TRACE_SCHEMA_VERSION",
    "KVPRESS_PINNED_VERSION",
    "TRANSFORMERS_MIN_GEMMA4_VERSION",
    "BaselineMetadata",
    "BASELINE_REGISTRY",
    "estimate_aux_metadata_bytes",
    "dense_sdpa_oracle",
    "dense_attention_weights_and_lse",
    "block_mask_to_block_lists",
    "token_mask_from_block_lists",
    "exact_causal_pairs_from_mask",
    "verify_prefill_budget_parity",
    "verify_decode_budget_parity",
    "build_window_block_lists",
    "build_streaming_llm_block_lists",
    "build_quest_block_lists",
    "build_quest_page16_prefill_mask",
    "build_moba_prefill_mask",
    "build_minference_block_lists",
    "build_xattention_block_lists",
    "build_exact_mass_oracle_block_lists",
    "decode_streaming_llm",
    "decode_h2o",
    "decode_tova",
    "decode_snapkv",
    "decode_knorm",
    "decode_expected_attention",
    "decode_quest",
    "decode_exact_oracle",
    "check_kvpress_available",
    "build_kvpress_instance",
    "save_frozen_kv_trace",
    "load_frozen_kv_trace",
    "generate_synthetic_gemma4_trace",
    "evaluate_attention_metrics",
]
