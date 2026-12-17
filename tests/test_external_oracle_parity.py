"""
Comprehensive External Oracle Parity Test Suite for Project DarkSnail V2.

Pins DarkSnail's attention kernels, spectral bases, Lie-group/Stiefel/triad operators,
robust statistical metrics, graph/spectral/optimization/topological primitives, and
native Rust SIMD kernels against objective external reference libraries:
  - PyTorch stock F.scaled_dot_product_attention(..., enable_gqa=True)
  - PyTorch torch.nn.attention.flex_attention (BlockMask.from_kv_blocks + causal mask_mod)
  - scipy.fft (dct, dctn)
  - scipy.linalg (solve, expm, svd, eigh, qr, null_space, orth, pinv)
  - scipy.stats (median_abs_deviation, mannwhitneyu, binomtest, permutation_test, wilcoxon, wasserstein_distance)
  - scipy.optimize (brentq, minimize SLSQP, linear_sum_assignment)
  - scipy.sparse & scipy.sparse.csgraph & networkx
  - scipy.ndimage.label

Also validates unified Wave-2 receipt schema, zero local filesystem path leaks, and
absence of synthetic/analytical speedup formulas across owned benchmark scripts/receipts.
"""

from __future__ import annotations

import ctypes
import json
import math
import os
from pathlib import Path
import random
import re
import sys
import warnings

import networkx as nx
import numpy as np
import pytest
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

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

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


def _bl_to_bool_mask(bl: BlockLists, nb: int) -> torch.Tensor:
    B, H, _ = bl.counts.shape
    bm = torch.zeros((B, H, nb, nb), dtype=torch.bool, device=bl.lists.device)
    for b_i in range(B):
        for h_i in range(H):
            for q_i in range(nb):
                cnt = int(bl.counts[b_i, h_i, q_i].item())
                if cnt > 0:
                    bm[b_i, h_i, q_i, bl.lists[b_i, h_i, q_i, :cnt].long()] = True
    return bm


# ============================================================================
# 1. Attention Kernels vs Stock F.sdpa & FlexAttention
# ============================================================================

class TestAttentionExternalOracles:
    @pytest.mark.parametrize("seq_len,r", [(256, 2), (256, 5), (640, 2), (640, 4), (640, 5), (1024, 3), (1024, 5)])
    def test_prefill_vs_stock_sdpa_and_flex_attention(self, seq_len: int, r: int):
        RB = ROUTE_BLOCK
        NB = (seq_len + RB - 1) // RB
        B, H_q, H_kv, D = 1, 8, 4, 64
        G = H_q // H_kv
        scale = 1.0 / math.sqrt(D)
        gen = torch.Generator(device="cpu").manual_seed(1100 + seq_len * 7 + r)

        q = torch.randn((B, H_q, seq_len, D), generator=gen, dtype=torch.float32)
        k = torch.randn((B, H_kv, seq_len, D), generator=gen, dtype=torch.float32)
        v = torch.randn((B, H_kv, seq_len, D), generator=gen, dtype=torch.float32)

        br = torch.randint(0, 2, (B, H_kv, NB, r), generator=gen, dtype=torch.int32)
        bl_pre = build_block_lists(br, r, is_causal=True, sink_block=True, local_blocks=1, arity=2)
        sal = torch.randn((B, H_kv, seq_len), generator=gen, dtype=torch.float32)
        bl_kv = apply_darksnail_block_bridge(
            bl_pre, route_block=RB, seq_len=seq_len, local_blocks=1, token_salience=sal, bridge_blocks=4
        )
        pairs_pre, _ = compute_causal_budget(bl_pre.counts, seq_len, route_block=RB)
        pairs_post, _ = compute_causal_budget(bl_kv.counts, seq_len, route_block=RB)
        assert float((pairs_post - pairs_pre).max().item()) <= 0.0
        assert int(bl_pre.counts.sum().item()) == int(bl_kv.counts.sum().item())

        bl_rep = BlockLists(
            bl_kv.lists.repeat_interleave(G, dim=1),
            bl_kv.counts.repeat_interleave(G, dim=1),
            bl_kv.max_count,
        )
        bm = _bl_to_bool_mask(bl_rep, NB)
        tok_mask = token_mask_from_blocks(bm, route_block=RB, seq_len=seq_len, is_causal=True)

        out_ds = block_sparse_gemma4_prefill(q, k, v, bl_rep, route_block=RB, is_causal=True, sm_scale=scale)
        out_sdpa = F.scaled_dot_product_attention(q, k, v, attn_mask=tok_mask, scale=scale, enable_gqa=True)
        assert float((out_ds - out_sdpa).abs().max().item()) <= 1.0e-5

        raw_bmask = BlockMask.from_kv_blocks(
            kv_num_blocks=bl_rep.counts.to(torch.int32),
            kv_indices=bl_rep.lists.to(torch.int32),
            BLOCK_SIZE=RB,
            mask_mod=lambda b, h, qi, ki: qi >= ki,
            seq_lengths=(seq_len, seq_len),
        )
        bmask_dense = raw_bmask.to_dense().bool()
        assert torch.equal(bmask_dense, bm)

        bmask = BlockMask.from_kv_blocks(
            kv_num_blocks=bl_rep.counts.to(torch.int32),
            kv_indices=bl_rep.lists.to(torch.int32),
            BLOCK_SIZE=RB,
            mask_mod=lambda b, h, qi, ki: (qi >= ki) & bmask_dense[b, h, qi // RB, ki // RB],
            seq_lengths=(seq_len, seq_len),
        )
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            out_flex = flex_attention(q, k, v, block_mask=bmask, scale=scale, enable_gqa=True)
        assert float((out_ds - out_flex).abs().max().item()) <= 1.0e-5

    def test_flex_attention_diagonal_causal_pitfall_documented(self):
        gen = torch.Generator(device="cpu").manual_seed(777)
        q = torch.randn((1, 4, 256, 32), generator=gen)
        k = torch.randn((1, 2, 256, 32), generator=gen)
        v = torch.randn((1, 2, 256, 32), generator=gen)
        br = torch.zeros((1, 2, 2, 2), dtype=torch.int32)
        bl = build_block_lists(br, 2, is_causal=True, sink_block=True, local_blocks=1, arity=2)
        bl_rep = BlockLists(bl.lists.repeat_interleave(2, 1), bl.counts.repeat_interleave(2, 1), bl.max_count)
        scale = 1.0 / math.sqrt(32)

        out_ds = block_sparse_gemma4_prefill(q, k, v, bl_rep, route_block=128, is_causal=True, sm_scale=scale)
        bm_dense = BlockMask.from_kv_blocks(
            kv_num_blocks=bl_rep.counts, kv_indices=bl_rep.lists, BLOCK_SIZE=128, seq_lengths=(256, 256)
        ).to_dense().bool()
        bm_nocausal = BlockMask.from_kv_blocks(
            kv_num_blocks=bl_rep.counts,
            kv_indices=bl_rep.lists,
            BLOCK_SIZE=128,
            mask_mod=lambda b, h, qi, ki: bm_dense[b, h, qi // 128, ki // 128],
            seq_lengths=(256, 256),
        )
        bm_causal = BlockMask.from_kv_blocks(
            kv_num_blocks=bl_rep.counts,
            kv_indices=bl_rep.lists,
            BLOCK_SIZE=128,
            mask_mod=lambda b, h, qi, ki: (qi >= ki) & bm_dense[b, h, qi // 128, ki // 128],
            seq_lengths=(256, 256),
        )
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            out_nocausal = flex_attention(q, k, v, block_mask=bm_nocausal, scale=scale, enable_gqa=True)
            out_causal = flex_attention(q, k, v, block_mask=bm_causal, scale=scale, enable_gqa=True)
        assert float((out_ds - out_causal).abs().max().item()) <= 1.0e-5
        assert float((out_ds - out_nocausal).abs().max().item()) > 0.05

    @pytest.mark.parametrize("hils_weight", [1.0, 0.75])
    def test_prefill_hils_on_vs_augmented_sdpa(self, hils_weight: float):
        S, RB, B, H_q, H_kv, D = 640, ROUTE_BLOCK, 1, 8, 4, 64
        NB = S // RB
        G = H_q // H_kv
        scale = 1.0 / math.sqrt(D)
        gen = torch.Generator(device="cpu").manual_seed(2200 + int(hils_weight * 100))

        q = torch.randn((B, H_q, S, D), generator=gen)
        k = torch.randn((B, H_kv, S, D), generator=gen)
        v = torch.randn((B, H_kv, S, D), generator=gen)
        br = torch.randint(0, 2, (B, H_kv, NB, 4), generator=gen, dtype=torch.int32)
        bl_kv = build_block_lists(br, 4, is_causal=True, sink_block=True, local_blocks=1, arity=2)
        bl_kv = apply_darksnail_block_bridge(
            bl_kv, route_block=RB, seq_len=S, local_blocks=1, token_salience=torch.randn((B, H_kv, S), generator=gen)
        )
        bl_rep = BlockLists(bl_kv.lists.repeat_interleave(G, 1), bl_kv.counts.repeat_interleave(G, 1), bl_kv.max_count)

        out_hils = block_sparse_gemma4_prefill(
            q, k, v, bl_rep, route_block=RB, is_causal=True, sm_scale=scale,
            enable_hils_landmark=True, hils_landmark_weight=hils_weight,
        )

        k_lm, v_lm = compute_hils_causal_landmarks(k, v, route_block=RB)
        k_aug = torch.cat([k, k_lm], dim=-2)
        v_aug = torch.cat([v, v_lm], dim=-2)
        bm = _bl_to_bool_mask(bl_rep, NB)
        tok_mask = token_mask_from_blocks(bm, route_block=RB, seq_len=S, is_causal=True)
        qb_of_tok = torch.arange(S) // RB
        kb_idx = torch.arange(NB).view(1, 1, 1, NB)
        lm_allowed = (kb_idx < qb_of_tok.view(1, 1, S, 1)) & (~bm[:, :, qb_of_tok, :])

        add_mask = torch.full((B, H_q, S, S + NB), float("-inf"), dtype=torch.float32)
        add_mask[:, :, :, :S] = torch.where(tok_mask, 0.0, float("-inf"))
        add_mask[:, :, :, S:] = torch.where(lm_allowed, math.log(hils_weight), float("-inf"))
        out_sdpa = F.scaled_dot_product_attention(q, k_aug, v_aug, attn_mask=add_mask, scale=scale, enable_gqa=True)
        assert float((out_hils - out_sdpa).abs().max().item()) <= 1.0e-5

    def test_decode_base_jssa_cvsa_certkv_kvfetch_vs_sdpa(self):
        S, RB, B, H_q, H_kv, D = 640, ROUTE_BLOCK, 1, 8, 4, 64
        NB = S // RB
        G = H_q // H_kv
        scale = 1.0 / math.sqrt(D)
        gen = torch.Generator(device="cpu").manual_seed(3300)

        q_d = torch.randn((B, H_q, 1, D), generator=gen)
        k_c = torch.randn((B, H_kv, S, D), generator=gen)
        v_c = torch.randn((B, H_kv, S, D), generator=gen)
        bb = torch.randint(0, 4, (B, H_kv, NB), generator=gen, dtype=torch.int32)
        shield = torch.randint(0, S, (B, H_q, 16), generator=gen, dtype=torch.long)

        # Base block-direct decode
        out_base = span_shielded_gemma4_decode(
            q_d, k_c, v_c, block_branch_id=bb, shield_tokens=shield,
            local_window=16, sink_block=True, route_block=RB, sm_scale=scale,
        )
        m_base = torch.zeros((B, H_q, S), dtype=torch.bool)
        m_base[:, :, :RB] = True
        m_base[:, :, S - 16 :] = True
        bb_q = bb.repeat_interleave(G, 1)
        blk_match = bb_q == bb_q[:, :, NB - 1 : NB]
        for h_i in range(H_q):
            for nb_i in range(NB):
                if bool(blk_match[0, h_i, nb_i].item()):
                    m_base[0, h_i, nb_i * RB : (nb_i + 1) * RB] = True
        m_base.scatter_(-1, shield, True)
        sdpa_base = F.scaled_dot_product_attention(q_d, k_c, v_c, attn_mask=m_base.unsqueeze(2), scale=scale, enable_gqa=True)
        assert float((out_base - sdpa_base).abs().max().item()) <= 1.0e-5

        # JSSA decode
        proj = compute_jssa_projection(q_d, k_c, rank=16)
        k_sk, _ = build_jssa_block_sketches(k_c, proj=proj, route_block=RB, rank=16)
        out_jssa = span_shielded_gemma4_decode(
            q_d, k_c, v_c, local_window=16, sink_block=True, route_block=RB, sm_scale=scale,
            enable_jssa=True, jssa_rank=16, jssa_top_k=3, jssa_proj=proj, jssa_k_sketch=k_sk,
        )
        q_g = q_d.squeeze(2).reshape(B, H_kv, G, D)
        kv_sc = torch.matmul(torch.matmul(q_g, proj.unsqueeze(0)), k_sk.transpose(-2, -1)).max(dim=2).values * scale
        _, top_blks = kv_sc.topk(3, dim=-1)
        m_jssa = torch.zeros((B, H_q, S), dtype=torch.bool)
        m_jssa[:, :, :RB] = True
        m_jssa[:, :, S - 16 :] = True
        for h_i in range(H_q):
            for nb_i in top_blks.repeat_interleave(G, 1)[0, h_i].tolist():
                m_jssa[0, h_i, nb_i * RB : (nb_i + 1) * RB] = True
        sdpa_jssa = F.scaled_dot_product_attention(q_d, k_c, v_c, attn_mask=m_jssa.unsqueeze(2), scale=scale, enable_gqa=True)
        assert float((out_jssa - sdpa_jssa).abs().max().item()) <= 1.0e-5

        # CVSA LSE coverage vs scipy.special.logsumexp
        cov_mask = torch.zeros((B, H_q, S), dtype=torch.bool)
        cov_mask[:, :, :RB] = True
        cov_mask[:, :, S - 16 :] = True
        _, st_cov = span_shielded_gemma4_decode(
            q_d, k_c, v_c, active_mask=cov_mask, route_block=RB, sm_scale=scale,
            enable_cvsa=True, cvsa_threshold=0.0, cvsa_expand_blocks=0, cvsa_max_rounds=0, return_stats=True,
        )
        k_exp = k_c.repeat_interleave(G, 1)
        sc0 = (q_d[0, 0, 0].numpy().astype(np.float64) @ k_exp[0, 0].numpy().astype(np.float64).T) * scale
        m0 = cov_mask[0, 0].numpy()
        lse_sp = float(sspec.logsumexp(sc0[m0]))
        unrot = []
        for b_i in range(NB):
            st, en = b_i * RB, (b_i + 1) * RB
            u_b = int(np.sum(~m0[st:en]))
            if u_b > 0:
                s_hat = float(q_d[0, 0, 0].numpy().astype(np.float64) @ k_exp[0, 0, st:en].numpy().astype(np.float64).mean(axis=0)) * scale
                unrot.append(math.log(float(u_b)) + s_hat)
        cov_ref = math.exp(min(0.0, lse_sp - float(np.logaddexp(lse_sp, float(sspec.logsumexp(unrot))))))
        assert abs(float(st_cov["coverage_initial"][0, 0].item()) - cov_ref) <= 1.0e-5

        # CertKV tail mean residual compensation
        out_cert, st_cert = span_shielded_gemma4_decode(
            q_d, k_c, v_c, active_mask=cov_mask, route_block=RB, sm_scale=scale,
            enable_certkv=True, return_stats=True,
        )
        sdpa_cov = F.scaled_dot_product_attention(q_d, k_c, v_c, attn_mask=cov_mask.unsqueeze(2), scale=scale, enable_gqa=True)
        v_exp = v_c.repeat_interleave(G, 1)
        mu_tail = torch.stack([v_exp[0, h_i, ~cov_mask[0, h_i]].mean(dim=0) for h_i in range(H_q)], dim=0).view(1, H_q, 1, D)
        c_eff = st_cert["coverage_final"].view(1, H_q, 1, 1)
        assert float((out_cert - (c_eff * sdpa_cov + (1.0 - c_eff) * mu_tail)).abs().max().item()) <= 1.0e-5

        # KVFetch +1 prefetch hook
        captured = []
        out_kvf = span_shielded_gemma4_decode(
            q_d, k_c, v_c, active_mask=cov_mask, route_block=RB, sm_scale=scale,
            enable_kvfetch=True, kvfetch_callback=lambda t: captured.append(t.clone()),
        )
        k_bm = torch.stack([k_c[:, :, b_i * RB : (b_i + 1) * RB].mean(dim=-2) for b_i in range(NB)], dim=-2)
        kv_sc_m = (torch.matmul(q_g, k_bm.transpose(-2, -1)) * scale).max(dim=2).values
        exp_pf = (kv_sc_m[:, :, :-1].argmax(dim=-1, keepdim=True) + 1).clamp(max=NB - 1).to(torch.int32)
        assert len(captured) == 1 and torch.equal(captured[0], exp_pf)
        m_kvf = cov_mask.clone()
        for h_i in range(H_q):
            b_pf = int(exp_pf.repeat_interleave(G, 1)[0, h_i, 0].item())
            m_kvf[0, h_i, b_pf * RB : (b_pf + 1) * RB] = True
        sdpa_kvf = F.scaled_dot_product_attention(q_d, k_c, v_c, attn_mask=m_kvf.unsqueeze(2), scale=scale, enable_gqa=True)
        assert float((out_kvf - sdpa_kvf).abs().max().item()) <= 1.0e-5

    def test_block_list_utilities_and_cpu_guard(self):
        gen = torch.Generator(device="cpu").manual_seed(4041)
        br = torch.randint(0, 2, (1, 4, 5, 3), generator=gen, dtype=torch.int32)
        bl = build_block_lists(br, 3, is_causal=True, sink_block=True, local_blocks=1)
        bm_ref = block_mask_reference(br, 3, is_causal=True, sink_block=True, local_blocks=1)
        assert torch.equal(_bl_to_bool_mask(bl, 5), bm_ref)
        bl_dbl = build_transposed_block_lists(build_transposed_block_lists(bl, num_key_blocks=5), num_key_blocks=5)
        assert torch.equal(_bl_to_bool_mask(bl_dbl, 5), bm_ref)
        q = torch.randn((1, 4, 256, 32), generator=gen)
        k = torch.randn((1, 4, 256, 32), generator=gen)
        v = torch.randn((1, 4, 256, 32), generator=gen)
        tok_m = token_mask_from_blocks(bm_ref[:, :, :2, :2], route_block=128, seq_len=256, is_causal=True)
        mra = masked_reference_attention(q, k, v, tok_m, sm_scale=1.0 / math.sqrt(32))
        sdpa = F.scaled_dot_product_attention(q, k, v, attn_mask=tok_m, scale=1.0 / math.sqrt(32))
        assert float((mra - sdpa).abs().max().item()) <= 1.0e-5
        if not HAS_TRITON:
            with pytest.raises(RuntimeError):
                block_list_attention(q, k, v, build_block_lists(br[:, :, :2, :], 3, is_causal=True), route_block=128)


# ============================================================================
# 2. DCT-II Spectral Bases vs scipy.fft.dct / dctn
# ============================================================================

class TestDCTIIExternalOracles:
    def test_readout_gemma4_and_shell_dct_ii_match_scipy(self):
        rng = np.random.default_rng(202620)
        # readout.py:1642 1D & 2D separable DCT-II
        H, W = 16, 12
        km = torch.arange(8, dtype=torch.float32).unsqueeze(0)
        dct_y = torch.cos(math.pi * (2.0 * torch.arange(H, dtype=torch.float32).unsqueeze(1) + 1.0) * km / (2.0 * H))
        dct_x = torch.cos(math.pi * (2.0 * torch.arange(W, dtype=torch.float32).unsqueeze(1) + 1.0) * km / (2.0 * W))
        ref_y = 0.5 * sfft.dct(np.eye(H, dtype=np.float64), type=2, axis=0).T[:, :8]
        ref_x = 0.5 * sfft.dct(np.eye(W, dtype=np.float64), type=2, axis=0).T[:, :8]
        assert float(np.max(np.abs(dct_y.numpy() - ref_y))) <= 2.0e-6
        assert float(np.max(np.abs(dct_x.numpy() - ref_x))) <= 2.0e-6
        field = rng.standard_normal((H, W))
        proj_ds = np.tensordot(field, torch.einsum("ry,cx->rcyx", dct_y, dct_x).numpy(), axes=([0, 1], [0, 1]))
        assert float(np.max(np.abs(proj_ds - 0.25 * sfft.dctn(field, type=2)[:8, :8]))) <= 2.0e-5

        # gemma4.py:945 router Haar/DCT spectral hash
        class _DummyRouter:
            in_dim = 384
            d_shell = 8
            backbone = torch.nn.Linear(384, 384)
            route_heads = torch.nn.Linear(384, 32)
            triad_readout = None

        dr = _DummyRouter()
        g4._init_router_haar_dct_spectral_hash(dr, seed=0)
        dct_rh = 0.5 * sfft.dct(np.eye(384, dtype=np.float64), type=2, axis=0)[1:33, :]
        haar = np.where((np.arange(384) % 2) == 0, 1.0, -1.0)[None, :]
        raw_rh = dct_rh * haar
        w_ref = (raw_rh / np.linalg.norm(raw_rh, axis=-1, keepdims=True)) * 1.5
        assert float(np.max(np.abs(dr.route_heads.weight.detach().numpy() - w_ref))) <= 5.0e-6

        # gemma4.py:1596 COBS DCT sketch
        Q_cobs = g4._get_cobs_dct_sketch(384, 12, torch.device("cpu")).numpy().astype(np.float64)
        Q_ref, _ = sla.qr(0.5 * sfft.dct(np.eye(384, dtype=np.float64), type=2, axis=0).T[:, 1:13], mode="economic")
        assert float(np.max(np.abs(Q_cobs @ Q_cobs.T - Q_ref @ Q_ref.T))) <= 1.0e-6

        # shell.py:133 coarse DCT shell basis
        p_c, p_f = sh.BeltramiCallosalShell._build_deterministic_shell_projections(128, 8)
        p_c_np = p_c.numpy().astype(np.float64)
        Q_sh, _ = sla.qr(0.5 * sfft.dct(np.eye(128, dtype=np.float64), type=2, axis=0).T[:, 1:9], mode="economic")
        assert float(np.max(np.abs(p_c_np.T @ p_c_np - Q_sh @ Q_sh.T))) <= 1.0e-6
        P_all = np.vstack([p_c_np, p_f.numpy().astype(np.float64)])
        assert float(np.max(np.abs(P_all @ P_all.T - np.eye(16)))) <= 1.0e-6


# ============================================================================
# 3. Lie-Group, Stiefel Retraction, and Skew-Symmetric Triad Operators
# ============================================================================

class TestLieGroupStiefelTriadOracles:
    def test_so16_cayley_rotor_vs_scipy_solve_and_expm(self):
        rng = np.random.default_rng(3030)
        for step_scale in (0.25, 0.75, 1.5, -1.1):
            s_prev = rng.standard_normal(16)
            s_next = rng.standard_normal(16)
            vec = rng.standard_normal(16)
            rot_v, R_ds = a3.step_rank2_so16_cayley_rotor(vec, s_prev, s_next, step_scale=step_scale)
            u = s_next / np.linalg.norm(s_next)
            v = s_prev / np.linalg.norm(s_prev)
            Omega = step_scale * (np.outer(u, v) - np.outer(v, u))
            R_solve = sla.solve(np.eye(16) - 0.5 * Omega, np.eye(16) + 0.5 * Omega)
            perp = u - float(np.dot(u, v)) * v
            sin_th = float(np.linalg.norm(perp))
            e1, e2 = v, perp / sin_th
            theta = 2.0 * math.atan(0.5 * step_scale * sin_th)
            R_expm = sla.expm(theta * (np.outer(e2, e1) - np.outer(e1, e2)))

            assert float(np.max(np.abs(R_ds - R_solve))) <= 1.0e-13
            assert float(np.max(np.abs(R_ds - R_expm))) <= 1.0e-13
            assert float(np.max(np.abs(R_ds.T @ R_ds - np.eye(16)))) <= 1.0e-13
            assert abs(float(sla.det(R_ds)) - 1.0) <= 1.0e-13
            assert abs(float(np.linalg.norm(rot_v)) - float(np.linalg.norm(vec))) <= 1.0e-13

    def test_cayley_stiefel_step_vs_scipy_solve_and_expm_o_tau3(self):
        rng = np.random.default_rng(3031)
        X, _ = sla.qr(rng.standard_normal((32, 8)), mode="economic")
        G = rng.standard_normal((32, 8))
        Z = G - X @ (0.5 * (X.T @ G + G.T @ X))
        W_sk = Z @ X.T - X @ Z.T

        expm_errs = []
        for tau in (0.04, 0.02, 0.01, 0.005):
            Y_ds = g4.cayley_stiefel_step(
                torch.from_numpy(X.astype(np.float32)),
                torch.from_numpy(G.astype(np.float32)),
                lr=tau,
                eps=0.0,
            ).numpy().astype(np.float64)
            Y_solve = sla.solve(np.eye(32) + 0.5 * tau * W_sk, (np.eye(32) - 0.5 * tau * W_sk) @ X)
            Y_expm = sla.expm(-tau * W_sk) @ X
            assert float(np.max(np.abs(Y_ds - Y_solve))) <= 1.0e-5
            assert float(np.max(np.abs(Y_ds.T @ Y_ds - np.eye(8)))) <= 1.0e-5
            expm_errs.append(float(np.max(np.abs(Y_ds - Y_expm))))

        for i in range(len(expm_errs) - 1):
            ratio = expm_errs[i] / expm_errs[i + 1]
            assert 7.0 <= ratio <= 9.0, f"Expected O(tau^3) ratio ~8, got {ratio:.3f}"

        # Row-orthonormal layout
        Y_row = g4.cayley_stiefel_step(
            torch.from_numpy(X.T.astype(np.float32)),
            torch.from_numpy(G.T.astype(np.float32)),
            lr=0.02,
            eps=0.0,
        ).numpy().astype(np.float64)
        Y_row_ref = sla.solve(np.eye(32) + 0.01 * W_sk, (np.eye(32) - 0.01 * W_sk) @ X).T
        assert float(np.max(np.abs(Y_row - Y_row_ref))) <= 1.0e-5

    def test_skew_triad_and_slow_fast_cascade_oracles(self):
        rng = np.random.default_rng(3032)
        u_np = (rng.standard_normal((4, 16, 8)) / math.sqrt(8.0)).astype(np.float32)
        v_np = rng.standard_normal((4, 16, 8)).astype(np.float32)
        v_np /= np.linalg.norm(v_np, axis=-1, keepdims=True)
        W_np = (rng.standard_normal((8, 8, 8)) * (0.5 / math.sqrt(8.0))).astype(np.float32)

        op = ro.SkewSymmetricTriadOperator()
        out_t = op(torch.from_numpy(u_np), torch.from_numpy(v_np), torch.from_numpy(W_np)).numpy().astype(np.float64)
        S64 = W_np.astype(np.float64) - np.swapaxes(W_np.astype(np.float64), -1, -2)
        ref = np.einsum("bni,bnj,ijk->bnk", u_np.astype(np.float64), v_np.astype(np.float64), S64)
        assert float(np.max(np.abs(out_t - ref))) <= 1.0e-4
        orth = float(
            ro.SkewSymmetricTriadOperator.verify_pointwise_orthogonality(
                torch.from_numpy(u_np), torch.from_numpy(v_np), torch.from_numpy(W_np)
            ).abs().max().item()
        )
        assert orth <= 1.0e-8

        cas = ro.SlowFastTriadCascade(d_reasoner=64, d_shell=8, unroll_steps=4, preserve_exact_sphere_norm=True)
        z_H = torch.from_numpy(rng.standard_normal((2, 12, 64)).astype(np.float32))
        z_L = torch.from_numpy(rng.standard_normal((2, 12, 64)).astype(np.float32))
        dz = torch.from_numpy((rng.standard_normal((2, 8192)) * 0.05).astype(np.float32))
        z_zero, _ = cas(z_H, z_L, torch.zeros_like(dz), return_diagnostics=True)
        assert torch.equal(z_zero, z_L)
        for K in (1, 4, 16):
            z_out, diag = cas(z_H, z_L, dz, unroll_steps=K, return_diagnostics=True)
            assert float(diag["max_orthogonality_error"]) <= 1.0e-8
            v0_n = torch.norm(torch.matmul(z_L.float(), cas.P), p=2, dim=-1)
            v1_n = torch.norm(cas.project_to_shell(z_out), p=2, dim=-1)
            assert float((v1_n - v0_n).abs().max().item()) <= 1.0e-6


# ============================================================================
# 4. Robust Statistics & Evaluation Metrics vs scipy.stats
# ============================================================================

class TestRobustStatsAndMetricsOracles:
    def test_morse_mad_zscore_vs_scipy_mad(self):
        rng = np.random.default_rng(4040)
        x = rng.standard_normal(513).astype(np.float32)
        z_ds = g4.morse_mad_zscore(torch.from_numpy(x), apply_morse=False).numpy().astype(np.float64)
        med = float(np.median(x.astype(np.float64)))
        mad_raw = float(sstats.median_abs_deviation(x.astype(np.float64), scale=1.0))
        mad_norm = float(sstats.median_abs_deviation(x.astype(np.float64), scale="normal"))
        assert float(np.max(np.abs(z_ds - (x - med) / (1.4826 * mad_raw)))) <= 1.0e-6
        assert float(np.max(np.abs(z_ds - (x - med) / mad_norm))) <= 1.0e-5
        assert float(g4.morse_mad_zscore(torch.linspace(0.0, 50.0, 128), apply_morse=True).abs().max().item()) == 0.0

    def test_auroc_mcnemar_permutation_and_wasserstein_vs_scipy(self):
        rng = np.random.default_rng(4041)
        # AUROC (continuous + ties)
        for tied in (False, True):
            sc = rng.integers(0, 5, size=60).astype(np.float64).tolist() if tied else rng.standard_normal(60).tolist()
            y = [1 if i < 24 else 0 for i in range(60)]
            pos = [s for s, yy in zip(sc, y) if yy == 1]
            neg = [s for s, yy in zip(sc, y) if yy == 0]
            ref = float(sstats.mannwhitneyu(pos, neg, alternative="two-sided").statistic) / (len(pos) * len(neg))
            assert abs(lb.compute_binary_auroc(sc, y) - ref) <= 1.0e-12

        # McNemar exact binomial
        for b_w, c_l in ((0, 0), (1, 0), (5, 5), (17, 4), (31, 9)):
            n = b_w + c_l
            ref = 1.0 if n == 0 else float(sstats.binomtest(min(b_w, c_l), n, p=0.5, alternative="two-sided").pvalue)
            assert abs(lb.exact_mcnemar_pvalue(b_w, c_l) - ref) <= 1.0e-12

        # Paired permutation & Wilcoxon consistency
        diffs = [0.12, 0.08, 0.15, 0.04, 0.19, -0.02, 0.11, 0.07, 0.14, 0.09, 0.06, 0.13]
        assert lb.paired_permutation_pvalue(diffs, n_perm=5000, seed=0) < 0.01
        assert float(sstats.wilcoxon(np.asarray(diffs), zero_method="wilcox").pvalue) < 0.01

        # Marginal Wasserstein-1
        frame = np.zeros((32, 32), dtype=np.int32)
        frame[4:8, 6:8] = 3
        frame[18:20, 9:10] = 3
        w1_ds = float(a3.compute_marginal_wasserstein1_distance(frame)["wasserstein1_distance"])
        w1_sp = float(sstats.wasserstein_distance(np.repeat(np.arange(4, 8), 2), np.arange(18, 20))) / 32.0
        assert abs(w1_ds - w1_sp) <= 1.0e-12


# ============================================================================
# 5. Graph, Spectral, Optimization, and Topological Oracles
# ============================================================================

class TestGraphSpectralOptTopologyOracles:
    def test_ppr_simplex_cobs_jssa_vs_scipy_and_networkx(self):
        rng = np.random.default_rng(5050)
        # PPR
        k_blk = torch.from_numpy(rng.standard_normal((1, 2, 16, 32)).astype(np.float32))
        s0_raw = np.abs(rng.standard_normal((1, 4, 16))).astype(np.float32) + 0.05
        s0_raw /= s0_raw.sum(axis=-1, keepdims=True)
        s0 = torch.from_numpy(s0_raw)
        ppr2 = g4.compute_topocompress_ppr_block_salience(k_blk, s0, beta=0.35, eta=0.30, steps=2).numpy()
        ppr200 = g4.compute_topocompress_ppr_block_salience(k_blk, s0, beta=0.35, eta=0.30, steps=200).numpy()
        ku = k_blk[0, 0].numpy().astype(np.float64)
        ku /= np.maximum(np.linalg.norm(ku, axis=-1, keepdims=True), 1e-6)
        w_sem = np.maximum(ku @ ku.T, 0.0)
        np.fill_diagonal(w_sem, 0.0)
        idx = np.arange(16)
        W = 0.35 * (np.abs(idx[:, None] - idx[None, :]) == 1).astype(np.float64) + 0.65 * w_sem
        P_csr = sp.csr_matrix(W / np.maximum(W.sum(axis=-1, keepdims=True), 1e-6))
        s0_v = s0[0, 0].numpy().astype(np.float64)
        v = s0_v.copy()
        for _ in range(2):
            v = 0.70 * s0_v + 0.30 * (P_csr.T @ v)
        assert float(np.max(np.abs(ppr2[0, 0] - v))) <= 1.0e-6
        pr = nx.pagerank(nx.from_numpy_array(W, create_using=nx.DiGraph), alpha=0.30, personalization={i: float(s0_v[i]) for i in range(16)}, tol=1e-12, max_iter=500, weight="weight")
        assert float(np.max(np.abs(ppr200[0, 0] - np.array([pr[i] for i in range(16)])))) <= 1.0e-6

        # Simplex-box projection
        v_in = rng.standard_normal(24)
        z_ds = g4.project_simplex_box(torch.from_numpy(v_in), lower=0.05, upper=0.75, target_sum=8.5).numpy()
        lam = float(sopt.brentq(lambda l: float(np.sum(np.clip(v_in - l, 0.05, 0.75)) - 8.5), float(v_in.min() - 1.75), float(v_in.max() + 0.95), xtol=1e-15))
        assert float(np.max(np.abs(z_ds - np.clip(v_in - lam, 0.05, 0.75)))) <= 1.0e-9

        # COBS exact SVD & JSSA eigh (spiked block avoids near-degenerate random sv[3]~sv[4])
        k_blk_c = rng.standard_normal((1, 2, 32, 64)) * 0.2
        for r_i in range(4):
            u_d = rng.standard_normal(64)
            u_d /= np.linalg.norm(u_d)
            k_blk_c[0, :, r_i * 3 : r_i * 3 + 2, :] += (3.0 - 0.5 * r_i) * u_d
        k_t = torch.from_numpy(k_blk_c.astype(np.float32))
        _, xi_s = g4.compute_cobs_block_stats(k_t, route_block=16, rank=4)
        X0 = k_t[0, 0, :16].numpy().astype(np.float64)
        X0 -= X0.mean(axis=0, keepdims=True)
        _, sv, vh = sla.svd(X0, full_matrices=False)
        xi_ref = vh[:4] * (sv[:4] / math.sqrt(16.0))[:, None]
        xi_s64 = xi_s[0, 0, 0].numpy().astype(np.float64)
        assert float(np.max(np.abs(xi_s64.T @ xi_s64 - xi_ref.T @ xi_ref))) <= 1.0e-5

        q_j = torch.from_numpy(rng.standard_normal((1, 8, 32, 64)).astype(np.float32))
        k_j = torch.from_numpy(rng.standard_normal((1, 4, 64, 64)).astype(np.float32))
        proj = compute_jssa_projection(q_j, k_j, rank=16).numpy().astype(np.float64)
        q_bar = q_j.numpy().astype(np.float64).reshape(1, 4, 2, 32, 64).mean(axis=2)[0, 0]
        k_0 = k_j.numpy().astype(np.float64)[0, 0]
        gq = q_bar.T @ q_bar; gq /= np.trace(gq)
        gk = k_0.T @ k_0; gk /= np.trace(gk)
        _, ev = sla.eigh(0.5 * (gq + gk))
        proj_ref = ev[:, -16:][:, ::-1]
        assert float(np.max(np.abs(proj[0] @ proj[0].T - proj_ref @ proj_ref.T))) <= 1.0e-5

    def test_hungarian_tarjan_betti_cc2d_petri_tik_h1(self):
        rng = np.random.default_rng(5051)
        # Hungarian forced NumPy fallback
        orig_lsa = a3._SCIPY_LINEAR_SUM_ASSIGNMENT
        try:
            a3._SCIPY_LINEAR_SUM_ASSIGNMENT = None
            for shape in ((8, 8), (5, 11), (11, 5)):
                C = rng.uniform(-10.0, 20.0, size=shape)
                r_ds, c_ds = a3.hungarian_linear_assignment(C)
                r_sp, c_sp = sopt.linear_sum_assignment(C)
                assert abs(float(C[r_ds, c_ds].sum()) - float(C[r_sp, c_sp].sum())) <= 1.0e-12
        finally:
            a3._SCIPY_LINEAR_SUM_ASSIGNMENT = orig_lsa

        # Tarjan SCC vs csgraph & networkx
        nodes = [f"n{i}" for i in range(20)]
        out_edges = {n: {} for n in nodes}
        G_nx = nx.DiGraph()
        G_nx.add_nodes_from(nodes)
        rows, cols = [], []
        for cyc in ((0, 1, 2), (5, 6, 7, 8)):
            for k_i in range(len(cyc)):
                u_i, v_i = cyc[k_i], cyc[(k_i + 1) % len(cyc)]
                out_edges[nodes[u_i]][len(out_edges[nodes[u_i]])] = nodes[v_i]
                G_nx.add_edge(nodes[u_i], nodes[v_i])
                rows.append(u_i); cols.append(v_i)
        for i in range(20):
            for _ in range(int(rng.integers(0, 3))):
                j = int(rng.integers(0, 20))
                out_edges[nodes[i]][len(out_edges[nodes[i]])] = nodes[j]
                G_nx.add_edge(nodes[i], nodes[j])
                rows.append(i); cols.append(j)
        sccs, _ = a3.compute_tarjan_scc(nodes, out_edges)
        set_ds = {frozenset(c) for c in sccs}
        assert set_ds == {frozenset(c) for c in nx.strongly_connected_components(G_nx)}
        _, lbls = csgraph.connected_components(sp.csr_matrix((np.ones(len(rows)), (rows, cols)), shape=(20, 20)), directed=True, connection="strong")
        cs_map = {}
        for i, l in enumerate(lbls):
            cs_map.setdefault(int(l), set()).add(nodes[i])
        assert set_ds == {frozenset(c) for c in cs_map.values()}

        # Betti-1 cavities & _connected_components_2d BFS fallback vs scipy.ndimage.label
        fg = np.zeros((20, 20), dtype=bool)
        fg[2:9, 2:9] = True; fg[4:7, 4:7] = False
        fg[11:18, 3:17] = True; fg[13:16, 5:8] = False; fg[13:16, 11:14] = False
        b1, m_ds = a3.compute_first_betti_cavities(fg)
        lbl_sp, nc_sp = ndi.label(np.pad(~fg, 1, mode="constant", constant_values=True))
        enc_sp = (lbl_sp[1:-1, 1:-1] > 0) & (lbl_sp[1:-1, 1:-1] != int(lbl_sp[0, 0]))
        assert b1 == nc_sp - 1 and np.array_equal(m_ds, enc_sp)

        grid = np.zeros((16, 16), dtype=np.int32)
        grid[1:4, 1:5] = 2; grid[6:10, 6:9] = 2; grid[12:15, 2:10] = 5; grid[3:6, 11:14] = 7
        orig_ndi = a3._ndi
        try:
            for conn in (4, 8):
                a3._ndi = orig_ndi; a3._CC2D_CACHE.clear()
                c_ndi = a3._connected_components_2d(grid, connectivity=conn, same_color=True, ignore_val=0)
                a3._ndi = None; a3._CC2D_CACHE.clear()
                c_bfs = a3._connected_components_2d(grid, connectivity=conn, same_color=True, ignore_val=0)
                assert {(c["color"], frozenset(zip(c["rows"].tolist(), c["cols"].tolist()))) for c in c_ndi} == {
                    (c["color"], frozenset(zip(c["rows"].tolist(), c["cols"].tolist()))) for c in c_bfs
                }
        finally:
            a3._ndi = orig_ndi; a3._CC2D_CACHE.clear()

        # Petri, TiK, H1
        B_inc = rng.integers(-2, 3, size=(8, 12)).astype(np.float64)
        B_inc[7] = B_inc[0] + B_inc[1]
        petri = a3.compute_petri_net_incidence_invariants(B_inc)
        ns_bt = sla.null_space(B_inc.T); ns_b = sla.null_space(B_inc)
        assert float(np.max(np.abs(petri["pi_p_inv"] - ns_bt @ ns_bt.T))) <= 1.0e-12
        assert float(np.max(np.abs(petri["pi_t_inv"] - ns_b @ ns_b.T))) <= 1.0e-12

        J = rng.standard_normal((12, 5))
        J[:, 4] = J[:, 0] - 2.0 * J[:, 1]
        J_pinv, P_perp = a3.compute_tik_tangent_projector(J)
        Q_col = sla.orth(J)
        assert float(np.max(np.abs(P_perp - (np.eye(12) - Q_col @ Q_col.T)))) <= 1.0e-12
        assert float(np.max(np.abs(J_pinv - sla.pinv(J)))) <= 1.0e-12

        edges = [(0, 1, 1.0), (1, 2, 2.0), (2, 0, -0.5), (2, 3, 1.5), (3, 4, 0.7), (4, 2, -1.2), (5, 6, 3.0)]
        dim_h1, harm_e = a3.compute_incremental_h1_obstruction(edges, n_nodes=7, stalk_dim=2, compute_harmonic=True)
        d0 = np.zeros((len(edges), 7), dtype=np.float64)
        w_v = np.zeros(len(edges), dtype=np.float64)
        for idx_e, (u_e, v_e, w_e) in enumerate(edges):
            d0[idx_e, u_e] = -1.0; d0[idx_e, v_e] = 1.0; w_v[idx_e] = w_e
        coker = sla.null_space(d0.T)
        assert dim_h1 == 2 * coker.shape[1]
        assert abs(harm_e - float(np.linalg.norm(coker @ (coker.T @ w_v)) / np.linalg.norm(w_v))) <= 1.0e-12


# ============================================================================
# 6. Native Rust SIMD, RNG Isolation & Receipt Integrity
# ============================================================================

_PATH_LEAK_RE = re.compile(r"(Users/|Users\\|[A-Z]:/|/home/|/content/|[A-Z]:\\\\)")


class TestNativeRustAndReceiptIntegrity:
    def test_native_rust_c_abi_parity_and_rng_isolation(self):
        require_native = os.environ.get("DARKSNAIL_REQUIRE_NATIVE", "0") == "1"
        lib = sn.find_or_build_sparse_cdylib()
        if require_native:
            assert lib is not None, "DARKSNAIL_REQUIRE_NATIVE=1 set but native library unavailable"

        expected = ctypes.sizeof(sn.CSparseRouteArena)
        assert expected == 796096
        if lib is not None:
            assert int(lib.sparse_route_arena_size()) == expected
            assert int(lib.sparse_route_arena_align()) == 64

        np.random.seed(7771)
        torch.manual_seed(7772)
        random.seed(7773)
        np0, th0, py0 = np.random.get_state(), torch.get_rng_state().clone(), random.getstate()

        res = sn.verify_sparse_native_parity()
        assert res["passed"] is True

        np1, th1, py1 = np.random.get_state(), torch.get_rng_state(), random.getstate()
        assert np0[0] == np1[0] and np.array_equal(np0[1], np1[1]) and np0[2:] == np1[2:]
        assert torch.equal(th0, th1) and py0 == py1

        # External fp64 Beltrami & Morse-MAD gate check
        rng = np.random.default_rng(6060)
        k_nope = (rng.standard_normal((1024, sn.KNOPE_DIM)).astype(np.float32) / math.sqrt(sn.KNOPE_DIM)) * 0.5
        q_tail = (rng.standard_normal((16, sn.KNOPE_DIM)).astype(np.float32) / math.sqrt(sn.KNOPE_DIM)) * 0.5
        sal_rs, mad_rs = sn.compute_knope_beltrami_salience_native(k_nope, q_tail=q_tail, lambda_qt=0.35)
        sal_py, mad_py = sn.compute_knope_beltrami_salience_py(k_nope, q_tail=q_tail, lambda_qt=0.35)
        assert float(np.max(np.abs(sal_rs - sal_py))) <= 1.0e-7
        assert abs(mad_rs - mad_py) <= 1.0e-7

        k64 = k_nope.astype(np.float64); q64 = q_tail.astype(np.float64)
        nsq64 = np.sum(k64 * k64, axis=-1); dots64 = np.sum(k64[1:] * k64[:-1], axis=-1)
        sal_fp64 = np.zeros(1024, dtype=np.float64)
        sal_fp64[1:] = np.sqrt(np.maximum(0.0, nsq64[1:] * nsq64[:-1] - dots64 * dots64))
        sal_fp64 += 0.35 * np.max(q64 @ k64.T, axis=0)
        assert float(np.max(np.abs(sal_rs.astype(np.float64) - sal_fp64))) <= 1.0e-5

        g_rs, m_rs, _, _ = sn.apply_morse_mad_gate_native(sal_rs, mad_floor=1e-6, z_threshold=0.0)
        g_py, m_py, _, _ = sn.apply_morse_mad_gate_py(sal_rs, mad_floor=1e-6, z_threshold=0.0)
        assert float(np.max(np.abs(g_rs - g_py))) <= 1.0e-6
        assert np.array_equal(m_rs, m_py)

    @pytest.mark.parametrize(
        "receipt_rel",
        [
            "results/external_oracle_parity_receipts.json",
            "results/verified_block_sparse_summary.json",
        ],
    )
    def test_receipts_unified_schema_and_zero_path_leaks(self, receipt_rel: str):
        path = _REPO_ROOT / receipt_rel
        assert path.exists(), f"Missing receipt: {receipt_rel}"
        raw_text = path.read_text(encoding="utf-8")
        leaks = _PATH_LEAK_RE.findall(raw_text)
        assert not leaks, f"Local filesystem path leak(s) found in {receipt_rel}: {leaks[:5]}"

        data = json.loads(raw_text)
        required_keys = (
            "schema_version",
            "benchmark_suite",
            "git_commit",
            "timestamp_utc",
            "execution_tier",
            "environment",
            "protocol",
            "results",
            "summary",
        )
        for key in required_keys:
            assert key in data, f"Receipt {receipt_rel} missing unified header key '{key}'"

        env = data["environment"]
        assert int(env["live_sparse_route_arena_bytes"]) == 796096
        assert int(env["live_sparse_route_arena_align"]) == 64
        assert data["summary"]["all_passed"] is True

    def test_no_synthetic_speedup_formula_in_block_sparse_benchmark(self):
        script_text = (_REPO_ROOT / "scripts" / "benchmark_block_sparse_gemma4.py").read_text(encoding="utf-8")
        assert "ideal_speedup" not in script_text
        assert "* 0.72" not in script_text
        assert "perf_counter_ns" in script_text
