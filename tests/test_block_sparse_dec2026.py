"""
Comprehensive Unit & Parity Test Suite for Dec-2026 Kernel & Native Arena Upgrades.

Covers:
1. bfloat16 / float16 / float32 physical block-sparse prefill parity (Triton guard + CPU/PyTorch fallback).
2. MAX_S = 16384 (MAX_NB = 128) Rust SIMD SparseRouteArena bounds, < 1 MB 64-byte alignment, and 100% parity.
3. Active 3-point Discrete Morse strict extremum + MAD floor gate (0 residual on monotone ramps/steps).
4. HiLS causal landmark block (strict causality, dense identity, interior multi-hop continuity).
5. JSSA low-rank joint subspace projection (Stiefel orthonormality, rank <= 64, gather-free GQA block selection).
6. CVSA closed-loop LSE coverage monitor (monotonic coverage recovery and dense error reduction).
7. CertKV 1-slot evicted-tail mean residual compensation (exact convex identity and diffuse-tail error reduction).
8. KVFetch +1 sequential next-block prefetch hook & callback.
"""

from __future__ import annotations

import inspect
import math
from pathlib import Path
import sys
from typing import List

import numpy as np
import pytest
import torch
import torch.nn.functional as F

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from darksnail._sparse_native import (
    CSparseRouteArena,
    KNOPE_DIM,
    MAX_H,
    MAX_NB,
    MAX_RB,
    MAX_S,
    apply_darksnail_block_bridge_native,
    apply_darksnail_block_bridge_py,
    apply_morse_mad_gate_native,
    apply_morse_mad_gate_py,
    compute_knope_beltrami_salience_native,
    compute_knope_beltrami_salience_py,
    find_or_build_sparse_cdylib,
    verify_sparse_native_parity,
)
from ultrametric.block_list import (
    build_block_lists,
    masked_reference_attention,
    token_mask_from_blocks,
)
from ultrametric.block_sparse_kernel import (
    BlockLists,
    _fuse_hils_causal_landmarks,
    block_sparse_gemma4_prefill,
    build_jssa_block_sketches,
    compute_causal_budget,
    compute_hils_causal_landmarks,
    compute_jssa_projection,
    span_shielded_gemma4_decode,
    update_jssa_block_sketches_incremental,
)


def _block_mask_from_lists(bl: BlockLists, nb: int) -> torch.Tensor:
    B, H, _ = bl.counts.shape
    bm = torch.zeros((B, H, nb, nb), dtype=torch.bool, device=bl.lists.device)
    for b in range(B):
        for h in range(H):
            for qb in range(nb):
                cnt = int(bl.counts[b, h, qb].item())
                if cnt > 0:
                    bm[b, h, qb, bl.lists[b, h, qb, :cnt].long()] = True
    return bm


def _reference_prefill_with_hils(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    bl: BlockLists,
    route_block: int,
    sm_scale: float,
    is_causal: bool = True,
) -> torch.Tensor:
    """Explicit token-by-token reference for unified routed + strictly antecedent unrouted HiLS landmarks."""
    B, H, S, D = q.shape
    if k.shape[1] != H:
        k = k.repeat_interleave(H // k.shape[1], dim=1)
    if v.shape[1] != H:
        v = v.repeat_interleave(H // v.shape[1], dim=1)
    NB = (S + route_block - 1) // route_block
    k_lm, v_lm = compute_hils_causal_landmarks(k, v, route_block=route_block)
    bm = _block_mask_from_lists(bl, NB)
    tok_mask = token_mask_from_blocks(bm, route_block=route_block, seq_len=S, is_causal=is_causal)

    out = torch.empty((B, H, S, D), dtype=torch.float32, device=q.device)
    for t in range(S):
        qb = t // route_block
        qt = q[:, :, t : t + 1, :].float()  # (B, H, 1, D)
        scores_tok = torch.matmul(qt, k.float().transpose(-2, -1)) * sm_scale
        scores_tok = scores_tok.masked_fill(~tok_mask[:, :, t : t + 1, :], float("-inf"))

        scores_lm = torch.matmul(qt, k_lm.transpose(-2, -1)) * sm_scale
        kb_idx = torch.arange(NB, device=q.device).view(1, 1, 1, NB)
        lm_ok = (kb_idx < qb) if is_causal else (kb_idx != qb)
        lm_ok = lm_ok & (~bm[:, :, qb : qb + 1, :])
        scores_lm = scores_lm.masked_fill(~lm_ok, float("-inf"))

        all_scores = torch.cat([scores_tok, scores_lm], dim=-1)
        all_v = torch.cat([v.float(), v_lm], dim=-2)
        w = F.softmax(all_scores, dim=-1).nan_to_num(0.0)
        out[:, :, t : t + 1, :] = torch.matmul(w, all_v)
    return out.to(q.dtype)


# ==============================================================================
# 1. bfloat16 / float16 / float32 Prefill Parity
# ==============================================================================


class TestBFloat16PrefillParity:
    def test_triton_guard_accepts_bfloat16_and_float16(self):
        src = inspect.getsource(block_sparse_gemma4_prefill)
        assert "torch.bfloat16" in src, "block_sparse_gemma4_prefill must allow torch.bfloat16 on Triton path"
        assert "torch.float16" in src, "block_sparse_gemma4_prefill must allow torch.float16 on Triton path"

    @pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16, torch.float16])
    @pytest.mark.parametrize("seq_len", [256, 300])
    def test_prefill_parity_across_dtypes(self, dtype: torch.dtype, seq_len: int):
        torch.manual_seed(20261201 + seq_len)
        B, H_q, H_kv, D, RB, r = 1, 8, 4, 64, 64, 3
        NB = (seq_len + RB - 1) // RB
        scale = 1.0 / math.sqrt(D)

        q = torch.randn(B, H_q, seq_len, D, dtype=dtype)
        k = torch.randn(B, H_kv, seq_len, D, dtype=dtype)
        v = torch.randn(B, H_kv, seq_len, D, dtype=dtype)

        block_route = torch.randint(0, 2, (B, H_kv, NB, r), dtype=torch.int32)
        bl_kv = build_block_lists(block_route, r, is_causal=True, sink_block=True, local_blocks=1, arity=2)
        G = H_q // H_kv
        bl_q = BlockLists(
            bl_kv.lists.repeat_interleave(G, dim=1),
            bl_kv.counts.repeat_interleave(G, dim=1),
            bl_kv.max_count,
        )

        out_sparse = block_sparse_gemma4_prefill(
            q, k, v, bl_q, route_block=RB, is_causal=True, sm_scale=scale
        )
        assert out_sparse.dtype == dtype
        assert out_sparse.shape == q.shape
        assert torch.isfinite(out_sparse).all()

        bm = _block_mask_from_lists(bl_q, NB)
        tok_mask = token_mask_from_blocks(bm, route_block=RB, seq_len=seq_len, is_causal=True)
        ref = masked_reference_attention(
            q.float(),
            k.repeat_interleave(G, dim=1).float(),
            v.repeat_interleave(G, dim=1).float(),
            tok_mask,
            sm_scale=scale,
        ).to(dtype)

        tol = 1e-5 if dtype == torch.float32 else 1e-2
        max_err = float((out_sparse.float() - ref.float()).abs().max().item())
        assert max_err <= tol, f"Prefill parity failed for {dtype}, S={seq_len}: max_err={max_err:.3e}"


# ==============================================================================
# 2. MAX_S = 16384 Arena Bounds & Native Parity
# ==============================================================================


class TestRustArenaMaxS16384:
    def test_arena_constants_and_size_alignment(self):
        import ctypes

        assert MAX_NB == 128
        assert MAX_RB == 128
        assert MAX_S == 16384
        assert MAX_H == 8

        py_size = ctypes.sizeof(CSparseRouteArena)
        assert py_size < 1_048_576, f"Arena size {py_size} exceeds 1 MB"
        assert py_size % 64 == 0, f"Arena size {py_size} not 64-byte multiple"

        lib = find_or_build_sparse_cdylib()
        if lib is not None:
            rs_size = int(lib.sparse_route_arena_size())
            rs_align = int(lib.sparse_route_arena_align())
            assert rs_size == py_size, f"Rust size {rs_size} != Python ctypes size {py_size}"
            assert rs_align == 64

    def test_verify_sparse_native_parity_passes(self):
        res = verify_sparse_native_parity()
        assert res["passed"] is True
        assert res["salience_max_err"] <= 1e-7
        assert res["mad_residual"] == 0.0
        assert res["lists_match_pct"] == 100.0
        assert res["arena_size_bytes"] < 1_048_576
        assert res["arena_align"] == 64

    def test_full_16384_block_bridge_native_and_bounds(self):
        B, H, RB, NB, S, max_count, local_blocks = 1, 2, 128, 128, 16384, 32, 1
        torch.manual_seed(777)

        lists_init = torch.zeros((B, H, NB, max_count), dtype=torch.int32)
        counts_init = torch.zeros((B, H, NB), dtype=torch.int32)
        for h_i in range(H):
            for qb in range(NB):
                lists_init[0, h_i, qb, 0] = 0
                cnt = 1
                int_end = max(0, qb - local_blocks)
                if qb > local_blocks + 2 and qb < NB - 2:
                    lists_init[0, h_i, qb, cnt] = 2
                    cnt += 1
                for loc in range(int_end, qb + 1):
                    if loc != 0:
                        lists_init[0, h_i, qb, cnt] = loc
                        cnt += 1
                counts_init[0, h_i, qb] = cnt

        sal = torch.randn((B, H, S), dtype=torch.float32) * 0.2
        sal[:, :, 15 * RB + 19] = 25.0  # Clear needle in block 15

        bl_py = apply_darksnail_block_bridge_py(
            lists_init, counts_init, max_count=max_count, RB=RB, S=S,
            local_blocks=local_blocks, token_salience=sal, bridge_k=4,
        )
        bl_rs = apply_darksnail_block_bridge_native(
            lists_init, counts_init, max_count=max_count, RB=RB, S=S,
            local_blocks=local_blocks, token_salience=sal, bridge_k=4,
            fallback_on_bounds=False,
        )

        assert torch.equal(bl_py.counts, bl_rs.counts)
        assert torch.equal(bl_py.lists, bl_rs.lists)
        assert int(bl_rs.counts.sum().item()) == int(counts_init.sum().item())

        pairs_before, _ = compute_causal_budget(counts_init, seq_len=S, route_block=RB)
        pairs_after, _ = compute_causal_budget(bl_rs.counts, seq_len=S, route_block=RB)
        assert bool((pairs_after <= pairs_before).all().item())

        # Verify needle block 15 was bridged into final query block NB - 1
        for h_i in range(H):
            cnt_last = int(bl_rs.counts[0, h_i, NB - 1].item())
            active_last = bl_rs.lists[0, h_i, NB - 1, :cnt_last].tolist()
            assert 15 in active_last

        # Verify NB = 129 exceeds MAX_NB = 128 cleanly
        oob_nb = MAX_NB + 1
        t_counts = torch.full((1, 1, oob_nb), 4, dtype=torch.int32)
        t_lists = torch.zeros((1, 1, oob_nb, 16), dtype=torch.int32)
        t_sal = torch.randn((1, 1, oob_nb * RB), dtype=torch.float32)
        with pytest.raises(ValueError):
            apply_darksnail_block_bridge_native(
                t_lists, t_counts, max_count=16, RB=RB, S=oob_nb * RB,
                local_blocks=1, token_salience=t_sal, fallback_on_bounds=False,
            )


# ==============================================================================
# 3. Active 3-Point Discrete Morse + MAD Gate
# ==============================================================================


class TestMorseMadGate:
    def test_monotone_ramps_and_steps_have_zero_gated_output_and_zero_mad(self):
        S = 2048
        ramps = [
            np.linspace(0.0, 100.0, S, dtype=np.float32),
            np.linspace(100.0, -50.0, S, dtype=np.float32),
            np.concatenate([np.zeros(S // 2, dtype=np.float32), np.full(S // 2, 12.0, dtype=np.float32)]),
            np.full(S, 3.14, dtype=np.float32),
        ]
        for sig in ramps:
            g_py, m_py, med_py, mad_py = apply_morse_mad_gate_py(sig, mad_floor=1e-6, z_threshold=0.0)
            g_rs, m_rs, med_rs, mad_rs = apply_morse_mad_gate_native(sig, mad_floor=1e-6, z_threshold=0.0)

            assert np.all(g_py == 0.0), "Monotone ramp/step must yield identically 0.0 gated output (Python)"
            assert np.all(g_rs == 0.0), "Monotone ramp/step must yield identically 0.0 gated output (Rust)"
            assert np.all(m_py == 0) and np.all(m_rs == 0)
            assert abs(mad_py - mad_rs) == 0.0
            assert abs(med_py - med_rs) == 0.0

            # Gated output itself has 0 MAD
            _, _, _, gated_mad = apply_morse_mad_gate_native(g_rs, mad_floor=1e-6, z_threshold=0.0)
            assert gated_mad == 0.0

    def test_isolated_spike_uses_active_mad_floor_and_matches_rust_py(self):
        S = 1024
        sig = np.full(S, 2.0, dtype=np.float32)
        sig[417] = 9.5
        floor = 0.25

        g_py, m_py, med_py, mad_py = apply_morse_mad_gate_py(sig, mad_floor=floor, z_threshold=0.0)
        g_rs, m_rs, med_rs, mad_rs = apply_morse_mad_gate_native(sig, mad_floor=floor, z_threshold=0.0)

        assert mad_py == 0.0 and mad_rs == 0.0
        assert med_py == 2.0 and med_rs == 2.0
        assert np.array_equal(m_py, m_rs)
        assert int(m_rs.sum()) == 1 and m_rs[417] == 1
        expected_z = (9.5 - 2.0) / floor  # 30.0
        assert abs(float(g_rs[417]) - expected_z) <= 1e-5
        assert float(np.max(np.abs(g_py - g_rs))) <= 1e-6

    def test_beltrami_salience_with_morse_gate_parity(self):
        rng = np.random.default_rng(12345)
        S = 1024
        # Smoothly repeating background + single abrupt needle vector at t = 512
        base_vec = rng.standard_normal(KNOPE_DIM).astype(np.float32)
        base_vec /= np.linalg.norm(base_vec)
        k_nope = np.tile(base_vec, (S, 1)) + rng.standard_normal((S, KNOPE_DIM)).astype(np.float32) * 1e-3
        needle = rng.standard_normal(KNOPE_DIM).astype(np.float32)
        needle = needle - np.dot(needle, base_vec) * base_vec
        needle /= np.linalg.norm(needle)
        k_nope[512] = needle * 3.0

        q_tail = (needle[None, :] * 2.0).astype(np.float32)
        sal_py, mad_py = compute_knope_beltrami_salience_py(
            k_nope, q_tail=q_tail, lambda_qt=0.35, morse_gate=True, mad_floor=1e-5, z_threshold=2.0
        )
        sal_rs, mad_rs = compute_knope_beltrami_salience_native(
            k_nope, q_tail=q_tail, lambda_qt=0.35, morse_gate=True, mad_floor=1e-5, z_threshold=2.0
        )
        assert abs(mad_py - mad_rs) <= 1e-5
        assert float(np.max(np.abs(sal_py - sal_rs))) <= 1e-1 * max(1.0, float(np.max(sal_py)))
        assert int(np.argmax(sal_rs)) == 512
        assert int(np.argmax(sal_py)) == 512
        assert sal_rs[512] > 10.0


# ==============================================================================
# 4. HiLS Causal Landmark Block
# ==============================================================================


class TestHiLSCausalLandmarks:
    def test_hils_matches_explicit_reference_and_dense_identity(self):
        torch.manual_seed(42)
        B, H_q, H_kv, S, D, RB = 1, 4, 2, 320, 64, 64
        NB = (S + RB - 1) // RB  # 5 blocks
        scale = 1.0 / math.sqrt(D)

        q = torch.randn(B, H_q, S, D, dtype=torch.float32)
        k = torch.randn(B, H_kv, S, D, dtype=torch.float32)
        v = torch.randn(B, H_kv, S, D, dtype=torch.float32)

        # Sparse lists: each qb attends only to sink 0 and self qb (leaves interior blocks unrouted!)
        lists = torch.zeros((B, H_q, NB, 2), dtype=torch.int32)
        counts = torch.zeros((B, H_q, NB), dtype=torch.int32)
        for qb in range(NB):
            lists[:, :, qb, 0] = 0
            if qb == 0:
                counts[:, :, qb] = 1
            else:
                lists[:, :, qb, 1] = qb
                counts[:, :, qb] = 2
        bl_sparse = BlockLists(lists, counts, 2)

        out_hils = block_sparse_gemma4_prefill(
            q, k, v, bl_sparse, route_block=RB, is_causal=True, sm_scale=scale,
            enable_hils_landmark=True,
        )
        ref_hils = _reference_prefill_with_hils(q, k, v, bl_sparse, route_block=RB, sm_scale=scale)
        err = float((out_hils - ref_hils).abs().max().item())
        assert err <= 1e-5, f"HiLS prefill mismatch vs explicit reference: max_err={err:.3e}"

        # bfloat16 HiLS parity
        out_bf16 = block_sparse_gemma4_prefill(
            q.bfloat16(), k.bfloat16(), v.bfloat16(), bl_sparse,
            route_block=RB, is_causal=True, sm_scale=scale, enable_hils_landmark=True,
        )
        assert out_bf16.dtype == torch.bfloat16
        assert float((out_bf16.float() - ref_hils).abs().max().item()) <= 2e-2

        # Dense block_lists -> zero unrouted antecedent blocks -> exact dense identity!
        dense_lists = torch.zeros((B, H_q, NB, NB), dtype=torch.int32)
        dense_counts = torch.zeros((B, H_q, NB), dtype=torch.int32)
        for qb in range(NB):
            dense_lists[:, :, qb, : qb + 1] = torch.arange(qb + 1, dtype=torch.int32)
            dense_counts[:, :, qb] = qb + 1
        bl_dense = BlockLists(dense_lists, dense_counts, NB)

        out_dense_hils = block_sparse_gemma4_prefill(
            q, k, v, bl_dense, route_block=RB, is_causal=True, sm_scale=scale,
            enable_hils_landmark=True,
        )
        out_dense_plain = block_sparse_gemma4_prefill(
            q, k, v, bl_dense, route_block=RB, is_causal=True, sm_scale=scale,
            enable_hils_landmark=False,
        )
        assert float((out_dense_hils - out_dense_plain).abs().max().item()) <= 1e-6

    def test_hils_strict_causality_and_interior_multihop_recovery(self):
        torch.manual_seed(99)
        B, H, S, D, RB = 1, 2, 320, 64, 64
        NB = 5
        scale = 1.0 / math.sqrt(D)

        q = torch.randn(B, H, S, D) * 0.1
        k = torch.randn(B, H, S, D) * 0.1
        v = torch.zeros(B, H, S, D)

        # Plant a strong semantic signal in interior block 1 (tokens 64..127)
        key_dir = F.normalize(torch.randn(D), dim=-1)
        val_dir = F.normalize(torch.randn(D), dim=-1) * 5.0
        k[:, :, RB : 2 * RB, :] = key_dir * 4.0
        v[:, :, RB : 2 * RB, :] = val_dir
        # Interior query in block 3 (tokens 192..255) queries key_dir, but block 1 is unrouted!
        q[:, :, 3 * RB : 4 * RB, :] = key_dir * 4.0

        lists = torch.zeros((B, H, NB, 2), dtype=torch.int32)
        counts = torch.zeros((B, H, NB), dtype=torch.int32)
        for qb in range(NB):
            lists[:, :, qb, 0] = 0
            counts[:, :, qb] = 1 if qb == 0 else 2
            if qb > 0:
                lists[:, :, qb, 1] = qb
        bl = BlockLists(lists, counts, 2)

        out_no_hils = block_sparse_gemma4_prefill(
            q, k, v, bl, route_block=RB, is_causal=True, sm_scale=scale, enable_hils_landmark=False
        )
        out_hils = block_sparse_gemma4_prefill(
            q, k, v, bl, route_block=RB, is_causal=True, sm_scale=scale, enable_hils_landmark=True
        )

        # Without HiLS, block 3 cannot see block 1 at all -> output norm ~0
        assert float(out_no_hils[:, :, 3 * RB : 4 * RB, :].abs().max().item()) < 1e-6
        # With HiLS, block 3 retrieves block 1's landmark -> closely aligns with val_dir
        cos_sim = F.cosine_similarity(
            out_hils[0, 0, 3 * RB : 4 * RB, :].mean(dim=0, keepdim=True),
            val_dir.unsqueeze(0),
        ).item()
        assert cos_sim > 0.99, f"HiLS failed interior multi-hop recovery: cos_sim={cos_sim:.4f}"

        # Strict causality: perturbing block 4 must NOT change blocks 0..3
        k_pert = k.clone()
        v_pert = v.clone()
        k_pert[:, :, 4 * RB :, :] += 10.0
        v_pert[:, :, 4 * RB :, :] += 10.0
        out_hils_pert = block_sparse_gemma4_prefill(
            q, k_pert, v_pert, bl, route_block=RB, is_causal=True, sm_scale=scale, enable_hils_landmark=True
        )
        assert float((out_hils[:, :, : 4 * RB, :] - out_hils_pert[:, :, : 4 * RB, :]).abs().max().item()) == 0.0


# ==============================================================================
# 5, 6, 7, 8. JSSA, CVSA, CertKV, KVFetch Decode Controls
# ==============================================================================


class TestDecodePrimitivesDec2026:
    def test_jssa_projection_stiefel_and_block_selection(self):
        torch.manual_seed(2026)
        B, H_q, H_kv, L_kv, D, RB = 1, 8, 2, 512, 128, 64
        scale = 1.0 / math.sqrt(D)

        k_cache = torch.randn(B, H_kv, L_kv, D) * 0.1
        v_cache = torch.randn(B, H_kv, L_kv, D) * 0.1

        # Plant a strong matching block at block 4 (tokens 256..319)
        target_dir = F.normalize(torch.randn(D), dim=-1)
        target_val = F.normalize(torch.randn(D), dim=-1) * 4.0
        k_cache[:, :, 4 * RB : 5 * RB, :] = target_dir * 8.0
        v_cache[:, :, 4 * RB : 5 * RB, :] = target_val

        q = target_dir.view(1, 1, 1, D).expand(B, H_q, 1, D).clone() * 8.0

        # Check rank clamping <= 64 and Stiefel orthonormality
        proj = compute_jssa_projection(q, k_cache, rank=96)
        assert proj.shape == (H_kv, D, 64)
        gram = torch.matmul(proj.transpose(-2, -1), proj)
        eye = torch.eye(64).unsqueeze(0).expand(H_kv, 64, 64)
        assert float((gram - eye).abs().max().item()) <= 1e-5

        k_sketch, proj_used = build_jssa_block_sketches(k_cache, proj=proj, route_block=RB, rank=64)
        assert k_sketch.shape == (B, H_kv, L_kv // RB, 64)

        out_jssa, stats = span_shielded_gemma4_decode(
            q, k_cache, v_cache,
            local_window=16, sink_block=True, route_block=RB, sm_scale=scale,
            enable_jssa=True, jssa_rank=64, jssa_top_k=2,
            jssa_proj=proj_used, jssa_k_sketch=k_sketch,
            return_stats=True,
        )
        # Dense reference
        k_rep = k_cache.repeat_interleave(H_q // H_kv, dim=1)
        v_rep = v_cache.repeat_interleave(H_q // H_kv, dim=1)
        w_ref = F.softmax(torch.matmul(q, k_rep.transpose(-2, -1)) * scale, dim=-1)
        out_dense = torch.matmul(w_ref, v_rep)

        err_jssa = float((out_jssa - out_dense).abs().max().item())
        assert err_jssa < 5e-2, f"JSSA decode missed planted block: err={err_jssa:.3e}"
        assert stats["active_tokens_mean"] < L_kv

    def test_cvsa_coverage_recovery_expands_blocks_and_reduces_error(self):
        torch.manual_seed(314)
        B, H_q, H_kv, L_kv, D, RB = 1, 4, 2, 512, 64, 64  # 8 blocks
        scale = 1.0 / math.sqrt(D)

        k_cache = torch.randn(B, H_kv, L_kv, D) * 0.1
        v_cache = torch.randn(B, H_kv, L_kv, D) * 0.1

        # Plant two strong interior blocks (blocks 3 and 5) outside sink (0) and local_window (last 16)
        dir_a = F.normalize(torch.randn(D), dim=-1)
        k_cache[:, :, 3 * RB : 4 * RB, :] = dir_a * 6.5
        v_cache[:, :, 3 * RB : 4 * RB, :] = 2.0
        k_cache[:, :, 5 * RB : 6 * RB, :] = dir_a * 6.0
        v_cache[:, :, 5 * RB : 6 * RB, :] = -1.5

        q = dir_a.view(1, 1, 1, D).expand(B, H_q, 1, D).clone() * 6.5

        # Dense reference
        k_rep = k_cache.repeat_interleave(H_q // H_kv, dim=1)
        v_rep = v_cache.repeat_interleave(H_q // H_kv, dim=1)
        out_dense = torch.matmul(
            F.softmax(torch.matmul(q, k_rep.transpose(-2, -1)) * scale, dim=-1), v_rep
        )

        out_no_cvsa = span_shielded_gemma4_decode(
            q, k_cache, v_cache, local_window=16, sink_block=True, route_block=RB, sm_scale=scale
        )
        out_cvsa, stats = span_shielded_gemma4_decode(
            q, k_cache, v_cache, local_window=16, sink_block=True, route_block=RB, sm_scale=scale,
            enable_cvsa=True, cvsa_threshold=0.90, cvsa_expand_blocks=2, cvsa_max_rounds=2,
            return_stats=True,
        )

        assert float(stats["coverage_initial"].max().item()) < 0.90
        assert stats["cvsa_expanded_heads"] == B * H_q
        assert stats["cvsa_rounds"] >= 1
        assert bool((stats["coverage_final"] > stats["coverage_initial"]).all().item())
        assert float(stats["coverage_final"].min().item()) >= 0.90

        err_no_cvsa = float(torch.linalg.norm(out_no_cvsa - out_dense).item())
        err_cvsa = float(torch.linalg.norm(out_cvsa - out_dense).item())
        assert err_cvsa < err_no_cvsa * 0.1, (
            f"CVSA failed to reduce dense error: no_cvsa={err_no_cvsa:.4f}, cvsa={err_cvsa:.4f}"
        )

    def test_certkv_evicted_tail_compensation_reduces_error_and_obeys_identity(self):
        torch.manual_seed(2718)
        B, H_q, H_kv, L_kv, D, RB = 1, 4, 2, 512, 64, 64
        scale = 1.0 / math.sqrt(D)

        # Uniform zero-centered keys across all blocks -> diffuse attention mass across whole context
        k_cache = torch.randn(B, H_kv, L_kv, D) * 0.02
        # Sink + local have value 0.0, while evicted interior blocks have diffuse mean value +3.0
        v_cache = torch.full((B, H_kv, L_kv, D), 3.0)
        v_cache[:, :, :RB, :] = 0.0
        v_cache[:, :, -16:, :] = 0.0

        q = torch.randn(B, H_q, 1, D) * 0.02

        k_rep = k_cache.repeat_interleave(H_q // H_kv, dim=1)
        v_rep = v_cache.repeat_interleave(H_q // H_kv, dim=1)
        out_dense = torch.matmul(
            F.softmax(torch.matmul(q, k_rep.transpose(-2, -1)) * scale, dim=-1), v_rep
        )

        out_plain = span_shielded_gemma4_decode(
            q, k_cache, v_cache, local_window=16, sink_block=True, route_block=RB, sm_scale=scale
        )
        out_certkv, stats = span_shielded_gemma4_decode(
            q, k_cache, v_cache, local_window=16, sink_block=True, route_block=RB, sm_scale=scale,
            enable_certkv=True, return_stats=True,
        )

        assert stats["certkv_tail_weight_mean"] > 0.5
        err_plain = float(torch.linalg.norm(out_plain - out_dense).item())
        err_certkv = float(torch.linalg.norm(out_certkv - out_dense).item())
        assert err_certkv < err_plain * 0.05, (
            f"CertKV failed to compensate diffuse evicted tail: plain={err_plain:.4f}, certkv={err_certkv:.4f}"
        )

        # Verify exact CertKV convex identity with explicit v_tail_mean
        explicit_tail = torch.full((B, H_kv, 1, D), 3.0)
        out_certkv_exp = span_shielded_gemma4_decode(
            q, k_cache, v_cache, local_window=16, sink_block=True, route_block=RB, sm_scale=scale,
            enable_certkv=True, v_tail_mean=explicit_tail,
        )
        assert float((out_certkv - out_certkv_exp).abs().max().item()) <= 1e-5

        # When all tokens are active, CertKV matches dense identically
        out_full = span_shielded_gemma4_decode(
            q, k_cache, v_cache, local_window=L_kv, sink_block=True, route_block=RB, sm_scale=scale,
            enable_certkv=True,
        )
        assert float((out_full - out_dense).abs().max().item()) <= 1e-5

    def test_kvfetch_sequential_next_block_prefetch_hook(self):
        torch.manual_seed(9001)
        B, H_q, H_kv, L_kv, D, RB = 1, 4, 2, 512, 64, 64  # 8 blocks
        scale = 1.0 / math.sqrt(D)

        k_cache = torch.randn(B, H_kv, L_kv, D) * 0.05
        v_cache = torch.zeros(B, H_kv, L_kv, D)

        # Block 2 peaks on query direction; sequential continuation lives in block 3 (b* + 1)
        dir_peak = F.normalize(torch.randn(D), dim=-1)
        k_cache[:, :, 2 * RB : 3 * RB, :] = dir_peak * 6.0
        k_cache[:, :, 3 * RB : 4 * RB, :] = dir_peak * 5.0
        v_cache[:, :, 2 * RB : 3 * RB, :] = 1.0
        v_cache[:, :, 3 * RB : 4 * RB, :] = 5.0

        q = dir_peak.view(1, 1, 1, D).expand(B, H_q, 1, D).clone() * 6.0

        captured: List[torch.Tensor] = []
        out_fetch, stats = span_shielded_gemma4_decode(
            q, k_cache, v_cache,
            local_window=16, sink_block=True, route_block=RB, sm_scale=scale,
            enable_jssa=True, jssa_rank=32, jssa_top_k=1,
            enable_kvfetch=True, kvfetch_callback=captured.append,
            return_stats=True,
        )

        assert len(captured) == 1
        assert stats["prefetched_blocks"] is not None
        assert torch.equal(captured[0], stats["prefetched_blocks"])
        assert bool((stats["prefetched_blocks"] == 3).all().item()), (
            f"Expected KVFetch to prefetch block 3 (2+1), got {stats['prefetched_blocks']}"
        )

        # Without KVFetch (jssa_top_k=1 only picks block 2 -> output ~1.0); with KVFetch block 3 is also active -> output > 1.3
        out_no_fetch = span_shielded_gemma4_decode(
            q, k_cache, v_cache,
            local_window=16, sink_block=True, route_block=RB, sm_scale=scale,
            enable_jssa=True, jssa_rank=32, jssa_top_k=1,
            enable_kvfetch=False,
        )
        assert float(out_fetch.mean().item()) > float(out_no_fetch.mean().item()) + 0.3

        # Passing prefetched blocks into a subsequent decode step activates block 3 directly
        out_step2 = span_shielded_gemma4_decode(
            q, k_cache, v_cache,
            local_window=16, sink_block=True, route_block=RB, sm_scale=scale,
            kvfetch_prefetch_blocks=stats["prefetched_blocks"],
        )
        assert float(out_step2.mean().item()) > 4.0


# ==============================================================================
# 9. Dec-2026 Kernel-Opt: Vectorized HiLS, Block-Direct Decode & O(1) Incremental JSSA
# ==============================================================================


class TestKernelOptParityAndIncrementalDecode:
    def test_vectorized_hils_fusion_exact_parity_and_no_qb_loop(self):
        import ast

        # Verify per-block Python `for qb` loop and `.item()` syncs were eliminated from _fuse_hils_causal_landmarks
        src = inspect.getsource(_fuse_hils_causal_landmarks)
        tree = ast.parse(src)
        for node in ast.walk(tree):
            if isinstance(node, ast.For):
                target_id = getattr(node.target, "id", "")
                assert target_id != "qb", "_fuse_hils_causal_landmarks must not loop per query block `qb`"
            if isinstance(node, ast.Attribute):
                assert node.attr != "item", "_fuse_hils_causal_landmarks must be GPU->CPU sync-free"

        torch.manual_seed(20261203)
        B, H_q, H_kv, S, D, RB = 1, 8, 2, 300, 64, 64  # partial tail block (44 tokens)
        NB = (S + RB - 1) // RB
        scale = 1.0 / math.sqrt(D)
        q = torch.randn(B, H_q, S, D, dtype=torch.float32)
        k = torch.randn(B, H_kv, S, D, dtype=torch.float32)
        v = torch.randn(B, H_kv, S, D, dtype=torch.float32)

        block_route = torch.randint(0, 2, (B, H_kv, NB, 3), dtype=torch.int32)
        bl_kv = build_block_lists(block_route, 3, is_causal=True, sink_block=True, local_blocks=1, arity=2)
        G = H_q // H_kv
        bl_q = BlockLists(
            bl_kv.lists.repeat_interleave(G, dim=1),
            bl_kv.counts.repeat_interleave(G, dim=1),
            bl_kv.max_count,
        )

        for is_causal in (True, False):
            out_vec = block_sparse_gemma4_prefill(
                q, k, v, bl_q, route_block=RB, is_causal=is_causal, sm_scale=scale,
                enable_hils_landmark=True,
            )
            ref = _reference_prefill_with_hils(
                q, k, v, bl_q, route_block=RB, sm_scale=scale, is_causal=is_causal,
            )
            max_err = float((out_vec - ref).abs().max().item())
            assert max_err <= 1e-5, f"Vectorized HiLS mismatch (is_causal={is_causal}): max_err={max_err:.3e}"

    def test_block_direct_decode_matches_token_mask_path_exactly(self):
        torch.manual_seed(20261204)
        B, H_q, H_kv, L_kv, D, RB = 1, 8, 2, 540, 64, 64  # NB = 9 (partial tail block = 28)
        NB = (L_kv + RB - 1) // RB
        G = H_q // H_kv
        scale = 1.0 / math.sqrt(D)

        q = torch.randn(B, H_q, 1, D)
        k_cache = torch.randn(B, H_kv, L_kv, D)
        v_cache = torch.randn(B, H_kv, L_kv, D)
        proj = compute_jssa_projection(q, k_cache, rank=32)
        k_sk, proj = build_jssa_block_sketches(k_cache, proj=proj, route_block=RB, rank=32)
        v_tail = v_cache.float().mean(dim=-2)

        blk_br_kv = torch.randint(0, 8, (B, H_kv, NB), dtype=torch.long)
        tok_br_q = blk_br_kv.repeat_interleave(G, dim=1).repeat_interleave(RB, dim=-1)[:, :, :L_kv]
        # Per-Q-head shield tokens including intentional duplicates & overlap with sink/local
        sh_tokens = torch.randint(0, L_kv, (B, H_q, 24), dtype=torch.long)
        sh_tokens[:, :, 0] = 5  # inside sink block 0
        sh_tokens[:, :, 1] = L_kv - 3  # inside local window
        sh_tokens[:, :, 2] = sh_tokens[:, :, 3]  # duplicate entry

        out_blk, st_blk = span_shielded_gemma4_decode(
            q, k_cache, v_cache,
            block_branch_id=blk_br_kv,
            shield_tokens=sh_tokens,
            local_window=16, sink_block=True, route_block=RB, sm_scale=scale,
            enable_jssa=True, jssa_rank=32, jssa_top_k=2, jssa_proj=proj, jssa_k_sketch=k_sk,
            enable_cvsa=True, cvsa_threshold=0.95, cvsa_expand_blocks=2, cvsa_max_rounds=2,
            enable_certkv=True, v_tail_mean=v_tail,
            enable_kvfetch=True,
            return_stats=True,
        )
        out_tok, st_tok = span_shielded_gemma4_decode(
            q, k_cache, v_cache,
            branch_id=tok_br_q,
            shield_tokens=sh_tokens,
            local_window=16, sink_block=True, route_block=RB, sm_scale=scale,
            enable_jssa=True, jssa_rank=32, jssa_top_k=2, jssa_proj=proj, jssa_k_sketch=k_sk,
            enable_cvsa=True, cvsa_threshold=0.95, cvsa_expand_blocks=2, cvsa_max_rounds=2,
            enable_certkv=True, v_tail_mean=v_tail,
            enable_kvfetch=True,
            return_stats=True,
        )

        max_err = float((out_blk - out_tok).abs().max().item())
        assert max_err <= 1e-5, f"Block-direct decode mismatch vs token-mask path: max_err={max_err:.3e}"
        assert abs(st_blk["active_tokens_mean"] - st_tok["active_tokens_mean"]) < 1e-6
        assert float((st_blk["coverage_initial"] - st_tok["coverage_initial"]).abs().max().item()) <= 1e-5
        assert float((st_blk["coverage_final"] - st_tok["coverage_final"]).abs().max().item()) <= 1e-5

    def test_jssa_incremental_sketch_exact_parity_across_block_boundary(self):
        torch.manual_seed(20261205)
        B, H_kv, S0, D, RB, rank = 1, 4, 253, 64, 128, 32  # 3 tokens before 256 boundary
        k_full = torch.randn(B, H_kv, S0 + 10, D)
        k_pref = k_full[:, :, :S0, :]
        proj = compute_jssa_projection(k_pref, k_pref, rank=rank)
        k_sk, proj = build_jssa_block_sketches(k_pref, proj=proj, route_block=RB, rank=rank)
        rem = S0 % RB
        tail_sum = k_pref[:, :, -rem:, :].float().sum(dim=2) if rem > 0 else None
        cur_len = S0

        for step in range(10):
            k_step = k_full[:, :, S0 + step : S0 + step + 1, :]
            k_sk, tail_sum, cur_len = update_jssa_block_sketches_incremental(
                k_sk, proj, k_step, prev_len=cur_len, tail_sum=tail_sum, route_block=RB
            )
            ref_sk, _ = build_jssa_block_sketches(
                k_full[:, :, :cur_len, :], proj=proj, route_block=RB, rank=rank
            )
            assert k_sk.shape == ref_sk.shape
            err = float((k_sk - ref_sk).abs().max().item())
            assert err <= 1e-5, f"Incremental JSSA sketch drifted at L={cur_len}: err={err:.3e}"
        assert cur_len == S0 + 10 and k_sk.shape[2] == 3  # Crossed 256 -> NB=3!
