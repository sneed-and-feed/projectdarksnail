# SPDX-License-Identifier: CC0-1.0
"""
Verification suite for Wave A Track 1 fast Bit-Plane LM-Head kernels & vectorized paths:
  1. Exact bit-level equivalence of uint32/int32-packed 8-nibble extraction vs.
     unpack_q_hi_interleaved across all [-8, 7] nibbles and D in {64, 128, 256, 5376}.
  2. Exact equivalence & upper-bound soundness of vectorized _compute_group_l2_norms_conservative
     vs. loop reference (zero .item() calls, strictly >= float64 true L2 norm).
  3. Exact stage1_screen_batch parity vs. per-row stage1_screen for B in {1, 4, 16, 32}
     plus strict Stage-1 q_lo non-read contract and argmax_exact / top_k_exact parity
     (including first-index ties, q_lo-only near-ties, softcap=30.0, and use_tensorcore_stage1).
  4. CPU mathematical emulation of all three new Triton kernels:
       - _bitplane_stage1_coalesced_u32_kernel
       - _bitplane_stage1_batched_tensorcore_kernel (including BF16 rounding slack soundness)
       - _bitplane_stage2_sparse_triton_kernel
  5. benchmark_decode_latency helper verification (BitPlaneQ8LMHead & RotatedBitPlaneQ8LMHead,
     confirming forward_dense_q8 is never mixed into timed decode latency).
  6. Triton kernel AST / signature / tl.constexpr / strict Stage-1 no-q_lo verification.
"""

from __future__ import annotations

import ast
import inspect
from pathlib import Path
import textwrap
from typing import Dict, List

import pytest
import torch
import torch.nn as nn

import darksnail.bitplane_lmhead as bm
from darksnail.bitplane_lmhead import (
    GEMMA4_DEFAULT_SOFTCAP,
    HAS_TRITON,
    BitPlaneQ8LMHead,
    _compute_bf16_norm_bounds,
    _compute_group_l2_norms_conservative,
    apply_logit_softcap,
    decompose_q8_5bit,
    pack_q_hi_5bit,
    pack_q_hi_nibbles,
    unpack_q_hi_5bit,
    unpack_q_hi_interleaved,
    unpack_q_hi_u32,
)
from darksnail.weight_space import RotatedBitPlaneQ8LMHead


# ============================================================================
# 1. Bit-Level Equivalence of uint32 / int32 8-Nibble Extraction
# ============================================================================


@pytest.mark.parametrize("D", [64, 128, 256, 5376])
def test_u32_nibble_extraction_bit_exact_all_nibbles_and_dims(D: int) -> None:
    """Verify int32-viewed 8-nibble bitshift extraction matches unpack_q_hi_interleaved bit-for-bit."""
    # Exhaustive sweep over all 16 signed nibble values [-8, 7] in every lane position (0..7)
    gen = torch.Generator().manual_seed(1000 + D)
    n_rows = 12
    q_hi = torch.randint(-8, 8, (n_rows, D), generator=gen, dtype=torch.int8)

    # Plant deterministic exhaustive patterns covering every nibble value at every lane 0..7
    base_pattern = torch.arange(-8, 8, dtype=torch.int8)  # all 16 values in [-8, 7]
    for shift in range(8):
        row = torch.roll(base_pattern, shifts=shift).repeat(D // 16)
        q_hi[shift] = row
    # Boundary all-min (-8 -> 0x0) and all-max (+7 -> 0xF, sets bit 31 = sign bit of int32!)
    q_hi[8].fill_(-8)
    q_hi[9].fill_(7)
    # Alternating -8/+7 to stress bit-31 sign extension in arithmetic right shift (word >> 28)
    q_hi[10, 0::2] = -8
    q_hi[10, 1::2] = 7
    q_hi[11, 0::2] = 7
    q_hi[11, 1::2] = -8

    packed = pack_q_hi_nibbles(q_hi)
    assert packed.dtype == torch.uint8
    assert packed.shape == (n_rows, D // 2)
    assert packed.shape[-1] % 4 == 0  # exact 32-bit alignment, zero padding

    unpacked_ref = unpack_q_hi_interleaved(packed)
    unpacked_u32 = unpack_q_hi_u32(packed)

    assert torch.equal(unpacked_ref, q_hi)
    assert torch.equal(unpacked_u32, q_hi)
    assert torch.equal(unpacked_u32, unpacked_ref)


# ============================================================================
# 2. Vectorized Conservative Group L2 Norms (Zero GPU Sync)
# ============================================================================


def _loop_group_l2_norms_reference(
    x_1d: torch.Tensor, group_size: int, hidden_size: int
) -> torch.Tensor:
    """Original per-group loop reference from BitPlaneQ8LMHead.stage1_screen."""
    n_groups = (hidden_size + group_size - 1) // group_size
    norms: List[torch.Tensor] = []
    for g in range(n_groups):
        c0 = g * group_size
        c1 = min(hidden_size, c0 + group_size)
        seg = x_1d[c0:c1].to(torch.float64)
        nrm = torch.sqrt((seg * seg).sum()).to(torch.float32)
        if nrm.item() > 0.0 and torch.isfinite(nrm):
            nrm = torch.nextafter(nrm, torch.tensor(float("inf"), device=nrm.device))
        norms.append(nrm)
    return torch.stack(norms, dim=0)


@pytest.mark.parametrize(
    "hidden_size,group_size",
    [
        (256, 256),
        (512, 256),
        (320, 256),  # non-multiple of group_size (partial tail group)
        (5376, 256),  # exact Gemma 4 hidden_size (21 groups)
    ],
)
def test_vectorized_group_l2_norms_exact_and_conservative(
    hidden_size: int, group_size: int
) -> None:
    """Verify _compute_group_l2_norms_conservative matches loop ref & stays >= float64 true norm."""
    gen = torch.Generator().manual_seed(4242 + hidden_size)
    x_1d = torch.randn((hidden_size,), generator=gen, dtype=torch.float32) * 3.7
    # Also test exact zero group and tiny positive group
    if hidden_size >= 512:
        x_1d[256:512] = 0.0

    ref_1d = _loop_group_l2_norms_reference(x_1d, group_size, hidden_size)
    got_1d = _compute_group_l2_norms_conservative(x_1d, group_size, hidden_size)

    assert got_1d.dtype == torch.float32
    assert got_1d.shape == ref_1d.shape
    # Bit-exact or within 1 ULP of loop reference, and STRICTLY >= true float64 L2 norm
    assert torch.allclose(got_1d, ref_1d, atol=0.0, rtol=1e-6)

    n_groups = (hidden_size + group_size - 1) // group_size
    for g in range(n_groups):
        c0 = g * group_size
        c1 = min(hidden_size, c0 + group_size)
        true_f64 = torch.linalg.vector_norm(x_1d[c0:c1].to(torch.float64), ord=2)
        assert float(got_1d[g].to(torch.float64).item()) >= float(true_f64.item())
        if float(true_f64.item()) == 0.0:
            assert float(got_1d[g].item()) == 0.0

    # Batched 2D parity vs 1D
    x_2d = torch.randn((7, hidden_size), generator=gen, dtype=torch.float32)
    x_2d[0] = x_1d
    x_2d[3] = 0.0
    got_2d = _compute_group_l2_norms_conservative(x_2d, group_size, hidden_size)
    assert got_2d.shape == (7, n_groups)
    assert torch.equal(got_2d[0], got_1d)
    assert torch.all(got_2d[3] == 0.0)
    for b in range(7):
        ref_b = _loop_group_l2_norms_reference(x_2d[b], group_size, hidden_size)
        assert torch.allclose(got_2d[b], ref_b, atol=0.0, rtol=1e-6)
        for g in range(n_groups):
            c0 = g * group_size
            c1 = min(hidden_size, c0 + group_size)
            true_f64 = torch.linalg.vector_norm(x_2d[b, c0:c1].to(torch.float64), ord=2)
            assert float(got_2d[b, g].to(torch.float64).item()) >= float(true_f64.item())


def test_stage1_screen_and_norm_helper_have_zero_item_sync_calls() -> None:
    """AST guard: neither _compute_group_l2_norms_conservative nor stage1_screen may call .item()."""
    for fn in (
        _compute_group_l2_norms_conservative,
        _compute_bf16_norm_bounds,
        BitPlaneQ8LMHead.compute_fp16_activation_slack,
        BitPlaneQ8LMHead.stage1_screen,
        BitPlaneQ8LMHead._stage1_screen_batch_impl,
        BitPlaneQ8LMHead._stage1_screen_and_ub_batch,
        BitPlaneQ8LMHead.stage1_screen_batch,
        BitPlaneQ8LMHead._stage2_exact_pairs_batch,
        BitPlaneQ8LMHead.argmax_exact,
    ):
        src = inspect.getsource(fn)
        # Dedent class methods before parsing
        tree = ast.parse(textwrap.dedent(src))
        item_calls = [
            node
            for node in ast.walk(tree)
            if isinstance(node, ast.Call)
            and isinstance(node.func, ast.Attribute)
            and node.func.attr == "item"
        ]
        assert not item_calls, f"Forbidden .item() GPU->CPU sync found in {fn.__qualname__}"

    # AST guard: argmax_exact must have ZERO Python `for` loops and ZERO `torch.unique` calls
    argmax_tree = ast.parse(textwrap.dedent(inspect.getsource(BitPlaneQ8LMHead.argmax_exact)))
    for_loops = [node for node in ast.walk(argmax_tree) if isinstance(node, ast.For)]
    assert not for_loops, "BitPlaneQ8LMHead.argmax_exact must have zero Python for-loops"
    unique_calls = [
        node
        for node in ast.walk(argmax_tree)
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Attribute)
        and node.func.attr == "unique"
    ]
    assert not unique_calls, "BitPlaneQ8LMHead.argmax_exact must not call torch.unique"


# ============================================================================
# 3. Batched stage1_screen_batch, argmax_exact, top_k_exact & Memory Contract
# ============================================================================


@pytest.mark.parametrize("B", [1, 4, 16, 32])
@pytest.mark.parametrize("bound_mode", ["v2", "v1"])
def test_stage1_screen_batch_parity_and_q_lo_isolation(B: int, bound_mode: str) -> None:
    """Verify stage1_screen_batch matches per-row stage1_screen and NEVER reads q_lo."""
    gen = torch.Generator().manual_seed(777 + B)
    V, D = 1024, 256
    lin = nn.Linear(D, V, bias=False)
    with torch.no_grad():
        lin.weight.copy_(torch.randn((V, D), generator=gen) * 0.05)

    head = BitPlaneQ8LMHead.from_linear(
        lin,
        group_size=128,
        softcap=GEMMA4_DEFAULT_SOFTCAP,
        bound_mode=bound_mode,  # type: ignore[arg-type]
        stage1_chunk_rows=384,
    )
    x_2d = torch.randn((B, D), generator=gen, dtype=torch.float32) * 1.3

    s_batch, err_batch, used_tri = head.stage1_screen_batch(x_2d, bound_mode=bound_mode)  # type: ignore[arg-type]
    assert s_batch.shape == (B, V)
    assert err_batch.shape == (B, V)
    assert isinstance(used_tri, bool)

    # Compare every row against per-row stage1_screen
    for b in range(B):
        s_row, err_row, _ = head.stage1_screen(x_2d[b], bound_mode=bound_mode)  # type: ignore[arg-type]
        if B == 1:
            assert torch.equal(s_batch[b], s_row)
            assert torch.equal(err_batch[b], err_row)
        else:
            assert torch.allclose(s_batch[b], s_row, atol=1e-5, rtol=1e-5)
            assert torch.allclose(err_batch[b], err_row, atol=1e-5, rtol=1e-5)

    # STRICT MEMORY CONTRACT: mutating q_lo in-place must produce bit-identical Stage-1 outputs
    q_lo_saved = head.q_lo.clone()
    head.q_lo.fill_(0)
    s_batch_mut, err_batch_mut, _ = head.stage1_screen_batch(x_2d, bound_mode=bound_mode)  # type: ignore[arg-type]
    head.q_lo.copy_(q_lo_saved)
    assert torch.equal(s_batch, s_batch_mut)
    assert torch.equal(err_batch, err_batch_mut)


@pytest.mark.parametrize("B", [1, 4, 16, 32])
def test_batched_argmax_and_topk_exact_parity_ties_and_softcap(B: int) -> None:
    """Verify batched argmax_exact & top_k_exact parity across B={1,4,16,32}, ties, & softcap=30."""
    gen = torch.Generator().manual_seed(2026 + B)
    V, D = 1024, 256
    q = torch.randint(-80, 80, (V, D), generator=gen, dtype=torch.int8)
    d = torch.full((V, D // 32), 0.025, dtype=torch.float16)

    # Plant an exact tie (rows 19 and 701) and a q_lo-only near-tie (rows 100 vs 888)
    win_row = torch.full((D,), 112, dtype=torch.int8)  # 16 * 7 + 0
    q[19] = win_row
    q[701] = win_row
    q[100] = torch.full((D,), 96, dtype=torch.int8)  # 16 * 6 + 0
    q[888] = torch.full((D,), 96, dtype=torch.int8)
    q[888, 7] = 97  # +1 LSB in q_lo only

    head = BitPlaneQ8LMHead.from_q8_0(
        q, d, group_size=128, softcap=GEMMA4_DEFAULT_SOFTCAP, seed_k=16
    )

    x_2d = torch.randn((B, D), generator=gen, dtype=torch.float32) * 0.6
    # Row 0 triggers exact bitwise tie between 19 and 701 -> must pick first index 19
    x_2d[0] = torch.full((D,), 0.4, dtype=torch.float32)

    dense_raw = head.forward_dense_q8(x_2d, apply_softcap=False)
    dense_cap = apply_logit_softcap(dense_raw, GEMMA4_DEFAULT_SOFTCAP)
    ref_ids = dense_raw.argmax(dim=-1)
    ref_vals = dense_cap.gather(1, ref_ids.unsqueeze(-1)).squeeze(-1)

    got_ids, got_vals, stats = head.argmax_exact(x_2d, apply_softcap=True)
    assert torch.equal(got_ids, ref_ids)
    assert int(got_ids[0].item()) == 19  # exact first-index tie-break
    assert torch.allclose(got_vals, ref_vals, atol=1e-5, rtol=1e-5)
    assert "use_tensorcore_stage1" in stats.extra
    assert stats["use_tensorcore_stage1"] is False  # CPU path

    # Exact top-5 parity including tie ordering [19, 701, ...] on row 0
    ref_sorted_vals, ref_sorted_idx = torch.sort(dense_raw, dim=-1, descending=True, stable=True)
    tk_ids, tk_vals, tk_stats = head.top_k_exact(x_2d, k=5, apply_softcap=True)
    assert torch.equal(tk_ids, ref_sorted_idx[:, :5])
    assert tk_ids[0, :2].tolist() == [19, 701]
    assert torch.allclose(
        tk_vals, apply_logit_softcap(ref_sorted_vals[:, :5], GEMMA4_DEFAULT_SOFTCAP), atol=1e-5, rtol=1e-5
    )
    assert "use_tensorcore_stage1" in tk_stats.extra


def test_stage1_screen_batch_fp16_activations_parity() -> None:
    """Verify vectorized fp16_activations slack in stage1_screen_batch matches per-row stage1_screen."""
    gen = torch.Generator().manual_seed(555)
    V, D, B = 512, 256, 8
    lin = nn.Linear(D, V, bias=False)
    with torch.no_grad():
        lin.weight.copy_(torch.randn((V, D), generator=gen) * 0.04)

    head = BitPlaneQ8LMHead.from_linear(
        lin, group_size=128, softcap=30.0, fp16_activations=True
    )
    x_2d = torch.randn((B, D), generator=gen, dtype=torch.float32) * 1.7
    s_b, e_b, _ = head.stage1_screen_batch(x_2d)
    for b in range(B):
        s_r, e_r, _ = head.stage1_screen(x_2d[b])
        assert torch.allclose(s_b[b], s_r, atol=1e-5, rtol=1e-5)
        assert torch.allclose(e_b[b], e_r, atol=1e-5, rtol=1e-5)


# ============================================================================
# 4. CPU Mathematical Emulation of the Three New Triton Kernels
# ============================================================================


def _emulate_stage1_coalesced_u32_cpu(
    head: BitPlaneQ8LMHead, x_1d: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """Exact CPU emulation of _bitplane_stage1_coalesced_u32_kernel."""
    q_hi_u32 = head.q_hi_packed.view(torch.int32)  # [V, D // 8]
    V, d_u32 = q_hi_u32.shape
    x_f32 = x_1d.to(torch.float32).contiguous()
    x_grp_norms = _compute_group_l2_norms_conservative(x_f32, head.group_size, head.hidden_size)

    dot8 = torch.zeros((V, d_u32), dtype=torch.float32)
    for nib in range(8):
        q_nib = (((q_hi_u32 >> (4 * nib)) & 0x0F) - 8).to(torch.float32)
        x_lane = x_f32[nib::8]
        dot8 = dot8 + q_nib * x_lane.unsqueeze(0)

    blk_idx = torch.arange(d_u32, dtype=torch.long) >> 2
    d_expanded = head.d[:, blk_idx].to(torch.float32)
    s_hi = 16.0 * (d_expanded * dot8).sum(dim=-1)
    err = torch.matmul(head.rho_lo.to(torch.float32), x_grp_norms)
    return s_hi, err


def _emulate_stage1_batched_tensorcore_cpu(
    head: BitPlaneQ8LMHead, x_2d: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """Exact CPU emulation of _bitplane_stage1_batched_tensorcore_kernel (BF16 MMA + slack)."""
    x_f32 = x_2d.to(torch.float32).contiguous()
    x_grp_norms = _compute_group_l2_norms_conservative(x_f32, head.group_size, head.hidden_size)
    x_hat_norm, dx_norm = _compute_bf16_norm_bounds(x_f32)

    q_hi = unpack_q_hi_interleaved(head.q_hi_packed).to(torch.float32)  # [V, D]
    blk_offs = torch.arange(head.hidden_size, dtype=torch.long) >> 5
    d_full = head.d[:, blk_offs].to(torch.float32)  # [V, D]
    w_hi_f32 = 16.0 * d_full * q_hi
    w_hi_bf16 = w_hi_f32.to(torch.bfloat16)

    dw = w_hi_f32 - w_hi_bf16.to(torch.float32)
    w_norm = torch.sqrt((w_hi_f32 * w_hi_f32).sum(dim=-1))  # [V]
    dw_norm = torch.sqrt((dw * dw).sum(dim=-1))  # [V]

    x_bf16 = x_f32.to(torch.bfloat16)
    s_hi = torch.matmul(x_bf16.to(torch.float32), w_hi_bf16.to(torch.float32).t())

    err = torch.matmul(x_grp_norms, head.rho_lo.to(torch.float32).t())
    err = err + 1.0001 * (
        dx_norm.unsqueeze(-1) * w_norm.unsqueeze(0)
        + x_hat_norm.unsqueeze(-1) * dw_norm.unsqueeze(0)
    )
    return s_hi, err


def _emulate_stage2_sparse_cpu(
    head: BitPlaneQ8LMHead, x_1d: torch.Tensor, rows: torch.Tensor
) -> torch.Tensor:
    """Exact CPU emulation of _bitplane_stage2_sparse_triton_kernel."""
    x_f32 = x_1d.to(torch.float32).contiguous()
    k_offs = torch.arange(head.hidden_size, dtype=torch.long)
    byte_offs = k_offs >> 1
    nibble_shift = ((k_offs & 1) * 4).to(torch.int32)
    blk_offs = k_offs >> 5

    out = torch.empty((rows.numel(),), dtype=torch.float32)
    for i in range(rows.numel()):
        r = int(rows[i].item())
        packed = head.q_hi_packed[r, byte_offs].to(torch.int32)
        q_hi = ((packed >> nibble_shift) & 0x0F) - 8
        q_lo = head.q_lo[r, k_offs].to(torch.int32)
        q_full = (16 * q_hi + q_lo).to(torch.float32)
        d_val = head.d[r, blk_offs].to(torch.float32)
        out[i] = (d_val * (q_full * x_f32)).sum()
    return out


def test_cpu_emulation_of_triton_stage1_u32_tensorcore_and_stage2_sparse() -> None:
    """Verify exactness & certified pruning soundness of all 3 Triton kernel algorithms on CPU."""
    gen = torch.Generator().manual_seed(31415)
    V, D, B = 512, 256, 16
    q = torch.randint(-127, 128, (V, D), generator=gen, dtype=torch.int8)
    d = (torch.rand((V, D // 32), generator=gen) * 0.04 + 0.005).to(torch.float16)
    # Plant a zero-residual row (q_lo == 0 everywhere!) to stress BF16 Tensor-Core rounding slack
    q[77] = torch.full((D,), 112, dtype=torch.int8)  # 16 * 7 + 0 -> rho_lo == 0!
    q[303] = torch.full((D,), 112, dtype=torch.int8)

    head = BitPlaneQ8LMHead.from_q8_0(q, d, group_size=128, softcap=None, seed_k=16)
    x_2d = torch.randn((B, D), generator=gen, dtype=torch.float32) * 1.1
    x_2d[0] = torch.full((D,), 0.35, dtype=torch.float32)  # drives zero-residual tie at 77 & 303
    dense_exact = head.forward_dense_q8(x_2d, apply_softcap=False)

    # 1. Emulated coalesced u32 Stage-1 kernel matches stage1_screen & certifies |exact - s_hi| <= err
    s_u32, err_u32 = _emulate_stage1_coalesced_u32_cpu(head, x_2d[1])
    s_ref, err_ref, _ = head.stage1_screen(x_2d[1])
    assert torch.allclose(s_u32, s_ref, atol=1e-4, rtol=1e-4)
    assert torch.equal(err_u32, err_ref)
    assert torch.all((dense_exact[1] - s_u32).abs() <= err_u32 + 1e-4)

    # 2. Emulated BF16 Tensor-Core Stage-1 kernel certifies |exact - s_hi_tc| <= err_tc EVERYWHERE
    #    (including row 77 and row 303 where rho_lo == 0!)
    s_tc, err_tc = _emulate_stage1_batched_tensorcore_cpu(head, x_2d)
    tc_abs_err = (dense_exact - s_tc).abs()
    assert torch.all(tc_abs_err <= err_tc + 1e-4), (
        f"BF16 Tensor-Core upper bound violated! max excess={(tc_abs_err - err_tc).max().item()}"
    )
    # Specifically verify zero-residual row 77 never gets falsely pruned
    assert float(dense_exact[0, 77].item()) <= float((s_tc[0, 77] + err_tc[0, 77] + 1e-5).item())

    # 3. Emulated fused sparse Stage-2 kernel matches _stage2_exact_rows_1d
    rows = torch.tensor([0, 17, 77, 128, 303, 511], dtype=torch.long)
    s2_emu = _emulate_stage2_sparse_cpu(head, x_2d[2], rows)
    s2_ref = head._stage2_exact_rows_1d(x_2d[2].reshape(head.n_blocks, 32), rows)
    assert torch.allclose(s2_emu, s2_ref, atol=1e-5, rtol=1e-5)


# ============================================================================
# 5. Timed Decode Benchmark Helper (Zero Dense Audit Contamination)
# ============================================================================


def test_benchmark_decode_latency_clean_and_compatible_with_rotated_head(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify benchmark_decode_latency timing telemetry and zero forward_dense_q8 calls."""
    gen = torch.Generator().manual_seed(8080)
    V, D = 512, 128
    lin = nn.Linear(D, V, bias=False)
    with torch.no_grad():
        lin.weight.copy_(torch.randn((V, D), generator=gen) * 0.05)

    head = BitPlaneQ8LMHead.from_linear(lin, group_size=64, softcap=30.0)
    rot_head = RotatedBitPlaneQ8LMHead.from_linear(lin, group_size=64, softcap=30.0)
    x = torch.randn((4, D), generator=gen, dtype=torch.float32)

    # Guard: forward_dense_q8 must NEVER be called during benchmark_decode_latency
    def _forbid_dense(*args, **kwargs):
        raise AssertionError("forward_dense_q8 must not be called during decode latency benchmark")

    monkeypatch.setattr(head, "forward_dense_q8", _forbid_dense)
    monkeypatch.setattr(rot_head, "forward_dense_q8", _forbid_dense)

    res_arg = head.benchmark_decode_latency(x, warmup=1, iters=5, mode="argmax")
    assert res_arg["batch_size"] == 4
    assert res_arg["iters"] == 5
    assert res_arg["warmup"] == 1
    assert len(res_arg["latencies_ms"]) == 5
    assert 0.0 <= res_arg["min_ms"] <= res_arg["p50_ms"] <= res_arg["p95_ms"] <= res_arg["p99_ms"] + 1e-9
    assert res_arg["tokens_per_sec"] > 0.0
    assert res_arg["use_tensorcore_stage1"] is False

    res_topk = head.benchmark_decode_latency(x, warmup=1, iters=3, mode="topk", k=5)
    assert res_topk["mode"] == "topk"
    assert len(res_topk["latencies_ms"]) == 3

    # Compatible with RotatedBitPlaneQ8LMHead via unbound call
    res_rot = BitPlaneQ8LMHead.benchmark_decode_latency(rot_head, x, warmup=1, iters=3, mode="argmax")  # type: ignore[arg-type]
    assert res_rot["batch_size"] == 4
    assert res_rot["p50_ms"] >= 0.0


# ============================================================================
# 6. Triton Kernel AST, Signature, tl.constexpr & No-q_lo Verification
# ============================================================================


def _collect_triton_kernel_asts() -> Dict[str, ast.FunctionDef]:
    """Parses darksnail/bitplane_lmhead.py and returns AST nodes for all @triton.jit kernels."""
    src_path = Path(bm.__file__).resolve()
    source = src_path.read_text(encoding="utf-8")
    # Ensure full module compiles cleanly with zero syntax errors
    compile(source, str(src_path), "exec")
    tree = ast.parse(source, filename=str(src_path))

    kernels: Dict[str, ast.FunctionDef] = {}
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef):
            for dec in node.decorator_list:
                if (
                    isinstance(dec, ast.Attribute)
                    and isinstance(dec.value, ast.Name)
                    and dec.value.id == "triton"
                    and dec.attr == "jit"
                ):
                    kernels[node.name] = node
    return kernels


def test_triton_kernels_ast_constexpr_and_stage1_no_q_lo_contract() -> None:
    """
    Validates every Triton kernel definition via AST inspection (works on CPU without Triton):
      - All 4 expected kernels exist and are decorated with @triton.jit.
      - All compile-time tile/shape constants carry valid `tl.constexpr` annotations.
      - STRICT MEMORY CONTRACT: NO Stage-1 kernel accepts or references `q_lo` / `q_lo_ptr`.
      - Stage-2 sparse kernel DOES accept `q_lo_ptr` and `rows_ptr`.
    """
    kernels = _collect_triton_kernel_asts()

    expected_stage1 = {
        "_bitplane_stage1_coalesced_u32_kernel": {
            "D_U32",
            "N_BLK",
            "N_GRP",
            "BLOCK_V",
            "BLOCK_K_U32",
            "BLOCK_G",
        },
        "_bitplane_stage1_coalesced_u32_fused_ub_kernel": {
            "D_U32",
            "N_BLK",
            "N_GRP",
            "BLOCK_V",
            "BLOCK_K_U32",
            "BLOCK_G",
        },
        "_bitplane_stage1_batched_tensorcore_kernel": {
            "D",
            "D_HALF",
            "N_BLK",
            "N_GRP",
            "BLOCK_B",
            "BLOCK_V",
            "BLOCK_K",
            "FUSED_UB",
        },
        "_bitplane_stage1_triton_kernel": {
            "D_HALF",
            "N_BLK",
            "N_GRP",
            "BLOCK_D_HALF",
        },
        "_bitplane_stage1_coalesced_u32_5bit_kernel": {
            "D_U32",
            "N_BLK",
            "N_GRP",
            "BLOCK_V",
            "BLOCK_K_U32",
            "BLOCK_G",
        },
        "_bitplane_stage1_coalesced_u32_5bit_fused_ub_kernel": {
            "D_U32",
            "N_BLK",
            "N_GRP",
            "BLOCK_V",
            "BLOCK_K_U32",
            "BLOCK_G",
        },
        "_bitplane_stage1_batched_tensorcore_5bit_kernel": {
            "D",
            "D_HALF",
            "N_BLK",
            "N_GRP",
            "BLOCK_B",
            "BLOCK_V",
            "BLOCK_K",
            "FUSED_UB",
        },
    }
    expected_stage2 = {
        "_bitplane_stage2_sparse_triton_kernel": {
            "D",
            "D_HALF",
            "N_BLK",
            "BLOCK_K",
        },
        "_bitplane_stage2_batched_sparse_triton_kernel": {
            "D",
            "D_HALF",
            "N_BLK",
            "BLOCK_K",
        },
        "_bitplane_stage2_sparse_5bit_triton_kernel": {
            "D",
            "D_HALF",
            "N_BLK",
            "BLOCK_K",
        },
        "_bitplane_stage2_batched_sparse_5bit_triton_kernel": {
            "D",
            "D_HALF",
            "N_BLK",
            "BLOCK_K",
        },
    }

    for kname, required_constexpr in {**expected_stage1, **expected_stage2}.items():
        assert kname in kernels, f"Missing @triton.jit kernel {kname}"
        fn_node = kernels[kname]
        arg_names = [a.arg for a in fn_node.args.args]

        # Check tl.constexpr annotations
        constexpr_args = set()
        for a in fn_node.args.args:
            if (
                isinstance(a.annotation, ast.Attribute)
                and isinstance(a.annotation.value, ast.Name)
                and a.annotation.value.id == "tl"
                and a.annotation.attr == "constexpr"
            ):
                constexpr_args.add(a.arg)
        assert required_constexpr.issubset(constexpr_args), (
            f"{kname} missing tl.constexpr on {required_constexpr - constexpr_args}"
        )

        # Check q_lo contract
        referenced_names = {
            n.id for n in ast.walk(fn_node) if isinstance(n, ast.Name)
        }
        if kname in expected_stage1:
            for arg in arg_names:
                assert "q_lo" not in arg, f"Stage-1 kernel {kname} illegally takes {arg}"
            assert not any("q_lo" in nm for nm in referenced_names), (
                f"Stage-1 kernel {kname} illegally references q_lo in body"
            )
        else:
            assert "q_lo_ptr" in arg_names
            assert "rows_ptr" in arg_names

    # Verify batched Tensor-Core kernels (4-bit and 5-bit) actually invoke tl.dot
    for tc_name in (
        "_bitplane_stage1_batched_tensorcore_kernel",
        "_bitplane_stage1_batched_tensorcore_5bit_kernel",
    ):
        tc_node = kernels[tc_name]
        has_tl_dot = any(
            isinstance(n, ast.Call)
            and isinstance(n.func, ast.Attribute)
            and isinstance(n.func.value, ast.Name)
            and n.func.value.id == "tl"
            and n.func.attr == "dot"
            for n in ast.walk(tc_node)
        )
        assert has_tl_dot, f"{tc_name} must call tl.dot"

    # Verify all 5 5-bit kernels explicitly accept q_hi_b4_ptr
    for k5_name in (
        "_bitplane_stage1_coalesced_u32_5bit_kernel",
        "_bitplane_stage1_coalesced_u32_5bit_fused_ub_kernel",
        "_bitplane_stage1_batched_tensorcore_5bit_kernel",
        "_bitplane_stage2_sparse_5bit_triton_kernel",
        "_bitplane_stage2_batched_sparse_5bit_triton_kernel",
    ):
        arg_names_5 = [a.arg for a in kernels[k5_name].args.args]
        assert "q_hi_b4_ptr" in arg_names_5, f"{k5_name} must accept q_hi_b4_ptr"

    # Verify fused Stage-1+UB kernels accept safety_eps and ub_out_ptr
    for kf_name in (
        "_bitplane_stage1_coalesced_u32_fused_ub_kernel",
        "_bitplane_stage1_coalesced_u32_5bit_fused_ub_kernel",
    ):
        arg_names_f = [a.arg for a in kernels[kf_name].args.args]
        assert "safety_eps" in arg_names_f, f"{kf_name} must accept safety_eps"
        assert "ub_out_ptr" in arg_names_f, f"{kf_name} must accept ub_out_ptr"

    # Verify batched Stage-2 sparse kernels accept batch_idx_ptr and rows_ptr
    for kb_name in (
        "_bitplane_stage2_batched_sparse_triton_kernel",
        "_bitplane_stage2_batched_sparse_5bit_triton_kernel",
    ):
        arg_names_b = [a.arg for a in kernels[kb_name].args.args]
        assert "batch_idx_ptr" in arg_names_b, f"{kb_name} must accept batch_idx_ptr"
        assert "rows_ptr" in arg_names_b, f"{kb_name} must accept rows_ptr"

    # When Triton IS installed, confirm all kernels compiled into JITFunction objects
    if HAS_TRITON:  # pragma: no cover - requires Triton runtime
        for kname in (*expected_stage1.keys(), *expected_stage2.keys()):
            obj = getattr(bm, kname)
            assert hasattr(obj, "fn") or callable(obj)


# ============================================================================
# 7. Lossless 5-Bit Bit-Plane Split, 4+1 Packing, Pruning Gain, Exact Parity
#    & CPU Emulation of All 3 New 5-Bit Triton Kernels
# ============================================================================


def test_decompose_q8_5bit_exhaustive_int8_lossless_and_bounds() -> None:
    """Exhaustive check over all 256 int8 values [-128..127] for decompose_q8_5bit."""
    q_all = torch.arange(-128, 128, dtype=torch.int8)
    q_hi, q_lo = decompose_q8_5bit(q_all)

    assert q_hi.dtype == torch.int8
    assert q_lo.dtype == torch.int8
    assert int(q_hi.min().item()) == -16
    assert int(q_hi.max().item()) == 15

    # Exact lossless identity: 8 * q_hi + q_lo == q for ALL int8
    recon = 8 * q_hi.to(torch.int16) + q_lo.to(torch.int16)
    assert torch.equal(recon, q_all.to(torch.int16))

    # Exact 2x residual tightening: q_lo in [-4, 3] for q in [-128, 123]
    in_tight = q_all <= 123
    assert int(q_lo[in_tight].min().item()) == -4
    assert int(q_lo[in_tight].max().item()) == 3
    # Full int8 range: q_lo in [-4, 7]
    assert int(q_lo.min().item()) == -4
    assert int(q_lo.max().item()) == 7


@pytest.mark.parametrize("D", [64, 128, 256, 5376])
def test_5bit_pack_unpack_and_u32_extraction_bit_exact_all_dims(D: int) -> None:
    """Verify 4+1-bit packing/unpacking & coalesced u32+b4 extraction across all [-16, 15] values."""
    gen = torch.Generator().manual_seed(5000 + D)
    n_rows = 14
    q_hi = torch.randint(-16, 16, (n_rows, D), generator=gen, dtype=torch.int8)

    # Plant exhaustive 32-value patterns shifted across every lane 0..7
    base_pattern = torch.arange(-16, 16, dtype=torch.int8)  # all 32 values in [-16, 15]
    for shift in range(8):
        q_hi[shift] = torch.roll(base_pattern, shifts=shift).repeat(D // 32)
    # Boundary patterns stressing bit-31 sign bits of both q_hi_packed.view(int32) and q_hi_b4
    q_hi[8].fill_(-16)   # u5=0  -> u4=0, b4=0
    q_hi[9].fill_(15)    # u5=31 -> u4=15, b4=1 (all 1s -> bit 31 = 1 in BOTH int32 words!)
    q_hi[10].fill_(-1)   # u5=15 -> u4=15, b4=0
    q_hi[11].fill_(0)    # u5=16 -> u4=0, b4=1 (all 1s in b4!)
    q_hi[12, 0::2] = -16
    q_hi[12, 1::2] = 15
    q_hi[13, 0::2] = 15
    q_hi[13, 1::2] = -16

    q_hi_packed, q_hi_b4 = pack_q_hi_5bit(q_hi)
    assert q_hi_packed.dtype == torch.uint8
    assert q_hi_packed.shape == (n_rows, D // 2)
    assert q_hi_b4.dtype == torch.int32
    assert q_hi_b4.shape == (n_rows, D // 32)

    # Standard unpack_q_hi_5bit round-trip
    unpacked = unpack_q_hi_5bit(q_hi_packed, q_hi_b4)
    assert unpacked.dtype == torch.int8
    assert torch.equal(unpacked, q_hi)

    # Coalesced u32 + b4 extraction matching _bitplane_stage1_coalesced_u32_5bit_kernel
    words = q_hi_packed.view(torch.int32)  # [n_rows, D // 8]
    d_u32 = D // 8
    k_offs = torch.arange(d_u32, dtype=torch.long)
    blk_idx = k_offs >> 2
    b4_shift = ((k_offs & 3) * 8).to(torch.int32)
    b4_byte = (q_hi_b4[:, blk_idx] >> b4_shift.unsqueeze(0)) & 0xFF

    u32_out = torch.empty((n_rows, D), dtype=torch.int8)
    for nib in range(8):
        u4_nib = (words >> (4 * nib)) & 0x0F
        b4_nib = (b4_byte >> nib) & 1
        u32_out[:, nib::8] = ((u4_nib | (b4_nib << 4)) - 16).to(torch.int8)

    assert torch.equal(u32_out, q_hi)


def test_5bit_rho_lo_halving_pruning_gain_and_stage1_nbytes() -> None:
    """Verify ~2.0x rho_lo reduction, higher Stage-1 pruning rate, and exact stage1_nbytes."""
    gen = torch.Generator().manual_seed(202605)
    V, D = 2048, 512

    # Case 1: Isotropic Gaussian weights & activations
    w_iso = torch.randn((V, D), generator=gen, dtype=torch.float32) * 0.05
    x_iso = torch.randn((16, D), generator=gen, dtype=torch.float32)
    head4 = BitPlaneQ8LMHead.from_weight(w_iso, group_size=256, softcap=30.0, hi_bits=4)
    head5 = BitPlaneQ8LMHead.from_weight(w_iso, group_size=256, softcap=30.0, hi_bits=5)

    assert head4.hi_bits == 4 and head4.q_hi_b4 is None
    assert head5.hi_bits == 5 and head5.q_hi_b4 is not None
    assert head5.q_hi_b4.shape == (V, D // 32)
    # Exact stage1_nbytes increment = V * (D // 32) * 4 = V * D // 8 bytes
    assert head5.stage1_nbytes - head4.stage1_nbytes == V * (D // 8)
    # Exact lossless dequantize_q8 parity between hi_bits=4 and hi_bits=5
    assert torch.equal(head4.dequantize_q8(), head5.dequantize_q8())

    rho4 = float(head4.rho_lo.to(torch.float32).mean().item())
    rho5 = float(head5.rho_lo.to(torch.float32).mean().item())
    ratio = rho4 / max(1e-12, rho5)
    assert 1.85 <= ratio <= 2.15, f"Expected ~2.0x rho_lo reduction, got {ratio:.3f}x"

    ids4, vals4, stats4 = head4.argmax_exact(x_iso)
    ids5, vals5, stats5 = head5.argmax_exact(x_iso)
    assert torch.equal(ids4, ids5)
    assert torch.allclose(vals4, vals5, atol=1e-5, rtol=1e-5)
    assert stats4.extra["hi_bits"] == 4
    assert stats5.extra["hi_bits"] == 5
    assert stats5.prune_rate > stats4.prune_rate, (
        f"Expected 5-bit prune_rate ({stats5.prune_rate:.4f}) > 4-bit ({stats4.prune_rate:.4f})"
    )

    # Case 2: Real-like anisotropic + outlier-channel LLM embeddings (with RotatedBitPlaneQ8LMHead)
    shared_dir = torch.randn((1, D), generator=gen, dtype=torch.float32) * 0.15
    w_real = torch.randn((V, D), generator=gen, dtype=torch.float32) * 0.04 + shared_dir
    w_real[:, 0] *= 8.0
    w_real[:, 37] *= 6.0
    x_real = torch.randn((12, D), generator=gen, dtype=torch.float32) + shared_dir * 3.0

    rec4 = RotatedBitPlaneQ8LMHead.compare_against_unrotated(
        w_real, x_real, group_size=256, hi_bits=4
    )
    rec5 = RotatedBitPlaneQ8LMHead.compare_against_unrotated(
        w_real, x_real, group_size=256, hi_bits=5
    )
    assert rec4["hi_bits"] == 4
    assert rec5["hi_bits"] == 5
    assert rec5["rotated_q8_argmax_parity"] == 1.0
    assert rec5["rotated_q8_topk_parity"] == 1.0
    rot_rho_ratio = rec4["rotated_mean_rho_lo"] / max(1e-12, rec5["rotated_mean_rho_lo"])
    assert 1.85 <= rot_rho_ratio <= 2.15, f"Expected ~2.0x rotated rho_lo drop, got {rot_rho_ratio:.3f}x"
    assert rec5["rotated_prune_rate"] > rec4["rotated_prune_rate"]


@pytest.mark.parametrize("B", [1, 4, 16])
@pytest.mark.parametrize("bound_mode", ["v2", "v1"])
def test_5bit_exact_argmax_topk_ties_softcap_and_q_lo_isolation(
    B: int, bound_mode: str, tmp_path: Path
) -> None:
    """Verify 100% exact parity, tie-breaking, softcap=30, q_lo isolation & rotated save/load for hi_bits=5."""
    gen = torch.Generator().manual_seed(9500 + B)
    V, D = 1024, 256
    q = torch.randint(-80, 80, (V, D), generator=gen, dtype=torch.int8)
    d = torch.full((V, D // 32), 0.025, dtype=torch.float16)

    # Exact tie at rows 23 & 611 (120 = 8 * 15 + 0 -> zero residual!) and q_lo-only near-tie (101 vs 777)
    win_row = torch.full((D,), 120, dtype=torch.int8)
    q[23] = win_row
    q[611] = win_row
    q[101] = torch.full((D,), 96, dtype=torch.int8)
    q[777] = torch.full((D,), 96, dtype=torch.int8)
    q[777, 13] = 97  # +1 LSB in q_lo only

    head5 = BitPlaneQ8LMHead.from_q8_0(
        q,
        d,
        group_size=128,
        softcap=GEMMA4_DEFAULT_SOFTCAP,
        seed_k=16,
        bound_mode=bound_mode,  # type: ignore[arg-type]
        hi_bits=5,
    )
    x_2d = torch.randn((B, D), generator=gen, dtype=torch.float32) * 0.6
    x_2d[0] = torch.full((D,), 0.4, dtype=torch.float32)

    # STRICT MEMORY CONTRACT: mutating q_lo in-place must yield bit-identical Stage-1 outputs
    s_b, e_b, _ = head5.stage1_screen_batch(x_2d, bound_mode=bound_mode)  # type: ignore[arg-type]
    q_lo_saved = head5.q_lo.clone()
    head5.q_lo.fill_(0)
    s_b_mut, e_b_mut, _ = head5.stage1_screen_batch(x_2d, bound_mode=bound_mode)  # type: ignore[arg-type]
    head5.q_lo.copy_(q_lo_saved)
    assert torch.equal(s_b, s_b_mut)
    assert torch.equal(e_b, e_b_mut)

    # Stage-1 batch vs per-row parity
    for b in range(B):
        s_r, e_r, _ = head5.stage1_screen(x_2d[b], bound_mode=bound_mode)  # type: ignore[arg-type]
        assert torch.allclose(s_b[b], s_r, atol=1e-5, rtol=1e-5)
        assert torch.allclose(e_b[b], e_r, atol=1e-5, rtol=1e-5)

    # Exact argmax & top-5 parity including exact first-index tie-breaking
    dense_raw = head5.forward_dense_q8(x_2d, apply_softcap=False)
    dense_cap = apply_logit_softcap(dense_raw, GEMMA4_DEFAULT_SOFTCAP)
    ref_ids = dense_raw.argmax(dim=-1)
    ref_vals = dense_cap.gather(1, ref_ids.unsqueeze(-1)).squeeze(-1)

    got_ids, got_vals, stats = head5.argmax_exact(x_2d, apply_softcap=True)
    assert torch.equal(got_ids, ref_ids)
    assert int(got_ids[0].item()) == 23
    assert torch.allclose(got_vals, ref_vals, atol=1e-5, rtol=1e-5)
    assert stats.extra["hi_bits"] == 5

    ref_sorted_vals, ref_sorted_idx = torch.sort(dense_raw, dim=-1, descending=True, stable=True)
    tk_ids, tk_vals, tk_stats = head5.top_k_exact(x_2d, k=5, apply_softcap=True)
    assert torch.equal(tk_ids, ref_sorted_idx[:, :5])
    assert tk_ids[0, :2].tolist() == [23, 611]
    assert torch.allclose(
        tk_vals,
        apply_logit_softcap(ref_sorted_vals[:, :5], GEMMA4_DEFAULT_SOFTCAP),
        atol=1e-5,
        rtol=1e-5,
    )
    assert tk_stats.extra["hi_bits"] == 5

    # RotatedBitPlaneQ8LMHead(..., hi_bits=5) parity + save_transform / load_transform round-trip
    if B == 4 and bound_mode == "v2":
        lin = nn.Linear(D, V, bias=False)
        with torch.no_grad():
            lin.weight.copy_(head5.dequantize_q8())
        rot5 = RotatedBitPlaneQ8LMHead.from_linear(
            lin, group_size=128, softcap=GEMMA4_DEFAULT_SOFTCAP, seed_k=16, hi_bits=5
        )
        assert rot5.hi_bits == 5 and rot5.head.hi_bits == 5
        rot_dense = rot5.forward_dense_q8(x_2d, apply_softcap=False)
        rot_ids, rot_vals, rot_stats = rot5.argmax_exact(x_2d, apply_softcap=True)
        assert torch.equal(rot_ids, rot_dense.argmax(dim=-1))
        assert rot_stats.extra["hi_bits"] == 5
        rot_tk_ids, _, _ = rot5.top_k_exact(x_2d, k=5, apply_softcap=True)
        rot_ref_tk = torch.sort(rot_dense, dim=-1, descending=True, stable=True).indices[:, :5]
        assert torch.equal(rot_tk_ids, rot_ref_tk)

        # Save & reload preserving hi_bits=5 from metadata
        t_path = tmp_path / "rot5_transform.safetensors"
        save_info = rot5.save_transform(t_path)
        assert save_info["metadata"]["hi_bits"] == "5"
        reloaded = RotatedBitPlaneQ8LMHead.load_transform(t_path, linear=lin)
        assert isinstance(reloaded, RotatedBitPlaneQ8LMHead)
        assert reloaded.hi_bits == 5
        rel_ids, rel_vals, _ = reloaded.argmax_exact(x_2d, apply_softcap=True)
        assert torch.equal(rel_ids, rot_ids)
        assert torch.allclose(rel_vals, rot_vals, atol=1e-5, rtol=1e-5)


def _emulate_stage1_coalesced_u32_5bit_cpu(
    head: BitPlaneQ8LMHead, x_1d: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """Exact CPU emulation of _bitplane_stage1_coalesced_u32_5bit_kernel."""
    assert head.hi_bits == 5 and head.q_hi_b4 is not None
    q_hi_u32 = head.q_hi_packed.view(torch.int32)  # [V, D // 8]
    V, d_u32 = q_hi_u32.shape
    x_f32 = x_1d.to(torch.float32).contiguous()
    x_grp_norms = _compute_group_l2_norms_conservative(x_f32, head.group_size, head.hidden_size)

    k_offs = torch.arange(d_u32, dtype=torch.long)
    blk_idx = k_offs >> 2
    b4_shift = ((k_offs & 3) * 8).to(torch.int32)
    b4_byte = (head.q_hi_b4[:, blk_idx] >> b4_shift.unsqueeze(0)) & 0xFF

    dot8 = torch.zeros((V, d_u32), dtype=torch.float32)
    for nib in range(8):
        u4_nib = (q_hi_u32 >> (4 * nib)) & 0x0F
        b4_nib = (b4_byte >> nib) & 1
        q_nib = ((u4_nib | (b4_nib << 4)) - 16).to(torch.float32)
        x_lane = x_f32[nib::8]
        dot8 = dot8 + q_nib * x_lane.unsqueeze(0)

    d_expanded = head.d[:, blk_idx].to(torch.float32)
    s_hi = 8.0 * (d_expanded * dot8).sum(dim=-1)
    err = torch.matmul(head.rho_lo.to(torch.float32), x_grp_norms)
    return s_hi, err


def _emulate_stage1_batched_tensorcore_5bit_cpu(
    head: BitPlaneQ8LMHead, x_2d: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """Exact CPU emulation of _bitplane_stage1_batched_tensorcore_5bit_kernel."""
    assert head.hi_bits == 5 and head.q_hi_b4 is not None
    x_f32 = x_2d.to(torch.float32).contiguous()
    x_grp_norms = _compute_group_l2_norms_conservative(x_f32, head.group_size, head.hidden_size)
    x_hat_norm, dx_norm = _compute_bf16_norm_bounds(x_f32)

    q_hi = unpack_q_hi_5bit(head.q_hi_packed, head.q_hi_b4).to(torch.float32)  # [V, D]
    blk_offs = torch.arange(head.hidden_size, dtype=torch.long) >> 5
    d_full = head.d[:, blk_offs].to(torch.float32)  # [V, D]
    w_hi_f32 = 8.0 * d_full * q_hi
    w_hi_bf16 = w_hi_f32.to(torch.bfloat16)

    dw = w_hi_f32 - w_hi_bf16.to(torch.float32)
    w_norm = torch.sqrt((w_hi_f32 * w_hi_f32).sum(dim=-1))
    dw_norm = torch.sqrt((dw * dw).sum(dim=-1))

    x_bf16 = x_f32.to(torch.bfloat16)
    s_hi = torch.matmul(x_bf16.to(torch.float32), w_hi_bf16.to(torch.float32).t())

    err = torch.matmul(x_grp_norms, head.rho_lo.to(torch.float32).t())
    err = err + 1.0001 * (
        dx_norm.unsqueeze(-1) * w_norm.unsqueeze(0)
        + x_hat_norm.unsqueeze(-1) * dw_norm.unsqueeze(0)
    )
    return s_hi, err


def _emulate_stage2_sparse_5bit_cpu(
    head: BitPlaneQ8LMHead, x_1d: torch.Tensor, rows: torch.Tensor
) -> torch.Tensor:
    """Exact CPU emulation of _bitplane_stage2_sparse_5bit_triton_kernel."""
    assert head.hi_bits == 5 and head.q_hi_b4 is not None
    x_f32 = x_1d.to(torch.float32).contiguous()
    k_offs = torch.arange(head.hidden_size, dtype=torch.long)
    byte_offs = k_offs >> 1
    nibble_shift = ((k_offs & 1) * 4).to(torch.int32)
    blk_offs = k_offs >> 5
    bit_offs = (k_offs & 31).to(torch.int32)

    out = torch.empty((rows.numel(),), dtype=torch.float32)
    for i in range(rows.numel()):
        r = int(rows[i].item())
        packed = head.q_hi_packed[r, byte_offs].to(torch.int32)
        u4 = (packed >> nibble_shift) & 0x0F
        b4 = (head.q_hi_b4[r, blk_offs] >> bit_offs) & 1
        q_hi = (u4 | (b4 << 4)) - 16
        q_lo = head.q_lo[r, k_offs].to(torch.int32)
        q_full = (8 * q_hi + q_lo).to(torch.float32)
        d_val = head.d[r, blk_offs].to(torch.float32)
        out[i] = (d_val * (q_full * x_f32)).sum()
    return out


def test_cpu_emulation_of_triton_5bit_stage1_u32_tensorcore_and_stage2_sparse() -> None:
    """Verify exactness & certified pruning soundness of all 3 5-bit Triton kernel algorithms on CPU."""
    gen = torch.Generator().manual_seed(51415)
    V, D, B = 512, 256, 16
    q = torch.randint(-128, 128, (V, D), generator=gen, dtype=torch.int8)
    d = (torch.rand((V, D // 32), generator=gen) * 0.04 + 0.005).to(torch.float16)
    # Plant zero-residual rows (q_lo == 0 everywhere!) to stress BF16 Tensor-Core rounding slack
    q[77] = torch.full((D,), 120, dtype=torch.int8)   # 8 * 15 + 0 -> rho_lo == 0!
    q[303] = torch.full((D,), -128, dtype=torch.int8)  # 8 * (-16) + 0 -> rho_lo == 0!

    head = BitPlaneQ8LMHead.from_q8_0(q, d, group_size=128, softcap=None, seed_k=16, hi_bits=5)
    x_2d = torch.randn((B, D), generator=gen, dtype=torch.float32) * 1.1
    x_2d[0] = torch.full((D,), 0.35, dtype=torch.float32)
    dense_exact = head.forward_dense_q8(x_2d, apply_softcap=False)

    # 1. Emulated coalesced u32 5-bit Stage-1 kernel matches stage1_screen & certifies |exact - s_hi| <= err
    s_u32, err_u32 = _emulate_stage1_coalesced_u32_5bit_cpu(head, x_2d[1])
    s_ref, err_ref, _ = head.stage1_screen(x_2d[1])
    assert torch.allclose(s_u32, s_ref, atol=1e-4, rtol=1e-4)
    assert torch.equal(err_u32, err_ref)
    assert torch.all((dense_exact[1] - s_u32).abs() <= err_u32 + 1e-4)

    # 2. Emulated BF16 Tensor-Core 5-bit Stage-1 kernel certifies |exact - s_hi_tc| <= err_tc EVERYWHERE
    s_tc, err_tc = _emulate_stage1_batched_tensorcore_5bit_cpu(head, x_2d)
    tc_abs_err = (dense_exact - s_tc).abs()
    assert torch.all(tc_abs_err <= err_tc + 1e-4), (
        f"5-bit BF16 Tensor-Core upper bound violated! max excess={(tc_abs_err - err_tc).max().item()}"
    )
    assert float(dense_exact[0, 77].item()) <= float((s_tc[0, 77] + err_tc[0, 77] + 1e-5).item())
    assert float(dense_exact[0, 303].item()) <= float((s_tc[0, 303] + err_tc[0, 303] + 1e-5).item())

    # 3. Emulated fused sparse 5-bit Stage-2 kernel matches _stage2_exact_rows_1d
    rows = torch.tensor([0, 17, 77, 128, 303, 511], dtype=torch.long)
    s2_emu = _emulate_stage2_sparse_5bit_cpu(head, x_2d[2], rows)
    s2_ref = head._stage2_exact_rows_1d(x_2d[2].reshape(head.n_blocks, 32), rows)
    assert torch.allclose(s2_emu, s2_ref, atol=1e-5, rtol=1e-5)


# ============================================================================
# 8. Pillar 1: Batched Zero-Loop Stage-2, Fused Stage-1+UB, Tie-Breaking &
#    collect_stats=False Fast Decode Path
# ============================================================================


@pytest.mark.parametrize("B", [1, 16, 64])
@pytest.mark.parametrize("hi_bits", [4, 5])
@pytest.mark.parametrize("collect_stats", [True, False])
def test_batched_argmax_exact_parity_collect_stats_modes(
    B: int, hi_bits: int, collect_stats: bool
) -> None:
    """Verify exact Q8_0 argmax parity for B in {1, 16, 64}, hi_bits in {4, 5}, collect_stats in {True, False}."""
    gen = torch.Generator().manual_seed(7000 + B * 13 + hi_bits)
    V, D = 512, 128
    lin = nn.Linear(D, V, bias=False)
    with torch.no_grad():
        lin.weight.copy_(torch.randn((V, D), generator=gen, dtype=torch.float32) * 0.06)

    head = BitPlaneQ8LMHead.from_linear(
        lin,
        group_size=64,
        softcap=GEMMA4_DEFAULT_SOFTCAP,
        seed_k=16,
        hi_bits=hi_bits,  # type: ignore[arg-type]
    )
    x_2d = torch.randn((B, D), generator=gen, dtype=torch.float32) * 0.9

    dense_raw = head.forward_dense_q8(x_2d, apply_softcap=False)
    dense_cap = apply_logit_softcap(dense_raw, GEMMA4_DEFAULT_SOFTCAP)
    ref_ids = dense_raw.argmax(dim=-1)
    ref_vals_cap = dense_cap.gather(1, ref_ids.unsqueeze(-1)).squeeze(-1)
    ref_vals_raw = dense_raw.gather(1, ref_ids.unsqueeze(-1)).squeeze(-1)

    got_ids, got_vals, stats = head.argmax_exact(
        x_2d, apply_softcap=True, collect_stats=collect_stats
    )
    assert got_ids.shape == (B,)
    assert got_vals.shape == (B,)
    assert got_ids.dtype == torch.long
    assert torch.equal(got_ids, ref_ids)
    assert torch.allclose(got_vals, ref_vals_cap, atol=1e-5, rtol=1e-5)

    # Also check apply_softcap=False parity
    got_ids_raw, got_vals_raw, _ = head.argmax_exact(
        x_2d, apply_softcap=False, collect_stats=collect_stats
    )
    assert torch.equal(got_ids_raw, ref_ids)
    assert torch.allclose(got_vals_raw, ref_vals_raw, atol=1e-5, rtol=1e-5)

    # Validate BitPlaneStats contract for both collect_stats modes
    assert stats.batch_size == B
    assert stats.vocab_size == V
    assert stats.extra["hi_bits"] == hi_bits
    assert 0.0 <= stats.prune_rate <= 1.0
    assert stats.dram_reduction_ratio > 0.0
    if collect_stats:
        assert len(stats.survivors_per_token) == B
        assert sum(stats.survivors_per_token) == stats.total_survivors
        assert all(s >= 1 for s in stats.survivors_per_token)
        s2_rows = stats.extra["stage2_eval_rows_per_token"]
        assert len(s2_rows) == B
        assert all(r >= s for r, s in zip(s2_rows, stats.survivors_per_token))
    else:
        assert stats.survivors_per_token == []
        assert stats.extra["stage2_eval_rows_per_token"] == []
        assert stats.extra.get("collect_stats") is False
        assert stats.total_survivors >= B

    # Parity between collect_stats=True and collect_stats=False + seed_k >= V edge case
    if B == 16 and collect_stats:
        ids_fast, vals_fast, stats_fast = head.argmax_exact(
            x_2d, apply_softcap=True, collect_stats=False
        )
        assert torch.equal(ids_fast, got_ids)
        assert torch.equal(vals_fast, got_vals)
        assert stats_fast.total_survivors == stats.total_survivors

        ids_all, vals_all, _ = head.argmax_exact(
            x_2d, seed_k=V, apply_softcap=True, collect_stats=False
        )
        assert torch.equal(ids_all, ref_ids)
        assert torch.allclose(vals_all, ref_vals_cap, atol=1e-5, rtol=1e-5)


@pytest.mark.parametrize("hi_bits", [4, 5])
@pytest.mark.parametrize("collect_stats", [True, False])
def test_batched_argmax_vectorized_explicit_first_index_tie_breaking(
    hi_bits: int, collect_stats: bool
) -> None:
    """
    Construct multiple vocab rows with identical weights so they tie exactly for the max logit
    across a batch of tokens; verify the vectorized scatter_reduce_ reduction picks the exact
    SMALLEST (first) vocab index for every tied batch element.
    """
    gen = torch.Generator().manual_seed(9090 + hi_bits)
    V, D, B = 512, 128, 32
    q = torch.randint(-60, 60, (V, D), generator=gen, dtype=torch.int8)
    d = torch.full((V, D // 32), 0.02, dtype=torch.float16)

    # Tie group A: identical max-positive rows at indices 7, 193, 488 -> MUST pick 7
    row_a = torch.full((D,), 112, dtype=torch.int8)
    q[7] = row_a
    q[193] = row_a
    q[488] = row_a

    # Tie group B: identical max-negative rows at indices 0, 55, 400 -> MUST pick 0 on negative x
    row_b = torch.full((D,), -112, dtype=torch.int8)
    q[0] = row_b
    q[55] = row_b
    q[400] = row_b

    # Tie group C: identical alternating rows at indices 120 and 301 -> MUST pick 120
    row_c = torch.where(
        (torch.arange(D) % 2) == 0,
        torch.full((D,), 119, dtype=torch.int8),
        torch.full((D,), -119, dtype=torch.int8),
    )
    q[120] = row_c
    q[301] = row_c

    head = BitPlaneQ8LMHead.from_q8_0(
        q,
        d,
        group_size=64,
        softcap=GEMMA4_DEFAULT_SOFTCAP,
        seed_k=16,
        hi_bits=hi_bits,  # type: ignore[arg-type]
    )

    x_2d = torch.randn((B, D), generator=gen, dtype=torch.float32) * 0.5
    # Trigger Tie Group A on rows 0, 5, 17
    x_2d[0] = torch.full((D,), 0.4, dtype=torch.float32)
    x_2d[5] = torch.full((D,), 0.75, dtype=torch.float32)
    x_2d[17] = torch.full((D,), 0.25, dtype=torch.float32)
    # Trigger Tie Group B on rows 2, 19
    x_2d[2] = torch.full((D,), -0.6, dtype=torch.float32)
    x_2d[19] = torch.full((D,), -0.35, dtype=torch.float32)
    # Trigger Tie Group C on rows 9, 31
    x_alt = torch.where(
        (torch.arange(D) % 2) == 0,
        torch.full((D,), 0.5, dtype=torch.float32),
        torch.full((D,), -0.5, dtype=torch.float32),
    )
    x_2d[9] = x_alt
    x_2d[31] = x_alt * 1.4

    dense_raw = head.forward_dense_q8(x_2d, apply_softcap=False)
    ref_ids = dense_raw.argmax(dim=-1)
    assert ref_ids[[0, 5, 17]].tolist() == [7, 7, 7]
    assert ref_ids[[2, 19]].tolist() == [0, 0]
    assert ref_ids[[9, 31]].tolist() == [120, 120]

    got_ids, got_vals, _ = head.argmax_exact(
        x_2d, apply_softcap=False, collect_stats=collect_stats
    )
    assert torch.equal(got_ids, ref_ids)
    assert got_ids[[0, 5, 17]].tolist() == [7, 7, 7]
    assert got_ids[[2, 19]].tolist() == [0, 0]
    assert got_ids[[9, 31]].tolist() == [120, 120]
    ref_vals = dense_raw.gather(1, ref_ids.unsqueeze(-1)).squeeze(-1)
    assert torch.allclose(got_vals, ref_vals, atol=1e-5, rtol=1e-5)


@pytest.mark.parametrize("hi_bits", [4, 5])
def test_stage2_exact_pairs_batch_and_fused_ub_cpu_emulation(hi_bits: int) -> None:
    """
    Verify:
      1. _stage2_exact_pairs_batch matches dense Q8_0 across arbitrary (b, r) pairs (including
         chunked execution and empty inputs),
      2. CPU mathematical emulation of _bitplane_stage1_coalesced_u32[_5bit]_fused_ub_kernel
         matches _stage1_screen_and_ub_batch and strictly upper-bounds exact Q8_0 logits.
    """
    gen = torch.Generator().manual_seed(6060 + hi_bits)
    V, D, B = 256, 128, 6
    q = torch.randint(-127, 128, (V, D), generator=gen, dtype=torch.int8)
    d = (torch.rand((V, D // 32), generator=gen) * 0.04 + 0.005).to(torch.float16)
    # Include zero-residual rows to stress exactness of fused UB margin
    q[11] = torch.full((D,), 112 if hi_bits == 4 else 120, dtype=torch.int8)
    q[200] = torch.full((D,), -128, dtype=torch.int8)

    head = BitPlaneQ8LMHead.from_q8_0(
        q,
        d,
        group_size=64,
        softcap=None,
        seed_k=8,
        stage1_chunk_rows=7,  # force multi-chunk path in _stage2_exact_pairs_batch
        hi_bits=hi_bits,  # type: ignore[arg-type]
    )
    x_2d = torch.randn((B, D), generator=gen, dtype=torch.float32) * 1.2
    dense_exact = head.forward_dense_q8(x_2d, apply_softcap=False)

    # 1. _stage2_exact_pairs_batch exactness (non-empty & empty)
    batch_idx = torch.tensor([0, 0, 1, 2, 2, 3, 4, 5, 5, 1, 0], dtype=torch.int32)
    row_idx = torch.tensor([0, 11, 200, 11, 255, 73, 42, 0, 199, 11, 200], dtype=torch.int32)
    x_blk_3d = x_2d.reshape(B, head.n_blocks, 32)
    got_pairs = head._stage2_exact_pairs_batch(x_blk_3d, batch_idx, row_idx)
    ref_pairs = dense_exact[batch_idx.to(torch.long), row_idx.to(torch.long)]
    assert got_pairs.shape == (row_idx.numel(),)
    assert torch.allclose(got_pairs, ref_pairs, atol=1e-5, rtol=1e-5)

    # 2D [B, D] input accepted as well
    got_pairs_2d = head._stage2_exact_pairs_batch(x_2d, batch_idx, row_idx)
    assert torch.equal(got_pairs_2d, got_pairs)

    # Empty pairs
    empty_out = head._stage2_exact_pairs_batch(
        x_blk_3d,
        torch.empty((0,), dtype=torch.int32),
        torch.empty((0,), dtype=torch.int32),
    )
    assert empty_out.shape == (0,)

    # 2. Fused Stage-1 + UB CPU emulation matches _stage1_screen_and_ub_batch & never prunes exact
    s_hi_batch, ub_batch, _, _ = head._stage1_screen_and_ub_batch(x_2d)
    for b in range(B):
        if hi_bits == 4:
            s_emu, err_emu = _emulate_stage1_coalesced_u32_cpu(head, x_2d[b])
        else:
            s_emu, err_emu = _emulate_stage1_coalesced_u32_5bit_cpu(head, x_2d[b])
        margin_emu = head.safety_eps + 1e-5 * (s_emu.abs() + err_emu)
        ub_emu = s_emu + err_emu + margin_emu
        assert torch.allclose(s_emu, s_hi_batch[b], atol=1e-4, rtol=1e-4)
        assert torch.allclose(ub_emu, ub_batch[b], atol=1e-4, rtol=1e-4)
        assert torch.all(ub_emu >= dense_exact[b]), (
            f"Fused UB pruned true logit! min slack={(ub_emu - dense_exact[b]).min().item()}"
        )


def test_benchmark_decode_latency_uses_collect_stats_false_in_timed_loop(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify benchmark_decode_latency runs timed iters with collect_stats=False + 1 untimed True pass."""
    gen = torch.Generator().manual_seed(4141)
    V, D = 256, 128
    lin = nn.Linear(D, V, bias=False)
    with torch.no_grad():
        lin.weight.copy_(torch.randn((V, D), generator=gen) * 0.05)

    head = BitPlaneQ8LMHead.from_linear(lin, group_size=64, softcap=30.0, hi_bits=5)
    x = torch.randn((8, D), generator=gen, dtype=torch.float32)

    recorded_flags: List[bool] = []
    orig_argmax = head.argmax_exact

    def _spy_argmax(
        inp: torch.Tensor,
        *,
        seed_k=None,
        bound_mode=None,
        apply_softcap: bool = True,
        collect_stats: bool = True,
    ):
        recorded_flags.append(bool(collect_stats))
        return orig_argmax(
            inp,
            seed_k=seed_k,
            bound_mode=bound_mode,
            apply_softcap=apply_softcap,
            collect_stats=collect_stats,
        )

    monkeypatch.setattr(head, "argmax_exact", _spy_argmax)
    res = head.benchmark_decode_latency(x, warmup=2, iters=4, mode="argmax")

    # 2 warmup (False) + 4 timed iters (False) + 1 untimed stats pass (True)
    assert recorded_flags == [False, False, False, False, False, False, True]
    assert res["hi_bits"] == 5
    assert 0.0 <= res["prune_rate"] <= 1.0
    assert res["survivors"] >= 1
    assert res["dram_reduction_ratio"] > 0.0
