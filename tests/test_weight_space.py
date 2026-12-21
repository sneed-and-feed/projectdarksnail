# SPDX-License-Identifier: CC0-1.0
"""
CPU unit and invariant tests for darksnail.weight_space:
  1. BlockHadamardOrthogonalTransform (D=128, D=256, Gemma 4 D=5376)
  2. RotatedBitPlaneQ8LMHead (exact parity, first-index ties, softcap=30.0,
     anisotropic/outlier-channel pruning jump, PCA cone split, delta-only .safetensors)
  3. fold_orthogonal_steering_into_linear & fold_cone_debias_into_linear
     (expm/cayley parity, cone debias parity, reversibility, Gemma 4 K=V guard)
"""

from __future__ import annotations

from pathlib import Path

import pytest
import torch
import torch.nn as nn

from darksnail.bitplane_lmhead import (
    BitPlaneQ8LMHead,
    GEMMA4_DEFAULT_SOFTCAP,
    apply_logit_softcap,
    quantize_q8_0,
)
from darksnail.hooks import AllButTheTopGramHook, SphericalLieSteeringHook
from darksnail.weight_space import (
    BlockHadamardOrthogonalTransform,
    RotatedBitPlaneQ8LMHead,
    build_so_rotation_matrix,
    fold_cone_debias_into_linear,
    fold_orthogonal_steering_into_linear,
)


# ============================================================================
# 1. BlockHadamardOrthogonalTransform
# ============================================================================


@pytest.mark.parametrize("dim,expected_blk", [(128, 128), (256, 256), (5376, 256)])
def test_block_hadamard_orthogonality_invertibility_and_dot_preservation(
    dim: int, expected_blk: int
) -> None:
    tf = BlockHadamardOrthogonalTransform(dim=dim, max_block_size=256, seed=20260404, permute=True)
    assert tf.block_size == expected_blk
    assert tf.serialized_nbytes < 50_000

    cert = tf.verify_orthogonality(tol=1e-5, num_probes=16)
    assert cert["passed"], f"Orthogonality check failed for D={dim}: {cert}"
    assert cert["frobenius_error"] <= 1e-5
    assert cert["roundtrip_max_error"] <= 1e-5

    # Inner-product preservation on random activations and weights
    gen = torch.Generator().manual_seed(1234 + dim)
    x = torch.randn((8, dim), generator=gen, dtype=torch.float32) / (dim**0.5)
    w = torch.randn((32, dim), generator=gen, dtype=torch.float32) / (dim**0.5)

    x_rot = tf(x)
    w_rot = tf.transform_weight(w)

    # Round-trip inverse check
    assert (tf.inverse(x_rot) - x).abs().max().item() <= 1e-5
    assert (tf.inverse_transform_weight(w_rot) - w).abs().max().item() <= 1e-5

    # Exact inner products: (W Q^T)(Q x) == W x
    logits_orig = torch.matmul(x, w.t())
    logits_rot = torch.matmul(x_rot, w_rot.t())
    assert (logits_rot - logits_orig).abs().max().item() <= 1e-5

    # Dense matrix Q agreement for moderate dimensions
    if dim <= 256:
        q_mat = tf.as_dense_matrix(dtype=torch.float32)
        gram_err = torch.linalg.norm(q_mat.t() @ q_mat - torch.eye(dim), ord="fro").item()
        assert gram_err <= 1e-5
        assert (x_rot - x @ q_mat.t()).abs().max().item() <= 1e-5
        assert (w_rot - w @ q_mat.t()).abs().max().item() <= 1e-5


def test_block_hadamard_custom_block_size_and_no_permute() -> None:
    tf128 = BlockHadamardOrthogonalTransform(dim=5376, max_block_size=128, permute=False)
    assert tf128.block_size == 128
    assert tf128.perm is None
    assert tf128.serialized_nbytes == 5376  # int8 signs only

    cert = tf128.verify_orthogonality(tol=1e-5, num_probes=8)
    assert cert["passed"]
    assert cert["roundtrip_max_error"] <= 1e-5


# ============================================================================
# 2. RotatedBitPlaneQ8LMHead
# ============================================================================


@pytest.mark.parametrize("transform_mode", ["block_hadamard", "dense_qr", "mean_only"])
@pytest.mark.parametrize("pca_rank", [0, 4])
def test_rotated_bitplane_exact_argmax_and_topk_parity(
    transform_mode: str, pca_rank: int
) -> None:
    gen = torch.Generator().manual_seed(42)
    V, D, B = 512, 128, 6
    W = torch.randn((V, D), generator=gen, dtype=torch.float32) * 0.25
    # Add realistic shared mean drift + dominant cone direction
    mu = torch.randn((D,), generator=gen, dtype=torch.float32) * 1.5
    W = W + mu.unsqueeze(0)
    x = torch.randn((B, D), generator=gen, dtype=torch.float32) * 0.8

    lin = nn.Linear(D, V, bias=False)
    with torch.no_grad():
        lin.weight.copy_(W)
    w_before = lin.weight.detach().clone()

    head = RotatedBitPlaneQ8LMHead.from_linear(
        lin,
        transform_mode=transform_mode,  # type: ignore[arg-type]
        mean_center=True,
        pca_rank=pca_rank,
        softcap=GEMMA4_DEFAULT_SOFTCAP,
        group_size=64,
        seed_k=16,
    )

    # Tied weight table MUST NEVER be mutated
    assert torch.equal(lin.weight, w_before)

    dense_q8 = head.forward_dense_q8(x, apply_softcap=True)
    dense_argmax = torch.argmax(dense_q8, dim=-1)
    dense_top5_vals, dense_top5_idx = torch.sort(dense_q8, dim=-1, descending=True, stable=True)
    dense_top5_vals = dense_top5_vals[:, :5]
    dense_top5_idx = dense_top5_idx[:, :5]

    ids, vals, stats = head.argmax_exact(x, apply_softcap=True)
    tk_ids, tk_vals, tk_stats = head.top_k_exact(x, k=5, apply_softcap=True)

    # 100% exact parity against rotated dense Q8_0 logits
    assert torch.equal(ids, dense_argmax)
    assert (vals - dense_q8.gather(1, ids.unsqueeze(-1)).squeeze(-1)).abs().max().item() <= 1e-5
    assert torch.equal(tk_ids, dense_top5_idx)
    assert (tk_vals - dense_top5_vals).abs().max().item() <= 1e-5

    # Telemetry fields populated cleanly
    assert stats["transform_mode"] == transform_mode
    assert stats["mean_centered"] is True
    assert stats["pca_rank"] == pca_rank
    assert stats["transform_bytes"] > 0
    assert tk_stats["transform_mode"] == transform_mode

    # High parity against exact FP32 dense logits
    fp32_logits = apply_logit_softcap(torch.matmul(x, W.t()), GEMMA4_DEFAULT_SOFTCAP)
    fp32_argmax = torch.argmax(fp32_logits, dim=-1)
    assert (ids == fp32_argmax).float().mean().item() >= 0.80


def test_rotated_bitplane_exact_first_index_tie_breaking() -> None:
    gen = torch.Generator().manual_seed(77)
    V, D = 256, 128
    W = torch.randn((V, D), generator=gen, dtype=torch.float32) * 0.1
    # Create an exact 3-way tie at rows 11, 57, and 203 with dominating positive alignment
    x = torch.randn((D,), generator=gen, dtype=torch.float32)
    x = x / x.norm()
    winner_row = 3.0 * x
    W[11] = winner_row
    W[57] = winner_row
    W[203] = winner_row

    for pca_rank in (0, 2):
        head = RotatedBitPlaneQ8LMHead.from_weight(
            W,
            transform_mode="block_hadamard",
            mean_center=True,
            pca_rank=pca_rank,
            softcap=GEMMA4_DEFAULT_SOFTCAP,
            group_size=64,
            seed_k=8,
        )
        tok_id, tok_val, _ = head.argmax_exact(x, apply_softcap=True)
        tk_ids, tk_vals, _ = head.top_k_exact(x, k=4, apply_softcap=True)

        assert int(tok_id.item()) == 11
        assert tk_ids[:3].tolist() == [11, 57, 203]
        assert abs(float(tok_val.item()) - float(tk_vals[0].item())) <= 1e-6


def test_anisotropic_outlier_gemma4_like_pruning_gain() -> None:
    """
    Synthetic Gemma-4-like anisotropic + outlier-channel vocabulary head:
    proves RotatedBitPlaneQ8LMHead dramatically boosts Stage-1 pruning rate and tightens
    rho_lo relative to unrotated BitPlaneQ8LMHead while keeping 100% exact Q8 parity.
    """
    gen = torch.Generator().manual_seed(2026)
    V, D, B = 2048, 512, 8

    # Base semantic vocabulary rows (unit-scale embeddings)
    W_sem = torch.randn((V, D), generator=gen, dtype=torch.float32) * (1.0 / (D**0.5))
    # Strong shared anisotropic centroid across all tokens with heavy outlier channels
    # (mimicking real LLM tied embeddings where shared mean + outlier dims blow up Q8_0 scales)
    shared_mu = torch.randn((D,), generator=gen, dtype=torch.float32) * 0.08
    outlier_cols = torch.arange(0, D, 32)
    shared_mu[outlier_cols] = torch.randn((outlier_cols.numel(),), generator=gen, dtype=torch.float32) * 3.5

    # Also add moderate row-varying outlier energy on those same channels
    W = W_sem + shared_mu.unsqueeze(0)
    W[:, outlier_cols] += torch.randn((V, outlier_cols.numel()), generator=gen, dtype=torch.float32) * 0.35

    # Realistic hidden-state queries aligned with distinct target vocabulary rows
    x = torch.randn((B, D), generator=gen, dtype=torch.float32) * (0.15 / (D**0.5))
    for b in range(B):
        target = W_sem[b * 17]
        x[b] = x[b] + 2.5 * target / (target.norm() + 1e-6)

    report = RotatedBitPlaneQ8LMHead.compare_against_unrotated(
        W,
        x,
        k=5,
        transform_mode="block_hadamard",
        mean_center=True,
        pca_rank=0,
        group_size=256,
        softcap=GEMMA4_DEFAULT_SOFTCAP,
        seed_k=32,
    )

    assert report["rotated_q8_argmax_parity"] == 1.0
    assert report["rotated_q8_topk_parity"] == 1.0
    assert report["rotated_max_logit_err_vs_q8"] <= 1e-4
    # Significant Stage-1 pruning jump & tighter rho_lo
    assert report["rotated_prune_rate"] > report["unrotated_prune_rate"] + 0.30, (
        f"Expected major Stage-1 pruning gain, got {report}"
    )
    assert report["rotated_prune_rate"] >= 0.80, f"Expected high rotated prune rate, got {report}"
    assert report["rho_lo_reduction_ratio"] > 3.0, (
        f"Expected strong rho_lo tightening, got {report}"
    )

    # Also verify PCA-split mode maintains 100% exact Q8 parity and high pruning
    report_pca = RotatedBitPlaneQ8LMHead.compare_against_unrotated(
        W,
        x,
        k=5,
        transform_mode="block_hadamard",
        mean_center=True,
        pca_rank=2,
        group_size=256,
        softcap=GEMMA4_DEFAULT_SOFTCAP,
        seed_k=32,
    )
    assert report_pca["rotated_q8_argmax_parity"] == 1.0
    assert report_pca["rotated_q8_topk_parity"] == 1.0
    assert report_pca["rotated_prune_rate"] >= 0.80


def test_gemma4_dim_5376_safetensors_roundtrip_and_tiny_footprint(tmp_path: Path) -> None:
    """
    Tests exact Gemma 4 hidden size D = 5376:
    - delta-only .safetensors file is < 50 KB (no base weights saved!),
    - load_transform round-trip reproduces bit-exact argmax and top-k outputs.
    """
    gen = torch.Generator().manual_seed(909)
    V, D = 128, 5376
    W = torch.randn((V, D), generator=gen, dtype=torch.float32) * 0.05
    x = torch.randn((3, D), generator=gen, dtype=torch.float32) * 0.5

    head = RotatedBitPlaneQ8LMHead.from_weight(
        W,
        transform_mode="block_hadamard",
        mean_center=True,
        pca_rank=0,
        max_block_size=256,
        permute=True,
        group_size=256,
        softcap=GEMMA4_DEFAULT_SOFTCAP,
        seed_k=16,
    )
    assert head.block_transform is not None
    assert head.block_transform.block_size == 256
    assert head.transform_bytes < 50_000

    tf_path = tmp_path / "gemma4_5376_transform.safetensors"
    receipt = head.save_transform(tf_path)
    assert tf_path.exists()
    # row_mean (21.5 KB) + signs (5.4 KB) + perm (21.5 KB) + header < 50 KB!
    assert receipt["file_bytes"] < 50_000
    assert set(receipt["tensor_keys"]) == {"perm", "row_mean", "signs"}
    for forbidden in ("q_hi_packed", "q_lo", "d", "rho_lo"):
        assert forbidden not in receipt["tensor_keys"]

    # Inspect-only load_transform
    bundle = RotatedBitPlaneQ8LMHead.load_transform(tf_path)
    assert isinstance(bundle, dict)
    assert bundle["transform_mode"] == "block_hadamard"
    assert bundle["mean_centered"] is True
    assert bundle["pca_rank"] == 0

    # Full reconstruction load_transform
    reloaded = RotatedBitPlaneQ8LMHead.load_transform(tf_path, weight=W)
    assert isinstance(reloaded, RotatedBitPlaneQ8LMHead)

    ids_orig, vals_orig, _ = head.argmax_exact(x)
    ids_rel, vals_rel, _ = reloaded.argmax_exact(x)
    assert torch.equal(ids_orig, ids_rel)
    assert torch.equal(vals_orig, vals_rel)

    tk_ids_orig, tk_vals_orig, _ = head.top_k_exact(x, k=5)
    tk_ids_rel, tk_vals_rel, _ = reloaded.top_k_exact(x, k=5)
    assert torch.equal(tk_ids_orig, tk_ids_rel)
    assert torch.equal(tk_vals_orig, tk_vals_rel)


def test_rotated_bitplane_pca_safetensors_roundtrip(tmp_path: Path) -> None:
    gen = torch.Generator().manual_seed(314)
    V, D = 256, 128
    W = torch.randn((V, D), generator=gen, dtype=torch.float32) * 0.2
    x = torch.randn((4, D), generator=gen, dtype=torch.float32)

    head = RotatedBitPlaneQ8LMHead.from_weight(
        W,
        transform_mode="block_hadamard",
        mean_center=True,
        pca_rank=4,
        group_size=64,
        softcap=GEMMA4_DEFAULT_SOFTCAP,
    )
    tf_path = tmp_path / "pca_transform.safetensors"
    receipt = head.save_transform(tf_path)
    assert "pca_basis" in receipt["tensor_keys"]
    assert "pca_coeffs" in receipt["tensor_keys"]

    reloaded = RotatedBitPlaneQ8LMHead.load_transform(tf_path, weight=W)
    assert isinstance(reloaded, RotatedBitPlaneQ8LMHead)

    ids_a, vals_a, _ = head.argmax_exact(x)
    ids_b, vals_b, _ = reloaded.argmax_exact(x)
    assert torch.equal(ids_a, ids_b)
    assert torch.equal(vals_a, vals_b)


# ============================================================================
# 3. Hook-to-Weight Folding (Steering & Cone Debias) + Gemma 4 K=V Guard
# ============================================================================


@pytest.mark.parametrize("method", ["expm", "cayley"])
@pytest.mark.parametrize("side", ["output", "input"])
@pytest.mark.parametrize("steps", [1, 3])
def test_fold_orthogonal_steering_parity_and_revert(
    method: str, side: str, steps: int
) -> None:
    gen = torch.Generator().manual_seed(20260404)
    d_in, d_out = 64, 48
    lin = nn.Linear(d_in, d_out, bias=True)
    with torch.no_grad():
        lin.weight.copy_(torch.randn((d_out, d_in), generator=gen))
        lin.bias.copy_(torch.randn((d_out,), generator=gen))

    w_orig = lin.weight.detach().clone()
    b_orig = lin.bias.detach().clone()

    # Build skew-symmetric generator using SphericalLieSteeringHook convention
    M = 16
    raw_g = torch.randn((M, M), generator=gen)
    so_gen = SphericalLieSteeringHook.build_so_generator(raw_g)
    sl = slice(8, 24)
    dt = 0.2
    x = torch.randn((5, 7, d_in), generator=gen)

    # Expected runtime transform output
    r_mat = build_so_rotation_matrix(so_gen, dt=dt, steps=steps, method=method).to(torch.float32)  # type: ignore[arg-type]
    if side == "output":
        y_base = lin(x)
        y_expected = y_base.clone()
        y_expected[..., sl] = torch.matmul(y_base[..., sl], r_mat.t())
    else:
        x_rot = x.clone()
        x_rot[..., sl] = torch.matmul(x[..., sl], r_mat.t())
        y_expected = lin(x_rot)

    handle = fold_orthogonal_steering_into_linear(
        lin,
        so_gen,
        dt=dt,
        steps=steps,
        subspace_slice=sl,
        side=side,  # type: ignore[arg-type]
        method=method,  # type: ignore[arg-type]
    )
    assert handle.metadata["orthogonality_error"] <= 1e-12
    assert handle.frobenius_delta > 0.0

    y_folded = lin(x)
    assert (y_folded - y_expected).abs().max().item() <= 1e-5

    # Output-side orthogonal folding preserves exact L2 norm of the steered subspace & full vector
    if side == "output":
        norm_before = torch.linalg.vector_norm(y_base, ord=2, dim=-1)
        norm_after = torch.linalg.vector_norm(y_folded, ord=2, dim=-1)
        assert (norm_after - norm_before).abs().max().item() <= 1e-5

    # Exact revert restores bit-identical weights and bias
    handle.revert()
    assert torch.equal(lin.weight, w_orig)
    assert torch.equal(lin.bias, b_orig)


@pytest.mark.parametrize("side", ["output", "input"])
def test_fold_cone_debias_parity_and_revert(side: str) -> None:
    gen = torch.Generator().manual_seed(808)
    d_in, d_out = 48, 64
    lin = nn.Linear(d_in, d_out, bias=True)
    with torch.no_grad():
        lin.weight.copy_(torch.randn((d_out, d_in), generator=gen))
        lin.bias.copy_(torch.randn((d_out,), generator=gen))

    w_orig = lin.weight.detach().clone()
    b_orig = lin.bias.detach().clone()
    x = torch.randn((4, 6, d_in), generator=gen)

    # Extract top-2 principal components via AllButTheTopGramHook (and also test non-orthogonal raw PCs)
    target_dim = d_out if side == "output" else d_in
    sample_act = torch.randn((32, target_dim), generator=gen)
    gram_hook = AllButTheTopGramHook(num_pcs=2)
    _, cone_stats = gram_hook.debias_anisotropic_cone(sample_act)
    top_pcs = cone_stats["principal_components"][0]  # [2, target_dim]
    # Perturb slightly to make input PCs non-orthogonal and verify QR orthonormalization handles it
    raw_pcs = top_pcs.clone()
    raw_pcs[1] = raw_pcs[1] + 0.35 * raw_pcs[0]

    # Reference orthonormal basis U with U U^T = I
    q_col, _ = torch.linalg.qr(raw_pcs.t().double(), mode="reduced")
    u_ref = q_col.t().float()

    if side == "output":
        y_base = lin(x)
        y_expected = y_base - torch.matmul(torch.matmul(y_base, u_ref.t()), u_ref)
    else:
        x_proj = x - torch.matmul(torch.matmul(x, u_ref.t()), u_ref)
        y_expected = lin(x_proj)

    with fold_cone_debias_into_linear(lin, raw_pcs, side=side) as handle:  # type: ignore[arg-type]
        assert handle.metadata["rank"] == 2
        assert handle.metadata["orthonormality_error"] <= 1e-12
        y_folded = lin(x)
        assert (y_folded - y_expected).abs().max().item() <= 1e-5
        if side == "output":
            # Projected output is strictly orthogonal to every PC
            proj_leak = torch.matmul(y_folded, u_ref.t()).abs().max().item()
            assert proj_leak <= 1e-5

    # Context manager exit reverted weights bit-identically
    assert torch.equal(lin.weight, w_orig)
    assert torch.equal(lin.bias, b_orig)


def test_gemma4_k_eq_v_guard_blocks_unsafe_k_proj_mutation() -> None:
    lin = nn.Linear(32, 32, bias=False)
    w_orig = lin.weight.detach().clone()
    so_gen = SphericalLieSteeringHook.build_so_generator(torch.randn((16, 16)))
    pcs = torch.randn((2, 32))

    # Default: must raise ValueError and leave weights untouched
    with pytest.raises(ValueError, match="attention_k_eq_v"):
        fold_orthogonal_steering_into_linear(lin, so_gen, is_k_eq_v_k_proj=True)
    assert torch.equal(lin.weight, w_orig)

    with pytest.raises(ValueError, match="attention_k_eq_v"):
        fold_cone_debias_into_linear(lin, pcs, is_k_eq_v_k_proj=True)
    assert torch.equal(lin.weight, w_orig)

    # Explicit override succeeds and remains reversible
    h1 = fold_orthogonal_steering_into_linear(
        lin, so_gen, is_k_eq_v_k_proj=True, allow_k_eq_v_mutation=True
    )
    assert not torch.equal(lin.weight, w_orig)
    h1.revert()
    assert torch.equal(lin.weight, w_orig)

    h2 = fold_cone_debias_into_linear(
        lin, pcs, is_k_eq_v_k_proj=True, allow_k_eq_v_mutation=True
    )
    assert not torch.equal(lin.weight, w_orig)
    h2.revert()
    assert torch.equal(lin.weight, w_orig)
