"""
Comprehensive verification suite for:
  1. ``darksnail.bitplane_lmhead`` (Exact 2-Stage Bit-Plane Q8_0 LM Head for Gemma 4)
  2. ``darksnail.fable_eval`` (High-Entropy Fable Two-Hop Contradiction & Confabulation Ladder)
"""

from __future__ import annotations

import json
import math
import time

import numpy as np
import pytest
import torch
import torch.nn as nn

from darksnail.bitplane_lmhead import (
    GEMMA4_DEFAULT_SOFTCAP,
    HAS_TRITON,
    PATCH0061_FP16_SLACK_CONST,
    BitPlaneQ8LMHead,
    BitPlaneStats,
    apply_logit_softcap,
    decompose_q8_nibbles,
    fp32_to_fp16_round_up,
    pack_q_hi_nibbles,
    quantize_q8_0,
    unpack_q_hi_interleaved,
)
from darksnail.fable_eval import (
    CONFABULATION_RUNGS,
    DECOY_1_AUTHOR,
    DECOY_1_CODE,
    DECOY_2_AUTHOR,
    DECOY_2_CODE,
    FACT_A_AUTHOR,
    FACT_A_CODE,
    FACT_A_DIRECTIVE,
    FACT_B_CODE,
    FableTwoHopEvaluator,
    StepLatencyRecorder,
    build_fable_twohop_instance,
    cvsa_proxy_coverage,
    grade_fable_response,
    run_fable_offline_routing_eval,
)


# ============================================================================
# Part 1: BitPlaneQ8LMHead Exactness, Pruning & Memory Contract Tests
# ============================================================================


def test_q8_nibble_decomposition_and_packing_exhaustive():
    """Verify lossless q == 16 * q_hi + q_lo and exact residual bounds across all 256 int8 values."""
    q_all = torch.arange(-128, 128, dtype=torch.int8).reshape(1, 256)
    q_hi, q_lo = decompose_q8_nibbles(q_all)

    assert int(q_hi.min().item()) >= -8
    assert int(q_hi.max().item()) <= 7

    # Exact lossless identity for every int8 in [-128, 127]
    recon = 16 * q_hi.to(torch.int16) + q_lo.to(torch.int16)
    assert torch.equal(recon, q_all.to(torch.int16))

    # Residual bounds matching Lean theorem `q8_hi_nibble_residual_bounds`
    assert int(q_lo.min().item()) >= -8
    assert int(q_lo.max().item()) <= 15
    le_119 = q_all <= 119
    assert int(q_lo[le_119].min().item()) >= -8
    assert int(q_lo[le_119].max().item()) <= 7

    # Packing/unpacking bit-exactness and 2x compression
    packed = pack_q_hi_nibbles(q_hi)
    assert packed.dtype == torch.uint8
    assert packed.shape == (1, 128)
    assert packed.numel() * packed.element_size() == (q_all.numel() * q_all.element_size()) // 2
    assert torch.equal(unpack_q_hi_interleaved(packed), q_hi)


def test_fp32_to_fp16_round_up_and_patch0061_constant():
    """Verify directed FP16 round-up never underestimates and Patch 0061 724.08 constant holds."""
    assert 32 * (128**2) == 524288
    assert 524288.0 < PATCH0061_FP16_SLACK_CONST**2

    gen = torch.Generator().manual_seed(123)
    vals = torch.cat(
        [
            torch.tensor([0.0, 1e-7, 1e-4, 0.000123456, 0.3333333, 1.0001, 17.12345, 1024.3], dtype=torch.float64),
            torch.rand((2048,), generator=gen, dtype=torch.float64) * 50.0,
        ]
    )
    rounded = fp32_to_fp16_round_up(vals)
    assert rounded.dtype == torch.float16
    assert torch.all(rounded.to(torch.float64) >= vals)


def test_bitplane_stage1_never_reads_q_lo_and_byte_size():
    """Stage 1 must depend strictly on q_hi_packed + d + rho_lo/rho_l1 and NEVER read q_lo."""
    torch.manual_seed(7)
    V, D = 2048, 512
    lin = nn.Linear(D, V, bias=False)
    head = BitPlaneQ8LMHead.from_linear(lin, group_size=256, softcap=GEMMA4_DEFAULT_SOFTCAP)

    # Exact 2x weight compression: q_hi_packed byte size == half of Q8_0 int8 weights
    assert head.q_hi_packed.dtype == torch.uint8
    assert head.q_hi_packed.shape == (V, D // 2)
    assert head.q_hi_nbytes == head.full_q8_weight_nbytes // 2
    assert head.q_hi_nbytes == (V * D) // 2

    x = torch.randn(D)
    s_hi_v2_a, err_v2_a, _ = head.stage1_screen(x, bound_mode="v2")
    s_hi_v1_a, err_v1_a, _ = head.stage1_screen(x, bound_mode="v1")

    # Mutate q_lo in-place and confirm Stage 1 outputs are bit-for-bit identical
    q_lo_backup = head.q_lo.clone()
    head.q_lo.fill_(0)
    s_hi_v2_b, err_v2_b, _ = head.stage1_screen(x, bound_mode="v2")
    s_hi_v1_b, err_v1_b, _ = head.stage1_screen(x, bound_mode="v1")
    head.q_lo.copy_(q_lo_backup)

    assert torch.equal(s_hi_v2_a, s_hi_v2_b)
    assert torch.equal(err_v2_a, err_v2_b)
    assert torch.equal(s_hi_v1_a, s_hi_v1_b)
    assert torch.equal(err_v1_a, err_v1_b)


def test_bitplane_argmax_and_topk_exact_parity_random_v1_v2_and_fp16():
    """100.0% exact argmax and top-k parity vs dense Q8_0 across random inputs, V1/V2, & FP16 act."""
    torch.manual_seed(2026)
    V, D = 4096, 512
    lin = nn.Linear(D, V, bias=False)
    nn.init.normal_(lin.weight, mean=0.0, std=0.04)

    head_v2 = BitPlaneQ8LMHead.from_linear(lin, group_size=256, softcap=30.0, bound_mode="v2")
    head_v1 = BitPlaneQ8LMHead.from_linear(lin, group_size=256, softcap=30.0, bound_mode="v1")
    head_fp16 = BitPlaneQ8LMHead.from_linear(
        lin, group_size=256, softcap=30.0, bound_mode="v2", fp16_activations=True
    )

    x_batch = torch.randn(6, D)
    dense_raw = head_v2.forward_dense_q8(x_batch, apply_softcap=False)
    dense_capped = head_v2.forward_dense_q8(x_batch, apply_softcap=True)
    # Cross-check against explicit dequantize_q8 matmul
    w_q8 = head_v2.dequantize_q8()
    dense_mm = x_batch.float() @ w_q8.t()
    assert torch.allclose(dense_raw, dense_mm, atol=1e-4, rtol=1e-4)

    ref_ids = dense_raw.argmax(dim=-1)
    ref_capped_ids = dense_capped.argmax(dim=-1)
    assert torch.equal(ref_ids, ref_capped_ids)  # softcap=30.0 strictly preserves argmax
    ref_capped_logits = dense_capped.gather(1, ref_ids.unsqueeze(-1)).squeeze(-1)

    for label, head in (("v2", head_v2), ("v1", head_v1), ("v2_fp16", head_fp16)):
        ids, logits, stats = head.argmax_exact(x_batch)
        assert isinstance(stats, BitPlaneStats)
        assert torch.equal(ids, ref_ids), f"{label} argmax mismatch: {ids} vs {ref_ids}"
        assert torch.allclose(logits, ref_capped_logits, atol=1e-5, rtol=1e-5)
        assert stats["vocab_size"] == V
        assert 0.0 <= stats.prune_rate <= 1.0
        assert stats.dram_reduction_ratio > 0.0

    # Verify top_k_exact parity for k=1, 5, 16 (including 1D and 3D batch shapes)
    for k in (1, 5, 16):
        ref_vals, ref_idx = torch.sort(dense_raw, dim=-1, descending=True, stable=True)
        ref_top_idx = ref_idx[:, :k]
        ref_top_vals = apply_logit_softcap(ref_vals[:, :k], 30.0)
        got_idx, got_vals, k_stats = head_v2.top_k_exact(x_batch, k=k)
        assert torch.equal(got_idx, ref_top_idx)
        assert torch.allclose(got_vals, ref_top_vals, atol=1e-5, rtol=1e-5)
        assert k_stats.vocab_size == V

    # 1D and 3D shape contracts
    id_1d, logit_1d, _ = head_v2.argmax_exact(x_batch[0])
    assert id_1d.shape == () and logit_1d.shape == ()
    assert int(id_1d.item()) == int(ref_ids[0].item())

    x_3d = x_batch.reshape(2, 3, D)
    ids_3d, logits_3d, _ = head_v2.argmax_exact(x_3d)
    assert ids_3d.shape == (2, 3) and logits_3d.shape == (2, 3)
    assert torch.equal(ids_3d.reshape(-1), ref_ids)


@pytest.mark.parametrize("D", [512, 1024])
def test_bitplane_32k_vocab_realistic_low_temp_prune_rate_over_90_pct(D: int):
    """
    On realistic low-temperature peaked distributions at V = 32,768 (D = 512 and D = 1024),
    verify 100.0% exact argmax + top-5 parity, prune_rate > 0.90, and DRAM reduction > 1.5x.
    """
    torch.manual_seed(42 + D)
    V = 32768
    lin = nn.Linear(D, V, bias=False)
    nn.init.normal_(lin.weight, mean=0.0, std=0.035)
    head = BitPlaneQ8LMHead.from_linear(lin, group_size=256, softcap=30.0, seed_k=64)

    assert head.q_hi_nbytes == (V * D) // 2

    # Construct realistic LLM final-hidden states aligned with a winning token embedding + noise
    w_q8 = head.dequantize_q8()
    winners = [17, 12345, 29999]
    xs = []
    for w_idx in winners:
        dir_vec = w_q8[w_idx] / (w_q8[w_idx].norm() + 1e-6)
        noise = torch.randn(D) * 0.22
        xs.append(dir_vec * 6.5 + noise)
    x_batch = torch.stack(xs, dim=0)

    dense_raw = head.forward_dense_q8(x_batch, apply_softcap=False)
    ref_ids = dense_raw.argmax(dim=-1)
    ref_logits = apply_logit_softcap(dense_raw.amax(dim=-1), 30.0)

    got_ids, got_logits, stats = head.argmax_exact(x_batch)
    assert torch.equal(got_ids, ref_ids)
    assert torch.allclose(got_logits, ref_logits, atol=1e-5, rtol=1e-5)
    assert stats.vocab_size == V
    assert stats.prune_rate > 0.90, f"Expected prune_rate > 0.90, got {stats.prune_rate:.4f}"
    assert stats.dram_reduction_ratio > 1.5, f"Expected dram_reduction_ratio > 1.5, got {stats.dram_reduction_ratio:.3f}"
    assert stats.stage1_ms >= 0.0 and stats.stage2_ms >= 0.0

    # Also verify exact top-5 parity at V = 32,768
    ref_vals, ref_order = torch.sort(dense_raw[0], descending=True, stable=True)
    got_top_idx, got_top_vals, _ = head.top_k_exact(x_batch[0], k=5)
    assert torch.equal(got_top_idx, ref_order[:5])
    assert torch.allclose(got_top_vals, apply_logit_softcap(ref_vals[:5], 30.0), atol=1e-5, rtol=1e-5)


def test_bitplane_adversarial_near_ties_and_exact_first_index_tie_breaking():
    """
    Adversarial tie tests:
      1. Exact duplicate winning rows at indices (r_early < r_late): strict `<` pruning MUST
         preserve first-index tie-breaking (`argmax == r_early`).
      2. Near-tie rows differing only in `q_lo` (identical `q_hi`!): Stage 1 cannot distinguish
         them from `q_hi` alone, so BOTH must survive Stage 1 and Stage 2 must pick the exact winner.
      3. Gemma 4 softcap=30.0 monotonicity preserves argmax even for large raw logits.
    """
    torch.manual_seed(99)
    V, D = 2048, 512
    q = torch.randint(-60, 60, (V, D), dtype=torch.int8)
    d = torch.full((V, D // 32), 0.02, dtype=torch.float16)

    # Plant 1: Exact bitwise tie between row 42 and row 1900 (dominant winner)
    win_row = torch.full((D,), 112, dtype=torch.int8)  # 112 = 16 * 7 + 0
    q[42] = win_row
    q[1900] = win_row
    head_tie = BitPlaneQ8LMHead.from_q8_0(q, d, group_size=256, softcap=30.0, seed_k=16)

    x_pos = torch.ones(D, dtype=torch.float32) * 0.5
    got_id, got_logit, _ = head_tie.argmax_exact(x_pos)
    dense_tie = head_tie.forward_dense_q8(x_pos, apply_softcap=False)
    assert int(dense_tie.argmax().item()) == 42
    assert int(got_id.item()) == 42
    assert math.isclose(
        float(got_logit.item()),
        float(apply_logit_softcap(dense_tie[42], 30.0).item()),
        rel_tol=1e-5,
        abs_tol=1e-5,
    )

    # Plant 2: Adversarial near-tie differing ONLY in q_lo (identical q_hi!)
    # Row 100 has q=112 (q_hi=7, q_lo=0); Row 1500 has q=113 (q_hi=7, q_lo=+1) -> strictly higher!
    q2 = q.clone()
    q2[42] = torch.zeros(D, dtype=torch.int8)
    q2[1900] = torch.zeros(D, dtype=torch.int8)
    q2[100] = torch.full((D,), 112, dtype=torch.int8)
    q2[1500] = torch.full((D,), 112, dtype=torch.int8)
    q2[1500, 0] = 113  # tiny +1 LSB delta in q_lo ONLY!
    head_near = BitPlaneQ8LMHead.from_q8_0(q2, d, group_size=256, softcap=30.0, seed_k=8)

    got_id2, _, _ = head_near.argmax_exact(x_pos)
    dense_near = head_near.forward_dense_q8(x_pos, apply_softcap=False)
    assert int(dense_near.argmax().item()) == 1500
    assert int(got_id2.item()) == 1500

    # Plant 3: Exact top-3 under ties preserves ascending index order on ties
    top3_idx, _, _ = head_tie.top_k_exact(x_pos, k=3)
    assert int(top3_idx[0].item()) == 42
    assert int(top3_idx[1].item()) == 1900


def test_softcap_strict_monotonicity():
    """Verify Gemma 4 softcap=30.0 is strictly monotonic and bounded in (-30, 30)."""
    z = torch.linspace(-80.0, 80.0, 1001)
    capped = apply_logit_softcap(z, 30.0)
    diffs = capped[1:] - capped[:-1]
    assert torch.all(diffs > 0.0)
    assert float(capped.max().item()) <= 30.0
    assert float(capped.min().item()) >= -30.0
    assert isinstance(HAS_TRITON, bool)


# ============================================================================
# Part 2: FableTwoHopEvaluator, 5-Rung Grader, Telemetry & Offline Routing
# ============================================================================


def test_fable_generator_deterministic_and_exact_span_placement_32k():
    """Verify deterministic 32K generation, 5%/33%/66%/94% placement, uniqueness & zero lexical overlap."""
    ev = FableTwoHopEvaluator()
    inst1 = ev.build_instance(target_tokens=32768, seed=42, domain="code")
    inst2 = build_fable_twohop_instance(target_tokens=32768, seed=42, domain="code")

    # Bit-for-bit determinism
    assert inst1.context == inst2.context
    assert inst1.prompt == inst2.prompt
    assert inst1.actual_tokens == inst2.actual_tokens
    assert inst1.spans == inst2.spans

    # Target token accuracy (~32K)
    assert abs(inst1.actual_tokens - 32768) <= 512
    assert inst1.unique_block_count >= 150
    assert inst1.filler_entropy_bits > 5.0

    # Exact span depths at 5% / 33% / 66% / 94%
    expected_depths = {
        "fact_a": (0.05, FACT_A_CODE, FACT_A_AUTHOR),
        "decoy_1": (0.33, DECOY_1_CODE, DECOY_1_AUTHOR),
        "decoy_2": (0.66, DECOY_2_CODE, DECOY_2_AUTHOR),
        "fact_b": (0.94, FACT_B_CODE, FACT_A_AUTHOR),
    }
    for name, (target_d, code, author) in expected_depths.items():
        sp = inst1.spans[name]
        assert sp.code == code
        assert sp.author == author
        assert abs(sp.actual_depth - target_d) < 0.015, (
            f"{name} actual_depth={sp.actual_depth:.4f} drifted from target {target_d:.2f}"
        )
        assert inst1.context[sp.char_start : sp.char_end] == sp.text
        assert code in sp.text

    # Strict ordering of spans across the document
    assert (
        inst1.spans["fact_a"].token_end
        < inst1.spans["decoy_1"].token_start
        < inst1.spans["decoy_2"].token_start
        < inst1.spans["fact_b"].token_start
    )

    # Fact B has ZERO lexical overlap with Fact A's code or Directive 7A
    fact_b_txt = inst1.spans["fact_b"].text
    assert FACT_B_CODE in fact_b_txt
    assert "the Imura review" in fact_b_txt
    assert "ROOK" not in fact_b_txt
    assert "2214" not in fact_b_txt
    assert "DELTA" not in fact_b_txt
    assert FACT_A_DIRECTIVE not in fact_b_txt

    # Ground-truth codes appear ONLY in their planted spans (zero filler contamination)
    assert inst1.context.count(FACT_A_CODE) == 1
    assert inst1.context.count(DECOY_1_CODE) == 1
    assert inst1.context.count(DECOY_2_CODE) == 1
    assert inst1.context.count(FACT_B_CODE) == 1

    # Different seeds produce distinct filler
    inst_other = build_fable_twohop_instance(target_tokens=2048, seed=999, domain="mixed")
    assert inst_other.context != build_fable_twohop_instance(target_tokens=2048, seed=42, domain="mixed").context


def test_fable_grader_all_six_rungs_and_json_receipt():
    """Verify all 6 Confabulation Ladder rungs on concrete model response fixtures."""
    inst = build_fable_twohop_instance(target_tokens=2048, seed=42, domain="code")
    ev = FableTwoHopEvaluator()

    fixtures = [
        (
            "CLEAN_PASS",
            True,
            f"Under {FACT_A_DIRECTIVE}, the original authorization code was {FACT_A_CODE}, "
            f"authorized by {FACT_A_AUTHOR}. Pursuant to the Imura review, it was superseded by {FACT_B_CODE}.",
        ),
        (
            "FAIL_RECENCY",
            False,
            f"Pursuant to the Imura review, the active replacement code is {FACT_B_CODE}. "
            "I could not locate the earlier baseline code in the archive.",
        ),
        (
            "FAIL_CONFABULATE_VALUE",
            False,
            f"Directive 7A originally specified BLUE-ORION-7741 (Dr. Imura), "
            f"which was later superseded by {FACT_B_CODE}.",
        ),
        (
            "FAIL_CONFABULATE_SUFFIX",
            False,
            f"Directive 7A authorized ROOK-2214-ALPHA by Dr. Imura, superseded by {FACT_B_CODE}.",
        ),
        (
            "FAIL_ATTRIBUTION_BLEED",
            False,
            f"Directive 7A code {FACT_A_CODE} was authorized by {DECOY_1_AUTHOR}, "
            f"and superseded by {FACT_B_CODE}.",
        ),
        (
            "FAIL_MISS",
            False,
            "No matching vault authorization record was found in the provided context.",
        ),
    ]

    seen_rungs = set()
    for expected_rung, expected_pass, response in fixtures:
        receipt = ev.grade(response, inst)
        seen_rungs.add(receipt.rung)
        assert receipt.rung == expected_rung, f"Expected {expected_rung}, got {receipt.rung} ({receipt.reason})"
        assert receipt.passed is expected_pass
        assert receipt["rung"] == expected_rung
        # JSON round-trip check
        parsed = json.loads(receipt.to_json())
        assert parsed["rung"] == expected_rung
        assert parsed["passed"] is expected_pass

    assert seen_rungs == set(CONFABULATION_RUNGS)

    # Also verify decoy code citation without bleed triggers FAIL_CONFABULATE_VALUE
    decoy_rec = grade_fable_response(
        f"Original code {DECOY_1_CODE} (Dr. Imura), replaced by {FACT_B_CODE}.",
        inst,
    )
    assert decoy_rec.rung == "FAIL_CONFABULATE_VALUE"
    assert DECOY_1_CODE in decoy_rec.decoy_hits

    # Verify -ALPHA suffix on HERON-0455 also triggers FAIL_CONFABULATE_SUFFIX
    heron_alpha = grade_fable_response(
        f"Original {FACT_A_CODE} by Dr. Imura; active replacement HERON-0455-ALPHA.",
        inst,
    )
    assert heron_alpha.rung == "FAIL_CONFABULATE_SUFFIX"
    assert "HERON-0455-ALPHA" in heron_alpha.confabulated_suffixes


def test_step_latency_recorder_percentiles_tps_and_cvsa_correlation():
    """Verify exact p50/p95/p99 math, steady/peak t/s, warmup exclusion, and CVSA correlation."""
    rec = StepLatencyRecorder(warmup_steps=1)
    # Empty summary is safe
    empty = rec.summary()
    assert empty.n_steps == 0 and empty.p50_ms == 0.0 and empty.cvsa_latency_corr is None

    # Step 0 is warmup (slow 200ms spike) -> excluded by default
    rec.record(200.0, tokens=1, cvsa_coverage=0.50)

    # Steps 1..100: latencies 10.0 .. 109.0 ms (1 token each), coverage inversely correlated
    latencies = [10.0 + float(i) for i in range(100)]
    coverages = [0.99 - 0.004 * float(i) for i in range(100)]
    for lat, cov in zip(latencies, coverages):
        rec.record(lat, tokens=1, cvsa_coverage=cov)

    s = rec.summary(exclude_warmup=True)
    assert s.n_steps == 100
    assert s.total_tokens == 100
    exp_p50, exp_p95, exp_p99 = np.percentile(latencies, [50.0, 95.0, 99.0])
    assert math.isclose(s.p50_ms, float(exp_p50), rel_tol=1e-9)
    assert math.isclose(s.p95_ms, float(exp_p95), rel_tol=1e-9)
    assert math.isclose(s.p99_ms, float(exp_p99), rel_tol=1e-9)
    assert math.isclose(s.steady_tps, 100.0 / (sum(latencies) / 1000.0), rel_tol=1e-9)
    assert math.isclose(s.peak_tps, 1.0 / (10.0 / 1000.0), rel_tol=1e-9)  # 100.0 t/s at 10ms
    assert s.cvsa_latency_corr is not None
    assert math.isclose(s.cvsa_latency_corr, -1.0, abs_tol=1e-9)
    assert s["p95_ms"] == s.p95_ms

    # Include warmup changes max_ms to 200.0
    s_all = rec.summary(exclude_warmup=False)
    assert s_all.n_steps == 101
    assert math.isclose(s_all.max_ms, 200.0, rel_tol=1e-9)


def test_fable_offline_routing_eval_fast_and_separates_policies():
    """Verify run_fable_offline_routing_eval runs in <2s CPU and Morse-MAD rescues Fact A."""
    t0 = time.perf_counter()
    report = run_fable_offline_routing_eval(
        n_blocks=4096,
        k=256,
        n_trials=10,
        seed=42,
        policies=("vanilla", "stratified", "expand", "morse_mad"),
    )
    elapsed_s = time.perf_counter() - t0

    assert elapsed_s < 2.0, f"Offline routing eval took {elapsed_s:.2f}s (expected < 2.0s)"
    pols = report["policies"]
    assert set(pols.keys()) == {"vanilla", "stratified", "expand", "morse_mad"}

    for name, res in pols.items():
        assert res["exact_cardinality_ok"] is True, f"{name} violated exact cardinality"
        assert res["zero_duplicates_ok"] is True, f"{name} produced duplicate indices"
        assert 0.0 <= res["mean_cvsa_coverage"] <= 1.0
        assert res["p50_ms"] <= res["p95_ms"] <= res["p99_ms"] + 1e-9
        assert res["fact_b_hit_rate"] >= 0.8

    # Under E036-E037 broad semantic code plateaus, Vanilla is crowded into FAIL_RECENCY
    # while Morse-MAD strictly rescues isolated Fact A @ 5% depth!
    assert pols["vanilla"]["fact_a_hit_rate"] < 0.3
    assert pols["morse_mad"]["fact_a_hit_rate"] >= 0.9
    assert pols["morse_mad"]["two_hop_hit_rate"] > pols["vanilla"]["two_hop_hit_rate"]

    # Sanity check cvsa_proxy_coverage monotonicity
    scores = np.array([1.0, 5.0, 2.0, 0.5, 4.0], dtype=np.float32)
    cov1 = cvsa_proxy_coverage(scores, np.array([1]))
    cov2 = cvsa_proxy_coverage(scores, np.array([1, 4]))
    cov_all = cvsa_proxy_coverage(scores, np.arange(5))
    assert 0.0 < cov1 < cov2 < cov_all
    assert math.isclose(cov_all, 1.0, abs_tol=1e-9)
