"""
Tests for darksnail.external_sparse_baselines, scripts/capture_gemma4_kv_trace.py,
and scripts/benchmark_sparse_attention_baselines.py.

Verifies mathematical faithfulness of every canonical baseline (zero strawmen),
hard budget-parity assertions, Frozen-KV-Trace SHA-256 tamper rejection, non-invasive
hook capture, RNG isolation, and zero local path leaks in emitted JSON receipts.
"""

from __future__ import annotations

import gc
import json
import math
from pathlib import Path
import re
import sys

import numpy as np
import pytest
import torch
import torch.nn as nn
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
    dense_attention_weights_and_lse,
    dense_sdpa_oracle,
    exact_causal_pairs_from_mask,
    generate_synthetic_gemma4_trace,
    load_frozen_kv_trace,
    save_frozen_kv_trace,
    token_mask_from_block_lists,
    verify_decode_budget_parity,
    verify_prefill_budget_parity,
)
from darksnail.gemma4 import (
    Gemma4RMSNorm,
    Gemma4RMSNormNoScale,
    apply_gemma4_prope,
    build_gemma4_prope_cache,
)
from types import SimpleNamespace
from scripts.benchmark_sparse_attention_baselines import (
    _load_v5_sidecar_tensors,
    main as sparse_baselines_cli_main,
    run_benchmark,
)
from scripts.capture_gemma4_kv_trace import (
    NonInvasiveGemma4GlobalTraceHook,
    capture_gemma4_live_traces,
    capture_synthetic_traces,
    temporary_dense_mode,
)
from ultrametric.block_sparse_kernel import compute_causal_budget

_PATH_LEAK_RE = re.compile(r"(Users/|Users\\|(?<![A-Za-z])[A-Za-z]:\\|(?<![A-Za-z])[A-Za-z]:/(?!/)|/home/|/content/)")


def _assert_no_path_leaks(obj: object) -> None:
    raw = json.dumps(obj)
    m = _PATH_LEAK_RE.search(raw)
    assert m is None, f"Local filesystem path leak detected in JSON: {m.group(0)!r}"


def test_quest_upper_bound_and_blas_identity() -> None:
    """Quest Algorithm 1 score is an exact upper bound on max_{j in P_b} <q, k_j> and matches BLAS identity."""
    gen = torch.Generator().manual_seed(11)
    B, H, S, D = 1, 4, 64, 32
    P = 16
    NP = S // P
    q = torch.randn((B, H, 1, D), generator=gen)
    k = torch.randn((B, H, S, D), generator=gen)

    k_pages = k.view(B, H, NP, P, D)
    k_min = k_pages.amin(dim=3)
    k_max = k_pages.amax(dim=3)
    q_v = q.squeeze(2)

    # Canonical Algorithm 1 formula: sum_c max(q_c * m_{b,c}, q_c * M_{b,c})
    quest_explicit = torch.maximum(q_v.unsqueeze(2) * k_min, q_v.unsqueeze(2) * k_max).sum(dim=-1)
    # Exact BLAS decomposition: q_pos * M + q_neg * m
    q_pos = F.relu(q_v)
    q_neg = -F.relu(-q_v)
    quest_blas = torch.einsum("bhd,bhpd->bhp", q_pos, k_max) + torch.einsum("bhd,bhpd->bhp", q_neg, k_min)
    assert torch.allclose(quest_explicit, quest_blas, atol=1e-5)

    # Exact upper bound property: Quest score >= max_{j in page} <q, k_j> everywhere
    exact_dots = torch.matmul(q, k.transpose(-2, -1)).squeeze(2).view(B, H, NP, P)
    exact_page_max = exact_dots.amax(dim=-1)
    assert bool((quest_explicit + 1e-5 >= exact_page_max).all().item())


def test_tova_is_memoryless_and_distinct_from_h2o() -> None:
    """H2O retains cumulative heavy hitters while TOVA strictly retains last-query peak tokens."""
    B, H, L, D = 1, 2, 32, 16
    gen = torch.Generator().manual_seed(22)
    q_dec = torch.randn((B, H, 1, D), generator=gen)
    k = torch.randn((B, H, L, D), generator=gen)
    v = torch.randn((B, H, L, D), generator=gen)

    # Construct causal weights where token 3 dominates queries 0..30 (cumulative HH),
    # while tokens 10..15 dominate ONLY the last query 31 (TOVA target; token 3 has 0.0 weight).
    w = torch.zeros((B, H, L, L), dtype=torch.float32)
    for t in range(L - 1):
        if t < 3:
            w[:, :, t, t] = 1.0
        else:
            w[:, :, t, 3] = 0.95
            w[:, :, t, t] = 0.05
    w[:, :, L - 1, 10] = 0.50
    w[:, :, L - 1, 11] = 0.15
    w[:, :, L - 1, 12] = 0.12
    w[:, :, L - 1, 13] = 0.10
    w[:, :, L - 1, 14] = 0.08
    w[:, :, L - 1, 15] = 0.04
    w[:, :, L - 1, L - 1] = 0.01

    _, h2o_mask = decode_h2o(q_dec, k, v, w, budget=6, recent_ratio=0.5, gqa_mode="per_q_head")
    _, tova_mask = decode_tova(q_dec, k, v, w, budget=6, gqa_mode="per_q_head")

    assert int(h2o_mask[0, 0].sum().item()) == 6
    assert int(tova_mask[0, 0].sum().item()) == 6
    # H2O picks cumulative heavy hitter token 3 (and recent tokens 29,30,31)
    assert bool(h2o_mask[0, 0, 3].item()) is True
    # TOVA picks last-query target token 10 and token 31; token 3 had 0 weight at last step
    assert bool(tova_mask[0, 0, 10].item()) is True
    assert bool(tova_mask[0, 0, 3].item()) is False
    assert not torch.equal(h2o_mask, tova_mask)


def test_snapkv_counts_observation_window_in_budget_and_pool_modes_differ() -> None:
    """SnapKV strictly counts w_obs inside budget and distinguishes max_pool1d vs avg_pool1d."""
    B, H, L, D = 1, 2, 128, 32
    gen = torch.Generator().manual_seed(33)
    q = torch.randn((B, H, L, D), generator=gen) * 0.1
    k = torch.randn((B, H, L, D), generator=gen) * 0.1
    v = torch.randn((B, H, L, D), generator=gen)
    q_dec = q[:, :, -1:, :]

    # Plant 1-token sharp spike at pos 20 vs 7-token moderate plateau at pos 50..56
    target_dir = F.normalize(torch.randn((B, H, 1, D), generator=gen), dim=-1)
    q[:, :, -32:, :] = 3.0 * target_dir
    k[:, :, 20, :] = 3.6 * target_dir.squeeze(2)
    k[:, :, 50:57, :] = 3.0 * target_dir

    budget = 40
    _, m_max = decode_snapkv(q_dec, k, v, q, budget=budget, window_size=32, kernel_size=7, pooling="max")
    _, m_avg = decode_snapkv(q_dec, k, v, q, budget=budget, window_size=32, kernel_size=7, pooling="avg")

    # Observation window (last 20 tokens clamped to budget//2 = 20) strictly inside budget=40
    assert int(m_max[0, 0].sum().item()) == budget
    assert int(m_avg[0, 0].sum().item()) == budget
    assert bool(m_max[:, :, -20:].all().item())
    assert bool(m_avg[:, :, -20:].all().item())
    # Max pooling expands the sharp spike neighborhood around 20; avg pooling favors the broad plateau 50..56
    assert bool(m_max[0, 0, 20].item())
    assert int(m_avg[0, 0, 50:57].sum().item()) >= 5


def test_knorm_lowest_l2_sign_and_qknorm_flattening() -> None:
    """Knorm keeps LOWEST L2-norm keys; Gemma-4 RMSNorm flattens raw norm signal whereas pre-norm preserves it."""
    B, H_q, H_kv, L, D = 1, 4, 2, 64, 32
    gen = torch.Generator().manual_seed(44)
    k_raw = torch.randn((B, H_kv, L, D), generator=gen)
    # Make tokens 5..8 have strictly smallest raw L2 norm
    k_raw[:, :, 5:9, :] *= 0.05
    k_raw_log_norm = torch.log1p(torch.linalg.vector_norm(k_raw, ord=2, dim=-1))

    # Scale-free RMSNorm collapses every token's L2 norm onto the sqrt(D) sphere (within eps=1e-6)
    v_norm = Gemma4RMSNormNoScale(D, eps=1e-6)
    k_flat = v_norm(k_raw)
    post_norms = torch.linalg.vector_norm(k_flat, ord=2, dim=-1)
    raw_norms = torch.linalg.vector_norm(k_raw, ord=2, dim=-1)
    assert float(((raw_norms.max() - raw_norms.min()) / raw_norms.mean()).item()) > 1.0
    assert float(((post_norms.max() - post_norms.min()) / post_norms.mean()).item()) < 1e-3

    q_dec = torch.randn((B, H_q, 1, D), generator=gen)
    _, m_pre = decode_knorm(q_dec, k_flat, k_flat, budget=4, k_raw_log_norm=k_raw_log_norm, use_pre_norm=True)
    # Pre-norm Knorm recovers tokens 5..8 identically
    assert bool(m_pre[:, :, 5:9].all().item())
    assert int(m_pre[0, 0].sum().item()) == 4

    # On unnormalized keys, post-norm Knorm also picks tokens 5..8
    _, m_raw = decode_knorm(q_dec, k_raw, k_raw, budget=4, use_pre_norm=False)
    assert bool(m_raw[:, :, 5:9].all().item())


def test_expected_attention_prope_stability_and_budget() -> None:
    """ExpectedAttention handles Gemma-4 sm_scale=1.0, 25% p-RoPE inverse, W_o norms, and exact budget."""
    tensors, meta = generate_synthetic_gemma4_trace(
        seq_len=256, layer_idx=29, num_needles=1, seed=55, num_heads=8, num_kv_heads=2, head_dim=64
    )
    q, k, v, q_dec = tensors["q"], tensors["k"], tensors["v"], tensors["q_dec"]
    w_o_norms = tensors["w_o_value_norms"]

    # Verify exact inverse p-RoPE roundtrip
    cos_t, sin_t = build_gemma4_prope_cache(256, head_dim=64, partial_rotary_factor=0.25)
    q_rt = apply_gemma4_prope(apply_gemma4_prope(q, cos_t, sin_t), cos_t, -sin_t)
    assert float((q_rt - q).abs().max().item()) < 1e-5

    out, mask = decode_expected_attention(
        q_dec,
        k,
        v,
        q,
        budget=48,
        n_sink=4,
        future_horizon=64,
        sm_scale=1.0,
        partial_rotary_factor=0.25,
        w_o_value_norms=w_o_norms,
        gqa_mode="kv_grouped",
    )
    assert torch.isfinite(out).all()
    assert int(mask[0, 0].sum().item()) == 48
    assert bool(mask[:, :, :4].all().item())
    # KV-grouped mode gives identical masks across all Q heads in the same KV group
    assert torch.equal(mask[:, 0, :], mask[:, 3, :])


def test_moba_needle_dilution_vs_quest() -> None:
    """Empirically verifies MoBA 1/R_B mean-pooling needle dilution vs Quest min/max bounding box."""
    B, H_q, H_kv, S, D = 1, 4, 2, 512, 64
    RB = 128
    NB = S // RB
    gen = torch.Generator().manual_seed(66)
    # Zero-mean random keys in blocks 0..3, with a single needle token planted at pos 150 (block 1)
    k = torch.randn((B, H_kv, S, D), generator=gen) * 0.25
    # Center block 1 background so mean is ~0, then inject 1 needle token
    k[:, :, 128:256, :] -= k[:, :, 128:256, :].mean(dim=2, keepdim=True)
    needle_dir = F.normalize(torch.randn((B, H_kv, 1, D), generator=gen), dim=-1)
    k[:, :, 150:151, :] = 6.0 * needle_dir
    # Block 2 has weak uniform alignment with query (small per-token dot, large block-mean dot!)
    k[:, :, 256:384, :] = 0.25 * needle_dir + 0.05 * torch.randn((B, H_kv, 128, D), generator=gen)

    q = torch.randn((B, H_q, S, D), generator=gen) * 0.1
    q[:, :, -32:, :] = 2.0 * needle_dir.repeat_interleave(H_q // H_kv, dim=1)

    # Budget allows only 2 blocks for tail block 3: self block 3 + 1 past block (must choose block 1 vs 2)
    counts = torch.tensor([[[1, 2, 2, 2]]], dtype=torch.int32).expand(B, H_q, NB).clone()
    moba_mask, _ = build_moba_prefill_mask(q, k, counts, route_block=RB, gqa_mode="kv_grouped")
    bl_quest = build_quest_block_lists(q, k, counts, route_block=RB, gqa_mode="kv_grouped")
    quest_mask = token_mask_from_block_lists(bl_quest, S, RB, is_causal=True)

    # MoBA's block-1 mean needle (6.0 / 128 = 0.047) loses to block-2 uniform background (0.25), missing needle 150!
    assert float(moba_mask[:, :, -1, 150].float().mean().item()) == 0.0
    # Quest's channel-wise max preserves the needle spike and selects block 1!
    assert float(quest_mask[:, :, -1, 150].float().mean().item()) == 1.0


def test_xattention_antidiagonal_identity_and_all_prefill_budget_parity() -> None:
    """Verifies XAttention antidiagonal scoring & hard causal pair parity across ALL prefill baselines."""
    tensors, meta = generate_synthetic_gemma4_trace(
        seq_len=512, layer_idx=29, num_needles=1, seed=77, num_heads=8, num_kv_heads=2, head_dim=64
    )
    q, k, v = tensors["q"], tensors["k"], tensors["v"]
    B, H_q, S, _ = q.shape
    RB = 128
    NB = S // RB
    # Row counts: [1, 2, 2, 3]
    target_counts = torch.tensor([[[1, 2, 2, 3]]], dtype=torch.int32).expand(B, H_q, NB).clone()
    target_pairs, _ = compute_causal_budget(target_counts, S, RB)
    _, dense_w, _ = dense_attention_weights_and_lse(q, k, v, sm_scale=1.0, is_causal=True)

    for gqa_mode in ("kv_grouped", "per_q_head"):
        for name, bl in (
            ("window", build_window_block_lists(target_counts)),
            ("streaming_llm_block", build_streaming_llm_block_lists(target_counts)),
            ("quest_block128", build_quest_block_lists(q, k, target_counts, route_block=RB, gqa_mode=gqa_mode)),
            ("minference_block", build_minference_block_lists(q, k, target_counts, route_block=RB, gqa_mode=gqa_mode)),
            ("xattention_topk", build_xattention_block_lists(q, k, target_counts, route_block=RB, stride=8, sm_scale=1.0, gqa_mode=gqa_mode)),
            ("exact_mass_oracle", build_exact_mass_oracle_block_lists(dense_w, target_counts, h_kv=2, route_block=RB, gqa_mode=gqa_mode)),
        ):
            pairs, _ = compute_causal_budget(bl.counts, S, RB)
            verify_prefill_budget_parity(pairs, target_pairs, name=name, atol=0.0)
            tok_mask = token_mask_from_block_lists(bl, S, RB, is_causal=True)
            mask_pairs, _ = exact_causal_pairs_from_mask(tok_mask)
            assert torch.allclose(pairs, mask_pairs, atol=0.0)

        moba_mask, moba_pairs = build_moba_prefill_mask(q, k, target_counts, route_block=RB, gqa_mode=gqa_mode)
        verify_prefill_budget_parity(moba_pairs, target_pairs, name="moba", atol=0.0)
        q16_mask, q16_pairs = build_quest_page16_prefill_mask(q, k, target_counts, route_block=RB, page_size=16, gqa_mode=gqa_mode)
        verify_prefill_budget_parity(q16_pairs, target_pairs, name="quest_page16", atol=0.0)
        assert moba_mask.shape == (B, H_q, S, S) and q16_mask.shape == (B, H_q, S, S)

    # Hard assertion MUST raise when deliberately exceeded by +1 pair or +1 token
    with pytest.raises(AssertionError):
        verify_prefill_budget_parity(target_pairs + 1.0, target_pairs, name="bad_prefill", atol=0.0)
    with pytest.raises(AssertionError):
        verify_decode_budget_parity(torch.ones((1, 2, 10), dtype=torch.bool), 9, name="bad_decode")


def test_frozen_kv_trace_roundtrip_sha256_tamper_and_rng_isolation(tmp_path: Path) -> None:
    """Verifies Frozen-KV-Trace schema, SHA-256 tamper rejection, zero path leaks, and RNG non-mutation."""
    torch.manual_seed(999)
    np.random.seed(999)
    t_state_before = torch.get_rng_state().clone()
    np_state_before = np.random.get_state()[1].copy()

    tensors, meta = generate_synthetic_gemma4_trace(
        seq_len=256, layer_idx=29, num_needles=1, seed=88, num_heads=8, num_kv_heads=2, head_dim=64
    )
    assert torch.equal(torch.get_rng_state(), t_state_before), "Global torch RNG state mutated!"
    assert np.array_equal(np.random.get_state()[1], np_state_before), "Global numpy RNG state mutated!"

    trace_dir = tmp_path / "trace_l29"
    manifest = save_frozen_kv_trace(trace_dir, tensors, meta)
    assert manifest["schema_version"] == FROZEN_KV_TRACE_SCHEMA_VERSION
    _assert_no_path_leaks(manifest)

    loaded_t, loaded_m = load_frozen_kv_trace(trace_dir, verify_sha256=True)
    assert loaded_m["tensors_sha256"] == manifest["tensors_sha256"]
    for key, val in tensors.items():
        assert torch.equal(loaded_t[key], val)
    # Release Windows mmap handles held by safetensors tensors before tampering on disk
    del loaded_t
    gc.collect()

    # Tamper 1 byte in tensors.safetensors -> must reject with ValueError!
    sf_path = trace_dir / "tensors.safetensors"
    raw = bytearray(sf_path.read_bytes())
    raw[-1] ^= 0xFF
    sf_path.write_bytes(bytes(raw))
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        load_frozen_kv_trace(trace_dir, verify_sha256=True)


def test_non_invasive_hook_and_synthetic_capture_cli(tmp_path: Path) -> None:
    """Tests NonInvasiveGemma4GlobalTraceHook without modifying module outputs + capture_synthetic_traces."""

    class _MiniGemma4Attn(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.head_dim = 64
            self.num_heads = 4
            self.num_key_value_heads = 2
            self.q_proj = nn.Linear(64, 4 * 64, bias=False)
            self.k_proj = nn.Linear(64, 2 * 64, bias=False)
            self.v_proj = None  # k_eq_v=True
            self.o_proj = nn.Linear(4 * 64, 64, bias=False)
            self.q_norm = Gemma4RMSNorm(64)
            self.k_norm = Gemma4RMSNorm(64)
            self.v_norm = Gemma4RMSNormNoScale(64)

        def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
            return hidden_states * 2.0

    mod = _MiniGemma4Attn().eval()
    hook = NonInvasiveGemma4GlobalTraceHook(mod, layer_idx=29, sm_scale=1.0).attach()
    x_pre = torch.randn(1, 32, 64)
    x_dec = torch.randn(1, 1, 64)
    y_pre = mod(x_pre)
    y_dec = mod(x_dec)
    hook.detach()

    assert torch.equal(y_pre, x_pre * 2.0)
    assert torch.equal(y_dec, x_dec * 2.0)
    assert hook.prefill_capture is not None
    assert hook.decode_capture is not None
    assert tuple(hook.prefill_capture["q"].shape) == (1, 4, 32, 64)
    assert tuple(hook.prefill_capture["k"].shape) == (1, 2, 32, 64)
    assert tuple(hook.prefill_capture["k_raw_log_norm"].shape) == (1, 2, 32)
    assert tuple(hook.prefill_capture["w_o_value_norms"].shape) == (1, 2, 32)
    assert tuple(hook.decode_capture["q_dec"].shape) == (1, 4, 1, 64)

    # Synthetic capture CLI helper
    idx_summary = capture_synthetic_traces(tmp_path / "synth", layers=(29,), seq_len=256, num_needles=1, seed=123)
    assert idx_summary["trace_count"] == 1
    _assert_no_path_leaks(idx_summary)


def test_benchmark_smoke_and_receipt_schema() -> None:
    """Runs end-to-end smoke benchmark with real committed v5 sidecar and validates receipt contract."""
    kv_status = check_kvpress_available()
    assert kv_status["pinned_target"] == "kvpress==0.5.5"
    assert len(BASELINE_REGISTRY) >= 18

    receipt = run_benchmark(smoke=True, depths=(3, 5), gqa_modes=("kv_grouped",), seed=20261209)
    assert receipt["schema_version"] == "darksnail.external_baselines.v1"
    assert receipt["environment"]["router_sidecar"]["sha256_verified"] is True
    assert receipt["summary"]["all_budget_parity_verified"] is True
    assert receipt["summary"]["all_sdpa_parity_passed"] is True
    assert "darksnail_v5" in receipt["summary"]["prefill_by_method"]["kv_grouped"]
    assert "quest_block128" in receipt["summary"]["prefill_by_method"]["kv_grouped"]
    assert "moba" in receipt["summary"]["prefill_by_method"]["kv_grouped"]
    assert "xattention_topk" in receipt["summary"]["prefill_by_method"]["kv_grouped"]
    assert "expected_attention_decode" in receipt["summary"]["decode_by_method"]["kv_grouped"]
    assert "snapkv_maxpool_decode" in receipt["summary"]["decode_by_method"]["kv_grouped"]
    assert "tova_decode" in receipt["summary"]["decode_by_method"]["kv_grouped"]
    assert "h2o_decode" in receipt["summary"]["decode_by_method"]["kv_grouped"]
    assert "knorm_post_norm_decode" in receipt["summary"]["decode_by_method"]["kv_grouped"]
    assert "knorm_pre_norm_decode" in receipt["summary"]["decode_by_method"]["kv_grouped"]
    _assert_no_path_leaks(receipt)


def test_in_process_capture_on_patched_surgical_gemma4_and_replay(tmp_path: Path) -> None:
    """
    End-to-end CPU verification of in-process Frozen-KV-Trace capture on a REAL patched
    `SurgicalGemma4Attention` model (exact Gemma-4 global head geometry H_q=32, H_kv=4, D=512,
    25% p-RoPE, attention_k_eq_v=True, sm_scale=1.0, loaded with committed v5_dec2026 router):
      1. Proves NonInvasiveGemma4GlobalTraceHook matches SurgicalGemma4Attention dense SDPA <= 1e-5.
      2. Proves temporary_dense_mode restores exact sparse config & zero leaked hooks in `finally`
         (including on forced exception).
      3. Verifies SHA-256 trace integrity, exact Banal NIAH `needle_spans`, and zero path leaks.
      4. Replays captured bundle end-to-end through `benchmark_sparse_attention_baselines.py --trace-dir`.
    """
    from darksnail.gemma4 import SurgicalGemma4Attention

    class _MockWordTokenizer:
        def __init__(self) -> None:
            self._vocab: dict[str, int] = {"<pad>": 0, "<eos>": 1}
            self._inv: dict[int, str] = {0: "<pad>", 1: "<eos>"}
            self.pad_token_id = 0
            self.eos_token_id = 1

        def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
            ids: list[int] = []
            for tok in text.split():
                if tok not in self._vocab:
                    idx = len(self._vocab)
                    self._vocab[tok] = idx
                    self._inv[idx] = tok
                ids.append(self._vocab[tok])
            return ids or [1]

        def decode(self, ids: list[int], skip_special_tokens: bool = True) -> str:
            return " ".join(self._inv.get(int(i), "tok") for i in ids)

        def __call__(self, text: str, add_special_tokens: bool = False, return_tensors: str | None = None, **_: object):
            ids = self.encode(text, add_special_tokens=add_special_tokens)
            if return_tensors == "pt":
                return {"input_ids": torch.tensor([ids], dtype=torch.long)}
            return {"input_ids": ids}

    class _IdentityLayer(nn.Module):
        def forward(self, hidden_states: torch.Tensor, **_: object) -> torch.Tensor:
            return hidden_states

    class _PatchedGlobalLayer(nn.Module):
        def __init__(self, attn: SurgicalGemma4Attention) -> None:
            super().__init__()
            self.self_attn = attn

        def forward(
            self,
            hidden_states: torch.Tensor,
            past_key_value: object = None,
            position_ids: torch.Tensor | None = None,
        ):
            out, _ = self.self_attn(
                hidden_states,
                past_key_value=past_key_value,
                position_ids=position_ids,
            )
            return hidden_states + out

    class _TinyDynamicCache:
        def __init__(self) -> None:
            self._store: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}

        def get_seq_length(self, layer_idx: int = 0) -> int:
            if layer_idx in self._store:
                return int(self._store[layer_idx][0].shape[-2])
            if self._store:
                return int(next(iter(self._store.values()))[0].shape[-2])
            return 0

        def update(self, k: torch.Tensor, v: torch.Tensor, layer_idx: int, *_: object):
            if layer_idx in self._store:
                pk, pv = self._store[layer_idx]
                k = torch.cat([pk, k], dim=-2)
                v = torch.cat([pv, v], dim=-2)
            self._store[layer_idx] = (k, v)
            return k, v

    class _TinyPatchedGemma4LM(nn.Module):
        def __init__(self, hidden_size: int = 64, vocab_size: int = 2048) -> None:
            super().__init__()
            self.config = SimpleNamespace(
                model_type="gemma4_text",
                hidden_size=hidden_size,
                num_attention_heads=32,
                num_key_value_heads=4,
                num_global_key_value_heads=4,
                head_dim=512,
                global_head_dim=512,
                attention_k_eq_v=True,
                partial_rotary_factor=0.25,
                rope_theta=1_000_000.0,
                max_position_embeddings=262144,
                rms_norm_eps=1e-6,
                surgical_p=2,
                surgical_tree_depth=5,
                surgical_kv_grouped_routing=True,
                surgical_route_block=128,
                surgical_attention_backend="block_sparse",
                surgical_darksnail_mode=True,
                surgical_req_depth=5,
                surgical_mask_override=None,
                surgical_enable_global_hook=False,
                surgical_local_window=16,
                surgical_darksnail_bridge_blocks=4,
                surgical_dlsa_min_blocks_per_leaf=0,
                surgical_swin_shift=False,
                use_cache=True,
            )
            gen = torch.Generator().manual_seed(4242)
            self.embed = nn.Embedding(vocab_size, hidden_size)
            with torch.no_grad():
                self.embed.weight.copy_(torch.randn((vocab_size, hidden_size), generator=gen) * 0.25)

            attn5 = SurgicalGemma4Attention(self.config, layer_idx=5, skip_proj_init=False)
            attn5.patched_layer_idx = 0
            # Scale q_norm/k_norm gently for realistic float32 logit spread at sm_scale=1.0
            with torch.no_grad():
                attn5.q_norm.weight.mul_(512.0 ** -0.25)
                attn5.k_norm.weight.mul_(512.0 ** -0.25)
            sidecar_tensors, _ = _load_v5_sidecar_tensors()
            pfx = "layers.5.self_attn.router."
            sd5 = {k[len(pfx) :]: v for k, v in sidecar_tensors.items() if k.startswith(pfx)}
            attn5.router.load_state_dict(sd5, strict=True)

            self.layers = nn.ModuleList([_IdentityLayer() for _ in range(5)] + [_PatchedGlobalLayer(attn5)])
            self.lm_head = nn.Linear(hidden_size, vocab_size, bias=False)

        def forward(self, input_ids: torch.Tensor, past_key_values: object = None, use_cache: bool = True):
            pkv = past_key_values if past_key_values is not None else (_TinyDynamicCache() if use_cache else None)
            past_len = pkv.get_seq_length(5) if pkv is not None else 0
            S = int(input_ids.shape[1])
            pos_ids = torch.arange(past_len, past_len + S, device=input_ids.device, dtype=torch.long).unsqueeze(0)
            h = self.embed(input_ids.clamp(0, self.embed.num_embeddings - 1))
            for layer in self.layers:
                h = layer(h, past_key_value=pkv, position_ids=pos_ids) if isinstance(layer, _PatchedGlobalLayer) else layer(h)
            logits = self.lm_head(h)
            return SimpleNamespace(logits=logits, past_key_values=pkv)

    model = _TinyPatchedGemma4LM().eval()
    tok = _MockWordTokenizer()
    attn5 = model.layers[5].self_attn

    # Spy on actual o_proj input during prefill inside capture to prove exact dense SDPA parity <= 1e-5
    captured_o_proj_inputs: list[torch.Tensor] = []

    def _o_proj_spy(_mod, args):
        if args and isinstance(args[0], torch.Tensor) and args[0].shape[1] > 1:
            captured_o_proj_inputs.append(args[0].detach().cpu().float())

    spy_handle = attn5.o_proj.register_forward_pre_hook(_o_proj_spy)
    trace_dir = tmp_path / "live_patched_trace"
    try:
        qasper_sample = {
            "context": " ".join(f"scientific_term_{i % 37}" for i in range(420)),
            "input": "Which scientific term is reported in the experiment?",
        }
        index_payload = capture_gemma4_live_traces(
            model,
            tok,
            trace_dir,
            layer_indices=(5,),
            niah_depths=(0.40,),
            niah_len=256,
            qasper_items=[qasper_sample],
            num_qasper=1,
            qasper_max_ctx=256,
            qasper_prompt_style="legacy",
            model_id="google/gemma-4-31B-it (patched_cpu_mock)",
            route_block=128,
            store_dtype="float32",
            compute_dense_reference=True,
        )
    finally:
        spy_handle.remove()

    # 1. Config restoration + zero leaked forward pre-hooks on SurgicalGemma4Attention
    assert model.config.surgical_req_depth == 5
    assert model.config.surgical_darksnail_mode is True
    assert model.config.surgical_attention_backend == "block_sparse"
    assert model.config.surgical_mask_override is None
    assert len(attn5._forward_pre_hooks) == 0

    # Also verify try/finally restoration under forced exception
    with pytest.raises(RuntimeError, match="forced_failure"):
        with temporary_dense_mode(model):
            assert model.config.surgical_req_depth == 0
            assert model.config.surgical_darksnail_mode is False
            raise RuntimeError("forced_failure")
    assert model.config.surgical_req_depth == 5
    assert model.config.surgical_darksnail_mode is True

    # 2. Verify SHA-256 traces, needle_spans, zero path leaks, and exact dense SDPA parity <= 1e-5
    assert index_payload["trace_count"] == 2
    _assert_no_path_leaks(index_payload)
    assert len(captured_o_proj_inputs) == 2

    niah_entries = [e for e in index_payload["traces"] if "niah" in e["task"]]
    assert len(niah_entries) == 1
    assert len(niah_entries[0]["needle_spans"]) == 1
    n0, n1 = niah_entries[0]["needle_spans"][0]
    assert 0 < n0 < n1 < niah_entries[0]["seq_len"]

    for idx_t, entry in enumerate(index_payload["traces"]):
        loaded_t, loaded_m = load_frozen_kv_trace(trace_dir / entry["subdir"], verify_sha256=True)
        _assert_no_path_leaks(loaded_m)
        q_c, k_c, v_c = loaded_t["q"], loaded_t["k"], loaded_t["v"]
        sdpa_ref = dense_sdpa_oracle(q_c, k_c, v_c, sm_scale=1.0, is_causal=True)
        assert float((loaded_t["dense_out_fp32"] - sdpa_ref).abs().max().item()) <= 1e-5
        # Verify hook-captured dense output matches ACTUAL pre-o_proj tensor computed by SurgicalGemma4Attention!
        actual_pre_o = captured_o_proj_inputs[idx_t].view(1, q_c.shape[-2], 32, 512).transpose(1, 2)
        assert float((loaded_t["dense_out_fp32"] - actual_pre_o).abs().max().item()) <= 1e-5

    # 3. End-to-end replay through benchmark_sparse_attention_baselines.py CLI (`--trace-dir --no-write --smoke`)
    rc = sparse_baselines_cli_main(["--trace-dir", str(trace_dir), "--no-write", "--smoke"])
    assert rc == 0

